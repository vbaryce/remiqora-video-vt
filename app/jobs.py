"""The GPU queue: one job at a time, in order, with one worker - the LLM and H3 never run together.
A job is a scene of the lab (kind "scene") or a task (any other kind: its coroutine is given to submit_task, its
answer lands in job.result): the writer's calls, a project's shooting (kind "render", render.py). State is in memory (it is only a progress display); finished scenes live in outputs/ as
<name>.mp4 + <name>.png (last frame) + <name>.json."""
from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, Optional

from . import config, diskio, memory, timings
from .engine import graphs
from .engine.comfy import COMFY, EngineError, Interrupted, output_files
from .engine.errors import OutOfMemory
from .llm import client as llm
from . import loras as lora_lib
from . import console, i18n, pauses



@dataclass
class Job:
    id: str
    params: dict
    kind: str = "scene"         # scene | describe | write ...
    status: str = "queued"      # queued | running | done | error | cancelled
    phase: str = "queued"       # queued | starting | loading | encoding | sampling | decoding | saving | llm | done
    step: int = 0
    steps: int = graphs.STEPS
    estimate: float = 0         # seconds, for "about N min left"
    file: Optional[str] = None  # name in outputs/
    result: Any = None          # what a task answered
    progress: dict = field(default_factory=dict)   # a render's per-scene state, for the video screen
    stop_after: bool = False    # a render: stop after the scene being shot
    error: Optional[str] = None
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None

    def public(self) -> dict:
        d = asdict(self)
        d["elapsed"] = round((self.finished or time.time()) - self.started, 1) if self.started else 0
        return d


JOBS: dict[str, Job] = {}
_queue: asyncio.Queue[str] = asyncio.Queue()
_current: dict = {"task": None, "id": None}
_tasks: dict[str, Callable[[Job], Awaitable[Any]]] = {}


def estimate(p: dict) -> float:
    """Seconds for one warm scene: from this machine's recent shots (timings.py), of its model (phase 10)."""
    from . import videomodels
    c = videomodels.card(p.get("model"))
    if c.id == "h3":
        return timings.scene_seconds(p["quality"], p["width"], p["height"], p["length"])
    cw, ch = videomodels.size(c, 16 / 9, p["quality"])
    base = c.base.get(p["quality"], c.base["draft"]) * p["width"] * p["height"] / (cw * ch) * p["length"] / videomodels.frames(c, 5)
    return timings.scene_seconds(videomodels.timing_key(c, p["quality"]), p["width"], p["height"], p["length"], base)


def cold_extra(quality: str, model: str = "h3") -> float:
    """What a scene costs on top when ComfyUI must start or load the model first (another model in memory counts)."""
    from . import videomodels
    from .engine.comfy import COMFY
    if COMFY.warm and getattr(COMFY, "model", "h3") == model:
        return 0.0
    return timings.cold_seconds(videomodels.timing_key(videomodels.card(model), quality)) + (0 if COMFY.pid else 12)


def submit(params: dict) -> Job:
    job = Job(id=uuid.uuid4().hex[:10], params=params, estimate=round(estimate(params)))
    JOBS[job.id] = job
    _queue.put_nowait(job.id)
    return job


def submit_task(kind: str, params: dict, fn: Callable[[Job], Awaitable[Any]], estimate: float = 30) -> Job:
    """An LLM job: `fn(job)` runs in the queue, its return value becomes job.result."""
    job = Job(id=uuid.uuid4().hex[:10], params=params, kind=kind, steps=0, estimate=estimate)
    JOBS[job.id] = job
    _tasks[job.id] = fn
    _queue.put_nowait(job.id)
    return job


def cancel(job_id: str) -> bool:
    job = JOBS.get(job_id)
    if not job or job.status not in ("queued", "running"):
        return False
    if job.status == "queued":
        job.status, job.phase, job.finished = "cancelled", "done", time.time()
        _tasks.pop(job_id, None)
    elif _current["id"] == job_id and _current["task"]:
        _current["task"].cancel()
    return True


def busy() -> bool:
    return _current["id"] is not None


def current() -> Optional[Job]:
    """The job running now (the queue runs one at a time), None outside a job (pauses.py)."""
    return JOBS.get(_current["id"]) if _current["id"] else None


async def _stop_worker() -> None:
    """The local worker down; the conditionings it kept in its RAM (h3nodes.STORE) go with it."""
    await COMFY.stop()
    KEPT.clear()


async def comfy_loras(job: Job, items: list[dict]) -> list[tuple[str, float]]:
    """(name as ComfyUI lists it, strength). A LoRA folder ComfyUI doesn't know yet (LORA_DIRS changed, a new
    sub-folder) costs one restart of ComfyUI: it reads our paths yaml only at start."""
    want = []
    for item in items:
        info = lora_lib.get(item["id"])
        if not info:
            raise EngineError(i18n.L(f"LoRA не найдена: {item.get('name', item['id'])}", f"LoRA not found: {item.get('name', item['id'])}"))
        if info.verdict == "blocked":
            raise EngineError(i18n.L(f"LoRA «{info.name}» нельзя использовать: {info.note}", f"LoRA «{info.name}» can't be used: {info.note}"))
        want.append((info, float(item["strength"])))
    if not want:
        return []
    known = set(await COMFY.lora_names())
    if any(i.comfy_name not in known for i, _ in want) and COMFY.pid:
        job.phase = "starting"
        await _stop_worker()
        await COMFY.ensure()
        known = set(await COMFY.lora_names())
    missing = [i.name for i, _ in want if i.comfy_name not in known]
    if missing:
        raise EngineError(i18n.L("ComfyUI не видит LoRA: ", "ComfyUI can't see the LoRA: ") + ", ".join(missing))
    return [(i.comfy_name, s) for i, s in want]


async def _ref_models(job: Job) -> None:
    """Ref2VA needs the ref2va weights and their turbo LoRA from H3_REF_DIR (the worker is given the folder at its
    start; a changed folder restarts it - see shoot)."""
    async def have() -> bool:
        unets = (await COMFY.object_info("UNETLoader")).get("input", {}).get("required", {}).get("unet_name", [[]])[0]
        return config.H3_REF_UNET in unets and config.H3_REF_LORA in await COMFY.lora_names()
    if await have():
        return
    if not (config.H3_REF_DIR / "diffusion_models" / config.H3_REF_UNET).exists():
        raise EngineError(i18n.L(f"Нет модели Ref2VA: {config.H3_REF_DIR}\\diffusion_models\\{config.H3_REF_UNET} («Модели и настройки» или H3_REF_DIR в .env)", f"No Ref2VA model: {config.H3_REF_DIR}\\diffusion_models\\{config.H3_REF_UNET} («Models and settings» or H3_REF_DIR in .env)"))
    # the worker is told every folder at its start: missing means not there
    raise EngineError(i18n.L(f"Видео-воркер не видит {config.H3_REF_UNET} или {config.H3_REF_LORA} в {config.H3_REF_DIR}", f"The video worker can't see {config.H3_REF_UNET} or {config.H3_REF_LORA} in {config.H3_REF_DIR}"))


async def worker_for(job: Job, model: str) -> None:
    """The worker up with `model` as the model in memory (COMFY.model: a videomodels card id, "krea2", "flux2"): the
    writer's server down, the worker told of every weights folder and of the current attention switch and memory profile
    (a change of one restarts it), another model in memory freed first (two 20 GB models never share it). jobs.engine
    (a card's weights checked, Ref2VA) and picture.ready / picture.edit come here: one set of worker rules."""
    from . import memory, sysinfo
    # the writer's server down - unless it is the CPU writer, nothing is in the GPU worker and the RAM has room for
    # both (plan P2, memory.writer_parallel); a GPU generation stops it as before
    warm = bool(getattr(COMFY, "warm", False))
    unet = _need_gb(getattr(COMFY, "model", "h3")) if warm else 0.0
    if not (warm and memory.writer_parallel(memory.profile(), sysinfo.ram(), unet, encode=encoding_ahead())):
        await llm.SERVER.stop()   # normally already down: a writer job stops it after itself (or LLM_KEEP_ALIVE)
    await COMFY.ensure()
    from .engine.worker import model_folders
    if (getattr(COMFY, "folders", None) is not None and COMFY.folders != model_folders()) or \
            getattr(COMFY, "attention", config.COMFY_ATTENTION) != config.COMFY_ATTENTION or \
            getattr(COMFY, "memory", None) != memory.signature():
        job.phase = "starting"   # a weights folder appeared, the attention switch or the memory profile changed: a new process
        await _stop_worker()
        await COMFY.ensure()
    # plan P4: proactive restart of the local worker before a generation:
    # - a cold worker (no model in memory: after free(), the pause, the encoder pass ahead) that still holds RAM or video
    #   memory beyond its share (torch's arenas, fragmentation) gets a fresh process before loading into it;
    # - a low/cpu profile whose card is nearly full before a scene (nvidia-smi free/total): reclaim it once per process.
    # The high profile keeps its old rules (a restart only on a model change or a profile change).
    if config.ENGINE == "local" and COMFY.pid:
        prof = memory.profile()
        if not getattr(COMFY, "warm", False):
            if _stale_reason(prof):
                job.phase = "starting"
                await _stop_worker()
                await COMFY.ensure()
        elif (getattr(COMFY, "model", "h3") == model and prof.get("offload") != "high"
              and not getattr(COMFY, "reclaimed", False) and memory.vram_low(sysinfo.vram(force=True))):
            job.phase = "starting"
            await COMFY.free()
            await _stop_worker()
            await COMFY.ensure()
            COMFY.reclaimed = True
    if getattr(COMFY, "model", "h3") != model:
        if COMFY.warm:
            job.phase = "loading"
            await COMFY.free()   # another model is in memory: out with it first
            if _stale_reason():
                job.phase = "starting"   # what free() left still fills the RAM or the card: a fresh process instead
                await _stop_worker()
                await COMFY.ensure()
        COMFY.model = model
        COMFY.reclaimed = False
    if config.ENGINE == "local" and not getattr(COMFY, "warm", False):
        await _guard_load(job, model)   # the weights are about to load: room on the card and in the commit (plan P2)


def _model_name(model: str) -> str:
    from . import videomodels
    return {"krea2": "Krea 2", "flux2": "FLUX.2 Klein"}.get(model) or videomodels.card(model).name


def _need_gb(model: str) -> float:
    """The largest weight file the model loads, in GB (0: the files are not found here: weights_missing / problem()
    says that). The commit a load asks for is twice this (h3worker.py: the first get_tensor of a .safetensors)."""
    from . import models_page
    keys = {"krea2": ("KREA_UNET", "KREA_CLIP", "KREA_VAE"), "flux2": ("FLUX2_UNET", "FLUX2_CLIP", "FLUX2_VAE")}.get(model)
    if keys is None:
        from . import videomodels
        keys = videomodels.card(model).keys
    sizes = [p.stat().st_size for k in keys if (p := models_page.find_file(k)) is not None]
    return round(max(sizes) / 1024 ** 3, 2) if sizes else 0.0


async def _guard_load(job: Job, model: str) -> None:
    """Before the local worker loads weights (it is not warm for this model: a fresh process, a model switch after
    free(), the text-encoder pass ahead): is there room? memory.load_check: free video memory against the profile
    (8 GB card: low: reserve + 0.5 GB; high: min(need, half the budget); cpu: the reserve) and Windows' commit against
    2 x the largest weight file + the worker's reserve. Still short after freeing what the worker held: a clear
    message, not an out-of-memory crash. Not checked where sysinfo can't tell (another OS)."""
    from . import memory, sysinfo
    need = _need_gb(model)
    if need <= 0:
        return
    prof = memory.profile()
    check = memory.load_check(need, prof, sysinfo.vram(force=True), sysinfo.commit())
    if not check["ok"] and getattr(COMFY, "warm", False):
        job.phase = "loading"
        await COMFY.free()   # something still held: out with it and look again
        check = memory.load_check(need, prof, sysinfo.vram(force=True), sysinfo.commit())
    if check["ok"]:
        return
    what = _model_name(model)
    msg = []
    if "vram" in check["problems"]:
        msg.append(i18n.L(
            f"Не хватает свободной видеопамяти для {what}: нужно {check['vram_need_gb']:g} ГБ, свободно {check['vram_free_gb']:g} ГБ. Закройте другие программы (браузер, игры) и повторите.",
            f"Not enough free video memory for {what}: {check['vram_need_gb']:g} GB needed, {check['vram_free_gb']:g} GB free. Close other programs (a browser, games) and try again."))
    if "commit" in check["problems"]:
        msg.append(i18n.L(
            f"Не хватает памяти (ОЗУ + файл подкачки) для {what}: нужно {check['commit_need_gb']:g} ГБ, свободно {check['commit_free_gb']:g} ГБ. Закройте другие программы или увеличьте файл подкачки Windows.",
            f"Not enough memory (RAM + page file) for {what}: {check['commit_need_gb']:g} GB needed, {check['commit_free_gb']:g} GB free. Close other programs or make the Windows page file larger."))
    from .engine.worker import low_ram
    hint = low_ram().strip()
    raise EngineError("\n".join(msg) + ("\n" + hint if hint else ""))


async def engine(job: Job, model: str, loras: list[dict], ref: bool = False) -> list[tuple[str, float]]:
    """The worker up for a model's weights (a videomodels card id): the LLM down, the worker told of every weights
    folder, another model in memory freed first (two 20 GB models never share it), Ref2VA's weights seen. -> the LoRA
    as ComfyUI names them. A scene (shoot) and «Видео → видео» (v2v.py) start their graphs after this."""
    from . import videomodels
    card = videomodels.card(model)
    if (missing := videomodels.weights_missing(card)):
        raise EngineError(i18n.L(f"{card.name}: нет файлов " + ", ".join(missing) + " («Модели и настройки»)", f"{card.name}: missing files " + ", ".join(missing) + " («Models and settings»)"))
    await worker_for(job, card.id)
    if ref:
        await _ref_models(job)
    return await comfy_loras(job, loras)


def _worker_bloated() -> bool:
    """The local worker still holds most of the RAM after unloading: loading the next model's 10+ GB beside it is
    where torch died with an access violation (2026-11-04). The share depends on the machine's RAM (plan P1): 0.35 on
    32 GB (a 21 GB model's torch arenas are still charged to the process), 0.5 on the studio's 16 GB / 62 GB target,
    0.55 from 48 GB (memory.worker_ram_share)."""
    if config.ENGINE == "remote" or not COMFY.pid:
        return False
    from . import memory, sysinfo
    held, ram = sysinfo.process_ram(COMFY.stats_pid), sysinfo.ram()
    return bool(held and ram and held > ram["total"] * memory.worker_ram_share(ram["total"]))


def _stale_reason(prof: Optional[dict] = None) -> Optional[str]:
    """A cold local worker (no model in memory: after free(), a pause, the encoder pass ahead) still holding more RAM
    than its share or video memory after unloading: why it is restarted before loading (plan P4; memory.worker_stale).
    None: it may load, or the worker isn't local / isn't running."""
    if config.ENGINE != "local" or not COMFY.pid:
        return None
    from . import memory, sysinfo
    pid = COMFY.stats_pid
    per = sysinfo.gpu_processes()
    b = per.get(pid) if per and pid else None
    return memory.worker_stale(prof, sysinfo.ram(), sysinfo.process_ram(pid), sysinfo.vram(force=True),
                               round(b / sysinfo.GB, 2) if b is not None else None)


def _worker_died() -> bool:
    """The local worker's process is gone (a crash, not a scene's error): a retry starts it again."""
    return config.ENGINE != "remote" and COMFY.proc is not None and COMFY.pid is None


def _is_oom(message: str) -> bool:
    """The error reads like an out-of-memory of the worker: torch's CUDA out of memory, ComfyUI's allocation message, or
    Windows' page file too small (the commit is short)."""
    e = message.lower()
    return any(x in e for x in ("out of memory", "outofmemory", "allocation on device", "paging file is too small"))


def _oom_error(model: str, quality: str) -> OutOfMemory:
    """The clear message when a scene doesn't fit even after free() and a retry: what to close or change. A final shot
    is shot once more at draft quality before this (render.shoot_scene): `quality` "draft" here says so."""
    what = _model_name(model)
    if quality == "draft":
        text = i18n.L(
            f"Не хватает видеопамяти для {what}: сцена не поместилась даже в черновике, хотя память освобождена. Закройте другие программы (браузер, игры) или увеличьте файл подкачки Windows и повторите.",
            f"Not enough video memory for {what}: the scene did not fit even at draft quality, though the memory was freed. Close other programs (a browser, games) or make the Windows page file larger, then try again.")
    else:
        text = i18n.L(
            f"Не хватает видеопамяти для {what}: сцена не поместилась, хотя память освобождена. Закройте другие программы (браузер, игры) или снизьте качество до черновика и повторите.",
            f"Not enough video memory for {what}: the scene did not fit, though the memory was freed. Close other programs (a browser, games) or lower the quality to draft and try again.")
    from .engine.worker import low_ram
    hint = low_ram().strip()
    return OutOfMemory(text + ("\n" + hint if hint else ""))


def scene_graph(model: str, prompt: str, width: int, height: int, length: int, seed: int, prefix: str,
                names: list[tuple[str, float]], first_frame: Optional[str] = None, ref_images: list[str] = (),
                track: Optional[str] = None, track_start: float = 0.0, voice: Optional[dict] = None,
                last_frame: Optional[str] = None, audio: Optional[str] = None, audio_from: float = 0.0) -> dict:
    """A scene's graph for the worker, by its model (a videomodels card id) - what shoot() sends, and what the scene's
    «Граф для ComfyUI» shows without shooting (render.scene_graph_preview)."""
    from . import videomodels
    from .engine import other_graphs
    card = videomodels.card(model)
    if card.id == "h3":
        return graphs.scene(prompt, width, height, length, seed, prefix, names, first_frame, list(ref_images), audio=audio, audio_from=audio_from)
    if videomodels.family(card) == "wan5b":
        return other_graphs.wan(prompt, width, height, length, seed, prefix, names, first_frame, card.id == "wan5b_fast")
    if card.id == "ltx25":
        return other_graphs.ltx25(prompt, width, height, length, seed, prefix, names, first_frame, last_frame)
    return other_graphs.ltx23(prompt, width, height, length, seed, prefix, names, first_frame, track, track_start, voice, last_frame)


async def shoot(job: Job, prompt: str, width: int, height: int, length: int, seed: int, loras: list[dict],
                first_frame: Optional[str], prefix: str, quality: str = "draft",
                ref_images: list[str] = (), model: str = "h3", track: Optional[str] = None,
                track_start: float = 0.0, voice: Optional[dict] = None, last_frame: Optional[str] = None,
                audio: Optional[str] = None, audio_from: float = 0.0) -> tuple[str, Optional[str]]:
    """One scene through ComfyUI: (the mp4, the last frame png) in COMFY_OUTPUT. job.phase / step follow it; the time
    goes to timings.py, so the next estimates are this machine's. `model` - a videomodels card (phase 10): its graph
    (other_graphs.py), its sampler's steps; another model than the one in memory frees the worker first, so two 20 GB
    models never share it. `track` (LTX 2.3): a file in COMFY_INPUT the picture is made to, from `track_start`. `voice`
    (LTX 2.3, ID-LoRA): {lora: {id, strength}, voice: a file in COMFY_INPUT, from, secs, identity}. `last_frame` (LTX,
    flf2v): a picture in COMFY_INPUT the scene ends on. `audio` (H3): a file in COMFY_INPUT the scene is drawn under,
    from `audio_from` seconds of it (graphs.scene)."""
    from . import videomodels
    from .engine import other_graphs
    card = videomodels.card(model)
    h3 = card.id == "h3"
    phase_of = graphs.phase_of if h3 else other_graphs.phase_of
    samplers = (graphs.SAMPLE,) if h3 else other_graphs.SAMPLERS
    done_before = {"n": 0}   # LTX: the second stage's steps go on from the first's
    # plan P4: the scene's journal line (seconds, peaks of the video memory and of the worker's RAM, memory profile, cold
    # or warm) and the out-of-memory cascade: free() -> retry (a worker that still holds RAM / the card gets a fresh
    # process) -> OutOfMemory, which render.shoot_scene catches to shoot a final scene once more at draft quality ->
    # the clear message (_oom_error). The peaks are sampled while the graph runs (timings.watch_peaks).
    # until the sampler reports its first step the worker is mostly loading weights: ComfyUI loads a model when a node
    # first needs it (the cloud's first scene: ~3 min from the network volume), and a 24 GB card swaps the text
    # encoder and the model every scene. A warm local card does not wait there, so it keeps its phases.
    swaps = {"on": config.ENGINE == "remote" or not COMFY.warm, "sampled": False}

    def on_node(node: str) -> None:
        if ph := phase_of(node):
            job.phase = "loading" if swaps["on"] and not swaps["sampled"] and ph in ("encoding", "sampling") else ph
        if node == "sample2":
            done_before["n"] = len(other_graphs.LTX_SIGMAS_1.split(",")) - 1

    _io_box: dict = {"io": None}   # the generation's I/O watch (plan P7), once shoot has made it

    def on_progress(value: int, maximum: int, node: str) -> None:
        if node in samplers:
            swaps["sampled"] = True
            job.phase, job.step = "sampling", done_before["n"] + value
            job.steps = maximum if h3 or videomodels.family(card) == "wan5b" else card.steps
            if _io_box["io"] is not None:
                _io_box["io"].set_step(job.step)   # steps per second in the CSV (diskio.py)

    # the steps are known before the sampler reports any: the sampler's node is announced first, and 0 of 0 steps
    # made the video screen say NaN%
    job.phase, job.step, job.steps = "starting", 0, (graphs.REF_STEPS if ref_images else graphs.STEPS) if h3 else card.steps
    names = await engine(job, card.id, loras + ([voice["lora"]] if voice else []), bool(ref_images) and h3)
    idv = None
    if voice:   # the ID-LoRA as ComfyUI names it is the last; the graph puts it on after the others
        (lname, lstrength), names = names[-1], names[:-1]
        idv = {**voice, "lora": lname, "strength": lstrength}
    t0, cold = time.time(), not COMFY.warm
    job.phase = "loading"
    graph = scene_graph(card.id, prompt, width, height, length, seed, prefix, names, first_frame, ref_images, track, track_start, idv, last_frame, audio, audio_from)
    peaks: dict = {"vram": None, "ram": None}
    stop_sampling = asyncio.Event()
    sampling = asyncio.create_task(timings.watch_peaks(peaks, stop_sampling,
                                                       (lambda: COMFY.stats_pid) if config.ENGINE == "local" else None))
    # plan P7: one CSV line per second (diskio.IoWatch: bytes written by the worker, page file, RAM, VRAM, temperature,
    # steps/s) and the page file guard: the page file growing for 3 seconds stops the shot instead of writing the SSD
    local = config.ENGINE == "local"
    prof = memory.profile()
    io = diskio.IoWatch(pid=(lambda: COMFY.stats_pid) if local else None, extra={"job": job.id, "model": card.id})
    _io_box["io"] = io
    io.start()
    guard = (diskio.PagefileGuard(config.PAGEFILE_GUARD_GB, samples=3)
             if local and prof.get("offload") in ("low", "cpu") else None)
    guard_stop = asyncio.Event()

    async def _trip() -> None:
        await COMFY.interrupt()

    guard_task = (asyncio.create_task(diskio.watch_guard(io, guard, guard_stop, _trip))
                  if guard is not None and guard.active else None)
    retries, oom_tried, died_tried = 0, False, False
    try:
        # plan P7: one H3 scene (or a retake) whose prompt is encoded on the CPU gets the pass ahead too (the pass of
        # encode_ahead for one scene): encoder -> conditioning -> unload -> UNET. Without it the 16 GB encoder and the
        # 21 GB UNET would share the 32 GB of RAM and the overflow would go to the page file. Best effort.
        if h3 and config.H3_TE_AHEAD and memory.text_encoder_device() == "cpu" and (\
                (k := graphs.te_key(graph)) and k not in KEPT):
            await _encode_scene_ahead(job, graph, k)
        if h3 and KEPT and (k := graphs.te_key(graph)) in KEPT:
            graphs.use_kept(graph, k)   # its prompt was encoded ahead (encode_ahead): the TE isn't loaded for it
        while True:
            try:
                files = output_files(await COMFY.run(graph, on_node, on_progress))
                break
            except Interrupted:
                if guard is not None and guard.tripped:
                    raise EngineError(i18n.L(
                        f"Генерация остановлена: файл подкачки Windows вырос на {guard.growth_gb:g} ГБ подряд — это запись на SSD. Закройте другие программы, чтобы освободить ОЗУ (или включите WEIGHTS_MMAP=on). Подробности: data\\io.",
                        f"Generation stopped: the Windows page file grew by {guard.growth_gb:g} GB in a row - that is a write on the SSD. Close other programs to free some RAM (or set WEIGHTS_MMAP=on). Details: data\\io.")) from None
                raise
            except EngineError as e:
                if _is_oom(str(e)):
                    if not oom_tried:
                        # out of video memory after several scenes (a 24 GB cloud card, 2026-11-01: the 5th scene of a
                        # run) or at the load: everything out; a worker that still holds RAM or the card after free()
                        # gets a fresh process; then the same scene once more
                        oom_tried = True
                        retries += 1
                        job.phase = "loading"
                        await COMFY.free()
                        if _stale_reason():
                            job.phase = "starting"
                            await _stop_worker()
                            await COMFY.ensure()
                        continue
                    # still out of memory after free() and a retry: the journal gets the failed scene, the caller a
                    # clear message (render.shoot_scene shoots a final scene again at draft quality)
                    io_now = io.summary()
                    timings.log_scene({"t": int(time.time()), "ok": False, "job": job.id, "model": card.id,
                                       "q": quality, "w": width, "h": height, "frames": length, "loras": len(loras),
                                       "s": round(time.time() - t0, 2), "cold": cold, "mode": timings.scene_mode(),
                                       "vram": peaks["vram"], "ram": peaks["ram"], "retries": retries,
                                       "written_mb": io_now.get("written_mb"), "pagefile_peak_gb": io_now.get("pagefile_peak_gb"),
                                       "pagefile_growth_gb": io_now.get("pagefile_growth_gb"),
                                       "error": str(e).splitlines()[0][:200]})
                    raise _oom_error(card.id, quality) from e
                # the local worker died (2026-11-04, four times in a night: an access violation in torch reading the
                # LTX 2.3 text encoder into a worker that held 40+ GB of RAM): run() starts a fresh one, the same scene
                # once more
                if not _worker_died() or died_tried:
                    raise
                died_tried = True
                retries += 1
                job.phase = "starting"
                continue
    finally:
        guard_stop.set()
        if guard_task is not None:
            try:
                await guard_task
            except (asyncio.CancelledError, Exception):
                pass
        _io_box["io"] = None
        io_sum = io.stop()   # the last line, the CSV flushed, the summary of the shot (plan P7)
        stop_sampling.set()
        try:
            await sampling
        except (asyncio.CancelledError, Exception):
            pass
    mp4 = next((f for f in files if f.endswith(".mp4")), None)
    if not mp4:
        raise EngineError(i18n.L("ComfyUI закончил без mp4", "ComfyUI finished without an mp4"))
    COMFY.warm = True
    timings.record(videomodels.timing_key(card, quality, bool(ref_images) and h3), width, height, length, len(loras),
                   time.time() - t0, cold, job_id=job.id, model=card.id, vram=peaks["vram"], ram=peaks["ram"],
                   retries=retries, written_mb=io_sum.get("written_mb"),
                   pagefile_peak_gb=io_sum.get("pagefile_peak_gb"), pagefile_growth_gb=io_sum.get("pagefile_growth_gb"))
    return mp4, next((f for f in files if f.endswith(".png")), None)


async def encode_ahead(job: Job, scene_graphs: list[dict]) -> int:
    """The text-encoder pass ahead of a run's H3 scenes: the conditioning parts of their graphs (graphs.text_part) in
    one graph, so the 32B TE loads once for them all instead of once a scene (and H3 after it). The worker keeps their
    conditionings by a key of their inputs (graphs.te_key, h3nodes.STORE); shoot() gives a scene with such a key its
    kept one (graphs.use_kept). A scene whose inputs turn out other (a retake with another prompt) has another key and
    encodes as before, so nothing a scene makes depends on this pass. Plain H3 scenes only (Ref2VA's aren't kept).
    Best effort: an error here is only logged. -> the number of scenes encoded."""
    keys = list(dict.fromkeys(k for k in map(graphs.te_key, scene_graphs) if k))
    if not config.H3_TE_AHEAD or len(keys) < 2:
        return 0   # one scene: its own graph loads the TE the same once
    g = ahead_graph(scene_graphs, keys)
    try:
        await engine(job, "h3", [])
        job.phase, job.step = "encoding", 0
        t0 = time.time()
        _AHEAD["n"] += 1   # the writer keeps out of the RAM while the encoder pass runs (memory.writer_parallel)
        try:
            await COMFY.run(g, lambda node: None, lambda value, maximum, node: None, generation=False)
        finally:
            _AHEAD["n"] -= 1
        COMFY.warm = False   # the graph's RemiqoraUnload unloaded the text encoder: no model is in the worker now
        job.progress.setdefault("te_ahead", []).append({"scenes": len(keys), "seconds": round(time.time() - t0, 1)})
    except Interrupted:
        raise
    except Exception as e:  # noqa: BLE001 - the scenes encode their own prompts then, as without this pass
        console.trace(f"job {job.id} encode_ahead: {e}")
        return 0
    KEPT.update(keys)
    return len(keys)


def ahead_graph(scene_graphs: list[dict], keys: list[str]) -> dict:
    """The pass-ahead graph: each scene's text part once per key (graphs.text_part: its loaders, its H3 node and a
    RemiqoraKeep), ended by ONE RemiqoraUnload (h3nodes.py) linked after the last keep: it unloads the text encoder
    from the card and the RAM before the first scene loads its UNET, and keeps STORE (plan P2)."""
    g: dict = {}
    for n, sg in enumerate(scene_graphs):
        if (k := graphs.te_key(sg)) in keys and not any(x.get("inputs", {}).get("key") == k for x in g.values()):
            g.update(graphs.text_part(sg, f"te{n}_", k))
    keeps = [nid for nid, node in g.items() if node.get("class_type") == "RemiqoraKeep"]
    if keeps:
        g["te_unload"] = {"class_type": "RemiqoraUnload", "inputs": {"conditioning": [keeps[-1], 0]}}
    return g


# the conditionings the worker keeps (h3nodes.STORE) by graphs.te_key: a scene with one of these takes it from there
# (graphs.use_kept); one the worker has lost since (a restart, more than it keeps) is encoded by the node itself. The
# worker's «free» keeps STORE (plan P3): a pause or a model switch no longer loses the pass ahead.
KEPT: set[str] = set()
_AHEAD = {"n": 0}   # text-encoder passes ahead running now (jobs.encode_ahead): no writer beside them


def encoding_ahead() -> bool:
    """A text-encoder pass ahead is running (llm.session keeps the GPU worker free of the writer then)."""
    return _AHEAD["n"] > 0


async def _encode_scene_ahead(job: Job, graph: dict, key: str) -> bool:
    """Plan P7: the text-encoder pass for ONE H3 scene before its own graph runs (a single Lab scene, a retake, a run's
    scene encode_ahead didn't cover): graphs.text_part of its graph plus a RemiqoraUnload, so the encoder is out of
    the RAM before the UNET loads; then the scene takes its kept conditioning (graphs.use_kept). Best effort: an error
    here is logged and the scene encodes its prompt itself, as before. -> True when the conditioning is kept."""
    if not key:
        return False
    g = ahead_graph([graph], [key])
    if not any(n.get("class_type") == "RemiqoraUnload" for n in g.values()):
        return False
    job.phase, job.step = "encoding", 0
    t0 = time.time()
    _AHEAD["n"] += 1   # the writer keeps out of the RAM while the encoder pass runs (memory.writer_parallel)
    try:
        await COMFY.run(g, lambda node: None, lambda value, maximum, node: None, generation=False)
    except Interrupted:
        raise
    except Exception as e:  # noqa: BLE001 - the scene encodes its own prompt then, as without this pass
        console.trace(f"job {job.id} te pass: {e}")
        return False
    finally:
        _AHEAD["n"] -= 1
    COMFY.warm = False   # RemiqoraUnload unloaded the text encoder: no model is in the worker now
    KEPT.add(key)
    job.progress.setdefault("te_ahead", []).append({"scenes": 1, "seconds": round(time.time() - t0, 1)})
    return True


async def _run_scene(job: Job) -> None:
    p = job.params
    t0 = time.time()
    try:
        job.estimate += round(cold_extra(p["quality"], p.get("model", "h3")))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{p['seed']}_{job.id[:4]}"
        try:
            mp4, png = await shoot(job, p["prompt"], p["width"], p["height"], p["length"], p["seed"], p.get("loras", []),
                                   p.get("first_frame"), f"h3studio/{name}", p["quality"], model=p.get("model", "h3"))
        except OutOfMemory:
            # plan P4: a final Lab scene that doesn't fit after free() and a retry is shot once more at draft quality
            from . import videomodels
            if p["quality"] == "draft":
                raise
            card = videomodels.card(p.get("model", "h3"))
            dw, dh = videomodels.size(card, p["width"] / p["height"], "draft")
            mp4, png = await shoot(job, p["prompt"], dw, dh, p["length"], p["seed"], p.get("loras", []),
                                   p.get("first_frame"), f"h3studio/{name}", "draft", model=p.get("model", "h3"))
            p = {**p, "quality": "draft", "width": dw, "height": dh}
            job.params = p
        shutil.move(mp4, config.OUTPUT_DIR / f"{name}.mp4")
        from . import render, videomodels
        if not videomodels.card(p.get("model")).sound:
            await asyncio.to_thread(render.add_silence, config.OUTPUT_DIR / f"{name}.mp4")
        if png:
            shutil.move(png, config.OUTPUT_DIR / f"{name}.png")
        meta = {"params": p, "created": datetime.now().isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1)}
        (config.OUTPUT_DIR / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        job.file, job.status, job.phase = f"{name}.mp4", "done", "done"
    except asyncio.CancelledError:
        await COMFY.interrupt()
        job.status, job.phase = "cancelled", "done"
    except Exception as e:  # noqa: BLE001 - shown in the UI
        console.trace(f"job {job.id} {job.kind}")   # the full traceback into data/studio.log; the console gets one line
        job.status, job.phase, job.error = "error", "done", str(e)
    finally:
        job.finished = time.time()


async def _run_task(job: Job) -> None:
    fn = _tasks.pop(job.id)
    llm.think_into(job.progress)   # its writer calls stream their thinking into job.progress["thinking"]
    try:
        job.phase = "starting" if job.kind in ("render", "graph", "take", "autopilot") else "llm"
        job.result = await fn(job)
        job.status, job.phase = "done", "done"
    except asyncio.CancelledError:
        if job.kind in ("render", "graph", "take", "autopilot"):
            await COMFY.interrupt()
        job.status, job.phase = "cancelled", "done"
    except Exception as e:  # noqa: BLE001 - shown in the UI
        console.trace(f"job {job.id} {job.kind}")   # the full traceback into data/studio.log; the console gets one line
        job.status, job.phase, job.error = "error", "done", str(e)
    finally:
        job.finished = time.time()


async def worker() -> None:
    while True:
        job = JOBS.get(await _queue.get())
        if not job or job.status != "queued":
            continue
        job.status, job.started = "running", time.time()
        _current["id"] = job.id
        _current["task"] = asyncio.ensure_future(_run_scene(job) if job.kind == "scene" else _run_task(job))
        try:
            await _current["task"]
        except asyncio.CancelledError:
            pass
        _current["id"] = _current["task"] = None
        if _queue.empty():
            pauses.clear_rest()   # the series is over: the last generation leaves no pause, a new job starts at once
