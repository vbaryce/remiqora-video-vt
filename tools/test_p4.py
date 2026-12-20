"""P4 without a GPU: the scene journal (seconds, peaks of VRAM and of the worker's RAM, memory profile, cold/warm),
the out-of-memory cascade (free() -> retry -> a final scene at draft quality -> a clear message) and the proactive
restart of the worker (RAM / VRAM left after free(), a nearly full card before a scene in the low and cpu profiles).

    .venv/bin/python tools/test_p4.py
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, jobs, memory, pauses, render, sysinfo, timings, videomodels  # noqa: E402
from app.engine import worker as worker_mod  # noqa: E402
from app.engine.comfy import COMFY, EngineError  # noqa: E402
from app.engine.errors import OutOfMemory  # noqa: E402
from app.engine.worker import model_folders  # noqa: E402
from app.llm import client as llm  # noqa: E402

failed = 0


def ok(cond, what: str) -> None:
    global failed
    print(("  ok   " if cond else "  FAIL ") + what)
    failed += 0 if cond else 1


@contextlib.contextmanager
def patched(obj, **attrs):
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


class Proc:
    def __init__(self) -> None:
        self.pid, self.alive = 4242, True

    def poll(self):
        return None if self.alive else 1


TMP = Path(tempfile.mkdtemp(prefix="p4-"))
timings.FILE = TMP / "timings.json"
timings.SCENE_LOG = TMP / "scene_log.jsonl"
LOW = memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="low")
HIGH = memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="high")
GOOD = {"9": {"gifs": [{"filename": "a.mp4", "subfolder": "", "type": "output"},
                        {"filename": "a.png", "subfolder": "", "type": "output"}]}}


def is_pass(g) -> bool:
    """Plan P7: the text-encoder pass of one scene (jobs._encode_scene_ahead: graphs.text_part + RemiqoraUnload)."""
    return any(v.get("class_type") == "RemiqoraUnload" for v in g.values())


def journal(limit: int = 20) -> list[dict]:
    return timings.scenes(limit)


try:
    print("memory: a nearly full card and a stale cold worker")
    ok(memory.vram_low({"used": 7.8, "total": 8.0}) is True, "under 5 % of the card free -> nearly full")
    ok(memory.vram_low({"used": 6.0, "total": 8.0}) is False, "25 % free -> fine")
    ok(memory.vram_low(None) is False, "no reading -> not known, no restart")
    ok(memory.worker_stale(LOW, {"total": 32.0, "used": 2.0}, 20.0) == "ram",
       "cold worker holding 20 GB of 32 (share 0.35) -> restart for RAM")
    ok(memory.worker_stale(LOW, {"total": 32.0, "used": 2.0}, 5.0) is None, "5 GB held -> keep the worker")
    ok(memory.worker_stale(LOW, {"total": 32.0, "used": 2.0}, 5.0, worker_vram=0.8) == "vram",
       "worker still holding 0.8 GB of VRAM after free() -> restart (fragmentation)")
    ok(memory.worker_stale(LOW, {"total": 32.0, "used": 2.0}, 5.0, worker_vram=0.2) is None,
       "0.2 GB of its own left -> keep the worker")
    ok(memory.worker_stale(LOW, {"total": 32.0, "used": 2.0}, 5.0, vram={"used": 7.8, "total": 8.0}) == "vram",
       "own VRAM unknown and the card still nearly full after free() -> restart")
    ok(memory.worker_stale(LOW, {"total": 32.0, "used": 2.0}, 5.0, vram={"used": 5.0, "total": 8.0}) is None,
       "card free enough -> keep the worker")

    print("timings: scene journal and peak sampling")
    timings.record("draft", 960, 544, 124, 0, 42.345, False, job_id="job1", model="h3", vram=6.4, ram=21.5, retries=1)
    rows = journal()
    r = rows[-1] if rows else {}
    ok(len(rows) == 1 and r.get("ok") is True and r.get("job") == "job1" and r.get("model") == "h3"
       and r.get("q") == "draft" and r.get("w") == 960 and r.get("h") == 544 and r.get("frames") == 124
       and abs(r.get("s", 0) - 42.35) < 0.01 and r.get("cold") is False and r.get("vram") == 6.4
       and r.get("ram") == 21.5 and r.get("retries") == 1 and r.get("mode") in ("high", "low", "cpu", "?"),
       "timings.record writes a scene line: seconds, VRAM/RAM peaks, mode, cold/warm, retries")
    tj = json.loads(timings.FILE.read_text(encoding="utf-8"))
    ok(tj and tj[-1]["q"] == "draft" and tj[-1]["px"] == 960 * 544 and tj[-1]["frames"] == 124,
       "the estimate record in timings.json is kept as before")
    old_keep = timings.SCENE_KEEP
    timings.SCENE_KEEP = 3
    for k in range(5):
        timings.log_scene({"n": k, "ok": True})
    kept = timings.scenes(10)
    timings.SCENE_KEEP = old_keep
    ok([x["n"] for x in kept] == [2, 3, 4], "the journal keeps the last SCENE_KEEP lines (newest last)")

    seq_v = [{"used": 3.2, "total": 8.0}, {"used": 6.8, "total": 8.0}, {"used": 4.0, "total": 8.0}]
    seq_r = [10.0, 22.4, 18.0]
    idx = {"v": 0, "r": 0}

    def fake_vram(force=False):
        v = seq_v[min(idx["v"], len(seq_v) - 1)]
        idx["v"] += 1
        return v

    def fake_pram(pid):
        v = seq_r[min(idx["r"], len(seq_r) - 1)]
        idx["r"] += 1
        return v

    async def peaks_run():
        peaks = {"vram": None, "ram": None}
        stop = asyncio.Event()
        with patched(sysinfo, vram=fake_vram, process_ram=fake_pram):
            task = asyncio.create_task(timings.watch_peaks(peaks, stop, lambda: 4242, every=0.01))
            await asyncio.sleep(0.08)
            stop.set()
            await task
        return peaks

    pk = asyncio.run(peaks_run())
    ok(pk["vram"] == 6.8 and pk["ram"] == 22.4, "watch_peaks keeps the highest video memory and worker RAM seen")

    print("jobs.shoot: a scene's journal line with its peaks")
    real_engine, real_profile = jobs.engine, memory.profile
    real_stats = {k: getattr(COMFY.local, k) for k in ("proc", "work_pid", "warm", "model", "reclaimed", "run", "free", "stop", "ensure")}
    real_eng = config.ENGINE

    async def no_engine(job, model, loras, ref):
        return []

    async def good_run(graph, on_node, on_progress):
        return {} if is_pass(graph) else GOOD

    async def fake_watch(peaks, stop, pid=None, every=None):
        peaks["vram"], peaks["ram"] = 6.4, 21.5
        await stop.wait()

    job = jobs.Job(id="j1", kind="scene", params={})
    try:
        with patched(config, ENGINE="local", IO_DIR=TMP / "io"), patched(memory, profile=lambda: LOW), \
                patched(sysinfo, ram=lambda: None, process_ram=lambda pid: None, vram=lambda force=False: None,
                        gpu_processes=lambda: {}), \
                patched(COMFY.local, proc=Proc(), work_pid=123, warm=False, model="h3", reclaimed=False, run=good_run,
                        free=good_run, stop=good_run, ensure=good_run), \
                patched(jobs, engine=no_engine), patched(timings, watch_peaks=fake_watch):
            mp4, png = asyncio.run(jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3"))
            r = journal()[-1]
            ok(mp4.endswith("a.mp4") and png.endswith("a.png"), "the shot returns its mp4 and last frame")
            ok(r.get("ok") is True and r.get("job") == "j1" and r.get("model") == "h3" and r.get("q") == "draft"
               and r.get("mode") == "low" and r.get("vram") == 6.4 and r.get("ram") == 21.5 and r.get("cold") is True
               and r.get("retries") == 0 and r.get("w") == 64 and r.get("h") == 64 and r.get("frames") == 9,
               "the journal line has the job, model, quality, mode, peaks, cold, size and retries")
            ok(json.loads(timings.FILE.read_text(encoding="utf-8"))[-1]["q"] == "draft",
               "the estimate timing was recorded too")

        print("OOM cascade in jobs.shoot: free(), a retry, then a clear message")
        calls = {"run": 0, "free": 0, "stop": 0, "ensure": 0}

        def counters():
            calls.update(run=0, free=0, stop=0, ensure=0)

        async def fake_free():
            calls["free"] += 1

        async def fake_stop():
            calls["stop"] += 1

        async def fake_ensure():
            calls["ensure"] += 1

        async def oom_once(graph, on_node, on_progress):
            if is_pass(graph):
                return {}
            calls["run"] += 1
            if calls["run"] == 1:
                raise EngineError("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
            return GOOD

        async def always_oom(graph, on_node, on_progress):
            if is_pass(graph):
                return {}
            calls["run"] += 1
            raise EngineError("Allocation on device 0 would exceed allowed memory")

        clean_sys = dict(ram=lambda: None, process_ram=lambda pid: None, vram=lambda force=False: None,
                         gpu_processes=lambda: {})
        counters()
        with patched(config, ENGINE="local", IO_DIR=TMP / "io"), patched(memory, profile=lambda: LOW), patched(sysinfo, **clean_sys), \
                patched(COMFY.local, proc=Proc(), work_pid=123, warm=False, model="h3", reclaimed=False,
                        run=oom_once, free=fake_free, stop=fake_stop, ensure=fake_ensure), \
                patched(jobs, engine=no_engine), patched(timings, watch_peaks=fake_watch):
            mp4, _ = asyncio.run(jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3"))
            ok(mp4.endswith("a.mp4") and calls["run"] == 2 and calls["free"] == 1 and calls["stop"] == 0,
               "out of memory: free() then the same scene once more, the shot succeeds")
            ok(journal()[-1].get("ok") is True and journal()[-1].get("retries") == 1,
               "the successful retry is journaled with one retry")

        counters()
        with patched(config, ENGINE="local", IO_DIR=TMP / "io"), patched(memory, profile=lambda: LOW), patched(sysinfo, **clean_sys), \
                patched(COMFY.local, proc=Proc(), work_pid=123, warm=False, model="h3", reclaimed=False,
                        run=always_oom, free=fake_free, stop=fake_stop, ensure=fake_ensure), \
                patched(jobs, engine=no_engine), patched(timings, watch_peaks=fake_watch):
            err = None
            try:
                asyncio.run(jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3", quality="final"))
            except EngineError as e:
                err = e
            msg = str(err or "")
            low = msg.lower()
            ok(isinstance(err, OutOfMemory) and calls["run"] == 2 and calls["free"] == 1,
               "still out of memory after free() and one retry: OutOfMemory, two runs only")
            ok(("видеопамяти" in low or "video memory" in low) and ("черновик" in low or "draft" in low),
               "the message says what is short and to lower the quality to draft")
            row = journal()[-1]
            ok(row.get("ok") is False and row.get("retries") == 1 and "allocation" in (row.get("error") or "").lower()
               and row.get("q") == "final", "the failed final scene is journaled (ok false, error, retries)")

        counters()
        with patched(config, ENGINE="local", IO_DIR=TMP / "io"), patched(memory, profile=lambda: LOW), \
                patched(sysinfo, ram=lambda: {"total": 32.0, "used": 2.0}, process_ram=lambda pid: 20.0,
                        vram=lambda force=False: None, gpu_processes=lambda: {}), \
                patched(COMFY.local, proc=Proc(), work_pid=123, warm=False, model="h3", reclaimed=False,
                        run=oom_once, free=fake_free, stop=fake_stop, ensure=fake_ensure), \
                patched(jobs, engine=no_engine), patched(timings, watch_peaks=fake_watch):
            mp4, _ = asyncio.run(jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3"))
            ok(calls["run"] == 2 and calls["free"] == 1 and calls["stop"] == 1 and calls["ensure"] >= 1,
               "the worker still holds 20 GB of 32 after free(): it is restarted before the retry")

        ok(jobs._is_oom("CUDA out of memory") and jobs._is_oom("torch.OutOfMemoryError")
           and jobs._is_oom("Allocation on device 0 would exceed allowed memory")
           and jobs._is_oom("The paging file is too small") and not jobs._is_oom("KSampler: bad prompt"),
           "the out-of-memory wordings are recognised (CUDA, torch, allocation, page file), other errors are not")

        print("render.shoot_scene: a final scene that does not fit is shot again at draft quality")
        shots_dir = TMP / "scenes"
        shot_calls = []
        on_start = []

        async def fake_shoot(job, prompt, w, h, length, seed, loras, first, prefix, quality="draft", *rest, **kw):
            shot_calls.append({"w": w, "h": h, "quality": quality, "prefix": prefix})
            if quality == "final":
                raise OutOfMemory("final did not fit")
            d = TMP / "fake_outs"
            d.mkdir(exist_ok=True)
            (d / "out.mp4").write_bytes(b"v")
            (d / "out.png").write_bytes(b"p")
            return d / "out.mp4", d / "out.png"

        card = videomodels.card("h3")
        dw, dh = videomodels.size(card, 1024 / 576, "draft")
        final_key = render.scene_key("a prompt", 7, 1024, 576, 124, [], None, [], "h3", None, 0.0, None, None, fit=None)
        draft_key = render.scene_key("a prompt", 7, dw, dh, 124, [], None, [], "h3", None, 0.0, None, None, fit=None)
        try:
            with patched(jobs, shoot=fake_shoot):
                res = asyncio.run(render.shoot_scene(job, "p1", shots_dir, "a prompt", "new", 7, 1024, 576, 124, [],
                                                     None, [], "final", on_start=on_start.append, label="Scene 1",
                                                     model="h3"))
            ok(len(shot_calls) == 2 and shot_calls[0]["quality"] == "final" and shot_calls[0]["w"] == 1024
               and shot_calls[0]["h"] == 576 and shot_calls[1]["quality"] == "draft"
               and (shot_calls[1]["w"], shot_calls[1]["h"]) == (dw, dh),
               "the final shot failed on OOM: one more shot at the draft size")
            ok(res.get("draft") is True and res["key"] == draft_key
               and res["mp4"] == shots_dir / f"{draft_key}.mp4" and res["mp4"].exists()
               and on_start == [final_key, draft_key],
               "the draft take has its own key and file, is marked draft, and the screen was told both keys")

            shot_calls.clear()
            shots_dir2 = TMP / "scenes2"
            async def always_oom_shoot(job, prompt, w, h, length, seed, loras, first, prefix, quality="draft", *rest, **kw):
                shot_calls.append({"quality": quality, "w": w, "h": h})
                raise OutOfMemory("no room")

            with patched(jobs, shoot=always_oom_shoot):
                err = None
                try:
                    asyncio.run(render.shoot_scene(job, "p1", shots_dir2, "a prompt", "new", 7, 1024, 576, 124, [],
                                                   None, [], "final", label="Scene 1", model="h3"))
                except EngineError as e:
                    err = e
            ok(isinstance(err, OutOfMemory) and [c["quality"] for c in shot_calls] == ["final", "draft"],
               "when the draft fails too, the OutOfMemory goes up (no third shot)")
        finally:
            shutil.rmtree(shots_dir, ignore_errors=True)

        print("Lab scene: the same draft fallback")
        out_dir = TMP / "lab_out"
        out_dir.mkdir(exist_ok=True)
        lab_calls = []

        async def lab_shoot(job, prompt, w, h, length, seed, loras, first, prefix, quality="draft", *rest, **kw):
            lab_calls.append({"w": w, "h": h, "quality": quality})
            if quality == "final":
                raise OutOfMemory("no room at final")
            f = TMP / f"lab_{len(lab_calls)}.mp4"
            f.write_bytes(b"v")
            return str(f), None

        ljob = jobs.Job(id="lab1", kind="scene", params={"prompt": "p", "width": 1024, "height": 576, "length": 9,
                                                         "seed": 1, "quality": "final", "model": "h3"})
        try:
            with patched(config, OUTPUT_DIR=out_dir, ENGINE="local"), patched(jobs, shoot=lab_shoot), \
                    patched(COMFY.local, warm=True, model="h3"):
                asyncio.run(jobs._run_scene(ljob))
            meta = json.loads((out_dir / f"{ljob.file[:-4]}.json").read_text(encoding="utf-8"))
            ok([c["quality"] for c in lab_calls] == ["final", "draft"]
               and (lab_calls[1]["w"], lab_calls[1]["h"]) == (dw, dh) and ljob.status == "done"
               and ljob.params["quality"] == "draft" and (ljob.params["width"], ljob.params["height"]) == (dw, dh)
               and meta["params"]["quality"] == "draft",
               "a Lab scene in final that hits OOM is shot at draft and its metadata says so")
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

        print("proactive restart before a scene (jobs.worker_for) and after a pause (pauses._unload)")
        real_need, real_guard = jobs._need_gb, jobs._guard_load
        real_server = llm.SERVER
        wcounts = {"free": 0, "stop": 0, "ensure": 0, "guard": 0, "writer": 0}

        class DummyServer:
            async def stop(self):
                wcounts["writer"] += 1

        async def wfree():
            wcounts["free"] += 1

        async def wstop():
            wcounts["stop"] += 1

        async def wensure():
            wcounts["ensure"] += 1

        async def wguard(job, model):
            wcounts["guard"] += 1

        rams = {"r": {"total": 32.0, "used": 2.0}}
        prams = {"v": 4.0}
        vrams = {"v": None}
        gprocs = {"v": {}}

        try:
            with patched(jobs, _need_gb=lambda m: 21.0, _guard_load=wguard), patched(llm, SERVER=DummyServer()):
                # cold worker, RAM left after free()
                for nm, val in (("free", wfree), ("stop", wstop), ("ensure", wensure)):
                    setattr(COMFY.local, nm, val)
                COMFY.local.proc, COMFY.local.work_pid = Proc(), 123
                COMFY.local.reclaimed = False
                with patched(config, ENGINE="local", IO_DIR=TMP / "io"), patched(memory, profile=lambda: LOW), \
                        patched(sysinfo, ram=lambda: rams["r"], process_ram=lambda pid: prams["v"],
                                vram=lambda force=False: vrams["v"], gpu_processes=lambda: gprocs["v"]):
                    COMFY.local.warm, COMFY.local.model = False, "h3"
                    COMFY.local.folders, COMFY.local.attention = model_folders(), config.COMFY_ATTENTION
                    COMFY.local.memory = memory.signature()
                    prams["v"], wcounts.update(free=0, stop=0, ensure=0, guard=0)
                    prams["v"] = 20.0
                    asyncio.run(jobs.worker_for(job, "h3"))
                    ok(wcounts["stop"] == 1 and wcounts["ensure"] >= 1 and wcounts["free"] == 0 and wcounts["guard"] >= 1,
                       "cold worker holding 20 GB of 32 RAM: restarted before loading, then the load guard runs")
                    prams["v"], wcounts.update(free=0, stop=0, ensure=0, guard=0)
                    prams["v"] = 4.0
                    asyncio.run(jobs.worker_for(job, "h3"))
                    ok(wcounts["stop"] == 0 and wcounts["free"] == 0 and wcounts["guard"] >= 1,
                       "cold worker holding 4 GB: kept, only the load guard runs")
                    prams["v"], wcounts.update(free=0, stop=0, ensure=0, guard=0)
                    gprocs["v"] = {123: int(0.8 * sysinfo.GB)}
                    prams["v"] = 4.0
                    ok(jobs._stale_reason() == "vram", "the GPU counters show the cold worker still holding 0.8 GB: stale (vram)")
                    asyncio.run(jobs.worker_for(job, "h3"))
                    ok(wcounts["stop"] == 1 and wcounts["ensure"] >= 1,
                       "cold worker still holding VRAM after free(): restarted before loading")
                    gprocs["v"] = {}

                    # warm, low profile, the card nearly full: reclaim once per process
                    COMFY.local.reclaimed = False
                    COMFY.local.warm, COMFY.local.model = True, "h3"
                    COMFY.local.folders, COMFY.local.attention, COMFY.local.memory = model_folders(), config.COMFY_ATTENTION, memory.signature()
                    vrams["v"] = {"used": 7.8, "total": 8.0, "name": "x"}
                    wcounts.update(free=0, stop=0, ensure=0, guard=0, writer=0)
                    asyncio.run(jobs.worker_for(job, "h3"))
                    ok(wcounts["free"] == 1 and wcounts["stop"] == 1 and wcounts["ensure"] >= 2 and COMFY.local.reclaimed is True,
                       "warm worker, low profile, card at 7.8 of 8 GB: freed, restarted and marked reclaimed")
                    wcounts.update(free=0, stop=0, ensure=0, guard=0)
                    asyncio.run(jobs.worker_for(job, "h3"))
                    ok(wcounts["free"] == 0 and wcounts["stop"] == 0,
                       "the next scene of the same process does not restart it again (once per process)")

                    # high profile: behaviour unchanged
                    with patched(memory, profile=lambda: HIGH):
                        COMFY.local.reclaimed = False
                        COMFY.local.warm, COMFY.local.model = True, "h3"
                        COMFY.local.memory = memory.signature()
                        rams["r"] = {"total": 62.0, "used": 20.0}
                        vrams["v"] = {"used": 15.6, "total": 16.0, "name": "x"}
                        wcounts.update(free=0, stop=0, ensure=0, guard=0, writer=0)
                        asyncio.run(jobs.worker_for(job, "h3"))
                        ok(wcounts["free"] == 0 and wcounts["stop"] == 0 and wcounts["ensure"] == 1
                           and COMFY.local.reclaimed is False,
                           "high profile: a full card does not restart the worker (old behaviour kept)")
                        ok(wcounts["writer"] == 1, "high profile: the GPU writer is stopped before the generation, as before")

                    # pause unload: the same stale test besides the RAM
                    COMFY.local.warm = False
                    rams["r"] = {"total": 32.0, "used": 2.0}
                    vrams["v"] = None
                    with patched(memory, profile=lambda: LOW):
                        wcounts.update(free=0, stop=0, ensure=0)
                        prams["v"] = 20.0
                        asyncio.run(pauses._unload())
                        ok(wcounts["free"] == 1 and wcounts["stop"] == 1,
                           "pause: free(), then the worker is stopped when it still holds over its share of RAM")
                        wcounts.update(free=0, stop=0, ensure=0)
                        prams["v"] = 4.0
                        asyncio.run(pauses._unload())
                        ok(wcounts["free"] == 1 and wcounts["stop"] == 0,
                           "pause: free() only when the worker is clean after it")
                        wcounts.update(free=0, stop=0, ensure=0)
                        prams["v"] = 4.0
                        vrams["v"] = {"used": 7.8, "total": 8.0, "name": "x"}
                        asyncio.run(pauses._unload())
                        ok(wcounts["free"] == 1 and wcounts["stop"] == 1,
                           "pause: the worker is stopped when the card is still nearly full after free() (VRAM left)")
                        vrams["v"] = None
        finally:
            jobs._need_gb, jobs._guard_load = real_need, real_guard
            llm.SERVER = real_server
            for k, v in real_stats.items():
                setattr(COMFY.local, k, v)
    finally:
        jobs.engine, memory.profile = real_engine, real_profile
        config.ENGINE = real_eng
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print("FAILED" if failed else "all ok")
sys.exit(1 if failed else 0)
