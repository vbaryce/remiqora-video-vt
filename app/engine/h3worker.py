"""The H3 worker (phase 7): ComfyUI's core as a library in a process of our own - no server, no port, no browser part.

Run by worker.py with ComfyUI's python, cwd = ComfyUI's folder:
    python h3worker.py <settings.json>
settings: {"input": dir, "output": dir, "folders": {"diffusion_models": [dirs], "text_encoders": [...], ...}}

The graph is the same API-format graph as before (graphs.py), run by ComfyUI's own PromptExecutor - so the frames and
the speed are ComfyUI's, and the loaded models stay in memory between scenes (its cache). Our side of the pipe:
  stdin, one JSON per line:  {"cmd": "run", "id", "graph"} | {"cmd": "free"} | {"cmd": "interrupt"} | {"cmd": "loras"}
                             | {"cmd": "models", "kind"}
  protocol fd (stdout), one JSON per line: {"event": "ready"} | {"event": "executing", "node"} | {"event": "progress",
      "value", "max", "node"} | {"event": "done", "id", "outputs"} | {"event": "error", "id", "message"}
      | {"event": "interrupted", "id"} | {"event": "freed"} | {"event": "list", "names"}
Everything else the core prints goes to stderr (our log).
"""
import json
import os
import queue
import sys
import threading
import traceback

# the protocol keeps the real stdout; whatever ComfyUI prints goes to stderr, so it can't break a line of ours
_proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr
_out_lock = threading.Lock()


def emit(event: str, **data) -> None:
    with _out_lock:
        _proto.write(json.dumps({"event": event, **data}, ensure_ascii=False) + "\n")
        _proto.flush()


settings = json.loads(open(sys.argv[1], encoding="utf-8").read())
_mem = settings.get("memory") or {}   # the memory profile (app/memory.py, plan P1): offload, reserve_gb, ram_gb, ...
comfy_root = os.getcwd()
# ComfyUI's modules first, and not our app/engine folder: its comfy.py and graphs.py would shadow ComfyUI's packages
_here = os.path.dirname(os.path.abspath(__file__))
sys.path = [comfy_root] + [p for p in sys.path if os.path.abspath(p or ".") not in (_here, comfy_root)]

# what ComfyUI's main.py does before torch when it is the program
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
if os.name == "nt":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# The memory profile's options (--disable-dynamic-vram; --lowvram / --novram and --reserve-vram in the low and cpu
# profiles) are made by app/memory.py and arrive in settings["args"]: it passes only what the installed core knows.
# 2026-10-26: the core's new dynamic VRAM (23.10) died with an access violation on the H3 text encoder (Qwen3VL 32B,
# ~15 GB, partially_load on a 16 GB card); the estimate-based loading before it held the same models, so every profile
# keeps --disable-dynamic-vram and the low profile adds --lowvram (the text encoders on the CPU).
sys.argv = ["main.py", "--preview-method", "none", "--disable-all-custom-nodes", "--offline", "--disable-assets",
            "--input-directory", settings["input"], "--output-directory", settings["output"], *settings.get("args", [])]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()   # before cuda_malloc: it imports comfy.cli_args, which parses (or not) only once
import cuda_malloc  # noqa: E402,F401  (sets the CUDA allocator before torch, as main.py does)
import main  # noqa: E402  (ComfyUI's setup: args, paths, logging, comfy-aimdo; the server is started only as __main__)

import asyncio  # noqa: E402
import gc  # noqa: E402

import torch  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import comfy.utils  # noqa: E402
import execution  # noqa: E402
import folder_paths  # noqa: E402
import hook_breaker_ac10a0  # noqa: E402
import nodes  # noqa: E402

# the profile's RAM figures: the studio's own (sysinfo.ram) when it sent them, else the core's total_ram
_RAM_GB = float(_mem.get("ram_gb") or 0) or (mm.total_ram / 1024.0)
_OFFLOAD = str(_mem.get("offload") or "high")
_COMMIT_RESERVE_GB = max(2.0, _RAM_GB * 0.08)   # kept free for everything else: 2.56 GB on 32 GB, 2 GB on smaller

for kind, dirs in settings.get("folders", {}).items():
    for d in dirs:
        folder_paths.add_model_folder_path(kind, d)

hook_breaker_ac10a0.save_functions()
asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
mm.set_cudnn_benchmark()
hook_breaker_ac10a0.restore_functions()

# our own nodes (h3nodes.py beside this file; our folder is off sys.path, so by path)
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("h3nodes", os.path.join(_here, "h3nodes.py"))
_h3nodes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h3nodes)
nodes.NODE_CLASS_MAPPINGS.update(_h3nodes.NODE_CLASS_MAPPINGS)


class Server:
    """What PromptExecutor needs of ComfyUI's server (comfy_execution/server_protocol.py): its events go to our pipe."""
    client_id = "h3studio"
    last_node_id = None
    last_prompt_id = None
    sockets_metadata: dict = {}

    def send_sync(self, event, data, sid=None):
        if not isinstance(event, str) or not isinstance(data, dict):
            return   # previews and other binary events
        if event == "executing":
            self.last_node_id = data.get("node")
            if data.get("node") is not None:
                emit("executing", node=str(data["node"]))
        elif event == "execution_error":
            emit("node_error", node_type=data.get("node_type"), message=str(data.get("exception_message", "")).strip())

    def queue_updated(self):
        pass


SERVER = Server()


def _progress(value, total, preview_image, prompt_id=None, node_id=None):
    """ComfyUI's main.hijack_progress, our pipe instead of the WebSocket (and «Остановить» checked at every step)."""
    mm.throw_exception_if_processing_interrupted()
    emit("progress", value=int(value), max=int(total), node=str(node_id or SERVER.last_node_id))


comfy.utils.set_progress_bar_global_hook(_progress)


# ---------- Windows: the commit limit (RAM + page file), not only free RAM ----------
# 2026-11-04 (the 0.3.0 blocker): safetensors 0.8 + torch 2.12 map a .safetensors file copy-on-write, and Windows charges
# it to the commit limit: on the first get_tensor twice the file's size for a moment, then its size for as long as a
# tensor of it lives - the 27 GiB LTX 2.3 checkpoint, the 9 GiB Gemma, H3's files. Without that much commit left the
# map fails unchecked: get_tensor dies with an access violation in torch_cpu.dll (no Python error) and takes the worker
# with it. ComfyUI sizes its RAM cache and pinned memory by free RAM only, and a mapped file not read yet is not RAM in
# use, so it keeps the H3 models cached (and their pins) while LTX maps its files. Three things here: ComfyUI's free-RAM
# figure also counts the commit left, so its RAM-pressure cache and pin eviction free memory when the commit runs short;
# a file still in use is not mapped a second time (_SharedOpen); and before a .safetensors file is mapped, room for it is
# made (old models, pins, other cache), or the scene fails with a plain message and the worker lives on.
if os.name == "nt":
    import ctypes
    import comfy.memory_management
    import comfy.system_memory
    import comfy_execution.caching

    class _MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    _COMMIT_RESERVE = int(_COMMIT_RESERVE_GB * 1024 ** 3)   # from the memory profile (2 GB before plan P1)

    def _commit_left() -> int:
        """The commit left, bytes (GlobalMemoryStatusEx's ullAvailPageFile: commit limit minus commit charge)."""
        m = _MemStatus()
        m.dwLength = ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return 1 << 62
        return int(m.ullAvailPageFile)

    _ram_available = comfy.system_memory.virtual_memory_available

    def _available() -> int:
        return max(0, min(_ram_available(), _commit_left() - _COMMIT_RESERVE))

    comfy.system_memory.virtual_memory_available = _available
    comfy_execution.caching.virtual_memory_available = _available   # imported by name there

    def _make_room(need: int) -> bool:
        """Free commit for `need` bytes the way ComfyUI frees RAM: older cached outputs, pins, then the current ones."""
        steps = (lambda: comfy.memory_management.extra_ram_release(need + _COMMIT_RESERVE),
                 lambda: mm.free_pins(need + _COMMIT_RESERVE - _commit_left(), evict_active=False),
                 lambda: comfy.memory_management.extra_ram_release(need + _COMMIT_RESERVE, free_active=True),
                 lambda: mm.free_pins(need + _COMMIT_RESERVE - _commit_left(), evict_active=True))
        for step in steps:
            if _commit_left() - _COMMIT_RESERVE >= need:
                return True
            try:
                step()
            except Exception:  # noqa: BLE001 - freeing is best effort; the check below decides
                traceback.print_exc()
            gc.collect()
            mm.cleanup_models_gc()
            mm.soft_empty_cache()
        return _commit_left() - _COMMIT_RESERVE >= need

    class _SharedOpen:
        """A safe_open handle shared by the loaders of one file while a tensor of it lives. LTX 2.3's graph opens its
        checkpoint three times (CheckpointLoaderSimple, LTXVAudioVAELoader, LTXAVTextEncoderLoader); a second mapping
        while the first one is still in use costs the file's size again (2x at its first get_tensor) for nothing. The
        handle is dropped as soon as the last of its tensors is (a finalizer on each tensor's storage), so a mapping
        lives exactly as long as before."""

        def __init__(self, table: dict, key, f):
            self._table, self._key, self._f, self._alive = table, key, f, 0

        def __getattr__(self, name):   # keys(), metadata(), ...
            return getattr(self._f, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if self._alive <= 0:
                self._drop()
            return False

        def get_tensor(self, name):
            t = self._f.get_tensor(name)
            self._alive += 1
            weakref.finalize(t.untyped_storage(), self._gone)
            return t

        def _gone(self):
            self._alive -= 1
            if self._alive <= 0:
                self._drop()

        def _drop(self):
            if self._table.get(self._key) is self:
                del self._table[self._key]

    class _SharedSafetensors:
        """What comfy.utils sees as `safetensors`: safe_open gives the shared handle of a file still in use."""

        def __init__(self, real):
            self._real = real
            self.open: dict = {}

        def __getattr__(self, name):
            return getattr(self._real, name)

        @staticmethod
        def key(filename):
            st = os.stat(filename)
            return os.path.normcase(os.path.abspath(filename)), st.st_size, st.st_mtime_ns

        def safe_open(self, filename, framework="pt", device="cpu", **kw):
            if framework != "pt" or str(device) != "cpu" or kw:
                return self._real.safe_open(filename, framework=framework, device=device, **kw)
            key = self.key(filename)
            h = self.open.get(key)
            if h is None:
                h = self.open[key] = _SharedOpen(self.open, key, self._real.safe_open(filename, framework=framework, device=device))
            return h

    import weakref
    _SHARED_ST = _SharedSafetensors(comfy.utils.safetensors)
    comfy.utils.safetensors = _SHARED_ST

    _load_torch_file = comfy.utils.load_torch_file

    def _load_torch_file_guarded(ckpt, *args, **kwargs):
        if (str(ckpt).lower().endswith((".safetensors", ".sft")) and not comfy.memory_management.aimdo_enabled
                and _SHARED_ST.key(ckpt) not in _SHARED_ST.open):   # a file still mapped costs nothing more
            need = 2 * os.path.getsize(ckpt)   # the moment of the first get_tensor (measured: 2x, then 1x)
            if _commit_left() - _COMMIT_RESERVE < need and not _make_room(need):
                gib = 1024 ** 3
                raise MemoryError(
                    f"Не хватает памяти (RAM + файл подкачки), чтобы открыть {os.path.basename(ckpt)}: нужно "
                    f"{need / gib:.1f} ГБ, свободно {max(0, _commit_left() - _COMMIT_RESERVE) / gib:.1f} ГБ. Закройте "
                    f"другие программы или увеличьте файл подкачки. / Not enough memory (RAM + page file) to open "
                    f"{os.path.basename(ckpt)}: {need / gib:.1f} GB needed, {max(0, _commit_left() - _COMMIT_RESERVE) / gib:.1f} GB free.")
        return _load_torch_file(ckpt, *args, **kwargs)

    comfy.utils.load_torch_file = _load_torch_file_guarded

# ---------- plan P7: weights mapped read-only, assigned as they are ----------
# With --disable-dynamic-vram the core's loader reads .safetensors through safetensors' torch backend (copy-on-write
# mapping: 2x the file's commit at the first get_tensor, then the weights are copied into anonymous RAM: what does not
# fit in the RAM is paged out to the SSD). In the low and cpu profiles (ro_mmap) the files are mapped with
# mmap.ACCESS_READ instead (h3mmap.py: clean file-backed pages, no copy, one mapping per file) and the diffusion
# model's load_state_dict gets assign=True: the model's parameters ARE the mapped tensors. Nothing is written to the
# page file for the weights; a file the mapping can't read (unusual layout, unknown dtype) goes through the core's
# loader as before. WEIGHTS_MMAP=off in .env turns this off.
_RO_MMAP = bool(_mem.get("ro_mmap")) and not comfy.memory_management.aimdo_enabled
if _RO_MMAP:
    _mm_spec = importlib.util.spec_from_file_location("h3mmap", os.path.join(_here, "h3mmap.py"))
    _h3mmap = importlib.util.module_from_spec(_mm_spec)
    _mm_spec.loader.exec_module(_h3mmap)
    try:
        import comfy.storage as _cstorage
    except Exception:  # noqa: BLE001
        _cstorage = None
    _load_torch_file_core = comfy.utils.load_torch_file   # the Windows commit guard above, or the core's own

    def _ro_load_torch_file(ckpt, safe_load=False, device=None, return_metadata=False):
        name = str(ckpt).lower()
        if name.endswith((".safetensors", ".sft")) and (device is None or str(device).startswith("cpu")):
            try:
                res = _h3mmap.load_torch_file(ckpt, torch, return_metadata=return_metadata)
            except (_h3mmap.BadFile, OSError) as e:
                print(f"[remiqora] ro mmap: {os.path.basename(str(ckpt))}: {e} - ComfyUI's loader", flush=True)
            else:
                sd = res[0] if return_metadata else res
                if _cstorage is not None:
                    try:
                        _cstorage.annotate_state_dict(sd, ckpt)
                    except Exception:  # noqa: BLE001
                        pass
                return res
        return _load_torch_file_core(ckpt, safe_load=safe_load, device=device, return_metadata=return_metadata)

    comfy.utils.load_torch_file = _ro_load_torch_file

    import comfy.model_base as _model_base  # noqa: E402
    _base_load_model_weights = _model_base.BaseModel.load_model_weights

    def _load_model_weights_assign(self, sd, unet_prefix="", assign=False):
        """assign=True when the state dict is our read-only mapping: the parameter takes the mapped tensor itself
        (no copy into anonymous RAM); quantized layers (int8 convrot, fp8) keep the tensor in their QuantizedTensor
        the same way. The legacy loader's assign=False would copy every weight."""
        if not assign and sd and any(getattr(t, "_remiqora_ro", False) for t in sd.values()):
            assign = True
        return _base_load_model_weights(self, sd, unet_prefix, assign=assign)

    _model_base.BaseModel.load_model_weights = _load_model_weights_assign

    # Text encoder and VAE: the core loads their state dict with assign=self.patcher.is_dynamic() (False without
    # dynamic VRAM), so CLIP.load_sd copies the text encoder (15.7 GB, H3) and VAE.__init__ copies the VAE (5.2 GB,
    # H3) into anonymous RAM - the page file writes come back. With our read-only state dicts the encoder gets
    # can_assign_sd=True (what dynamic VRAM sets) and the VAE loads with assign=True for that one call.
    import comfy.sd as _csd  # noqa: E402
    _clip_load_sd = _csd.CLIP.load_sd

    def _ro_clip_load_sd(self, sd, full_model=False):
        if isinstance(sd, dict) and sd and any(getattr(t, "_remiqora_ro", False) for t in sd.values()):
            if full_model:
                return self.cond_stage_model.load_state_dict(sd, strict=False, assign=True)
            self.cond_stage_model.can_assign_sd = True
            for m in self.cond_stage_model.modules():
                m.can_assign_sd = True
            return self.cond_stage_model.load_sd(sd)
        return _clip_load_sd(self, sd, full_model=full_model)

    _csd.CLIP.load_sd = _ro_clip_load_sd

    _vae_init = _csd.VAE.__init__

    def _ro_vae_init(self, *args, **kwargs):
        sd = kwargs.get("sd", args[0] if args else None)
        if not (isinstance(sd, dict) and sd and any(getattr(t, "_remiqora_ro", False) for t in sd.values())):
            return _vae_init(self, *args, **kwargs)
        orig = torch.nn.Module.load_state_dict

        def _assign_load_state_dict(module, state_dict, strict=True, assign=False):
            return orig(module, state_dict, strict=strict, assign=True)

        torch.nn.Module.load_state_dict = _assign_load_state_dict
        try:
            return _vae_init(self, *args, **kwargs)
        finally:
            torch.nn.Module.load_state_dict = orig

    _csd.VAE.__init__ = _ro_vae_init

# the cache as the server sets it up (RAM pressure: the loaders' results - the models - stay between scenes). Its
# thresholds follow the memory profile (app/memory.py): the low and cpu profiles keep a small share of the RAM for the
# cache (5 %, 4 GB at most), so a 21 GB model streaming through 32 GB of RAM is not evicted by cached results; the
# high profile keeps the core's defaults (10 %, 10 GB at most).
if _OFFLOAD in ("low", "cpu"):
    _cache_ram, _cache_inactive = min(4.0, max(1.0, _RAM_GB * 0.05)), min(128.0, _RAM_GB * 0.5)
else:
    _cache_ram, _cache_inactive = min(10.0, max(2.0, _RAM_GB * 0.10)), min(128.0, _RAM_GB)
EXECUTOR = execution.PromptExecutor(SERVER, cache_type=execution.CacheType.RAM_PRESSURE,
                                    cache_args={"lru": 0, "ram": _cache_ram, "ram_inactive": _cache_inactive})
print(f"[remiqora] memory profile {_OFFLOAD}: RAM {_RAM_GB:.1f} GB, cache {_cache_ram:.1f} / {_cache_inactive:.1f} GB, "
      f"commit reserve {_COMMIT_RESERVE_GB:.2f} GB, args {' '.join(settings.get('args') or []) or 'default'}"
      f"{', weights mmap read-only + assign (UNET, text encoder, VAE)' if _RO_MMAP else ''}", flush=True)

work: "queue.Queue[dict]" = queue.Queue()


def read_stdin() -> None:
    """«Остановить» must reach us while a graph runs, so commands are read on their own thread."""
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("cmd") == "interrupt":
            mm.interrupt_current_processing(True)
        else:
            work.put(msg)
    work.put({"cmd": "exit"})


def run(msg: dict) -> None:
    pid, graph = msg["id"], msg["graph"]
    valid = asyncio.run(execution.validate_prompt(pid, graph, None))
    if not valid[0]:
        errors = [str((valid[1] or {}).get("message", ""))]
        for nid, ne in (valid[3] or {}).items():
            for e in ne.get("errors", []):
                errors.append(f"{ne.get('class_type', nid)}: {e.get('message')} {e.get('details', '')}".strip())
        emit("error", id=pid, message="ComfyUI не принял граф:\n" + "\n".join(x for x in errors if x))
        return
    mm.interrupt_current_processing(False)
    SERVER.last_prompt_id = pid
    EXECUTOR.execute(graph, pid, {"client_id": SERVER.client_id}, valid[2])
    kinds = [ev for ev, _ in EXECUTOR.status_messages]
    if "execution_interrupted" in kinds:
        emit("interrupted", id=pid)
    elif not EXECUTOR.success:
        data = next((d for ev, d in EXECUTOR.status_messages if ev == "execution_error"), {})
        emit("error", id=pid, message=f"{data.get('node_type')}: {str(data.get('exception_message', '')).strip()}")
    else:
        emit("done", id=pid, outputs=(EXECUTOR.history_result or {}).get("outputs", {}))
    if any(isinstance(n, dict) and n.get("class_type") == "RemiqoraUnload" for n in graph.values()):
        # The pass ahead's cached outputs go too: its cached CLIP object kept the text encoder alive after the unload
        # (measured 2026-12-20: 14.6 GB of mapped pages still resident beside the UNET).
        EXECUTOR.reset()
    gc.collect()
    mm.soft_empty_cache()


def main_loop() -> None:
    threading.Thread(target=read_stdin, daemon=True).start()
    emit("ready", comfy=comfy_root, pid=os.getpid())   # a venv's python.exe is a launcher: this is the real process
    while True:
        msg = work.get()
        cmd = msg.get("cmd")
        if cmd == "exit":
            return
        try:
            if cmd == "run":
                run(msg)
            elif cmd == "free":
                mm.unload_all_models()
                mm.free_memory(1e30, torch.device("cpu"))   # the core's unload_all_models() walks the GPU devices only
                EXECUTOR.reset()
                # h3nodes.STORE is kept (plan P3): the conditionings encoded ahead are small (0.4-20 MB each) and the
                # scenes after a pause or a model switch find them still there; RemiqoraH3Cond re-encodes without one
                gc.collect()
                mm.soft_empty_cache()
                emit("freed")
            elif cmd == "loras":
                emit("list", names=folder_paths.get_filename_list("loras"))
            elif cmd == "models":
                emit("list", names=folder_paths.get_filename_list(msg.get("kind", "diffusion_models")))
        except Exception as e:  # noqa: BLE001 - a failed scene must not kill the worker
            traceback.print_exc()
            emit("error", id=msg.get("id"), message=f"{type(e).__name__}: {e}")


main_loop()
