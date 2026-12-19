"""P2, the rest - the writer's low-profile settings and the P3 pipeline steps that need no GPU: the CPU writer's context
(8192), its quantized KV cache / flash attention / --no-mmap, the command llama-server is started with, LLM_KEEP_ALIVE
(settings key, the timer that stops the server, session), the writer running beside a loaded GPU model only when the free
RAM allows (memory.writer_parallel, llm.session, jobs.worker_for), STORE kept across the worker's free(), the unload
before the montage/RTX/RIFE (render.finish), the shorter worker stop (5 s) and the text-encoder pass flag.

    .venv/bin/python tools/test_p2llm.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, jobs, main, memory, settings, sysinfo  # noqa: E402
from app.engine import graphs  # noqa: E402
from app.engine.comfy import COMFY  # noqa: E402
from app.llm import client  # noqa: E402

failed = 0


def ok(cond, what: str) -> None:
    global failed
    print(("  ok   " if cond else "  FAIL ") + what)
    failed += 0 if cond else 1


LOW = memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="auto", budget=0, writer="auto", text_encoder="auto")
HIGH = memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="auto", budget=0, writer="auto", text_encoder="auto")
LOW16 = memory.resolve(vram_gb=8.0, ram_gb=16.0, offload="auto", budget=0, writer="auto", text_encoder="auto")
CPU = memory.resolve(vram_gb=4.0, ram_gb=32.0, offload="auto", budget=0, writer="auto", text_encoder="auto")

print("the CPU writer's context and options")
ok(LOW["writer_ctx"] == 8192 and LOW["writer_ngl"] == 0, "8 GB / 32 GB, low: -ngl 0 and the context halved to 8192")
ok(HIGH["writer_ctx"] == 16384 and HIGH["writer_ngl"] == 99, "16 GB / 62 GB, high: LLM_CTX 16384 and -ngl 99 as before")
ok(CPU["writer_ctx"] == 8192, "cpu profile: context 8192")
real_ctx = config.LLM_CTX
try:
    config.LLM_CTX = 32768
    ok(memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="auto", budget=0, writer="auto")["writer_ctx"] == 8192,
       "CPU writer: a larger LLM_CTX is still capped at 8192")
    ok(memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="auto", budget=0, writer="auto")["writer_ctx"] == 32768,
       "GPU writer keeps LLM_CTX as it is")
finally:
    config.LLM_CTX = real_ctx
real_help = memory._server_help
try:
    memory._server_help = lambda s: "--no-mmap      do not memory-map the model\n"   # an older llama.cpp build
    ok(memory.writer_args(LOW) == ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--no-mmap"],
       "low (32 GB), old build: -ctk q8_0 -ctv q8_0 -fa on --no-mmap")
    ok(memory.writer_args(HIGH) == [], "high (GPU writer): no extra options, the command as it was")
    ok(memory.writer_args(LOW16) == ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"],
       "16 GB of RAM: no --no-mmap (the page file stays in play)")
    ok(memory.writer_args(memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="high", writer="cpu"))
       == ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--no-mmap"], "a forced CPU writer in high gets them too")
    ok(memory.writer_args(memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="low", writer="split:20")) == [],
       "split:20 (layers on the card): the GPU command as it was")
    memory._server_help = lambda s: "  -lm,   --load-mode MODE   model loading mode (default: auto)\n  - none: no special loading mode\n"
    ok(memory.writer_args(LOW) == ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--load-mode", "none"],
       "low (32 GB), b11896+ (no --no-mmap in its help): --load-mode none instead")
    memory._server_help = lambda s: ""
    ok(memory.writer_args(LOW) == ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"],
       "low (32 GB), unreadable --help: no mmap option passed")
finally:
    memory._server_help = real_help

print("the writer's command reaches llama-server")
real_bin, real_log, real_profile = config.LLAMA_SERVER_BIN, config.LLM_LOG, memory.profile
real_popen, real_healthy, real_port = client.subprocess.Popen, client._healthy, client._port_open
seen: dict = {}


class FakeProc:
    def __init__(self, cmd, **kw):
        self.cmd, self.pid, self.returncode = cmd, 4242, None
        seen["cmd"] = cmd

    def poll(self):
        return None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0


tmp = tempfile.TemporaryDirectory()
try:
    bin_ = Path(tmp.name) / "llama-server"
    bin_.write_bytes(b"")
    config.LLAMA_SERVER_BIN, config.LLM_LOG = bin_, Path(tmp.name) / "llama.log"
    client.subprocess.Popen = FakeProc
    client._healthy = lambda: True
    client._port_open = lambda: False
    gguf = Path(tmp.name) / "fake.gguf"
    gguf.write_bytes(b"x" * 10)
    model = client.LlmModel(id="t/fake", name="fake", path=gguf, size_gb=0, mmproj=None, source="test")

    def start_with(prof):
        memory.profile = lambda: prof
        srv = client.LlamaServer()
        asyncio.run(srv.start(model))
        cmd = seen["cmd"]
        asyncio.run(srv.stop())
        return cmd

    cmd = start_with(LOW)
    ok(cmd[cmd.index("-c") + 1] == "8192" and cmd[cmd.index("-ngl") + 1] == "0", "low: llama-server gets -c 8192 -ngl 0")
    ok(cmd[cmd.index("-ctk") + 1] == "q8_0" and cmd[cmd.index("-ctv") + 1] == "q8_0"
       and cmd[cmd.index("-fa") + 1] == "on" and "--no-mmap" not in cmd and "--load-mode" not in cmd,
       "low: -ctk q8_0 -ctv q8_0 -fa on; an empty binary's --help cannot be read, so no mmap option")
    cmd = start_with(HIGH)
    ok(cmd[cmd.index("-c") + 1] == "16384" and cmd[cmd.index("-ngl") + 1] == "99" and "-ctk" not in cmd,
       "high: -c 16384 -ngl 99 and none of the CPU writer's options")
finally:
    client.subprocess.Popen, client._healthy, client._port_open = real_popen, real_healthy, real_port
    config.LLAMA_SERVER_BIN, config.LLM_LOG, memory.profile = real_bin, real_log, real_profile

print("the installed llama-server decides the no-mmap option")
real_run = memory.subprocess.run
try:
    launched: list = []

    class Help:
        def __init__(self, text: str) -> None:
            self.stdout = text.encode("utf-8")

    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "llama-server.exe"
        exe.write_bytes(b"MZ")
        memory._help_cache.clear()
        memory.subprocess.run = lambda *a, **k: (launched.append(a[0]) or Help("-lm, --load-mode MODE\n  - none: no special loading mode\n"))
        ok(memory.mmap_flag(exe) == ["--load-mode", "none"], "b11896+ (--load-mode in --help, no --no-mmap): --load-mode none")
        ok(memory.mmap_flag(exe) == ["--load-mode", "none"] and len(launched) == 1, "--help runs once: cached by path, size and mtime")
        memory._help_cache.clear()
        memory.subprocess.run = lambda *a, **k: (launched.append(a[0]) or Help("--no-mmap      do not memory-map the model\n"))
        ok(memory.mmap_flag(exe) == ["--no-mmap"], "an older llama.cpp (--no-mmap in --help): --no-mmap as before")
        memory._help_cache.clear()
        memory.subprocess.run = lambda *a, **k: Help("usage: llama-server [options]\n")
        ok(memory.mmap_flag(exe) == [], "--help with neither option: no flag passed")
        memory._help_cache.clear()

        def blocked(*a, **k):
            raise OSError("blocked")

        memory.subprocess.run = blocked
        ok(memory.mmap_flag(exe) == [], "--help that cannot run: no flag passed")
        ok(memory.mmap_flag(Path(d) / "missing.exe") == [], "a missing binary: no flag passed")
        memory._help_cache.clear()
finally:
    memory.subprocess.run = real_run

print("the writer beside a loaded GPU model")
ok(memory.writer_parallel(LOW, {"used": 2.0, "total": 32.0}, 21.0) is True, "30 GB free for a 21 GB model + 6 GB: allowed")
ok(memory.writer_parallel(LOW, {"used": 10.0, "total": 32.0}, 21.0) is False, "22 GB free (21 + 6 needed): not allowed")
ok(memory.writer_parallel(LOW, None, 21.0) is False, "RAM unknown: not allowed (the worker is freed as before)")
ok(memory.writer_parallel(HIGH, {"used": 1.0, "total": 62.0}, 21.0) is False, "GPU writer: never beside the model")
ok(memory.writer_parallel(LOW, {"used": 1.0, "total": 32.0}, 21.0, encode=True) is False,
   "text-encoder pass ahead running: not allowed")
ok(memory.writer_parallel(LOW, {"used": 1.0, "total": 32.0}, 0.0) is True, "nothing loaded (0 GB) with 31 GB free: allowed")

print("the session: free the worker, or keep it, and LLM_KEEP_ALIVE")
_ms = {"model": model}


class FakeServer:
    def __init__(self) -> None:
        self.calls: list = []

    async def start(self, m) -> None:
        self.calls.append("start")

    async def stop(self) -> None:
        self.calls.append("stop")

    def hold(self, s: int) -> None:
        self.calls.append(("hold", s))


real_find, real_server = client.find, client.SERVER
real_free, real_warm = COMFY.local.free, COMFY.local.warm
real_wp, real_fa, real_ka, real_eng = memory.writer_parallel, jobs.encoding_ahead, config.LLM_KEEP_ALIVE, config.ENGINE
real_prof2 = memory.profile   # the profile the room check reads: a GPU writer (no room), whatever this PC is
freed = {"n": 0}


async def fake_free() -> None:
    freed["n"] += 1
    COMFY.local.warm = False


try:
    config.ENGINE = "local"
    memory.profile = lambda: HIGH
    client.find = lambda model_id=None: model
    client.SERVER = FakeServer()
    COMFY.local.free = fake_free
    COMFY.local.warm = False
    client._depth.update(n=0, model=None)

    config.LLM_KEEP_ALIVE = 300
    freed["n"] = 0

    def run_session():
        async def go():
            async with client.session("t/fake") as c:
                return c is not None
        return asyncio.run(go())

    ok(run_session(), "a session runs")
    ok(client.SERVER.calls == ["start", ("hold", 300)], "LLM_KEEP_ALIVE=300: the server is kept, not stopped")
    ok(freed["n"] == 1, "the GPU worker is freed before the writer starts (no room or not the CPU writer)")

    client.SERVER.calls.clear()
    config.LLM_KEEP_ALIVE = 0
    run_session()
    ok(client.SERVER.calls == ["start", "stop"], "LLM_KEEP_ALIVE=0: stopped after the job, as before")

    client.SERVER.calls.clear()
    freed["n"] = 0
    memory.writer_parallel = lambda *a, **k: True
    config.LLM_KEEP_ALIVE = 0
    run_session()
    ok(freed["n"] == 0 and client.SERVER.calls == ["start", "stop"],
       "writer_parallel allows it: COMFY.free() is skipped, the writer runs beside the loaded model")

    client.SERVER.calls.clear()
    freed["n"] = 0
    memory.writer_parallel = real_wp
    jobs.encoding_ahead = lambda: True   # the pass ahead: the real writer_parallel(encode=True) says no
    run_session()
    ok(freed["n"] == 1, "the pass ahead running: the worker is freed (encoding_ahead from jobs)")
finally:
    client.find, client.SERVER = real_find, real_server
    COMFY.local.free, COMFY.local.warm = real_free, real_warm
    memory.writer_parallel, jobs.encoding_ahead, config.LLM_KEEP_ALIVE, config.ENGINE = real_wp, real_fa, real_ka, real_eng
    memory.profile = real_prof2
    client._depth.update(n=0, model=None)

print("the keep-alive timer")


class FakeLocal:
    def __init__(self, m) -> None:
        self.model, self.stops = m, 0

    @property
    def pid(self):
        return 4242 if self.model is not None else None

    async def stop(self) -> None:
        self.stops += 1
        self.model = None


async def keep_run(seconds: float, cancel: bool = False, swap: bool = False) -> int:
    w = client.Writer()
    fake = FakeLocal(model)
    w.local = fake
    w.hold(seconds)
    if cancel:
        w.cancel_hold()
    if swap:   # a new model replaced it: the old timer must not stop the new server
        fake.model = client.LlmModel(id="t/other", name="other", path=Path(tmp.name) / "other.gguf", size_gb=0, mmproj=None, source="test")
    await asyncio.sleep(0.05 if seconds <= 0.05 else 0.12)
    return fake.stops


ok(asyncio.run(keep_run(0.03)) == 1, "LLM_KEEP_ALIVE: the local server is stopped when the timer ends")
ok(asyncio.run(keep_run(30, cancel=True)) == 0, "stop() / a new job before the timer: the server stays (cancel_hold)")
ok(asyncio.run(keep_run(0.03, swap=True)) == 0, "another model loaded in between: the old timer does not stop it")

print("jobs.worker_for keeps the writer up only when the RAM allows")
real_need, real_ram, real_ensure = jobs._need_gb, sysinfo.ram, COMFY.local.ensure
real_folders, real_att, real_mem = getattr(COMFY.local, "folders", None), getattr(COMFY.local, "attention", None), getattr(COMFY.local, "memory", None)
real_model = COMFY.local.model
real_stop = client.SERVER
stops = {"n": 0}


class StopServer:
    async def stop(self) -> None:
        stops["n"] += 1


async def fake_ensure(*a, **k) -> None:
    return None


try:
    from app.engine.worker import model_folders
    memory.profile = lambda: LOW
    jobs._need_gb = lambda m: 21.0
    COMFY.local.ensure = fake_ensure
    COMFY.local.folders = model_folders()
    COMFY.local.attention = config.COMFY_ATTENTION
    COMFY.local.memory = memory.signature()
    COMFY.local.model = "h3"
    COMFY.local.warm = True
    client.SERVER = StopServer()
    sysinfo.ram = lambda: {"used": 1.0, "total": 32.0}
    job = jobs.Job(id="wf", params={})
    asyncio.run(jobs.worker_for(job, "h3"))
    ok(stops["n"] == 0, "31 GB free beside the loaded 21 GB model: the CPU writer is left running")
    sysinfo.ram = lambda: {"used": 20.0, "total": 32.0}
    asyncio.run(jobs.worker_for(job, "h3"))
    ok(stops["n"] == 1, "12 GB free: the writer is stopped before the GPU generation, as before")
finally:
    jobs._need_gb, sysinfo.ram, COMFY.local.ensure = real_need, real_ram, real_ensure
    COMFY.local.folders, COMFY.local.attention, COMFY.local.memory, COMFY.local.model = real_folders, real_att, real_mem, real_model
    COMFY.local.warm = real_warm
    client.SERVER, memory.profile = real_stop, real_profile

print("the LLM_KEEP_ALIVE setting")
KEYS = list(settings.KEYS)
REAL = {k: getattr(config, k) for k in KEYS}
REAL_FILE = settings.FILE
try:
    settings.FILE = Path(tmp.name) / "settings.json"
    ok("LLM_KEEP_ALIVE" in settings.KEYS and config.LLM_KEEP_ALIVE_CHOICES == (0, 60, 300, 900, 1800, 3600),
       "LLM_KEEP_ALIVE is a settings key with the choices 0 .. 60 min")
    asyncio.run(main.app_settings_post(main.SettingsPatch(values={"LLM_KEEP_ALIVE": 300})))
    ok(config.LLM_KEEP_ALIVE == 300 and json.loads(settings.FILE.read_text(encoding="utf-8")).get("LLM_KEEP_ALIVE") == 300,
       "saved and applied at once")
    view = main.app_settings_get()
    ok(view["writer"]["keep_alive"] == 300 and view["writer"]["keep_alive_choices"] == list(config.LLM_KEEP_ALIVE_CHOICES)
       and view["memory"]["profile"]["writer_ctx"] == memory.profile()["writer_ctx"]
       and view["memory"]["profile"]["writer_ctx"] in (8192, config.LLM_CTX),
       "the settings page shows it and the writer's effective context")
    try:
        asyncio.run(main.app_settings_post(main.SettingsPatch(values={"LLM_KEEP_ALIVE": 9999})))
        ok(False, "LLM_KEEP_ALIVE=9999 is refused")
    except Exception as e:   # HTTPException 400
        ok(getattr(e, "status_code", 0) == 400, "LLM_KEEP_ALIVE=9999 is refused")
    asyncio.run(main.app_settings_post(main.SettingsPatch(values={"LLM_KEEP_ALIVE": ""})))
    ok("LLM_KEEP_ALIVE" not in json.loads(settings.FILE.read_text(encoding="utf-8"))
       and config.LLM_KEEP_ALIVE == settings.DEFAULTS["LLM_KEEP_ALIVE"], "an empty value drops it back to .env / 0")
finally:
    settings.FILE = REAL_FILE
    for k, v in REAL.items():
        setattr(config, k, v)

print("the writer beside the GPU: the pass flag")
ok(jobs.encoding_ahead() is False, "no pass ahead at rest")

print("P3: STORE kept across free()")
h3src = (ROOT / "app/engine/h3worker.py").read_text(encoding="utf-8")
free_block = h3src.split('elif cmd == "free":', 1)[1].split('elif cmd == "loras":', 1)[0]
ok("STORE.clear" not in free_block and "emit(\"freed\")" in free_block,
   "h3worker's free unloads the models and keeps h3nodes.STORE (the pass ahead survives a pause / model switch)")

print("P3: unload before the montage / RTX / RIFE")
rsrc = (ROOT / "app/render.py").read_text(encoding="utf-8")
fin = rsrc.split("async def finish(", 1)[1].split("async def run(", 1)[0]
ok("await pauses._unload()" in fin and fin.index("await pauses._unload()") < fin.index("asyncio.to_thread(edit.render"),
   "render.finish unloads the models (COMFY.free + restart when bloated) before the montage and post.finish")

print("P3: worker stop timeout and the pass ahead's flag")
wsrc = (ROOT / "app/engine/worker.py").read_text(encoding="utf-8")
ok("p.wait, 5" in wsrc and "p.wait, 10" not in wsrc, "Worker.stop waits 5 s (was 10 s) for the worker to leave")

g1 = graphs.scene("a woman under a street lamp", 960, 544, 124, 1, "x")
g2 = graphs.scene("a man on a rainy bridge", 960, 544, 124, 2, "x")
seen_ahead: dict = {}
real_run, real_engine, real_ahead = COMFY.local.run, jobs.engine, config.H3_TE_AHEAD
real_kept, real_warm2 = set(jobs.KEPT), COMFY.local.warm


async def fake_run(graph, on_node, on_progress):
    seen_ahead["ahead"] = jobs.encoding_ahead()
    return {}


async def no_engine(*a, **k):
    return []


try:
    COMFY.local.run = fake_run
    jobs.engine = no_engine
    config.H3_TE_AHEAD = True
    COMFY.local.warm = True
    jobs.KEPT.clear()
    n = asyncio.run(jobs.encode_ahead(jobs.Job(id="p3", params={}), [g1, g2]))
    ok(n == 2 and seen_ahead.get("ahead") is True,
       "during encode_ahead, jobs.encoding_ahead() is True (the writer keeps out)")
    ok(jobs.encoding_ahead() is False and COMFY.local.warm is False, "after it: flag cleared, the worker marked cold")
finally:
    COMFY.local.run, jobs.engine, config.H3_TE_AHEAD = real_run, real_engine, real_ahead
    jobs.KEPT.clear()
    jobs.KEPT.update(real_kept)
    COMFY.local.warm = real_warm2

print("the wiring and the texts")
csrc = (ROOT / "app/llm/client.py").read_text(encoding="utf-8")
ok("*memory.writer_args()" in csrc and "memory.writer_ctx()" in csrc and "memory.writer_parallel(" in csrc,
   "llama-server gets writer_ctx / writer_args; the session asks memory.writer_parallel")
ok("def encoding_ahead" in (ROOT / "app/jobs.py").read_text(encoding="utf-8")
   and "memory.writer_parallel(" in (ROOT / "app/jobs.py").read_text(encoding="utf-8"),
   "jobs: the pass flag and the parallel check in worker_for")
ok("LLM_KEEP_ALIVE" in (ROOT / "frontend/src/components/SettingsGeneral.vue").read_text(encoding="utf-8"),
   "the writer's card on the settings page has the keep-alive select")
loc = (ROOT / "frontend/src/locales/settings.ts").read_text(encoding="utf-8")
ok(loc.count("keepAlive:") == 2 and loc.count("keepAliveNote:") == 2, "the texts are there in Russian and English")
env = (ROOT / ".env.example").read_text(encoding="utf-8")
ok("LLM_KEEP_ALIVE" in env, ".env.example documents LLM_KEEP_ALIVE")

print("FAILED" if failed else "all ok")
sys.exit(1 if failed else 0)
