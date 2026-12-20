"""The memory profile of plan P1, without a GPU: the 8 GB / 32 GB machine against the studio's 16 GB / 62 GB target,
the worker's options, the writer's -ngl, the RAM thresholds, the settings keys and the wiring of the modules.

    .venv\\Scripts\\python.exe tools\\test_memory.py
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
from app.engine.comfy import COMFY  # noqa: E402

failed = 0


def ok(cond, what: str) -> None:
    global failed
    print(("  ok   " if cond else "  FAIL ") + what)
    failed += 0 if cond else 1


EIGHT = memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="auto", budget=0, writer="auto")
SIXTEEN = memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="auto", budget=0, writer="auto")
FULL = {"--lowvram", "--novram", "--cpu", "--highvram", "--gpu-only", "--reserve-vram", "--disable-dynamic-vram",
        "--disable-pinned-memory", "--cache-none"}


def args_of(prof: dict, supported=FULL, user=()) -> list[str]:
    return memory.worker_args(prof, supported=set(supported), user_args=list(user))


print("the 8 GB / 32 GB machine")
ok(EIGHT["offload"] == "low", "auto with 8 GB of video memory picks the low profile")
ok(EIGHT["vram_budget_gb"] == 8.0 and EIGHT["reserve_vram_gb"] == 1.0, "budget 8 GB, 1 GB reserved for the system")
ok(EIGHT["writer_device"] == "cpu" and EIGHT["writer_ngl"] == 0, "the writer runs in the 32 GB of RAM (-ngl 0)")
ok(EIGHT["worker_ram_share"] == 0.35, "the worker may hold 35 % of the RAM after free() before it is restarted")
ok(EIGHT["ram_gb"] == 32.0 and EIGHT["vram_gb"] == 8.0, "the profile keeps what was detected")
ok(args_of(EIGHT) == ["--disable-dynamic-vram", "--lowvram", "--disable-pinned-memory", "--reserve-vram", "1"],
   "low: --lowvram, --disable-pinned-memory (plan P7) and --reserve-vram 1")
ok(EIGHT["ro_mmap"] and EIGHT["tiled_decode"] and not SIXTEEN["ro_mmap"] and not SIXTEEN["tiled_decode"],
   "plan P7: read-only weights mmap and tiled decode in low/cpu, off in high")

print("the studio's 16 GB / 62 GB target")
ok(SIXTEEN["offload"] == "high", "auto with 16 GB keeps the high profile (as before)")
ok(SIXTEEN["reserve_vram_gb"] == 0.0, "high reserves no extra video memory")
ok(SIXTEEN["writer_device"] == "gpu" and SIXTEEN["writer_ngl"] == 99, "the writer stays on the GPU (-ngl 99)")
ok(SIXTEEN["worker_ram_share"] == 0.55, "the worker may hold 55 % of 62 GB after free()")
ok(args_of(SIXTEEN) == ["--disable-dynamic-vram"], "high: only --disable-dynamic-vram, as before")

print("the boundaries")
ok(memory.resolve(vram_gb=5.9, ram_gb=32.0, offload="auto", budget=0, writer="auto")["offload"] == "cpu", "5.9 GB: cpu")
ok(memory.resolve(vram_gb=6.0, ram_gb=32.0, offload="auto", budget=0, writer="auto")["offload"] == "low", "6 GB: low")
ok(memory.resolve(vram_gb=11.9, ram_gb=32.0, offload="auto", budget=0, writer="auto")["offload"] == "low", "11.9 GB: low")
ok(memory.resolve(vram_gb=12.0, ram_gb=32.0, offload="auto", budget=0, writer="auto")["offload"] == "high", "12 GB: high")
NOCARD = memory.resolve(vram_gb=None, ram_gb=None, offload="auto", budget=0, writer="auto")
ok(NOCARD["offload"] == "high" and NOCARD["vram_budget_gb"] is None and NOCARD["reserve_vram_gb"] == 0.0,
   "no card seen: high, as before")
ok(NOCARD["writer_device"] == "gpu" and NOCARD["worker_ram_share"] == 0.5, "no RAM/card figures: the old half, gpu writer")
SMALL = memory.resolve(vram_gb=4.0, ram_gb=32.0, offload="auto", budget=0, writer="auto")
ok(SMALL["offload"] == "cpu" and SMALL["writer_device"] == "cpu", "4 GB: cpu profile and a CPU writer")
ok(args_of(SMALL) == ["--disable-dynamic-vram", "--novram", "--disable-pinned-memory", "--reserve-vram", "1"],
   "cpu: --novram, --disable-pinned-memory and --reserve-vram 1")

print("explicit settings")
ok(memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="high", budget=0, writer="auto")["writer_device"] == "gpu",
   "forced high on an 8 GB card: the writer goes back to the GPU")
ok(memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="low", budget=0, writer="auto")["writer_device"] == "cpu",
   "forced low on a 16 GB card: a CPU writer and 1.5 GB reserve")
ok(memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="low", budget=0, writer="auto")["reserve_vram_gb"] == 1.5,
   "low above 12 GB of budget: 1.5 GB reserved")
ok(memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="high", budget=0, writer="cpu")["writer_ngl"] == 0, "writer cpu: -ngl 0")
SPLIT = memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="auto", budget=0, writer="split:20")
ok(SPLIT["writer_device"] == "split" and SPLIT["writer_ngl"] == 20, "writer split:20: -ngl 20")
BUDGET = memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="auto", budget=7.5, writer="auto")
ok(BUDGET["vram_budget_gb"] == 7.5 and BUDGET["reserve_vram_gb"] == 1.0, "VRAM_BUDGET_GB 7.5 is used")
ok(memory.writer_device_ok("auto") and memory.writer_device_ok("split:0") and memory.writer_device_ok("split:999"),
   "writer device: auto, gpu, cpu, split:0..999")
ok(not memory.writer_device_ok("metal") and not memory.writer_device_ok("split:1000") and not memory.writer_device_ok(""),
   "writer device: anything else is refused")

print("the worker's options")
ok(args_of(EIGHT, supported={"--reserve-vram"}) == ["--reserve-vram", "1"], "options the core doesn't know are not passed")
ok(args_of(EIGHT, supported=set()) == [], "a core whose cli_args.py can't be read starts as before")
ok(args_of(EIGHT, user=["--reserve-vram", "1.5"]) == ["--disable-dynamic-vram", "--lowvram", "--disable-pinned-memory"],
   "COMFY_ARGS --reserve-vram wins")
ok(args_of(EIGHT, user=["--highvram"]) == ["--disable-dynamic-vram", "--disable-pinned-memory", "--reserve-vram", "1"],
   "COMFY_ARGS --highvram: no --lowvram beside it (mutually exclusive)")
ok(args_of(EIGHT, user=["--disable-dynamic-vram", "--lowvram", "--disable-pinned-memory"]) == ["--reserve-vram", "1"],
   "no option is passed twice")
ok(args_of(SMALL, supported={"--disable-dynamic-vram", "--cpu", "--reserve-vram"}) == ["--disable-dynamic-vram", "--cpu", "--reserve-vram", "1"],
   "cpu mode falls back to --cpu when the core has no --novram")

tmpdir = tempfile.TemporaryDirectory()
try:
    fake = Path(tmpdir.name) / "cli_args.py"
    fake.write_text('parser.add_argument("--lowvram", action="store_true")\nparser.add_argument("--reserve-vram", type=float)\n', encoding="utf-8")
    ok(memory.core_flags(fake) == {"--lowvram", "--reserve-vram"}, "core_flags reads the installed core's cli_args.py")
    ok(memory.core_flags(Path(tmpdir.name) / "missing.py") == set(), "missing cli_args.py: no options")

    print("the RAM thresholds")
    ok([memory.worker_ram_share(x) for x in (16, 32, 36, 37, 47, 48, 62, None)] == [0.35, 0.35, 0.35, 0.5, 0.5, 0.55, 0.55, 0.5],
       "worker_ram_share: 0.35 up to 36 GB, 0.5 to 47, 0.55 from 48, 0.5 unknown")

    class Proc:
        pid = 4321

        @staticmethod
        def poll():
            return None

    real_ram, real_pram, real_engine, real_proc = sysinfo.ram, sysinfo.process_ram, config.ENGINE, COMFY.proc
    try:
        config.ENGINE = "local"
        COMFY.proc = Proc()
        sysinfo.ram = lambda: {"used": 20.0, "total": 32.0}
        for held, want in ((12.0, True), (11.0, False), (5.0, False)):
            sysinfo.process_ram = lambda pid, h=held: h
            ok(jobs._worker_bloated() is want, f"32 GB: worker holding {held} GB after free() -> restart {want}")
        sysinfo.ram = lambda: {"used": 20.0, "total": 12.0}
        sysinfo.process_ram = lambda pid: 5.0
        ok(jobs._worker_bloated() is True, "12 GB of RAM (share 0.35 -> 4.2 GB): 5 GB held -> restart")
    finally:
        sysinfo.ram, sysinfo.process_ram, config.ENGINE, COMFY.proc = real_ram, real_pram, real_engine, real_proc

    print("the settings keys")
    KEYS = list(settings.KEYS)
    REAL = {k: getattr(config, k) for k in KEYS}
    REAL_FILE = settings.FILE
    settings.FILE = Path(tmpdir.name) / "settings.json"
    try:
        asyncio.run(main.app_settings_post(main.SettingsPatch(values={"OFFLOAD_MODE": "low", "WRITER_DEVICE": "cpu", "VRAM_BUDGET_GB": 7.5})))
        saved = json.loads(settings.FILE.read_text(encoding="utf-8"))
        ok(saved.get("OFFLOAD_MODE") == "low" and saved.get("WRITER_DEVICE") == "cpu" and saved.get("VRAM_BUDGET_GB") == 7.5,
           "saved under OFFLOAD_MODE, WRITER_DEVICE, VRAM_BUDGET_GB")
        ok(config.OFFLOAD_MODE == "low" and config.WRITER_DEVICE == "cpu" and config.VRAM_BUDGET_GB == 7.5, "applied at once")
        view = main.app_settings_get()["memory"]
        ok({"detected", "profile", "values", "defaults", "own", "offload_modes", "writer_modes", "worker_args"} <= set(view),
           "the settings page gets the memory view")
        ok(view["values"]["OFFLOAD_MODE"] == "low" and view["own"]["OFFLOAD_MODE"] and view["offload_modes"] == list(memory.OFFLOAD_MODES),
           "values, own flags and the mode choices")
        ok(view["profile"]["writer_ngl"] == 0 and view["profile"]["offload"] in memory.OFFLOAD_MODES, "the resolved profile")
        ok(isinstance(view["worker_args"], list), "the worker options of the profile are shown")
        config.OFFLOAD_MODE, config.WRITER_DEVICE, config.VRAM_BUDGET_GB = "auto", "auto", 0.0
        settings.apply(settings.saved())
        ok(config.OFFLOAD_MODE == "low" and config.WRITER_DEVICE == "cpu" and config.VRAM_BUDGET_GB == 7.5, "a restart reads the saved values")
        for bad in ({"OFFLOAD_MODE": "turbo"}, {"WRITER_DEVICE": "metal"}, {"VRAM_BUDGET_GB": 300}, {"VRAM_BUDGET_GB": -1}):
            try:
                asyncio.run(main.app_settings_post(main.SettingsPatch(values=bad)))
                ok(False, f"{bad} is refused")
            except Exception as e:   # HTTPException 400
                ok(getattr(e, "status_code", 0) == 400, f"{bad} is refused")
        asyncio.run(main.app_settings_post(main.SettingsPatch(values={"WRITER_DEVICE": "split:20"})))
        ok(config.WRITER_DEVICE == "split:20" and main.app_settings_get()["memory"]["profile"]["writer_ngl"] == 20,
           "WRITER_DEVICE split:20 is accepted and reaches the profile")
        asyncio.run(main.app_settings_post(main.SettingsPatch(values={"OFFLOAD_MODE": ""})))
        ok("OFFLOAD_MODE" not in json.loads(settings.FILE.read_text(encoding="utf-8")) and config.OFFLOAD_MODE == settings.DEFAULTS["OFFLOAD_MODE"],
           "an empty value drops the key back to .env / auto")
    finally:
        settings.FILE = REAL_FILE
        for k, v in REAL.items():
            setattr(config, k, v)

    print("the wiring")
    src = {name: (ROOT / name).read_text(encoding="utf-8") for name in (
        "app/engine/worker.py", "app/engine/h3worker.py", "app/jobs.py", "app/picture.py", "app/llm/client.py", "app/pauses.py")}
    ok("memory.worker_args(mem)" in src["app/engine/worker.py"] and "memory.signature(mem)" in src["app/engine/worker.py"],
       "worker.py passes the profile's options and its signature")
    h3 = src["app/engine/h3worker.py"]
    argv_block = h3.split("sys.argv = [", 1)[1].split("import comfy.options", 1)[0]
    ok('"--disable-dynamic-vram"' not in argv_block, "h3worker.py no longer forces --disable-dynamic-vram itself")
    ok("_OFFLOAD in (\"low\", \"cpu\")" in h3 and "_COMMIT_RESERVE_GB" in h3 and "memory profile" in h3, "h3worker.py sizes its cache and commit reserve from the profile")
    ok('memory.worker_ram_share(ram["total"])' in src["app/jobs.py"], "jobs.py: the bloated-worker threshold follows the RAM")
    ok('memory.worker_ram_share(ram["total"])' in src["app/pauses.py"], "pauses.py: the same threshold for the pause")
    ok("jobs.worker_for(job, MODEL)" in src["app/picture.py"] and "jobs.worker_for(job, EDIT_MODEL)" in src["app/picture.py"],
       "picture.py uses the shared worker rules (no second engine logic)")
    ok('ngl = memory.profile()["writer_ngl"]' in src["app/llm/client.py"] and '"-ngl", str(ngl)' in src["app/llm/client.py"],
       "llama-server gets -ngl from the profile")
    ok("memory.signature()" in src["app/jobs.py"], "jobs.worker_for restarts the worker when the profile changes")
finally:
    tmpdir.cleanup()

print("FAILED" if failed else "all ok")
sys.exit(1 if failed else 0)
