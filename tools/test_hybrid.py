"""P2, the explicit GPU / CPU split without a GPU: the text encoders' device in every graph (the low profile puts
them in the RAM), the unload after the pass ahead (RemiqoraUnload, STORE kept), the load guard before weights load
(memory.load_check + jobs._guard_load), the TEXT_ENCODER_DEVICE setting and the wiring of the modules.

    .venv\\Scripts\\python.exe tools\\test_hybrid.py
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
from app.engine import graphs, other_graphs  # noqa: E402
from app.engine.comfy import COMFY, EngineError  # noqa: E402

failed = 0


def ok(cond, what: str) -> None:
    global failed
    print(("  ok   " if cond else "  FAIL ") + what)
    failed += 0 if cond else 1


LOW = memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="auto", budget=0, writer="auto", text_encoder="auto")
HIGH = memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="auto", budget=0, writer="auto", text_encoder="auto")
CPU = memory.resolve(vram_gb=4.0, ram_gb=32.0, offload="auto", budget=0, writer="auto", text_encoder="auto")

print("the text encoder's device")
ok(LOW["text_encoder_device"] == "cpu", "8 GB / 32 GB, low: the text encoder runs on the CPU")
ok(HIGH["text_encoder_device"] == "default", "16 GB / 62 GB, high: as before (the GPU's default)")
ok(CPU["text_encoder_device"] == "cpu", "cpu profile: the text encoder on the CPU")
ok(memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="low", text_encoder="gpu")["text_encoder_device"] == "default",
   "TEXT_ENCODER_DEVICE=gpu wins in the low profile")
ok(memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="high", text_encoder="cpu")["text_encoder_device"] == "cpu",
   "TEXT_ENCODER_DEVICE=cpu wins in the high profile")
ok(memory.text_encoder_ok("auto") and memory.text_encoder_ok("gpu") and memory.text_encoder_ok("cpu")
   and not memory.text_encoder_ok("metal"), "text_encoder_ok: auto, gpu, cpu only")

real_offload, real_te = config.OFFLOAD_MODE, config.TEXT_ENCODER_DEVICE
try:
    config.TEXT_ENCODER_DEVICE = "auto"
    config.OFFLOAD_MODE = "low"
    ok(graphs.text_encoder("qwen.safetensors", "minimax")["inputs"]["device"] == "cpu",
       "CLIPLoader (H3, LTX 2.5, WAN, Krea 2, FLUX.2) asks for cpu in the low profile")
    ok(other_graphs._ltx23_loaders("te")["te"]["inputs"]["device"] == "cpu", "LTXAVTextEncoderLoader asks for cpu in the low profile")
    config.OFFLOAD_MODE = "high"
    ok(graphs.text_encoder("qwen.safetensors", "minimax")["inputs"]["device"] == "default", "high: CLIPLoader stays default")
    ok(other_graphs._ltx23_loaders("te")["te"]["inputs"]["device"] == "default", "high: LTXAVTextEncoderLoader stays default")
    config.OFFLOAD_MODE = "auto"
    config.TEXT_ENCODER_DEVICE = "cpu"
    ok(graphs.text_encoder("qwen.safetensors", "minimax")["inputs"]["device"] == "cpu", "forced cpu: every graph asks for cpu")
finally:
    config.OFFLOAD_MODE, config.TEXT_ENCODER_DEVICE = real_offload, real_te

print("plan P7: read-only weights mmap and tiled decode")
ok(LOW["ro_mmap"] is True and CPU["ro_mmap"] is True and HIGH["ro_mmap"] is False,
   "ro_mmap: on in low and cpu, off in high (as before)")
ok(LOW["tiled_decode"] is True and CPU["tiled_decode"] is True and HIGH["tiled_decode"] is False,
   "tiled_decode: on in low and cpu, off in high")
real_ro, real_tiled = config.WEIGHTS_MMAP, config.TILED_DECODE
try:
    config.WEIGHTS_MMAP = "off"
    ok(memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="low")["ro_mmap"] is False, "WEIGHTS_MMAP=off turns the mmap loader off")
    config.WEIGHTS_MMAP = "on"
    ok(memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="high")["ro_mmap"] is True, "WEIGHTS_MMAP=on in the high profile too")
    config.WEIGHTS_MMAP = "auto"
    config.TILED_DECODE = "off"
    ok(memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="low")["tiled_decode"] is False, "TILED_DECODE=off: plain VAEDecode")
    config.TILED_DECODE = "on"
    ok(memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="high")["tiled_decode"] is True, "TILED_DECODE=on in the high profile too")
    config.TILED_DECODE = "auto"
    config.OFFLOAD_MODE = "low"
    h3g = graphs.scene("a", 960, 544, 124, 1, "x")
    ok(h3g[graphs.DECODE]["class_type"] == "VAEDecodeTiled" and h3g[graphs.DECODE]["inputs"]["tile_size"] == 512
       and h3g[graphs.ADECODE]["class_type"] == "VAEDecodeAudio",
       "H3 graph in low: VAEDecodeTiled for the video (tile_size 512), the audio decode unchanged")
    wg = other_graphs.wan("a", 832, 480, 81, 1, "x")
    ok(wg["decode"]["class_type"] == "VAEDecodeTiled" and wg["decode"]["inputs"]["overlap"] == 64, "WAN graph in low: VAEDecodeTiled")
    config.OFFLOAD_MODE = "high"
    h3h = graphs.scene("a", 960, 544, 124, 1, "x")
    ok(h3h[graphs.DECODE]["class_type"] == "VAEDecode" and other_graphs.wan("a", 832, 480, 81, 1, "x")["decode"]["class_type"] == "VAEDecode",
       "high: plain VAEDecode, as before")
finally:
    config.WEIGHTS_MMAP, config.TILED_DECODE, config.OFFLOAD_MODE = real_ro, real_tiled, real_offload

print("the release after the pass ahead")
g1 = graphs.scene("a woman under a street lamp", 960, 544, 124, 1, "x")
g2 = graphs.scene("a man on a rainy bridge", 960, 544, 124, 2, "x")
keys = list(dict.fromkeys(k for k in map(graphs.te_key, [g1, g2]) if k))
g = jobs.ahead_graph([g1, g2], keys)
keeps = [n for n, v in g.items() if v["class_type"] == "RemiqoraKeep"]
unloads = [n for n, v in g.items() if v["class_type"] == "RemiqoraUnload"]
ok(len(keeps) == 2 and len(unloads) == 1, "two scenes: two RemiqoraKeep and ONE RemiqoraUnload in the pass-ahead graph")
ok(g["te_unload"]["inputs"]["conditioning"] == [keeps[-1], 0], "the unload node is linked after the last keep (it runs last)")
ok(jobs.ahead_graph([g1, g2], list(dict.fromkeys(k for k in map(graphs.te_key, [g1, g1]) if k))).get("te_unload") is not None,
   "the same scene twice still gets an unload node (once)")
ok("RemiqoraUnload" in Path(ROOT / "app/engine/h3nodes.py").read_text(encoding="utf-8").split("NODE_CLASS_MAPPINGS", 1)[1],
   "RemiqoraUnload is registered in the worker's nodes")
h3n = (ROOT / "app/engine/h3nodes.py").read_text(encoding="utf-8")
keep_src = h3n.split("class RemiqoraKeep", 1)[1].split("class RemiqoraUnload", 1)[0]
unload_src = h3n.split("class RemiqoraUnload", 1)[1].split("class RemiqoraH3Cond", 1)[0]
ok('RETURN_TYPES = ("CONDITIONING",)' in keep_src and "return (conditioning,)" in keep_src, "RemiqoraKeep returns its conditioning (the link to the unload)")
ok("mm.unload_all_models()" in unload_src and "soft_empty_cache()" in unload_src, "RemiqoraUnload unloads the models and empties the cache")
ok("STORE.clear" not in unload_src and "STORE.pop" not in unload_src, "RemiqoraUnload keeps STORE (the conditionings encoded ahead survive)")
jsrc = (ROOT / "app/jobs.py").read_text(encoding="utf-8")
enc_src = jsrc.split("async def encode_ahead", 1)[1].split("def ahead_graph", 1)[0]
ok("g = ahead_graph(scene_graphs, keys)" in enc_src and "COMFY.warm = False" in enc_src,
   "encode_ahead builds the graph with the unload and marks the worker cold (no model left in it)")

print("the load guard's numbers")
V8 = {"used": 1.0, "total": 8.0}
C32_ENOUGH = {"limit": 64.0, "avail": 50.0, "used": 14.0, "pagefile": 32.0}
C32_SHORT = {"limit": 64.0, "avail": 30.0, "used": 34.0, "pagefile": 32.0}
C32_TIGHT = {"limit": 64.0, "avail": 20.0, "used": 44.0, "pagefile": 32.0}   # low with ro_mmap needs 23.6 GB
c = memory.load_check(21.0, LOW, V8, C32_ENOUGH)
ok(c["ok"] and c["vram_need_gb"] == 1.5 and c["commit_need_gb"] == 23.6,
   "8 GB / 32 GB, H3 21 GB: 1.5 GB free VRAM and 23.6 GB commit (plan P7: read-only mmap + assign, no 2x, no copy)")
c = memory.load_check(21.0, LOW, V8, C32_TIGHT)
ok(not c["ok"] and c["problems"] == ["commit"], "20 GB commit free: refused (commit), not a crash")
c = memory.load_check(21.0, LOW, {"used": 7.0, "total": 8.0}, C32_ENOUGH)
ok(not c["ok"] and c["problems"] == ["vram"], "1 GB free of an 8 GB card in low: refused (vram)")
c = memory.load_check(21.0, LOW, {"used": 7.0, "total": 8.0}, C32_TIGHT)
ok(c["problems"] == ["vram", "commit"], "both short: both problems named")
c = memory.load_check(21.0, HIGH, {"used": 3.0, "total": 16.0}, {"limit": 64.0, "avail": 50.0})
ok(c["ok"] and c["vram_need_gb"] == 8.0, "16 GB high, H3 21 GB: 8 GB free VRAM is enough (min(21, half of 16))")
c = memory.load_check(21.0, HIGH, {"used": 10.0, "total": 16.0}, {"limit": 64.0, "avail": 50.0})
ok(not c["ok"] and c["problems"] == ["vram"], "16 GB high with 6 GB free: refused (a game holds the card)")
c = memory.load_check(21.0, HIGH, {"used": 3.0, "total": 16.0}, {"limit": 64.0, "avail": 40.0})
ok(c["commit_need_gb"] == 47.0 and c["problems"] == ["commit"], "16 GB / 62 GB: the commit reserve is 8 % (47 GB needed for 21 GB)")
c = memory.load_check(6.0, CPU, {"used": 3.5, "total": 4.0}, None)
ok(not c["ok"] and c["problems"] == ["vram"] and c["vram_need_gb"] == 1.0, "cpu profile on 4 GB: 0.5 GB free is under the 1 GB reserve")
ok(memory.load_check(21.0, LOW, None, None)["ok"], "no card / no commit figure (another OS): nothing to check")
ok(memory.load_check(0.0, LOW, None, C32_SHORT)["ok"], "no weight file found: the guard stays out (weights_missing says it)")

print("the guard in jobs.worker_for")
real_need, real_vram, real_commit, real_engine = jobs._need_gb, sysinfo.vram, sysinfo.commit, config.ENGINE
real_warm, real_profile = getattr(COMFY, "warm", False), memory.profile
try:
    jobs._need_gb = lambda model: 21.0
    memory.profile = lambda: LOW   # the guard reads the profile: this test is the 8 GB / 32 GB machine
    config.ENGINE = "local"
    COMFY.warm = False
    job = jobs.Job(id="guard", params={})
    sysinfo.vram = lambda force=False: {"used": 1.0, "total": 8.0}
    sysinfo.commit = lambda: C32_TIGHT
    try:
        asyncio.run(jobs._guard_load(job, "h3"))
        ok(False, "short commit: the guard refuses")
    except EngineError as e:
        ok("23.6" in str(e) and "20" in str(e) and ("page file" in str(e) or "файл подкачки" in str(e)),
           "short commit: a clear message (23.6 GB needed, 20 GB free, page file hint)")
    sysinfo.vram = lambda force=False: {"used": 7.5, "total": 8.0}
    sysinfo.commit = lambda: C32_ENOUGH
    try:
        asyncio.run(jobs._guard_load(job, "h3"))
        ok(False, "low free VRAM: the guard refuses")
    except EngineError as e:
        ok("1.5" in str(e) and "0.5" in str(e) and ("video memory" in str(e) or "видеопамяти" in str(e)),
           "low free VRAM: a clear message (1.5 GB needed, 0.5 GB free)")
    # warm worker, something still held: free() is asked first, then the check passes
    calls = []

    async def fake_free():
        calls.append("free")
        COMFY.warm = False
        sysinfo.commit = lambda: C32_ENOUGH
        sysinfo.vram = lambda force=False: {"used": 1.0, "total": 8.0}

    real_free = COMFY.local.free
    COMFY.local.free = fake_free
    try:
        COMFY.warm = True
        sysinfo.vram = lambda force=False: {"used": 1.0, "total": 8.0}
        sysinfo.commit = lambda: C32_TIGHT
        asyncio.run(jobs._guard_load(job, "h3"))
        ok(calls == ["free"], "a warm worker is asked to free() first, then the load goes on")
    finally:
        COMFY.local.free = real_free
    sysinfo.vram = lambda force=False: {"used": 1.0, "total": 8.0}
    sysinfo.commit = lambda: C32_ENOUGH
    asyncio.run(jobs._guard_load(job, "h3"))
    ok(True, "enough room: the guard lets the load through")
    ok('await _guard_load(job, model)' in jsrc and 'if config.ENGINE == "local" and not getattr(COMFY, "warm", False):' in jsrc,
       "worker_for calls the guard when the worker is not warm for the model")
    ok("def vram(force: bool = False)" in (ROOT / "app/sysinfo.py").read_text(encoding="utf-8"), "sysinfo.vram can take a fresh reading")
finally:
    jobs._need_gb, sysinfo.vram, sysinfo.commit, config.ENGINE = real_need, real_vram, real_commit, real_engine
    memory.profile = real_profile
    COMFY.warm = real_warm

print("the TEXT_ENCODER_DEVICE setting")
KEYS = list(settings.KEYS)
REAL = {k: getattr(config, k) for k in KEYS}
REAL_FILE = settings.FILE
tmpdir = tempfile.TemporaryDirectory()
settings.FILE = Path(tmpdir.name) / "settings.json"
try:
    asyncio.run(main.app_settings_post(main.SettingsPatch(values={"TEXT_ENCODER_DEVICE": "cpu"})))
    ok(json.loads(settings.FILE.read_text(encoding="utf-8")).get("TEXT_ENCODER_DEVICE") == "cpu" and config.TEXT_ENCODER_DEVICE == "cpu",
       "saved and applied at once")
    view = main.app_settings_get()["memory"]
    ok(view["values"]["TEXT_ENCODER_DEVICE"] == "cpu" and view["own"]["TEXT_ENCODER_DEVICE"]
       and view["text_encoder_modes"] == list(memory.TEXT_ENCODER_MODES), "the settings page shows its value and choices")
    ok(view["profile"]["text_encoder_device"] in ("cpu", "default"), "the resolved profile carries the encoder device")
    try:
        asyncio.run(main.app_settings_post(main.SettingsPatch(values={"TEXT_ENCODER_DEVICE": "metal"})))
        ok(False, "TEXT_ENCODER_DEVICE=metal is refused")
    except Exception as e:   # HTTPException 400
        ok(getattr(e, "status_code", 0) == 400, "TEXT_ENCODER_DEVICE=metal is refused")
    asyncio.run(main.app_settings_post(main.SettingsPatch(values={"TEXT_ENCODER_DEVICE": ""})))
    ok("TEXT_ENCODER_DEVICE" not in json.loads(settings.FILE.read_text(encoding="utf-8"))
       and config.TEXT_ENCODER_DEVICE == settings.DEFAULTS["TEXT_ENCODER_DEVICE"], "an empty value drops it back to .env / auto")
finally:
    settings.FILE = REAL_FILE
    tmpdir.cleanup()
    for k, v in REAL.items():
        setattr(config, k, v)

print("the wiring")
ok('memory.text_encoder_device()' in (ROOT / "app/engine/graphs.py").read_text(encoding="utf-8")
   and 'memory.text_encoder_device()' in (ROOT / "app/engine/other_graphs.py").read_text(encoding="utf-8"),
   "both text-encoder loaders take their device from memory.text_encoder_device()")
ok("TEXT_ENCODER_DEVICE" in settings.PROFILE and "TEXT_ENCODER_DEVICE" not in settings.ENGINE_KEYS,
   "TEXT_ENCODER_DEVICE is a profile setting, not a worker start option (no needless restart)")
ok("TEXT_ENCODER_DEVICE" in (ROOT / "frontend/src/components/SettingsGeneral.vue").read_text(encoding="utf-8"),
   "the memory card on the settings page has the select")
loc = (ROOT / "frontend/src/locales/settings.ts").read_text(encoding="utf-8")
ok("textEncoderMode" in loc and loc.count("textEncoderNote") >= 2, "the texts are there in Russian and English")

print("FAILED" if failed else "all ok")
sys.exit(1 if failed else 0)
