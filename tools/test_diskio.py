"""Plan P7 (the SSD wear of the page file) without a GPU: the per-second I/O watch (app/diskio.py: bytes written, page
file, RAM, VRAM, steps/s, CSV, summary), the page file guard, the read-only .safetensors mapping (app/engine/h3mmap.py),
the low/cpu worker flags (--disable-pinned-memory, no --no-mmap for the writer, ro_mmap), the single-scene text-encoder
pass of jobs.shoot (encoder -> conditioning -> unload -> UNET), the page file guard in jobs.shoot and the wiring.

    .venv/bin/python tools/test_diskio.py
"""
from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, diskio, jobs, memory, sysinfo, timings  # noqa: E402
from app.engine import graphs, h3mmap  # noqa: E402
from app.engine.comfy import COMFY, EngineError, Interrupted  # noqa: E402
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


TMP = Path(tempfile.mkdtemp(prefix="diskio-"))
LOW = memory.resolve(vram_gb=8.0, ram_gb=32.0, offload="low")
HIGH = memory.resolve(vram_gb=16.0, ram_gb=62.0, offload="high")
CPU = memory.resolve(vram_gb=4.0, ram_gb=32.0, offload="cpu")
GOOD = {"9": {"gifs": [{"filename": "a.mp4", "subfolder": "", "type": "output"},
                        {"filename": "a.png", "subfolder": "", "type": "output"}]}}

# ---------------------------------------------------------------------------------------------------------------
print("diskio: Windows figures (RAM, commit, page file in use)")
c = diskio._combine({"total": 32.0, "used": 20.0}, {"used": 24.0, "pagefile": 8.0, "limit": 40.0, "avail": 16.0})
ok(c["ram_free_gb"] == 12.0 and c["pagefile_used_gb"] is None and c["pagefile_total_gb"] == 8.0,
   "RAM free 12 GB, page file total 8 GB; without the real reading the page file used stays None (no commit - RAM guess)")
c = diskio._combine({"total": 32.0, "used": 20.0}, {"used": 18.0, "pagefile": 8.0}, {"used_gb": 4.06, "total_gb": 40.0})
ok(c["pagefile_used_gb"] == 4.06 and c["pagefile_total_gb"] == 40.0,
   "real page file reading (NtQuerySystemInformation): 4.06 GB in use of 40 GB; commit under the RAM is no longer used")
ok(diskio._combine(None, None)["pagefile_used_gb"] is None, "no readings: None, no guess")
pg = diskio._pagefile_gb([(10240000, 1038607, 1184357)])
ok(pg["total_gb"] == 39.1 and pg["used_gb"] == 3.96 and pg["peak_gb"] == 4.52,
   "page file entry of this PC (4 KiB pages, I: file): total 39.1 GB, in use 3.96 GB, peak 4.52 GB (WMI: 4057 MB in use)")
pg2 = diskio._pagefile_gb([(1000, 100, 200), (500, 50, 60)])
ok(pg2["used_gb"] == round(150 * 4096 / diskio.GB, 2) and pg2["total_gb"] == round(1500 * 4096 / diskio.GB, 1),
   "several page file files: their entries are summed")
if sys.platform == "win32":
    pf = diskio._win_pagefile()
    ok(pf is None or (pf["total_gb"] > 0 and 0.0 <= pf["used_gb"] <= pf["total_gb"] + 0.01
                      and pf["peak_gb"] >= pf["used_gb"] - 0.01),
       f"this Windows PC: NtQuerySystemInformation gives the page file in use ({None if pf is None else pf['used_gb']} GB "
       f"of {None if pf is None else pf['total_gb']} GB)")
    mm = diskio.mem()
    ok(mm.get("ram_total_gb") and mm["ram_total_gb"] > 0 and (mm.get("pagefile_used_gb") is None or isinstance(mm["pagefile_used_gb"], float))
       and (pf is None or mm.get("pagefile_used_gb") == pf["used_gb"]),
       f"mem() on this PC: RAM {mm.get('ram_used_gb')} / {mm.get('ram_total_gb')} GB, page file in use {mm.get('pagefile_used_gb')} GB")

memfake = TMP / "meminfo"
memfake.write_text("MemTotal:       33554432 kB\nMemFree:         1048576 kB\nMemAvailable:   12582912 kB\n"
                   "SwapTotal:       8388608 kB\nSwapFree:        4194304 kB\n", encoding="ascii")
lm = diskio._linux_mem(str(memfake))
ok(lm["ram_total_gb"] == 32.0 and lm["ram_free_gb"] == 12.0 and lm["ram_used_gb"] == 20.0
   and lm["pagefile_used_gb"] == 4.0 and lm["pagefile_total_gb"] == 8.0,
   "Linux fallback (/proc/meminfo): RAM totals and swap in use in GB")
ok(diskio._linux_mem(str(TMP / "missing")) == {} or diskio._linux_mem(str(TMP / "missing")).get("ram_total_gb") is None,
   "no /proc/meminfo: None fields")
if sys.platform != "win32":
    m = diskio.mem()
    ok(m.get("ram_total_gb") and m.get("ram_total_gb") > 0 and m.get("pagefile_used_gb") is not None,
       "mem() on this machine reads RAM and swap")

print("diskio: process I/O counters")
if sys.platform != "win32":
    io = diskio.process_io(os.getpid())
    ok(isinstance(io, dict) and isinstance(io.get("write_bytes"), int) and io["write_bytes"] >= 0,
       "process_io(self): read_bytes / write_bytes of this process")
    ok(diskio.process_io(9999999) is None and diskio.process_io(None) is None, "no such process / no pid: None")
ok(diskio.pagefile_used() is None or isinstance(diskio.pagefile_used(), float), "pagefile_used(): float or None")


# ---------------------------------------------------------------------------------------------------------------
print("h3mmap: header parsing of .safetensors")
def make_safetensors(path: Path, tensors: dict, meta: dict | None = None) -> None:
    header: dict = {}
    if meta:
        header["__metadata__"] = meta
    off, blobs = 0, []
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    hb = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


st_file = TMP / "fake.safetensors"
data_a = struct.pack("<4f", 1.5, -2.0, 3.25, 4.0)
data_b = bytes(range(8))
make_safetensors(st_file, {"w": ("F32", (2, 2), data_a), "b": ("U8", (8,), data_b), "empty": ("F16", (0,), b"")},
                 meta={"format": "pt"})
entries, meta, data_start = h3mmap.parse_header(memoryview(st_file.read_bytes()))
ok(set(entries) == {"w", "b", "empty"} and entries["w"].shape == (2, 2) and entries["w"].dtype == "F32"
   and meta == {"format": "pt"} and entries["b"].start == data_start + len(data_a)
   and entries["b"].end == entries["b"].start + 8, "entries: dtype, shape, absolute offsets, __metadata__")
good = st_file.read_bytes()
for label, blob in (("short file", b"1234"), ("header too big", struct.pack("<Q", 10 ** 9) + b"{}"),
                    ("not JSON", struct.pack("<Q", 3) + b"abc"),
                    ("unknown dtype", struct.pack("<Q", 60) + b'{"t":{"dtype":"F4","shape":[1],"data_offsets":[0,1]}}'.ljust(60)),
                    ("offsets too long", struct.pack("<Q", 60) + b'{"t":{"dtype":"U8","shape":[9],"data_offsets":[0,9]}}'.ljust(60))):
    try:
        h3mmap.parse_header(memoryview(blob))
        ok(False, f"{label}: BadFile")
    except h3mmap.BadFile:
        ok(True, f"{label}: BadFile (the core's loader takes over)")


class FakeStorage:
    pass


class FakeTensor:
    def __init__(self, mv, dtype, shape, st=None):
        self.mv, self.dtype, self.shape = mv, dtype, shape
        self._st = st or FakeStorage()

    def view(self, shape):
        return FakeTensor(self.mv, self.dtype, tuple(shape), self._st)

    def untyped_storage(self):
        return self._st

    def tobytes(self) -> bytes:
        return bytes(self.mv)


class FakeTorch:
    float32, float16, uint8, int8, bfloat16 = "float32", "float16", "uint8", "int8", "bfloat16"
    int64 = "int64"

    @staticmethod
    def frombuffer(mv, dtype=None):
        size = {"float32": 4, "int64": 8, "float16": 2, "bfloat16": 2}.get(dtype, 1)
        return FakeTensor(mv, dtype, (len(mv) // size,))

    @staticmethod
    def empty(shape, dtype=None):
        return FakeTensor(memoryview(b""), dtype, tuple(shape))


print("h3mmap: read-only mapping, shared per file, closed with the last tensor")
h3mmap.close_all()
sd, m2 = h3mmap.load_torch_file(str(st_file), FakeTorch, return_metadata=True)
w = sd["w"]
ok(w.tobytes() == data_a and w.shape == (2, 2) and sd["b"].tobytes() == data_b and sd["b"].shape == (8,)
   and m2 == {"format": "pt"}, "tensors read from the mapping (same bytes, shapes, metadata)")
ok(w.mv.readonly and sd["b"].mv.readonly, "the buffer is read-only (mmap.ACCESS_READ: the pages can't be dirtied)")
ok(getattr(w, "_remiqora_ro", False) is True and getattr(w.untyped_storage(), "_remiqora_ro", False) is True,
   "tensor and storage carry the _remiqora_ro marker (h3worker's assign=True)")
ok(len(h3mmap.mapped_files()) == 1 and h3mmap.mapped_files()[0] == os.path.normcase(os.path.realpath(st_file)),
   "one mapping per file (the worker opens some checkpoints several times)")
sd2 = h3mmap.load_torch_file(str(st_file), FakeTorch)
ok(len(h3mmap.mapped_files()) == 1 and sd2["w"].tobytes() == data_a, "second load: the same mapping, no second map")
del w
gc.collect()
ok(len(h3mmap.mapped_files()) == 1, "tensors still alive: the mapping stays")
del sd, sd2
gc.collect()
ok(h3mmap.mapped_files() == [], "last tensor gone: the mapping is closed and forgotten")
bf_file = TMP / "bf.safetensors"
make_safetensors(bf_file, {"x": ("BF16", (1,), b"\x00\x00")})


class NoBf16(FakeTorch):
    bfloat16 = None


try:
    h3mmap.load_torch_file(str(bf_file), NoBf16())
    ok(False, "a torch without the dtype: BadFile")
except h3mmap.BadFile:
    ok(True, "a dtype the torch build doesn't know: BadFile (fallback to the core's loader)")
ok(h3mmap.mapped_files() == [], "a failed load leaves no mapping behind")
h3mmap.close_all()
ok(h3mmap.mapped_files() == [], "close_all: empty")

# ---------------------------------------------------------------------------------------------------------------
print("diskio: PagefileGuard")
g = diskio.PagefileGuard(1.0, samples=3)
ok(g.active and not g.feed(5.0) and g.base == 5.0, "first reading is the baseline")
ok(not g.feed(5.9) and not g.feed(6.2) and not g.feed(6.5) and not g.tripped,
   "growth over 1 GB for 2 readings in a row: not yet (3 in a row)")
ok(g.feed(6.9) and g.tripped and abs(g.growth_gb - 1.9) < 0.01, "third reading over 1 GB in a row: tripped (+1.9 GB)")
g = diskio.PagefileGuard(1.0, samples=3)
for v in (5.0, 6.2, 5.5, 6.3, 5.6, 6.4, 5.7, 6.5, 5.8):
    g.feed(v)
ok(not g.tripped, "growth that falls back between readings: not tripped")
g = diskio.PagefileGuard(1.0, samples=3)
for v in (None, 5.0, None, 6.5, 6.6, 6.7):
    r = g.feed(v)
ok(r and g.tripped, "None readings (unknown) are ignored, the ones there count")
g = diskio.PagefileGuard(0.0)
ok(not g.active and not g.feed(2.0) and not g.feed(99.0) and not g.tripped, "PAGEFILE_GUARD_GB=0: the guard never trips")


class FakeIo:
    def __init__(self, pf):
        self.latest = {"pagefile_used_gb": pf}


async def _trip_test():
    got = []

    async def on_trip():
        got.append("interrupt")

    g = diskio.PagefileGuard(1.0, samples=2)
    g.feed(5.0); g.feed(5.5)
    fi = FakeIo(7.0)
    stop = asyncio.Event()
    await asyncio.wait_for(diskio.watch_guard(fi, g, stop, on_trip), 2.0)
    return got, g.tripped


got, tripped = asyncio.run(_trip_test())
ok(got == ["interrupt"] and tripped, "watch_guard feeds the guard and calls on_trip (COMFY.interrupt) once it trips")

print("diskio: IoWatch - rows, CSV, cumulative bytes, summary")
script = {"rows": [], "i": 0}


def fake_sample(pid=None, t0=None, step=None, step_t0=None):
    seq = [   # 1 MiB = 1048576 bytes; the process counter, in bytes
        {"written_bytes": 1_048_576, "pagefile_used_gb": 2.0, "ram_free_gb": 10.0, "ram_peak_gb": 22.0,
         "vram_used_gb": 6.1, "gpu_temp_c": 70, "step": step, "step_per_s": None},          # baseline: 1.0 MiB before
        {"written_bytes": 2_621_440, "pagefile_used_gb": 2.2, "ram_free_gb": 9.5, "ram_peak_gb": 22.5,
         "vram_used_gb": 6.4, "gpu_temp_c": 72, "step": step, "step_per_s": 1.5},          # +1.5 MiB
        {"written_bytes": 314_573, "pagefile_used_gb": 2.6, "ram_free_gb": 8.0, "ram_peak_gb": 24.0,
         "vram_used_gb": 6.0, "gpu_temp_c": 68, "step": step, "step_per_s": 1.2},          # restarted: +0.3 MiB
        {"written_bytes": 838_861, "pagefile_used_gb": 3.5, "ram_free_gb": 8.5, "ram_peak_gb": 23.5,
         "vram_used_gb": 6.2, "gpu_temp_c": 66, "step": step, "step_per_s": 1.1},          # +0.5 MiB
    ]
    row = dict(seq[min(script["i"], len(seq) - 1)])
    script["i"] += 1
    row.update(t=-1.0, job=None, model=None)
    return row


real_sample = diskio.sample
csvf = TMP / "io" / "20261220.csv"
try:
    diskio.sample = fake_sample
    io = diskio.IoWatch(pid=123, extra={"job": "j1", "model": "h3"}, csv_path=csvf, every=0.06)
    io.set_step(2)
    io.start()
    time.sleep(0.3)
    summary = io.stop()
finally:
    diskio.sample = real_sample
ok(summary["written_mb"] == 2.3, "bytes written: 1.5 MB before the worker restart + 0.8 MB after it = 2.3 MB")
ok(summary["pagefile_start_gb"] == 2.0 and summary["pagefile_peak_gb"] == 3.5 and summary["pagefile_growth_gb"] == 1.5,
   "page file: start 2.0, peak 3.5, growth +1.5 GB")
ok(summary["ram_free_min_gb"] == 8.0 and summary["ram_peak_gb"] == 24.0 and summary["vram_peak_gb"] == 6.4
   and summary["temp_max_c"] == 72 and summary["samples"] == len(io.rows) and summary["samples"] >= 3,
   "summary: lowest free RAM, peak RAM, peak VRAM, hottest GPU, sample count")
lines = csvf.read_text(encoding="utf-8").splitlines()
ok(lines[0] == ",".join(diskio.COLUMNS), "CSV header: the plan's columns (t, written_bytes, pagefile, RAM, VRAM, temp, step, step/s)")
ok(len(lines) == len(io.rows) + 1 and all(len(x.split(",")) == len(diskio.COLUMNS) for x in lines[1:]),
   "one CSV line per sample, all with the same columns")
wcol = [int(x.split(",")[diskio.COLUMNS.index("written_bytes")]) for x in lines[1:]]
ok(wcol == sorted(wcol) and wcol[-1] == 2_411_725, "written_bytes grows: the bytes written since the shot began (2.3 MiB)")
ok(lines[-1].split(",")[1:3] == ["j1", "h3"] and lines[-1].split(",")[diskio.COLUMNS.index("step")] == "2",
   "job, model and the sampler step are in the CSV (step/s is computed by sample())")
s2 = diskio.IoWatch(pid=None, csv_path=None, every=0.05, with_csv=False)
ok(s2.csv_path is None, "with_csv=False: no CSV file")
p = diskio.csv_path(0)
ok(p.name == "19700101.csv" and p.parent == Path(config.IO_DIR), "csv_path: data/io/YYYYMMDD.csv under IO_DIR")
r = diskio.sample(None, t0=time.time() - 2.0, step=4, step_t0=time.time() - 2.0)
ok(set(diskio.COLUMNS) <= set(r) and r["step"] == 4 and r["step_per_s"] and abs(r["step_per_s"] - 2.0) < 0.2,
   "sample(): a full row, steps per second from the step clock")

# ---------------------------------------------------------------------------------------------------------------
print("jobs.shoot in the low profile: text-encoder pass for one scene, then UNET alone; I/O journal")
timings.FILE, timings.SCENE_LOG = TMP / "timings.json", TMP / "scene_log.jsonl"


class Proc:
    def __init__(self) -> None:
        self.pid, self.alive = 4242, True

    def poll(self):
        return None if self.alive else 1


def is_pass(g) -> bool:
    return any(v.get("class_type") == "RemiqoraUnload" for v in g.values())


def classes(g) -> list[str]:
    return [v.get("class_type") for v in g.values()]


real_stats = {k: getattr(COMFY.local, k) for k in ("proc", "work_pid", "warm", "model", "reclaimed", "run", "free", "stop",
                                                   "ensure", "interrupt")}


async def no_engine(job, model, loras, ref):
    return []


async def fake_watch(peaks, stop, pid=None, every=None):
    peaks["vram"], peaks["ram"] = 6.4, 21.5
    await stop.wait()


run_log: list[dict] = []


async def record_run(graph, on_node, on_progress):
    run_log.append(graph)
    return {} if is_pass(graph) else GOOD


async def fake_async(*a, **k):
    return None


job = jobs.Job(id="j7", kind="scene", params={})
clean_sys = dict(ram=lambda: None, process_ram=lambda pid: None, vram=lambda force=False: None, gpu_processes=lambda: {})
# On Windows diskio.mem() reads sysinfo.ram(); clean_sys blanks it, so give the I/O watch fixed figures (same on every OS)
fake_mem = dict(ram_total_gb=32.0, ram_used_gb=20.0, ram_free_gb=12.0, pagefile_used_gb=0.5, pagefile_total_gb=8.0)
jobs.KEPT.clear()
try:
    with patched(config, ENGINE="local", IO_DIR=TMP / "shoot_io"), patched(memory, profile=lambda: LOW), \
            patched(sysinfo, **clean_sys), patched(diskio, mem=lambda: dict(fake_mem)), \
            patched(COMFY.local, proc=Proc(), work_pid=123, warm=False, model="h3", reclaimed=False, run=record_run,
                    free=fake_async, stop=fake_async, ensure=fake_async, interrupt=fake_async), \
            patched(jobs, engine=no_engine), patched(timings, watch_peaks=fake_watch):
        mp4, png = asyncio.run(jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3"))
        ok(mp4.endswith("a.mp4") and len(run_log) == 2, "one scene, low profile: the TE pass and the scene (two runs)")
        pass_g, scene_g = run_log
        ok(is_pass(pass_g) and "UNETLoader" not in classes(pass_g) and "SamplerCustomAdvanced" not in classes(pass_g)
           and "SaveVideo" not in classes(pass_g) and "RemiqoraKeep" in classes(pass_g),
           "the pass graph has the encoder, RemiqoraKeep and RemiqoraUnload, and no UNET / sampler / save")
        ok(any(v.get("class_type") == "MiniMaxH3ImageToVideo" for v in pass_g.values()),
           "the pass graph encodes the prompt with H3's own node (the core's work)")
        ok(scene_g[graphs.H3]["class_type"] == "RemiqoraH3Cond" and scene_g["11"]["class_type"] == "SamplerCustomAdvanced",
           "then the scene runs with the kept conditioning (RemiqoraH3Cond) and its UNET")
        key = graphs.te_key(graphs.scene("p", 64, 64, 9, 1, "x"))
        ok(key in jobs.KEPT and COMFY.local.warm is True, "the conditioning is kept (KEPT) and the worker ends warm")
        rows = timings.scenes(5)
        ok(rows and rows[-1].get("ok") is True and "written_mb" in rows[-1] and "pagefile_peak_gb" in rows[-1]
           and "pagefile_growth_gb" in rows[-1], "the scene journal gets written_mb, pagefile_peak_gb, pagefile_growth_gb")
        ok("written_mb" not in json.loads(timings.FILE.read_text(encoding="utf-8"))[-1],
           "timings.json (the estimate record) keeps its format")
        csvs = list((TMP / "shoot_io").glob("*.csv"))
        ok(len(csvs) == 1 and csvs[0].read_text(encoding="utf-8").startswith("t,job,model,written_bytes,"),
           "the shot wrote its CSV under IO_DIR (data/io in the app)")
        run_log.clear()
        asyncio.run(jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3"))
        ok(len(run_log) == 1 and run_log[0][graphs.H3]["class_type"] == "RemiqoraH3Cond",
           "the same scene again: no second encoder pass (its conditioning is kept)")
        run_log.clear()
        asyncio.run(jobs.shoot(job, "another prompt", 64, 64, 9, 1, [], None, "x", model="h3"))
        ok(len(run_log) == 2 and is_pass(run_log[0]) and run_log[1][graphs.H3]["class_type"] == "RemiqoraH3Cond",
           "another prompt: its own encoder pass first")
        run_log.clear()
        asyncio.run(jobs._stop_worker())
        ok(jobs.KEPT == set(), "the worker stopped: its kept conditionings are forgotten (a new process has none)")
        # a pass that fails: the scene encodes its own prompt, as before
        async def run_fail_pass(graph, on_node, on_progress):
            run_log.append(graph)
            if is_pass(graph):
                raise EngineError("pass failed")
            return GOOD

        COMFY.local.run = run_fail_pass
        asyncio.run(jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3"))
        ok(len(run_log) == 2 and run_log[1][graphs.H3]["class_type"] == "MiniMaxH3ImageToVideo",
           "pass failed: the scene runs with its own H3 node (fallback), nothing kept")
        ok(not jobs.KEPT, "a failed pass keeps nothing")
        # a diagram with an image (first frame): the pass graph still loads the encoder and unloads everything
        run_log.clear()
        COMFY.local.run = record_run
        asyncio.run(jobs.shoot(job, "with a frame", 64, 64, 9, 1, [], "start.png", "x", model="h3"))
        ok(len(run_log) == 2 and is_pass(run_log[0]) and "LoadImage" in classes(run_log[0]) and "VAELoader" in classes(run_log[0]),
           "start frame scene: the pass loads the frame's VAE with the encoder and unloads both (RemiqoraUnload)")
    jobs.KEPT.clear()
    # high profile: unchanged (the encoder is on the GPU, no pass, plain VAEDecode)
    with patched(config, ENGINE="local", IO_DIR=TMP / "shoot_io2"), patched(memory, profile=lambda: HIGH), \
            patched(sysinfo, **clean_sys), patched(diskio, mem=lambda: dict(fake_mem)), \
            patched(COMFY.local, proc=Proc(), work_pid=123, warm=False, model="h3", reclaimed=False, run=record_run,
                    free=fake_async, stop=fake_async, ensure=fake_async, interrupt=fake_async), \
            patched(jobs, engine=no_engine), patched(timings, watch_peaks=fake_watch):
        run_log.clear()
        asyncio.run(jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3"))
        ok(len(run_log) == 1 and run_log[0][graphs.H3]["class_type"] == "MiniMaxH3ImageToVideo"
           and run_log[0][graphs.DECODE]["class_type"] == "VAEDecode",
           "high profile (16 GB / 62 GB): no pass, plain H3 node and VAEDecode, as before")

    print("jobs.shoot: the page file guard stops a scene that starts to page out")
    class FastWatch(diskio.IoWatch):
        def __init__(self, *a, **k):
            k.setdefault("every", 0.05)
            super().__init__(*a, **k)

    pf_state = {"v": 2.0}
    real_sample = diskio.sample

    def fake_sample_pf(pid=None, t0=None, step=None, step_t0=None):
        row = {k: None for k in diskio.COLUMNS}
        row.update(t=0.0, pagefile_used_gb=pf_state["v"], ram_free_gb=10.0, ram_peak_gb=22.0, written_bytes=0)
        return row

    stopped = {"n": 0, "interrupted": 0}
    tripped = None

    async def fake_interrupt():
        stopped["interrupted"] += 1
        if tripped is not None:
            tripped.set()
        return True

    async def slow_run(graph, on_node, on_progress):
        if is_pass(graph):
            return {}
        try:
            await asyncio.wait_for(tripped.wait(), 3.0)
        except asyncio.TimeoutError:
            pass
        raise Interrupted("interrupted")

    jobs.KEPT.clear()
    tripped = asyncio.Event()
    err = None
    try:
        with patched(config, ENGINE="local", IO_DIR=TMP / "shoot_io3", PAGEFILE_GUARD_GB=1.0), \
                patched(memory, profile=lambda: LOW), patched(sysinfo, **clean_sys), \
                patched(diskio, sample=fake_sample_pf, IoWatch=FastWatch), \
                patched(COMFY.local, proc=Proc(), work_pid=123, warm=False, model="h3", reclaimed=False, run=slow_run,
                        free=fake_async, stop=fake_async, ensure=fake_async, interrupt=fake_interrupt), \
                patched(jobs, engine=no_engine), patched(timings, watch_peaks=fake_watch):
            async def feeder():
                await asyncio.sleep(0.15)
                pf_state["v"] = 6.0   # the page file jumps by 4 GB

            async def go():
                asyncio.create_task(feeder())
                return await jobs.shoot(job, "p", 64, 64, 9, 1, [], None, "x", model="h3")

            asyncio.run(go())
    except EngineError as e:
        err = e
    finally:
        diskio.sample = real_sample
    msg = str(err or "").lower()
    ok(isinstance(err, EngineError) and ("page file" in msg or "файл подкачки" in msg) and "ssd" in msg,
       "the page file grew for 3 seconds: the shot stops with a clear message (page file, SSD)")
    ok(stopped["interrupted"] >= 1 and not isinstance(err, type(None)) and "видеопамяти" not in msg,
       "the worker was interrupted (COMFY.interrupt), not retried as an out-of-memory")
finally:
    for k, v in real_stats.items():
        setattr(COMFY.local, k, v)
    jobs.KEPT.clear()
    h3mmap.close_all()

# ---------------------------------------------------------------------------------------------------------------
print("the wiring (worker, profiles, docs sources)")
h3 = (ROOT / "app/engine/h3worker.py").read_text(encoding="utf-8")
mm = (ROOT / "app/engine/h3mmap.py").read_text(encoding="utf-8")
ok('_RO_MMAP = bool(_mem.get("ro_mmap")) and not comfy.memory_management.aimdo_enabled' in h3,
   "h3worker: the read-only loader follows ro_mmap, off when aimdo is on (the flag lives in comfy.memory_management)")
ok("_h3mmap.load_torch_file(ckpt, torch, return_metadata=return_metadata)" in h3,
   "h3worker: comfy.utils.load_torch_file wrapped by the read-only mapping")
ok("except (_h3mmap.BadFile, OSError) as e:" in h3 and "_load_torch_file_core(ckpt," in h3,
   "h3worker: anything unusual falls back to ComfyUI's own loader")
ok("assign = True" in h3 and "BaseModel.load_model_weights = _load_model_weights_assign" in h3,
   "h3worker: the diffusion model gets assign=True (the mapped tensors ARE the weights, no copy)")
ok("_csd.CLIP.load_sd = _ro_clip_load_sd" in h3 and "can_assign_sd = True" in h3
   and "_csd.VAE.__init__ = _ro_vae_init" in h3 and "torch.nn.Module.load_state_dict = _assign_load_state_dict" in h3,
   "h3worker: the text encoder (can_assign_sd) and the VAE get assign=True for our read-only state dicts")
ok("any(getattr(t, \"_remiqora_ro\", False) for t in sd.values())" in h3,
   "h3worker: only state dicts made of our read-only mapping get assign=True (other loads keep the core's path)")
h3n = (ROOT / "app/engine/h3nodes.py").read_text(encoding="utf-8")
ok('mm.free_memory(1e30, torch.device("cpu"))' in h3n,
   "h3nodes RemiqoraUnload: the CPU text encoder is unloaded too (the core's unload_all_models() walks the GPU devices only)")
ok('n.get("class_type") == "RemiqoraUnload"' in h3 and "EXECUTOR.reset()" in h3.split("def run(", 1)[1].split("def main_loop", 1)[0],
   "h3worker: after a pass-ahead graph the executor cache is reset (its cached CLIP object held the text encoder alive)")
ok('mm.free_memory(1e30, torch.device("cpu"))' in h3, "h3worker free: CPU models unloaded too")
dio_src = (ROOT / "app/diskio.py").read_text(encoding="utf-8")
ok("NtQuerySystemInformation" in dio_src and "_win_pagefile()" in dio_src and 'float(commit["used"]) - float(ram["used"])' not in dio_src,
   "diskio: Windows page file in use from the real API (SystemPagefileInformation), not commit minus RAM")
ok("import torch" not in mm.split("def parse_header", 1)[0], "h3mmap.py imports no torch at module level (testable without it)")
ok("mmap.ACCESS_READ" in mm and "frombuffer" in mm, "h3mmap: read-only mmap + frombuffer")
worker_py = (ROOT / "app/engine/worker.py").read_text(encoding="utf-8")
ok('"ro_mmap": bool(mem.get("ro_mmap"))' in worker_py and "memory.signature(mem)" in worker_py,
   "worker.py sends ro_mmap to the worker and keeps the profile signature (a change restarts it)")
ok('env.setdefault("MIMALLOC_PURGE_DELAY", "0")' in worker_py and 'env.setdefault("MIMALLOC_PURGE_DECOMMITS", "1")' in worker_py
   and 'if sys.platform == "win32":' in worker_py,
   "worker.py: mimalloc purge delay 0 + decommits in the worker's environment (freed torch CPU memory goes back to the OS)")
sys_src = (ROOT / "app/sysinfo.py").read_text(encoding="utf-8")
ok("pm.PrivateUsage / GB" in sys_src and "max(pm.PrivateUsage, pm.WorkingSetSize)" not in sys_src,
   "sysinfo.process_ram: private memory only (the clean mapped weight pages are not held RAM)")
ok(LOW["ro_mmap"] and CPU["ro_mmap"] and not HIGH["ro_mmap"], "ro_mmap: low and cpu on, high off")
ok(not memory.load_check(21.0, HIGH, {"used": 1.0, "total": 16.0}, {"limit": 64.0, "avail": 45.0})["ok"]
   and memory.load_check(21.0, LOW, {"used": 1.0, "total": 8.0}, {"limit": 64.0, "avail": 30.0})["ok"],
   "the load guard: high still asks 47 GB commit for 21 GB, low with ro_mmap 23.6 GB")
js = (ROOT / "app/jobs.py").read_text(encoding="utf-8")
ok("async def _encode_scene_ahead" in js and "await _encode_scene_ahead(job, graph, k)" in js
   and "KEPT.clear()" in js and "diskio.IoWatch(" in js and "diskio.PagefileGuard(" in js,
   "jobs.py: single-scene pass ahead, KEPT cleared with the worker, IoWatch and PagefileGuard in shoot")
ok("jobs.KEPT.clear()" in (ROOT / "app/pauses.py").read_text(encoding="utf-8"),
   "pauses.py: a worker stopped by a pause forgets the kept conditionings too")
ok("VAEDecodeTiled" in (ROOT / "app/engine/graphs.py").read_text(encoding="utf-8")
   and "graphs.decode_node(" in (ROOT / "app/engine/other_graphs.py").read_text(encoding="utf-8"),
   "H3 and WAN decode in tiles in the low and cpu profiles")

print(f"\n{'all ok' if not failed else f'failed: {failed}'}")
sys.exit(1 if failed else 0)
