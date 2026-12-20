"""Disk I/O and page file watch (plan P7 - the SSD wear of the page file).

For every second of a generation: the bytes the worker process wrote (and its children when psutil is there), the
page file in use, the free RAM, the peak RAM, the video memory used, the GPU temperature and the sampling speed.
Rows go to data/io/YYYYMMDD.csv (appended, flushed every second: a crash keeps them); the summary of the shot lands in
the scene journal (timings.record: written_mb, pagefile_peak_gb, pagefile_growth_gb) and tools/bench_memory.py prints
the before/after table.

What «page file used» means here: Windows - the commit charge that is over the physical RAM in use (commit used minus
RAM used, never under 0): the part of the page file Windows is holding now. Another OS - the swap in use (/proc/meminfo).

PagefileGuard stops a generation that starts to page out: the page file growing by PAGEFILE_GUARD_GB (default 1 GB) for
`PagefileGuard.samples` readings in a row means the SSD is being written; jobs.shoot then interrupts the worker with a
clear message instead of letting it write for minutes.

counters are optional everywhere: no /proc, no nvidia-smi, no psutil - the field stays None, nothing fails.
"""
from __future__ import annotations

import asyncio
import ctypes
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from . import config, sysinfo

GB = 1024 ** 3
MB = 1024 ** 2
COLUMNS = ["t", "job", "model", "written_bytes", "pagefile_used_gb", "ram_free_gb", "ram_peak_gb", "vram_used_gb",
           "gpu_temp_c", "step", "step_per_s"]


# ---------- memory / page file ----------

def _combine(ram: Optional[dict], commit: Optional[dict]) -> dict:
    """Windows figures (sysinfo.ram, sysinfo.commit) into the dict mem() returns. Pure: the tests call it directly."""
    out: dict = {"ram_total_gb": None, "ram_used_gb": None, "ram_free_gb": None, "pagefile_used_gb": None,
                 "pagefile_total_gb": None}
    if ram:
        out["ram_total_gb"], out["ram_used_gb"] = ram.get("total"), ram.get("used")
        if ram.get("total") is not None and ram.get("used") is not None:
            out["ram_free_gb"] = round(max(0.0, float(ram["total"]) - float(ram["used"])), 1)
    if commit:
        out["pagefile_total_gb"] = commit.get("pagefile")
        if commit.get("used") is not None and ram and ram.get("used") is not None:
            out["pagefile_used_gb"] = round(max(0.0, float(commit["used"]) - float(ram["used"])), 1)
    return out


def _linux_mem(path: str = "/proc/meminfo") -> dict:
    vals: dict[str, float] = {}
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            for line in f:
                k, _, rest = line.partition(":")
                parts = rest.split()
                if parts:
                    try:
                        vals[k.strip()] = float(parts[0]) / (1024.0 ** 2 if len(parts) > 1 and parts[1] == "kB" else 1.0)
                    except ValueError:
                        continue
    except OSError:
        return {}
    out: dict = {"ram_total_gb": None, "ram_used_gb": None, "ram_free_gb": None, "pagefile_used_gb": None,
                 "pagefile_total_gb": None}
    if "MemTotal" in vals:      # vals are already in GB (kB / 1024^2)
        total = vals["MemTotal"]
        avail = vals.get("MemAvailable", vals.get("MemFree"))
        out["ram_total_gb"] = round(total, 1)
        if avail is not None:
            out["ram_free_gb"] = round(avail, 1)
            out["ram_used_gb"] = round(max(0.0, total - avail), 1)
    if "SwapTotal" in vals:
        st, sf = vals["SwapTotal"], vals.get("SwapFree", 0.0)
        out["pagefile_used_gb"] = round(max(0.0, st - sf), 2)
        out["pagefile_total_gb"] = round(st, 1)
    return out


def mem() -> dict:
    """RAM and page file in use now, GB: {"ram_total_gb", "ram_used_gb", "ram_free_gb", "pagefile_used_gb",
    "pagefile_total_gb"}; None where this system can't tell."""
    if sys.platform == "win32":
        return _combine(sysinfo.ram(), sysinfo.commit())
    return _linux_mem()


def pagefile_used() -> Optional[float]:
    """The page file (swap) in use now, GB; None where unknown."""
    return mem().get("pagefile_used_gb")


# ---------- bytes written / read by a process ----------

class _IoCounters(ctypes.Structure):
    _fields_ = [("ReadOperationCount", ctypes.c_ulonglong), ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong), ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong), ("OtherTransferCount", ctypes.c_ulonglong)]


def _win_io(pid: int) -> Optional[dict]:
    """GetProcessIoCounters of one Windows process (bytes read / written, all its file and device I/O)."""
    try:
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        handle = k32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            io = _IoCounters()
            if not k32.GetProcessIoCounters(ctypes.c_void_p(handle), ctypes.byref(io)):
                return None
            return {"read_bytes": int(io.ReadTransferCount), "write_bytes": int(io.WriteTransferCount)}
        finally:
            k32.CloseHandle(ctypes.c_void_p(handle))
    except (OSError, AttributeError, ValueError):
        return None


def _linux_io(pid: int) -> Optional[dict]:
    try:
        with open(f"/proc/{int(pid)}/io", encoding="ascii") as f:
            d = {}
            for line in f:
                k, _, v = line.partition(": ")
                d[k.strip()] = v.strip()
        return {"read_bytes": int(d.get("read_bytes", 0)), "write_bytes": int(d.get("write_bytes", 0))}
    except (OSError, ValueError):
        return None


def process_io(pid: Optional[int]) -> Optional[dict]:
    """{"read_bytes", "write_bytes"} of one process and its children (psutil when installed and importable; else the
    Windows counter or /proc/<pid>/io of that process alone). None when the process or its counters are not there."""
    if not pid:
        return None
    try:
        import psutil   # not in requirements.txt: the engine's environment has it, the app's usually not
        p = psutil.Process(int(pid))
        r = w = 0
        seen = False
        for q in [p] + p.children(recursive=True):
            try:
                io = q.io_counters()
            except Exception:  # noqa: BLE001 - gone or not allowed
                continue
            r, w, seen = r + int(io.read_bytes), w + int(io.write_bytes), True
        if seen:
            return {"read_bytes": r, "write_bytes": w}
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        pass
    return _win_io(pid) if sys.platform == "win32" else _linux_io(pid)


def sample(pid: Optional[int] = None, t0: Optional[float] = None, step: Optional[int] = None,
           step_t0: Optional[float] = None) -> dict:
    """One reading of everything: a meter never raises."""
    out: dict = {k: None for k in COLUMNS}
    now = time.time()
    out["t"] = round(now - t0, 1) if t0 else 0.0
    try:
        m = mem()
        if m.get("ram_total_gb") is not None and m.get("ram_free_gb") is not None:
            out["ram_free_gb"] = m["ram_free_gb"]
            out["ram_peak_gb"] = round(max(0.0, m["ram_total_gb"] - m["ram_free_gb"]), 1)
        out["pagefile_used_gb"] = m.get("pagefile_used_gb")
    except Exception:  # noqa: BLE001
        pass
    try:
        io = process_io(pid) if pid else None
        if io:
            out["written_bytes"] = io["write_bytes"]
    except Exception:  # noqa: BLE001
        pass
    try:
        v = sysinfo.vram(force=True)
        if v:
            out["vram_used_gb"] = v.get("used")
            out["gpu_temp_c"] = v.get("temp")
    except Exception:  # noqa: BLE001
        pass
    out["step"] = step
    if step is not None and step_t0 and now > step_t0:
        out["step_per_s"] = round(float(step) / (now - step_t0), 2)
    return out


# ---------- one CSV line per second + summary ----------

def csv_path(now: Optional[float] = None) -> Path:
    """Today's file: data/io/YYYYMMDD.csv."""
    day = datetime.fromtimestamp(now if now is not None else time.time()).strftime("%Y%m%d")
    return Path(config.IO_DIR) / f"{day}.csv"


class IoWatch:
    """Samples the generation once a second in a thread: rows in memory, a CSV line each (data/io/YYYYMMDD.csv unless
    `csv_path` is given), and a summary. `pid`: the worker's process (a number, a function giving it - it changes when
    the worker restarts - or None: no process reading). `written_bytes` in a row is what the process wrote since the
    start of the generation (a worker that restarts starts its counter again: the sum goes on)."""

    def __init__(self, pid=None, extra: Optional[dict] = None, csv_path: Optional[Path | str] = None,
                 every: float = 1.0, with_csv: bool = True):
        self._pid = pid
        self.extra = {k: (extra or {}).get(k) for k in ("job", "model")}
        self.csv_path = Path(csv_path) if csv_path else (globals()["csv_path"]() if with_csv else None)
        self.every = max(0.1, float(every))
        self.rows: list[dict] = []
        self.latest: Optional[dict] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._t0 = time.time()
        self._pid_now: Optional[int] = None
        self._written = 0
        self._prev_w: Optional[int] = None
        self._step: Optional[int] = None
        self._step_t0: Optional[float] = None
        self._peak = {"ram_used": None, "ram_free_min": None, "pagefile_peak": None, "pagefile_start": None,
                      "vram": None, "temp": None}

    # the shot tells the watch where the sampler is (step progress of the scene)
    def set_step(self, step: int) -> None:
        if step != self._step:
            with self._lock:
                self._step, self._step_t0 = int(step), time.time()

    def _current_pid(self) -> Optional[int]:
        try:
            return int(self._pid()) if callable(self._pid) else (int(self._pid) if self._pid else None)
        except Exception:  # noqa: BLE001
            return None

    def sample_once(self) -> Optional[dict]:
        try:
            pid = self._current_pid()
            with self._lock:
                step, step_t0 = self._step, self._step_t0
            row = sample(pid, self._t0, step, step_t0)
            if pid:
                w = row.get("written_bytes")
                if w is not None:
                    if self._prev_w is not None:
                        self._written += (w - self._prev_w) if w >= self._prev_w else w
                    self._prev_w = w
            row["written_bytes"] = self._written
            row["job"], row["model"] = self.extra.get("job"), self.extra.get("model")
            with self._lock:
                pk = self._peak
                pf = row.get("pagefile_used_gb")
                if pf is not None:
                    if pk["pagefile_start"] is None:
                        pk["pagefile_start"] = pf
                    pk["pagefile_peak"] = pf if pk["pagefile_peak"] is None else max(pk["pagefile_peak"], pf)
                rf = row.get("ram_free_gb")
                if rf is not None:
                    pk["ram_free_min"] = rf if pk["ram_free_min"] is None else min(pk["ram_free_min"], rf)
                ru = row.get("ram_peak_gb")
                if ru is not None:
                    pk["ram_used"] = ru if pk["ram_used"] is None else max(pk["ram_used"], ru)
                row["ram_peak_gb"] = pk["ram_used"]   # the peak since the start of the generation, up to this second
                vu = row.get("vram_used_gb")
                if vu is not None:
                    pk["vram"] = vu if pk["vram"] is None else max(pk["vram"], vu)
                tc = row.get("gpu_temp_c")
                if tc is not None:
                    pk["temp"] = tc if pk["temp"] is None else max(pk["temp"], tc)
                self.rows.append(row)
                self.latest = row
            self._write_csv(row)
            return row
        except Exception:  # noqa: BLE001 - a meter never stops a shot
            return None

    def _write_csv(self, row: dict) -> None:
        if not self.csv_path:
            return
        try:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
                if new:
                    f.write(",".join(COLUMNS) + "\n")
                f.write(",".join("" if row.get(c) is None else str(row.get(c)) for c in COLUMNS) + "\n")
        except OSError:
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            self.sample_once()

    def start(self) -> "IoWatch":
        self._t0 = time.time()
        self.sample_once()   # the first line at once (and the baseline of the write counter)
        self._thread = threading.Thread(target=self._loop, name="remiqora-io", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.sample_once()
        return self.summary()

    def summary(self) -> dict:
        with self._lock:
            pk, rows = dict(self._peak), list(self.rows)
        pf0, pfp = pk["pagefile_start"], pk["pagefile_peak"]
        growth = round(max(0.0, pfp - pf0), 2) if pf0 is not None and pfp is not None else None
        return {"seconds": round(time.time() - self._t0, 1), "samples": len(rows),
                "written_mb": round(self._written / MB, 1),
                "pagefile_start_gb": pf0, "pagefile_peak_gb": pfp, "pagefile_growth_gb": growth,
                "ram_free_min_gb": pk["ram_free_min"], "ram_peak_gb": pk["ram_used"],
                "vram_peak_gb": pk["vram"], "temp_max_c": pk["temp"]}


# ---------- the page file guard ----------

class PagefileGuard:
    """The page file growing during a generation is the SSD being written: feed() with the page file reading of every
    second; True once it rose by more than `threshold_gb` (PAGEFILE_GUARD_GB, 0 = guard off) for `samples` readings in
    a row. The first reading is the baseline. None readings (another OS, unknown) are ignored."""

    def __init__(self, threshold_gb: float = 1.0, samples: int = 3):
        try:
            self.threshold_gb = max(0.0, float(threshold_gb or 0.0))
        except (TypeError, ValueError):
            self.threshold_gb = 0.0
        self.samples = max(1, int(samples))
        self.base: Optional[float] = None
        self.n = 0
        self.tripped = False
        self.growth_gb = 0.0

    @property
    def active(self) -> bool:
        return self.threshold_gb > 0.0

    def feed(self, used_gb: Optional[float]) -> bool:
        if self.tripped:
            return True
        if not self.active or used_gb is None:
            return False
        used = float(used_gb)
        if self.base is None:
            self.base = used
            return False
        self.growth_gb = round(used - self.base, 2)
        if self.growth_gb > self.threshold_gb:
            self.n += 1
            if self.n >= self.samples:
                self.tripped = True
        else:
            self.n = 0
        return self.tripped


async def watch_guard(io: IoWatch, guard: PagefileGuard, stop: asyncio.Event, on_trip: Optional[Callable] = None)\
        -> None:
    """Feed `guard` the newest reading of `io` until it trips (then `on_trip`, e.g. COMFY.interrupt) or `stop`."""
    while not stop.is_set():
        row = io.latest
        if guard.feed(row.get("pagefile_used_gb") if row else None):
            if on_trip is not None:
                try:
                    res = on_trip()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception:  # noqa: BLE001
                    pass
            return
        try:
            await asyncio.wait_for(stop.wait(), 0.25)
        except asyncio.TimeoutError:
            pass
