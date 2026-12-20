"""How long a scene really takes on this machine: every fresh shot is recorded, estimates come from the recent ones.

A record: quality, the frame's pixels, the frame count, the number of LoRA, the seconds, and whether ComfyUI had to
start / load the model first (a cold shot also pays the model load, ~10-40 s). An estimate takes the median seconds
per megapixel-frame of the last warm shots of that quality and scales it to the asked size; the cold overhead is the
median difference between cold and warm shots. Until there are records, the 2026-10-21 measurements stand in.

Records belong to the card that made them ("e": "local", or the rented card's name - a RTX PRO 6000 does a warm scene
in 20 s, a 4090 in 100-115 s), and an estimate uses only its own card's records. Records from before the key are local.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import threading
import time
from typing import Optional

from . import config
from .engine import graphs

FILE = config.DATA_DIR / "timings.json"
KEEP = 120   # all cards together
SCENE_LOG = config.DATA_DIR / "scene_log.jsonl"   # one line per scene shot (plan P4): seconds, peaks, memory profile
SCENE_KEEP = 500   # lines kept in the scene journal
PEAK_EVERY = 1.0   # seconds between two readings of the video memory and the worker's RAM during a shot
_scene_lock = threading.Lock()
# seconds per 5 s scene (124 frames), int8, warm, RTX 4080 - measured 2026-10-21
BASE = {"draft": (960 * 544, 95.0), "final": (1344 * 768, 271.0)}
COLD = 25.0
COLD_REMOTE = 120.0   # a rented card, none measured yet: the weights come from the network volume (206 s vs 20 s warm on a PRO 6000)
_lock = threading.Lock()


def engine_key() -> str:
    """The card the next scene runs on: "local", or the cloud server's GPU name (a server of one's own: "server")."""
    if config.ENGINE != "remote":
        return "local"
    try:
        from .cloud import state
        d = state.load()
        if d["mode"] == "cloud":
            return (d.get("pod") or {}).get("gpu_name") or "cloud"
    except Exception:
        pass
    return "server"


def _mine(quality: str) -> list[dict]:
    e = engine_key()
    return [r for r in _load() if r["q"] == quality and r.get("e", "local") == e]


def _load() -> list[dict]:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def scene_mode() -> str:
    """The memory profile in force (high / low / cpu), the `mode` of a scene's journal line."""
    try:
        from . import memory
        return memory.profile()["offload"]
    except Exception:  # noqa: BLE001 - only a label in the journal
        return "?"


def log_scene(row: dict) -> None:
    """Append a scene's line to data/scene_log.jsonl (one JSON object a line, the last SCENE_KEEP kept)."""
    with _scene_lock:
        try:
            old = SCENE_LOG.read_text(encoding="utf-8").splitlines() if SCENE_LOG.exists() else []
        except OSError:
            old = []
        lines = [*old, json.dumps(row, ensure_ascii=False)]
        try:
            SCENE_LOG.parent.mkdir(parents=True, exist_ok=True)
            SCENE_LOG.write_text("\n".join(lines[-SCENE_KEEP:]) + "\n", encoding="utf-8")
        except OSError:
            pass


def scenes(limit: int = 50) -> list[dict]:
    """The last `limit` lines of the scene journal, oldest first."""
    try:
        lines = SCENE_LOG.read_text(encoding="utf-8").splitlines()[-limit:]
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


async def watch_peaks(peaks: dict, stop: asyncio.Event, pid=None, every: Optional[float] = None) -> None:
    """While a shot runs: sample the card's used video memory (nvidia-smi) and the worker's RAM into `peaks`
    {"vram", "ram"} - the highest seen. `pid`: the worker's process (a number, or a function giving it - it changes
    when the worker restarts; None: no worker reading). Every `PEAK_EVERY` seconds (or `every`); readings that aren't
    there (no nvidia-smi, not Windows) leave None."""
    from . import sysinfo
    every = PEAK_EVERY if every is None else every

    def sample() -> None:
        try:
            v = sysinfo.vram(force=True)
            if v and v.get("used") is not None and (peaks.get("vram") is None or v["used"] > peaks["vram"]):
                peaks["vram"] = round(float(v["used"]), 1)
            p = pid() if callable(pid) else pid
            if p:
                r = sysinfo.process_ram(p)
                if r is not None and (peaks.get("ram") is None or r > peaks["ram"]):
                    peaks["ram"] = round(float(r), 1)
        except Exception:  # noqa: BLE001 - a meter never stops a shot
            pass

    while not stop.is_set():
        await asyncio.to_thread(sample)
        try:
            await asyncio.wait_for(stop.wait(), every)
        except asyncio.TimeoutError:
            pass


def record(quality: str, width: int, height: int, length: int, loras: int, seconds: float, cold: bool, *,
           job_id: str = "", model: str = "", vram: Optional[float] = None, ram: Optional[float] = None,
           retries: int = 0, written_mb: Optional[float] = None, pagefile_peak_gb: Optional[float] = None,
           pagefile_growth_gb: Optional[float] = None) -> None:
    """A fresh shot: the estimate's record (timings.json) and its line in the scene journal (scene_log.jsonl:
    seconds, peaks of the video memory and the worker's RAM, memory profile, cold or warm, retries; plan P7: the MB
    the worker wrote, the page file's peak and its growth during the shot - app/diskio.py)."""
    with _lock:
        rows = _load()
        rows.append({"q": quality, "px": width * height, "frames": length, "loras": loras, "s": round(seconds, 1),
                     "cold": cold, "e": engine_key(), "t": int(time.time())})
        FILE.write_text(json.dumps(rows[-KEEP:], indent=0), encoding="utf-8")
    row = {"t": int(time.time()), "ok": True, "job": job_id, "model": model or quality, "q": quality, "w": width,
           "h": height, "frames": length, "loras": loras, "s": round(seconds, 2), "cold": cold,
           "mode": scene_mode(), "vram": vram, "ram": ram, "retries": retries, "e": engine_key()}
    if written_mb is not None:
        row["written_mb"] = written_mb
    if pagefile_peak_gb is not None:
        row["pagefile_peak_gb"] = pagefile_peak_gb
    if pagefile_growth_gb is not None:
        row["pagefile_growth_gb"] = pagefile_growth_gb
    log_scene(row)


def _rate(rows: list[dict]) -> float:
    """Median seconds per (pixel * frame)."""
    return statistics.median(r["s"] / (r["px"] * r["frames"]) for r in rows)


def scene_seconds(quality: str, width: int, height: int, length: int = 124, base: float | None = None) -> float:
    """`quality` is a timings key (videomodels.timing_key: H3's draft / final / draft_ref, another model's
    "ltx25:draft"); `base` - that model's guess for this size until it is measured here."""
    rows = _mine(quality)
    warm = [r for r in rows if not r["cold"]][-12:]
    if warm:
        return _rate(warm) * width * height * length
    if base is not None:
        return base
    px, secs = BASE.get(quality.split("_")[0], BASE["draft"])
    if quality.endswith("_ref"):
        secs *= 0.7   # Ref2VA: 4 turbo steps instead of 8, but the photo's tokens ride along every step
        if quality.startswith("final") and graphs.ref_lora_768_here():
            secs *= 2   # the final one runs the 768p LoRA's 8 steps (GPU 2026-11-10: 255-300 s against 157 s for 4)
    return secs * (width * height / px) * (length / 124)


def cold_seconds(quality: str) -> float:
    rows = _mine(quality)
    cold, warm = [r for r in rows if r["cold"]][-6:], [r for r in rows if not r["cold"]][-12:]
    if cold and warm:
        return max(0.0, statistics.median(r["s"] / (r["px"] * r["frames"]) for r in cold) * statistics.median(r["px"] * r["frames"] for r in cold)
                   - _rate(warm) * statistics.median(r["px"] * r["frames"] for r in cold))
    return COLD if engine_key() == "local" else COLD_REMOTE


def samples(quality: str) -> int:
    return sum(1 for r in _mine(quality) if not r["cold"])


# The writer's new storyboard: seconds a scene, the model's start among them, from this machine's last ones. A fixed
# 4 s a scene was a 12B model's; a 24B one that spills out of the video memory wrote a 10-scene clip in 198 s, and the
# job's bar stood at 99 % for minutes (2026-10-29).
WRITER_FILE = config.DATA_DIR / "writer_timings.json"
WRITER_KEEP = 40


def _load_writer() -> list[dict]:
    try:
        return json.loads(WRITER_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def record_writer(writer: dict, scenes: int) -> None:
    """A storyboard written (the plan's `writer`: model, seconds, cached calls) - not one taken from the LLM cache."""
    if not scenes or writer.get("cached") or not writer.get("seconds"):
        return
    with _lock:
        rows = _load_writer()
        rows.append({"model": writer.get("model"), "scenes": scenes, "s": round(float(writer["seconds"]), 1), "t": int(time.time())})
        WRITER_FILE.write_text(json.dumps(rows[-WRITER_KEEP:], indent=0), encoding="utf-8")


def writer_seconds(model: str, scenes: int, base: float) -> float:
    """A new storyboard of `scenes` by `model` (its name): this model's last ones, else any model's, else `base`."""
    rows = _load_writer()
    mine = [r for r in rows if r["model"] == model][-8:] or rows[-8:]
    if not mine:
        return base
    return statistics.median(r["s"] / r["scenes"] for r in mine) * scenes
