"""The pause between two generations (settings key GEN_PAUSE, «Settings» → «General»).

A series of generations - a storyboard's scenes, a graph's nodes, the lab's queued scenes, the beat clip's shots, the
facefix pieces - runs on one worker. With GEN_PAUSE > 0 the worker rests that many seconds between two generations:
the models are unloaded (COMFY.free; the worker process itself is stopped when it still holds much of the RAM), then
the next generation loads them again. Every graph run of the engine passes here (app/engine/comfy.py's Engine.run):
before it `before_generation` waits out what is left of the pause, after it `ended` starts the clock. The text-encoder
pass ahead (jobs.encode_ahead) is not a generation: it neither waits nor starts the clock.

The pause is counted from the end of the last generation: time the studio spends between two generations on its own
(the clip's checks, a voice measurement, the assembly) counts towards it, and the models are unloaded for what is left.
There is no pause after the last generation: jobs.worker calls clear_rest when its queue is empty, so the rest never
outlives the series and a job the user launches by hand starts at once (its first generation never waits the pause).
"""
from __future__ import annotations

import asyncio
import re
import time
from typing import Optional

from . import config

MIN_REST = 0.5          # seconds: less left than this is not worth unloading the models for
_HHMM = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")
_last_done: Optional[float] = None
_manual_until: Optional[float] = None   # the pause asked from the status bar (plan P5): time.monotonic() it ends
_skipped: set[str] = set()              # jobs whose «Passer la pause» was pressed (plan P5)
_waits: list[float] = []   # the pauses waited, seconds (the last 50), for the log and the tests


def choices() -> list[int]:
    """The pause values the settings accept: 0 (no pause), 30 s .. 5 min by 30 s, 5 .. 10 min by 1 min, 10 .. 20 by 2."""
    return list(config.GEN_PAUSE_CHOICES)


def ended() -> None:
    """A generation finished on the worker: the next one waits GEN_PAUSE seconds before it."""
    global _last_done
    _last_done = time.monotonic()


def reset() -> None:
    """Forget the last generation, the manual pause and the skips (a fresh start, the tests): the next generation does
    not wait."""
    global _last_done, _manual_until
    _last_done = None
    _manual_until = None
    _skipped.clear()


def clear_rest() -> None:
    """The queue is empty: the last generation leaves no pause (the countdown stops, the next job starts at once)."""
    global _last_done
    _last_done = None


def manual_remaining() -> float:
    """Seconds left of the pause asked from the status bar (0: none)."""
    if _manual_until is None:
        return 0.0
    return max(0.0, _manual_until - time.monotonic())


def start_manual(seconds: int) -> float:
    """A pause asked from the status bar: the next generation (and one waiting now) waits `seconds`; 0 cancels it."""
    global _manual_until
    s = int(seconds or 0)
    _manual_until = time.monotonic() + s if s > 0 else None
    return manual_remaining()


def skip_manual() -> None:
    """Drop the pause asked from the status bar."""
    global _manual_until
    _manual_until = None


def _minutes(hhmm: str) -> Optional[int]:
    m = _HHMM.fullmatch(str(hhmm or "").strip())
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def night_remaining(now: Optional[float] = None) -> float:
    """Seconds left of the quiet hours (PAUSE_FROM .. PAUSE_TO, local time; empty or equal: none). Inside the window a
    generation waits for its end; a window across midnight works (23:00 .. 07:00)."""
    a, b = _minutes(getattr(config, "PAUSE_FROM", "")), _minutes(getattr(config, "PAUSE_TO", ""))
    if a is None or b is None or a == b:
        return 0.0
    t = time.localtime(now)
    now_s = t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec
    start, end = a * 60, b * 60
    if start < end:
        return float(end - now_s) if start <= now_s < end else 0.0
    return float(86400 - now_s + end) if now_s >= start else (float(end - now_s) if now_s < end else 0.0)


def _rest_remaining() -> float:
    delay = int(getattr(config, "GEN_PAUSE", 0) or 0)
    if delay <= 0 or _last_done is None:
        return 0.0
    return max(0.0, delay - (time.monotonic() - _last_done))


def remaining() -> float:
    """Seconds still to wait before the next generation (0: none, no pause set). The longest of: the rest of GEN_PAUSE
    since the last generation, the pause asked from the status bar, the quiet hours."""
    return max(_rest_remaining(), manual_remaining(), night_remaining())


def state() -> dict:
    """What pause is in force now, for /api/system and the header: remaining seconds, where they come from, the manual
    pause choices and the quiet hours."""
    return {"remaining": round(remaining(), 1), "rest": round(_rest_remaining(), 1),
            "manual": round(manual_remaining(), 1), "night": round(night_remaining(), 1),
            "manual_choices": list(getattr(config, "MANUAL_PAUSE_CHOICES", ())),
            "from": getattr(config, "PAUSE_FROM", ""), "to": getattr(config, "PAUSE_TO", "")}


def skip(job_id: str) -> bool:
    """«Passer la pause»: the job stops waiting its pause now (the pause asked from the status bar is dropped too). True
    when it was waiting one, False otherwise."""
    from . import jobs
    job = jobs.JOBS.get(job_id)
    if job is None or getattr(job, "phase", "") != "pause":
        return False
    _skipped.add(job_id)
    skip_manual()
    return True


def waited() -> list[float]:
    return list(_waits)


async def before_generation(job) -> float:
    """Wait out the pause between the last generation and this one, the models unloaded for it. -> seconds waited.
    No job (work outside the queue), no pause set, a job asked to stop after its scene, or the first generation:
    nothing to wait for."""
    if job is None or getattr(job, "stop_after", False):
        return 0.0
    _skipped.discard(job.id)
    left = remaining()
    if left < MIN_REST:
        return 0.0
    return await _wait(job, left)


async def _unload() -> None:
    """The models out of the video memory and the RAM: COMFY.free, then the worker process itself when it still holds
    more than its share of the RAM (memory.worker_ram_share: 0.35 on 32 GB; a 20+ GB model leaves torch's arenas
    behind). A failed unload is logged, never fatal: the pause and the generation after it go on."""
    from . import console, jobs, memory, sysinfo
    from .engine.comfy import COMFY
    try:
        await COMFY.free()
    except Exception as e:  # noqa: BLE001
        console.trace(f"pause: free failed: {e}")
        return
    if config.ENGINE == "remote" or not COMFY.pid or COMFY.proc is None:
        return
    held, ram = sysinfo.process_ram(COMFY.stats_pid), sysinfo.ram()
    bloated = bool(held and ram and held > ram["total"] * memory.worker_ram_share(ram["total"]))
    if bloated or jobs._stale_reason():   # RAM left or video memory still held after free() (plan P1/P4): a fresh process
        try:
            await COMFY.stop()   # a fresh process after the pause; ensure() starts it again at the next generation
            jobs.KEPT.clear()    # a new process has no kept conditioning (h3nodes.STORE) for the keys of the old one
        except Exception as e:  # noqa: BLE001
            console.trace(f"pause: worker stop failed: {e}")


async def _wait(job, left: float) -> float:
    delay = int(getattr(config, "GEN_PAUSE", 0) or 0)
    t0 = time.monotonic()
    job.phase = "pause"
    job.progress["pause"] = {"seconds": round(left, 1), "total": delay, "remaining": round(left, 1), "manual": 0.0, "night": 0.0}
    try:
        await _unload()
        while True:
            if getattr(job, "stop_after", False) or job.id in _skipped:
                break
            left = remaining()   # the quiet hours, the manual pause and a skip can change it while it waits
            if left <= 0:
                break
            job.progress["pause"].update(remaining=round(left, 1), manual=round(manual_remaining(), 1), night=round(night_remaining(), 1))
            await asyncio.sleep(min(0.5, left))
        took = round(time.monotonic() - t0, 1)
        _waits.append(took)
        del _waits[:-50]
        return took
    finally:
        _skipped.discard(job.id)
        job.progress.pop("pause", None)
        if getattr(job, "status", "") == "running":
            job.phase = "loading"
