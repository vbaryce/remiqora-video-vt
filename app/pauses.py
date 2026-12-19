"""The pause between two generations (settings key GEN_PAUSE, «Settings» → «General»).

A series of generations - a storyboard's scenes, a graph's nodes, the lab's queued scenes, the beat clip's shots, the
facefix pieces - runs on one worker. With GEN_PAUSE > 0 the worker rests that many seconds between two generations:
the models are unloaded (COMFY.free; the worker process itself is stopped when it still holds much of the RAM), then
the next generation loads them again. Every graph run of the engine passes here (app/engine/comfy.py's Engine.run):
before it `before_generation` waits out what is left of the pause, after it `ended` starts the clock. The text-encoder
pass ahead (jobs.encode_ahead) is not a generation: it neither waits nor starts the clock.

The pause is counted from the end of the last generation: time the studio spends between two generations on its own
(the clip's checks, a voice measurement, the assembly) counts towards it, and the models are unloaded for what is left.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

from . import config

MIN_REST = 0.5          # seconds: less left than this is not worth unloading the models for
_last_done: Optional[float] = None
_waits: list[float] = []   # the pauses waited, seconds (the last 50), for the log and the tests


def choices() -> list[int]:
    """The pause values the settings accept: 0 (no pause), 30 s .. 5 min by 30 s, 5 .. 10 min by 1 min, 10 .. 20 by 2."""
    return list(config.GEN_PAUSE_CHOICES)


def ended() -> None:
    """A generation finished on the worker: the next one waits GEN_PAUSE seconds before it."""
    global _last_done
    _last_done = time.monotonic()


def reset() -> None:
    """Forget the last generation (a fresh start, the tests): the next generation does not wait."""
    global _last_done
    _last_done = None


def remaining() -> float:
    """Seconds still to wait before the next generation (0: none, or no pause set)."""
    delay = int(getattr(config, "GEN_PAUSE", 0) or 0)
    if delay <= 0 or _last_done is None:
        return 0.0
    return max(0.0, delay - (time.monotonic() - _last_done))


def waited() -> list[float]:
    return list(_waits)


async def before_generation(job) -> float:
    """Wait out the pause between the last generation and this one, the models unloaded for it. -> seconds waited.
    No job (work outside the queue), no pause set, a job asked to stop after its scene, or the first generation:
    nothing to wait for."""
    if job is None or getattr(job, "stop_after", False):
        return 0.0
    left = remaining()
    if left < MIN_REST:
        return 0.0
    return await _wait(job, left)


async def _unload() -> None:
    """The models out of the video memory and the RAM: COMFY.free, then the worker process itself when it still holds
    more than its share of the RAM (memory.worker_ram_share: 0.35 on 32 GB; a 20+ GB model leaves torch's arenas
    behind). A failed unload is logged, never fatal: the pause and the generation after it go on."""
    from . import console, memory, sysinfo
    from .engine.comfy import COMFY
    try:
        await COMFY.free()
    except Exception as e:  # noqa: BLE001
        console.trace(f"pause: free failed: {e}")
        return
    if config.ENGINE == "remote" or not COMFY.pid or COMFY.proc is None:
        return
    held, ram = sysinfo.process_ram(COMFY.stats_pid), sysinfo.ram()
    if held and ram and held > ram["total"] * memory.worker_ram_share(ram["total"]):
        try:
            await COMFY.stop()   # a fresh process after the pause; ensure() starts it again at the next generation
        except Exception as e:  # noqa: BLE001
            console.trace(f"pause: worker stop failed: {e}")


async def _wait(job, left: float) -> float:
    delay = int(getattr(config, "GEN_PAUSE", 0) or 0)
    t0 = time.monotonic()
    job.phase = "pause"
    job.progress["pause"] = {"seconds": round(left, 1), "total": delay, "remaining": round(left, 1)}
    try:
        await _unload()
        while left > 0 and not getattr(job, "stop_after", False):
            step = min(1.0, left)
            await asyncio.sleep(step)
            left -= step
            job.progress["pause"]["remaining"] = max(0.0, round(left, 1))
        took = round(time.monotonic() - t0, 1)
        _waits.append(took)
        del _waits[:-50]
        return took
    finally:
        job.progress.pop("pause", None)
        if getattr(job, "status", "") == "running":
            job.phase = "loading"
