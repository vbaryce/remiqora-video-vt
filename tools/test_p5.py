"""The pause scheduler, plan P5, without a GPU: the quiet hours (PAUSE_FROM / PAUSE_TO, across midnight too), the pause
asked from the status bar (POST /api/pause, its skip), «Passer la pause» while a job waits (pauses.skip, the route
/api/jobs/{id}/skip-pause), and a scene from the cache that starts neither a pause nor an unload.

    .venv\\Scripts\\python.exe tools\\test_p5.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, jobs, main, pauses, render, settings  # noqa: E402

failed = 0


def ok(cond, what: str) -> None:
    global failed
    print(("  ok   " if cond else "  FAIL ") + what)
    failed += 0 if cond else 1


def make_job(jid: str) -> jobs.Job:
    return jobs.Job(id=jid, params={}, kind="render", status="running")


def at(h: int, m: int, day: int = 15) -> float:
    """A local time on 2026-01-<day> h:m, as epoch seconds."""
    return time.mktime((2026, 1, day, h, m, 0, 0, 0, -1))


KEYS = list(settings.KEYS)
REAL = {k: getattr(config, k) for k in KEYS}
REAL_FILE = settings.FILE
REAL_UNLOAD = pauses._unload
REAL_SHOOT = jobs.shoot
tmp = tempfile.TemporaryDirectory()
settings.FILE = Path(tmp.name) / "settings.json"   # never the owner's data/settings.json
unloads: list[int] = []


async def fake_unload() -> None:
    unloads.append(1)


try:
    print("the quiet hours")
    config.PAUSE_FROM, config.PAUSE_TO = "", ""
    ok(pauses.night_remaining(at(12, 0)) == 0.0, "empty: no quiet hours")
    config.PAUSE_FROM, config.PAUSE_TO = "23:00", "07:00"
    ok(pauses.night_remaining(at(23, 30)) == 7.5 * 3600, "23:30 inside 23:00..07:00: 7 h 30 min left")
    ok(pauses.night_remaining(at(3, 0)) == 4 * 3600, "03:00: 4 h left to 07:00")
    ok(pauses.night_remaining(at(7, 0)) == 0.0 and pauses.night_remaining(at(22, 59)) == 0.0
       and pauses.night_remaining(at(12, 0)) == 0.0, "outside the window (and at its end): no wait")
    config.PAUSE_FROM, config.PAUSE_TO = "09:00", "17:00"
    ok(pauses.night_remaining(at(10, 0)) == 7 * 3600 and pauses.night_remaining(at(8, 59)) == 0.0
       and pauses.night_remaining(at(17, 0)) == 0.0, "a same-day window 09:00..17:00")
    config.PAUSE_FROM, config.PAUSE_TO = "12:00", "12:00"
    ok(pauses.night_remaining(at(12, 0)) == 0.0, "equal ends: off")
    config.PAUSE_FROM, config.PAUSE_TO = "7:05", "bad"
    ok(pauses.night_remaining(at(8, 0)) == 0.0, "a broken or single time: off")

    print("the setting PAUSE_FROM / PAUSE_TO")
    asyncio.run(main.app_settings_post(main.SettingsPatch(values={"PAUSE_FROM": "7:05", "PAUSE_TO": "23:30"})))
    ok(config.PAUSE_FROM == "07:05" and config.PAUSE_TO == "23:30", "HH:MM is saved on config")
    ok(json.loads(settings.FILE.read_text(encoding="utf-8"))["PAUSE_FROM"] == "07:05", "settings.json keeps HH:MM")
    view = main.app_settings_get()["pause"]
    ok(view["from"] == "07:05" and view["to"] == "23:30" and view["manual_choices"] == list(config.MANUAL_PAUSE_CHOICES),
       "the settings page reads them with the pause choices")
    try:
        asyncio.run(main.app_settings_post(main.SettingsPatch(values={"PAUSE_TO": "25:00"})))
        ok(False, "a bad time is refused")
    except Exception as e:   # HTTPException 400
        ok(getattr(e, "status_code", 0) == 400, "a bad time is refused")
    asyncio.run(main.app_settings_post(main.SettingsPatch(values={"PAUSE_FROM": "", "PAUSE_TO": ""})))
    ok(config.PAUSE_FROM == "" and "PAUSE_FROM" not in json.loads(settings.FILE.read_text(encoding="utf-8")),
       "empty: off and dropped from the file")

    print("the pause asked from the status bar")
    pauses.reset()
    config.GEN_PAUSE = 0
    pauses._unload = fake_unload
    paused = main.pause_start(main.PauseRequest(seconds=1800))
    ok(1700 < paused["manual"] <= 1800 and 1700 < pauses.remaining() <= 1800, "30 min: the next generation waits")
    ok(main.app_settings_get()["pause"]["manual_choices"] == [900, 1800, 3600], "the choices: 15 min, 30 min, 1 h")
    try:
        main.pause_start(main.PauseRequest(seconds=45))
        ok(False, "a length outside the choices is refused")
    except Exception as e:
        ok(getattr(e, "status_code", 0) == 400, "a length outside the choices is refused")
    st = main.pause_skip()
    ok(st["manual"] == 0.0 and pauses.remaining() == 0.0, "«skip» with nothing running drops it")
    main.pause_start(main.PauseRequest(seconds=0))
    ok(pauses.manual_remaining() == 0.0, "0 cancels it")

    print("before_generation: a short manual pause is waited out")
    j1 = make_job("p5test1")
    jobs.JOBS[j1.id] = j1
    jobs._current.update(id=j1.id, task=None)
    pauses.start_manual(1)
    t0 = time.monotonic()
    asyncio.run(pauses.before_generation(j1))
    dt = time.monotonic() - t0
    ok(dt >= 0.8, "it waited the manual pause")
    ok(pauses.manual_remaining() == 0.0 and j1.phase == "loading" and "pause" not in j1.progress,
       "after it the clock is back to zero and the job is loading")
    ok(unloads == [1], "the models were unloaded for it")
    jobs.JOBS.pop(j1.id, None)

    print("«Passer la pause» lets a waiting job go")
    unloads.clear()
    j2 = make_job("p5test2")
    jobs.JOBS[j2.id] = j2

    async def scenario() -> None:
        jobs._current.update(id=j2.id, task=None)
        pauses.start_manual(3600)
        task = asyncio.ensure_future(pauses.before_generation(j2))
        await asyncio.sleep(0.2)
        ok(j2.phase == "pause" and j2.progress["pause"]["manual"] > 3000, "while it waits, the job shows the manual pause")
        ok(pauses.skip(j2.id) is True, "skip says the job was waiting")
        t = time.monotonic()
        await task
        ok(time.monotonic() - t < 1.0 and j2.phase == "loading" and "pause" not in j2.progress,
           "skip lets the job go on at once")
        ok(pauses.manual_remaining() == 0.0, "and drops the manual pause too")

    asyncio.run(scenario())
    ok(unloads == [1], "the models were unloaded before the wait")
    ok(pauses.skip(j2.id) is False and pauses.skip("nope") is False, "skip on a job that is not waiting: False")
    try:
        main.skip_job_pause("nope")
        ok(False, "an unknown job: 404")
    except Exception as e:
        ok(getattr(e, "status_code", 0) == 404, "an unknown job: 404")
    ok(main.skip_job_pause(j2.id) == {"ok": True, "skipped": False}, "the route answers for a known job")
    jobs.JOBS.pop(j2.id, None)

    print("skip a GEN_PAUSE rest")
    j3 = make_job("p5test3")
    jobs.JOBS[j3.id] = j3

    async def rest_scenario() -> None:
        jobs._current.update(id=j3.id, task=None)
        config.GEN_PAUSE = 30
        pauses.reset()
        pauses.ended()
        task = asyncio.ensure_future(pauses.before_generation(j3))
        await asyncio.sleep(0.2)
        ok(j3.phase == "pause" and 25 < j3.progress["pause"]["remaining"] <= 30, "the job waits the rest after a scene")
        ok(main.skip_job_pause(j3.id)["skipped"] is True, "the route skips it")
        t = time.monotonic()
        await task
        ok(time.monotonic() - t < 1.0, "the rest is cut short")

    asyncio.run(rest_scenario())
    jobs.JOBS.pop(j3.id, None)
    config.GEN_PAUSE = 0

    print("the quiet hours in remaining()")
    pauses.reset()
    config.PAUSE_FROM, config.PAUSE_TO = time.strftime("%H:%M"), time.strftime("%H:%M", time.localtime(time.time() + 3600))
    ok(600 < pauses.remaining() <= 3600, "now inside a window that ends in an hour: remaining() is about an hour")
    pauses.reset()
    config.PAUSE_FROM, config.PAUSE_TO = "", ""

    print("a scene from the cache: no pause, no unload")
    pauses.reset()
    config.GEN_PAUSE = 30
    pauses.ended()
    waits0 = pauses.waited()
    before = pauses.remaining()
    unloads.clear()
    calls: list[int] = []

    async def no_shoot(*a, **k):
        calls.append(1)
        raise AssertionError("the engine must not be called for a cached scene")

    jobs.shoot = no_shoot
    real_cached = render.is_cached
    render.is_cached = lambda *a, **k: True
    try:
        res = asyncio.run(render.shoot_scene(jobs.Job(id="p5cache", params={}, kind="render", status="running"), "p5cache",
                                              Path(tmp.name) / "shots", "a cat", "scene", 1, 512, 320, 49, [], None, [], "draft"))
    finally:
        render.is_cached = real_cached
    ok(res and res.get("cached") is True and not calls, "the cached shot came from the disk, not the engine")
    ok(pauses.waited() == waits0 and unloads == [], "no pause waited and the models were not unloaded")
    ok(before - pauses.remaining() < 1.0, "and the cache hit does not add waiting time")
finally:
    pauses._unload = REAL_UNLOAD
    jobs.shoot = REAL_SHOOT
    settings.FILE = REAL_FILE
    for k, v in REAL.items():
        setattr(config, k, v)
    pauses.reset()

print("all ok" if not failed else f"FAILED ({failed})")
sys.exit(1 if failed else 0)
