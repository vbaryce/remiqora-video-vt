"""The pause between generations, without a GPU: the choices 30 s .. 20 min, the settings key GEN_PAUSE, the gate every
engine run passes (app/engine/comfy.py's Engine.run), the unload and the cancel.

    .venv\\Scripts\\python.exe tools\\test_pauses.py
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

from app import config, jobs, main, pauses, settings  # noqa: E402
from app.engine import comfy  # noqa: E402

failed = 0


def ok(cond, what: str) -> None:
    global failed
    print(("  ok   " if cond else "  FAIL ") + what)
    failed += 0 if cond else 1


def make_job() -> jobs.Job:
    return jobs.Job(id="pausetest", params={}, kind="render", status="running")


class FakeWorker:
    def __init__(self) -> None:
        self.calls = 0

    async def run(self, graph, on_node, on_progress):
        self.calls += 1
        return {"outputs": {}}


KEYS = list(settings.KEYS)
REAL = {k: getattr(config, k) for k in KEYS}
REAL_FILE = settings.FILE
REAL_UNLOAD = pauses._unload
tmp = tempfile.TemporaryDirectory()
settings.FILE = Path(tmp.name) / "settings.json"   # never the owner's data/settings.json
try:
    print("the choices")
    ch = pauses.choices()
    ok(ch[0] == 0 and ch[1] == 30 and ch[-1] == 1200, "0 (off), 30 s the shortest pause, 20 min the longest")
    ok(all(b - a == 30 for a, b in zip(ch[1:11], ch[2:11])), "30 s .. 5 min by 30 s")
    ok(all(b - a == 60 for a, b in zip(ch[10:16], ch[11:16])), "5 .. 10 min by 1 min")
    ok(all(b - a == 120 for a, b in zip(ch[16:], ch[17:])), "10 .. 20 min by 2 min")
    ok(list(ch) == sorted(set(ch)), "ascending, no duplicate")
    ok(all(isinstance(x, int) for x in ch), "whole seconds")

    print("the setting GEN_PAUSE")
    asyncio.run(main.app_settings_post(main.SettingsPatch(values={"GEN_PAUSE": 90})))
    ok(config.GEN_PAUSE == 90 and json.loads(settings.FILE.read_text(encoding="utf-8")).get("GEN_PAUSE") == 90, "saved at once under GEN_PAUSE")
    view = main.app_settings_get()["pause"]
    ok(view["value"] == 90 and view["choices"] == ch and view["own"], "the settings page reads it back with its choices")
    config.GEN_PAUSE = 0
    settings.apply(settings.saved())
    ok(config.GEN_PAUSE == 90, "a restart reads the saved value")
    try:
        asyncio.run(main.app_settings_post(main.SettingsPatch(values={"GEN_PAUSE": 45})))
        ok(False, "a value outside the choices is refused")
    except Exception as e:   # HTTPException 400
        ok(getattr(e, "status_code", 0) == 400, "a value outside the choices is refused")

    print("the gate")
    pauses.reset()
    config.GEN_PAUSE = 0
    ok(asyncio.run(pauses.before_generation(make_job())) == 0.0, "no pause set: the next generation starts at once")
    config.GEN_PAUSE = 30
    ok(pauses.remaining() == 0.0, "nothing ran yet: no pause before the first generation")
    pauses.ended()
    ok(28.0 < pauses.remaining() <= 30.0, "a finished generation starts the clock")
    j = make_job()
    j.stop_after = True
    ok(asyncio.run(pauses.before_generation(j)) == 0.0, "«stop after the current scene»: no pause")

    print("Engine.run: then pause, unload, run again")
    unloads: list[int] = []

    async def fake_unload() -> None:
        unloads.append(1)

    pauses._unload = fake_unload
    e = comfy.Engine.__new__(comfy.Engine)
    worker = FakeWorker()
    object.__setattr__(e, "local", worker)
    object.__setattr__(e, "remote", FakeWorker())
    config.ENGINE = "local"
    j = make_job()
    jobs.JOBS[j.id] = j
    jobs._current.update(id=j.id, task=None)
    config.GEN_PAUSE = 2
    pauses.reset()
    pauses.ended()
    t0 = time.monotonic()
    out = asyncio.run(e.run({"1": {}}, lambda n: None, lambda v, m, n: None))
    took = time.monotonic() - t0
    ok(out == {"outputs": {}} and worker.calls == 1, "the generation ran once")
    ok(took >= 1.8, "it waited out the pause before the generation")
    ok(unloads == [1], "the models were unloaded for the pause")
    ok(j.phase == "loading" and "pause" not in j.progress, "the pause's state is cleared, the job is loading again")

    pauses.reset()
    pauses.ended()
    t0 = time.monotonic()
    asyncio.run(e.run({}, lambda n: None, lambda v, m, n: None, generation=False))
    ok(time.monotonic() - t0 < 0.5, "the text-encoder pass ahead does not wait")
    ok(pauses.remaining() > 1.5, "and does not start the pause's clock")

    print("a cancelled pause")
    unloads.clear()

    async def scenario() -> None:
        jj = make_job()
        jobs.JOBS[jj.id] = jj
        jobs._current.update(id=jj.id, task=None)
        config.GEN_PAUSE = 30
        pauses.reset()
        pauses.ended()
        task = asyncio.ensure_future(pauses.before_generation(jj))
        await asyncio.sleep(0.15)
        ok(jj.phase == "pause" and jj.progress.get("pause", {}).get("remaining", 0) > 0, "during the pause the job says so")
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        ok("pause" not in jj.progress, "a cancelled pause clears its state")
        jobs.JOBS.pop(jj.id, None)

    asyncio.run(scenario())
    ok(unloads == [1], "the models were unloaded before the countdown")

    print("a series of generations: the first starts at once, a pause between them, none after the last")
    config.GEN_PAUSE = 1
    pauses.reset()
    j = make_job()
    jobs.JOBS[j.id] = j
    jobs._current.update(id=j.id, task=None)
    takes = []
    for _ in range(3):
        t0 = time.monotonic()
        asyncio.run(e.run({"1": {}}, lambda n: None, lambda v, m, n: None))
        takes.append(time.monotonic() - t0)
    ok(takes[0] < 0.5, "the first generation starts at once (nothing ran before it)")
    ok(takes[1] >= 0.8 and takes[2] >= 0.8, "each next generation waits the pause after the one before")
    ok(pauses.remaining() > 0.0, "right after a generation the rest is on the clock")
    pauses.clear_rest()
    ok(pauses.remaining() == 0.0 and pauses.state()["rest"] == 0.0, "the end of the queue clears it: no pause after the last generation")
    src = (ROOT / "app/jobs.py").read_text(encoding="utf-8")
    ok("_queue.empty()" in src and "pauses.clear_rest()" in src, "jobs.worker clears the rest when its queue is empty")
finally:
    pauses._unload = REAL_UNLOAD
    settings.FILE = REAL_FILE
    for k, v in REAL.items():
        setattr(config, k, v)
    pauses.reset()
    jobs._current.update(id=None, task=None)
    jobs.JOBS.pop("pausetest", None)
    tmp.cleanup()

print("FAILED" if failed else "all ok")
sys.exit(1 if failed else 0)
