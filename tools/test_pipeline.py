"""P3, the pipeline without a GPU: lips_of / check_clip / voice.measured run in background threads while the NEXT scene
is generated, add_silence (WAN, no sound) is started after that next scene was launched and the checks wait for it;
retakes still happen (deferred until the next shot is in), a continuation waits for its source scene's checks and
retakes (it starts from the take that goes into the video), and «stop after the current scene» still checks the shot
it made.

    .venv/bin/python tools/test_pipeline.py
"""
from __future__ import annotations

import asyncio
import contextlib
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import checks, config, jobs, post, projects, render, videomodels, voice  # noqa: E402
from app import edit as edit_mod  # noqa: E402
from app.planner import check as planner_check  # noqa: E402

failed = 0


def ok(cond, what: str) -> None:
    global failed
    print(("  ok   " if cond else "  FAIL ") + what)
    failed += 0 if cond else 1


@contextlib.contextmanager
def patched(module, **attrs):
    old = {k: getattr(module, k) for k in attrs}
    for k, v in attrs.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


class P:
    def __init__(self, code: str, severe: bool = False) -> None:
        self.code = code
        self.severe = severe


def make_plan(scenes: list[dict], clip: bool = False) -> dict:
    ps = []
    for k, spec in enumerate(scenes):
        s = {"index": k, "id": spec.get("id", chr(ord("a") + k)), "kind": spec.get("kind", "new"),
             "raw": spec["prompt"], "prompt": f"prompt: {spec['prompt']}", "framing": "wide", "seconds": 5}
        if spec.get("shot"):
            s["shot"] = spec["shot"]
        if spec.get("from"):
            s["from"] = spec["from"]
        ps.append(s)
    plan = {"mode": "none", "scenes": ps, "seed": 1}
    if clip:
        plan["clip"] = {"song": "s"}
    return plan


class Harness:
    """A fake render.run world: fake shoot_scene / checks / lips / voice / add_silence that record their times."""

    def __init__(self, plan: dict, card: str = "h3", voice_a: bool = False) -> None:
        self.plan = plan
        self.card = card
        self.voice_a = voice_a
        self.tmp = Path(tempfile.mkdtemp(prefix="pipeline-"))
        (self.tmp / "scenes").mkdir()
        self.calls: list[dict] = []
        self.events: list[tuple] = []
        self.fail = {}          # scene id -> how many first takes get a severe problem
        self.check_count: dict[str, int] = {}
        self.silence_delay = 0.0
        self.silence_done: set[str] = set()
        self.check_saw_silence: dict[str, bool] = {}
        self.check_seen: list[tuple] = []
        self.gates: dict[tuple, threading.Event] = {}   # (kind "check"|"lips"|"voice"|"silence", scene id)
        self.shoot_wait: dict[str, list[tuple[str, str]]] = {}   # scene id -> [(kind, target scene)] to wait for
        self.overlap: dict[str, dict] = {}
        self.stop_after_after_a = False

    def gate(self, kind: str, sid: str) -> threading.Event:
        return self.gates.setdefault((kind, sid), threading.Event())

    def trigger(self, kind: str, sid: str) -> None:
        self.gate(kind, sid).set()

    def sid_of(self, prompt: str) -> str:
        return next(s["id"] for s in self.plan["scenes"] if s["raw"] == prompt)

    async def shoot(self, job, pid, shots_dir, prompt, kind, seed, w, h, length, loras, start, refs, quality,
                    on_start=None, label="", model="h3", track=None, track_start=0.0, old_prompt=None, ref=None,
                    end=None, ahead=False, audio=None, audio_from=0.0, defer_silence=False):
        sid = self.sid_of(prompt)
        key = f"{sid}_{seed}"
        mp4, png = Path(shots_dir) / f"{key}.mp4", Path(shots_dir) / f"{key}.png"
        call = {"sid": sid, "seed": seed, "start": str(start) if start else None, "model": model, "key": key,
                "defer_silence": defer_silence, "t0": time.monotonic(), "t1": None}
        self.calls.append(call)
        if on_start:
            on_start(key)
        self.events.append(("shoot_start", sid, seed, call["t0"]))
        waits = self.shoot_wait.get(sid, [])
        if waits:
            got = {}
            for kind_w, target in waits:
                ev = self.gate(kind_w, target)
                got[f"{kind_w}:{target}"] = await asyncio.to_thread(ev.wait, 2.0)
            self.overlap[sid] = got
        await asyncio.sleep(0.02)
        call["t1"] = time.monotonic()
        self.events.append(("shoot_end", sid, seed, call["t1"]))
        if self.stop_after_after_a and sid == "a" and seed == 101:
            job.stop_after = True
        return {"key": key, "mp4": mp4, "png": png, "cached": False, "seconds": 0.02, "model": model}

    def check_clip(self, mp4, face, hero, framing, people):
        sid, seed = Path(mp4).stem.split("_")
        self.events.append(("check_start", sid, int(seed), time.monotonic()))
        self.trigger("check", sid)
        saw = (not self.nosound) or (sid in self.silence_done)
        self.check_saw_silence[sid] = saw
        self.check_seen.append((sid, int(seed), saw))
        time.sleep(0.01)
        n = self.check_count.get(sid, 0) + 1
        self.check_count[sid] = n
        return [P("black", True)] if n <= self.fail.get(sid, 0) else []

    def lips_of(self, plan, s, mp4, length):
        sid, seed = Path(mp4).stem.split("_")
        self.events.append(("lips_start", sid, int(seed), time.monotonic()))
        self.trigger("lips", sid)
        time.sleep(0.01)
        return 0.5

    def measured(self, mp4, sample, frm, secs):
        sid, seed = Path(mp4).stem.split("_")
        self.events.append(("voice_start", sid, int(seed), time.monotonic()))
        self.trigger("voice", sid)
        time.sleep(0.01)
        return {"score": 0.9}

    def add_silence(self, mp4):
        sid, seed = Path(mp4).stem.split("_")
        self.events.append(("silence_start", sid, int(seed), time.monotonic()))
        self.trigger("silence", sid)
        time.sleep(self.silence_delay)
        self.silence_done.add(sid)
        self.events.append(("silence_end", sid, int(seed), time.monotonic()))

    def voice_ref(self, proj, plan, s, c, tpath):
        if self.voice_a and s["id"] == "a":
            return {"lora": {"id": "x", "strength": 1.0}, "voice": self.tmp / "v.wav", "from": 0.0, "secs": 2.0,
                    "identity": 1.0}
        return None

    def index(self, name: str, sid: str, seed: int | None = None) -> int:
        for k, ev in enumerate(self.events):
            if ev[0] == name and ev[1] == sid and (seed is None or ev[2] == seed):
                return k
        return -1

    def calls_of(self, sid: str) -> list[dict]:
        return [c for c in self.calls if c["sid"] == sid]


def run_case(hs: Harness) -> tuple[dict, jobs.Job, dict]:
    plan = hs.plan
    n = len(plan["scenes"])
    proj = {"id": "p1", "plan": plan, "settings": {"quality": "draft", "aspect": "16:9"}, "renders": {}}
    card = videomodels.card(hs.card)
    hs.nosound = not card.sound

    async def fake_finish(job, folder, ed, stem, w, h, aspect, track, out, synced=False, fit=None):
        return {"video": "v.mp4"}

    patches = [
        (render, {"shoot_scene": hs.shoot, "lips_of": hs.lips_of, "add_silence": hs.add_silence,
                  "voice_ref": hs.voice_ref, "finish": fake_finish, "preview": lambda p, quality=None: {
                      "scenes": ["shoot"] * n, "tracks": [None] * n, "seconds": 1.0, "takes": [[] for _ in range(n)]},
                  "size": lambda st, c=None: (64, 64), "scene_spec": lambda plan_, st, s: (card, 64, 64, 9),
                  "one_scene": lambda *a, **k: 10.0, "ref_photos": lambda *a, **k: [],
                  "face_ref": lambda *a, **k: None, "hero_photo": lambda *a, **k: None,
                  "unlike_frame": lambda s: None, "still_retake": lambda plan_, s: False}),
        (checks, {"check_clip": hs.check_clip, "calm": lambda found, framing=None, stylized=False: found,
                  "severe": lambda found: any(p.severe for p in found),
                  "better": lambda new, old: sum(1 for p in new if p.severe) < sum(1 for p in old if p.severe),
                  "public": lambda found: found, "saved": lambda mp4: [], "name": lambda code: code,
                  "mute": lambda lips: lips is not None and lips < 0.01}),
        (render.prompts, {"shots_timeline": lambda plan_, s: False, "stylized": lambda plan_: False}),
        (render.model_prompts, {"for_model": lambda cid, plan_, s: s["raw"], "for_id": lambda plan_, s: s["raw"]}),
        (projects, {"load": lambda pid: proj, "save": lambda p: None, "folder": lambda pid: hs.tmp}),
        (edit_mod, {"resolve": lambda *a, **k: {"duration": 5.0}}),
        (post, {"output_of": lambda st: {}}),
        (jobs, {"cold_extra": lambda *a, **k: 0.0}),
        (voice, {"measured": hs.measured}),
        (planner_check, {"plan": lambda p: p}),
        (videomodels, {"weights_missing": lambda c: []}),
        (config, {"H3_TE_AHEAD": False, "ENGINE": "local"}),
    ]
    job = jobs.Job(id="pipe", params={}, kind="render", status="running")
    with contextlib.ExitStack() as stack:
        for mod, attrs in patches:
            stack.enter_context(patched(mod, **attrs))
        res = asyncio.run(render.run(job, "p1"))
    return res, job, proj


try:
    print("checks run while the next scene generates")
    hs = Harness(make_plan([{"prompt": "scene a", "shot": "sing", "id": "a"}, {"prompt": "scene b", "id": "b"}], clip=True),
                 voice_a=True)
    hs.shoot_wait["b"] = [("check", "a"), ("lips", "a"), ("voice", "a")]
    res, job, proj = run_case(hs)
    ok(hs.overlap.get("b", {}).get("check:a") is True, "check_clip of scene a ran during scene b's generation")
    ok(hs.overlap.get("b", {}).get("lips:a") is True, "lips_of of scene a ran during scene b's generation")
    ok(hs.overlap.get("b", {}).get("voice:a") is True, "voice.measured of scene a ran during scene b's generation")
    ok(hs.index("shoot_start", "b") < hs.index("check_start", "a") < hs.index("shoot_end", "b"),
       "check_clip a started after b was launched and finished before b ended")
    ok(hs.index("shoot_start", "b") < hs.index("lips_start", "a") < hs.index("shoot_end", "b"),
       "lips_of a started after b was launched and finished before b ended")
    ok(len(res["shots"]) == 2 and all(r["status"] == "done" for r in job.progress["scenes"]),
       "both scenes are recorded and done")
    ok(res["shots"][0].get("lips") == 0.5 and res["shots"][0].get("voice") == {"score": 0.9},
       "the lips and voice results land on the take")
    ok(len(hs.calls_of("a")) == 1 and len(hs.calls_of("b")) == 1, "no retake for clean checks")
    ok(all(c["defer_silence"] for c in hs.calls), "render.run asks shoot_scene to defer add_silence")

    print("a retake is decided after the next shot and still happens")
    hs = Harness(make_plan([{"prompt": "scene a", "id": "a"}, {"prompt": "scene b", "id": "b"}]))
    hs.fail = {"a": 1}
    hs.shoot_wait["b"] = [("check", "a")]
    res, job, proj = run_case(hs)
    a_calls, b_calls = hs.calls_of("a"), hs.calls_of("b")
    ok(hs.overlap.get("b", {}).get("check:a") is True, "the severe check of a was found while b was being generated")
    ok(len(a_calls) == 2 and a_calls[1]["seed"] == 101 + 7919, "scene a is shot again with the retake seed (seed + 7919)")
    ok(a_calls[1]["t0"] > b_calls[0]["t1"], "the retake runs after the next scene's shot is in")
    ok(res["shots"][0]["key"] == f"a_{101 + 7919}" and res["shots"][0]["seed"] == 101 + 7919,
       "the retaken take goes into the video")
    ok(proj["plan"]["scenes"][0]["seed"] == 101 + 7919 and 101 + 7919 in proj["plan"]["scenes"][0]["takes"],
       "the storyboard keeps the chosen retake seed and both takes")
    ok(len(res["shots"]) == 2 and res["complete"] is True, "the render is complete with both scenes")

    print("a continuation waits for its source scene's checks and retake")
    hs = Harness(make_plan([{"prompt": "scene a", "id": "a"},
                            {"prompt": "scene b", "id": "b", "kind": "continue", "from": "a"}]))
    hs.fail = {"a": 1}
    res, job, proj = run_case(hs)
    a_calls, b_calls = hs.calls_of("a"), hs.calls_of("b")
    ok(len(a_calls) == 2 and len(b_calls) == 1, "a was retaken, b was shot once")
    ok(a_calls[0]["t1"] < a_calls[1]["t0"], "the retake of a runs after its first take")
    ok(b_calls[0]["t0"] > a_calls[1]["t1"], "b is not started until a's retake is in (no stale last frame)")
    ok(b_calls[0]["start"] == str(hs.tmp / "scenes" / f"a_{101 + 7919}.png"),
       "the continuation starts from the retaken take's last frame")
    ok(res["shots"][1]["kind"] == "continue" and res["shots"][1]["key"] == "b_102" and res["complete"] is True,
       "the continuation is shot and recorded with its own key")
    ok(hs.index("shoot_end", "a", 101 + 7919) < hs.index("shoot_start", "b"),
       "event order: a's retake ends before b starts")

    print("add_silence (WAN, no sound) starts after the next scene was launched; checks wait for it")
    hs = Harness(make_plan([{"prompt": "scene a", "id": "a"}, {"prompt": "scene b", "id": "b"}]), card="wan5b")
    hs.silence_delay = 0.05
    hs.shoot_wait["b"] = [("silence", "a")]
    res, job, proj = run_case(hs)
    ok(hs.overlap.get("b", {}).get("silence:a") is True, "add_silence of a ran during b's generation")
    ok(0 <= hs.index("shoot_start", "b") < hs.index("silence_start", "a") < hs.index("shoot_end", "b"),
       "add_silence is postponed until after the next scene was launched")
    ok(hs.check_saw_silence.get("a") is True and hs.check_saw_silence.get("b") is True,
       "check_clip of a shot of a mute model runs only after its silent track is in")
    starts = [e for e in hs.events if e[0] == "silence_start"]
    ok(len(starts) == 2 and len(hs.calls) == 2 and all(c["model"] == "wan5b" and c["defer_silence"] for c in hs.calls),
       "one silent track per shot, asked for by render.run (defer_silence)")
    ok(len(res["shots"]) == 2 and all(r["status"] == "done" for r in job.progress["scenes"]),
       "both WAN scenes are recorded and done")

    print("a retake of a mute-model scene gets its own silent track before the checks")
    hs = Harness(make_plan([{"prompt": "scene a", "id": "a"}, {"prompt": "scene b", "id": "b"}]), card="wan5b")
    hs.silence_delay = 0.02
    hs.fail = {"a": 1}
    res, job, proj = run_case(hs)
    a_sil = [e[2] for e in hs.events if e[0] == "silence_start" and e[1] == "a"]
    ok(a_sil == [101, 101 + 7919], "the retake of a mute-model scene also gets add_silence (once per take)")
    ok(("a", 101 + 7919, True) in hs.check_seen and ("a", 101, True) in hs.check_seen,
       "the checks of both takes waited for their silent tracks")
    ok(res["shots"][0]["key"] == f"a_{101 + 7919}" and all(c["defer_silence"] for c in hs.calls_of("a")),
       "the retaken take is kept and silence was never added inside shoot_scene")

    print("«stop after the current scene» still checks and retakes the shot it made")
    hs = Harness(make_plan([{"prompt": "scene a", "id": "a"}, {"prompt": "scene b", "id": "b"}]))
    hs.fail = {"a": 1}
    hs.stop_after_after_a = True
    res, job, proj = run_case(hs)
    ok(len(hs.calls_of("a")) == 2 and res["shots"][0]["key"] == f"a_{101 + 7919}",
       "the scene shot before the stop is checked and retaken as before")
    ok(len(hs.calls_of("b")) == 0 and job.progress["scenes"][1]["status"] == "skipped" and res["complete"] is False,
       "the next scene is skipped and the render is not complete")
finally:
    pass

print("FAILED" if failed else "all ok")
sys.exit(1 if failed else 0)
