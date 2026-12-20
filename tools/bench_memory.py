"""Measure the memory and the disk writes of a generation on this machine (plan P1, plan P7): peak video memory, worker
RAM, commit, duration, the bytes the worker wrote, the page file in use (peak and growth) and the GPU temperature, on the
studio's own path (jobs.shoot -> the worker -> ComfyUI; Krea 2 through picture.generate), under the current memory
profile (app/memory.py).

    .venv\\Scripts\\python.exe tools\\bench_memory.py --model h3 --quality draft --seconds 5
    .venv\\Scripts\\python.exe tools\\bench_memory.py --all

Needs Windows, the GPU, the engine (engine/) and the model's weights; the studio must not be shooting at the same time.
Prints the profile and its worker options, samples every second (data/bench_memory.csv: bytes written, page file, RAM,
VRAM, temperature), writes data/bench_memory.json and checks the targets: peak video memory <= budget - reserve + 0.5 GB
(7.5 GB on an 8 GB card in the low profile), worker RAM under the restart share, commit left above the reserve, plan P7:
bytes written <= the video file + 128 MB (the video and the logs) and the page file growing by 0.5 GB at most. Run it
before and after the update on the same scene: the two results are the before/after table. Exit code: 0 ran, 1 a
scene failed, 2 not runnable here.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, diskio, jobs, memory, picture, sysinfo, videomodels  # noqa: E402
from app.engine import graphs  # noqa: E402
from app.engine.comfy import COMFY, EngineError  # noqa: E402

PROMPT = ("A young woman in a red coat walks along a rainy night embankment, stops under a street lamp and smiles "
          "into the camera. Slow push-in, cinematic light, natural motion.")


class Sampler(threading.Thread):
    """Samples once a second while a scene runs: the card, the worker's RAM, system RAM, commit, the page file in use
    and the bytes the worker wrote since the sampler started (plan P7)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.t0 = time.monotonic()
        self.rows: list[dict] = []
        self.job = ""
        self.model = ""
        self._written = 0
        self._prev_w: int | None = None

    def sample(self) -> dict:
        v, r, c = sysinfo.vram(force=True), sysinfo.ram(), sysinfo.commit()
        pid = COMFY.stats_pid if COMFY.pid else None
        w = sysinfo.process_ram(pid) if pid else None
        io = diskio.process_io(pid) if pid else None
        if io is not None:
            wb = io["write_bytes"]
            if self._prev_w is not None:
                self._written += (wb - self._prev_w) if wb >= self._prev_w else wb
            self._prev_w = wb
        m = diskio.mem()
        row = {"t": round(time.monotonic() - self.t0, 1), "vram_used": v["used"] if v else None,
               "gpu_temp": v.get("temp") if v else None, "ram_used": r["used"] if r else None,
               "ram_free": m.get("ram_free_gb"), "worker_ram": w, "commit_used": c["used"] if c else None,
               "pagefile_used_gb": m.get("pagefile_used_gb"),
               "written_bytes": self._written if self._prev_w is not None else None}
        self.rows.append(row)
        return row

    def run(self) -> None:
        while not self.stop.wait(1.0):
            self.sample()

    def peak(self, key: str):
        vals = [x[key] for x in self.rows if x.get(key) is not None]
        return max(vals) if vals else None


BENCH_COLUMNS = ["when", "job", "model", "t", "written_bytes", "pagefile_used_gb", "ram_free_gb", "ram_used_gb",
                 "worker_ram_gb", "commit_used_gb", "vram_used_gb", "gpu_temp_c"]


def write_csv(sampler: Sampler, when: str) -> None:
    """Append the sampler's rows to data/bench_memory.csv (the plan P7 CSV of a bench: bytes written, page file, ...)."""
    try:
        path = config.DATA_DIR / "bench_memory.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", encoding="utf-8", newline="") as f:
            if new:
                f.write(",".join(BENCH_COLUMNS) + "\n")
            for x in sampler.rows:
                vals = [when, sampler.job, sampler.model, x.get("t"), x.get("written_bytes"), x.get("pagefile_used_gb"),
                        x.get("ram_free"), x.get("ram_used"), x.get("worker_ram"), x.get("commit_used"), x.get("vram_used"),
                        x.get("gpu_temp")]
                f.write(",".join("" if v is None else str(v) for v in vals) + "\n")
    except OSError as e:
        print(f"  bench CSV: {e}")


def verdict(prof: dict, sampler: Sampler, commit: dict | None) -> dict:
    peak_vram, peak_worker = sampler.peak("vram_used"), sampler.peak("worker_ram")
    peak_commit = sampler.peak("commit_used")
    out: dict = {"peak_vram_gb": peak_vram, "peak_worker_ram_gb": peak_worker, "peak_commit_gb": peak_commit}
    # plan P7: the bytes the worker wrote during the generation and the page file in use
    out["written_mb"] = round(sampler._written / diskio.MB, 1) if sampler._prev_w is not None else None
    pfs = [x["pagefile_used_gb"] for x in sampler.rows if x.get("pagefile_used_gb") is not None]
    if pfs:
        out.update(pagefile_start_gb=pfs[0], pagefile_peak_gb=max(pfs), pagefile_growth_gb=round(max(0.0, max(pfs) - pfs[0]), 2))
    out["temp_max_c"] = sampler.peak("gpu_temp")
    if peak_vram is not None and prof["vram_budget_gb"]:
        # the worker may use the budget minus the reserve; +0.5 GB slack for the driver's own bookkeeping
        limit = round(prof["vram_budget_gb"] - prof["reserve_vram_gb"] + 0.5, 1)
        out.update(vram_target_gb=limit, vram_ok=peak_vram <= limit)
    if peak_worker is not None and prof["ram_gb"]:
        limit = round(prof["ram_gb"] * prof["worker_ram_share"], 1)
        out.update(worker_ram_limit_gb=limit, worker_ram_ok=peak_worker <= limit)
    if peak_commit is not None and commit:
        out.update(commit_limit_gb=commit["limit"], commit_left_gb=round(commit["limit"] - peak_commit, 1),
                   commit_ok=commit["limit"] - peak_commit >= 2.0)
    return out


async def one(args, model: str, stamp: str, prompt: str) -> dict:
    """Runs one generation and samples the memory around it. -> the measurement (raises EngineError when it can't run)."""
    card = videomodels.card(model)
    job = jobs.Job(id=f"bench{stamp}", params={}, kind="scene" if model != "krea2" else "frame", status="running")
    sampler, t0 = Sampler(), time.time()
    sampler.job, sampler.model = f"bench{stamp}", model
    sampler.sample()
    sampler.start()
    try:
        if model == "krea2":
            dest = config.OUTPUT_DIR / f"bench_{stamp}_krea2.png"
            await picture.generate(job, prompt, args.seed, 1024, 576, dest)
            shot = {"model": "krea2", "file": str(dest), "w": 1024, "h": 576}
        else:
            w, h = videomodels.size(card, graphs.ASPECTS[args.aspect], args.quality)
            length = videomodels.frames(card, args.seconds)
            mp4, png = await jobs.shoot(job, prompt, w, h, length, args.seed, [], None, f"h3studio/bench_{stamp}_{card.id}",
                                        args.quality, model=card.id)
            dest = config.OUTPUT_DIR / f"bench_{stamp}_{card.id}.mp4"
            shutil.move(mp4, dest)
            if png:
                shutil.move(png, config.OUTPUT_DIR / f"bench_{stamp}_{card.id}.png")
            shot = {"model": card.id, "file": str(dest), "w": w, "h": h, "length": length}
    finally:
        sampler.sample()
        sampler.stop.set()
        sampler.join(timeout=2)
        write_csv(sampler, datetime.now().isoformat(timespec="seconds"))
    shot["seconds"] = round(time.time() - t0, 1)
    shot.update(verdict(memory.profile(), sampler, sysinfo.commit()))
    if dest.exists():
        shot["video_mb"] = round(dest.stat().st_size / diskio.MB, 1)
        if shot.get("written_mb") is not None:
            shot["write_target_mb"] = round(shot["video_mb"] + 128, 1)   # the video + the logs and journals
            shot["write_ok"] = shot["written_mb"] <= shot["write_target_mb"]
    if shot.get("pagefile_growth_gb") is not None:
        shot["pagefile_ok"] = shot["pagefile_growth_gb"] <= 0.5
    return shot


def main_cli() -> int:
    ap = argparse.ArgumentParser(description="Remiqora Video: measure the memory of one generation (plan P1)")
    ap.add_argument("--model", default="h3", help="h3 | ltx25 | ltx23 | wan5b | wan5b_fast | krea2 (default h3)")
    ap.add_argument("--all", action="store_true", help="every installed video model and Krea 2, when installed")
    ap.add_argument("--quality", default="draft", choices=("draft", "final"))
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--aspect", default="16:9", choices=list(graphs.ASPECTS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prompt", default=PROMPT)
    args = ap.parse_args()

    if config.ENGINE != "local":
        print("bench_memory measures this computer's local worker: set ENGINE=local (the studio is in remote mode).")
        return 2
    prof = memory.profile()
    commit = sysinfo.commit()
    print(f"memory profile: {prof['offload']} (VRAM {prof['vram_gb']} GB, budget {prof['vram_budget_gb']} GB, "
          f"reserve {prof['reserve_vram_gb']} GB; RAM {prof['ram_gb']} GB; writer {prof['writer_device']} -ngl {prof['writer_ngl']})")
    print("worker options:", " ".join(memory.worker_args(prof)) or "none")
    if commit:
        print(f"commit: limit {commit['limit']} GB, free {commit['avail']} GB, page file {commit['pagefile']} GB")
        if prof.get("ro_mmap"):
            print("weights: read-only mmap + assign (plan P7) - no copy into RAM, no 2x commit at the open; the page file "
                  "only has to hold what does not fit in the RAM")
        elif prof["offload"] != "high" and commit["pagefile"] < 24:
            print(f"WARNING: the page file is {commit['pagefile']} GB; a 21 GB model asks for up to 2x its size of commit at "
                  f"the first open. Make the page file 24-32 GB (plan P1) or turn the read-only mmap on (WEIGHTS_MMAP=on).")
    models = ([m for m in videomodels.installed()] + ["krea2"]) if args.all else [args.model]
    if not models:
        print("No video model is installed (Models page).")
        return 2
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results: list[dict] = []
    code = 0
    try:
        for model in models:
            print(f"\n{model} · {args.quality} · {args.seconds:g} s · {args.aspect} …", flush=True)
            try:
                r = asyncio.run(one(args, model, stamp, args.prompt))
            except EngineError as e:
                print(f"  cannot run: {e}")
                code = 1
                results.append({"model": model, "error": str(e)})
                continue
            results.append(r)
            print(f"  done in {r['seconds']} s -> {r['file']}")
            print(f"  peak VRAM {r.get('peak_vram_gb')} GB" + (f" (target <= {r['vram_target_gb']} GB: {'OK' if r.get('vram_ok') else 'OVER'})" if r.get("vram_target_gb") else ""))
            if r.get("peak_worker_ram_gb") is not None:
                print(f"  peak worker RAM {r['peak_worker_ram_gb']} GB" + (f" (restart share {r['worker_ram_limit_gb']} GB: {'OK' if r.get('worker_ram_ok') else 'OVER'})" if r.get("worker_ram_limit_gb") else ""))
            if r.get("peak_commit_gb") is not None:
                print(f"  peak commit {r['peak_commit_gb']} GB of {r.get('commit_limit_gb')} GB ({r.get('commit_left_gb')} GB left)")
            if r.get("written_mb") is not None:
                print(f"  worker wrote {r['written_mb']} MB" + (f" (video {r['video_mb']} MB, target <= {r['write_target_mb']} MB: "
                      f"{'OK' if r.get('write_ok') else 'OVER'})" if r.get("write_target_mb") is not None else ""))
            if r.get("pagefile_peak_gb") is not None:
                print(f"  page file in use: peak {r['pagefile_peak_gb']} GB, growth +{r['pagefile_growth_gb']} GB"
                      + (f" (target <= 0.5 GB: {'OK' if r.get('pagefile_ok') else 'OVER'})" if r.get("pagefile_ok") is not None else ""))
            if r.get("temp_max_c") is not None:
                print(f"  hottest GPU {r['temp_max_c']} C")
    finally:
        try:
            asyncio.run(COMFY.stop())   # leave the machine as it was found: the next shoot starts the worker again
        except Exception as e:  # noqa: BLE001
            print(f"worker stop: {e}")
    out = config.DATA_DIR / "bench_memory.json"
    out.write_text(json.dumps({"when": datetime.now().isoformat(timespec="seconds"), "profile": prof, "commit": commit,
                               "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved: {out} and {config.DATA_DIR / 'bench_memory.csv'}")
    return code


if __name__ == "__main__":
    sys.exit(main_cli())
