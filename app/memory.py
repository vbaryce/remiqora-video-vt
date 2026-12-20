"""The memory profile (plan P1): what this computer has and how the worker and the writer use it.

The studio was built for 16 GB of video memory and 62 GB of RAM (README). On a smaller card the same models fit only
with the core's low-VRAM loading and with the text encoders in the RAM; on 32 GB of RAM the RAM itself must be kept for
the streaming model (smaller ComfyUI caches, a larger commit reserve, a lower restart threshold for the worker).

Settings keys (app/settings.py; «Settings» → «General»; .env):
  OFFLOAD_MODE    auto | high | low | cpu. auto: the card's memory (sysinfo.vram) decides - under 6 GB: cpu, 6..12 GB:
                  low, 12 GB and more: high, no card seen: high (as before).
  VRAM_BUDGET_GB  the card's video memory in GB; 0 = detected. In low and cpu profiles a margin of it is reserved for
                  the OS and the display (1 GB up to 12 GB of budget, 1.5 GB above).
  WRITER_DEVICE   auto | gpu | cpu | split:N. auto: gpu in the high profile, cpu in the low and cpu profiles (the
                  writer's GGUF runs in the 32 GB of RAM instead of the video memory). gpu = -ngl 99, cpu = -ngl 0,
                  split:N = -ngl N. The CPU writer (-ngl 0) gets half the context (8192 at most), a quantized KV cache,
                  flash attention (writer_ctx, writer_args); its GGUF stays mapped read-only (no --no-mmap and no
                  --load-mode none, even on llama.cpp b11896+ that dropped --no-mmap: either would copy the 8 GB file
                  into RAM), and it may run beside a loaded GPU model when the free RAM is over the model's weight file
                  + 6 GB (writer_parallel).
  LLM_KEEP_ALIVE  seconds the writer's llama-server stays up after an LLM job (0 = stopped at once, as before).
  TEXT_ENCODER_DEVICE  auto | gpu | cpu (plan P2). auto: cpu (the RAM) in the low and cpu profiles, the GPU
                  ("default") in high. The graphs' CLIPLoader / LTXAVTextEncoderLoader nodes get it as their `device`;
                  the worker's own --lowvram does the same for the core, this states it in every graph (H3, LTX 2.5,
                  LTX 2.3, WAN, Krea 2, FLUX.2).
  WEIGHTS_MMAP    auto | on | off (plan P7, SSD wear): auto: on in low and cpu, off in high. The worker maps the
                  .safetensors files read-only (h3mmap.py) and assigns the mapped tensors to the model instead of
                  copying them into anonymous RAM (ro_mmap in the profile). off: the old way.
  TILED_DECODE    auto | on | off (plan P7): auto: H3 and WAN decode tile by tile (VAEDecodeTiled) in low and cpu.
  PAGEFILE_GUARD_GB  the page file growth (GB, 3 seconds in a row) that stops a scene in low and cpu; 0 = off.

What the worker is told (worker.py writes it into h3worker.json):
  args   --disable-dynamic-vram (every profile keeps the estimate-based loading: the core's dynamic VRAM crashed on
         H3's text encoder, 2026-10-26), plus the profile's own: low -> --lowvram (text encoders on the CPU, the UNET
         loaded in parts), cpu -> --novram; low and cpu -> --reserve-vram <margin> for the display/OS and
         --disable-pinned-memory (the core would otherwise pin up to 40 % of the RAM with cudaHostRegister, and
         pinned pages end up in the page file under pressure).
  memory {offload, reserve_gb, ram_gb, vram_gb, budget_gb, ro_mmap} -> h3worker.py sizes its caches, its commit
         reserve and turns the read-only weight loader on (ro_mmap).

Only the options the installed core knows are passed (its comfy/cli_args.py is read): another core version starts as
before. Options already in COMFY_ARGS win - a mutually exclusive option is never passed twice.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from . import config, sysinfo

OFFLOAD_MODES = ("auto", "high", "low", "cpu")
WRITER_MODES = ("auto", "gpu", "cpu")          # plus split:N
TEXT_ENCODER_MODES = ("auto", "gpu", "cpu")
CPU_VRAM_BELOW = 6.0     # GB: less video memory than this: everything on the CPU (VAE on the GPU)
LOW_VRAM_BELOW = 12.0    # GB: less than this: the low profile (--lowvram + --reserve-vram)
LOW_RAM_GB = 36.0        # GB: RAM at or under this is tight (32 GB machines): a lower worker restart threshold
CPU_WRITER_CTX = 8192    # tokens: the CPU writer's context (half of the default 16384: the KV cache stays in the RAM)
PARALLEL_HEADROOM_GB = 6.0   # GB of free RAM kept above the loaded model before the CPU writer may run beside it
VRAM_FREE_SHARE = 0.05   # before a scene of a low/cpu profile: under this part of the card free -> restart the worker once
VRAM_LEFT_GB = 0.5       # video memory the worker may still hold after free() (cold) before it is restarted (fragmentation)
SPLIT = re.compile(r"^split:(\d{1,3})$")
_FLAG = re.compile(r"""["'](--[a-z0-9][a-z0-9-]*)["']""")
VRAM_GROUP = {"--lowvram", "--novram", "--cpu", "--highvram", "--gpu-only"}   # mutually exclusive in the core
_AUTO = object()
_flags_cache: dict = {}


def writer_device_ok(value: str) -> bool:
    """auto, gpu, cpu or split:N (0..999 GPU layers)."""
    s = str(value or "").strip().lower()
    return s in WRITER_MODES or bool(SPLIT.fullmatch(s))


def worker_ram_share(ram_gb: Optional[float]) -> float:
    """The part of the RAM the local worker may still hold after free() before it is restarted (jobs._worker_bloated,
    pauses._unload): 0.5 on the studio's 16 GB / 62 GB target, 0.35 on 32 GB (a 21 GB model's torch arenas are still
    charged to the process), 0.55 from 48 GB."""
    if not ram_gb:
        return 0.5
    if ram_gb >= 48:
        return 0.55
    if ram_gb <= LOW_RAM_GB:
        return 0.35
    return 0.5


def detected() -> dict:
    """This computer's video memory and RAM in GB (None where the system can't tell: not Windows, no nvidia-smi)."""
    v, r = sysinfo.vram(), sysinfo.ram()
    return {"vram_gb": v.get("total") if v else None, "ram_gb": r.get("total") if r else None}


def text_encoder_ok(value: str) -> bool:
    """auto, gpu or cpu."""
    return str(value or "").strip().lower() in TEXT_ENCODER_MODES


def text_encoder_device(offload: Optional[str] = None) -> str:
    """The `device` of a graph's text-encoder loader (CLIPLoader, LTXAVTextEncoderLoader): "cpu" or "default" (the GPU).
    auto: cpu in the low and cpu profiles (the 15 GB encoders of H3 and LTX 2.5 stay in the RAM, out of the 8 GB
    card), default in high; gpu: always default; cpu: always cpu. `offload`: the profile's mode, else this computer's."""
    want = str(config.TEXT_ENCODER_DEVICE or "auto").strip().lower()
    mode = offload if offload is not None else profile()["offload"]
    if want == "cpu" or (want != "gpu" and mode in ("low", "cpu")):
        return "cpu"
    return "default"


def resolve(vram_gb=_AUTO, ram_gb=_AUTO, offload=None, budget=None, writer=None, text_encoder=None) -> dict:
    """The memory profile from what this computer has and the three settings. Every value can be passed in (the tests
    call it with an 8 GB card / 32 GB of RAM and with the studio's own 16 GB / 62 GB target); what is left out comes
    from this computer and config (read at call time, as everything in the studio)."""
    if vram_gb is _AUTO or ram_gb is _AUTO:
        det = detected()
        vram_gb = det["vram_gb"] if vram_gb is _AUTO else vram_gb
        ram_gb = det["ram_gb"] if ram_gb is _AUTO else ram_gb
    vram_gb = round(float(vram_gb), 1) if vram_gb else None
    ram_gb = round(float(ram_gb), 1) if ram_gb else None

    want = str(config.OFFLOAD_MODE if offload is None else (offload or "auto")).strip().lower()
    if want not in OFFLOAD_MODES:
        want = "auto"
    if want == "auto":
        if vram_gb is None:
            mode = "high"        # no card seen (nvidia-smi missing, another OS): the studio's own default
        elif vram_gb < CPU_VRAM_BELOW:
            mode = "cpu"
        elif vram_gb < LOW_VRAM_BELOW:
            mode = "low"
        else:
            mode = "high"
    else:
        mode = want

    raw_budget = float(config.VRAM_BUDGET_GB if budget is None else (budget or 0)) or 0.0
    budget_gb = round(raw_budget, 1) if raw_budget > 0 else vram_gb
    reserve = 0.0
    if mode in ("low", "cpu") and budget_gb:
        reserve = 1.0 if budget_gb <= 12.0 else 1.5

    w = str(config.WRITER_DEVICE if writer is None else (writer or "auto")).strip().lower()
    m = SPLIT.fullmatch(w)
    if m:
        wdev, ngl = "split", min(999, int(m.group(1)))
    elif w == "gpu":
        wdev, ngl = "gpu", 99
    elif w == "cpu":
        wdev, ngl = "cpu", 0
    else:   # auto, or an unknown value
        wdev, ngl = ("cpu", 0) if mode in ("low", "cpu") else ("gpu", 99)

    te = str(config.TEXT_ENCODER_DEVICE if text_encoder is None else (text_encoder or "auto")).strip().lower()
    te_dev = "cpu" if (te == "cpu" or (te != "gpu" and mode in ("low", "cpu"))) else "default"
    ctx = min(int(config.LLM_CTX), CPU_WRITER_CTX) if ngl == 0 else int(config.LLM_CTX)
    return {"offload": mode, "vram_gb": vram_gb, "ram_gb": ram_gb, "vram_budget_gb": budget_gb,
            "reserve_vram_gb": reserve, "writer_device": wdev, "writer_ngl": ngl, "writer_ctx": ctx,
            "text_encoder_device": te_dev, "worker_ram_share": worker_ram_share(ram_gb),
            "ro_mmap": weights_ro(mode), "tiled_decode": tiled_decode_mode(mode)}


def weights_ro(mode: str) -> bool:
    """WEIGHTS_MMAP (plan P7) resolved for a profile mode: auto -> on in low and cpu; on -> always; off -> never."""
    want = str(config.WEIGHTS_MMAP or "auto").strip().lower()
    if want == "on":
        return True
    if want == "off":
        return False
    return mode in ("low", "cpu")


def tiled_decode_mode(mode: str) -> bool:
    """TILED_DECODE (plan P7) resolved for a profile mode: auto -> on in low and cpu; on -> always; off -> never."""
    want = str(config.TILED_DECODE or "auto").strip().lower()
    if want == "on":
        return True
    if want == "off":
        return False
    return mode in ("low", "cpu")


def tiled_decode(prof: Optional[dict] = None) -> bool:
    """Whether H3 and WAN graphs decode with VAEDecodeTiled now (H3_TILED_TILES in graphs.py)."""
    p = prof or profile()
    return bool(p.get("tiled_decode", tiled_decode_mode(p.get("offload", "high"))))


def profile() -> dict:
    """The memory profile of this computer now."""
    return resolve()


def writer_ctx(prof: Optional[dict] = None) -> int:
    """The context (llama-server -c) of the writer: LLM_CTX, halved (8192) for the CPU writer (plan P2)."""
    p = prof or profile()
    ctx = p.get("writer_ctx")
    if ctx is None:
        ctx = min(int(config.LLM_CTX), CPU_WRITER_CTX) if p.get("writer_ngl") == 0 else int(config.LLM_CTX)
    return max(512, int(ctx))


def writer_args(prof: Optional[dict] = None) -> list[str]:
    """Extra llama-server options of the CPU writer (plan P2): a quantized KV cache (-ctk q8_0 -ctv q8_0) and flash
    attention (-fa on). No --no-mmap (plan P7): with it llama.cpp copies the whole 8 GB GGUF into anonymous RAM, which
    Windows pages out to the page file; without it the GGUF stays mapped read-only and the pages are clean. Newer
    llama.cpp builds (b11896+) dropped --no-mmap and default to the same mapped loading, so they get no --load-mode
    none either: no option that turns mmap off is passed. The GPU writer of the high profile keeps the command as it was."""
    p = prof or profile()
    if p.get("writer_ngl", 99) > 0:
        return []
    return ["-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"]


def writer_parallel(prof: Optional[dict] = None, ram: Optional[dict] = None, unet_gb: float = 0.0,
                    encode: bool = False) -> bool:
    """Whether the CPU writer may run beside a GPU model (plan P2, the low profile): the writer is on the CPU
    (writer_ngl 0), no text-encoder pass ahead is running, and the free RAM (`ram` as sysinfo.ram(); None = not
    known: no) is over the model's largest weight file + PARALLEL_HEADROOM_GB (6 GB). Otherwise the writer waits for
    the GPU worker's models to be freed, as before."""
    p = prof or profile()
    if encode or p.get("writer_ngl", 99) != 0 or not ram:
        return False
    free = float(ram["total"]) - float(ram["used"])
    return free > float(unet_gb or 0.0) + PARALLEL_HEADROOM_GB


def vram_low(vram: Optional[dict]) -> bool:
    """The card is (almost) full: under VRAM_FREE_SHARE of it free, as nvidia-smi tells (plan P4). False where the
    card can't be read."""
    if not vram or not vram.get("total"):
        return False
    return (float(vram["total"]) - float(vram["used"])) / float(vram["total"]) < VRAM_FREE_SHARE


def worker_stale(prof: Optional[dict] = None, ram: Optional[dict] = None, held: Optional[float] = None,
                 vram: Optional[dict] = None, worker_vram: Optional[float] = None) -> Optional[str]:
    """Why a COLD local worker (no model in memory: after free(), a pause, the encoder pass ahead) is better restarted
    before the next generation instead of loading into it (plan P4): "ram" - it still holds over its share of the RAM
    (worker_ram_share: torch's arenas); "vram" - it still holds video memory after unloading (`worker_vram` GB of its
    own over VRAM_LEFT_GB, from the GPU counters) or, when its own share isn't known, the card has under
    VRAM_FREE_SHARE of it free (fragmentation, nvidia-smi). None - it may load."""
    p = prof or profile()
    if ram and held and float(held) > float(ram["total"]) * p["worker_ram_share"]:
        return "ram"
    if worker_vram is not None:
        return "vram" if float(worker_vram) > VRAM_LEFT_GB else None
    if vram_low(vram):
        return "vram"
    return None


def signature(prof: Optional[dict] = None) -> tuple:
    """What the worker is told that changes its start-up options: jobs.worker_for restarts it when this changes."""
    p = prof or profile()
    return (p["offload"], p["reserve_vram_gb"], p["vram_budget_gb"], bool(p.get("ro_mmap")))


def load_check(need_gb: float, prof: Optional[dict] = None, vram: Optional[dict] = None,
               commit: Optional[dict] = None) -> dict:
    """Before the worker loads a model whose largest weight file is `need_gb` GB (plan P2): is there room? `vram` and
    `commit` as sysinfo.vram() / sysinfo.commit() (None: not known, that check is skipped).

    commit (Windows): opening a .safetensors through the core's loader asks for 2 x its size of commit (h3worker.py),
    plus the worker's reserve max(2 GB, 8 % RAM): 44.6 GB for H3's 21 GB file on 32 GB of RAM in the high profile.
    With ro_mmap (low and cpu, plan P7) the worker maps the file read-only and assigns the mapped tensors as they are:
    no 2x, no copy - 1 x its size + the reserve: 23.6 GB for H3's 21 GB file on 32 GB of RAM.
    video memory: high - min(need, half the budget) + reserve (the core streams what is over a half: on 16 GB the 21 GB
    H3 still shoots); low - the reserve + 0.5 GB; cpu - the reserve (the VAE).
    -> {"ok": bool, "problems": ["vram" | "commit"], "need_gb", "vram_need_gb", "vram_free_gb",
        "commit_need_gb", "commit_free_gb"} (None where not checked)."""
    p = prof or profile()
    out: dict = {"ok": True, "problems": [], "need_gb": round(float(need_gb), 2), "vram_need_gb": None,
                 "vram_free_gb": None, "commit_need_gb": None, "commit_free_gb": None}
    budget = p.get("vram_budget_gb")
    if vram and budget:
        out["vram_free_gb"] = round(vram["total"] - vram["used"], 1)
        reserve = p["reserve_vram_gb"]
        if p["offload"] == "high":
            need = min(need_gb, budget * 0.5) + reserve
        elif p["offload"] == "low":
            need = reserve + 0.5
        else:
            need = reserve
        out["vram_need_gb"] = round(need, 1)
        if out["vram_free_gb"] < out["vram_need_gb"]:
            out["problems"].append("vram")
    if commit and need_gb > 0:
        ram = p.get("ram_gb") or 0.0
        factor = 1.0 if p.get("ro_mmap") else 2.0   # read-only mmap + assign: no copy, no 2x commit (plan P7)
        out["commit_need_gb"] = round(factor * need_gb + (max(2.0, ram * 0.08) if ram else 2.0), 1)
        out["commit_free_gb"] = round(float(commit.get("avail") or 0.0), 1)
        if out["commit_free_gb"] < out["commit_need_gb"]:
            out["problems"].append("commit")
    out["ok"] = not out["problems"]
    return out


def core_flags(path: Optional[Path] = None) -> set[str]:
    """The --options the installed ComfyUI core's comfy/cli_args.py knows (empty set: no file at `path`, or at the
    default <COMFY_DIR>/ComfyUI/comfy/cli_args.py). Cached by the file's time, so a core update is seen. Never guesses:
    an option the core doesn't define stops the worker at import."""
    path = Path(path) if path is not None else config.COMFY_DIR / "ComfyUI" / "comfy" / "cli_args.py"
    try:
        st = path.stat()
    except OSError:
        return set()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _flags_cache:
        try:
            flags = set(_FLAG.findall(path.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            flags = set()
        _flags_cache.clear()
        _flags_cache[key] = flags
    return set(_flags_cache[key])


def worker_args(prof: Optional[dict] = None, supported: Optional[set[str]] = None,
                user_args: Optional[list[str]] = None) -> list[str]:
    """The ComfyUI options of a profile for the local worker - only those the core knows and COMFY_ARGS doesn't set."""
    p = prof or profile()
    flags = core_flags() if supported is None else set(supported)
    user = [*config.COMFY_ARGS] if user_args is None else list(user_args)
    given = {a.split("=", 1)[0] for a in user if a.startswith("--")}
    out: list[str] = []

    def add(flag: str, *values: str) -> None:
        if flag in flags and flag not in given:
            out.extend([flag, *values])

    add("--disable-dynamic-vram")   # every profile: estimate-based loading (dynamic VRAM crashed on H3's TE)
    if not (given & VRAM_GROUP):
        if p["offload"] == "low":
            add("--lowvram")        # text encoders on the CPU, the UNET loaded in parts
        elif p["offload"] == "cpu":
            if "--novram" in flags and "--novram" not in given:
                out.append("--novram")   # VAE on the GPU, everything else on the CPU
            elif "--cpu" not in given:
                add("--cpu")
    if p["offload"] in ("low", "cpu"):
        add("--disable-pinned-memory")   # no cudaHostRegister: up to 40 % of the RAM locked, paged to the page file
    if p["reserve_vram_gb"] and p["offload"] in ("low", "cpu"):
        add("--reserve-vram", f"{p['reserve_vram_gb']:g}")
    return out
