"""Paths and settings. Machine-specific paths (ComfyUI, its model config, LoRA, llama-server, rtx_vsr) come from .env; see .env.example."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

_HOME = Path.home()
_LOCAL = Path(os.environ.get("LOCALAPPDATA", _HOME / "AppData" / "Local"))


def _paths(var: str, default: str) -> list[Path]:
    return [Path(p.strip()) for p in os.environ.get(var, default).split(";") if p.strip()]


def engine_python(folder: Path) -> Path:
    """The python of an engine folder: its own venv (H3 Studio's engine/.venv), else the one inside its ComfyUI
    (Comfy Desktop's layout)."""
    own = folder / ".venv" / "Scripts" / "python.exe"
    return own if own.exists() else folder / "ComfyUI" / ".venv" / "Scripts" / "python.exe"


# Phase 7: the engine - ComfyUI's core as a library (<COMFY_DIR>\ComfyUI\comfy) and a python with torch for it.
# H3 Studio's own: engine\ (install.bat: the core at the commit of engine\core.txt, engine\.venv by uv); until it is
# set up - Comfy Desktop's installation, as before
OWN_ENGINE = ROOT / "engine"
_DESKTOP = _LOCAL / "Comfy-Desktop" / "ComfyUI-Installs" / "ComfyUI"
COMFY_DIR = Path(os.environ.get("COMFY_DIR", str(OWN_ENGINE if (OWN_ENGINE / "ComfyUI" / "comfy").is_dir() else _DESKTOP)))
COMFY_PYTHON = Path(os.environ.get("COMFY_PYTHON", str(engine_python(COMFY_DIR))))
COMFY_INPUT = Path(os.environ.get("COMFY_INPUT", str(ROOT / "data" / "comfy" / "input")))
COMFY_OUTPUT = Path(os.environ.get("COMFY_OUTPUT", str(ROOT / "data" / "comfy" / "output")))
# Attention for the local ComfyUI worker. "sdpa" (default): ComfyUI's own choice - its comfy.ops wrapper already puts
# torch's cuDNN SDPA kernel first (no flash kernel on Windows; measured 2026-11-05: cuDNN runs, 8.4 ms vs 15.7 ms for
# EFFICIENT). "ck": ComfyUI's --use-ck-attention (Comfy Kitchen int8 attention): H3 sampling 7.85 -> 5.97 s/it, but the
# video drifts from the sdpa one (PSNR ~23 dB, SSIM ~0.81 at the same seed - the same scene, other details), so opt-in.
COMFY_ATTENTION = os.environ.get("COMFY_ATTENTION", "sdpa").strip().lower()
if COMFY_ATTENTION not in ("sdpa", "ck"):
    COMFY_ATTENTION = "sdpa"
COMFY_ARGS = os.environ.get("COMFY_ARGS", "").split()   # raw extra ComfyUI arguments, for experiments (win over the profile's)
# The memory profile (app/memory.py, plan P1): the studio was built for 16 GB of VRAM / 62 GB of RAM. OFFLOAD_MODE:
# auto | high | low | cpu (auto: under 6 GB VRAM -> cpu, 6..12 -> low, 12 and more -> high, no card seen -> high).
# VRAM_BUDGET_GB: the card's video memory, 0 = detected (nvidia-smi). WRITER_DEVICE: auto | gpu | cpu | split:N
# (auto: gpu in the high profile, cpu in low and cpu profiles). All three are on «Settings» → «General».
OFFLOAD_MODE = os.environ.get("OFFLOAD_MODE", "auto").strip().lower()
try:
    VRAM_BUDGET_GB = float(os.environ.get("VRAM_BUDGET_GB", "0") or 0)
except ValueError:
    VRAM_BUDGET_GB = 0.0
WRITER_DEVICE = os.environ.get("WRITER_DEVICE", "auto").strip().lower()
# TEXT_ENCODER_DEVICE (plan P2): where the CLIPLoader / LTXAVTextEncoderLoader nodes run - auto | gpu | cpu. auto: cpu
# (the RAM) in the low and cpu profiles, the GPU ("default") in high; gpu = always the GPU, cpu = always the RAM.
TEXT_ENCODER_DEVICE = os.environ.get("TEXT_ENCODER_DEVICE", "auto").strip().lower()
# Plan P7 (SSD wear of the page file). WEIGHTS_MMAP: auto | on | off - the worker maps .safetensors weights read-only
# (mmap.ACCESS_READ, no copy into anonymous RAM: the pages stay clean and file-backed) and gives them to the model as
# they are (assign=True) instead of copying them. auto: on in the low and cpu profiles, off in high (as before).
# Use off if a model misbehaves with it (the worker then loads the old way).
WEIGHTS_MMAP = os.environ.get("WEIGHTS_MMAP", "auto").strip().lower()
if WEIGHTS_MMAP not in ("auto", "on", "off"):
    WEIGHTS_MMAP = "auto"
# TILED_DECODE: auto | on | off - H3 and WAN decode their video with VAEDecodeTiled (the VAE decodes tile by tile, as LTX
# already does) in the low and cpu profiles: less RAM at the VAE decode, the same picture up to tile seams. auto: on in low
# and cpu, off in high. off = the plain VAEDecode.
TILED_DECODE = os.environ.get("TILED_DECODE", "auto").strip().lower()
if TILED_DECODE not in ("auto", "on", "off"):
    TILED_DECODE = "auto"
# PAGEFILE_GUARD_GB: while a scene is generated in the low or cpu profile, stop it (COMFY.interrupt, a clear message)
# when the page file grew by more than this many GB for 3 seconds in a row (plan P7: that growth is the SSD written).
# 0 = no guard.
try:
    PAGEFILE_GUARD_GB = float(os.environ.get("PAGEFILE_GUARD_GB", "1.0") or 0)
except ValueError:
    PAGEFILE_GUARD_GB = 1.0
# DATA_DIR's io folder: the per-second CSV of every generation (app/diskio.py; data/io/YYYYMMDD.csv)
IO_DIR = Path(os.environ.get("IO_DIR", str(ROOT / "data" / "io")))
# ENGINE=remote: the worker runs on another machine (cloud/worker_server.py on a RunPod pod); the studio sends it the
# graphs and their input files and takes the results back. Everything else (writer, montage, RTX, RIFE) stays here.
ENGINE = os.environ.get("ENGINE", "local")
REMOTE_URL = os.environ.get("REMOTE_URL", "").rstrip("/")   # https://<pod>-8188.proxy.runpod.net
REMOTE_TOKEN = os.environ.get("REMOTE_TOKEN", "")
# a server without an https proxy (Vast.ai) serves its own self-signed certificate: this PEM, and only it, is trusted
# (app/cloud/tls.py makes it, app/engine/remote.py pins it); empty = the usual CA check (RunPod's proxy, «Свой сервер»)
REMOTE_CERT = os.environ.get("REMOTE_CERT", "")

# Phase 7: every model shoots in our own worker (h3worker.py: ComfyUI's core as a library, no server). It finds the
# weights in these roots' diffusion_models / text_encoders / vae / loras (unet / clip too); H3_REF_DIR and LORA_DIRS
# are added to them - no extra_model_paths yaml. By default one folder beside the app (the installer writes its own
# into .env); every other folder below defaults to a place inside the first root.
H3_MODEL_ROOTS = _paths("H3_MODEL_ROOTS", str(ROOT / "models"))
MODELS = H3_MODEL_ROOTS[0] if H3_MODEL_ROOTS else ROOT / "models"

# H3 files (names only; ComfyUI finds them through its model paths). The default is the official model (Comfy-Org's
# repack of MiniMaxAI/MiniMax-H3) with its 8-step turbo LoRA; a fine-tune with the speed-up built in («TURBO»
# in its name) shoots without that LoRA (graphs.h3_turbo_lora)
H3_UNET = os.environ.get("H3_UNET", "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
H3_TURBO_LORA = os.environ.get("H3_TURBO_LORA", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors")
H3_CLIP = os.environ.get("H3_CLIP", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
H3_VAE = os.environ.get("H3_VAE", "minimax_h3_video_vae_fp16.safetensors")
H3_AUDIO_VAE = os.environ.get("H3_AUDIO_VAE", "minimax_h3_audio_vae_fp32.safetensors")
# Ref2VA: the hero held by a reference photo (official H3 ref2va weights + its 4-step turbo LoRA). Where they lie is
# added to ComfyUI's model paths (diffusion_models/, loras/ under it).
H3_REF_UNET = os.environ.get("H3_REF_UNET", "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
H3_REF_LORA = os.environ.get("H3_REF_LORA", "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
H3_REF_DIR = Path(os.environ.get("H3_REF_DIR", str(MODELS)))
# Ref2VA at the final size (>= ~1 MP): lightx2v's 8-step LoRA trained at 768p (shift 6/3) instead of the 544p 4-step one.
# GPU A/B 2026-11-10: SFace +0.06..0.11 on close-ups. Used only when the file is there (graphs.ref_recipe).
H3_REF_LORA_768 = os.environ.get("H3_REF_LORA_768", "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors")
REF_STEPS_768 = 8

# Phase 10: the other models, on the same worker (names only; the worker finds them in the model roots' sub-folders,
# checkpoints/ and latent_upscale_models/ too). WAN 2.2 5B - picture only; LTX 2.5 - picture and its own sound;
# LTX 2.3 - picture and sound, or the picture to a given track (ia2v: music videos, singing).
WAN_UNET = os.environ.get("WAN_UNET", "wan2.2_ti2v_5B_fp16.safetensors")
WAN_CLIP = os.environ.get("WAN_CLIP", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
WAN_VAE = os.environ.get("WAN_VAE", "wan2.2_vae.safetensors")
# FastWan (FastVideo's distillation of WAN 2.2 5B as a LoRA, Kijai's repack): 8 steps at CFG 1 instead of 20 at CFG 5
WAN_FAST_LORA = os.environ.get("WAN_FAST_LORA", "Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors")
LTX25_UNET = os.environ.get("LTX25_UNET", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors")
LTX25_CLIP = os.environ.get("LTX25_CLIP", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors")
LTX25_VAE = os.environ.get("LTX25_VAE", "ltx-2.5-video-vae-bf16.safetensors")
LTX25_AUDIO_VAE = os.environ.get("LTX25_AUDIO_VAE", "ltx-2.5-audio-vae-bf16.safetensors")
LTX25_UPSCALER = os.environ.get("LTX25_UPSCALER", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")
LTX23_CKPT = os.environ.get("LTX23_CKPT", "ltx-2.3-22b-dev-fp8.safetensors")
LTX23_CLIP = os.environ.get("LTX23_CLIP", "gemma_3_12B_it_fp4_mixed.safetensors")
LTX23_LORA = os.environ.get("LTX23_LORA", "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors")
LTX23_UPSCALER = os.environ.get("LTX23_UPSCALER", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors")

# The style LoRA, each model its own folders (loras.py): the worker sees them with the other LoRA folders
LORA_DIRS = _paths("LORA_DIRS", str(MODELS / "loras" / "h3"))
LTX23_LORA_DIRS = _paths("LTX23_LORA_DIRS", str(MODELS / "loras" / "ltx23"))
LTX25_LORA_DIRS = _paths("LTX25_LORA_DIRS", str(MODELS / "loras" / "ltx25"))
WAN_LORA_DIRS = _paths("WAN_LORA_DIRS", str(MODELS / "loras" / "wan5b"))   # WAN 2.2 5B's (FastWan has its own slot)
# A run of several H3 scenes encodes their prompts in one pass of the text encoder before the first one (jobs.encode_ahead):
# otherwise every new prompt loads the 32B encoder (~13 s) and the model again (~5 s). H3_TE_AHEAD=0 turns that off.
H3_TE_AHEAD = os.environ.get("H3_TE_AHEAD", "1") != "0"
WORKER_LOG = Path(os.environ.get("WORKER_LOG", str(ROOT / "data" / "h3worker.log")))
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")   # on PATH by default (winget's Gyan.FFmpeg)
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
RIFE_BIN = Path(os.environ.get("RIFE_BIN", str(ROOT / "tools" / "rife" / "rife-ncnn-vulkan.exe")))
RIFE_MODEL = os.environ.get("RIFE_MODEL", "rife-v4.6")   # a folder beside the exe
RTX_VSR = Path(os.environ.get("RTX_VSR", str(ROOT / "tools" / "rtxvsr" / "rtx_vsr.exe")))
# Phase 11: the words of a song (Demucs + faster-whisper), tools/lyrics, in the engine's environment (engine\.venv has
# them since 2026-10-23); LYRICS_PYTHON can point to another environment with them
LYRICS_TOOL_DIR = ROOT / "tools" / "lyrics"
LYRICS_PYTHON = Path(os.environ.get("LYRICS_PYTHON", str(LYRICS_TOOL_DIR / ".venv" / "Scripts" / "python.exe")))
LYRICS_MODEL = os.environ.get("LYRICS_MODEL", "large-v3")
# Krea 2, the pictures (the graph's «Картинка», a clip's singer): on the video models' worker, its weights in the same
# folders (diffusion_models, text_encoders, vae under H3_MODEL_ROOTS), its LoRA in KREA_LORA_DIRS (the worker sees them
# with the other LoRA folders). sd.cpp drew them until an A/B test on 2026-10-23
KREA_UNET = os.environ.get("KREA_UNET", "krea2_turbo_int8_convrot.safetensors")
KREA_CLIP = os.environ.get("KREA_CLIP", "qwen3vl_4b_fp8_scaled.safetensors")
KREA_VAE = os.environ.get("KREA_VAE", "qwen_image_vae.safetensors")
KREA_LORA_DIRS = _paths("KREA_LORA_DIRS", str(MODELS / "loras" / "krea2"))
# FLUX.2 Klein 4B (Apache-2.0; the 9B is non-commercial), the picture-by-reference model: a scene's start frame from the
# hero's photo in the scene's place (frames.py). Its text encoder is Z-Image's Qwen3 4B (the same file, CLIPLoader "flux2").
FLUX2_UNET = os.environ.get("FLUX2_UNET", "flux-2-klein-4b.safetensors")
FLUX2_CLIP = os.environ.get("FLUX2_CLIP", "qwen_3_4b_fp8_mixed.safetensors")
FLUX2_VAE = os.environ.get("FLUX2_VAE", "flux2-vae.safetensors")
FLUX2_LORA_DIRS = _paths("FLUX2_LORA_DIRS", str(MODELS / "loras" / "flux2"))   # its LoRA (loras.py, the «Картинка» node)
# the picture models' parameters («Модели и настройки» → Параметры; settings.py keeps them like the weights)
KREA_STEPS = int(os.environ.get("KREA_STEPS", "8"))          # Krea 2 Turbo: 8 without CFG
FLUX2_STEPS = int(os.environ.get("FLUX2_STEPS", "4"))        # FLUX.2 Klein distilled: 4
FRAME_FACE_MIN = float(os.environ.get("FRAME_FACE_MIN", "0.3"))   # frames.py: SFace cosine frame ↔ photo below this - not the hero
FRAME_TRIES = int(os.environ.get("FRAME_TRIES", "3"))        # frames.py: seeds tried for a face that doesn't pass


def _lmstudio_models() -> str:
    """Where LM Studio downloads models (`downloadsFolder` in its settings.json): what is fetched there is offered here too."""
    try:
        folder = json.loads((_HOME / ".lmstudio" / "settings.json").read_text(encoding="utf-8")).get("downloadsFolder")
    except (OSError, ValueError):
        folder = None
    return folder or str(_HOME / ".lmstudio" / "models")


# The writer: our own llama-server (llama.cpp) per LLM job, as in Remiqora; LM Studio itself is not needed.
# Windows' Smart App Control may block an unsigned llama.cpp build at any time («Bad Image», 0xc0e90002), even an
# official release, so it is looked for in this order: LLAMA_SERVER_BIN (.env, «Модели и настройки»), tools/llama
# (with its DLLs beside it), the CUDA engine of an installed LM Studio (signed; LM Studio itself need not run).
# Nothing found: tools/llama, for the message.
# GGUF files are looked for in every LLM_DIRS folder, sub-folders included; an mmproj (the part that sees pictures) is
# paired by folder or by name.
def _llama_server() -> Path:
    ours = ROOT / "tools" / "llama" / "llama-server.exe"
    lms = list((_HOME / ".lmstudio" / "extensions" / "backends").glob("llama.cpp-win-x86_64-nvidia-cuda*/llama-server.exe"))
    return ours if ours.exists() or not lms else max(lms, key=lambda f: f.stat().st_mtime)   # LM Studio's newest


LLAMA_SERVER_BIN = Path(os.environ["LLAMA_SERVER_BIN"]) if os.environ.get("LLAMA_SERVER_BIN") else _llama_server()
LLM_DIRS = _paths("LLM_DIRS", f"{MODELS / 'llm'};{_lmstudio_models()}")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemma-4-E4B")   # the default: the first model whose file name contains this
LLM_PORT = int(os.environ.get("LLM_PORT", "8191"))
LLM_CTX = int(os.environ.get("LLM_CTX", "16384"))
# LLM_KEEP_ALIVE (plan P2): seconds the writer's llama-server stays up after an LLM job (0 = stopped at once, as before;
# a GPU job, a settings change or closing the studio stops it sooner). Also on «Settings» → «General».
try:
    LLM_KEEP_ALIVE = max(0, min(3600, int(os.environ.get("LLM_KEEP_ALIVE", "0") or 0)))
except ValueError:
    LLM_KEEP_ALIVE = 0
LLM_KEEP_ALIVE_CHOICES = (0, 60, 300, 900, 1800, 3600)

# The pause between two generations of the worker (app/pauses.py): a storyboard's scenes, a graph's nodes, the lab's
# queued scenes. Seconds: 0 = no pause; 30 s .. 5 min by 30 s, 5 .. 10 min by 1 min, 10 .. 20 min by 2 min.
GEN_PAUSE_CHOICES = (0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 360, 420, 480, 540, 600, 720, 840, 960, 1080, 1200)
try:
    GEN_PAUSE = int(os.environ.get("GEN_PAUSE", "0"))
except ValueError:
    GEN_PAUSE = 0
if GEN_PAUSE not in GEN_PAUSE_CHOICES:
    GEN_PAUSE = 0
# Quiet hours (plan P5): no generation starts inside this local-time window, HH:MM (for example 23:00 .. 07:00; a window
# across midnight works). Empty = off. A wait in the window can be skipped like any pause. Manual pause choices (seconds):
# the pause asked from the status bar. Also on «Settings» → «General».
PAUSE_FROM = os.environ.get("PAUSE_FROM", "").strip()
PAUSE_TO = os.environ.get("PAUSE_TO", "").strip()
MANUAL_PAUSE_CHOICES = (900, 1800, 3600)   # 15 min, 30 min, 1 h

OUTPUT_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "data"
LLM_LOG = DATA_DIR / "llama-server.log"
LLM_CACHE = DATA_DIR / "cache" / "llm"   # answers by a hash of the whole request

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8810"))

for d in (OUTPUT_DIR, DATA_DIR, COMFY_INPUT, COMFY_OUTPUT, LLM_CACHE):
    d.mkdir(parents=True, exist_ok=True)
