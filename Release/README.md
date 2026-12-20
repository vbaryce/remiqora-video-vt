# Release 0.4.2

Windows x64 installer of Remiqora Video 0.4.2 for this fork (8 GB VRAM / 32 GB RAM).

GitHub rejects files over 100 MB, so the installer is kept here in two parts:

| File | Size (bytes) |
| --- | ---: |
| `Remiqora-Video-Setup-0.4.2.exe.001` | 67 108 864 |
| `Remiqora-Video-Setup-0.4.2.exe.002` | 45 928 558 |

Whole installer: 113 037 422 bytes (107.8 MB).
SHA-256: `87ae859d838a8f510fc0c6d41c7f23fc650144299325e0ec2dca41ae0cdecebe` (also in [SHA256SUMS.txt](SHA256SUMS.txt)).

## Join the two parts

Run this in the `Release` folder.

Windows (Command Prompt):

    copy /b Remiqora-Video-Setup-0.4.2.exe.001+Remiqora-Video-Setup-0.4.2.exe.002 Remiqora-Video-Setup-0.4.2.exe

Linux or macOS:

    cat Remiqora-Video-Setup-0.4.2.exe.001 Remiqora-Video-Setup-0.4.2.exe.002 > Remiqora-Video-Setup-0.4.2.exe

Then check the hash of the joined file:

    certutil -hashfile Remiqora-Video-Setup-0.4.2.exe SHA256     (Windows)
    sha256sum Remiqora-Video-Setup-0.4.2.exe                      (Linux)

## What is in 0.4.2

- 8 GB VRAM / 32 GB RAM support: memory profile (`low` / `cpu` / `high`), pauses between generations, writer and text encoder on the CPU, out-of-memory fallback, memory panel in the header.
- Plan P7 (page file / SSD wear): weights mapped read-only and assigned without a copy in RAM in `low` and `cpu` (`WEIGHTS_MMAP`: diffusion model, text encoder and VAE), the CPU text encoder is really unloaded before the UNET loads, CPU writer without `--no-mmap` / `--load-mode none`, `--disable-pinned-memory`, tiled VAE decode (`TILED_DECODE`), per-scene text-encoder pass ahead, disk I/O log in `data\io`, page-file guard (`PAGEFILE_GUARD_GB`). Measured in `low` on H3 (RTX 3070 8 GB / 32 GB): page file flat during sampling, +0.5 GB once at the VAE decode.
- Includes the v0.4.1 fixes: writer start on new llama.cpp, settings page retry, no pause after the last generation.

The installer is not signed: SmartScreen shows a warning. It needs Windows 10/11 x64 and an NVIDIA graphics card.
