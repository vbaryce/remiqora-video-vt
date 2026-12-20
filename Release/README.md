# Release 0.4.2

Windows x64 installer of Remiqora Video 0.4.2 for this fork (8 GB VRAM / 32 GB RAM).

GitHub rejects files over 100 MB, so the installer is kept here in two parts:

| File | Size (bytes) |
| --- | ---: |
| `Remiqora-Video-Setup-0.4.2.exe.001` | 67 108 864 |
| `Remiqora-Video-Setup-0.4.2.exe.002` | 44 968 098 |

Whole installer: 112 076 962 bytes (106.9 MB).
SHA-256: `45a6f64f0d180bd65b8e2f71d20fd45e64cdb268199fcf7958af67b60ec81720` (also in [SHA256SUMS.txt](SHA256SUMS.txt)).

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
- Plan P7 (page file / SSD wear): weights mapped read-only and assigned without a copy in RAM in `low` and `cpu` (`WEIGHTS_MMAP`), CPU writer without `--no-mmap` / `--load-mode none`, `--disable-pinned-memory`, tiled VAE decode (`TILED_DECODE`), per-scene text-encoder pass ahead, disk I/O log in `data\io`, page-file guard (`PAGEFILE_GUARD_GB`).
- Includes the v0.4.1 fixes: writer start on new llama.cpp, settings page retry, no pause after the last generation.

The installer is not signed: SmartScreen shows a warning. It needs Windows 10/11 x64 and an NVIDIA graphics card.
