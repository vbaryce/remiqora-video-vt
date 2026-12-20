# Instructions for the agent working on this fork

This file is for a person or an AI agent who clones this repository on a real Windows PC
with an NVIDIA GPU. Read it before you change code.

## Context

- Repository: `vbaryce/remiqora-video-vt`, a fork of Remiqora Video 0.4.0.
- The commits `9233e54` (P0–P3) and `21b325c` (P4–P6) add memory safety and scheduling
  for an **8 GB VRAM / 32 GB RAM** PC. The 16 GB / 62 GB profile (`high`) must keep its old
  behaviour.
- That work was written in a Linux cloud environment **without a GPU, without ComfyUI core,
  without model weights, without Windows and without a browser**. Unit tests, the frontend
  build and the desktop JS checks passed there. **Nothing ran on a real GPU or a real
  Windows PC yet.** Your job is to install, test, measure and fix.
- Plan and progress: [PLAN.md](PLAN.md), [CHECKLIST.md](CHECKLIST.md) (items `[ ]` are open).
  Security policy: [SECURITY.md](SECURITY.md).

## Rules

- UI text only in Russian and English: add every key to both locale files
  (`frontend/src/locales/*.ts`) and to the help files (`frontend/src/lib/help.ts`,
  `frontend/src/lib/help.en.b.ts`).
- Tests are plain scripts `tools/test_*.py` with `ok(cond, what)` / `check(...)`; they print
  `all ok` or `failed: 0` when they pass, and `FAILED` / `failed: N` when they fail.
  For a new test, follow the same style.
- Do not break: the `high` memory profile, retakes, continuations (a scene starts from the
  last frame of the previous one), cache hits (a cached scene causes no pause and no unload),
  and «stop after the current scene».
- Never commit `.env`, `data/`, `outputs/`, `projects/`, `.venv/`, `node_modules/`, model
  weights, tokens, or the NVIDIA RTX Video SDK files (they are never in git). Check
  `git status` before every commit.
- The app has **no authentication** and binds to `127.0.0.1:8810` by default. Keep it local;
  never expose it to a network.
- Run only the tests that cover your change while you work. Run the full set once at the end.
- When you find a security problem, do not open a public issue; report it privately as
  described in `SECURITY.md`.
- Commit only when the owner asks. Keep the history readable, one topic per commit.

## Step 1: install on the Windows PC

Requirements: Windows 11, NVIDIA RTX driver 580 or newer, ~250 GB free disk for all model
sets, Python 3.13, Node.js 22.12+, Git, FFmpeg (the setup scripts install what is
missing with winget). Page file: with plan P7 (read-only weights mmap + assign, on in
`low` and `cpu`) a small, system-managed page file is enough; **24–32 GB** are still needed
for the `high` profile and for `WEIGHTS_MMAP=off` (a 21 GB model asks Windows for 2× its
size of commit at the first open). Never change the page file from the app: Windows →
System → Advanced → Performance → Virtual memory belongs to the PC's owner.

1. Clone the repo:

   ```cmd
   git clone https://github.com/vbaryce/remiqora-video-vt.git
   cd remiqora-video-vt
   ```

2. From source:

   ```cmd
   setup_prereqs.bat
   ```

   Close the window, open a new Command Prompt, then:

   ```cmd
   install.bat
   setup_models.bat
   ```

   `setup_models.bat` asks for the weights folder and a profile. For 8 GB VRAM use
   **Minimum** (writer + LTX 2.3) or choose `-Sets writer,ltx23`; H3 is optional and needs
   `-AcceptH3` (see the licence note in the README). Put a llama.cpp build into `tools\llama`
   or install LM Studio for the writer.

   Alternatively install the prebuilt installer
   `Remiqora-Video-Setup-0.4.0.exe` (if present on the fork's Releases page) and let the
   first-run wizard download the engine and the model sets.

3. Create the Python environment used by the tests if `dev.bat` did not make it yet:

   ```cmd
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   `dev.bat` creates `.venv` on its first run.

4. Frontend and desktop dependencies:

   ```cmd
   npm --prefix frontend ci
   cd desktop && npm ci && cd ..
   ```

## Step 2: automatic checks (no GPU needed)

Run these first. The expected result is `all ok` or `failed: 0` for every script.

```cmd
.venv\Scripts\python.exe tools\test_pauses.py
.venv\Scripts\python.exe tools\test_app_settings.py
.venv\Scripts\python.exe tools\test_memory.py
.venv\Scripts\python.exe tools\test_hybrid.py
.venv\Scripts\python.exe tools\test_p2llm.py
.venv\Scripts\python.exe tools\test_diskio.py
.venv\Scripts\python.exe tools\test_pipeline.py
.venv\Scripts\python.exe tools\test_p4.py
.venv\Scripts\python.exe tools\test_p5.py
.venv\Scripts\python.exe tools\test_worker_crash.py
```

All tests, one by one (PowerShell):

```powershell
$py = ".venv\Scripts\python.exe"
Get-ChildItem tools\test_*.py | ForEach-Object {
  Write-Host "=== $($_.Name)"
  & $py $_.FullName
  if ($LASTEXITCODE -ne 0) { Write-Host "EXIT $LASTEXITCODE" }
}
```

Other checks:

```cmd
cd frontend && npm run build && cd ..
cd desktop && npm test && cd ..
```

The frontend build prints chunk-size warnings; that is normal. The desktop tests prints
8 passing tests.

If a test fails, find the cause and fix it. Do not skip a test or weaken an assertion.

## Step 3: real GPU tests of the pipeline

Start the app with `dev.bat` and open <http://127.0.0.1:5173> (or
<http://127.0.0.1:8810>). Use a throw-away project (folders in `projects/` are not tracked
by git). Check each item and tick it in `CHECKLIST.md`:

1. **Settings → General : memory profile.** On 8 GB VRAM, `auto` must show `low`; on a
   16 GB card, `high`. The card shows VRAM, RAM, commit and page file. Check both languages
   (RU / EN).
2. **Writer.** Write an idea (15 s) and generate the storyboard. In `low`, the writer runs on
   the CPU (see its log); the scene texts must appear.
3. **Two scenes.** « Shoot film » in draft quality on LTX 2.3 (or H3 if installed). Expect:
   scene 1 completes, scene 2 starts from the last frame of scene 1 (continuation), no OOM.
   Try « stop after the current scene », then start again: the finished scenes come from the
   cache and are not shot twice. Try one retake (bad take / « shoot again ») and check it
   still works.
4. **Pause and unload.** Set `GEN_PAUSE=30s` in Settings (or `.env`), shoot 2 scenes. During
   the pause the header must show the countdown and the models must be unloaded (VRAM drops
   in the memory panel / `nvidia-smi`); the next scene reloads the model. A scene already in
   cache must not pause. Click « Skip the pause » while a job waits: it must continue.
5. **Manual pause and quiet hours.** Header pause 15 min → start a shot → it waits → cancel
   with « Skip the pause » (`POST /api/pause`, `POST /api/pause/skip`,
   `POST /api/jobs/{id}/skip-pause`). Set `PAUSE_FROM` / `PAUSE_TO` around the current time
   (e.g. the next 10 minutes), start a shot, check it waits until the window ends or is
   skipped; clear the fields to switch it off.
6. **Out-of-memory fallback.** On the 8 GB card, try an H3 `final` scene (or force a low
   `VRAM_BUDGET_GB`). If it runs out of memory, the job must unload, retry once, then fall
   back to `draft` size (video scene) or show a clear message. Check
   `data\scene_log.jsonl` for the row (mode, peak VRAM/RAM, retries, error).
7. **Montage and finish.** Build the montage, then finish at 1080p. Without the RTX Video
   files, 1080p / 4K must fall back to ffmpeg (lanczos), with no HDR10. If the RTX files are
   built, check 1080p / 4K / HDR10.
8. **Memory measurements.** Close the app, then:

   ```cmd
   .venv\Scripts\python.exe tools\bench_memory.py --model ltx23 --quality draft --seconds 5
   .venv\Scripts\python.exe tools\bench_memory.py --model h3 --quality draft --seconds 5
   .venv\Scripts\python.exe tools\bench_memory.py --all
   ```

   Targets on 8 GB in the `low` profile: peak VRAM ≤ 7.5 GB, worker RAM under its restart
   share, commit above the reserve. Plan P7 targets: `worker wrote ≤ video + 128 MB`
   (the video and the logs), `page file in use: growth ≤ 0.5 GB`, and a GPU temperature
   below the card's limit (the low profile loads more weights from RAM/disk, so compare
   seconds per scene before/after: slower is allowed but must be reported).
   `bench_memory.py` writes `data\bench_memory.json`, `data\bench_memory.csv` (one line
   per second: bytes written, page file, RAM, VRAM, temperature) and exits 0 when the scene
   ran, 1 when it failed, 2 when it cannot run here. Compare its numbers with the rows in
   `data\scene_log.jsonl` (`written_mb`, `pagefile_peak_gb`, `pagefile_growth_gb`),
   `data\io\YYYYMMDD.csv` and write the results (before / after) in `CHECKLIST.md`.
9. **`high` profile non-regression.** On a 16 GB / 62 GB PC (or with
   `OFFLOAD_MODE=high` on the 16 GB card), run one scene and `test_pauses.py`,
   `test_pipeline.py`: behaviour must be the same as before these changes.
10. **Memory panel in the header.** Commit / page-file line, VRAM and RAM must update during
    a shoot, and the pause section must show its idle text correctly.
11. **Plan P7 on the 8 GB / 32 GB PC (page file / SSD wear).** In `low` (the default
    there): one H3 scene (draft, 5 s) must give `data\io\YYYYMMDD.csv` with `written_bytes`
    ending near the mp4 size + logs (a few MB, not gigabytes), `pagefile_used_gb` flat
    during the whole scene, and the same picture as before. The worker log
    (`data\h3worker.log`) must say `memory profile low ... weights mmap read-only + assign`
    and must not show `ro mmap: ... ComfyUI's loader`. A single scene and a retake must
    work without the encoder and the UNET sharing the RAM (the log loads CLIP, then
    RemiqoraUnload, then the UNET). Measured on the owner's PC (2026-12-20, RTX 3070 8 GB /
    32 GB): page file flat at 4.85 GB during the 8 sampling steps, +0.5 GB once at the VAE
    decode, worker wrote 4.8 MB. Stop a scene with «Остановить» during the load: no
    window remains with the guard's message. If any model fails or gives a visibly
    different picture with the read-only loader, retry with `WEIGHTS_MMAP=off` in `.env`,
    note which model, and report it. If tile seams appear at the decode, retry with
    `TILED_DECODE=off`. Only after the scene is flat on the page file should the owner try
    a smaller page file (Windows settings, their own decision; the app never touches it).

## Step 4: UI checks (not seen in the cloud)

- Header / status bar: commit + page-file line, pause section (15 / 30 / 60 min buttons),
  « Skip the pause » button, idle pause text.
- Settings → General: « Memory profile » card (detected / mode / budget / options), pause
  card (`PAUSE_FROM`, `PAUSE_TO`: accept `HH:MM`, empty clears, wrong value is refused),
  writer keep-alive setting.
- Help in the app: « Memory profile », « Pause between generations » in RU and EN.
- Desktop installer wizard: RAM check row (warning when RAM < 32 GB), the rest still works.
  Build it on Windows:

  ```cmd
  cd frontend && npm run page && cd ..
  cd desktop && npm run dist
  ```

  It writes `desktop\dist\Remiqora-Video-Setup-0.4.0.exe`. RTX Video goes inside only if
  `tools\rtxvsr\build.ps1 -SdkDir <NVIDIA RTX Video SDK folder>` was run first (needs VS
  2022 Build Tools and the CUDA Toolkit). The installer is not signed: SmartScreen warns.
  Test install, first start and uninstall on Windows 11.

## Step 5: security checks

Automatic scripts (no GPU, no network):

```cmd
.venv\Scripts\python.exe tools\test_cloud_token.py
.venv\Scripts\python.exe tools\test_remote.py
.venv\Scripts\python.exe tools\test_h3_licence.py
.venv\Scripts\python.exe tools\test_manifest_pins.py
.venv\Scripts\python.exe tools\test_app_download_pins.py
.venv\Scripts\python.exe tools\test_install_console.py
```

Manual checks:

- **Local only.** `netstat -ano | findstr :8810` shows `127.0.0.1:8810`, not `0.0.0.0`.
  The app has no authentication; do not set `HOST=0.0.0.0` on an untrusted network.
- **No secrets in git.** `git status --short` is clean of `.env`, `data\cloud.json`,
  `data\hf_token`, `projects\`, `outputs\`. `git ls-files` must list no token or model file.
- **Cloud tokens.** `data\cloud.json` stores RunPod / own-server tokens sealed with Windows
  DPAPI, not in plain text (open the file and check). They are sent only to the chosen
  provider / your own server. `test_cloud_token.py` covers the round trip and migration.
- **Remote worker.** A non-local address must use `https://`; a wrong token is refused;
  file requests with a path outside the models folder are refused; input files are sent
  once by hash and removed on the server.
- **Downloads.** Every file from `install/manifest.json` is fetched at its pinned `rev`,
  checked by size + SHA-256, and a wrong file is deleted. A file outside the manifest is not
  pinned. Test with `test_manifest_pins.py` and `test_app_download_pins.py`.
- **H3 licence.** `tools\install_models.py`, `setup_models.ps1`, the download API and the
  cloud API all refuse H3 without the acceptance flag (`--accept-h3` / `-AcceptH3` / the UI
  checkbox). `test_h3_licence.py` covers this.
- **RTX Video SDK.** NVIDIA's `.exe` / `.dll` / PDF files are never committed
  (`tools\rtxvsr\` only keeps `build.ps1` and `rtx_vsr.cpp`).
- **Smart App Control / SmartScreen.** The installer is unsigned; note any block you hit
  and what the README should say.

## Step 6: report

- Tick done items in `CHECKLIST.md` (`[x]`) and write the measured numbers (VRAM, RAM,
  commit, seconds) and any failure you found.
- Leave `git status` clean and commit the changes (only if the owner asks; do not push to
  `master` without permission).
- Write a short report to the owner: what you installed, which commands ran, which passed or
  failed, the measured figures, screenshots of the new UI if useful, and what is still open.

## Known open items (out of scope of the cloud work)

- Real measurement on 8 GB VRAM / 32 GB RAM (`tools\bench_memory.py`, `data\scene_log.jsonl`).
- Test `--disable-pinned-memory` in the `low` profile via `COMFY_ARGS` (planned in P2).
- Sign the installer and enable updates.
- Linux / macOS portability (the app is Windows + NVIDIA only today).
- Publish the Windows installer on GitHub Releases (the cloud built one locally with wine,
  but had no GitHub token to create a release).
- Build `tools\rtxvsr` (RTX Video SDK files are not in the repo) and test 1080p / 4K / HDR10.
