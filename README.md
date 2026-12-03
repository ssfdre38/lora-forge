<p align="left">
  <img src="assets/lora-forge.svg" alt="LoRA Forge Icon" width="76" height="76" />
</p>

# LoRA Forge

[![License](https://img.shields.io/badge/License-AGPLv3%20%7C%20Commercial%20%7C%20Resell-purple.svg)](#license)

**Zero-bloat .NET 10 universal diffusion LoRA studio — dataset preparation, tag hygiene, WD14/VLM auto-captioning, and Local CPU / CUDA GPU / Cloud TPU training exporting standard `.safetensors` adapters compatible with ComfyUI, Automatic1111, WebUI Forge, InvokeAI, Diffusers, `stable-diffusion.cpp`, Civitai, and [haven-diffusion](https://github.com/ssfdre38/haven-diffusion).**

LoRA Forge eliminates fragile Python web UIs and manual folder-prep hacks. Built as a fast, zero-NuGet `.NET 10` core CLI (`lora-forge`), dark WPF desktop studio (`LoraForge`), and embedded Headless Web UI, it audits, stages, cleans captions, trains locally or in the cloud, and exports ready-to-use universal LoRAs for `SD 1.5`, `SDXL`, `Pony V6 XL`, `FLUX.1`, `Wan 2.1/2.2`, and `LTX-2` across Local CPU/GPU, CUDA (`sd-scripts` / `musubi-tuner`), and multi-chip Google Cloud TPUs (`v5litepod` / `v6e` via `diffusers` + `torch_xla`).

## Features

- **Span-Based Media & Perceptual Dedupe Audit**: Multi-threaded scanner inspects real PNG/APNG (`IHDR` + `acTL`), JPEG (`SOF0..SOF15` + EXIF orientation rotation), WebP (`VP8`/`VP8L`/`VP8X` animation flag), and BMP headers, filters GIF/MP4/WebM/corrupt payloads, runs deterministic SHA-256 deduplication, and optionally catches resized/re-encoded near-duplicates via 64-bit perceptual dHash (automatically preserving the highest-resolution copy).
- **Scale-Aware Aspect Bucketing & Inline Curation**: Auto-scales `64px`-quantized aspect buckets for 512px through 1024px+ (SDXL/FLUX), flags low-resolution and extreme-aspect outliers, and includes a virtualized filter/search grid with live image preview and inline `.txt` caption editing.
- **Zero-Copy Hardlink Staging**: Non-destructively exports curated Kohya repeat folders (`train/{repeats}_{trigger}`) or flat `diffusers`/Hugging Face `imagefolder` layouts (`train/images` + `metadata.jsonl`) using OS-level hardlinks when on the same drive (automatic copy fallback across drives).
- **Caption Tag Analytics & Bulk Hygiene (`CaptionCurator`)**: Computes dataset-wide tag coverage histograms, flags common scraping noise tags (`watermark`, `signature`, `twitter username`, `lowres`, etc.), and runs dry-run/apply bulk trigger prepend, tag stripping, find/replace, deduplication, underscore cleanup, and automatic `metadata.jsonl` synchronization.
- **Local WD14 Tagger v3 (ONNX), VLM & Cloud Auto-Captioning**: Built-in **Local WD14 Tagger v3** (`SmilingWolf/wd-swinv2-tagger-v3`, `vit`, `convnext`, `eva02-large`) running via an isolated private ONNX Runtime venv for fast CPU/GPU Danbooru body, anatomy, pose, clothing, and character tagging with zero VLM refusals; resumable Ollama (`/api/generate`) and OpenAI-compatible Vision LLM (`/v1/chat/completions`) support with refusal guard, non-destructive 1-image preview, per-request system override, and `.loraforge-index.json` duplicate skipping; plus cloud-side `auto_caption.py` (WD14 / Florence-2) emitted inside CUDA/TPU job bundles.
- **Local CPU Baseline, CUDA GPU & Multi-Chip Cloud TPU Emitters (Universal `.safetensors` Export)**: Supports **zero-GPU local CPU baseline training** (`--backend cpu` / `train-cpu` using isolated private PyTorch CPU venv, two-phase VAE/text-encoder disk pre-caching, Min-SNR-γ 5.0, noise offset, 10% CFG caption dropout, opt-in 64px aspect-ratio bucketing, step checkpointing + atomic auto-resume + graceful Stop & Save, **fixed-seed visual checkpoint sampling** `--sample-prompt` with live Tab 4 preview thumbnail, physical-core thread tuning, bf16/oneDNN autocast, and local `.safetensors` checkpoint loading), validated CUDA `sd-scripts` / `musubi-tuner` runners, and multi-chip `xmp.spawn` + `MpDeviceLoader` `bf16` `torch_xla` TPU scripts — all exporting **universal standard LoRA** `.safetensors` checkpoints (with `.alpha` scalars and optional metadata `.json` sidecars) that drop directly into **ComfyUI, Automatic1111, WebUI Forge, InvokeAI, Diffusers, `stable-diffusion.cpp`, Civitai, and Haven Diffusion**.
- **Video LoRA Studio (Wan 2.1 / Wan 2.2 / LTX-2.x)**: Dedicated video clip auditor (`MP4`, `WebM`, `MOV`, `MKV`, `GIF`, `APNG`, animated `WebP` via `ffprobe` + binary fallback), 16px-aligned `ffmpeg` H.264/FPS/frame-count staging with audio stripping (`videos/` + `metadata.jsonl` + `musubi-tuner` `dataset_video.toml`), multi-keyframe WD14 consensus & VLM video auto-captioning, CUDA `musubi-tuner` + multi-chip Cloud TPU `torch_xla` emitters, and Wan/LTX SafeTensors inspection & PEFT→Standard LoRA conversion.
- **SafeTensors Audit, PEFT→Standard LoRA Converter & Optional Live Preview Bridge**: Reads LoRA rank, alpha, recommended weight, tensor-key architecture, triggers, and top tags; flags raw PEFT `base_model.model.*` compatibility issues and converts them in milliseconds via streaming zero-RAM binary conversion (`lora-forge convert`) into universal Kohya/ComfyUI/A1111/`sd.cpp`/Haven format; supports `.loraforge.json` project profiles, one-click copying to any LoRA models folder (+ optional `.json` sidecar), and an optional live `sd-server` / Haven Diffusion bridge for `/api/telemetry` probing + smoke-test rendering (`Save PNG...`).
- **Embedded Headless Web Studio & REST/SSE Daemon (`lora-forge serve`)**: Zero-npm, dark-theme browser workbench embedded directly inside the `lora-forge` binary (`GET /` with strict CSP + `X-Frame-Options: DENY`), powered by a zero-NuGet `TcpListener` HTTP/1.1 + SSE server that binds **any custom IP (local LAN, NetBird/Tailscale/WireGuard VPN, or `0.0.0.0`) and custom port with zero Windows Administrator / `netsh urlacl` friction**. Includes persistent `server.json` settings (`--save-config`, `--list-ips`, `LORAFORGE_HOST` / `LORAFORGE_PORT` / `LORAFORGE_API_KEY`), an in-app **Web UI Server** settings & live start/stop modal in the WPF desktop app, live SSE log streaming (`/api/jobs/{id}/events`), live checkpoint sample preview streaming (`/api/jobs/{id}/sample`), graceful Stop & Save (`/api/jobs/{id}/stop`), Haven Diffusion live rendering (`/api/haven/render`), loopback-first Bearer authentication, and AGPLv3 Section 13 `/api/health` + `/api/license` notices.
- **First-Class Network Storage, NAS & SMB/NFS Browser (`lora-forge drives`)**: Natively discovers and browses local drives, mapped Windows network drives (resolving live UNC targets via `WNetGetConnectionW`), active unmapped SMB shares (`\\nas\share`), and Linux NFS/CIFS/SSHFS/FUSE mounts (`/proc/mounts`) across the WPF desktop studio, CLI (`lora-forge drives`), and authenticated Headless Web Studio (`Browse...` modal across all 6 tabs via `/api/fs/roots` & `/api/fs/browse`). Scanners automatically skip inaccessible folders and NAS metadata/recycle trees (`#recycle`, `@eaDir`, `.Trash-*`, `$RECYCLE.BIN`) and cap network scan concurrency (4 image readers / 2 video `ffprobe` readers) to prevent SMB/NFS I/O saturation.
- **Native Installers & Portable Releases**: Automated GitHub Releases ship a **Windows Inno Setup installer** (`LoraForge-Setup-vX.Y.Z-win-x64.exe` with custom Web UI IP/port/API key wizard, Start Menu shortcuts, `PATH` setup, `.loraforge.json` association & clean uninstaller), portable self-contained archives (`win-x64.zip` & `linux-x64.tar.gz` + `SHA256SUMS.txt`), and checksum-verified 1-line installers (`scripts/install.ps1` and `scripts/install.sh --systemd`).

## Install

### Windows (Desktop Workbench + CLI + Web UI)
- **Installer (Recommended)**: Download `LoraForge-Setup-vX.Y.Z-win-x64.exe` from [GitHub Releases](https://github.com/ssfdre38/lora-forge/releases) — installs `LoraForge.exe` (WPF Studio), `lora-forge.exe` (CLI/Web UI), optional custom Web UI IP/port/API key configuration (`%LOCALAPPDATA%\LoraForge\server.json`), Start Menu shortcuts, and `PATH` automatically (no `.NET` SDK required).
- **PowerShell 1-Liner**:
  ```powershell
  irm https://raw.githubusercontent.com/ssfdre38/lora-forge/main/scripts/install.ps1 | iex

  # Or configure a custom VPN/LAN IP & port during install:
  # .\install.ps1 -BindHost 100.64.0.10 -Port 8865 -ApiKey "my-secret-token"
  ```
- **Portable ZIP**: Download `LoraForge-vX.Y.Z-win-x64.zip` and double-click `LoraForge.exe`.

### Linux / Headless GPU & Cloud TPU Servers (CLI + Browser Web UI)
```bash
# Install lora-forge CLI & Headless Web UI (verifies SHA-256 automatically)
curl -fsSL https://raw.githubusercontent.com/ssfdre38/lora-forge/main/scripts/install.sh | bash

# Or install AND start a persistent user systemd service on http://127.0.0.1:7865/
curl -fsSL https://raw.githubusercontent.com/ssfdre38/lora-forge/main/scripts/install.sh | bash -s -- --systemd

# Or bind directly to a VPN / LAN IP (e.g. NetBird / Tailscale / WireGuard) and custom port:
curl -fsSL https://raw.githubusercontent.com/ssfdre38/lora-forge/main/scripts/install.sh | bash -s -- --systemd --host 100.64.0.10 --port 8865 --api-key "my-secret-token"

# Discover detected local / LAN / VPN IP addresses and save custom bind settings to server.json:
lora-forge serve --list-ips
lora-forge serve --host 100.64.0.10 --port 8865 --api-key "my-secret-token" --save-config
lora-forge serve   # Automatically reuses saved server.json (CLI > env > server.json > 127.0.0.1:7865)

# Or keep 127.0.0.1 and forward over SSH:
ssh -L 7865:127.0.0.1:7865 user@your-gpu-server   # then open http://127.0.0.1:7865/
```

> **Desktop App Custom Server Settings**: Click **Web UI Server** in the top titlebar of `LoraForge.exe` to pick any detected local/LAN/VPN IP, set a custom port, generate a CSPRNG Bearer API key, save `server.json`, and Start/Stop the embedded Web Studio live.

## Quick Start (From Source)

Everything runs directly from the repository root with `dotnet run`:

```bash
# Launch WPF Workbench (Windows)
dotnet run

# Run full unit test suite
dotnet run -- test

# Headless CLI commands
dotnet run -- --help
dotnet run -- scan /path/to/dataset --res 1024 --min-side 640 --near-dupes
dotnet run -- prep /path/to/raw /path/to/staged --trigger my_style --repeats 5 --hardlink
dotnet run -- wd14 /path/to/dataset --trigger my_style --wd14-model swinv2       # fast local WD14 ONNX tagging (zero refusals)
dotnet run -- wd14 --test-image /path/to/sample.png --trigger my_style           # non-destructive 1-image WD14 preview
dotnet run -- caption /path/to/staged --trigger my_style                         # auto-detects fastest local VLM model
dotnet run -- caption --list-models --endpoint http://127.0.0.1:11434            # inspect detected Ollama vision models
dotnet run -- tags /path/to/staged --strip-noise --prepend my_style --spaces
dotnet run -- emit /path/to/job --arch sdxl --backend tpu --tpu-type v6e-4 --name my_lora
dotnet run -- emit /path/to/cpu_job --arch sd15 --backend cpu --name my_cpu_lora
dotnet run -- train-cpu /path/to/cpu_job --data /path/to/dataset --arch sd15 --trigger my_style --max-steps 1000 --save-every-steps 250 --sample-prompt "my_style, portrait"
dotnet run -- video-scan /path/to/clips --min-side 320
dotnet run -- video-caption /path/to/clips --engine wd14 --keyframes 3 --trigger motion_tok
dotnet run -- video-prep /path/to/clips /path/to/video_staged --width 832 --height 480 --fps 16 --frames 49
dotnet run -- emit /path/to/video_job --arch wan21 --backend cuda --fps 16 --frames 49 --name my_wan_lora
dotnet run -- inspect /path/to/adapter.safetensors --write-sidecar
dotnet run -- convert /path/to/peft_lora.safetensors /path/to/universal_lora.safetensors --alpha 16 --trigger my_style
dotnet run -- haven-check --url http://127.0.0.1:1234
dotnet run -- drives                                                             # list local drives, mapped SMB shares & NFS/CIFS mounts
dotnet run -- serve --host 127.0.0.1 --port 7865 --api-key my-secret-token
```

## License

**Copyright (C) 2026 Daniel Elliott / Barrer Software.**

`lora-forge` is **multi-licensed**:

- **Open Source — GNU Affero General Public License v3.0 (AGPLv3):** Free to use, modify, and distribute for personal, academic, research, and AGPLv3-compliant open-source projects (including full Section 13 network-interaction source disclosure). See [LICENSE](LICENSE).
- **Commercial License:** Required for closed-source embedding (`LoraForge.Core` / `LoraForge.App`), proprietary SaaS/hosted endpoints, or enterprise deployment without AGPLv3 source disclosure. See [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).
- **Resell, Marketplace & OEM Commercial License:** Required for commercial redistribution, paid/metered AI agent skill marketplace listings, white-label SaaS portals, or commercial OEM bundles. See [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md).
- **Your Outputs Are 100% Yours:** Trained LoRA weights (`.safetensors`), cleaned captions, and datasets produced by running LoRA Forge belong exclusively to you with zero copyleft encumbrance.

Runtime tool notices are listed in [NOTICE](NOTICE), contribution/CLA terms in [CONTRIBUTING.md](CONTRIBUTING.md), and security/hardening guarantees in [SECURITY.md](SECURITY.md).
