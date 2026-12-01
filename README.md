# LoRA Forge

**Zero-bloat .NET 10 dataset preparation, tag hygiene, auto-captioning, and CUDA/Cloud TPU training workbench for diffusion LoRAs — built as the upstream training companion for [haven-diffusion](https://github.com/ssfdre38/haven-diffusion).**

LoRA Forge eliminates fragile local Python web UIs and manual folder-prep hacks on CPU-only Windows hosts. Built as a fast, zero-NuGet `.NET 10` core CLI (`lora-forge`) + dark WPF workbench (`LoraForge`), it audits, stages, cleans captions, and emits ready-to-run cloud training jobs for `SD 1.5`, `SDXL`, `Pony V6 XL`, and `FLUX.1` across both CUDA GPUs (`sd-scripts`) and multi-chip Google Cloud TPUs (`v5litepod` / `v6e` via `diffusers` + `torch_xla`).

## Features

- **Span-Based Media & Perceptual Dedupe Audit**: Multi-threaded scanner inspects real PNG/APNG (`IHDR` + `acTL`), JPEG (`SOF0..SOF15` + EXIF orientation rotation), WebP (`VP8`/`VP8L`/`VP8X` animation flag), and BMP headers, filters GIF/MP4/WebM/corrupt payloads, runs deterministic SHA-256 deduplication, and optionally catches resized/re-encoded near-duplicates via 64-bit perceptual dHash (automatically preserving the highest-resolution copy).
- **Scale-Aware Aspect Bucketing & Inline Curation**: Auto-scales `64px`-quantized aspect buckets for 512px through 1024px+ (SDXL/FLUX), flags low-resolution and extreme-aspect outliers, and includes a virtualized filter/search grid with live image preview and inline `.txt` caption editing.
- **Zero-Copy Hardlink Staging**: Non-destructively exports curated Kohya repeat folders (`train/{repeats}_{trigger}`) or flat `diffusers`/Hugging Face `imagefolder` layouts (`train/images` + `metadata.jsonl`) using OS-level hardlinks when on the same drive (automatic copy fallback across drives).
- **Caption Tag Analytics & Bulk Hygiene (`CaptionCurator`)**: Computes dataset-wide tag coverage histograms, flags common scraping noise tags (`watermark`, `signature`, `twitter username`, `lowres`, etc.), and runs dry-run/apply bulk trigger prepend, tag stripping, find/replace, deduplication, underscore cleanup, and automatic `metadata.jsonl` synchronization.
- **Local VLM & Cloud Auto-Captioning**: Built-in resumable concurrent batch captioner for Ollama (`/api/generate`) and OpenAI-compatible Vision APIs (`/v1/chat/completions`), plus optional cloud-side `auto_caption.py` (WD14 Tagger v3 / Florence-2) emitted directly inside CUDA/TPU job bundles.
- **Multi-Chip Cloud TPU & CUDA Emitters (Haven-Native Export)**: Generates validated `sd-scripts` runners (including split-weight FLUX.1 `networks.lora_flux` + `--sdpa`) and multi-chip `xmp.spawn` + `MpDeviceLoader` `bf16` `torch_xla` scripts for SD 1.5, SDXL/Pony XL (dual CLIP + `added_cond_kwargs`), and FLUX.1 (DiT + T5 + rectified flow) that export **Haven Diffusion / `stable-diffusion.cpp`-native** `unet.*`/`transformer.*` `.lora_down`/`.lora_up`/`.alpha` `.safetensors` checkpoints with periodic epoch saving.
- **SafeTensors Audit, PEFT→Haven Converter & Live Haven Bridge**: Reads LoRA rank, alpha, recommended weight, tensor-key architecture, triggers, and top tags; flags raw PEFT `base_model.model.*` compatibility issues and fixes them in milliseconds via streaming zero-RAM binary conversion (`lora-forge convert`); supports `.loraforge.json` project profiles, one-click Haven `.json` sidecar deployment, and live `sd-server` `/api/telemetry` probing + smoke-test rendering.

## Quick Start

```bash
dotnet build -c Release
dotnet run --project LoraForge.Tests

# Headless CLI usage
dotnet run --project LoraForge.Core -- scan /path/to/dataset --res 1024 --min-side 640 --near-dupes
dotnet run --project LoraForge.Core -- prep /path/to/raw /path/to/staged --trigger my_style --repeats 5 --hardlink
dotnet run --project LoraForge.Core -- caption /path/to/staged --endpoint http://127.0.0.1:11434 --model llava --trigger my_style
dotnet run --project LoraForge.Core -- tags /path/to/staged --strip-noise --prepend my_style --spaces
dotnet run --project LoraForge.Core -- emit /path/to/job --arch sdxl --backend tpu --tpu-type v6e-4 --name my_lora
dotnet run --project LoraForge.Core -- inspect /path/to/adapter.safetensors --write-sidecar
dotnet run --project LoraForge.Core -- convert /path/to/peft_lora.safetensors /path/to/haven_lora.safetensors --alpha 16 --trigger my_style
dotnet run --project LoraForge.Core -- haven-check --url http://127.0.0.1:1234

# Launch WPF Workbench (Windows)
dotnet run --project LoraForge.App
```

## License

MIT — see [LICENSE](LICENSE).
