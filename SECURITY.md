# Security Policy — LoRA Forge (`lora-forge`)

**Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.**

## Security Architecture & Trust Boundaries

LoRA Forge is designed as a **local-first, zero-telemetry, zero-NuGet `.NET 10`** workbench:

1. **Zero Hidden Network Calls / Zero Telemetry:**
   - LoRA Forge never phones home or transmits user datasets, captions, or weights unless the user explicitly configures an Ollama/OpenAI-compatible VLM endpoint, Hugging Face model download, Haven Diffusion server URL, or Cloud TPU/GCS staging bucket.
   - HTTP clients strictly validate `http://` or `https://` URI schemes.
2. **Isolated Python Virtual Environments:**
   - Optional local Python runtimes (WD14 ONNX tagger and PyTorch CPU/GPU trainer) are strictly confined to private virtual environments under `%LOCALAPPDATA%\LoraForge\` (Windows) or `~/.local/share/lora-forge/` (Linux/macOS) and never modify the user's global Python installation.
3. **Dataset Immutability & Path Containment:**
   - Dataset scanning and staging operate read-only against source media directories (exporting via OS hardlinks or copies into separate output folders).
   - Emitted training bundle writers and Python `metadata.jsonl` loaders enforce directory-boundary containment to reject path-traversal (`..`) escapes.
4. **Shell & Binary Hardening:**
   - User-supplied project names, triggers, base model paths, and GCP/GCS settings interpolated into emitted bash/PowerShell/Python scripts are strictly sanitized and escaped against shell command injection.
   - SafeTensors inspection and PEFT-to-Haven binary conversion bound header sizes (`<= 64 MB`), validate non-negative tensor dimensions and file-relative `data_offsets`, reject duplicate output tensor key collisions, and write outputs atomically via temporary files.
   - All `.pt` latent caches, `.loraforge-index.json` indexes, and `.loraforge.json` project profiles use atomic temporary-file-then-rename persistence.

## Supported Versions

Security fixes are applied to the latest commit on the `main` branch and tagged releases (`v0.1.0+`).

## Reporting a Vulnerability

Please **do not** disclose unpatched security vulnerabilities in public GitHub issues.

Report security issues privately to:

- **Security Contact:** Daniel Elliott (Barrer Software)
- **Email:** `ssfdre38@gmail.com` (Subject: `[SECURITY] LoRA Forge Vulnerability Report`)
- **Repository:** https://github.com/ssfdre38/lora-forge

Include reproduction steps, affected component/commit hash, and any suggested mitigation. We aim to acknowledge reports within 72 hours.
