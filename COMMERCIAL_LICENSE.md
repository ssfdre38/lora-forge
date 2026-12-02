# LoRA Forge (`lora-forge`) Commercial License

**Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.**

LoRA Forge (`lora-forge`, including `LoraForge.Core`, `LoraForge.App`, and `LoraForge.Launcher`) is **multi-licensed** under:

1. **GNU Affero General Public License v3.0 (AGPLv3)** — see [LICENSE](LICENSE),
2. **The LoRA Forge Commercial License** — described below (for internal enterprise, closed-source embedding, and proprietary SaaS), and
3. **The LoRA Forge Resell, Marketplace & OEM Commercial License** — see [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md) (for commercial redistribution, AI agent skill marketplaces, white-label platforms, and OEM appliances).

You may choose the open-source AGPLv3 license or obtain the applicable commercial license depending on how you use, modify, embed, host, or distribute LoRA Forge.

---

## Quick Decision Guide: Do You Need a Commercial License?

| Use Case | GNU AGPLv3 (Free) | Commercial License |
| :--- | :---: | :---: |
| Personal LoRA dataset prep, local WD14/VLM captioning, research, education, or private experimentation | Permitted | Not required |
| Open-source projects & public services that release their complete corresponding source code under AGPLv3 (including network-interaction disclosures per AGPLv3 Section 13) | Permitted | Not required |
| **Proprietary SaaS / Hosted Training & Captioning APIs** (exposing `lora-forge` over HTTP, MCP, agent skills, or cloud endpoints without publishing your full service source code under AGPLv3) | Not permitted | **Required** |
| **Closed-Source Product Embedding** (linking `LoraForge.Core` or bundling `lora-forge` / `LoraForge` inside proprietary desktop, cloud, or creative studio applications) | Not permitted | **Required** |
| **Commercial Reselling, AI Agent Skill Marketplaces, White-Label SaaS & OEM Bundles** | Not permitted | **Resell License Required** ([RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md)) |
| **Enterprise Support, SLA, Custom Architecture Emitters & Legal Indemnification** | Not included | **Included** |

---

## Commercial License Benefits

Organizations purchasing a LoRA Forge Commercial License receive:

- **Full Proprietary Rights:** Embed or deploy `lora-forge` and `LoraForge.App` (including the zero-NuGet `.NET 10` core engine, span-based media and perceptual dHash auditor, zero-copy hardlink stager, local WD14 ONNX & VLM captioners, Video LoRA Studio for Wan 2.1/2.2 & LTX-2.x, streaming PEFT-to-Haven SafeTensors converter, and CUDA `sd-scripts` / `musubi-tuner` + Cloud TPU `torch_xla` emitters) inside closed-source applications and private cloud services with **zero AGPLv3 copyleft or source-disclosure obligations**.
- **Hosted Cloud & Multi-Chip TPU Pipeline Rights:** Run automated dataset preparation, captioning, and Cloud TPU / CUDA job generation pipelines across commercial GPU and multi-chip Cloud TPU fleets.
- **Commercial Warranty, Priority Support & Custom Engineering:** Direct access to architecture guidance, custom diffusion/video LoRA emitter targets, performance tuning, and priority patches.
- **Clean IP Provenance:** Zero-NuGet `.NET 10` codebase authored cleanly in-house (see [NOTICE](NOTICE)).

---

## Licensing Tiers

- **Startup / Indie Commercial:** For teams embedding `lora-forge` or `LoraForge.Core` inside proprietary desktop software, internal studio pipelines, or self-hosted commercial products.
- **Cloud & Hosted Pipeline API:** Per-cluster or per-deployment licensing for SaaS platforms, AI agent backends, and inference/training providers invoking `lora-forge` over network APIs or MCP.
- **Enterprise, OEM & Marketplace Resell:** Unlimited internal deployment, custom SLA, and authorized commercial redistribution/marketplace terms (governed jointly with [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md)).

---

## How to Obtain a Commercial License

To request commercial pricing, evaluation terms, or an enterprise licensing agreement, contact:

- **Copyright Holder:** Daniel Elliott (Barrer Software)
- **Email:** `ssfdre38@gmail.com` (Subject: `LoRA Forge Commercial License Inquiry`)
- **Repository:** https://github.com/ssfdre38/lora-forge

Please include a brief description of your deployment model (embedded desktop, internal studio pipeline, or hosted API/agent backend), expected user or compute scale, and whether you require enterprise support or custom emitter targets.

---

## User-Trained Weights, Datasets & Captions (Always 100% Yours)

**LoRA Forge does not claim any ownership or copyleft rights over your creative outputs.** Datasets you organize, captions (`.txt` / `metadata.jsonl`) you generate or clean, and trained LoRA model weights (`.safetensors`) produced by running LoRA Forge belong **100% to you** under whatever license you choose — even when using LoRA Forge under GNU AGPLv3.

The multi-licensing requirements in this document apply strictly to the **LoRA Forge software itself** (`LoraForge.Core`, `LoraForge.App`, `LoraForge.Launcher`, source code, compiled binaries, emitted runner scripts/templates, and derivative services/wrappers).

---

## Scope, Anti-Circumvention & Effective Date

Effective with the AGPLv3 dual-license transition of `lora-forge`, all current and future source code, binaries, CUDA/CPU/TPU job emitters, SafeTensors converters, and releases in this repository are governed by this multi-licensing model (GNU AGPLv3, LoRA Forge Commercial License, or LoRA Forge Resell Commercial License).

- **Network & Subprocess Wrapper Boundary:** Wrapping or invoking `lora-forge` binaries, DLLs, or emitted scripts behind a proprietary web UI, REST/gRPC API, MCP server, or cloud agent backend to provide network services to users without making the complete Corresponding Source of the integrated service available under GNU AGPLv3 Section 13 requires a Commercial or Resell Commercial License.
- **No Implied Trademark or Commercial Rights:** Except as expressly granted under GNU AGPLv3 (including Section 7 legal-notice preservation) or a countersigned written Commercial License, no rights are granted to Barrer Software trademarks (`LoRA Forge`, `Barrer Software`, `Haven Diffusion`) or proprietary redistribution.
- **Prior Snapshots:** Nothing in this document retroactively revokes permissions already granted for exact snapshots published under prior commits before the license transition.

*(Optional external runtime tools invoked by user workflows remain subject to their respective licenses as documented in [NOTICE](NOTICE).)*
