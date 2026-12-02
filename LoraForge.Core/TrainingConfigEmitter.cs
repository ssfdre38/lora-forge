// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace LoraForge.Core;

/// <summary>
/// Parameterized configuration and cloud runner emitter generating ready-to-execute
/// sd-scripts CUDA manifests, multi-chip Cloud TPU torch_xla jobs exporting Haven-native
/// SafeTensors LoRAs, optional cloud auto-captioning scripts, and Haven Diffusion sidecars.
/// </summary>
public static class TrainingConfigEmitter
{
    private sealed record ArchSpec(
        string DisplayName,
        string HavenBaseModel,
        string ModelSpecArch,
        int DefaultResolution,
        string DefaultModelId,
        string SdScriptsEntrypoint,
        int ClipSkip,
        double BaseVramGb,
        string VramTag);

    private static readonly IReadOnlyDictionary<BaseModelArch, ArchSpec> ArchTable =
        new Dictionary<BaseModelArch, ArchSpec>
        {
            [BaseModelArch.Sd15] = new(
                "Stable Diffusion 1.5", "SD 1.5", "stable-diffusion-v1",
                512, "runwayml/stable-diffusion-v1-5", "train_network.py", 1, 7.2, "SD 1.5"),
            [BaseModelArch.Sdxl] = new(
                "Stable Diffusion XL", "SDXL 1.0", "stable-diffusion-xl-v1-base",
                1024, "stabilityai/stable-diffusion-xl-base-1.0", "sdxl_train_network.py", 1, 14.5, "SDXL"),
            [BaseModelArch.PonyXl] = new(
                "Pony Diffusion V6 XL", "Pony", "stable-diffusion-xl-v1-base",
                1024, "AstraliteHeart/pony-diffusion-v6-xl", "sdxl_train_network.py", 2, 14.5, "Pony XL"),
            [BaseModelArch.Flux1] = new(
                "FLUX.1-dev", "Flux.1 D", "flux-1-dev",
                1024, "black-forest-labs/FLUX.1-dev", "flux_train_network.py", 1, 21.5, "FLUX.1"),
            [BaseModelArch.Wan21] = new(
                "Wan 2.1 T2V (Video)", "Wan 2.1", "wan-2.1-t2v",
                480, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "wan_train_network.py", 1, 16.5, "Wan 2.1"),
            [BaseModelArch.Wan22] = new(
                "Wan 2.2 TI2V / A14B (Video)", "Wan 2.2", "wan-2.2-ti2v",
                512, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "wan_train_network.py", 1, 22.0, "Wan 2.2"),
            [BaseModelArch.Ltx2] = new(
                "LTX-2.3 / LTX-2.5 (Video)", "LTX-2", "ltx-2.5",
                512, "Lightricks/LTX-2.5", "ltx_train_network.py", 1, 24.0, "LTX-2")
        };

    /// <summary>Returns true if the target architecture trains temporal video LoRA adapters.</summary>
    public static bool IsVideoArchitecture(BaseModelArch arch) =>
        arch is BaseModelArch.Wan21 or BaseModelArch.Wan22 or BaseModelArch.Ltx2;

    private const string SharedHavenLoraExportPython = """
def export_haven_lora_safetensors(peft_model, out_path: Path, root_prefix: str, lora_alpha: float, dtype, metadata: dict):
    '''
    Converts PEFT state dict (base_model.model.*.lora_A/B.weight) into Haven Diffusion /
    stable-diffusion.cpp / ComfyUI-native keys (<root_prefix>.*.lora_down.weight, .lora_up.weight, .alpha)
    so every tensor loads cleanly without being silently skipped.
    '''
    raw = get_peft_model_state_dict(peft_model)
    converted = {}
    seen_stems = set()
    for key, tensor in raw.items():
        clean = key
        for strip in ("base_model.model.", f"{root_prefix}."):
            if clean.startswith(strip):
                clean = clean[len(strip):]

        if clean.endswith(".lora_A.default.weight"):
            stem = clean[:-len(".lora_A.default.weight")]
            suffix = ".lora_down.weight"
        elif clean.endswith(".lora_B.default.weight"):
            stem = clean[:-len(".lora_B.default.weight")]
            suffix = ".lora_up.weight"
        elif clean.endswith(".lora_A.weight"):
            stem = clean[:-len(".lora_A.weight")]
            suffix = ".lora_down.weight"
        elif clean.endswith(".lora_B.weight"):
            stem = clean[:-len(".lora_B.weight")]
            suffix = ".lora_up.weight"
        else:
            continue

        full_stem = f"{root_prefix}.{stem}"
        converted[full_stem + suffix] = tensor.detach().to("cpu", dtype=dtype).contiguous().clone()
        seen_stems.add(full_stem)

    for stem in sorted(seen_stems):
        converted[stem + ".alpha"] = torch.tensor(float(lora_alpha), dtype=torch.float32)

    meta = dict(metadata)
    meta["alpha"] = str(lora_alpha)
    save_file(converted, str(out_path), metadata=meta)
""";

    private const string SharedDiffusionLossPython = """
def compute_snr(noise_scheduler, timesteps: torch.Tensor) -> torch.Tensor:
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)
    sqrt_alphas = alphas_cumprod[timesteps].sqrt()
    sqrt_one_minus = (1.0 - alphas_cumprod[timesteps]).sqrt()
    return (sqrt_alphas / sqrt_one_minus.clamp(min=1e-6)) ** 2


def compute_diffusion_loss(
    pred: torch.Tensor,
    latents: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
    noise_scheduler,
    min_snr_gamma: float = 5.0,
) -> torch.Tensor:
    '''
    Supports epsilon and v_prediction checkpoints automatically with Min-SNR-gamma weighting
    (Hang et al., ICCV 2023) for 2-3x faster LoRA convergence at zero extra FLOPs.
    '''
    pred_type = getattr(noise_scheduler.config, "prediction_type", "epsilon")
    if pred_type == "v_prediction":
        target = noise_scheduler.get_velocity(latents.float(), noise.float(), timesteps)
    else:
        target = noise.float()

    per_sample = F.mse_loss(pred.float(), target, reduction="none").mean(dim=list(range(1, pred.ndim)))
    if min_snr_gamma > 0.0:
        snr = compute_snr(noise_scheduler, timesteps)
        gamma = torch.full_like(snr, float(min_snr_gamma))
        if pred_type == "v_prediction":
            weights = torch.minimum(snr, gamma) / (snr + 1.0)
        else:
            weights = torch.minimum(snr, gamma) / snr.clamp(min=1e-6)
        return (per_sample * weights).mean()
    return per_sample.mean()
""";

    /// <summary>Returns recommended defaults for a chosen diffusion architecture.</summary>
    public static TrainingProfile CreateDefaultProfile(
        BaseModelArch arch,
        ComputeTarget backend,
        string projectName = "my_lora_v1",
        string trigger = "concept_style")
    {
        ArchSpec spec = ArchTable[arch];
        bool isVideo = IsVideoArchitecture(arch);
        bool isCpu = backend == ComputeTarget.LocalCpu;
        return new TrainingProfile
        {
            ProjectName = projectName,
            TriggerWord = trigger,
            Architecture = arch,
            Backend = backend,
            BaseModelId = spec.DefaultModelId,
            Resolution = isCpu && !isVideo && spec.DefaultResolution > 768 ? 768 : spec.DefaultResolution,
            VideoFps = arch == BaseModelArch.Wan21 ? 16 : 24,
            VideoFrameCount = isCpu ? 17 : 49,
            BatchSize = (isVideo || isCpu) ? 1 : 4,
            GradientAccumulation = (isVideo || isCpu) ? 2 : 1,
            MixedPrecision = arch == BaseModelArch.Sd15 && backend == ComputeTarget.CudaSdScripts ? "fp16" : "bf16",
            NetworkDim = (arch == BaseModelArch.Flux1 || isVideo || isCpu) ? 16 : 32,
            NetworkAlpha = 16
        };
    }

    /// <summary>Maps a Cloud TPU accelerator type (e.g. v6e-1, v5litepod-4, v4-8) to its matching GCP runtime image.</summary>
    public static string ResolveTpuRuntimeVersion(string? acceleratorType)
    {
        string norm = (acceleratorType ?? string.Empty).Trim().ToLowerInvariant();
        if (norm.StartsWith("v6e", StringComparison.Ordinal)) return "v2-alpha-tpuv6e";
        if (norm.StartsWith("v5litepod", StringComparison.Ordinal) || norm.StartsWith("v5p", StringComparison.Ordinal)) return "v2-alpha-tpuv5";
        if (norm.StartsWith("v4", StringComparison.Ordinal) || norm.StartsWith("v3", StringComparison.Ordinal) || norm.StartsWith("v2", StringComparison.Ordinal))
        {
            return "tpu-ubuntu2204-base";
        }
        return "v2-alpha-tpuv5";
    }

    /// <summary>Parses chip count from a Cloud TPU accelerator string (e.g. v6e-4 -> 4, v5litepod-1 -> 1).</summary>
    public static int ResolveTpuChipCount(string? acceleratorType)
    {
        if (string.IsNullOrWhiteSpace(acceleratorType)) return 1;
        int dash = acceleratorType.LastIndexOf('-');
        if (dash >= 0 && dash + 1 < acceleratorType.Length &&
            int.TryParse(acceleratorType[(dash + 1)..], out int chips) && chips >= 1)
        {
            return Math.Min(chips, 256);
        }
        return 1;
    }

    /// <summary>Computes recommended Haven Diffusion inference LoRA weight matching runtime.cpp heuristics.</summary>
    public static double ComputeRecommendedWeight(string projectName, int networkDim, double networkAlpha)
    {
        double weight = projectName.Contains("slider", StringComparison.OrdinalIgnoreCase) ? 0.7 : 0.8;
        if (networkDim > 0 && networkAlpha > 0)
        {
            double ratio = networkAlpha / networkDim;
            if (ratio > 1.25) weight = 0.65;
            else if (ratio <= 0.55 && Math.Abs(weight - 0.8) < 0.001) weight = 1.0;
        }
        return weight;
    }

    /// <summary>Builds a Haven Diffusion / sd-server compatible sidecar JSON describing triggers and base architecture.</summary>
    public static string BuildHavenSidecarJson(
        string projectName,
        string baseModelLabel,
        IReadOnlyList<string> triggers,
        int? networkDim = null,
        double? networkAlpha = null,
        double? recommendedWeight = null)
    {
        string[] cleanTriggers = triggers
            .Where(t => !string.IsNullOrWhiteSpace(t))
            .Select(t => t.Trim())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();

        double weight = recommendedWeight ?? ComputeRecommendedWeight(
            projectName,
            networkDim ?? 0,
            networkAlpha ?? 0);

        var obj = new Dictionary<string, object?>
        {
            ["name"] = projectName,
            ["baseModel"] = baseModelLabel,
            ["trainedWords"] = cleanTriggers,
            ["activation text"] = string.Join(", ", cleanTriggers),
            ["recommended_weight"] = Math.Round(weight, 2),
            ["network_dim"] = networkDim,
            ["network_alpha"] = networkAlpha,
            ["generated_by"] = "LoRA Forge"
        };

        return JsonSerializer.Serialize(obj, new JsonSerializerOptions { WriteIndented = true });
    }

    /// <summary>Computes exact step budgets, memory estimates, and training scripts/configs.</summary>
    public static TrainingPlan BuildPlan(TrainingProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ArchSpec spec = ArchTable[profile.Architecture];

        int replicas = profile.Backend == ComputeTarget.CloudTpuXla
            ? ResolveTpuChipCount(profile.TpuAcceleratorType)
            : 1;
        int effBatch = Math.Max(1, profile.BatchSize) * Math.Max(1, profile.GradientAccumulation) * replicas;
        long samplesPerEpoch = Math.Max(1L, (long)profile.ImageCount * Math.Max(1, profile.Repeats));
        int stepsPerEpoch = (int)Math.Max(1, Math.Ceiling((double)samplesPerEpoch / effBatch));
        int totalSteps = stepsPerEpoch * Math.Max(1, profile.Epochs);

        double batchPenalty = Math.Max(0, profile.BatchSize - 1) * (profile.Resolution >= 1024 ? 1.8 : 0.7);
        double rankFactor = profile.NetworkDim > 32 ? (profile.NetworkDim - 32) * 0.04 : 0.0;
        double estVram = Math.Round(spec.BaseVramGb + batchPenalty + rankFactor, 1);

        Dictionary<string, string> files = profile.Backend switch
        {
            ComputeTarget.CudaSdScripts => EmitCudaBundle(profile, spec, totalSteps, estVram),
            ComputeTarget.CloudTpuXla => EmitCloudTpuBundle(profile, spec, totalSteps, estVram, replicas),
            ComputeTarget.LocalCpu => EmitLocalCpuBundle(profile, spec, totalSteps, estVram),
            _ => EmitCudaBundle(profile, spec, totalSteps, estVram)
        };

        if (profile.EmitCloudAutoCaptioner)
        {
            if (IsVideoArchitecture(profile.Architecture))
            {
                files["auto_caption_video.py"] = VideoDatasetEngine.EmitCloudVideoAutoCaptionScript(profile.TriggerWord, keyframesPerClip: 3);
            }
            else
            {
                string engine = profile.Architecture == BaseModelArch.Flux1 ? "florence2" : "wd14";
                files["auto_caption.py"] = AutoCaptioner.EmitCloudAutoCaptionScript(profile.TriggerWord, engine);
            }
        }

        if (profile.EmitHavenSidecar)
        {
            string safeProj = DatasetPrepEngine.SanitizeFolderToken(profile.ProjectName);
            files[$"{safeProj}.json"] = BuildHavenSidecarJson(
                safeProj,
                spec.HavenBaseModel,
                string.IsNullOrWhiteSpace(profile.TriggerWord) ? Array.Empty<string>() : [profile.TriggerWord],
                profile.NetworkDim,
                profile.NetworkAlpha);
        }

        return new TrainingPlan
        {
            EffectiveBatchSize = effBatch,
            StepsPerEpoch = stepsPerEpoch,
            TotalSteps = totalSteps,
            EstimatedVramGb = estVram,
            EmittedFiles = files
        };
    }

    /// <summary>Strips ASCII control characters and escapes a value for safe interpolation inside double-quoted bash strings.</summary>
    public static string EscapeBashDoubleQuoted(string? value)
    {
        if (string.IsNullOrEmpty(value)) return string.Empty;
        var sb = new StringBuilder(value.Length);
        foreach (char c in value)
        {
            if (c < 0x20 || c == 0x7F) continue;
            if (c is '\\' or '"' or '$' or '`') sb.Append('\\');
            sb.Append(c);
        }
        return sb.ToString();
    }

    /// <summary>Sanitizes a value interpolated inside single quotes within a double-quoted ssh --command string.</summary>
    public static string EscapeRemoteSingleQuoted(string? value)
    {
        if (string.IsNullOrEmpty(value)) return string.Empty;
        var sb = new StringBuilder(value.Length);
        foreach (char c in value)
        {
            if (c < 0x20 || c == 0x7F || c == '\'') continue;
            if (c is '\\' or '"' or '$' or '`') sb.Append('\\');
            sb.Append(c);
        }
        return sb.ToString();
    }

    /// <summary>Strips ASCII control characters and escapes a value for safe interpolation inside double-quoted Python string literals.</summary>
    public static string EscapePythonDoubleQuoted(string? value)
    {
        if (string.IsNullOrEmpty(value)) return string.Empty;
        var sb = new StringBuilder(value.Length);
        foreach (char c in value)
        {
            if (c < 0x20 || c == 0x7F) continue;
            if (c is '\\' or '"') sb.Append('\\');
            sb.Append(c);
        }
        return sb.ToString();
    }

    /// <summary>Sanitizes a GCP identifier (project ID, zone, accelerator type) to strict safe token characters [a-zA-Z0-9._-].</summary>
    public static string SanitizeGcpIdentifier(string? value, string fallback)
    {
        if (string.IsNullOrWhiteSpace(value)) return fallback;
        var sb = new StringBuilder(value.Length);
        foreach (char c in value.Trim())
        {
            if (char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.') sb.Append(c);
        }
        return sb.Length > 0 ? sb.ToString() : fallback;
    }

    /// <summary>Sanitizes a GCS bucket URI (gs://bucket/prefix) to safe path characters without shell metacharacters.</summary>
    public static string SanitizeGcsBucketUri(string? value, string fallback = "gs://my-lora-bucket")
    {
        if (string.IsNullOrWhiteSpace(value)) return fallback;
        string trimmed = value.Trim();
        if (!trimmed.StartsWith("gs://", StringComparison.OrdinalIgnoreCase)) trimmed = "gs://" + trimmed.TrimStart('/');
        var sb = new StringBuilder(trimmed.Length);
        sb.Append("gs://");
        foreach (char c in trimmed[5..])
        {
            if (char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.' or '/') sb.Append(c);
        }
        string clean = sb.ToString().TrimEnd('/');
        return clean.Length > 5 ? clean : fallback;
    }

    /// <summary>Whitelists mixed precision identifiers for emitted training scripts.</summary>
    public static string SanitizeMixedPrecision(string? value) =>
        (value ?? string.Empty).Trim().ToLowerInvariant() switch
        {
            "fp16" => "fp16",
            "no" => "no",
            _ => "bf16"
        };

    /// <summary>Writes all emitted training scripts and configs into a target directory with strict path-traversal containment.</summary>
    public static void WritePlanToDirectory(TrainingPlan plan, string outputDir)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDir);
        string fullOutDir = Path.GetFullPath(outputDir);
        Directory.CreateDirectory(fullOutDir);
        string outDirWithSep = fullOutDir.EndsWith(Path.DirectorySeparatorChar)
            ? fullOutDir
            : fullOutDir + Path.DirectorySeparatorChar;
        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        foreach (var (name, content) in plan.EmittedFiles)
        {
            if (string.IsNullOrWhiteSpace(name) || Path.IsPathRooted(name))
            {
                throw new InvalidOperationException($"Refusing to emit invalid or rooted filename: '{name}'.");
            }
            string normalizedRel = name.Replace('\\', '/');
            if (normalizedRel.StartsWith('/') || normalizedRel.Split('/').Any(seg => seg == ".."))
            {
                throw new InvalidOperationException($"Refusing to emit file outside output directory: '{name}'.");
            }
            string dest = Path.GetFullPath(Path.Combine(fullOutDir, normalizedRel));
            if (!dest.StartsWith(outDirWithSep, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException($"Refusing to emit file outside output directory: '{name}'.");
            }
            string? destParent = Path.GetDirectoryName(dest);
            if (!string.IsNullOrEmpty(destParent)) Directory.CreateDirectory(destParent);
            string normalized = content.Replace("\r\n", "\n");
            File.WriteAllText(dest, normalized, utf8NoBom);
        }
    }

    private static Dictionary<string, string> EmitCudaBundle(TrainingProfile p, ArchSpec spec, int totalSteps, double estVramGb)
    {
        if (IsVideoArchitecture(p.Architecture))
        {
            return EmitVideoCudaBundle(p, spec, totalSteps, estVramGb);
        }

        string baseModel = string.IsNullOrWhiteSpace(p.BaseModelId) ? spec.DefaultModelId : p.BaseModelId;
        string safeBaseBash = EscapeBashDoubleQuoted(baseModel);
        string safeTrigBash = EscapeBashDoubleQuoted(p.TriggerWord);
        string safePrec = SanitizeMixedPrecision(p.MixedPrecision);
        string safeTrigger = DatasetPrepEngine.SanitizeFolderToken(p.TriggerWord);
        string safeProject = DatasetPrepEngine.SanitizeFolderToken(p.ProjectName);
        int minBucket = Math.Max(256, p.Resolution / 2);
        int maxBucket = p.Resolution * 2;
        int warmup = Math.Min(p.WarmupSteps, Math.Max(10, totalSteps / 10));

        string toml = $"""
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            # Generated by LoRA Forge ({spec.DisplayName} / CUDA sd-scripts)
            [general]
            enable_bucket = true
            min_bucket_reso = {minBucket}
            max_bucket_reso = {maxBucket}
            bucket_reso_steps = 64
            shuffle_caption = true
            keep_tokens = 1

            [[datasets]]
            resolution = {p.Resolution}
            batch_size = {p.BatchSize}

              [[datasets.subsets]]
              image_dir = "./train/{p.Repeats}_{safeTrigger}"
              num_repeats = {p.Repeats}
            """;

        string autoCapHook = p.EmitCloudAutoCaptioner
            ? $$"""
            if [ "${AUTO_CAPTION:-0}" = "1" ]; then
              echo "[LoRA Forge] Running cloud auto-captioner before training..."
              python3 ./auto_caption.py --dir "./train/{{p.Repeats}}_{{safeTrigger}}" --manifest ./metadata.jsonl --trigger "{{safeTrigBash}}"
            fi

            """
            : string.Empty;

        string sh;
        if (p.Architecture == BaseModelArch.Flux1)
        {
            string lrStr = p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture);
            sh = $$"""
                #!/usr/bin/env bash
                # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
                # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
                set -euo pipefail

                # LoRA Forge CUDA Training Runner ({{spec.DisplayName}})
                # Effective batch: {{p.BatchSize * p.GradientAccumulation}} | Total steps: {{totalSteps}}
                MODEL_PATH="${FLUX_MODEL_PATH:-{{safeBaseBash}}}"
                AE_PATH="${FLUX_AE_PATH:-./models/ae.safetensors}"
                CLIP_L_PATH="${FLUX_CLIP_L_PATH:-./models/clip_l.safetensors}"
                T5XXL_PATH="${FLUX_T5XXL_PATH:-./models/t5xxl_fp16.safetensors}"
                OUT_DIR="./output/{{safeProject}}"
                mkdir -p "$OUT_DIR"

                {{autoCapHook}}accelerate launch --num_cpu_threads_per_process 4 \
                  sd-scripts/{{spec.SdScriptsEntrypoint}} \
                  --pretrained_model_name_or_path="$MODEL_PATH" \
                  --ae="$AE_PATH" \
                  --clip_l="$CLIP_L_PATH" \
                  --t5xxl="$T5XXL_PATH" \
                  --dataset_config="./dataset.toml" \
                  --output_dir="$OUT_DIR" \
                  --output_name="{{safeProject}}" \
                  --save_model_as="safetensors" \
                  --network_module="networks.lora_flux" \
                  --network_dim={{p.NetworkDim}} \
                  --network_alpha={{p.NetworkAlpha}} \
                  --optimizer_type="AdamW8bit" \
                  --learning_rate={{lrStr}} \
                  --lr_scheduler="cosine" \
                  --lr_warmup_steps={{warmup}} \
                  --max_train_epochs={{p.Epochs}} \
                  --gradient_accumulation_steps={{p.GradientAccumulation}} \
                  --mixed_precision="{{safePrec}}" \
                  --save_precision="bf16" \
                  --timestep_sampling="shift" \
                  --discrete_flow_shift=3.1582 \
                  --model_prediction_type="raw" \
                  --guidance_scale=1.0 \
                  --cache_latents_to_disk \
                  --cache_text_encoder_outputs \
                  --cache_text_encoder_outputs_to_disk \
                  --fp8_base \
                  --save_every_n_epochs=2 \
                  --gradient_checkpointing \
                  --sdpa

                if [ -f "./{{safeProject}}.json" ]; then
                  cp "./{{safeProject}}.json" "$OUT_DIR/{{safeProject}}.json"
                fi
                """;
        }
        else
        {
            string extraArchFlags = p.Architecture is BaseModelArch.Sdxl or BaseModelArch.PonyXl
                ? "  --no_half_vae \\\n"
                : string.Empty;
            string clipSkipArg = spec.ClipSkip > 1 ? $"  --clip_skip {spec.ClipSkip} \\\n" : string.Empty;

            sh = $"""
                #!/usr/bin/env bash
                # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
                # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
                set -euo pipefail

                # LoRA Forge CUDA Training Runner ({spec.DisplayName})
                # Effective batch: {p.BatchSize * p.GradientAccumulation} | Total steps: {totalSteps}
                MODEL_ID="{safeBaseBash}"
                OUT_DIR="./output/{safeProject}"
                mkdir -p "$OUT_DIR"

                {autoCapHook}accelerate launch --num_cpu_threads_per_process 4 \
                  sd-scripts/{spec.SdScriptsEntrypoint} \
                  --pretrained_model_name_or_path="$MODEL_ID" \
                  --dataset_config="./dataset.toml" \
                  --output_dir="$OUT_DIR" \
                  --output_name="{safeProject}" \
                  --save_model_as="safetensors" \
                  --network_module="networks.lora" \
                  --network_dim={p.NetworkDim} \
                  --network_alpha={p.NetworkAlpha} \
                  --optimizer_type="AdamW8bit" \
                  --learning_rate={p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture)} \
                  --unet_lr={p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture)} \
                  --text_encoder_lr={p.TextEncoderLearningRate.ToString("G", CultureInfo.InvariantCulture)} \
                  --lr_scheduler="cosine" \
                  --lr_warmup_steps={warmup} \
                  --max_train_epochs={p.Epochs} \
                  --gradient_accumulation_steps={p.GradientAccumulation} \
                  --mixed_precision="{safePrec}" \
                  --save_precision="fp16" \
                  --cache_latents \
                  --save_every_n_epochs=2 \
                  --gradient_checkpointing \
                {extraArchFlags}{clipSkipArg}  --sdpa

                if [ -f "./{safeProject}.json" ]; then
                  cp "./{safeProject}.json" "$OUT_DIR/{safeProject}.json"
                fi
                """;
        }

        string fluxNote = p.Architecture == BaseModelArch.Flux1
            ? "\n   Note (FLUX.1): Set FLUX_MODEL_PATH, FLUX_AE_PATH, FLUX_CLIP_L_PATH, and FLUX_T5XXL_PATH to local .safetensors weights (sd-scripts flux_train_network.py uses split component files)."
            : string.Empty;

        string readme = $"""
            LoRA Forge — CUDA Execution Guide ({spec.DisplayName})
            Project        : {safeProject}
            Trigger Token  : {p.TriggerWord}
            Total Steps    : {totalSteps:N0} ({p.Epochs} epochs @ batch {p.BatchSize} x accum {p.GradientAccumulation})
            Est. VRAM      : ~{estVramGb:0.0} GB VRAM ({spec.VramTag}, {p.MixedPrecision})

            1. Ensure kohya-ss/sd-scripts is cloned alongside this folder with torch+CUDA+bitsandbytes.{fluxNote}
            2. Place your prepared dataset folder at ./train/{p.Repeats}_{safeTrigger}
            3. Optional cloud auto-captioning (for uncaptioned sets): AUTO_CAPTION=1 bash ./train_lora.sh
               Otherwise run: bash ./train_lora.sh
            4. Copy ./output/{safeProject}/{safeProject}.safetensors and {safeProject}.json into Haven Diffusion's models/lora-models/ directory.
            """;

        return new Dictionary<string, string>
        {
            ["dataset.toml"] = toml,
            ["train_lora.sh"] = sh,
            ["README_RUN.txt"] = readme
        };
    }

    private static Dictionary<string, string> EmitCloudTpuBundle(TrainingProfile p, ArchSpec spec, int totalSteps, double estVramGb, int tpuChips)
    {
        if (IsVideoArchitecture(p.Architecture))
        {
            return EmitVideoCloudTpuBundle(p, spec, totalSteps, estVramGb, tpuChips);
        }

        string baseModel = string.IsNullOrWhiteSpace(p.BaseModelId) ? spec.DefaultModelId : p.BaseModelId;
        string safeProject = DatasetPrepEngine.SanitizeFolderToken(p.ProjectName);
        string safeGcpProj = SanitizeGcpIdentifier(p.GcpProjectId, "my-gcp-project");
        string safeGcpZone = SanitizeGcpIdentifier(p.GcpZone, "us-central1-a");
        string safeAccel = SanitizeGcpIdentifier(p.TpuAcceleratorType, "v5litepod-1");
        string safeGcsBucket = SanitizeGcsBucketUri(p.GcsBucketUri);
        string safeRemoteTrig = EscapeRemoteSingleQuoted(p.TriggerWord);
        string runtimeVersion = ResolveTpuRuntimeVersion(safeAccel);
        string spotFlag = p.UseSpotTpu ? " \\\n  --spot" : string.Empty;
        int warmup = Math.Min(p.WarmupSteps, Math.Max(10, totalSteps / 10));

        string tpuPy = p.Architecture switch
        {
            BaseModelArch.Sdxl or BaseModelArch.PonyXl => EmitSdxlTpuScript(p, spec, baseModel, safeProject, warmup),
            BaseModelArch.Flux1 => EmitFluxTpuScript(p, spec, baseModel, safeProject, warmup),
            _ => EmitSd15TpuScript(p, spec, baseModel, safeProject, warmup)
        };

        string extraUploadFiles = string.Empty;
        if (p.EmitCloudAutoCaptioner) extraUploadFiles += " ./auto_caption.py";
        if (p.EmitHavenSidecar) extraUploadFiles += $" ./{safeProject}.json";

        string remoteAutoCap = p.EmitCloudAutoCaptioner
            ? $"  if [ \"${{AUTO_CAPTION:-0}}\" = \"1\" ]; then pip install -q onnxruntime huggingface_hub && python3 auto_caption.py --dir ./train/images --manifest ./metadata.jsonl --trigger '{safeRemoteTrig}'; fi &&\n"
            : string.Empty;

        string sidecarCopy = p.EmitHavenSidecar
            ? $"  cp -f ./{safeProject}.json ./output/{safeProject}/{safeProject}.json 2>/dev/null || true &&\n"
            : string.Empty;

        string provisionSh = $"""
            #!/usr/bin/env bash
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            set -euo pipefail

            # LoRA Forge Cloud TPU Provisioner & Sync Script ({spec.DisplayName})
            PROJECT_ID="{safeGcpProj}"
            ZONE="{safeGcpZone}"
            TPU_NAME="lora-forge-{safeProject.ToLowerInvariant().Replace('_', '-')}"
            ACCEL_TYPE="{safeAccel}"
            RUNTIME_VERSION="{runtimeVersion}"
            GCS_PREFIX="{safeGcsBucket}/{safeProject}"

            echo "[1/4] Syncing prepared dataset & scripts to $GCS_PREFIX..."
            gcloud storage cp -r ./train ./metadata.jsonl ./train_lora_tpu.py{extraUploadFiles} "$GCS_PREFIX/" --project="$PROJECT_ID"

            echo "[2/4] Creating Cloud TPU VM ($ACCEL_TYPE / $RUNTIME_VERSION in $ZONE)..."
            gcloud compute tpus tpu-vm create "$TPU_NAME" \
              --project="$PROJECT_ID" \
              --zone="$ZONE" \
              --accelerator-type="$ACCEL_TYPE" \
              --version="$RUNTIME_VERSION"{spotFlag}

            echo "[3/4] Bootstrapping torch_xla + diffusers on TPU VM..."
            gcloud compute tpus tpu-vm ssh "$TPU_NAME" --project="$PROJECT_ID" --zone="$ZONE" --command="
              mkdir -p ~/lora_job && cd ~/lora_job &&
              gcloud storage cp -r '$GCS_PREFIX/*' . &&
              pip install -q diffusers peft transformers accelerate safetensors pillow torchvision sentencepiece &&
            {remoteAutoCap}  PJRT_DEVICE=TPU python3 train_lora_tpu.py &&
            {sidecarCopy}  gcloud storage cp -r ./output/* '$GCS_PREFIX/output/'
            "

            echo "[4/4] Done! Download ./output/{safeProject}/{safeProject}.safetensors + {safeProject}.json into Haven models/lora-models/."
            echo "Don't forget to delete the TPU VM when finished:"
            echo "gcloud compute tpus tpu-vm delete $TPU_NAME --project=$PROJECT_ID --zone=$ZONE --quiet"
            """;

        string readme = $"""
            LoRA Forge — Cloud TPU Execution Guide ({spec.DisplayName})
            Project        : {safeProject}
            Trigger Token  : {p.TriggerWord}
            TPU Type       : {p.TpuAcceleratorType} ({tpuChips} chip(s), {p.GcpZone}, runtime {runtimeVersion}{(p.UseSpotTpu ? ", Spot" : "")})
            Fixed Res      : {p.Resolution}x{p.Resolution} (avoids XLA bucket graph recompiles)
            Total Steps    : {totalSteps:N0} (Eff. batch {p.BatchSize * p.GradientAccumulation * tpuChips} across {tpuChips} chip(s) | Est. ~{estVramGb:0.0} GB HBM/chip)

            1. Export dataset using Flat Diffusers / TPU layout (./train/images + ./metadata.jsonl).
            2. Run: bash ./provision_tpu.sh  (or AUTO_CAPTION=1 bash ./provision_tpu.sh for uncaptioned sets)
            3. Copy {safeProject}.safetensors (Haven/sd.cpp native keys + .alpha scalars) and {safeProject}.json from GCS into Haven Diffusion's models/lora-models/ directory.
            """;

        return new Dictionary<string, string>
        {
            ["train_lora_tpu.py"] = tpuPy,
            ["provision_tpu.sh"] = provisionSh,
            ["README_RUN.txt"] = readme
        };
    }

    private static string EmitSd15TpuScript(TrainingProfile p, ArchSpec spec, string baseModel, string safeProject, int warmup)
    {
        string safeBasePy = EscapePythonDoubleQuoted(baseModel);
        string safeTrigPy = EscapePythonDoubleQuoted(p.TriggerWord);
        return $$"""
            #!/usr/bin/env python3
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            '''
            LoRA Forge — Multi-Chip Cloud TPU ({{p.TpuAcceleratorType}}) Fixed-Resolution Trainer ({{spec.DisplayName}})
            Uses diffusers + peft + torch_xla (xmp.spawn + MpDeviceLoader) in bf16 with fixed {{p.Resolution}}x{{p.Resolution}} inputs.
            Exports Haven Diffusion / stable-diffusion.cpp / ComfyUI-native .safetensors (unet.*.lora_down/up + .alpha).
            '''
            import json
            import math
            import os
            from pathlib import Path

            import torch
            import torch.nn.functional as F
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.parallel_loader as pl
            import torch_xla.distributed.xla_multiprocessing as xmp
            import torch_xla.runtime as xr
            from PIL import Image, ImageOps
            from safetensors.torch import save_file
            from torch.utils.data import DataLoader, Dataset
            from torch.utils.data.distributed import DistributedSampler
            from torchvision import transforms
            from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
            from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
            from transformers import AutoTokenizer, CLIPTextModel

            MODEL_ID = os.environ.get("BASE_MODEL", "{{safeBasePy}}")
            DATA_DIR = os.environ.get("DATA_DIR", "./train/images")
            META_JSONL = os.environ.get("META_JSONL", "./metadata.jsonl")
            OUT_DIR = Path(os.environ.get("OUT_DIR", "./output/{{safeProject}}"))
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{safeTrigPy}}"
            RESOLUTION = {{p.Resolution}}
            BATCH_SIZE = {{p.BatchSize}}
            GRAD_ACCUM = {{Math.Max(1, p.GradientAccumulation)}}
            EPOCHS = {{p.Epochs}}
            SAVE_EVERY_N_EPOCHS = int(os.environ.get("SAVE_EVERY_N_EPOCHS", "2"))
            LR = {{p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture)}}
            WARMUP_STEPS = {{warmup}}
            LORA_RANK = {{p.NetworkDim}}
            LORA_ALPHA = {{p.NetworkAlpha}}


            class FixedResJsonlDataset(Dataset):
                def __init__(self, image_root: str, jsonl_path: str, tokenizer):
                    self.root = Path(image_root)
                    self.items = [json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
                    self.tokenizer = tokenizer
                    self.tf = transforms.Compose([
                        transforms.Resize(RESOLUTION, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.CenterCrop(RESOLUTION),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5], [0.5]),
                    ])

                def __len__(self):
                    return len(self.items)

                def __getitem__(self, idx):
                    row = self.items[idx]
                    img = ImageOps.exif_transpose(Image.open(self.root / row["file_name"])).convert("RGB")
                    pix = self.tf(img)
                    tok = self.tokenizer(row["text"], truncation=True, padding="max_length", max_length=self.tokenizer.model_max_length, return_tensors="pt")
                    return pix, tok.input_ids.squeeze(0)


            {{SharedHavenLoraExportPython}}

            {{SharedDiffusionLossPython}}

            MIN_SNR_GAMMA = float(os.environ.get("MIN_SNR_GAMMA", "5.0"))
            NOISE_OFFSET = float(os.environ.get("NOISE_OFFSET", "0.035"))

            def lr_lambda(step: int, total_steps: int) -> float:
                if step < WARMUP_STEPS:
                    return float(step + 1) / float(max(1, WARMUP_STEPS))
                progress = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
                return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


            def build_metadata(global_step: int) -> dict:
                return {
                    "modelspec.title": PROJECT_NAME,
                    "modelspec.architecture": "{{spec.ModelSpecArch}}",
                    "modelspec.trigger_phrase": TRIGGER_WORD,
                    "modelspec.resolution": f"{RESOLUTION}x{RESOLUTION}",
                    "ss_output_name": PROJECT_NAME,
                    "ss_sd_model_name": MODEL_ID,
                    "ss_base_model_version": "{{spec.HavenBaseModel}}",
                    "ss_network_dim": str(LORA_RANK),
                    "ss_network_alpha": str(LORA_ALPHA),
                    "ss_steps": str(global_step),
                    "ss_optimizer": "AdamW (torch_xla)",
                }


            def train_worker(rank: int):
                device = xm.xla_device()
                world_size = xr.world_size()
                ordinal = xr.global_ordinal()

                tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
                text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
                vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
                unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", torch_dtype=torch.bfloat16)
                scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

                lora_cfg = LoraConfig(
                    r=LORA_RANK,
                    lora_alpha=LORA_ALPHA,
                    init_lora_weights="gaussian",
                    target_modules=["to_k", "to_q", "to_v", "to_out.0"],
                )
                unet = get_peft_model(unet, lora_cfg).to(device)

                ds = FixedResJsonlDataset(DATA_DIR, META_JSONL, tokenizer)
                if len(ds) == 0:
                    raise RuntimeError(f"Empty dataset in {META_JSONL}")
                sampler = DistributedSampler(ds, num_replicas=world_size, rank=ordinal, shuffle=True)
                eff_bs = min(BATCH_SIZE, max(1, len(ds) // max(1, world_size)))
                loader = DataLoader(ds, batch_size=eff_bs, sampler=sampler, drop_last=len(ds) >= eff_bs * world_size)

                total_opt_steps = max(1, math.ceil(len(loader) / GRAD_ACCUM) * EPOCHS)
                optimizer = torch.optim.AdamW(unet.parameters(), lr=LR, weight_decay=1e-2)
                lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_lambda(s, total_opt_steps))

                if xm.is_master_ordinal():
                    OUT_DIR.mkdir(parents=True, exist_ok=True)
                xm.rendezvous("init")

                global_step = 0
                last_loss = 0.0
                ema_loss = None
                optimizer.zero_grad()

                for epoch in range(EPOCHS):
                    sampler.set_epoch(epoch)
                    para_loader = pl.MpDeviceLoader(loader, device)
                    for step_idx, (pixels, input_ids) in enumerate(para_loader, 1):
                        pixels = pixels.to(dtype=torch.bfloat16)

                        with torch.no_grad():
                            latents = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
                            enc_hidden = text_encoder(input_ids)[0]

                        noise = torch.randn_like(latents)
                        if NOISE_OFFSET > 0.0:
                            noise = noise + NOISE_OFFSET * torch.randn(latents.shape[0], latents.shape[1], 1, 1, device=device, dtype=latents.dtype)
                        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
                        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

                        pred = unet(noisy_latents, timesteps, enc_hidden).sample
                        raw_loss = compute_diffusion_loss(pred, latents, noise, timesteps, scheduler, MIN_SNR_GAMMA)
                        loss = raw_loss / GRAD_ACCUM
                        loss.backward()
                        last_loss = float(raw_loss.item())
                        ema_loss = last_loss if ema_loss is None else (0.95 * ema_loss + 0.05 * last_loss)

                        if step_idx % GRAD_ACCUM == 0 or step_idx == len(loader):
                            xm.optimizer_step(optimizer)
                            lr_sched.step()
                            optimizer.zero_grad()
                            global_step += 1

                    xm.master_print(f"Epoch {epoch + 1}/{EPOCHS} chips={world_size} step={global_step} loss={last_loss:.5f} ema={ema_loss or 0.0:.5f}")
                    if SAVE_EVERY_N_EPOCHS > 0 and (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0 and (epoch + 1) < EPOCHS:
                        xm.rendezvous(f"ckpt_{epoch + 1}")
                        if xm.is_master_ordinal():
                            ckpt = OUT_DIR / f"{PROJECT_NAME}_e{epoch + 1:02d}.safetensors"
                            export_haven_lora_safetensors(unet, ckpt, "unet", LORA_ALPHA, torch.float16, build_metadata(global_step))
                            xm.master_print(f"Saved epoch checkpoint: {ckpt}")

                xm.rendezvous("final_save")
                if xm.is_master_ordinal():
                    final_path = OUT_DIR / f"{PROJECT_NAME}.safetensors"
                    export_haven_lora_safetensors(unet, final_path, "unet", LORA_ALPHA, torch.float16, build_metadata(global_step))
                    xm.master_print(f"Saved Haven-ready SafeTensors LoRA to {final_path}")


            if __name__ == "__main__":
                xmp.spawn(train_worker, args=())
            """;
    }

    private static string EmitSdxlTpuScript(TrainingProfile p, ArchSpec spec, string baseModel, string safeProject, int warmup)
    {
        int hiddenIdx = spec.ClipSkip >= 2 ? -3 : -2;
        string safeBasePy = EscapePythonDoubleQuoted(baseModel);
        string safeTrigPy = EscapePythonDoubleQuoted(p.TriggerWord);
        return $$"""
            #!/usr/bin/env python3
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            '''
            LoRA Forge — Multi-Chip Cloud TPU ({{p.TpuAcceleratorType}}) Fixed-Resolution SDXL / Pony XL Trainer ({{spec.DisplayName}})
            Handles dual CLIP text encoders (CLIP-L + OpenCLIP-G), SDXL added_cond_kwargs (text_embeds + time_ids),
            and xmp.spawn multi-chip data parallelism. Exports Haven/sd.cpp-native unet.*.lora_down/up + .alpha weights.
            '''
            import json
            import math
            import os
            from pathlib import Path

            import torch
            import torch.nn.functional as F
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.parallel_loader as pl
            import torch_xla.distributed.xla_multiprocessing as xmp
            import torch_xla.runtime as xr
            from PIL import Image, ImageOps
            from safetensors.torch import save_file
            from torch.utils.data import DataLoader, Dataset
            from torch.utils.data.distributed import DistributedSampler
            from torchvision import transforms
            from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
            from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
            from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

            MODEL_ID = os.environ.get("BASE_MODEL", "{{safeBasePy}}")
            DATA_DIR = os.environ.get("DATA_DIR", "./train/images")
            META_JSONL = os.environ.get("META_JSONL", "./metadata.jsonl")
            OUT_DIR = Path(os.environ.get("OUT_DIR", "./output/{{safeProject}}"))
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{safeTrigPy}}"
            RESOLUTION = {{p.Resolution}}
            BATCH_SIZE = {{p.BatchSize}}
            GRAD_ACCUM = {{Math.Max(1, p.GradientAccumulation)}}
            EPOCHS = {{p.Epochs}}
            SAVE_EVERY_N_EPOCHS = int(os.environ.get("SAVE_EVERY_N_EPOCHS", "2"))
            LR = {{p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture)}}
            WARMUP_STEPS = {{warmup}}
            LORA_RANK = {{p.NetworkDim}}
            LORA_ALPHA = {{p.NetworkAlpha}}
            CLIP_HIDDEN_INDEX = {{hiddenIdx}}  # -2 for SDXL standard, -3 for Pony XL clip_skip=2


            class FixedResSdxlDataset(Dataset):
                def __init__(self, image_root: str, jsonl_path: str, tok1, tok2):
                    self.root = Path(image_root)
                    self.items = [json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
                    self.tok1 = tok1
                    self.tok2 = tok2
                    self.tf = transforms.Compose([
                        transforms.Resize(RESOLUTION, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.CenterCrop(RESOLUTION),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5], [0.5]),
                    ])

                def __len__(self):
                    return len(self.items)

                def __getitem__(self, idx):
                    row = self.items[idx]
                    img = ImageOps.exif_transpose(Image.open(self.root / row["file_name"])).convert("RGB")
                    pix = self.tf(img)
                    ids1 = self.tok1(row["text"], truncation=True, padding="max_length", max_length=self.tok1.model_max_length, return_tensors="pt").input_ids.squeeze(0)
                    ids2 = self.tok2(row["text"], truncation=True, padding="max_length", max_length=self.tok2.model_max_length, return_tensors="pt").input_ids.squeeze(0)
                    return pix, ids1, ids2


            {{SharedHavenLoraExportPython}}

            {{SharedDiffusionLossPython}}

            MIN_SNR_GAMMA = float(os.environ.get("MIN_SNR_GAMMA", "5.0"))
            NOISE_OFFSET = float(os.environ.get("NOISE_OFFSET", "0.035"))

            def lr_lambda(step: int, total_steps: int) -> float:
                if step < WARMUP_STEPS:
                    return float(step + 1) / float(max(1, WARMUP_STEPS))
                progress = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
                return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


            def build_metadata(global_step: int) -> dict:
                return {
                    "modelspec.title": PROJECT_NAME,
                    "modelspec.architecture": "{{spec.ModelSpecArch}}",
                    "modelspec.trigger_phrase": TRIGGER_WORD,
                    "modelspec.resolution": f"{RESOLUTION}x{RESOLUTION}",
                    "ss_output_name": PROJECT_NAME,
                    "ss_sd_model_name": MODEL_ID,
                    "ss_base_model_version": "{{spec.HavenBaseModel}}",
                    "ss_network_dim": str(LORA_RANK),
                    "ss_network_alpha": str(LORA_ALPHA),
                    "ss_steps": str(global_step),
                    "ss_clip_skip": "{{spec.ClipSkip}}",
                    "ss_optimizer": "AdamW (torch_xla)",
                }


            def train_worker(rank: int):
                device = xm.xla_device()
                world_size = xr.world_size()
                ordinal = xr.global_ordinal()

                tok1 = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer", use_fast=False)
                tok2 = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer_2", use_fast=False)
                te1 = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
                te2 = CLIPTextModelWithProjection.from_pretrained(MODEL_ID, subfolder="text_encoder_2", torch_dtype=torch.bfloat16).to(device).eval()
                vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
                unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", torch_dtype=torch.bfloat16)
                scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

                lora_cfg = LoraConfig(
                    r=LORA_RANK,
                    lora_alpha=LORA_ALPHA,
                    init_lora_weights="gaussian",
                    target_modules=["to_k", "to_q", "to_v", "to_out.0"],
                )
                unet = get_peft_model(unet, lora_cfg).to(device)

                ds = FixedResSdxlDataset(DATA_DIR, META_JSONL, tok1, tok2)
                if len(ds) == 0:
                    raise RuntimeError(f"Empty dataset in {META_JSONL}")
                sampler = DistributedSampler(ds, num_replicas=world_size, rank=ordinal, shuffle=True)
                eff_bs = min(BATCH_SIZE, max(1, len(ds) // max(1, world_size)))
                loader = DataLoader(ds, batch_size=eff_bs, sampler=sampler, drop_last=len(ds) >= eff_bs * world_size)

                total_opt_steps = max(1, math.ceil(len(loader) / GRAD_ACCUM) * EPOCHS)
                optimizer = torch.optim.AdamW(unet.parameters(), lr=LR, weight_decay=1e-2)
                lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_lambda(s, total_opt_steps))
                base_time_ids = torch.tensor([[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]], device=device, dtype=torch.bfloat16)

                if xm.is_master_ordinal():
                    OUT_DIR.mkdir(parents=True, exist_ok=True)
                xm.rendezvous("init")

                global_step = 0
                last_loss = 0.0
                ema_loss = None
                optimizer.zero_grad()

                for epoch in range(EPOCHS):
                    sampler.set_epoch(epoch)
                    para_loader = pl.MpDeviceLoader(loader, device)
                    for step_idx, (pixels, ids1, ids2) in enumerate(para_loader, 1):
                        bsz = pixels.shape[0]
                        with torch.no_grad():
                            # Encode SDXL VAE in fp32 to prevent NaN overflow, then cast latents to bf16.
                            latents = (vae.encode(pixels.to(dtype=torch.float32)).latent_dist.sample() * vae.config.scaling_factor).to(torch.bfloat16)
                            out1 = te1(ids1, output_hidden_states=True)
                            out2 = te2(ids2, output_hidden_states=True)
                            prompt_embeds = torch.cat([out1.hidden_states[CLIP_HIDDEN_INDEX], out2.hidden_states[CLIP_HIDDEN_INDEX]], dim=-1)
                            pooled_embeds = out2.text_embeds
                            time_ids = base_time_ids.repeat(bsz, 1)

                        noise = torch.randn_like(latents)
                        if NOISE_OFFSET > 0.0:
                            noise = noise + NOISE_OFFSET * torch.randn(bsz, latents.shape[1], 1, 1, device=device, dtype=latents.dtype)
                        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

                        pred = unet(
                            noisy_latents,
                            timesteps,
                            encoder_hidden_states=prompt_embeds,
                            added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": time_ids},
                        ).sample
                        raw_loss = compute_diffusion_loss(pred, latents, noise, timesteps, scheduler, MIN_SNR_GAMMA)
                        loss = raw_loss / GRAD_ACCUM
                        loss.backward()
                        last_loss = float(raw_loss.item())
                        ema_loss = last_loss if ema_loss is None else (0.95 * ema_loss + 0.05 * last_loss)

                        if step_idx % GRAD_ACCUM == 0 or step_idx == len(loader):
                            xm.optimizer_step(optimizer)
                            lr_sched.step()
                            optimizer.zero_grad()
                            global_step += 1

                    xm.master_print(f"Epoch {epoch + 1}/{EPOCHS} chips={world_size} step={global_step} loss={last_loss:.5f} ema={ema_loss or 0.0:.5f}")
                    if SAVE_EVERY_N_EPOCHS > 0 and (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0 and (epoch + 1) < EPOCHS:
                        xm.rendezvous(f"ckpt_{epoch + 1}")
                        if xm.is_master_ordinal():
                            ckpt = OUT_DIR / f"{PROJECT_NAME}_e{epoch + 1:02d}.safetensors"
                            export_haven_lora_safetensors(unet, ckpt, "unet", LORA_ALPHA, torch.float16, build_metadata(global_step))
                            xm.master_print(f"Saved epoch checkpoint: {ckpt}")

                xm.rendezvous("final_save")
                if xm.is_master_ordinal():
                    final_path = OUT_DIR / f"{PROJECT_NAME}.safetensors"
                    export_haven_lora_safetensors(unet, final_path, "unet", LORA_ALPHA, torch.float16, build_metadata(global_step))
                    xm.master_print(f"Saved Haven-ready SDXL SafeTensors LoRA to {final_path}")


            if __name__ == "__main__":
                xmp.spawn(train_worker, args=())
            """;
    }

    private static string EmitFluxTpuScript(TrainingProfile p, ArchSpec spec, string baseModel, string safeProject, int warmup)
    {
        string safeBasePy = EscapePythonDoubleQuoted(baseModel);
        string safeTrigPy = EscapePythonDoubleQuoted(p.TriggerWord);
        return $$"""
            #!/usr/bin/env python3
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            '''
            LoRA Forge — Multi-Chip Cloud TPU ({{p.TpuAcceleratorType}}) Fixed-Resolution FLUX.1 Trainer ({{spec.DisplayName}})
            Trains a PEFT LoRA on FluxTransformer2DModel using rectified flow matching (CLIP-L + T5-XXL + Flux VAE)
            with xmp.spawn multi-chip data parallelism. Exports Haven/sd.cpp-native transformer.*.lora_down/up + .alpha weights.
            '''
            import json
            import math
            import os
            from pathlib import Path

            import torch
            import torch.nn.functional as F
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.parallel_loader as pl
            import torch_xla.distributed.xla_multiprocessing as xmp
            import torch_xla.runtime as xr
            from PIL import Image, ImageOps
            from safetensors.torch import save_file
            from torch.utils.data import DataLoader, Dataset
            from torch.utils.data.distributed import DistributedSampler
            from torchvision import transforms
            from diffusers import AutoencoderKL, FluxTransformer2DModel
            from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
            from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

            MODEL_ID = os.environ.get("BASE_MODEL", "{{safeBasePy}}")
            DATA_DIR = os.environ.get("DATA_DIR", "./train/images")
            META_JSONL = os.environ.get("META_JSONL", "./metadata.jsonl")
            OUT_DIR = Path(os.environ.get("OUT_DIR", "./output/{{safeProject}}"))
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{safeTrigPy}}"
            RESOLUTION = {{p.Resolution}}
            BATCH_SIZE = {{p.BatchSize}}
            GRAD_ACCUM = {{Math.Max(1, p.GradientAccumulation)}}
            EPOCHS = {{p.Epochs}}
            SAVE_EVERY_N_EPOCHS = int(os.environ.get("SAVE_EVERY_N_EPOCHS", "2"))
            LR = {{p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture)}}
            WARMUP_STEPS = {{warmup}}
            LORA_RANK = {{p.NetworkDim}}
            LORA_ALPHA = {{p.NetworkAlpha}}
            T5_MAX_LEN = 256


            class FixedResFluxDataset(Dataset):
                def __init__(self, image_root: str, jsonl_path: str, clip_tok, t5_tok):
                    self.root = Path(image_root)
                    self.items = [json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
                    self.clip_tok = clip_tok
                    self.t5_tok = t5_tok
                    self.tf = transforms.Compose([
                        transforms.Resize(RESOLUTION, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.CenterCrop(RESOLUTION),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5], [0.5]),
                    ])

                def __len__(self):
                    return len(self.items)

                def __getitem__(self, idx):
                    row = self.items[idx]
                    img = ImageOps.exif_transpose(Image.open(self.root / row["file_name"])).convert("RGB")
                    pix = self.tf(img)
                    c_ids = self.clip_tok(row["text"], truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.squeeze(0)
                    t_ids = self.t5_tok(row["text"], truncation=True, padding="max_length", max_length=T5_MAX_LEN, return_tensors="pt").input_ids.squeeze(0)
                    return pix, c_ids, t_ids


            {{SharedHavenLoraExportPython}}

            def pack_latents(latents: torch.Tensor) -> torch.Tensor:
                b, c, h, w = latents.shape
                latents = latents.view(b, c, h // 2, 2, w // 2, 2)
                latents = latents.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)
                return latents


            def prepare_latent_image_ids(height: int, width: int, device, dtype) -> torch.Tensor:
                ids = torch.zeros(height // 2, width // 2, 3, device=device, dtype=dtype)
                ids[..., 1] = torch.arange(height // 2, device=device, dtype=dtype)[:, None]
                ids[..., 2] = torch.arange(width // 2, device=device, dtype=dtype)[None, :]
                return ids.reshape((height // 2) * (width // 2), 3)


            def lr_lambda(step: int, total_steps: int) -> float:
                if step < WARMUP_STEPS:
                    return float(step + 1) / float(max(1, WARMUP_STEPS))
                progress = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
                return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


            def build_metadata(global_step: int) -> dict:
                return {
                    "modelspec.title": PROJECT_NAME,
                    "modelspec.architecture": "{{spec.ModelSpecArch}}",
                    "modelspec.trigger_phrase": TRIGGER_WORD,
                    "modelspec.resolution": f"{RESOLUTION}x{RESOLUTION}",
                    "ss_output_name": PROJECT_NAME,
                    "ss_sd_model_name": MODEL_ID,
                    "ss_base_model_version": "{{spec.HavenBaseModel}}",
                    "ss_network_dim": str(LORA_RANK),
                    "ss_network_alpha": str(LORA_ALPHA),
                    "ss_steps": str(global_step),
                    "ss_optimizer": "AdamW (torch_xla)",
                }


            def train_worker(rank: int):
                device = xm.xla_device()
                world_size = xr.world_size()
                ordinal = xr.global_ordinal()

                clip_tok = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
                t5_tok = T5TokenizerFast.from_pretrained(MODEL_ID, subfolder="tokenizer_2")
                clip_enc = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
                t5_enc = T5EncoderModel.from_pretrained(MODEL_ID, subfolder="text_encoder_2", torch_dtype=torch.bfloat16).to(device).eval()
                vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
                transformer = FluxTransformer2DModel.from_pretrained(MODEL_ID, subfolder="transformer", torch_dtype=torch.bfloat16)

                lora_cfg = LoraConfig(
                    r=LORA_RANK,
                    lora_alpha=LORA_ALPHA,
                    init_lora_weights="gaussian",
                    target_modules=["to_k", "to_q", "to_v", "to_out.0", "add_k_proj", "add_q_proj", "add_v_proj", "to_add_out"],
                )
                transformer = get_peft_model(transformer, lora_cfg).to(device)

                ds = FixedResFluxDataset(DATA_DIR, META_JSONL, clip_tok, t5_tok)
                if len(ds) == 0:
                    raise RuntimeError(f"Empty dataset in {META_JSONL}")
                sampler = DistributedSampler(ds, num_replicas=world_size, rank=ordinal, shuffle=True)
                eff_bs = min(BATCH_SIZE, max(1, len(ds) // max(1, world_size)))
                loader = DataLoader(ds, batch_size=eff_bs, sampler=sampler, drop_last=len(ds) >= eff_bs * world_size)

                total_opt_steps = max(1, math.ceil(len(loader) / GRAD_ACCUM) * EPOCHS)
                optimizer = torch.optim.AdamW(transformer.parameters(), lr=LR, weight_decay=1e-2)
                lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_lambda(s, total_opt_steps))

                latent_h = RESOLUTION // 8
                latent_w = RESOLUTION // 8
                img_ids = prepare_latent_image_ids(latent_h, latent_w, device, torch.bfloat16)
                txt_ids = torch.zeros(T5_MAX_LEN, 3, device=device, dtype=torch.bfloat16)
                shift_factor = getattr(vae.config, "shift_factor", 0.0) or 0.0

                if xm.is_master_ordinal():
                    OUT_DIR.mkdir(parents=True, exist_ok=True)
                xm.rendezvous("init")

                global_step = 0
                last_loss = 0.0
                optimizer.zero_grad()

                for epoch in range(EPOCHS):
                    sampler.set_epoch(epoch)
                    para_loader = pl.MpDeviceLoader(loader, device)
                    for step_idx, (pixels, c_ids, t_ids) in enumerate(para_loader, 1):
                        bsz = pixels.shape[0]
                        pixels = pixels.to(dtype=torch.bfloat16)

                        with torch.no_grad():
                            latents = (vae.encode(pixels).latent_dist.sample() - shift_factor) * vae.config.scaling_factor
                            pooled_embeds = clip_enc(c_ids).pooler_output
                            prompt_embeds = t5_enc(t_ids)[0]

                        noise = torch.randn_like(latents)
                        # Logit-normal timestep sampling in (0, 1) for rectified flow matching.
                        sigmas = torch.sigmoid(torch.randn((bsz,), device=device, dtype=torch.float32)).to(torch.bfloat16)
                        sigma_view = sigmas.view(bsz, 1, 1, 1)
                        noisy_latents = (1.0 - sigma_view) * latents + sigma_view * noise
                        packed_noisy = pack_latents(noisy_latents)
                        target = pack_latents(noise - latents)

                        guidance = torch.full((bsz,), 1.0, device=device, dtype=torch.bfloat16) if transformer.config.guidance_embeds else None
                        pred = transformer(
                            hidden_states=packed_noisy,
                            timestep=sigmas,
                            guidance=guidance,
                            pooled_projections=pooled_embeds,
                            encoder_hidden_states=prompt_embeds,
                            txt_ids=txt_ids,
                            img_ids=img_ids,
                            return_dict=False,
                        )[0]

                        loss = F.mse_loss(pred.float(), target.float(), reduction="mean") / GRAD_ACCUM
                        loss.backward()
                        last_loss = float(loss.item() * GRAD_ACCUM)

                        if step_idx % GRAD_ACCUM == 0 or step_idx == len(loader):
                            xm.optimizer_step(optimizer)
                            lr_sched.step()
                            optimizer.zero_grad()
                            global_step += 1

                    xm.master_print(f"Epoch {epoch + 1}/{EPOCHS} chips={world_size} step={global_step} loss={last_loss:.5f}")
                    if SAVE_EVERY_N_EPOCHS > 0 and (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0 and (epoch + 1) < EPOCHS:
                        xm.rendezvous(f"ckpt_{epoch + 1}")
                        if xm.is_master_ordinal():
                            ckpt = OUT_DIR / f"{PROJECT_NAME}_e{epoch + 1:02d}.safetensors"
                            export_haven_lora_safetensors(transformer, ckpt, "transformer", LORA_ALPHA, torch.bfloat16, build_metadata(global_step))
                            xm.master_print(f"Saved epoch checkpoint: {ckpt}")

                xm.rendezvous("final_save")
                if xm.is_master_ordinal():
                    final_path = OUT_DIR / f"{PROJECT_NAME}.safetensors"
                    export_haven_lora_safetensors(transformer, final_path, "transformer", LORA_ALPHA, torch.bfloat16, build_metadata(global_step))
                    xm.master_print(f"Saved Haven-ready FLUX SafeTensors LoRA to {final_path}")


            if __name__ == "__main__":
                xmp.spawn(train_worker, args=())
            """;
    }

    private static Dictionary<string, string> EmitVideoCudaBundle(TrainingProfile p, ArchSpec spec, int totalSteps, double estVramGb)
    {
        string baseModel = string.IsNullOrWhiteSpace(p.BaseModelId) ? spec.DefaultModelId : p.BaseModelId;
        string safeProject = DatasetPrepEngine.SanitizeFolderToken(p.ProjectName);
        string safeTrigBash = EscapeBashDoubleQuoted(p.TriggerWord);
        string safePrec = SanitizeMixedPrecision(p.MixedPrecision);
        int fps = Math.Clamp(p.VideoFps, 8, 60);
        int frames = Math.Clamp(p.VideoFrameCount, 17, 161);
        int height = Math.Max(256, (p.Resolution / 16) * 16);
        int width = p.Architecture == BaseModelArch.Wan21 ? 832 : (int)(Math.Round(height * 16.0 / 9.0 / 16.0) * 16);
        if (width < height) width = height;
        int warmup = Math.Min(p.WarmupSteps, Math.Max(10, totalSteps / 10));
        string lrStr = p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture);

        string toml = $"""
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            # Generated by LoRA Forge ({spec.DisplayName} / CUDA musubi-tuner)
            [general]
            resolution = [{width}, {height}]
            caption_extension = ".txt"
            batch_size = {Math.Max(1, p.BatchSize)}
            enable_bucket = true
            bucket_no_upscale = false

            [[datasets]]
            video_directory = "./videos"
            cache_directory = "./cache_latents"
            target_frames = [{frames}]
            frame_extraction = "head"
            source_fps = {fps}.0
            """;

        string autoCapHook = p.EmitCloudAutoCaptioner
            ? $$"""
            if [ "${AUTO_CAPTION:-0}" = "1" ]; then
              echo "[LoRA Forge] Running cloud video keyframe auto-captioner before caching..."
              python3 ./auto_caption_video.py --dir ./videos --manifest ./metadata.jsonl --trigger "{{safeTrigBash}}"
            fi

            """
            : string.Empty;

        string sh;
        if (p.Architecture == BaseModelArch.Ltx2)
        {
            sh = $$"""
                #!/usr/bin/env bash
                # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
                # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
                set -euo pipefail

                # LoRA Forge Video LoRA CUDA Runner ({{spec.DisplayName}} via musubi-tuner / diffusers)
                # Resolution: {{width}}x{{height}} @ {{fps}} fps ({{frames}} frames) | Total steps: {{totalSteps}}
                DIT_PATH="${LTX_DIT_PATH:-./models/ltx-2.5-diffusion-model.safetensors}"
                VAE_PATH="${LTX_VAE_PATH:-./models/ltx-2.5-video-vae-conv-bf16.safetensors}"
                LLM_PATH="${LTX_LLM_PATH:-./models/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors}"
                OUT_DIR="./output/{{safeProject}}"
                mkdir -p "$OUT_DIR" ./cache_latents

                {{autoCapHook}}echo "[1/3] Caching LTX-2 video latents..."
                python3 musubi-tuner/src/musubi_tuner/ltx_cache_latents.py \
                  --dataset_config ./dataset_video.toml \
                  --vae "$VAE_PATH"

                echo "[2/3] Caching LTX-2 text encoder outputs..."
                python3 musubi-tuner/src/musubi_tuner/ltx_cache_text_encoder_outputs.py \
                  --dataset_config ./dataset_video.toml \
                  --text_encoder "$LLM_PATH" \
                  --batch_size 8

                echo "[3/3] Training LTX-2 Video LoRA..."
                accelerate launch --num_cpu_threads_per_process 4 --mixed_precision {{safePrec}} \
                  musubi-tuner/src/musubi_tuner/{{spec.SdScriptsEntrypoint}} \
                  --dit "$DIT_PATH" \
                  --dataset_config ./dataset_video.toml \
                  --sdpa \
                  --mixed_precision {{safePrec}} \
                  --fp8_base \
                  --optimizer_type adamw8bit \
                  --learning_rate {{lrStr}} \
                  --lr_scheduler cosine \
                  --lr_warmup_steps {{warmup}} \
                  --gradient_checkpointing \
                  --gradient_accumulation_steps {{p.GradientAccumulation}} \
                  --max_train_epochs {{p.Epochs}} \
                  --save_every_n_epochs 2 \
                  --network_module networks.lora_ltx \
                  --network_dim {{p.NetworkDim}} \
                  --network_alpha {{p.NetworkAlpha}} \
                  --timestep_sampling shift \
                  --discrete_flow_shift 2.05 \
                  --output_dir "$OUT_DIR" \
                  --output_name "{{safeProject}}"

                if [ -f "./{{safeProject}}.json" ]; then
                  cp "./{{safeProject}}.json" "$OUT_DIR/{{safeProject}}.json"
                fi
                """;
        }
        else
        {
            string wanTask = p.Architecture == BaseModelArch.Wan22 ? "ti2v-5B" : "t2v-1.3B";
            string vaeDefault = p.Architecture == BaseModelArch.Wan22 ? "./models/wan_2.2_vae.safetensors" : "./models/wan_2.1_vae.safetensors";
            double flowShift = p.Architecture == BaseModelArch.Wan22 ? 5.0 : 3.0;
            sh = $$"""
                #!/usr/bin/env bash
                # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
                # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
                set -euo pipefail

                # LoRA Forge Video LoRA CUDA Runner ({{spec.DisplayName}} via musubi-tuner)
                # Task: {{wanTask}} | Resolution: {{width}}x{{height}} @ {{fps}} fps ({{frames}} frames) | Total steps: {{totalSteps}}
                WAN_TASK="${WAN_TASK:-{{wanTask}}}"
                DIT_PATH="${WAN_DIT_PATH:-./models/wan_dit_bf16.safetensors}"
                VAE_PATH="${WAN_VAE_PATH:-{{vaeDefault}}}"
                T5_PATH="${WAN_T5_PATH:-./models/umt5_xxl_fp16.safetensors}"
                OUT_DIR="./output/{{safeProject}}"
                mkdir -p "$OUT_DIR" ./cache_latents

                {{autoCapHook}}echo "[1/3] Caching Wan video VAE latents..."
                python3 musubi-tuner/src/musubi_tuner/wan_cache_latents.py \
                  --dataset_config ./dataset_video.toml \
                  --vae "$VAE_PATH"

                echo "[2/3] Caching UMT5-XXL text encoder outputs..."
                python3 musubi-tuner/src/musubi_tuner/wan_cache_text_encoder_outputs.py \
                  --dataset_config ./dataset_video.toml \
                  --t5 "$T5_PATH" \
                  --batch_size 8

                echo "[3/3] Training Wan Video LoRA..."
                accelerate launch --num_cpu_threads_per_process 4 --mixed_precision {{safePrec}} \
                  musubi-tuner/src/musubi_tuner/{{spec.SdScriptsEntrypoint}} \
                  --task "$WAN_TASK" \
                  --dit "$DIT_PATH" \
                  --dataset_config ./dataset_video.toml \
                  --sdpa \
                  --mixed_precision {{safePrec}} \
                  --fp8_base \
                  --optimizer_type adamw8bit \
                  --learning_rate {{lrStr}} \
                  --lr_scheduler cosine \
                  --lr_warmup_steps {{warmup}} \
                  --gradient_checkpointing \
                  --gradient_accumulation_steps {{p.GradientAccumulation}} \
                  --max_train_epochs {{p.Epochs}} \
                  --save_every_n_epochs 2 \
                  --network_module networks.lora_wan \
                  --network_dim {{p.NetworkDim}} \
                  --network_alpha {{p.NetworkAlpha}} \
                  --timestep_sampling shift \
                  --discrete_flow_shift {{flowShift.ToString("0.##", CultureInfo.InvariantCulture)}} \
                  --output_dir "$OUT_DIR" \
                  --output_name "{{safeProject}}"

                if [ -f "./{{safeProject}}.json" ]; then
                  cp "./{{safeProject}}.json" "$OUT_DIR/{{safeProject}}.json"
                fi
                """;
        }

        string readme = $"""
            LoRA Forge — Video LoRA CUDA Execution Guide ({spec.DisplayName})
            Project        : {safeProject}
            Trigger Token  : {p.TriggerWord}
            Base Model     : {baseModel}
            Video Bucket   : {width}x{height} @ {fps} fps, {frames} frames
            Total Steps    : {totalSteps:N0} ({p.Epochs} epochs @ batch {p.BatchSize} x accum {p.GradientAccumulation})
            Est. VRAM      : ~{estVramGb:0.0} GB VRAM ({spec.VramTag}, {p.MixedPrecision} + fp8_base)

            1. Clone kohya-ss/musubi-tuner alongside this folder with torch+CUDA+bitsandbytes+ffmpeg.
            2. Place your normalized video dataset clips + sibling .txt captions at ./videos/
               (produced by LoRA Forge Video Studio or `lora-forge video-prep`).
            3. Set weight env vars (WAN_DIT_PATH / WAN_VAE_PATH / WAN_T5_PATH or LTX_*_PATH) and run:
                 bash ./train_video_lora.sh   (or AUTO_CAPTION=1 bash ./train_video_lora.sh)
            4. Copy ./output/{safeProject}/{safeProject}.safetensors and {safeProject}.json into Haven Diffusion's models/lora-models/ directory.
            """;

        return new Dictionary<string, string>
        {
            ["dataset_video.toml"] = toml,
            ["train_video_lora.sh"] = sh,
            ["README_RUN.txt"] = readme
        };
    }

    private static Dictionary<string, string> EmitVideoCloudTpuBundle(TrainingProfile p, ArchSpec spec, int totalSteps, double estVramGb, int tpuChips)
    {
        string baseModel = string.IsNullOrWhiteSpace(p.BaseModelId) ? spec.DefaultModelId : p.BaseModelId;
        string safeProject = DatasetPrepEngine.SanitizeFolderToken(p.ProjectName);
        string safeGcpProj = SanitizeGcpIdentifier(p.GcpProjectId, "my-gcp-project");
        string safeGcpZone = SanitizeGcpIdentifier(p.GcpZone, "us-central1-a");
        string safeAccel = SanitizeGcpIdentifier(p.TpuAcceleratorType, "v5litepod-1");
        string safeGcsBucket = SanitizeGcsBucketUri(p.GcsBucketUri);
        string safeRemoteTrig = EscapeRemoteSingleQuoted(p.TriggerWord);
        string runtimeVersion = ResolveTpuRuntimeVersion(safeAccel);
        string spotFlag = p.UseSpotTpu ? " \\\n  --spot" : string.Empty;
        int warmup = Math.Min(p.WarmupSteps, Math.Max(10, totalSteps / 10));
        int fps = Math.Clamp(p.VideoFps, 8, 60);
        int frames = Math.Clamp(p.VideoFrameCount, 17, 161);
        int height = Math.Max(256, (p.Resolution / 16) * 16);
        int width = p.Architecture == BaseModelArch.Wan21 ? 832 : (int)(Math.Round(height * 16.0 / 9.0 / 16.0) * 16);
        if (width < height) width = height;

        string tpuPy = EmitVideoTpuScript(p, spec, baseModel, safeProject, warmup, width, height, fps, frames);

        string extraUploadFiles = string.Empty;
        if (p.EmitCloudAutoCaptioner) extraUploadFiles += " ./auto_caption_video.py";
        if (p.EmitHavenSidecar) extraUploadFiles += $" ./{safeProject}.json";

        string remoteAutoCap = p.EmitCloudAutoCaptioner
            ? $"  if [ \"${{AUTO_CAPTION:-0}}\" = \"1\" ]; then pip install -q onnxruntime huggingface_hub && python3 auto_caption_video.py --dir ./videos --manifest ./metadata.jsonl --trigger '{safeRemoteTrig}'; fi &&\n"
            : string.Empty;

        string sidecarCopy = p.EmitHavenSidecar
            ? $"  cp -f ./{safeProject}.json ./output/{safeProject}/{safeProject}.json 2>/dev/null || true &&\n"
            : string.Empty;

        string provisionSh = $"""
            #!/usr/bin/env bash
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            set -euo pipefail

            # LoRA Forge Video LoRA Cloud TPU Provisioner ({spec.DisplayName})
            PROJECT_ID="{safeGcpProj}"
            ZONE="{safeGcpZone}"
            TPU_NAME="lora-forge-{safeProject.ToLowerInvariant().Replace('_', '-')}"
            ACCEL_TYPE="{safeAccel}"
            RUNTIME_VERSION="{runtimeVersion}"
            GCS_PREFIX="{safeGcsBucket}/{safeProject}"

            echo "[1/4] Syncing video dataset & TPU training scripts to $GCS_PREFIX..."
            gcloud storage cp -r ./videos ./metadata.jsonl ./train_video_lora_tpu.py{extraUploadFiles} "$GCS_PREFIX/" --project="$PROJECT_ID"

            echo "[2/4] Creating Cloud TPU VM ($ACCEL_TYPE / $RUNTIME_VERSION in $ZONE)..."
            gcloud compute tpus tpu-vm create "$TPU_NAME" \
              --project="$PROJECT_ID" \
              --zone="$ZONE" \
              --accelerator-type="$ACCEL_TYPE" \
              --version="$RUNTIME_VERSION"{spotFlag}

            echo "[3/4] Bootstrapping torch_xla + diffusers + decord on TPU VM..."
            gcloud compute tpus tpu-vm ssh "$TPU_NAME" --project="$PROJECT_ID" --zone="$ZONE" --command="
              mkdir -p ~/lora_video_job && cd ~/lora_video_job &&
              gcloud storage cp -r '$GCS_PREFIX/*' . &&
              pip install -q diffusers peft transformers accelerate safetensors pillow torchvision sentencepiece decord imageio[ffmpeg] &&
            {remoteAutoCap}  PJRT_DEVICE=TPU python3 train_video_lora_tpu.py &&
            {sidecarCopy}  gcloud storage cp -r ./output/* '$GCS_PREFIX/output/'
            "

            echo "[4/4] Done! Download ./output/{safeProject}/{safeProject}.safetensors + {safeProject}.json into Haven models/lora-models/."
            echo "Delete TPU VM when finished: gcloud compute tpus tpu-vm delete $TPU_NAME --project=$PROJECT_ID --zone=$ZONE --quiet"
            """;

        string readme = $"""
            LoRA Forge — Video LoRA Cloud TPU Execution Guide ({spec.DisplayName})
            Project        : {safeProject}
            Trigger Token  : {p.TriggerWord}
            TPU Type       : {p.TpuAcceleratorType} ({tpuChips} chip(s), {p.GcpZone}, runtime {runtimeVersion}{(p.UseSpotTpu ? ", Spot" : "")})
            Fixed Video    : {width}x{height} @ {fps} fps, {frames} frames (fixed tensor shape prevents XLA graph recompiles)
            Total Steps    : {totalSteps:N0} (Eff. batch {p.BatchSize * p.GradientAccumulation * tpuChips} across {tpuChips} chip(s))

            1. Export normalized video dataset using LoRA Forge Video Studio or `lora-forge video-prep` (./videos + ./metadata.jsonl).
            2. Run: bash ./provision_tpu.sh  (or AUTO_CAPTION=1 bash ./provision_tpu.sh)
            3. Copy {safeProject}.safetensors (Haven/sd.cpp native diffusion_model.* keys + .alpha) and {safeProject}.json into Haven Diffusion.
            """;

        return new Dictionary<string, string>
        {
            ["train_video_lora_tpu.py"] = tpuPy,
            ["provision_tpu.sh"] = provisionSh,
            ["README_RUN.txt"] = readme
        };
    }

    private static string EmitVideoTpuScript(
        TrainingProfile p,
        ArchSpec spec,
        string baseModel,
        string safeProject,
        int warmup,
        int width,
        int height,
        int fps,
        int frames)
    {
        bool isLtx = p.Architecture == BaseModelArch.Ltx2;
        string modelImports = isLtx
            ? "from diffusers import AutoencoderKLLTXVideo, LTXVideoTransformer3DModel\nfrom transformers import AutoTokenizer, AutoModel"
            : "from diffusers import AutoencoderKLWan, WanTransformer3DModel\nfrom transformers import AutoTokenizer, UMT5EncoderModel";
        string loadBlock = isLtx
            ? """
                tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
                text_encoder = AutoModel.from_pretrained(MODEL_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
                vae = AutoencoderKLLTXVideo.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
                transformer = LTXVideoTransformer3DModel.from_pretrained(MODEL_ID, subfolder="transformer", torch_dtype=torch.bfloat16)
                target_modules = ["to_q", "to_k", "to_v", "to_out.0"]
            """
            : """
                tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
                text_encoder = UMT5EncoderModel.from_pretrained(MODEL_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
                vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
                transformer = WanTransformer3DModel.from_pretrained(MODEL_ID, subfolder="transformer", torch_dtype=torch.bfloat16)
                target_modules = ["to_q", "to_k", "to_v", "to_out.0", "add_k_proj", "add_v_proj"]
            """;

        string safeBasePy = EscapePythonDoubleQuoted(baseModel);
        string safeTrigPy = EscapePythonDoubleQuoted(p.TriggerWord);
        return $$"""
            #!/usr/bin/env python3
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            '''
            LoRA Forge — Multi-Chip Cloud TPU ({{p.TpuAcceleratorType}}) Fixed-Shape Video LoRA Trainer ({{spec.DisplayName}})
            Uses diffusers + peft + torch_xla (xmp.spawn + MpDeviceLoader) in bf16 with fixed {{width}}x{{height}}x{{frames}} clips.
            Exports Haven Diffusion / stable-diffusion.cpp-native .safetensors (diffusion_model.*.lora_down/up + .alpha).
            '''
            import json
            import math
            import os
            from pathlib import Path

            import numpy as np
            import torch
            import torch.nn.functional as F
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.parallel_loader as pl
            import torch_xla.distributed.xla_multiprocessing as xmp
            import torch_xla.runtime as xr
            from decord import VideoReader, cpu
            from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
            from safetensors.torch import save_file
            from torch.utils.data import DataLoader, Dataset
            from torch.utils.data.distributed import DistributedSampler
            {{modelImports}}

            MODEL_ID = os.environ.get("BASE_MODEL_ID", "{{safeBasePy}}")
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{safeTrigPy}}"
            DATA_ROOT = Path("./")
            META_JSONL = Path("./metadata.jsonl")
            OUT_DIR = Path(f"./output/{PROJECT_NAME}")
            WIDTH = {{width}}
            HEIGHT = {{height}}
            NUM_FRAMES = {{frames}}
            TARGET_FPS = {{fps}}
            BATCH_SIZE = {{Math.Max(1, p.BatchSize)}}
            GRAD_ACCUM = {{Math.Max(1, p.GradientAccumulation)}}
            EPOCHS = {{p.Epochs}}
            LR = {{p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture)}}
            WARMUP_STEPS = {{warmup}}
            LORA_RANK = {{p.NetworkDim}}
            LORA_ALPHA = {{p.NetworkAlpha}}
            SAVE_EVERY_N_EPOCHS = 2
            MAX_TEXT_LEN = 256

            {{SharedHavenLoraExportPython}}


            class FixedVideoDataset(Dataset):
                def __init__(self, root: Path, meta_file: Path, tokenizer):
                    self.root = root
                    self.tokenizer = tokenizer
                    self.items = []
                    for line in meta_file.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        vid = root / row["file_name"]
                        if vid.exists():
                            self.items.append((vid, row.get("text", TRIGGER_WORD)))

                def __len__(self):
                    return len(self.items)

                def __getitem__(self, idx):
                    vid_path, caption = self.items[idx]
                    vr = VideoReader(str(vid_path), ctx=cpu(0), width=WIDTH, height=HEIGHT)
                    total = len(vr)
                    indices = np.linspace(0, max(0, total - 1), NUM_FRAMES, dtype=np.int64)
                    frames = vr.get_batch(indices).asnumpy()  # (F, H, W, 3) uint8
                    tensor = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 127.5 - 1.0  # (3, F, H, W)
                    toks = self.tokenizer(
                        caption,
                        truncation=True,
                        padding="max_length",
                        max_length=MAX_TEXT_LEN,
                        return_tensors="pt",
                    )
                    return tensor, toks.input_ids[0], toks.attention_mask[0]


            def lr_lambda(step: int, total_steps: int) -> float:
                if step < WARMUP_STEPS:
                    return float(step + 1) / float(max(1, WARMUP_STEPS))
                progress = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
                return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


            def build_metadata(global_step: int) -> dict:
                return {
                    "modelspec.title": PROJECT_NAME,
                    "modelspec.architecture": "{{spec.ModelSpecArch}}",
                    "modelspec.trigger_phrase": TRIGGER_WORD,
                    "modelspec.resolution": f"{WIDTH}x{HEIGHT}x{NUM_FRAMES}@{TARGET_FPS}fps",
                    "ss_output_name": PROJECT_NAME,
                    "ss_sd_model_name": MODEL_ID,
                    "ss_base_model_version": "{{spec.HavenBaseModel}}",
                    "ss_network_dim": str(LORA_RANK),
                    "ss_network_alpha": str(LORA_ALPHA),
                    "ss_steps": str(global_step),
                    "ss_optimizer": "AdamW (torch_xla)",
                }


            def train_worker(rank: int):
                device = xm.xla_device()
                world_size = xr.world_size()
                ordinal = xr.global_ordinal()

            {{loadBlock}}
                lora_cfg = LoraConfig(
                    r=LORA_RANK,
                    lora_alpha=LORA_ALPHA,
                    init_lora_weights="gaussian",
                    target_modules=target_modules,
                )
                transformer = get_peft_model(transformer, lora_cfg).to(device)

                ds = FixedVideoDataset(DATA_ROOT, META_JSONL, tokenizer)
                if len(ds) == 0:
                    raise RuntimeError(f"Empty video dataset in {META_JSONL}")
                sampler = DistributedSampler(ds, num_replicas=world_size, rank=ordinal, shuffle=True)
                eff_bs = min(BATCH_SIZE, max(1, len(ds) // max(1, world_size)))
                loader = DataLoader(ds, batch_size=eff_bs, sampler=sampler, drop_last=len(ds) >= eff_bs * world_size)

                total_opt_steps = max(1, math.ceil(len(loader) / GRAD_ACCUM) * EPOCHS)
                optimizer = torch.optim.AdamW(transformer.parameters(), lr=LR, weight_decay=1e-2)
                lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_lambda(s, total_opt_steps))

                if xm.is_master_ordinal():
                    OUT_DIR.mkdir(parents=True, exist_ok=True)
                xm.rendezvous("init")

                global_step = 0
                last_loss = 0.0
                optimizer.zero_grad()

                for epoch in range(EPOCHS):
                    sampler.set_epoch(epoch)
                    para_loader = pl.MpDeviceLoader(loader, device)
                    for step_idx, (videos, input_ids, attn_mask) in enumerate(para_loader, 1):
                        bsz = videos.shape[0]
                        videos = videos.to(dtype=torch.bfloat16)

                        with torch.no_grad():
                            latents = vae.encode(videos).latent_dist.sample()
                            prompt_embeds = text_encoder(input_ids=input_ids, attention_mask=attn_mask)[0]

                        noise = torch.randn_like(latents)
                        sigmas = torch.sigmoid(torch.randn((bsz,), device=device, dtype=torch.float32)).to(torch.bfloat16)
                        sigma_view = sigmas.view(bsz, *([1] * (latents.ndim - 1)))
                        noisy = (1.0 - sigma_view) * latents + sigma_view * noise
                        target = noise - latents
                        timesteps = (sigmas.float() * 1000.0).to(torch.bfloat16)

                        pred = transformer(
                            hidden_states=noisy,
                            timestep=timesteps,
                            encoder_hidden_states=prompt_embeds,
                            return_dict=False,
                        )[0]

                        loss = F.mse_loss(pred.float(), target.float(), reduction="mean") / GRAD_ACCUM
                        loss.backward()
                        last_loss = float(loss.item() * GRAD_ACCUM)

                        if step_idx % GRAD_ACCUM == 0 or step_idx == len(loader):
                            xm.optimizer_step(optimizer)
                            lr_sched.step()
                            optimizer.zero_grad()
                            global_step += 1

                    xm.master_print(f"Epoch {epoch + 1}/{EPOCHS} chips={world_size} step={global_step} loss={last_loss:.5f}")
                    if SAVE_EVERY_N_EPOCHS > 0 and (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0 and (epoch + 1) < EPOCHS:
                        xm.rendezvous(f"ckpt_{epoch + 1}")
                        if xm.is_master_ordinal():
                            ckpt = OUT_DIR / f"{PROJECT_NAME}_e{epoch + 1:02d}.safetensors"
                            export_haven_lora_safetensors(transformer, ckpt, "diffusion_model", LORA_ALPHA, torch.bfloat16, build_metadata(global_step))
                            xm.master_print(f"Saved epoch checkpoint: {ckpt}")

                xm.rendezvous("final_save")
                if xm.is_master_ordinal():
                    final_path = OUT_DIR / f"{PROJECT_NAME}.safetensors"
                    export_haven_lora_safetensors(transformer, final_path, "diffusion_model", LORA_ALPHA, torch.bfloat16, build_metadata(global_step))
                    xm.master_print(f"Saved Haven-ready Video SafeTensors LoRA to {final_path}")


            if __name__ == "__main__":
                xmp.spawn(train_worker, args=())
            """;
    }

    private static Dictionary<string, string> EmitLocalCpuBundle(TrainingProfile p, ArchSpec spec, int totalSteps, double estRamGb)
    {
        string baseModel = string.IsNullOrWhiteSpace(p.BaseModelId) ? spec.DefaultModelId : p.BaseModelId;
        string safeProject = DatasetPrepEngine.SanitizeFolderToken(p.ProjectName);
        int warmup = Math.Min(p.WarmupSteps, Math.Max(10, totalSteps / 10));
        bool isVideo = IsVideoArchitecture(p.Architecture);
        string scriptName = isVideo ? "train_video_lora_cpu.py" : "train_lora_cpu.py";

        string pyScript = isVideo
            ? EmitLocalCpuVideoScript(p, spec, baseModel, safeProject, warmup)
            : EmitLocalCpuImageScript(p, spec, baseModel, safeProject, warmup);

        int defaultSaveEvery = isVideo ? 50 : 250;
        string extraVideoPkgs = isVideo ? " imageio[ffmpeg] av" : "";
        string runPs1 = $$"""
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            # LoRA Forge — Unified Local Training Runner ({{spec.DisplayName}})
            # Runs on bare CPU (zero GPU required) AND auto-accelerates on CUDA / XPU / MPS if present.
            # Uses isolated private venv under %LOCALAPPDATA%\LoraForge\train-cpu-venv.
            param(
              [string]$DataDir = "./train",
              [int]$MaxSteps = 0,
              [int]$SaveEverySteps = {{defaultSaveEvery}},
              [string]$Resume = "auto",
              [string]$Device = "auto",
              [switch]$Bucketing,
              [int]$CacheBatchSize = 0,
              [int]$Threads = 0,
              [string]$SamplePrompt = "",
              [int]$SampleSteps = 12,
              [int]$SampleSeed = 42
            )
            $ErrorActionPreference = "Stop"
            $VenvDir = Join-Path $env:LOCALAPPDATA "LoraForge\train-cpu-venv"
            $Py = Join-Path $VenvDir "Scripts\python.exe"
            $Pip = Join-Path $VenvDir "Scripts\pip.exe"

            if (-not (Test-Path $Py)) {
              Write-Host "[LoRA Forge CPU] Creating isolated PyTorch CPU venv at $VenvDir..."
              python -m venv $VenvDir
            }
            & $Py -c "import torch, diffusers, peft, transformers, safetensors, PIL" 2>$null
            if ($LASTEXITCODE -ne 0) {
              Write-Host "[LoRA Forge CPU] Installing PyTorch CPU + diffusers/peft into isolated venv..."
              & $Pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
              & $Pip install --disable-pip-version-check diffusers peft transformers accelerate safetensors pillow sentencepiece{{extraVideoPkgs}}
            }

            $argsList = @("./{{scriptName}}", "--data-dir", $DataDir, "--save-every-steps", "$SaveEverySteps", "--resume", $Resume, "--device", $Device)
            if ($MaxSteps -gt 0) { $argsList += @("--max-steps", "$MaxSteps") }
            if ($Bucketing) { $argsList += @("--bucketing") }
            if ($CacheBatchSize -gt 0) { $argsList += @("--cache-batch-size", "$CacheBatchSize") }
            if ($Threads -gt 0) { $argsList += @("--threads", "$Threads") }
            if (-not [string]::IsNullOrWhiteSpace($SamplePrompt)) { $argsList += @("--sample-prompt", $SamplePrompt, "--sample-steps", "$SampleSteps", "--sample-seed", "$SampleSeed") }
            & $Py @argsList
            """;

        string runSh = $$"""
            #!/usr/bin/env bash
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            set -euo pipefail

            # LoRA Forge — Local CPU Baseline Training Runner ({{spec.DisplayName}})
            DATA_DIR="${1:-./train}"
            shift || true
            VENV_DIR="${HOME}/.local/share/lora-forge/train-cpu-venv"
            PY="$VENV_DIR/bin/python"
            PIP="$VENV_DIR/bin/pip"

            if [ ! -x "$PY" ]; then
              echo "[LoRA Forge CPU] Creating isolated PyTorch CPU venv at $VENV_DIR..."
              python3 -m venv "$VENV_DIR"
            fi
            if ! "$PY" -c "import torch, diffusers, peft, transformers, safetensors, PIL" >/dev/null 2>&1; then
              "$PIP" install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
              "$PIP" install --disable-pip-version-check diffusers peft transformers accelerate safetensors pillow sentencepiece{{extraVideoPkgs}}
            fi

            "$PY" "./{{scriptName}}" --data-dir "$DATA_DIR" --save-every-steps {{defaultSaveEvery}} --resume auto "$@"
            """;

        string readme = $"""
            LoRA Forge — Local CPU Baseline Training Guide ({spec.DisplayName})
            Project        : {safeProject}
            Trigger Token  : {p.TriggerWord}
            Base Model     : {baseModel} (accepts Hugging Face repo ID OR local .safetensors checkpoint path)
            Target Res     : {(isVideo ? $"{p.Resolution}p @ {p.VideoFps}fps ({p.VideoFrameCount} frames)" : $"{p.Resolution}x{p.Resolution}")}
            Total Steps    : {totalSteps:N0} ({p.Epochs} epochs @ batch {p.BatchSize} x accum {p.GradientAccumulation})
            Est. Sys RAM   : ~{Math.Max(8.0, estRamGb):0.0} GB RAM (two-phase pre-cache frees VAE & text encoders before UNet/DiT training)

            Why this works cleanly on CPU-only boxes:
            - Phase 1 pre-caches ALL VAE latents + text embeddings to ./cache_cpu/ once (batched + channels_last + atomic .pt writes), skips exact duplicates from .loraforge-index.json, then unloads VAE & CLIP/T5 from RAM.
            - Phase 2 auto-selects native AVX2 fp32 vs hardware AVX512-BF16/AMX, uses channels_last Conv2D UNets, and tunes thread count to physical CPU cores.
            - Saves Haven-ready step checkpoints every {defaultSaveEvery} steps + resumable optimizer state (*_resume_state.pt) and cleanly saves an interrupted checkpoint on Stop / Ctrl+C.
            - Exports the exact same Haven Diffusion / stable-diffusion.cpp-native .safetensors + .json sidecar as GPU/TPU runs.

            Quick Start (Windows PowerShell):
              .\run_cpu.ps1 -DataDir "D:\path\to\captioned_dataset" -MaxSteps 10                 # fast 10-step baseline verification
              .\run_cpu.ps1 -DataDir "D:\path\to\captioned_dataset" -MaxSteps 1000 -SaveEverySteps 250  # production CPU run with auto-resume
            """;

        return new Dictionary<string, string>
        {
            [scriptName] = pyScript,
            ["run_cpu.ps1"] = runPs1,
            ["run_cpu.sh"] = runSh,
            ["README_RUN.txt"] = readme
        };
    }

    private static string EmitLocalCpuImageScript(TrainingProfile p, ArchSpec spec, string baseModel, string safeProject, int warmup)
    {
        string archKind = p.Architecture switch
        {
            BaseModelArch.Sdxl => "sdxl",
            BaseModelArch.PonyXl => "ponyxl",
            BaseModelArch.Flux1 => "flux1",
            _ => "sd15"
        };
        string rootPrefix = p.Architecture == BaseModelArch.Flux1 ? "transformer" : "unet";
        string safeBase = EscapePythonDoubleQuoted(baseModel);
        string safeTrig = EscapePythonDoubleQuoted(p.TriggerWord);

        return $$"""
            #!/usr/bin/env python3
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            '''
            LoRA Forge — Local CPU Baseline LoRA Trainer ({{spec.DisplayName}})
            Zero GPU / TPU / NPU required. Uses two-phase latent + text-embedding disk pre-caching so
            VAE and text encoders are completely freed from RAM before UNet/DiT LoRA optimization begins.
            Exports Haven Diffusion / stable-diffusion.cpp-native .safetensors ({{rootPrefix}}.*.lora_down/up + .alpha).
            '''
            import argparse
            import ctypes
            import gc
            import hashlib
            import json
            import math
            import os
            import random
            import shutil
            import signal
            import sys
            import time
            from collections import defaultdict
            from pathlib import Path

            import numpy as np
            import torch
            import torch.nn.functional as F
            from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
            from PIL import Image, ImageOps
            from safetensors.torch import load_file, save_file

            IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
            ARCH_KIND = "{{archKind}}"
            ROOT_PREFIX = "{{rootPrefix}}"
            DEFAULT_MODEL_ID = "{{safeBase}}"
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{safeTrig}}"
            RESOLUTION = {{p.Resolution}}
            BATCH_SIZE = {{Math.Max(1, p.BatchSize)}}
            GRAD_ACCUM = {{Math.Max(1, p.GradientAccumulation)}}
            EPOCHS = {{Math.Max(1, p.Epochs)}}
            LR = {{p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture)}}
            WARMUP_STEPS = {{warmup}}
            LORA_RANK = {{p.NetworkDim}}
            LORA_ALPHA = {{p.NetworkAlpha}}
            SAVE_EVERY_N_EPOCHS = 2
            DEFAULT_SAVE_EVERY_STEPS = 250
            DEFAULT_MIN_SNR_GAMMA = 5.0
            DEFAULT_NOISE_OFFSET = 0.035
            DEFAULT_CAPTION_DROPOUT = 0.10
            CLIP_HIDDEN_INDEX = {{(p.Architecture == BaseModelArch.PonyXl ? -3 : -2)}}
            STOP_REQUESTED = False

            {{SharedHavenLoraExportPython}}

            {{SharedDiffusionLossPython}}


            def fmt_eta(seconds: float) -> str:
                s = max(0, int(round(seconds)))
                h, rem = divmod(s, 3600)
                m, sec = divmod(rem, 60)
                if h > 0:
                    return f"{h:02d}:{m:02d}:{sec:02d}"
                return f"{m:02d}:{sec:02d}"


            def _handle_stop_signal(_signum, _frame):
                global STOP_REQUESTED
                if not STOP_REQUESTED:
                    print("[CPU-TRAIN] Signal received — finishing current unit and saving checkpoint...", flush=True)
                STOP_REQUESTED = True


            def install_stop_handlers() -> None:
                for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                    sig = getattr(signal, sig_name, None)
                    if sig is not None:
                        try:
                            signal.signal(sig, _handle_stop_signal)
                        except Exception:
                            pass


            def should_stop(stop_file: Path | None) -> bool:
                if STOP_REQUESTED:
                    return True
                return stop_file is not None and stop_file.exists()


            def atomic_torch_save(obj, dest: Path) -> None:
                tmp = dest.with_name(dest.name + ".tmp")
                torch.save(obj, tmp)
                os.replace(tmp, dest)


            def resolve_aspect_bucket(img_w: int, img_h: int, target_res: int, enable_bucketing: bool) -> tuple[int, int]:
                if not enable_bucketing or img_w <= 0 or img_h <= 0:
                    return target_res, target_res
                ar = max(0.5, min(2.0, float(img_w) / float(img_h)))
                area = float(target_res * target_res)
                bw = max(256, int(round(math.sqrt(area * ar) / 64.0)) * 64)
                bh = max(256, int(round(math.sqrt(area / ar) / 64.0)) * 64)
                return bw, bh


            def resolve_compute_device(requested_device: str) -> torch.device:
                req = (requested_device or "auto").strip().lower()
                if req == "auto":
                    if torch.cuda.is_available():
                        return torch.device("cuda")
                    if hasattr(torch, "xpu") and torch.xpu.is_available():
                        return torch.device("xpu")
                    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                        return torch.device("mps")
                    return torch.device("cpu")
                if req == "cuda" and not torch.cuda.is_available():
                    print("[CPU-TRAIN] WARN: --device cuda requested but CUDA unavailable; falling back to CPU.", flush=True)
                    return torch.device("cpu")
                return torch.device(req)


            def detect_system_ram_gb() -> tuple[float, float]:
                try:
                    if os.name == "nt":
                        class MEMORYSTATUSEX(ctypes.Structure):
                            _fields_ = [
                                ("dwLength", ctypes.c_ulong),
                                ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong),
                                ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong),
                                ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong),
                                ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                            ]
                        st = MEMORYSTATUSEX()
                        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                            total_gb = st.ullTotalPhys / (1024.0 ** 3)
                            avail_phys = st.ullAvailPhys / (1024.0 ** 3)
                            avail_commit = st.ullAvailPageFile / (1024.0 ** 3)
                            return total_gb, min(avail_phys, avail_commit)
                    elif Path("/proc/meminfo").exists():
                        total_gb, avail_gb = 16.0, 12.0
                        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                            if line.startswith("MemTotal:"):
                                total_gb = int(line.split()[1]) / (1024.0 ** 2)
                            elif line.startswith("MemAvailable:"):
                                avail_gb = int(line.split()[1]) / (1024.0 ** 2)
                        return total_gb, avail_gb
                except Exception:
                    pass
                return 16.0, 12.0


            def detect_hw_bf16() -> tuple[bool, str]:
                cap = "UNKNOWN"
                try:
                    cap = str(torch.backends.cpu.get_cpu_capability())
                except Exception:
                    pass
                up = cap.upper()
                has_hw = ("BF16" in up) or ("AMX" in up)
                try:
                    if hasattr(torch.cpu, "_is_amx_tile_supported") and torch.cpu._is_amx_tile_supported():
                        has_hw = True
                except Exception:
                    pass
                return has_hw, cap


            def resolve_cpu_precision(mode: str, has_hw_bf16: bool) -> bool:
                m = (mode or "auto").lower()
                if m == "bf16":
                    return True
                if m == "fp32":
                    return False
                # Avoid slow software BF16 emulation on pre-AVX512-BF16 / AVX2 CPUs (e.g. Coffee Lake Xeon).
                return has_hw_bf16


            def resolve_grad_checkpoint(mode: str, avail_ram_gb: float) -> bool:
                m = (mode or "auto").lower()
                if m == "on":
                    return True
                if m == "off":
                    return False
                if ARCH_KIND == "sd15":
                    return avail_ram_gb < 10.0
                if ARCH_KIND in ("sdxl", "ponyxl"):
                    return avail_ram_gb < 28.0
                return True


            def resolve_cache_batch_size(requested: int, avail_ram_gb: float, device_type: str = "cpu") -> int:
                if requested > 0:
                    return max(1, requested)
                # On CPU, batch=1 is BOTH faster (fits tighter in L2/L3 cache vs 512MB batch=4 spikes)
                # AND uses 4x less commit memory (~134MB peak vs 536MB+ OOM risk on busy servers).
                if device_type == "cpu":
                    return 1
                if ARCH_KIND == "sd15":
                    return 4 if avail_ram_gb >= 12.0 else 2
                if ARCH_KIND in ("sdxl", "ponyxl"):
                    return 2 if avail_ram_gb >= 16.0 else 1
                return 1


            def configure_runtime(requested_device: str, requested_threads: int, precision_mode: str, grad_ckpt_mode: str):
                device = resolve_compute_device(requested_device)
                logical = os.cpu_count() or 4
                physical_est = max(1, logical // 2) if logical >= 4 else logical
                threads = requested_threads if requested_threads > 0 else physical_est
                torch.set_num_threads(threads)
                try:
                    torch.set_num_interop_threads(max(1, min(2, threads // 2)))
                except RuntimeError:
                    pass
                total_ram_gb, avail_ram_gb = detect_system_ram_gb()
                hw_bf16, isa = detect_hw_bf16()
                if device.type == "cpu":
                    use_amp = resolve_cpu_precision(precision_mode, hw_bf16)
                    amp_dtype = torch.bfloat16 if use_amp else torch.float32
                    use_ckpt = resolve_grad_checkpoint(grad_ckpt_mode, avail_ram_gb)
                    dev_desc = f"cpu | ISA={isa} (hw_bf16={hw_bf16})"
                elif device.type == "cuda":
                    cuda_bf16 = torch.cuda.is_bf16_supported()
                    if precision_mode == "fp32":
                        use_amp, amp_dtype = False, torch.float32
                    elif precision_mode == "bf16" or (precision_mode == "auto" and cuda_bf16):
                        use_amp, amp_dtype = True, torch.bfloat16
                    else:
                        use_amp, amp_dtype = True, torch.float16
                    use_ckpt = (grad_ckpt_mode != "off")
                    dev_desc = f"cuda:{torch.cuda.get_device_name(0)}"
                else:
                    use_amp = precision_mode != "fp32"
                    amp_dtype = torch.bfloat16 if use_amp else torch.float32
                    use_ckpt = (grad_ckpt_mode != "off")
                    dev_desc = device.type

                prec_lbl = "fp32" if not use_amp else ("bf16" if amp_dtype == torch.bfloat16 else "fp16")
                print(
                    f"[CPU-TRAIN] PyTorch {torch.__version__} | arch={ARCH_KIND} | device={dev_desc} | "
                    f"compute={prec_lbl} | grad_ckpt={'on' if use_ckpt else 'off'} | "
                    f"RAM={avail_ram_gb:.1f}/{total_ram_gb:.1f}GB avail | threads={threads}/{logical}",
                    flush=True,
                )
                return device, use_amp, amp_dtype, use_ckpt, avail_ram_gb


            def load_index_duplicate_set(data_dir: Path) -> set[str]:
                dupes: set[str] = set()
                for cand in (data_dir / ".loraforge-index.json", data_dir.parent / ".loraforge-index.json"):
                    if not cand.exists():
                        continue
                    try:
                        doc = json.loads(cand.read_text(encoding="utf-8"))
                        groups = doc.get("DuplicateGroups") or doc.get("duplicateGroups") or []
                        root = cand.parent.resolve()
                        for grp in groups:
                            mtype = str(grp.get("MatchType") or grp.get("matchType") or "")
                            if mtype.lower() != "exactsha256":
                                continue
                            for rel in (grp.get("Duplicates") or grp.get("duplicates") or []):
                                norm = str(rel).replace("\\", "/").strip("/")
                                if norm:
                                    dupes.add(norm.lower())
                                    try:
                                        dupes.add(str((root / norm).resolve()).lower())
                                    except Exception:
                                        pass
                        if dupes:
                            break
                    except Exception:
                        pass
                return dupes


            def discover_samples(data_dir: Path, max_samples: int, include_dupes: bool = False, seed: int = 42) -> tuple[list[tuple[Path, str]], int]:
                dupe_set = set() if include_dupes else load_index_duplicate_set(data_dir)
                skipped_dupes = 0
                root_resolved = data_dir.resolve()

                def is_dup(p: Path) -> bool:
                    if not dupe_set:
                        return False
                    try:
                        rel = str(p.resolve().relative_to(root_resolved)).replace("\\", "/").lower()
                        if rel in dupe_set:
                            return True
                    except Exception:
                        pass
                    try:
                        if str(p.resolve()).lower() in dupe_set:
                            return True
                    except Exception:
                        pass
                    return False

                def is_within(child: Path, parent: Path) -> bool:
                    try:
                        child.resolve().relative_to(parent.resolve())
                        return True
                    except ValueError:
                        return False

                items: list[tuple[Path, str]] = []
                meta_candidates = [data_dir / "metadata.jsonl", data_dir.parent / "metadata.jsonl"]
                for mf in meta_candidates:
                    if mf.exists():
                        base = mf.parent
                        for line in mf.read_text(encoding="utf-8").splitlines():
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            fn = str(row.get("file_name", "")).strip()
                            if not fn or Path(fn).is_absolute():
                                continue
                            cand = base / fn
                            if not cand.exists():
                                cand = data_dir / fn
                            if not (is_within(cand, base) or is_within(cand, data_dir)):
                                continue
                            if cand.exists() and cand.suffix.lower() in IMAGE_EXTS:
                                if is_dup(cand):
                                    skipped_dupes += 1
                                    continue
                                items.append((cand, (row.get("text") or TRIGGER_WORD).strip()))
                        if items or skipped_dupes > 0:
                            break

                if not items and skipped_dupes == 0:
                    for p in sorted(data_dir.rglob("*")):
                        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                            continue
                        if is_dup(p):
                            skipped_dupes += 1
                            continue
                        txt = p.with_suffix(".txt")
                        cap = txt.read_text(encoding="utf-8").strip() if txt.exists() else TRIGGER_WORD
                        items.append((p, cap or TRIGGER_WORD))

                if max_samples > 0 and len(items) > max_samples:
                    rng = random.Random(seed)
                    rng.shuffle(items)
                    items = items[:max_samples]
                return items, skipped_dupes


            def load_pixel_tensor(img_path: Path, width: int, height: int | None = None) -> torch.Tensor:
                th = width if height is None else height
                with Image.open(img_path) as raw:
                    img = ImageOps.exif_transpose(raw).convert("RGB")
                    img = ImageOps.fit(img, (width, th), method=Image.BICUBIC)
                    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
                    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


            def pack_flux_latents(latents: torch.Tensor) -> torch.Tensor:
                b, c, h, w = latents.shape
                latents = latents.view(b, c, h // 2, 2, w // 2, 2)
                return latents.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)


            def prepare_flux_img_ids(height: int, width: int, device, dtype) -> torch.Tensor:
                ids = torch.zeros(height // 2, width // 2, 3, device=device, dtype=dtype)
                ids[..., 1] = torch.arange(height // 2, device=device, dtype=dtype)[:, None]
                ids[..., 2] = torch.arange(width // 2, device=device, dtype=dtype)[None, :]
                return ids.reshape((height // 2) * (width // 2), 3)


            def build_epoch_batches(cached_entries: list[tuple[Path, tuple[int, int]]], batch_size: int, seed: int) -> list[list[int]]:
                by_bucket: dict[tuple[int, int], list[int]] = defaultdict(list)
                for idx, (_, bkt) in enumerate(cached_entries):
                    by_bucket[bkt].append(idx)
                rng = random.Random(seed)
                batches: list[list[int]] = []
                for bkt in sorted(by_bucket.keys()):
                    idxs = by_bucket[bkt]
                    rng.shuffle(idxs)
                    for i in range(0, len(idxs), batch_size):
                        batches.append(idxs[i:i + batch_size])
                rng.shuffle(batches)
                return batches


            def build_metadata(model_id: str, global_step: int) -> dict:
                return {
                    "modelspec.title": PROJECT_NAME,
                    "modelspec.architecture": "{{spec.ModelSpecArch}}",
                    "modelspec.trigger_phrase": TRIGGER_WORD,
                    "modelspec.resolution": f"{RESOLUTION}x{RESOLUTION}",
                    "ss_output_name": PROJECT_NAME,
                    "ss_sd_model_name": model_id,
                    "ss_base_model_version": "{{spec.HavenBaseModel}}",
                    "ss_network_dim": str(LORA_RANK),
                    "ss_network_alpha": str(LORA_ALPHA),
                    "ss_steps": str(global_step),
                    "ss_optimizer": "AdamW (Local CPU)",
                }


            def copy_haven_sidecar(out_dir: Path, stem_name: str) -> None:
                local_sidecar = Path(f"./{PROJECT_NAME}.json")
                if local_sidecar.exists():
                    shutil.copy2(local_sidecar, out_dir / f"{stem_name}.json")


            def save_resume_checkpoint(
                model,
                optimizer,
                lr_sched,
                out_dir: Path,
                model_id: str,
                global_step: int,
                epoch: int,
                next_batch_idx: int,
                tag: str,
            ) -> Path:
                stem = f"{PROJECT_NAME}_{tag}"
                ckpt_st = out_dir / f"{stem}.safetensors"
                export_haven_lora_safetensors(
                    model,
                    ckpt_st,
                    ROOT_PREFIX,
                    LORA_ALPHA,
                    torch.float16,
                    build_metadata(model_id, global_step),
                )
                copy_haven_sidecar(out_dir, stem)
                lora_cpu = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                state_path = out_dir / f"{PROJECT_NAME}_resume_state.pt"
                atomic_torch_save(
                    {
                        "arch": ARCH_KIND,
                        "rank": LORA_RANK,
                        "alpha": LORA_ALPHA,
                        "global_step": global_step,
                        "epoch": epoch,
                        "batch_start": next_batch_idx,
                        "lora_state": lora_cpu,
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": lr_sched.state_dict(),
                        "latest_safetensors": str(ckpt_st),
                    },
                    state_path,
                )
                return ckpt_st


            def load_haven_lora_into_peft(model, st_path: Path) -> int:
                raw = load_file(str(st_path), device="cpu")
                expected = get_peft_model_state_dict(model)
                by_stem_part = {}
                for k in expected.keys():
                    clean = k
                    for strip in ("base_model.model.", f"{ROOT_PREFIX}."):
                        if clean.startswith(strip):
                            clean = clean[len(strip):]
                    if ".lora_A." in clean:
                        by_stem_part[(clean.split(".lora_A.")[0], "down")] = k
                    elif ".lora_B." in clean:
                        by_stem_part[(clean.split(".lora_B.")[0], "up")] = k

                mapped = {}
                for k, v in raw.items():
                    if k.endswith(".alpha"):
                        continue
                    clean = k
                    for strip in ("base_model.model.", f"{ROOT_PREFIX}.", "lora_unet_"):
                        if clean.startswith(strip):
                            clean = clean[len(strip):]
                    part = None
                    stem = None
                    for suf, pkind in (
                        (".lora_down.weight", "down"),
                        (".lora_up.weight", "up"),
                        (".lora_A.default.weight", "down"),
                        (".lora_B.default.weight", "up"),
                        (".lora_A.weight", "down"),
                        (".lora_B.weight", "up"),
                    ):
                        if clean.endswith(suf):
                            stem = clean[:-len(suf)]
                            part = pkind
                            break
                    if stem is not None and (stem, part) in by_stem_part:
                        dst_key = by_stem_part[(stem, part)]
                        mapped[dst_key] = v.to(dtype=expected[dst_key].dtype)

                if mapped:
                    set_peft_model_state_dict(model, mapped)
                return len(mapped)


            def try_resume_training(resume_arg: str, out_dir: Path, model, optimizer, lr_sched) -> tuple[int, int, int]:
                if not resume_arg or resume_arg.lower() == "none":
                    return 0, 0, 0
                target = (out_dir / f"{PROJECT_NAME}_resume_state.pt") if resume_arg.lower() == "auto" else Path(resume_arg)
                if not target.exists():
                    if resume_arg.lower() != "auto":
                        print(f"[CPU-TRAIN] WARN: --resume target not found ({target}); starting fresh.", flush=True)
                    return 0, 0, 0

                if target.suffix.lower() == ".safetensors":
                    loaded_n = load_haven_lora_into_peft(model, target)
                    print(f"[CPU-TRAIN] Resumed LoRA weights ({loaded_n} tensors) from {target}", flush=True)
                    return 0, 0, 0

                state = torch.load(target, map_location="cpu", weights_only=False)
                if state.get("arch") != ARCH_KIND or int(state.get("rank", -1)) != LORA_RANK:
                    print(
                        f"[CPU-TRAIN] WARN: resume state mismatch (saved arch={state.get('arch')} rank={state.get('rank')} "
                        f"vs current {ARCH_KIND} rank={LORA_RANK}); starting fresh.",
                        flush=True,
                    )
                    return 0, 0, 0

                set_peft_model_state_dict(model, state["lora_state"])
                try:
                    optimizer.load_state_dict(state["optimizer_state"])
                    lr_sched.load_state_dict(state["scheduler_state"])
                except Exception as ex:
                    print(f"[CPU-TRAIN] WARN: restored LoRA weights, but reset optimizer state ({ex}).", flush=True)

                gstep = int(state.get("global_step", 0))
                ep = int(state.get("epoch", 0))
                bstart = int(state.get("batch_start", 0))
                print(f"[CPU-TRAIN] Resumed from {target} -> step={gstep}, epoch={ep + 1}, batch_offset={bstart}", flush=True)
                return gstep, ep, bstart


            def lr_lambda(step: int, total_steps: int) -> float:
                if step < WARMUP_STEPS:
                    return float(step + 1) / float(max(1, WARMUP_STEPS))
                progress = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
                return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


            def precache_dataset(
                samples: list[tuple[Path, str]],
                model_id: str,
                cache_dir: Path,
                res: int,
                cache_batch: int,
                stop_file: Path | None,
                enable_bucketing: bool,
                caption_dropout: float,
                device: torch.device,
            ) -> tuple[list[tuple[Path, tuple[int, int]]], Path | None, bool]:
                cache_dir.mkdir(parents=True, exist_ok=True)
                uncond_sig = hashlib.sha256(f"{ARCH_KIND}|{model_id}".encode("utf-8")).hexdigest()[:12]
                uncond_path = cache_dir / f"_uncond_{uncond_sig}.pt"
                need_uncond = (caption_dropout > 0.0) and not (uncond_path.exists() and uncond_path.stat().st_size > 0)

                needed_by_bucket: dict[tuple[int, int], list[tuple[Path, str, Path]]] = defaultdict(list)
                cache_entries: list[tuple[Path, tuple[int, int]]] = []
                total_needed = 0
                for img_path, caption in samples:
                    if enable_bucketing:
                        try:
                            with Image.open(img_path) as im:
                                iw, ih = im.size
                        except Exception:
                            iw, ih = res, res
                        bw, bh = resolve_aspect_bucket(iw, ih, res, True)
                        sig_src = f"{ARCH_KIND}|{model_id}|{bw}x{bh}|{img_path.resolve()}|{caption}"
                    else:
                        bw, bh = res, res
                        sig_src = f"{ARCH_KIND}|{model_id}|{res}|{img_path.resolve()}|{caption}"
                    sig = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:20]
                    cf = cache_dir / f"{sig}.pt"
                    cache_entries.append((cf, (bw, bh)))
                    if not (cf.exists() and cf.stat().st_size > 0):
                        needed_by_bucket[(bw, bh)].append((img_path, caption, cf))
                        total_needed += 1

                already_cached = len(cache_entries) - total_needed
                if total_needed == 0 and not need_uncond:
                    print(f"[CPU-TRAIN] Phase 1 Cache: all {len(cache_entries)} samples already cached in {cache_dir}", flush=True)
                    return cache_entries, (uncond_path if uncond_path.exists() else None), False

                bkt_note = f" | buckets={len(needed_by_bucket)}" if enable_bucketing else ""
                print(
                    f"[CPU-TRAIN] Phase 1 Cache: encoding {total_needed}/{len(cache_entries)} samples "
                    f"(reusing {already_cached} cached | batch={cache_batch}{bkt_note} | device={device.type})...",
                    flush=True,
                )
                is_single_file = os.path.isfile(model_id) and model_id.lower().endswith(".safetensors")
                t_cache_start = time.perf_counter()
                done = 0
                skipped_bad = 0
                stopped_early = False

                def report_cache_progress():
                    elapsed = max(0.001, time.perf_counter() - t_cache_start)
                    rate = done / elapsed
                    rem = max(0, total_needed - done - skipped_bad)
                    eta = rem / max(rate, 1e-6)
                    pct = 100.0 * (done + skipped_bad) / max(1, total_needed)
                    print(
                        f"[CPU-TRAIN] Cached {done}/{total_needed} ({pct:.1f}% | {rate:.2f} img/s | ETA {fmt_eta(eta)})",
                        flush=True,
                    )

                def safe_vae_encode(vae_mod, pix_tensor):
                    try:
                        return vae_mod.encode(pix_tensor).latent_dist.sample()
                    except RuntimeError as ex:
                        if "not enough memory" not in str(ex).lower() and "out of memory" not in str(ex).lower():
                            raise
                        gc.collect()
                        if hasattr(vae_mod, "enable_slicing"):
                            vae_mod.enable_slicing()
                        if hasattr(vae_mod, "enable_tiling"):
                            vae_mod.enable_tiling()
                        print("[CPU-TRAIN] WARN: low RAM during VAE encode — enabled slicing/tiling and retrying cleanly...", flush=True)
                        return vae_mod.encode(pix_tensor).latent_dist.sample()

                if ARCH_KIND in ("sdxl", "ponyxl"):
                    from diffusers import StableDiffusionXLPipeline
                    pipe = (
                        StableDiffusionXLPipeline.from_single_file(model_id, torch_dtype=torch.float32)
                        if is_single_file
                        else StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
                    )
                    vae = pipe.vae.eval().to(device=device, memory_format=torch.channels_last)
                    if device.type == "cpu" and hasattr(vae, "enable_slicing"):
                        vae.enable_slicing()
                    tok1, tok2 = pipe.tokenizer, pipe.tokenizer_2
                    te1 = pipe.text_encoder.eval().to(device)
                    te2 = pipe.text_encoder_2.eval().to(device)
                    del pipe.unet
                    gc.collect()
                    scale = getattr(vae.config, "scaling_factor", 0.13025)

                    with torch.inference_mode():
                        if need_uncond:
                            ui1 = tok1([""], truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                            ui2 = tok2([""], truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                            uo1 = te1(ui1, output_hidden_states=True).hidden_states[CLIP_HIDDEN_INDEX]
                            uo2_full = te2(ui2, output_hidden_states=True)
                            uo2 = uo2_full.hidden_states[CLIP_HIDDEN_INDEX]
                            atomic_torch_save(
                                {
                                    "prompt_embeds": torch.cat([uo1, uo2], dim=-1)[0].to("cpu", dtype=torch.bfloat16).contiguous().clone(),
                                    "pooled": uo2_full[0][0].to("cpu", dtype=torch.bfloat16).contiguous().clone(),
                                },
                                uncond_path,
                            )

                        for (bw, bh), bucket_items in needed_by_bucket.items():
                            if stopped_early:
                                break
                            for start in range(0, len(bucket_items), cache_batch):
                                if should_stop(stop_file):
                                    stopped_early = True
                                    break
                                chunk = bucket_items[start:start + cache_batch]
                                pix_list, caps, cfs = [], [], []
                                for img_path, caption, cf in chunk:
                                    try:
                                        pix_list.append(load_pixel_tensor(img_path, bw, bh))
                                        caps.append(caption)
                                        cfs.append(cf)
                                    except Exception as ex:
                                        skipped_bad += 1
                                        print(f"[CPU-TRAIN] WARN: skipping unreadable image {img_path.name}: {ex}", flush=True)
                                if not pix_list:
                                    continue
                                pix = torch.cat(pix_list, dim=0).to(device=device, memory_format=torch.channels_last)
                                lat = (safe_vae_encode(vae, pix) * scale).to("cpu", dtype=torch.bfloat16)
                                i1 = tok1(caps, truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                                i2 = tok2(caps, truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                                o1 = te1(i1, output_hidden_states=True).hidden_states[CLIP_HIDDEN_INDEX]
                                o2_full = te2(i2, output_hidden_states=True)
                                o2 = o2_full.hidden_states[CLIP_HIDDEN_INDEX]
                                prompt_emb = torch.cat([o1, o2], dim=-1).to("cpu", dtype=torch.bfloat16)
                                pooled = o2_full[0].to("cpu", dtype=torch.bfloat16)
                                for k, cf in enumerate(cfs):
                                    atomic_torch_save(
                                        {
                                            "latents": lat[k].contiguous().clone(),
                                            "prompt_embeds": prompt_emb[k].contiguous().clone(),
                                            "pooled": pooled[k].contiguous().clone(),
                                            "bucket": (bw, bh),
                                        },
                                        cf,
                                    )
                                del pix, pix_list, lat, i1, i2, o1, o2_full, o2, prompt_emb, pooled
                                done += len(cfs)
                                if done % 25 < len(cfs):
                                    gc.collect()
                                if done % max(cache_batch, 10) < cache_batch or (done + skipped_bad) >= total_needed:
                                    report_cache_progress()
                    del vae, te1, te2, pipe
                elif ARCH_KIND == "flux1":
                    from diffusers import AutoencoderKL
                    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
                    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32).eval().to(device=device, memory_format=torch.channels_last)
                    if device.type == "cpu" and hasattr(vae, "enable_slicing"):
                        vae.enable_slicing()
                    ctok = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
                    ttok = T5TokenizerFast.from_pretrained(model_id, subfolder="tokenizer_2")
                    cenc = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.bfloat16).eval().to(device)
                    tenc = T5EncoderModel.from_pretrained(model_id, subfolder="text_encoder_2", torch_dtype=torch.bfloat16).eval().to(device)
                    shift = getattr(vae.config, "shift_factor", 0.0) or 0.0
                    scale = getattr(vae.config, "scaling_factor", 0.3611)
                    with torch.inference_mode():
                        if need_uncond:
                            uci = ctok("", truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                            uti = ttok("", truncation=True, padding="max_length", max_length=256, return_tensors="pt").input_ids.to(device)
                            atomic_torch_save(
                                {
                                    "prompt_embeds": tenc(uti)[0][0].to("cpu", dtype=torch.bfloat16).contiguous().clone(),
                                    "pooled": cenc(uci).pooler_output[0].to("cpu", dtype=torch.bfloat16).contiguous().clone(),
                                },
                                uncond_path,
                            )
                        for (bw, bh), bucket_items in needed_by_bucket.items():
                            if stopped_early:
                                break
                            for img_path, caption, cf in bucket_items:
                                if should_stop(stop_file):
                                    stopped_early = True
                                    break
                                try:
                                    pix = load_pixel_tensor(img_path, bw, bh).to(device=device, memory_format=torch.channels_last)
                                except Exception as ex:
                                    skipped_bad += 1
                                    print(f"[CPU-TRAIN] WARN: skipping unreadable image {img_path.name}: {ex}", flush=True)
                                    continue
                                lat = ((safe_vae_encode(vae, pix) - shift) * scale).to("cpu", dtype=torch.bfloat16)
                                ci = ctok(caption, truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                                ti = ttok(caption, truncation=True, padding="max_length", max_length=256, return_tensors="pt").input_ids.to(device)
                                pooled = cenc(ci).pooler_output.to("cpu", dtype=torch.bfloat16)
                                prompt_emb = tenc(ti)[0].to("cpu", dtype=torch.bfloat16)
                                atomic_torch_save(
                                    {
                                        "latents": lat[0].contiguous().clone(),
                                        "prompt_embeds": prompt_emb[0].contiguous().clone(),
                                        "pooled": pooled[0].contiguous().clone(),
                                        "bucket": (bw, bh),
                                    },
                                    cf,
                                )
                                del pix, lat, ci, ti, pooled, prompt_emb
                                done += 1
                                if done % 25 == 0:
                                    gc.collect()
                                if done % 5 == 0 or (done + skipped_bad) >= total_needed:
                                    report_cache_progress()
                    del vae, cenc, tenc
                else:
                    from diffusers import StableDiffusionPipeline
                    pipe = (
                        StableDiffusionPipeline.from_single_file(model_id, torch_dtype=torch.float32)
                        if is_single_file
                        else StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
                    )
                    vae = pipe.vae.eval().to(device=device, memory_format=torch.channels_last)
                    if device.type == "cpu" and hasattr(vae, "enable_slicing"):
                        vae.enable_slicing()
                    tok = pipe.tokenizer
                    te = pipe.text_encoder.eval().to(device)
                    del pipe.unet
                    gc.collect()
                    scale = getattr(vae.config, "scaling_factor", 0.18215)
                    with torch.inference_mode():
                        if need_uncond:
                            uids = tok([""], truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                            uemb = te(uids)[0][0].to("cpu", dtype=torch.bfloat16).contiguous().clone()
                            atomic_torch_save({"prompt_embeds": uemb}, uncond_path)

                        for (bw, bh), bucket_items in needed_by_bucket.items():
                            if stopped_early:
                                break
                            for start in range(0, len(bucket_items), cache_batch):
                                if should_stop(stop_file):
                                    stopped_early = True
                                    break
                                chunk = bucket_items[start:start + cache_batch]
                                pix_list, caps, cfs = [], [], []
                                for img_path, caption, cf in chunk:
                                    try:
                                        pix_list.append(load_pixel_tensor(img_path, bw, bh))
                                        caps.append(caption)
                                        cfs.append(cf)
                                    except Exception as ex:
                                        skipped_bad += 1
                                        print(f"[CPU-TRAIN] WARN: skipping unreadable image {img_path.name}: {ex}", flush=True)
                                if not pix_list:
                                    continue
                                pix = torch.cat(pix_list, dim=0).to(device=device, memory_format=torch.channels_last)
                                lat = (safe_vae_encode(vae, pix) * scale).to("cpu", dtype=torch.bfloat16)
                                ids = tok(caps, truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                                emb = te(ids)[0].to("cpu", dtype=torch.bfloat16)
                                for k, cf in enumerate(cfs):
                                    atomic_torch_save(
                                        {
                                            "latents": lat[k].contiguous().clone(),
                                            "prompt_embeds": emb[k].contiguous().clone(),
                                            "bucket": (bw, bh),
                                        },
                                        cf,
                                    )
                                del pix, pix_list, lat, ids, emb
                                done += len(cfs)
                                if done % 25 < len(cfs):
                                    gc.collect()
                                if done % max(cache_batch, 12) < cache_batch or (done + skipped_bad) >= total_needed:
                                    report_cache_progress()
                    del vae, te, pipe

                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                valid_entries = [(cf, bkt) for cf, bkt in cache_entries if cf.exists() and cf.stat().st_size > 0]
                if stopped_early:
                    print(
                        f"[CPU-TRAIN] GRACEFUL STOP during Phase 1 caching — preserved {len(valid_entries)}/{len(cache_entries)} cached .pt files on disk.",
                        flush=True,
                    )
                    return valid_entries, (uncond_path if uncond_path.exists() else None), True

                print(f"[CPU-TRAIN] Phase 1 Complete ({len(valid_entries)} usable samples, {skipped_bad} skipped): VAE & text encoders unloaded.", flush=True)
                return valid_entries, (uncond_path if uncond_path.exists() else None), False


            def generate_checkpoint_sample(
                model,
                noise_scheduler,
                model_id: str,
                out_dir: Path,
                stem: str,
                prompt: str,
                steps: int,
                seed: int,
                device,
                use_amp: bool,
                amp_dtype,
            ) -> Path | None:
                if not prompt or not prompt.strip():
                    return None
                if ARCH_KIND not in ("sd15", "sdxl", "ponyxl"):
                    print(f"[CPU-TRAIN] Sample preview skipped (inline CPU sampler supports sd15/sdxl/ponyxl; arch={ARCH_KIND}).", flush=True)
                    return None

                sample_dir = out_dir / "samples"
                sample_dir.mkdir(parents=True, exist_ok=True)
                out_png = sample_dir / f"{stem}.png"
                tmp_png = sample_dir / f"{stem}.tmp.png"
                is_single_file = os.path.isfile(model_id) and model_id.lower().endswith(".safetensors")
                num_steps = max(4, min(50, int(steps)))
                was_training = model.training
                t0 = time.perf_counter()

                try:
                    from diffusers import DPMSolverMultistepScheduler
                    model.eval()
                    sched = DPMSolverMultistepScheduler.from_config(noise_scheduler.config)
                    sched.set_timesteps(num_steps, device=device)
                    gen = torch.Generator(device="cpu").manual_seed(int(seed))
                    lat_h = RESOLUTION // 8
                    lat_w = RESOLUTION // 8
                    latents = torch.randn((1, 4, lat_h, lat_w), generator=gen, dtype=torch.float32).to(device)
                    latents = latents * sched.init_noise_sigma
                    guidance = 7.0

                    with torch.inference_mode():
                        if ARCH_KIND in ("sdxl", "ponyxl"):
                            if is_single_file:
                                from diffusers import StableDiffusionXLPipeline
                                pipe = StableDiffusionXLPipeline.from_single_file(model_id, torch_dtype=torch.float32)
                                del pipe.unet
                                vae = pipe.vae
                                tok1, tok2 = pipe.tokenizer, pipe.tokenizer_2
                                te1 = pipe.text_encoder.eval().to(device)
                                te2 = pipe.text_encoder_2.eval().to(device)
                                del pipe
                                gc.collect()
                            else:
                                from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
                                tok1 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
                                tok2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")
                                te1 = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.float32).eval().to(device)
                                te2 = CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder_2", torch_dtype=torch.float32).eval().to(device)
                                vae = None
                            pairs = ["", prompt.strip()]
                            i1 = tok1(pairs, truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                            i2 = tok2(pairs, truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                            o1 = te1(i1, output_hidden_states=True).hidden_states[CLIP_HIDDEN_INDEX]
                            o2_full = te2(i2, output_hidden_states=True)
                            o2 = o2_full.hidden_states[CLIP_HIDDEN_INDEX]
                            prompt_embeds = torch.cat([o1, o2], dim=-1)
                            pooled = o2_full[0]
                            del te1, te2, tok1, tok2
                            gc.collect()
                            time_ids = torch.tensor([[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]] * 2, device=device, dtype=torch.float32)
                            added = {"text_embeds": pooled, "time_ids": time_ids}
                            for t in sched.timesteps:
                                lat_in = sched.scale_model_input(torch.cat([latents] * 2, dim=0), t).to(memory_format=torch.channels_last)
                                amp_ctx = (
                                    torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_amp)
                                    if device.type == "cpu"
                                    else torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp)
                                )
                                with amp_ctx:
                                    noise_pred = model(lat_in, t, encoder_hidden_states=prompt_embeds, added_cond_kwargs=added).sample
                                uncond_p, text_p = noise_pred.float().chunk(2)
                                guided = uncond_p + guidance * (text_p - uncond_p)
                                latents = sched.step(guided, t, latents).prev_sample
                            if vae is None:
                                from diffusers import AutoencoderKL
                                vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
                            vae = vae.eval().to(device=device, memory_format=torch.channels_last)
                            if device.type == "cpu" and hasattr(vae, "enable_slicing"):
                                vae.enable_slicing()
                            scale = getattr(vae.config, "scaling_factor", 0.13025)
                        else:
                            if is_single_file:
                                from diffusers import StableDiffusionPipeline
                                pipe = StableDiffusionPipeline.from_single_file(model_id, torch_dtype=torch.float32, safety_checker=None)
                                del pipe.unet
                                vae = pipe.vae
                                tok = pipe.tokenizer
                                te = pipe.text_encoder.eval().to(device)
                                del pipe
                                gc.collect()
                            else:
                                from transformers import CLIPTextModel, CLIPTokenizer
                                tok = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
                                te = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.float32).eval().to(device)
                                vae = None
                            ids = tok(["", prompt.strip()], truncation=True, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
                            prompt_embeds = te(ids)[0]
                            del te, tok
                            gc.collect()
                            for t in sched.timesteps:
                                lat_in = sched.scale_model_input(torch.cat([latents] * 2, dim=0), t).to(memory_format=torch.channels_last)
                                amp_ctx = (
                                    torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_amp)
                                    if device.type == "cpu"
                                    else torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp)
                                )
                                with amp_ctx:
                                    noise_pred = model(lat_in, t, encoder_hidden_states=prompt_embeds).sample
                                uncond_p, text_p = noise_pred.float().chunk(2)
                                guided = uncond_p + guidance * (text_p - uncond_p)
                                latents = sched.step(guided, t, latents).prev_sample
                            if vae is None:
                                from diffusers import AutoencoderKL
                                vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
                            vae = vae.eval().to(device=device, memory_format=torch.channels_last)
                            if device.type == "cpu" and hasattr(vae, "enable_slicing"):
                                vae.enable_slicing()
                            scale = getattr(vae.config, "scaling_factor", 0.18215)

                        img_t = vae.decode(latents / scale).sample[0]
                        img_np = ((img_t.float().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                        Image.fromarray(img_np).save(tmp_png, format="PNG")
                        os.replace(tmp_png, out_png)
                        del vae, img_t, img_np, latents, prompt_embeds

                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    gc.collect()
                    print(f"[CPU-TRAIN] Sample preview ({num_steps} steps, seed={seed}, {time.perf_counter() - t0:.1f}s) -> {out_png}", flush=True)
                    return out_png
                except Exception as ex:
                    print(f"[CPU-TRAIN] WARN: sample preview failed (training unaffected): {ex}", flush=True)
                    try:
                        if tmp_png.exists():
                            tmp_png.unlink()
                    except Exception:
                        pass
                    return None
                finally:
                    if was_training:
                        model.train()


            def main():
                ap = argparse.ArgumentParser()
                ap.add_argument("--data-dir", default="./train")
                ap.add_argument("--model", default=os.environ.get("BASE_MODEL_ID", DEFAULT_MODEL_ID))
                ap.add_argument("--out-dir", default=f"./output/{PROJECT_NAME}")
                ap.add_argument("--cache-dir", default="./cache_cpu")
                ap.add_argument("--epochs", type=int, default=EPOCHS)
                ap.add_argument("--max-steps", type=int, default=0, help="Stop after N optimizer steps (0 = full epochs)")
                ap.add_argument("--max-samples", type=int, default=0, help="Optional seeded-shuffle sample cap for fast runs")
                ap.add_argument("--save-every-steps", type=int, default=DEFAULT_SAVE_EVERY_STEPS, help="Save Haven LoRA + resume checkpoint every N steps (0 = epochs only)")
                ap.add_argument("--resume", default="auto", help="'auto' (resume from *_resume_state.pt if present), 'none', or path to .pt/.safetensors")
                ap.add_argument("--stop-file", default="", help="Optional sentinel file path checked for graceful stop-and-save")
                ap.add_argument("--cache-batch-size", type=int, default=0, help="Phase 1 VAE+CLIP batch size (0 = auto by RAM)")
                ap.add_argument("--include-dupes", action="store_true", help="Do not skip exact duplicates listed in .loraforge-index.json")
                ap.add_argument("--bucketing", action="store_true", help="Enable 64px-aligned aspect-ratio bucketing instead of square center-crop")
                ap.add_argument("--min-snr-gamma", type=float, default=DEFAULT_MIN_SNR_GAMMA, help="Min-SNR-gamma loss weighting (5.0 recommended; 0 disables)")
                ap.add_argument("--noise-offset", type=float, default=DEFAULT_NOISE_OFFSET, help="Latent noise offset for contrast/shadows (0.035 recommended; 0 disables)")
                ap.add_argument("--caption-dropout", type=float, default=DEFAULT_CAPTION_DROPOUT, help="Free CFG empty-prompt dropout probability (0.10 recommended)")
                ap.add_argument("--sample-prompt", default="", help="Optional validation prompt to render a preview PNG at each checkpoint and finish")
                ap.add_argument("--sample-steps", type=int, default=12, help="Denoising steps for checkpoint sample previews (default 12)")
                ap.add_argument("--sample-seed", type=int, default=42, help="Fixed seed for A/B comparable checkpoint sample previews")
                ap.add_argument("--device", choices=["auto", "cpu", "cuda", "xpu", "mps"], default="auto", help="Compute device (auto detects GPU or runs CPU)")
                ap.add_argument("--threads", type=int, default=0)
                ap.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
                ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto")
                ap.add_argument("--no-bf16", action="store_true")
                args = ap.parse_args()

                install_stop_handlers()
                stop_file = Path(args.stop_file) if args.stop_file else None

                prec_arg = "fp32" if args.no_bf16 else args.precision
                device, use_amp, amp_dtype, use_grad_ckpt, avail_ram_gb = configure_runtime(args.device, args.threads, prec_arg, args.grad_checkpoint)
                cache_batch = resolve_cache_batch_size(args.cache_batch_size, avail_ram_gb, device.type)

                data_dir = Path(args.data_dir)
                out_dir = Path(args.out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)

                samples, skipped_dupes = discover_samples(data_dir, args.max_samples, include_dupes=args.include_dupes)
                if not samples:
                    raise RuntimeError(f"No training images found under {data_dir}")
                dupe_note = f" (skipped {skipped_dupes} exact dupes via .loraforge-index.json)" if skipped_dupes > 0 else ""
                print(f"[CPU-TRAIN] Discovered {len(samples)} training images under {data_dir}{dupe_note}", flush=True)

                cached_entries, uncond_path, stopped_in_cache = precache_dataset(
                    samples,
                    args.model,
                    Path(args.cache_dir),
                    RESOLUTION,
                    cache_batch,
                    stop_file,
                    enable_bucketing=args.bucketing,
                    caption_dropout=args.caption_dropout,
                    device=device,
                )
                if stopped_in_cache:
                    return
                if not cached_entries:
                    raise RuntimeError("No valid cached samples produced during Phase 1.")

                uncond_data = None
                if args.caption_dropout > 0.0 and uncond_path is not None and uncond_path.exists():
                    try:
                        uncond_data = torch.load(uncond_path, map_location="cpu", weights_only=True)
                    except Exception:
                        uncond_data = None

                print(f"[CPU-TRAIN] Phase 2 Train: loading {ROOT_PREFIX} backbone from {args.model} onto {device.type}...", flush=True)
                is_single_file = os.path.isfile(args.model) and args.model.lower().endswith(".safetensors")

                if ARCH_KIND == "flux1":
                    from diffusers import FluxTransformer2DModel
                    backbone = FluxTransformer2DModel.from_pretrained(args.model, subfolder="transformer", torch_dtype=amp_dtype if use_amp else torch.float32)
                    target_modules = ["to_k", "to_q", "to_v", "to_out.0", "add_k_proj", "add_q_proj", "add_v_proj", "to_add_out"]
                    noise_scheduler = None
                elif ARCH_KIND in ("sdxl", "ponyxl"):
                    from diffusers import DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
                    if is_single_file:
                        pipe = StableDiffusionXLPipeline.from_single_file(args.model, torch_dtype=torch.float32)
                        backbone = pipe.unet
                        noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
                        del pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe
                        gc.collect()
                    else:
                        backbone = UNet2DConditionModel.from_pretrained(args.model, subfolder="unet", torch_dtype=torch.float32)
                        noise_scheduler = DDPMScheduler.from_pretrained(args.model, subfolder="scheduler")
                    target_modules = ["to_k", "to_q", "to_v", "to_out.0"]
                else:
                    from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
                    if is_single_file:
                        pipe = StableDiffusionPipeline.from_single_file(args.model, torch_dtype=torch.float32)
                        backbone = pipe.unet
                        noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
                        del pipe.vae, pipe.text_encoder, pipe
                        gc.collect()
                    else:
                        backbone = UNet2DConditionModel.from_pretrained(args.model, subfolder="unet", torch_dtype=torch.float32)
                        noise_scheduler = DDPMScheduler.from_pretrained(args.model, subfolder="scheduler")
                    target_modules = ["to_k", "to_q", "to_v", "to_out.0"]

                if use_grad_ckpt:
                    backbone.enable_gradient_checkpointing()
                use_channels_last = ARCH_KIND in ("sd15", "sdxl", "ponyxl")
                if use_channels_last:
                    backbone = backbone.to(device=device, memory_format=torch.channels_last)
                else:
                    backbone = backbone.to(device)
                lora_cfg = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, init_lora_weights="gaussian", target_modules=target_modules)
                model = get_peft_model(backbone, lora_cfg)
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                pred_type = getattr(noise_scheduler.config, "prediction_type", "flow") if noise_scheduler is not None else "flow"
                print(
                    f"[CPU-TRAIN] LoRA ready (rank={LORA_RANK}, alpha={LORA_ALPHA}, pred={pred_type}, "
                    f"min_snr={args.min_snr_gamma}, noise_offset={args.noise_offset}, cfg_drop={args.caption_dropout:.2f}, "
                    f"bucketing={args.bucketing}, channels_last={use_channels_last}, trainable={trainable:,})",
                    flush=True,
                )

                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-2)
                sample_batches = build_epoch_batches(cached_entries, BATCH_SIZE, seed=42)
                steps_per_epoch = max(1, math.ceil(len(sample_batches) / max(1, GRAD_ACCUM)))
                planned_steps = args.max_steps if args.max_steps > 0 else (steps_per_epoch * args.epochs)
                lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_lambda(s, max(1, planned_steps)))
                scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and use_amp and amp_dtype == torch.float16))

                start_step, start_epoch, start_batch_offset = try_resume_training(args.resume, out_dir, model, optimizer, lr_sched)
                if args.max_steps > 0 and start_step >= args.max_steps:
                    print(f"[CPU-TRAIN] Already reached max_steps={args.max_steps} (resumed step={start_step}). Exporting final adapter.", flush=True)

                flux_txt_ids = torch.zeros(256, 3, device=device, dtype=amp_dtype if use_amp else torch.float32) if ARCH_KIND == "flux1" else None

                global_step = start_step
                micro_step = 0
                ema_loss = None
                t_start = time.perf_counter()
                optimizer.zero_grad()
                interrupted = False
                last_epoch = start_epoch
                last_next_batch = start_batch_offset
                last_epoch_batch_count = len(sample_batches)
                drop_rng = random.Random(1337 + start_step)

                for epoch in range(start_epoch, args.epochs):
                    if args.max_steps > 0 and global_step >= args.max_steps:
                        break
                    last_epoch = epoch
                    epoch_batches = build_epoch_batches(cached_entries, BATCH_SIZE, seed=42 + epoch)
                    last_epoch_batch_count = len(epoch_batches)
                    ep_start = start_batch_offset if epoch == start_epoch else 0

                    for batch_idx in range(ep_start, len(epoch_batches)):
                        if should_stop(stop_file):
                            interrupted = True
                            last_next_batch = batch_idx
                            break

                        batch_idxs = epoch_batches[batch_idx]
                        loaded = []
                        batch_buckets = []
                        for i in batch_idxs:
                            cf_path, bkt = cached_entries[i]
                            try:
                                loaded.append(torch.load(cf_path, map_location="cpu", weights_only=True))
                                batch_buckets.append(bkt)
                            except Exception as ex:
                                print(f"[CPU-TRAIN] WARN: skipping corrupt cache file {cf_path.name}: {ex}", flush=True)
                        if not loaded:
                            continue

                        latents = torch.stack([x["latents"] for x in loaded], dim=0).float()
                        if use_channels_last and latents.ndim == 4:
                            latents = latents.to(device=device, memory_format=torch.channels_last)
                        else:
                            latents = latents.to(device)

                        prompt_list = []
                        pooled_list = []
                        for x in loaded:
                            drop_cap = uncond_data is not None and drop_rng.random() < args.caption_dropout
                            if drop_cap:
                                prompt_list.append(uncond_data["prompt_embeds"])
                                if "pooled" in uncond_data:
                                    pooled_list.append(uncond_data["pooled"])
                            else:
                                prompt_list.append(x["prompt_embeds"])
                                if "pooled" in x:
                                    pooled_list.append(x["pooled"])

                        prompt_embeds = torch.stack(prompt_list, dim=0).to(device=device, dtype=torch.float32)
                        bsz = latents.shape[0]
                        noise = torch.randn_like(latents)
                        if args.noise_offset > 0.0 and latents.ndim == 4:
                            noise = noise + args.noise_offset * torch.randn(bsz, latents.shape[1], 1, 1, device=device, dtype=latents.dtype)

                        amp_ctx = (
                            torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_amp)
                            if device.type == "cpu"
                            else torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp)
                        )
                        with amp_ctx:
                            if ARCH_KIND == "flux1":
                                sigmas = torch.sigmoid(torch.randn((bsz,), device=device, dtype=torch.float32))
                                sv = sigmas.view(bsz, 1, 1, 1)
                                noisy = (1.0 - sv) * latents + sv * noise
                                packed = pack_flux_latents(noisy)
                                target = pack_flux_latents(noise - latents)
                                pooled = torch.stack(pooled_list, dim=0).to(device=device, dtype=torch.float32)
                                guidance = torch.full((bsz,), 1.0, device=device, dtype=torch.float32) if getattr(model.config, "guidance_embeds", False) else None
                                flux_img_ids = prepare_flux_img_ids(latents.shape[2], latents.shape[3], device, amp_dtype if use_amp else torch.float32)
                                pred = model(
                                    hidden_states=packed,
                                    timestep=sigmas,
                                    guidance=guidance,
                                    pooled_projections=pooled,
                                    encoder_hidden_states=prompt_embeds,
                                    txt_ids=flux_txt_ids,
                                    img_ids=flux_img_ids,
                                    return_dict=False,
                                )[0]
                                raw_loss = F.mse_loss(pred.float(), target.float())
                            elif ARCH_KIND in ("sdxl", "ponyxl"):
                                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                                pooled = torch.stack(pooled_list, dim=0).to(device=device, dtype=torch.float32)
                                time_ids = torch.tensor([[bh, bw, 0, 0, bh, bw] for (bw, bh) in batch_buckets], device=device, dtype=torch.float32)
                                added = {"text_embeds": pooled, "time_ids": time_ids}
                                pred = model(noisy, timesteps, encoder_hidden_states=prompt_embeds, added_cond_kwargs=added).sample
                                raw_loss = compute_diffusion_loss(pred, latents, noise, timesteps, noise_scheduler, args.min_snr_gamma)
                            else:
                                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                                pred = model(noisy, timesteps, encoder_hidden_states=prompt_embeds).sample
                                raw_loss = compute_diffusion_loss(pred, latents, noise, timesteps, noise_scheduler, args.min_snr_gamma)

                            loss = raw_loss / GRAD_ACCUM

                        if scaler.is_enabled():
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()

                        micro_step += 1
                        last_next_batch = batch_idx + 1
                        step_raw_val = float(raw_loss.detach().item())
                        ema_loss = step_raw_val if ema_loss is None else (0.95 * ema_loss + 0.05 * step_raw_val)

                        if micro_step % GRAD_ACCUM == 0 or (batch_idx + 1 >= len(epoch_batches)):
                            if scaler.is_enabled():
                                scaler.unscale_(optimizer)
                                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                                optimizer.step()
                            lr_sched.step()
                            optimizer.zero_grad()
                            global_step += 1
                            steps_this_run = max(1, global_step - start_step)
                            elapsed = max(0.001, time.perf_counter() - t_start)
                            sps = steps_this_run / elapsed
                            eta = max(0.0, (planned_steps - global_step) / max(sps, 1e-6))
                            print(
                                f"[CPU-TRAIN] epoch={epoch + 1}/{args.epochs} step={global_step}/{planned_steps} "
                                f"loss={step_raw_val:.5f} ema={ema_loss:.5f} lr={lr_sched.get_last_lr()[0]:.2e} "
                                f"speed={sps:.3f} step/s eta={fmt_eta(eta)}",
                                flush=True,
                            )

                            if args.save_every_steps > 0 and (global_step % args.save_every_steps == 0) and global_step < planned_steps:
                                next_ep = epoch + 1 if last_next_batch >= len(epoch_batches) else epoch
                                next_b = 0 if last_next_batch >= len(epoch_batches) else last_next_batch
                                ckpt = save_resume_checkpoint(model, optimizer, lr_sched, out_dir, args.model, global_step, next_ep, next_b, f"step{global_step:06d}")
                                print(f"[CPU-TRAIN] Saved step checkpoint -> {ckpt} (+ resume state)", flush=True)
                                if args.sample_prompt:
                                    generate_checkpoint_sample(model, noise_scheduler, args.model, out_dir, f"{PROJECT_NAME}_step{global_step:06d}", args.sample_prompt, args.sample_steps, args.sample_seed, device, use_amp, amp_dtype)

                            if args.max_steps > 0 and global_step >= args.max_steps:
                                break
                            if should_stop(stop_file):
                                interrupted = True
                                break

                    if interrupted or (args.max_steps > 0 and global_step >= args.max_steps):
                        break
                    if SAVE_EVERY_N_EPOCHS > 0 and (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0 and (epoch + 1) < args.epochs:
                        ckpt = save_resume_checkpoint(model, optimizer, lr_sched, out_dir, args.model, global_step, epoch + 1, 0, f"e{epoch + 1:02d}")
                        print(f"[CPU-TRAIN] Saved epoch checkpoint -> {ckpt} (+ resume state)", flush=True)
                        if args.sample_prompt:
                            generate_checkpoint_sample(model, noise_scheduler, args.model, out_dir, f"{PROJECT_NAME}_e{epoch + 1:02d}", args.sample_prompt, args.sample_steps, args.sample_seed, device, use_amp, amp_dtype)

                if interrupted:
                    if global_step > 0:
                        next_ep = last_epoch + 1 if last_next_batch >= last_epoch_batch_count else last_epoch
                        next_b = 0 if last_next_batch >= last_epoch_batch_count else last_next_batch
                        ckpt = save_resume_checkpoint(model, optimizer, lr_sched, out_dir, args.model, global_step, next_ep, next_b, f"interrupted_step{global_step:06d}")
                        print(f"[CPU-TRAIN] GRACEFUL STOP! Saved interrupted Haven LoRA -> {ckpt} (resume later with --resume auto)", flush=True)
                    else:
                        print("[CPU-TRAIN] GRACEFUL STOP! Stopped before step 1 completed.", flush=True)
                    return

                final_path = out_dir / f"{PROJECT_NAME}.safetensors"
                export_haven_lora_safetensors(model, final_path, ROOT_PREFIX, LORA_ALPHA, torch.float16, build_metadata(args.model, global_step))
                copy_haven_sidecar(out_dir, PROJECT_NAME)
                lora_cpu = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                atomic_torch_save(
                    {
                        "arch": ARCH_KIND,
                        "rank": LORA_RANK,
                        "alpha": LORA_ALPHA,
                        "global_step": global_step,
                        "epoch": args.epochs,
                        "batch_start": 0,
                        "lora_state": lora_cpu,
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": lr_sched.state_dict(),
                        "latest_safetensors": str(final_path),
                    },
                    out_dir / f"{PROJECT_NAME}_resume_state.pt",
                )
                print(f"[CPU-TRAIN] DONE! Saved Haven-native SafeTensors LoRA -> {final_path}", flush=True)
                if args.sample_prompt:
                    generate_checkpoint_sample(model, noise_scheduler, args.model, out_dir, f"{PROJECT_NAME}_final_step{global_step:06d}", args.sample_prompt, args.sample_steps, args.sample_seed, device, use_amp, amp_dtype)


            if __name__ == "__main__":
                main()
            """;
    }

    private static string EmitLocalCpuVideoScript(TrainingProfile p, ArchSpec spec, string baseModel, string safeProject, int warmup)
    {
        bool isLtx = p.Architecture == BaseModelArch.Ltx2;
        int fps = Math.Clamp(p.VideoFps, 8, 60);
        int frames = Math.Clamp(p.VideoFrameCount, 9, 161);
        int height = Math.Max(256, (p.Resolution / 16) * 16);
        int width = p.Architecture == BaseModelArch.Wan21 ? 832 : (int)(Math.Round(height * 16.0 / 9.0 / 16.0) * 16);
        if (width < height) width = height;

        string safeBase = EscapePythonDoubleQuoted(baseModel);
        string safeTrig = EscapePythonDoubleQuoted(p.TriggerWord);
        string modelImports = isLtx
            ? "from diffusers import AutoencoderKLLTXVideo, LTXVideoTransformer3DModel\nfrom transformers import AutoModel, AutoTokenizer"
            : "from diffusers import AutoencoderKLWan, WanTransformer3DModel\nfrom transformers import AutoTokenizer, UMT5EncoderModel";
        string vaeLoad = isLtx
            ? "vae = AutoencoderKLLTXVideo.from_pretrained(model_id, subfolder='vae', torch_dtype=torch.bfloat16).eval()\ntext_encoder = AutoModel.from_pretrained(model_id, subfolder='text_encoder', torch_dtype=torch.bfloat16).eval()"
            : "vae = AutoencoderKLWan.from_pretrained(model_id, subfolder='vae', torch_dtype=torch.bfloat16).eval()\ntext_encoder = UMT5EncoderModel.from_pretrained(model_id, subfolder='text_encoder', torch_dtype=torch.bfloat16).eval()";
        string ditLoad = isLtx
            ? "backbone = LTXVideoTransformer3DModel.from_pretrained(args.model, subfolder='transformer', torch_dtype=torch.bfloat16 if use_bf16 else torch.float32)\ntarget_modules = ['to_q', 'to_k', 'to_v', 'to_out.0']"
            : "backbone = WanTransformer3DModel.from_pretrained(args.model, subfolder='transformer', torch_dtype=torch.bfloat16 if use_bf16 else torch.float32)\ntarget_modules = ['to_q', 'to_k', 'to_v', 'to_out.0', 'add_k_proj', 'add_v_proj']";

        return $$"""
            #!/usr/bin/env python3
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            '''
            LoRA Forge — Local CPU Baseline Video LoRA Trainer ({{spec.DisplayName}})
            Zero GPU / TPU / NPU required. Pre-caches video VAE latents + text embeddings to disk before
            training the 3D transformer LoRA in bf16/oneDNN, exporting Haven-native diffusion_model.* SafeTensors.
            '''
            import argparse
            import ctypes
            import gc
            import hashlib
            import json
            import math
            import os
            import random
            import shutil
            import signal
            import sys
            import time
            from pathlib import Path

            import imageio.v3 as iio
            import numpy as np
            import torch
            import torch.nn.functional as F
            from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
            from PIL import Image
            from safetensors.torch import save_file
            {{modelImports}}

            VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".gif"}
            DEFAULT_MODEL_ID = "{{safeBase}}"
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{safeTrig}}"
            WIDTH = {{width}}
            HEIGHT = {{height}}
            NUM_FRAMES = {{frames}}
            TARGET_FPS = {{fps}}
            GRAD_ACCUM = {{Math.Max(1, p.GradientAccumulation)}}
            EPOCHS = {{Math.Max(1, p.Epochs)}}
            LR = {{p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture)}}
            WARMUP_STEPS = {{warmup}}
            LORA_RANK = {{p.NetworkDim}}
            LORA_ALPHA = {{p.NetworkAlpha}}
            DEFAULT_SAVE_EVERY_STEPS = 50
            STOP_REQUESTED = False

            {{SharedHavenLoraExportPython}}


            def fmt_eta(seconds: float) -> str:
                s = max(0, int(round(seconds)))
                h, rem = divmod(s, 3600)
                m, sec = divmod(rem, 60)
                return f"{h:02d}:{m:02d}:{sec:02d}" if h > 0 else f"{m:02d}:{sec:02d}"


            def _handle_stop_signal(_signum, _frame):
                global STOP_REQUESTED
                STOP_REQUESTED = True


            def should_stop(stop_file: Path | None) -> bool:
                return STOP_REQUESTED or (stop_file is not None and stop_file.exists())


            def atomic_torch_save(obj, dest: Path) -> None:
                tmp = dest.with_name(dest.name + ".tmp")
                torch.save(obj, tmp)
                os.replace(tmp, dest)


            def discover_clips(data_dir: Path, max_samples: int, seed: int = 42) -> list[tuple[Path, str]]:
                items = []
                for p in sorted(data_dir.rglob("*")):
                    if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
                        continue
                    txt = p.with_suffix(".txt")
                    cap = txt.read_text(encoding="utf-8").strip() if txt.exists() else TRIGGER_WORD
                    items.append((p, cap or TRIGGER_WORD))
                if max_samples > 0 and len(items) > max_samples:
                    rng = random.Random(seed)
                    rng.shuffle(items)
                    items = items[:max_samples]
                return items


            def load_video_tensor(clip_path: Path) -> torch.Tensor:
                frames = list(iio.imiter(str(clip_path)))
                if not frames:
                    raise RuntimeError(f"Empty video clip: {clip_path}")
                idxs = np.linspace(0, len(frames) - 1, NUM_FRAMES, dtype=np.int64)
                resized = []
                for idx in idxs:
                    im = Image.fromarray(frames[int(idx)]).convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC)
                    resized.append(np.asarray(im, dtype=np.float32) / 127.5 - 1.0)
                arr = np.stack(resized, axis=0)  # (F, H, W, 3)
                return torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)  # (1, 3, F, H, W)


            def main():
                ap = argparse.ArgumentParser()
                ap.add_argument("--data-dir", default="./videos")
                ap.add_argument("--model", default=os.environ.get("BASE_MODEL_ID", DEFAULT_MODEL_ID))
                ap.add_argument("--out-dir", default=f"./output/{PROJECT_NAME}")
                ap.add_argument("--cache-dir", default="./cache_cpu_video")
                ap.add_argument("--epochs", type=int, default=EPOCHS)
                ap.add_argument("--max-steps", type=int, default=0)
                ap.add_argument("--max-samples", type=int, default=0)
                ap.add_argument("--save-every-steps", type=int, default=DEFAULT_SAVE_EVERY_STEPS)
                ap.add_argument("--resume", default="auto")
                ap.add_argument("--stop-file", default="")
                ap.add_argument("--cache-batch-size", type=int, default=0)
                ap.add_argument("--include-dupes", action="store_true")
                ap.add_argument("--bucketing", action="store_true")
                ap.add_argument("--min-snr-gamma", type=float, default=5.0)
                ap.add_argument("--noise-offset", type=float, default=0.035)
                ap.add_argument("--caption-dropout", type=float, default=0.10)
                ap.add_argument("--device", choices=["auto", "cpu", "cuda", "xpu", "mps"], default="auto")
                ap.add_argument("--threads", type=int, default=0)
                ap.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
                ap.add_argument("--no-bf16", action="store_true")
                args = ap.parse_args()

                for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                    sig = getattr(signal, sig_name, None)
                    if sig is not None:
                        try:
                            signal.signal(sig, _handle_stop_signal)
                        except Exception:
                            pass
                stop_file = Path(args.stop_file) if args.stop_file else None

                dev_req = (args.device or "auto").lower()
                if dev_req == "auto":
                    if torch.cuda.is_available():
                        device = torch.device("cuda")
                    elif hasattr(torch, "xpu") and torch.xpu.is_available():
                        device = torch.device("xpu")
                    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                        device = torch.device("mps")
                    else:
                        device = torch.device("cpu")
                else:
                    device = torch.device("cpu" if (dev_req == "cuda" and not torch.cuda.is_available()) else dev_req)

                logical = os.cpu_count() or 4
                threads = args.threads if args.threads > 0 else max(1, logical // 2)
                torch.set_num_threads(threads)
                isa = "UNKNOWN"
                try:
                    isa = str(torch.backends.cpu.get_cpu_capability())
                except Exception:
                    pass
                hw_bf16 = ("BF16" in isa.upper()) or ("AMX" in isa.upper())
                use_bf16 = False if (args.no_bf16 or args.precision == "fp32") else (True if (args.precision == "bf16" or device.type != "cpu") else hw_bf16)
                print(f"[CPU-VIDEO-TRAIN] PyTorch {torch.__version__} | device={device.type} | ISA={isa} (compute={'bf16' if use_bf16 else 'fp32'}) | {WIDTH}x{HEIGHT}x{NUM_FRAMES}@{TARGET_FPS}fps | threads={threads}", flush=True)

                clips = discover_clips(Path(args.data_dir), args.max_samples)
                if not clips:
                    raise RuntimeError(f"No video clips found under {args.data_dir}")

                cache_dir = Path(args.cache_dir)
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_files = []
                needed = []
                for cp, cap in clips:
                    sig = hashlib.sha256(f"{args.model}|{WIDTH}x{HEIGHT}x{NUM_FRAMES}|{cp.resolve()}|{cap}".encode("utf-8")).hexdigest()[:20]
                    cf = cache_dir / f"{sig}.pt"
                    cache_files.append(cf)
                    if not (cf.exists() and cf.stat().st_size > 0):
                        needed.append((cp, cap, cf))

                if needed:
                    print(f"[CPU-VIDEO-TRAIN] Phase 1 Cache: encoding {len(needed)}/{len(cache_files)} video clips...", flush=True)
                    model_id = args.model
                    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
                    {{vaeLoad.Replace("\n", "\n        ")}}
                    t_cache = time.perf_counter()
                    stopped_in_cache = False
                    with torch.no_grad():
                        for i, (cp, cap, cf) in enumerate(needed, 1):
                            if should_stop(stop_file):
                                stopped_in_cache = True
                                break
                            vt = load_video_tensor(cp).to(torch.bfloat16)
                            lat = vae.encode(vt).latent_dist.sample().to(torch.bfloat16)
                            toks = tokenizer(cap, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
                            emb = text_encoder(input_ids=toks.input_ids, attention_mask=toks.attention_mask)[0].to(torch.bfloat16)
                            atomic_torch_save({"latents": lat[0], "prompt_embeds": emb[0]}, cf)
                            if i % 2 == 0 or i == len(needed):
                                rate = i / max(0.001, time.perf_counter() - t_cache)
                                eta = max(0, len(needed) - i) / max(rate, 1e-6)
                                print(f"[CPU-VIDEO-TRAIN] Cached {i}/{len(needed)} clips ({rate:.2f} clip/s | ETA {fmt_eta(eta)})", flush=True)
                    del vae, text_encoder
                    gc.collect()
                    if stopped_in_cache:
                        print("[CPU-VIDEO-TRAIN] GRACEFUL STOP during Phase 1 caching — cached clips preserved.", flush=True)
                        return

                print(f"[CPU-VIDEO-TRAIN] Phase 2 Train: loading 3D transformer from {args.model}...", flush=True)
                {{ditLoad.Replace("\n", "\n    ")}}
                backbone.enable_gradient_checkpointing()
                lora_cfg = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, init_lora_weights="gaussian", target_modules=target_modules)
                model = get_peft_model(backbone, lora_cfg)
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-2)

                out_dir = Path(args.out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                state_path = out_dir / f"{PROJECT_NAME}_resume_state.pt"
                global_step = 0
                start_epoch = 0
                if args.resume and args.resume.lower() != "none":
                    rpath = state_path if args.resume.lower() == "auto" else Path(args.resume)
                    if rpath.exists() and rpath.suffix.lower() == ".pt":
                        st = torch.load(rpath, map_location="cpu", weights_only=False)
                        if int(st.get("rank", -1)) == LORA_RANK:
                            set_peft_model_state_dict(model, st["lora_state"])
                            optimizer.load_state_dict(st["optimizer_state"])
                            global_step = int(st.get("global_step", 0))
                            start_epoch = int(st.get("epoch", 0))
                            print(f"[CPU-VIDEO-TRAIN] Resumed from {rpath} -> step={global_step}, epoch={start_epoch + 1}", flush=True)

                def build_meta(step_n: int) -> dict:
                    return {
                        "modelspec.title": PROJECT_NAME,
                        "modelspec.architecture": "{{spec.ModelSpecArch}}",
                        "modelspec.trigger_phrase": TRIGGER_WORD,
                        "modelspec.resolution": f"{WIDTH}x{HEIGHT}x{NUM_FRAMES}@{TARGET_FPS}fps",
                        "ss_output_name": PROJECT_NAME,
                        "ss_sd_model_name": args.model,
                        "ss_base_model_version": "{{spec.HavenBaseModel}}",
                        "ss_network_dim": str(LORA_RANK),
                        "ss_network_alpha": str(LORA_ALPHA),
                        "ss_steps": str(step_n),
                        "ss_optimizer": "AdamW (Local CPU)",
                    }

                def save_vid_ckpt(tag: str, ep_num: int) -> Path:
                    ckpt = out_dir / f"{PROJECT_NAME}_{tag}.safetensors"
                    export_haven_lora_safetensors(model, ckpt, "diffusion_model", LORA_ALPHA, torch.bfloat16, build_meta(global_step))
                    atomic_torch_save(
                        {
                            "rank": LORA_RANK,
                            "global_step": global_step,
                            "epoch": ep_num,
                            "lora_state": {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()},
                            "optimizer_state": optimizer.state_dict(),
                            "latest_safetensors": str(ckpt),
                        },
                        state_path,
                    )
                    return ckpt

                start_step = global_step
                micro_step = 0
                ema_loss = None
                t0 = time.perf_counter()
                optimizer.zero_grad()
                interrupted = False
                last_epoch = start_epoch
                model = model.to(device)

                for epoch in range(start_epoch, args.epochs):
                    last_epoch = epoch
                    for cf in cache_files:
                        if should_stop(stop_file):
                            interrupted = True
                            break
                        try:
                            item = torch.load(cf, map_location="cpu", weights_only=True)
                        except Exception as ex:
                            print(f"[CPU-VIDEO-TRAIN] WARN: skipping corrupt cache file {cf.name}: {ex}", flush=True)
                            continue
                        latents = item["latents"].unsqueeze(0).to(device=device, dtype=torch.float32)
                        prompt_embeds = item["prompt_embeds"].unsqueeze(0).to(device=device, dtype=torch.float32)
                        noise = torch.randn_like(latents)
                        sigmas = torch.sigmoid(torch.randn((1,), device=device, dtype=torch.float32))
                        sv = sigmas.view(1, *([1] * (latents.ndim - 1)))
                        noisy = (1.0 - sv) * latents + sv * noise
                        target = noise - latents
                        timesteps = sigmas * 1000.0

                        amp_ctx = (
                            torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16)
                            if device.type == "cpu"
                            else torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)
                        )
                        with amp_ctx:
                            pred = model(hidden_states=noisy, timestep=timesteps, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
                            raw_loss = F.mse_loss(pred.float(), target.float())
                            loss = raw_loss / GRAD_ACCUM

                        loss.backward()
                        micro_step += 1
                        raw_val = float(raw_loss.detach().item())
                        ema_loss = raw_val if ema_loss is None else (0.95 * ema_loss + 0.05 * raw_val)
                        if micro_step % GRAD_ACCUM == 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                            optimizer.zero_grad()
                            global_step += 1
                            sps = max(1, global_step - start_step) / max(0.001, time.perf_counter() - t0)
                            print(f"[CPU-VIDEO-TRAIN] epoch={epoch + 1}/{args.epochs} step={global_step} loss={raw_val:.5f} ema={ema_loss:.5f} speed={sps:.4f} step/s", flush=True)
                            if args.save_every_steps > 0 and (global_step % args.save_every_steps == 0):
                                ckpt = save_vid_ckpt(f"step{global_step:06d}", epoch)
                                print(f"[CPU-VIDEO-TRAIN] Saved step checkpoint -> {ckpt}", flush=True)
                            if args.max_steps > 0 and global_step >= args.max_steps:
                                break
                            if should_stop(stop_file):
                                interrupted = True
                                break
                    if interrupted or (args.max_steps > 0 and global_step >= args.max_steps):
                        break

                if interrupted:
                    if global_step > 0:
                        ckpt = save_vid_ckpt(f"interrupted_step{global_step:06d}", last_epoch)
                        print(f"[CPU-VIDEO-TRAIN] GRACEFUL STOP! Saved interrupted Video LoRA -> {ckpt}", flush=True)
                    return

                final_path = out_dir / f"{PROJECT_NAME}.safetensors"
                export_haven_lora_safetensors(model, final_path, "diffusion_model", LORA_ALPHA, torch.bfloat16, build_meta(global_step))
                local_sidecar = Path(f"./{PROJECT_NAME}.json")
                if local_sidecar.exists():
                    shutil.copy2(local_sidecar, out_dir / f"{PROJECT_NAME}.json")
                print(f"[CPU-VIDEO-TRAIN] DONE! Saved Haven-native Video LoRA -> {final_path}", flush=True)


            if __name__ == "__main__":
                main()
            """;
    }
}
