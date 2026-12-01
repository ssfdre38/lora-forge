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
        converted[full_stem + suffix] = tensor.detach().to("cpu", dtype=dtype).contiguous()
        seen_stems.add(full_stem)

    alpha_scalar = torch.tensor(float(lora_alpha), dtype=torch.float32)
    for stem in sorted(seen_stems):
        converted[stem + ".alpha"] = alpha_scalar

    meta = dict(metadata)
    meta["alpha"] = str(lora_alpha)
    save_file(converted, str(out_path), metadata=meta)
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
        return new TrainingProfile
        {
            ProjectName = projectName,
            TriggerWord = trigger,
            Architecture = arch,
            Backend = backend,
            BaseModelId = spec.DefaultModelId,
            Resolution = spec.DefaultResolution,
            VideoFps = arch == BaseModelArch.Wan21 ? 16 : 24,
            VideoFrameCount = 49,
            BatchSize = isVideo ? 1 : 4,
            GradientAccumulation = isVideo ? 2 : 1,
            MixedPrecision = arch == BaseModelArch.Sd15 && backend == ComputeTarget.CudaSdScripts ? "fp16" : "bf16",
            NetworkDim = (arch == BaseModelArch.Flux1 || isVideo) ? 16 : 32,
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

        Dictionary<string, string> files = profile.Backend == ComputeTarget.CudaSdScripts
            ? EmitCudaBundle(profile, spec, totalSteps, estVram)
            : EmitCloudTpuBundle(profile, spec, totalSteps, estVram, replicas);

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

    /// <summary>Writes all emitted training scripts and configs into a target directory.</summary>
    public static void WritePlanToDirectory(TrainingPlan plan, string outputDir)
    {
        Directory.CreateDirectory(outputDir);
        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        foreach (var (name, content) in plan.EmittedFiles)
        {
            string normalized = content.Replace("\r\n", "\n");
            File.WriteAllText(Path.Combine(outputDir, name), normalized, utf8NoBom);
        }
    }

    private static Dictionary<string, string> EmitCudaBundle(TrainingProfile p, ArchSpec spec, int totalSteps, double estVramGb)
    {
        if (IsVideoArchitecture(p.Architecture))
        {
            return EmitVideoCudaBundle(p, spec, totalSteps, estVramGb);
        }

        string baseModel = string.IsNullOrWhiteSpace(p.BaseModelId) ? spec.DefaultModelId : p.BaseModelId;
        string safeTrigger = DatasetPrepEngine.SanitizeFolderToken(p.TriggerWord);
        string safeProject = DatasetPrepEngine.SanitizeFolderToken(p.ProjectName);
        int minBucket = Math.Max(256, p.Resolution / 2);
        int maxBucket = p.Resolution * 2;
        int warmup = Math.Min(p.WarmupSteps, Math.Max(10, totalSteps / 10));

        string toml = $"""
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
              python3 ./auto_caption.py --dir "./train/{{p.Repeats}}_{{safeTrigger}}" --manifest ./metadata.jsonl --trigger "{{p.TriggerWord}}"
            fi

            """
            : string.Empty;

        string sh;
        if (p.Architecture == BaseModelArch.Flux1)
        {
            string lrStr = p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture);
            sh = $$"""
                #!/usr/bin/env bash
                set -euo pipefail

                # LoRA Forge CUDA Training Runner ({{spec.DisplayName}})
                # Effective batch: {{p.BatchSize * p.GradientAccumulation}} | Total steps: {{totalSteps}}
                MODEL_PATH="${FLUX_MODEL_PATH:-{{baseModel}}}"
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
                  --mixed_precision="{{p.MixedPrecision}}" \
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
                set -euo pipefail

                # LoRA Forge CUDA Training Runner ({spec.DisplayName})
                # Effective batch: {p.BatchSize * p.GradientAccumulation} | Total steps: {totalSteps}
                MODEL_ID="{baseModel}"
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
                  --mixed_precision="{p.MixedPrecision}" \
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
        string runtimeVersion = ResolveTpuRuntimeVersion(p.TpuAcceleratorType);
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
            ? $"  if [ \"${{AUTO_CAPTION:-0}}\" = \"1\" ]; then pip install -q onnxruntime huggingface_hub && python3 auto_caption.py --dir ./train/images --manifest ./metadata.jsonl --trigger '{p.TriggerWord}'; fi &&\n"
            : string.Empty;

        string sidecarCopy = p.EmitHavenSidecar
            ? $"  cp -f ./{safeProject}.json ./output/{safeProject}/{safeProject}.json 2>/dev/null || true &&\n"
            : string.Empty;

        string provisionSh = $"""
            #!/usr/bin/env bash
            set -euo pipefail

            # LoRA Forge Cloud TPU Provisioner & Sync Script ({spec.DisplayName})
            PROJECT_ID="{p.GcpProjectId}"
            ZONE="{p.GcpZone}"
            TPU_NAME="lora-forge-{safeProject.ToLowerInvariant().Replace('_', '-')}"
            ACCEL_TYPE="{p.TpuAcceleratorType}"
            RUNTIME_VERSION="{runtimeVersion}"
            GCS_PREFIX="{p.GcsBucketUri.TrimEnd('/')}/{safeProject}"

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
        return $$"""
            #!/usr/bin/env python3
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

            MODEL_ID = os.environ.get("BASE_MODEL", "{{baseModel}}")
            DATA_DIR = os.environ.get("DATA_DIR", "./train/images")
            META_JSONL = os.environ.get("META_JSONL", "./metadata.jsonl")
            OUT_DIR = Path(os.environ.get("OUT_DIR", "./output/{{safeProject}}"))
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{p.TriggerWord.Replace("\"", "\\\"")}}"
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
                        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
                        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

                        pred = unet(noisy_latents, timesteps, enc_hidden).sample
                        loss = F.mse_loss(pred.float(), noise.float(), reduction="mean") / GRAD_ACCUM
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
        return $$"""
            #!/usr/bin/env python3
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

            MODEL_ID = os.environ.get("BASE_MODEL", "{{baseModel}}")
            DATA_DIR = os.environ.get("DATA_DIR", "./train/images")
            META_JSONL = os.environ.get("META_JSONL", "./metadata.jsonl")
            OUT_DIR = Path(os.environ.get("OUT_DIR", "./output/{{safeProject}}"))
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{p.TriggerWord.Replace("\"", "\\\"")}}"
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
                        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

                        pred = unet(
                            noisy_latents,
                            timesteps,
                            encoder_hidden_states=prompt_embeds,
                            added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": time_ids},
                        ).sample
                        loss = F.mse_loss(pred.float(), noise.float(), reduction="mean") / GRAD_ACCUM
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
        return $$"""
            #!/usr/bin/env python3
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

            MODEL_ID = os.environ.get("BASE_MODEL", "{{baseModel}}")
            DATA_DIR = os.environ.get("DATA_DIR", "./train/images")
            META_JSONL = os.environ.get("META_JSONL", "./metadata.jsonl")
            OUT_DIR = Path(os.environ.get("OUT_DIR", "./output/{{safeProject}}"))
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{p.TriggerWord.Replace("\"", "\\\"")}}"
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
        int fps = Math.Clamp(p.VideoFps, 8, 60);
        int frames = Math.Clamp(p.VideoFrameCount, 17, 161);
        int height = Math.Max(256, (p.Resolution / 16) * 16);
        int width = p.Architecture == BaseModelArch.Wan21 ? 832 : (int)(Math.Round(height * 16.0 / 9.0 / 16.0) * 16);
        if (width < height) width = height;
        int warmup = Math.Min(p.WarmupSteps, Math.Max(10, totalSteps / 10));
        string lrStr = p.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture);

        string toml = $"""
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
              python3 ./auto_caption_video.py --dir ./videos --manifest ./metadata.jsonl --trigger "{{p.TriggerWord}}"
            fi

            """
            : string.Empty;

        string sh;
        if (p.Architecture == BaseModelArch.Ltx2)
        {
            sh = $$"""
                #!/usr/bin/env bash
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
                accelerate launch --num_cpu_threads_per_process 4 --mixed_precision {{p.MixedPrecision}} \
                  musubi-tuner/src/musubi_tuner/{{spec.SdScriptsEntrypoint}} \
                  --dit "$DIT_PATH" \
                  --dataset_config ./dataset_video.toml \
                  --sdpa \
                  --mixed_precision {{p.MixedPrecision}} \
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
                accelerate launch --num_cpu_threads_per_process 4 --mixed_precision {{p.MixedPrecision}} \
                  musubi-tuner/src/musubi_tuner/{{spec.SdScriptsEntrypoint}} \
                  --task "$WAN_TASK" \
                  --dit "$DIT_PATH" \
                  --dataset_config ./dataset_video.toml \
                  --sdpa \
                  --mixed_precision {{p.MixedPrecision}} \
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
        string runtimeVersion = ResolveTpuRuntimeVersion(p.TpuAcceleratorType);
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
            ? $"  if [ \"${{AUTO_CAPTION:-0}}\" = \"1\" ]; then pip install -q onnxruntime huggingface_hub && python3 auto_caption_video.py --dir ./videos --manifest ./metadata.jsonl --trigger '{p.TriggerWord}'; fi &&\n"
            : string.Empty;

        string sidecarCopy = p.EmitHavenSidecar
            ? $"  cp -f ./{safeProject}.json ./output/{safeProject}/{safeProject}.json 2>/dev/null || true &&\n"
            : string.Empty;

        string provisionSh = $"""
            #!/usr/bin/env bash
            set -euo pipefail

            # LoRA Forge Video LoRA Cloud TPU Provisioner ({spec.DisplayName})
            PROJECT_ID="{p.GcpProjectId}"
            ZONE="{p.GcpZone}"
            TPU_NAME="lora-forge-{safeProject.ToLowerInvariant().Replace('_', '-')}"
            ACCEL_TYPE="{p.TpuAcceleratorType}"
            RUNTIME_VERSION="{runtimeVersion}"
            GCS_PREFIX="{p.GcsBucketUri.TrimEnd('/')}/{safeProject}"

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

        return $$"""
            #!/usr/bin/env python3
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

            MODEL_ID = os.environ.get("BASE_MODEL_ID", "{{baseModel}}")
            PROJECT_NAME = "{{safeProject}}"
            TRIGGER_WORD = "{{p.TriggerWord}}"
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
}
