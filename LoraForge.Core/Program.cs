// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Globalization;
using System.Text.Json;

namespace LoraForge.Core;

/// <summary>Headless CLI entrypoint for LoRA Forge dataset scanning, prep, auto-captioning, tag hygiene, config emission, Haven checks, and SafeTensors inspection.</summary>
public static class Program
{
    public static int Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            PrintUsage();
            return 0;
        }
        if (args[0] is "-v" or "--version" or "version")
        {
            PrintVersion();
            return 0;
        }
        if (args[0] is "--license" or "license")
        {
            PrintLicense();
            return 0;
        }

        string cmd = args[0].ToLowerInvariant();
        string[] rest = args.Skip(1).ToArray();

        try
        {
            return cmd switch
            {
                "scan" => RunScan(rest),
                "prep" => RunPrep(rest),
                "caption" => RunCaptionAsync(rest, forceWd14: false).GetAwaiter().GetResult(),
                "wd14" => RunCaptionAsync(rest, forceWd14: true).GetAwaiter().GetResult(),
                "video-scan" => RunVideoScanAsync(rest).GetAwaiter().GetResult(),
                "video-prep" => RunVideoPrepAsync(rest).GetAwaiter().GetResult(),
                "video-caption" => RunVideoCaptionAsync(rest).GetAwaiter().GetResult(),
                "tags" => RunTags(rest),
                "emit" => RunEmit(rest),
                "train-cpu" => RunTrainCpuAsync(rest).GetAwaiter().GetResult(),
                "inspect" => RunInspect(rest),
                "convert" => RunConvert(rest),
                "haven-check" => RunHavenCheckAsync(rest).GetAwaiter().GetResult(),
                "drives" or "storage" => RunDrives(rest),
                "serve" => RunServeAsync(rest).GetAwaiter().GetResult(),
                _ => UnknownCommand(cmd)
            };
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    private static int RunScan(string[] args)
    {
        if (args.Length == 0)
        {
            Console.Error.WriteLine("Usage: lora-forge scan <dataset_dir> [--res 512|1024] [--min-side 384] [--max-aspect 2.2] [--no-hash] [--near-dupes] [--hamming 6] [--no-index] [--json]");
            return 2;
        }

        string dir = args[0];
        int res = GetIntArg(args, "--res", 512);
        var opts = new DatasetScanOptions
        {
            TargetResolution = res,
            MinShortSide = GetIntArg(args, "--min-side", res >= 1024 ? 640 : 384),
            MaxAspectRatio = GetDoubleArg(args, "--max-aspect", 2.20),
            ComputeContentHashes = !HasFlag(args, "--no-hash"),
            ComputePerceptualHashes = HasFlag(args, "--near-dupes"),
            MaxNearDuplicateDistance = GetIntArg(args, "--hamming", 6),
            UsePersistentIndex = !HasFlag(args, "--no-index")
        };

        var report = DatasetScanner.Scan(dir, opts);
        if (HasFlag(args, "--json"))
        {
            var summary = new
            {
                report.RootDirectory,
                report.ScannedAtUtc,
                report.TotalFiles,
                report.StaticImageCount,
                report.CuratedCleanCount,
                report.AnimatedOrVideoCount,
                report.CorruptCount,
                report.DuplicateCount,
                report.NearDuplicateCount,
                report.LowResCount,
                report.ExtremeAspectCount,
                report.ImagesWithCaptions,
                report.TotalBytes,
                report.CleanBytes,
                report.IndexCacheHits,
                report.IndexCacheMisses,
                report.IndexFilePath,
                report.ExtensionCounts,
                report.BucketCounts,
                report.SubfolderCleanCounts
            };
            Console.WriteLine(JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }));
            return 0;
        }

        Console.WriteLine($"LoRA Forge Dataset Audit: {report.RootDirectory}");
        Console.WriteLine($"  Total Files         : {report.TotalFiles:N0} ({FormatSize(report.TotalBytes)})");
        Console.WriteLine($"  Static Images       : {report.StaticImageCount:N0} (Clean candidates: {report.CuratedCleanCount:N0}, {FormatSize(report.CleanBytes)})");
        Console.WriteLine($"  Animated / Video    : {report.AnimatedOrVideoCount:N0}");
        Console.WriteLine($"  Corrupt Headers     : {report.CorruptCount:N0}");
        Console.WriteLine($"  Duplicate Hashes    : {report.DuplicateCount:N0}");
        if (opts.ComputePerceptualHashes)
        {
            Console.WriteLine($"  Near-Dupes (dHash)  : {report.NearDuplicateCount:N0} (Hamming <= {opts.MaxNearDuplicateDistance})");
        }
        Console.WriteLine($"  Low-Res Outliers    : {report.LowResCount:N0} (<{opts.MinShortSide}px)");
        Console.WriteLine($"  Aspect Outliers     : {report.ExtremeAspectCount:N0} (>{opts.MaxAspectRatio:0.0}x)");
        Console.WriteLine($"  Captioned Images    : {report.ImagesWithCaptions:N0} / {report.StaticImageCount:N0}");
        if (opts.UsePersistentIndex)
        {
            Console.WriteLine($"  Index Cache         : {report.IndexCacheHits:N0} cached / {report.IndexCacheMisses:N0} hashed ({DatasetIndexStore.IndexFileName})");
        }

        if (report.BucketCounts.Count > 0)
        {
            Console.WriteLine("  Top Aspect Buckets  : " + string.Join(", ",
                report.BucketCounts.OrderByDescending(kv => kv.Value).Take(8).Select(kv => $"{kv.Key}:{kv.Value}")));
        }

        return 0;
    }

    private static int RunPrep(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: lora-forge prep <source_dir> <output_dir> [--trigger word] [--repeats 5] [--res 512] [--flat] [--hardlink] [--fallback \"tags\"] [--subfolder-tags] [--include-lowres] [--include-aspect] [--include-dupes] [--dry-run]");
            return 2;
        }

        string src = args[0];
        string dst = (args.Length >= 2 && !args[1].StartsWith("-", StringComparison.Ordinal))
            ? args[1]
            : GetStringArg(args, "--out", "");
        if (string.IsNullOrWhiteSpace(dst) || dst.StartsWith("-", StringComparison.Ordinal))
        {
            Console.Error.WriteLine("Missing output directory. Pass <output_dir> or --out <output_dir>.");
            return 2;
        }
        int res = GetIntArg(args, "--res", 512);
        var scanOpts = new DatasetScanOptions
        {
            TargetResolution = res,
            MinShortSide = GetIntArg(args, "--min-side", res >= 1024 ? 640 : 384),
            MaxAspectRatio = GetDoubleArg(args, "--max-aspect", 2.20),
            ComputePerceptualHashes = HasFlag(args, "--near-dupes"),
            MaxNearDuplicateDistance = GetIntArg(args, "--hamming", 6),
            UsePersistentIndex = !HasFlag(args, "--no-index")
        };
        var report = DatasetScanner.Scan(src, scanOpts);

        var prepOpts = new DatasetPrepOptions
        {
            SourceDirectory = src,
            OutputDirectory = dst,
            TriggerWord = GetStringArg(args, "--trigger", "concept_style"),
            Repeats = GetIntArg(args, "--repeats", 5),
            UseKohyaFolderLayout = !HasFlag(args, "--flat"),
            HardlinkWhenPossible = HasFlag(args, "--hardlink"),
            DefaultFallbackTags = GetStringArg(args, "--fallback", ""),
            NormalizeSubfolderTags = HasFlag(args, "--subfolder-tags"),
            IncludeLowResolution = HasFlag(args, "--include-lowres"),
            IncludeExtremeAspect = HasFlag(args, "--include-aspect"),
            IncludeDuplicates = HasFlag(args, "--include-dupes"),
            DryRun = HasFlag(args, "--dry-run")
        };

        var summary = DatasetPrepEngine.Prepare(report, prepOpts);
        Console.WriteLine(summary.DryRun ? "[DRY RUN] LoRA Forge Dataset Prep Summary:" : "LoRA Forge Dataset Prep Complete:");
        Console.WriteLine($"  Target Folder       : {summary.OutputTrainDirectory}");
        Console.WriteLine($"  Exported Images     : {summary.ExportedImages:N0} ({FormatSize(summary.ExportedBytes)}) [Hardlinked: {summary.HardlinkedImages:N0}, Copied: {summary.CopiedImages:N0}]");
        Console.WriteLine($"  Captions Preserved  : {summary.CaptionsPreserved:N0} | Synthesized: {summary.CaptionsWritten:N0}");
        Console.WriteLine($"  Skipped Outliers    : {summary.SkippedFiles:N0}");
        Console.WriteLine($"  Manifest JSONL      : {summary.ManifestPath}");
        return 0;
    }

    private static async Task<int> RunCaptionAsync(string[] args, bool forceWd14 = false)
    {
        if (HasFlag(args, "--list-models"))
        {
            string ep = GetStringArg(args, "--endpoint", "http://127.0.0.1:11434");
            string key = GetStringArg(args, "--api-key", "");
            var models = await AutoCaptioner.ListModelsAsync(ep, key).ConfigureAwait(false);
            Console.WriteLine($"Detected {models.Count} models on {ep}:");
            foreach (string m in models)
            {
                Console.WriteLine($"  {(AutoCaptioner.IsLikelyVisionModel(m) ? "[vision]" : "        ")} {m}");
            }
            return 0;
        }

        string engineArg = forceWd14 ? "wd14" : GetStringArg(args, "--engine", "vlm");
        CaptionEngine engine = engineArg.Equals("wd14", StringComparison.OrdinalIgnoreCase) ||
                               engineArg.Equals("onnx", StringComparison.OrdinalIgnoreCase)
            ? CaptionEngine.Wd14Onnx
            : CaptionEngine.VisionLlm;

        string testImage = GetStringArg(args, "--test-image", "");
        if (args.Length < 1 && string.IsNullOrWhiteSpace(testImage))
        {
            Console.Error.WriteLine("Usage: lora-forge caption <dataset_dir> [--engine wd14|vlm] [--wd14-model swinv2|vit|convnext|eva02|<repo>] [--threshold 0.35] [--char-threshold 0.75] [--include-rating] [--exclude-tags \"a,b\"] [--max-tags 45] [--endpoint http://127.0.0.1:11434] [--model auto|<name>] [--style booru|natural|concept] [--prompt \"...\"] [--trigger word] [--concurrency 1] [--max 0] [--max-edge 512] [--overwrite] [--include-dupes] [--skip-near-dupes] [--no-index] [--allow-refusals] [--test-image <img_path>] [--list-models]");
            return 2;
        }

        CaptionStyle style = GetStringArg(args, "--style", "booru").ToLowerInvariant() switch
        {
            "natural" or "flux" or "prose" => CaptionStyle.NaturalLanguage,
            "concept" or "style" => CaptionStyle.ConceptFocus,
            _ => CaptionStyle.BooruTags
        };
        string customPrompt = GetStringArg(args, "--prompt", "");

        string dirArg = !string.IsNullOrWhiteSpace(testImage)
            ? (Path.GetDirectoryName(Path.GetFullPath(testImage)) ?? ".")
            : args[0];

        var opts = new AutoCaptionOptions
        {
            DatasetDirectory = dirArg,
            Engine = engine,
            EndpointUrl = GetStringArg(args, "--endpoint", "http://127.0.0.1:11434"),
            ModelName = GetStringArg(args, "--model", "auto"),
            ApiKey = GetStringArg(args, "--api-key", ""),
            TriggerWord = GetStringArg(args, "--trigger", ""),
            Style = style,
            Prompt = string.IsNullOrWhiteSpace(customPrompt) ? AutoCaptioner.GetPresetPrompt(style) : customPrompt,
            Wd14ModelId = GetStringArg(args, "--wd14-model", Wd14Tagger.DefaultModelId),
            Wd14Threshold = GetDoubleArg(args, "--threshold", 0.35),
            Wd14CharacterThreshold = GetDoubleArg(args, "--char-threshold", 0.75),
            Wd14IncludeRating = HasFlag(args, "--include-rating"),
            Wd14ExcludeTags = GetStringArg(args, "--exclude-tags", ""),
            MaxTagCount = GetIntArg(args, "--max-tags", 45),
            MaxConcurrency = GetIntArg(args, "--concurrency", 1),
            MaxImages = GetIntArg(args, "--max", 0),
            MaxVisionEdge = GetIntArg(args, "--max-edge", 512),
            OllamaNumCtx = GetIntArg(args, "--num-ctx", 2048),
            OverwriteExisting = HasFlag(args, "--overwrite"),
            SkipDuplicates = !HasFlag(args, "--include-dupes"),
            SkipNearDuplicates = HasFlag(args, "--skip-near-dupes"),
            UsePersistentIndex = !HasFlag(args, "--no-index"),
            RejectRefusals = !HasFlag(args, "--allow-refusals")
        };

        if (!string.IsNullOrWhiteSpace(testImage))
        {
            var status = new Progress<string>(m => Console.WriteLine($"  [wd14] {m}"));
            var single = opts.Engine == CaptionEngine.Wd14Onnx
                ? await Wd14Tagger.TestSingleImageAsync(testImage, opts, status).ConfigureAwait(false)
                : await AutoCaptioner.TestSingleImageAsync(testImage, opts).ConfigureAwait(false);
            Console.WriteLine($"Single-Image Caption Test ({single.ResolvedModelName}, {single.ElapsedMilliseconds} ms):");
            Console.WriteLine($"  Refusal : {single.WasRefusal}");
            Console.WriteLine($"  Caption : {single.NormalizedCaption}");
            Console.WriteLine($"  Raw     : {single.RawOutput}");
            return 0;
        }

        Console.WriteLine($"LoRA Forge Batch Auto-Captioner: {Path.GetFullPath(opts.DatasetDirectory)}");
        if (opts.Engine == CaptionEngine.Wd14Onnx)
        {
            Console.WriteLine($"  Engine / Model      : Local WD14 ONNX ({Wd14Tagger.ResolveModelId(opts.Wd14ModelId)} | th={opts.Wd14Threshold:0.00} | char={opts.Wd14CharacterThreshold:0.00})");
        }
        else
        {
            Console.WriteLine($"  Endpoint / Model    : {opts.EndpointUrl} ({opts.ModelName}) | Style: {opts.Style}");
        }

        var progress = new Progress<(int Done, int Total, string File)>(p =>
        {
            if (p.Total <= 0)
            {
                Console.WriteLine($"  Status              : {p.File}");
            }
            else if (p.Done == p.Total || p.Done % 25 == 0 || p.Done <= 5)
            {
                Console.WriteLine($"  Progress            : {p.Done:N0} / {p.Total:N0} ({p.File})");
            }
        });

        var summary = opts.Engine == CaptionEngine.Wd14Onnx
            ? await Wd14Tagger.TagDirectoryAsync(opts, progress).ConfigureAwait(false)
            : await AutoCaptioner.CaptionDirectoryAsync(opts, progress).ConfigureAwait(false);

        if (!string.IsNullOrWhiteSpace(summary.ResolvedModelName))
        {
            Console.WriteLine($"  Resolved Model      : {summary.ResolvedModelName}");
        }
        if (!string.IsNullOrWhiteSpace(summary.AbortedReason))
        {
            Console.Error.WriteLine($"  [STOPPED EARLY] {summary.AbortedReason}");
        }
        Console.WriteLine($"Captioning complete: {summary.CaptionedCount:N0} written, {summary.SkippedExistingCount:N0} existing, {summary.SkippedDuplicateCount:N0} dupes skipped, {summary.RefusedCount:N0} refused, {summary.FailedCount:N0} failed | index hits: {summary.IndexCacheHits:N0} | JSONL sync: {(summary.MetadataJsonlSynced ? "Yes" : "N/A")}");
        foreach (string err in summary.Errors.Take(10))
        {
            Console.Error.WriteLine($"  [err] {err}");
        }
        return summary.FailedCount > 0 && summary.CaptionedCount == 0 ? 1 : 0;
    }

    private static int RunTags(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: lora-forge tags <dataset_dir> [--top 30] [--prepend word] [--strip \"a,b\"] [--strip-noise] [--replace \"old=new;c=d\"] [--spaces] [--no-dedupe] [--dry-run]");
            return 2;
        }

        string dir = args[0];
        string prepend = GetStringArg(args, "--prepend", "");
        string stripRaw = GetStringArg(args, "--strip", "");
        bool stripNoise = HasFlag(args, "--strip-noise");
        string replaceRaw = GetStringArg(args, "--replace", "");
        bool spaces = HasFlag(args, "--spaces");
        bool mutate = !string.IsNullOrWhiteSpace(prepend) || !string.IsNullOrWhiteSpace(stripRaw) || stripNoise || !string.IsNullOrWhiteSpace(replaceRaw) || spaces;

        if (!mutate)
        {
            int top = GetIntArg(args, "--top", 25);
            var report = CaptionCurator.Analyze(dir, top);
            Console.WriteLine($"LoRA Forge Tag Analytics: {report.RootDirectory}");
            Console.WriteLine($"  Caption Files       : {report.CaptionFileCount:N0} (Empty: {report.EmptyCaptionCount:N0})");
            Console.WriteLine($"  Unique Tags         : {report.UniqueTagCount:N0} ({report.TotalTagOccurrences:N0} total occurrences)");
            if (report.DetectedNoiseTags.Count > 0)
            {
                Console.WriteLine("  Detected Noise Tags : " + string.Join(", ",
                    report.DetectedNoiseTags.Select(t => $"{t.Tag}({t.Count})")));
            }
            Console.WriteLine($"  Top {Math.Min(top, report.TopTags.Count)} Tags:");
            foreach (var item in report.TopTags)
            {
                Console.WriteLine($"    {item.Tag,-32} {item.Count,6:N0}  ({item.CoveragePercent,5:0.0}%)");
            }
            return 0;
        }

        var stripList = new List<string>(CaptionCurator.ParseTags(stripRaw));
        if (stripNoise)
        {
            stripList.AddRange(CaptionCurator.DefaultNoiseTags);
        }

        var replaceMap = ParseReplacePairs(replaceRaw);
        var summary = CaptionCurator.ApplyMutations(new TagMutationOptions
        {
            RootDirectory = dir,
            EnsureTriggerPrefix = prepend,
            StripTags = stripList,
            ReplaceTags = replaceMap,
            ReplaceUnderscoresWithSpaces = spaces,
            DeduplicateTags = !HasFlag(args, "--no-dedupe"),
            SyncMetadataJsonl = !HasFlag(args, "--no-sync"),
            DryRun = HasFlag(args, "--dry-run")
        });

        Console.WriteLine(summary.DryRun ? "[DRY RUN] LoRA Forge Tag Hygiene Summary:" : "LoRA Forge Tag Hygiene Complete:");
        Console.WriteLine($"  Captions Scanned    : {summary.FilesScanned:N0} | Modified: {summary.FilesModified:N0}");
        Console.WriteLine($"  Removed / Replaced  : {summary.TagsRemoved:N0} removed | {summary.TagsReplaced:N0} replaced | {summary.TriggersPrepended:N0} triggers prepended");
        Console.WriteLine($"  metadata.jsonl Sync : {(summary.MetadataJsonlSynced ? "Updated" : "N/A")}");
        return 0;
    }

    private static int RunEmit(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: lora-forge emit <output_dir> [--profile project.loraforge.json] [--name my_lora] [--trigger concept] [--arch sd15|sdxl|ponyxl|flux1] [--backend cuda|tpu] [--images 200] [--tpu-type v6e-4]");
            return 2;
        }

        string outDir = args[0];
        string profilePath = GetStringArg(args, "--profile", "");
        TrainingProfile profile;

        if (!string.IsNullOrWhiteSpace(profilePath))
        {
            profile = ProjectProfileStore.Load(profilePath).Training;
        }
        else
        {
            BaseModelArch arch = GetStringArg(args, "--arch", "sdxl").ToLowerInvariant() switch
            {
                "sd15" => BaseModelArch.Sd15,
                "pony" or "ponyxl" => BaseModelArch.PonyXl,
                "flux" or "flux1" => BaseModelArch.Flux1,
                "wan21" or "wan2.1" or "wan" => BaseModelArch.Wan21,
                "wan22" or "wan2.2" => BaseModelArch.Wan22,
                "ltx" or "ltx2" or "ltx2.3" or "ltx2.5" => BaseModelArch.Ltx2,
                _ => BaseModelArch.Sdxl
            };

            ComputeTarget backend = GetStringArg(args, "--backend", "cuda").ToLowerInvariant() switch
            {
                "tpu" or "xla" => ComputeTarget.CloudTpuXla,
                "cpu" or "local" or "local-cpu" => ComputeTarget.LocalCpu,
                _ => ComputeTarget.CudaSdScripts
            };

            var defaults = TrainingConfigEmitter.CreateDefaultProfile(
                arch,
                backend,
                GetStringArg(args, "--name", "lora_model_v1"),
                GetStringArg(args, "--trigger", "concept_style"));

            profile = defaults with
            {
                BaseModelId = GetStringArg(args, "--base-model", defaults.BaseModelId),
                ImageCount = GetIntArg(args, "--images", 200),
                Epochs = GetIntArg(args, "--epochs", 10),
                Repeats = GetIntArg(args, "--repeats", 5),
                BatchSize = GetIntArg(args, "--batch", defaults.BatchSize),
                GradientAccumulation = GetIntArg(args, "--grad-accum", defaults.GradientAccumulation),
                NetworkDim = GetIntArg(args, "--rank", defaults.NetworkDim),
                NetworkAlpha = GetIntArg(args, "--alpha", defaults.NetworkAlpha),
                Resolution = GetIntArg(args, "--res", defaults.Resolution),
                VideoFps = GetIntArg(args, "--fps", defaults.VideoFps),
                VideoFrameCount = GetIntArg(args, "--frames", defaults.VideoFrameCount),
                UnetLearningRate = GetDoubleArg(args, "--lr", defaults.UnetLearningRate),
                TextEncoderLearningRate = GetDoubleArg(args, "--te-lr", defaults.TextEncoderLearningRate),
                GcpProjectId = GetStringArg(args, "--gcp-project", defaults.GcpProjectId),
                GcpZone = GetStringArg(args, "--gcp-zone", defaults.GcpZone),
                GcsBucketUri = GetStringArg(args, "--gcs-bucket", defaults.GcsBucketUri),
                TpuAcceleratorType = GetStringArg(args, "--tpu-type", defaults.TpuAcceleratorType),
                UseSpotTpu = !HasFlag(args, "--no-spot"),
                EmitCloudAutoCaptioner = !HasFlag(args, "--no-autocap"),
                EmitHavenSidecar = !HasFlag(args, "--no-sidecar")
            };
        }

        TrainingPlan plan = TrainingConfigEmitter.BuildPlan(profile);
        TrainingConfigEmitter.WritePlanToDirectory(plan, outDir);

        Console.WriteLine($"Emitted {plan.EmittedFiles.Count} files to {Path.GetFullPath(outDir)}:");
        Console.WriteLine($"  Schedule: {plan.TotalSteps:N0} total steps ({plan.StepsPerEpoch:N0}/epoch, eff. batch {plan.EffectiveBatchSize}) | Est. ~{plan.EstimatedVramGb:0.0} GB VRAM");
        foreach (string f in plan.EmittedFiles.Keys) Console.WriteLine($"  - {f}");
        return 0;
    }

    private static int RunInspect(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: lora-forge inspect <model.safetensors> [--write-sidecar] [--trigger word] [--base-model label]");
            return 2;
        }

        SafeTensorsInspection info = SafeTensorsInspector.Inspect(args[0]);
        Console.WriteLine($"SafeTensors Inspection: {Path.GetFileName(info.FilePath)}");
        Console.WriteLine($"  Size / Tensors      : {FormatSize(info.FileSizeBytes)} | {info.TensorCount:N0} tensors ({FormatSize(info.TotalTensorBytes)})");
        Console.WriteLine($"  Detected Arch       : {info.DetectedArchitecture ?? "Unknown"}");
        Console.WriteLine($"  Rank / Alpha / Wt   : dim={info.InferredRank?.ToString() ?? "?"} | alpha={info.NetworkAlpha?.ToString("0.##", CultureInfo.InvariantCulture) ?? "?"} | rec_weight={info.RecommendedWeight:0.00}");
        Console.WriteLine($"  Output Name         : {info.OutputName ?? "N/A"}");
        Console.WriteLine($"  Base Model          : {info.BaseModelName ?? info.BaseModelVersion ?? "N/A"}");
        Console.WriteLine($"  Steps / Optimizer   : {info.Steps ?? "N/A"} | {info.Optimizer ?? "N/A"}");
        Console.WriteLine($"  Triggers            : {(info.Triggers.Count > 0 ? string.Join(", ", info.Triggers) : "None")}");
        if (info.TopTags.Count > 0)
        {
            Console.WriteLine($"  Top Tags            : {string.Join(", ", info.TopTags.Take(6))}");
        }
        Console.WriteLine($"  Sibling Sidecar     : {info.SidecarPath ?? "None"}");

        foreach (string warn in info.CompatibilityWarnings)
        {
            Console.WriteLine($"  [WARN] {warn}");
        }

        if (HasFlag(args, "--write-sidecar"))
        {
            string written = SafeTensorsInspector.WriteHavenSidecar(
                info,
                GetStringArg(args, "--trigger", ""),
                GetStringArg(args, "--base-model", ""));
            Console.WriteLine($"  Wrote Haven Sidecar : {written}");
        }
        return 0;
    }

    private static int RunConvert(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: lora-forge convert <input.safetensors> <output.safetensors> [--arch sd15|sdxl|ponyxl|flux1] [--alpha 16] [--trigger word] [--no-sidecar]");
            return 2;
        }

        double alphaArg = GetDoubleArg(args, "--alpha", -1);
        var summary = SafeTensorsConverter.ConvertToHaven(new SafeTensorsConversionOptions
        {
            InputPath = args[0],
            OutputPath = args[1],
            TargetArchitecture = GetStringArg(args, "--arch", ""),
            OverrideAlpha = alphaArg > 0 ? alphaArg : null,
            TriggerWord = GetStringArg(args, "--trigger", ""),
            WriteHavenSidecar = !HasFlag(args, "--no-sidecar")
        });

        Console.WriteLine($"Converted SafeTensors LoRA for Haven Diffusion ({summary.TargetArchitecture}):");
        Console.WriteLine($"  Output File         : {summary.OutputPath} ({FormatSize(summary.OutputFileBytes)})");
        Console.WriteLine($"  Output Tensors      : {summary.TotalOutputTensors:N0} ({summary.RenamedTensors:N0} renamed, {summary.InjectedAlphaScalars:N0} .alpha scalars injected @ alpha={summary.EffectiveAlpha:0.##})");
        if (!string.IsNullOrEmpty(summary.SidecarPath))
        {
            Console.WriteLine($"  Haven Sidecar       : {summary.SidecarPath}");
        }
        return 0;
    }

    private static async Task<int> RunHavenCheckAsync(string[] args)
    {
        string url = GetStringArg(args, "--url", "http://127.0.0.1:1234");
        var snap = await HavenBridgeClient.ProbeTelemetryAsync(url).ConfigureAwait(false);
        if (!snap.IsReachable)
        {
            Console.Error.WriteLine($"Haven Diffusion unreachable at {snap.ServerUrl}: {snap.ErrorMessage}");
            return 1;
        }

        Console.WriteLine($"Haven Diffusion Online: {snap.ServerUrl}");
        Console.WriteLine($"  Active Checkpoint   : {snap.ActiveModel ?? "N/A"} ({snap.ActiveArchitecture ?? "?"})");
        int compatCount = snap.DiscoveredLoras.Count(l => l.Compatible == true);
        string compatNote = snap.DiscoveredLoras.Any(l => l.Compatible.HasValue)
            ? $" ({compatCount:N0} compatible)"
            : "";
        Console.WriteLine($"  Discovered LoRAs    : {snap.DiscoveredLoras.Count:N0}{compatNote}");
        foreach (var l in snap.DiscoveredLoras)
        {
            string trigs = l.Triggers.Count > 0 ? string.Join(", ", l.Triggers) : "none";
            string archLabel = l.BaseArch ?? "?";
            string compatTag = l.Compatible == false ? " [mismatch]" : "";
            Console.WriteLine($"    - {l.Name,-34} [{archLabel,-5}] wt={l.RecommendedWeight:0.00} triggers=({trigs}){compatTag}");
        }
        return 0;
    }

    public static Dictionary<string, string> ParseReplacePairs(string raw)
    {
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(raw)) return map;
        foreach (string pair in raw.Split([';', '\r', '\n', ','], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int eq = pair.IndexOf('=');
            if (eq > 0)
            {
                string k = pair[..eq].Trim();
                string v = pair[(eq + 1)..].Trim();
                if (k.Length > 0) map[k] = v;
            }
        }
        return map;
    }

    private static async Task<int> RunVideoScanAsync(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: lora-forge video-scan <dir> [--min-side 320] [--min-sec 0.8] [--max-sec 60] [--no-ffprobe] [--no-hash] [--json]");
            return 2;
        }

        var report = await VideoDatasetEngine.ScanAsync(args[0], new VideoScanOptions
        {
            MinShortSide = GetIntArg(args, "--min-side", 320),
            MinDurationSeconds = GetDoubleArg(args, "--min-sec", 0.8),
            MaxDurationSeconds = GetDoubleArg(args, "--max-sec", 60.0),
            UseFfprobe = !HasFlag(args, "--no-ffprobe"),
            ComputeContentHashes = !HasFlag(args, "--no-hash")
        }).ConfigureAwait(false);

        if (HasFlag(args, "--json"))
        {
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                report.RootDirectory,
                report.UsedFfprobe,
                report.TotalClips,
                report.CleanClipCount,
                report.CorruptCount,
                report.DuplicateCount,
                report.LowResCount,
                report.TooShortCount,
                report.TooLongCount,
                report.ClipsWithCaptions,
                report.TotalDurationSeconds,
                report.ExtensionCounts
            }, new JsonSerializerOptions { WriteIndented = true }));
            return 0;
        }

        Console.WriteLine($"LoRA Forge Video Audit: {report.RootDirectory} ({(report.UsedFfprobe ? "ffprobe" : "header-only")})");
        Console.WriteLine($"  Total Clips         : {report.TotalClips:N0} ({FormatSize(report.TotalBytes)}, {report.TotalDurationSeconds / 60.0:F1} min)");
        Console.WriteLine($"  Clean Candidates    : {report.CleanClipCount:N0} ({FormatSize(report.CleanBytes)})");
        Console.WriteLine($"  Duplicates / Corrupt: {report.DuplicateCount:N0} dupes | {report.CorruptCount:N0} corrupt");
        Console.WriteLine($"  Outliers            : {report.LowResCount:N0} low-res | {report.TooShortCount:N0} too-short | {report.TooLongCount:N0} too-long");
        Console.WriteLine($"  Captioned Clips     : {report.ClipsWithCaptions:N0} / {report.TotalClips:N0}");
        return 0;
    }

    private static async Task<int> RunVideoPrepAsync(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: lora-forge video-prep <src_dir> <dst_dir> [--trigger word] [--width 832] [--height 480] [--fps 16] [--frames 49] [--no-transcode] [--keep-audio] [--dry-run]");
            return 2;
        }

        string dstDir = !args[1].StartsWith("-", StringComparison.Ordinal)
            ? args[1]
            : GetStringArg(args, "--out", "");
        if (string.IsNullOrWhiteSpace(dstDir) || dstDir.StartsWith("-", StringComparison.Ordinal))
        {
            Console.Error.WriteLine("Missing output directory. Pass <dst_dir> or --out <dst_dir>.");
            return 2;
        }

        var report = await VideoDatasetEngine.ScanAsync(args[0]).ConfigureAwait(false);
        var summary = await VideoDatasetEngine.PrepareAsync(report, new VideoPrepOptions
        {
            SourceDirectory = args[0],
            OutputDirectory = dstDir,
            TriggerWord = GetStringArg(args, "--trigger", "motion_style"),
            TargetWidth = GetIntArg(args, "--width", 832),
            TargetHeight = GetIntArg(args, "--height", 480),
            TargetFps = GetIntArg(args, "--fps", 16),
            TargetFrameCount = GetIntArg(args, "--frames", 49),
            TranscodeWithFfmpeg = !HasFlag(args, "--no-transcode"),
            StripAudio = !HasFlag(args, "--keep-audio"),
            DryRun = HasFlag(args, "--dry-run")
        }).ConfigureAwait(false);

        Console.WriteLine(summary.DryRun ? "[DRY RUN] Video Prep Summary:" : "Video Dataset Prep Complete:");
        Console.WriteLine($"  Output Videos       : {summary.OutputVideoDirectory}");
        Console.WriteLine($"  Exported Clips      : {summary.ExportedClips:N0} (Transcoded: {summary.TranscodedClips:N0}, Hardlinked: {summary.HardlinkedClips:N0}, Copied: {summary.CopiedClips:N0})");
        Console.WriteLine($"  Captions            : {summary.CaptionsPreserved:N0} preserved | {summary.CaptionsWritten:N0} written");
        Console.WriteLine($"  Manifest / TOML     : {summary.ManifestPath} | {summary.MusubiTomlPath}");
        return summary.FailedClips > 0 && summary.ExportedClips == 0 ? 1 : 0;
    }

    private static async Task<int> RunVideoCaptionAsync(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: lora-forge video-caption <dir> [--engine wd14|vlm] [--wd14-model swinv2|vit|convnext|eva02] [--keyframes 3] [--trigger word] [--threshold 0.35] [--max 0] [--overwrite]");
            return 2;
        }

        string engArg = GetStringArg(args, "--engine", "wd14");
        var summary = await VideoDatasetEngine.CaptionVideosAsync(new VideoCaptionOptions
        {
            DatasetDirectory = args[0],
            Engine = engArg.Equals("vlm", StringComparison.OrdinalIgnoreCase) ? CaptionEngine.VisionLlm : CaptionEngine.Wd14Onnx,
            TriggerWord = GetStringArg(args, "--trigger", ""),
            KeyframesPerClip = GetIntArg(args, "--keyframes", 3),
            Wd14ModelId = GetStringArg(args, "--wd14-model", Wd14Tagger.DefaultModelId),
            Wd14Threshold = GetDoubleArg(args, "--threshold", 0.35),
            EndpointUrl = GetStringArg(args, "--endpoint", "http://127.0.0.1:11434"),
            ModelName = GetStringArg(args, "--model", "auto"),
            OverwriteExisting = HasFlag(args, "--overwrite"),
            MaxClips = GetIntArg(args, "--max", 0)
        }).ConfigureAwait(false);

        Console.WriteLine($"Video Captioning Complete ({summary.ResolvedModelName}): {summary.CaptionedCount:N0} written, {summary.SkippedExistingCount:N0} existing, {summary.SkippedDuplicateCount:N0} dupes skipped, {summary.FailedCount:N0} failed.");
        return summary.FailedCount > 0 && summary.CaptionedCount == 0 ? 1 : 0;
    }

    private static async Task<int> RunTrainCpuAsync(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: lora-forge train-cpu <work_dir> --data <dataset_dir> [--arch sd15|sdxl|ponyxl|flux1|wan21|wan22|ltx2] [--name lora_v1] [--trigger word] [--base-model id_or_safetensors] [--res 512] [--rank 16] [--alpha 16] [--epochs 1] [--max-steps 0] [--max-samples 0] [--threads 0]");
            return 2;
        }

        string workDir = args[0];
        string dataDir = GetStringArg(args, "--data", "");
        if (string.IsNullOrWhiteSpace(dataDir))
        {
            Console.Error.WriteLine("Missing required --data <dataset_dir> argument.");
            return 2;
        }

        BaseModelArch arch = GetStringArg(args, "--arch", "sd15").ToLowerInvariant() switch
        {
            "sdxl" => BaseModelArch.Sdxl,
            "pony" or "ponyxl" => BaseModelArch.PonyXl,
            "flux" or "flux1" => BaseModelArch.Flux1,
            "wan21" or "wan2.1" or "wan" => BaseModelArch.Wan21,
            "wan22" or "wan2.2" => BaseModelArch.Wan22,
            "ltx" or "ltx2" => BaseModelArch.Ltx2,
            _ => BaseModelArch.Sd15
        };

        var defaults = TrainingConfigEmitter.CreateDefaultProfile(
            arch,
            ComputeTarget.LocalCpu,
            GetStringArg(args, "--name", "lora_cpu_v1"),
            GetStringArg(args, "--trigger", "concept_style"));

        var profile = defaults with
        {
            BaseModelId = GetStringArg(args, "--base-model", defaults.BaseModelId),
            Epochs = GetIntArg(args, "--epochs", 1),
            BatchSize = GetIntArg(args, "--batch", defaults.BatchSize),
            GradientAccumulation = GetIntArg(args, "--grad-accum", defaults.GradientAccumulation),
            Resolution = GetIntArg(args, "--res", defaults.Resolution),
            NetworkDim = GetIntArg(args, "--rank", defaults.NetworkDim),
            NetworkAlpha = GetIntArg(args, "--alpha", defaults.NetworkAlpha),
            UnetLearningRate = GetDoubleArg(args, "--lr", defaults.UnetLearningRate),
            VideoFps = GetIntArg(args, "--fps", defaults.VideoFps),
            VideoFrameCount = GetIntArg(args, "--frames", defaults.VideoFrameCount)
        };

        var log = new Progress<string>(line => Console.WriteLine(line));
        int defaultSaveEvery = TrainingConfigEmitter.IsVideoArchitecture(arch) ? 50 : 250;
        var res = await LocalCpuTrainer.RunTrainingAsync(
            profile,
            workDir,
            dataDir,
            maxSteps: GetIntArg(args, "--max-steps", 0),
            maxSamples: GetIntArg(args, "--max-samples", 0),
            threads: GetIntArg(args, "--threads", 0),
            log: log,
            saveEverySteps: GetIntArg(args, "--save-every-steps", defaultSaveEvery),
            resumeMode: GetStringArg(args, "--resume", "auto"),
            cacheBatchSize: GetIntArg(args, "--cache-batch", 0),
            includeDuplicates: HasFlag(args, "--include-dupes"),
            enableBucketing: HasFlag(args, "--bucketing"),
            minSnrGamma: GetDoubleArg(args, "--min-snr-gamma", 5.0),
            noiseOffset: GetDoubleArg(args, "--noise-offset", 0.035),
            captionDropout: GetDoubleArg(args, "--caption-dropout", 0.10),
            device: GetStringArg(args, "--device", "auto"),
            samplePrompt: GetStringArg(args, "--sample-prompt", ""),
            sampleSteps: GetIntArg(args, "--sample-steps", 12),
            sampleSeed: GetIntArg(args, "--sample-seed", 42)).ConfigureAwait(false);

        string savedLabel = res.OutputExists
            ? res.ExpectedOutputSafeTensors
            : (!string.IsNullOrEmpty(res.LatestCheckpointSafeTensors) ? res.LatestCheckpointSafeTensors : "no adapter saved");
        Console.WriteLine($"Local CPU Training finished (exit {res.ExitCode}, elapsed {res.Elapsed:hh\\:mm\\:ss}): {savedLabel}");
        return res.ExitCode;
    }

    private static async Task<int> RunServeAsync(string[] args)
    {
        if (HasFlag(args, "--list-ips"))
        {
            Console.WriteLine("Detected Bindable Network Addresses:");
            foreach (var addr in ServerConfigStore.EnumerateBindableAddresses())
            {
                Console.WriteLine($"  {addr.Address,-16} [{addr.Category,-8}] {addr.Label}");
            }
            Console.WriteLine($"Config file: {ServerConfigStore.GetDefaultConfigPath()}");
            return 0;
        }

        string? cliHost = HasFlag(args, "--host") ? GetStringArg(args, "--host", "") : null;
        int? cliPort = HasFlag(args, "--port") ? GetIntArg(args, "--port", 7865) : null;
        string? cliApiKey = HasFlag(args, "--api-key") ? GetStringArg(args, "--api-key", "") : null;
        bool allowInsecureRemote = HasFlag(args, "--allow-insecure-remote");
        bool saveConfig = HasFlag(args, "--save-config");
        bool openBrowser = HasFlag(args, "--open");

        LoraForgeServerConfig cfg = ServerConfigStore.ResolveEffective(cliHost, cliPort, cliApiKey, allowInsecureRemote);
        if (saveConfig)
        {
            string savedPath = ServerConfigStore.Save(cfg);
            Console.WriteLine($"[API] Saved server network settings -> {savedPath}");
        }

        using var server = new LoraForgeApiServer(new LoraForgeApiServerOptions
        {
            Host = cfg.Host,
            Port = cfg.Port,
            ApiKey = cfg.ApiKey,
            AllowInsecureRemote = cfg.AllowInsecureRemote
        });

        using var cts = new CancellationTokenSource();
        ConsoleCancelEventHandler handler = (_, e) =>
        {
            e.Cancel = true;
            Console.WriteLine("\n[API] Shutting down LoRA Forge API server gracefully...");
            cts.Cancel();
        };
        Console.CancelKeyPress += handler;
        try
        {
            server.Start(cts.Token);
            Console.WriteLine($"LoRA Forge Web Studio + HTTP REST/SSE Server listening on {server.BindHost}:{server.BoundPort}");
            foreach (string u in server.GetReachableUrls())
            {
                Console.WriteLine($"  Web UI : {u}");
            }
            Console.WriteLine($"  Config : {ServerConfigStore.GetDefaultConfigPath()}");
            Console.WriteLine($"  Auth   : {(string.IsNullOrWhiteSpace(cfg.ApiKey) ? "Disabled (loopback only)" : "Bearer token required")}");
            Console.WriteLine("  Routes : GET /, /api/health, /api/license, /api/fs/roots, /api/jobs, /api/jobs/{id}/events (SSE), /api/jobs/{id}/sample");
            Console.WriteLine("           POST /api/fs/browse, /api/scan, /api/video/scan, /api/tags/analyze, /api/tags/apply, /api/emit, /api/inspect, /api/convert, /api/haven/check, /api/haven/render");
            Console.WriteLine("           POST /api/jobs/prep, /api/jobs/wd14, /api/jobs/caption, /api/jobs/train-cpu, /api/jobs/video-caption, /api/jobs/video-prep, /api/jobs/{id}/stop");
            if (openBrowser)
            {
                try
                {
                    System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo
                    {
                        FileName = $"{server.BaseUrl}/",
                        UseShellExecute = true
                    });
                }
                catch { /* headless environments have no browser */ }
            }
            Console.WriteLine("Press Ctrl+C to stop.");
            try
            {
                await Task.Delay(Timeout.Infinite, cts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) { }
            await server.StopAsync().ConfigureAwait(false);
            return 0;
        }
        finally
        {
            Console.CancelKeyPress -= handler;
        }
    }

    private static int RunDrives(string[] args)
    {
        var roots = StorageBrowser.ListRoots();
        if (HasFlag(args, "--json"))
        {
            Console.WriteLine(JsonSerializer.Serialize(new { roots }, new JsonSerializerOptions
            {
                WriteIndented = true,
                PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower
            }));
            return 0;
        }

        Console.WriteLine("Detected Local & Network Storage Roots:");
        foreach (var r in roots)
        {
            string tag = r.IsNetwork ? "NETWORK" : r.Kind.ToUpperInvariant();
            string space = r.FreeBytes.HasValue && r.TotalBytes.HasValue
                ? $" ({FormatSize(r.FreeBytes.Value)} free / {FormatSize(r.TotalBytes.Value)})"
                : string.Empty;
            string status = r.IsReady ? string.Empty : " [OFFLINE]";
            string target = !string.IsNullOrWhiteSpace(r.RemoteTarget) ? $" -> {r.RemoteTarget}" : string.Empty;
            Console.WriteLine($"  {r.Path,-24} [{tag,-9}] {r.Label}{target}{space}{status}");
        }
        if (OperatingSystem.IsWindows())
        {
            Console.WriteLine("Tip: You can also pass any SMB UNC path directly (e.g. \\\\nas\\share\\datasets).");
        }
        return 0;
    }

    private static int UnknownCommand(string cmd)
    {
        Console.Error.WriteLine($"Unknown command '{cmd}'. Run --help for usage.");
        return 2;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("""
            LoRA Forge — Zero-Bloat Diffusion Dataset Prep, Tag Hygiene, Auto-Caption & Cloud Training CLI (.NET 10)
            Commands:
              scan        <dir> [--res 512|1024] [--min-side 384] [--max-aspect 2.2] [--no-hash] [--near-dupes] [--no-index] [--json]
              prep        <src> <dst> [--trigger word] [--repeats 5] [--res 512] [--flat] [--hardlink] [--near-dupes] [--no-index] [--dry-run]
              caption     <dir> [--engine wd14|vlm] [--wd14-model swinv2|vit|convnext|eva02] [--threshold 0.35] [--endpoint http://127.0.0.1:11434] [--model auto] [--trigger word] [--test-image <img_path>] [--overwrite]
              wd14        <dir> [--wd14-model swinv2|vit|convnext|eva02] [--threshold 0.35] [--char-threshold 0.75] [--include-rating] [--trigger word] [--test-image <img_path>] [--overwrite]
              video-scan  <dir> [--min-side 320] [--min-sec 0.8] [--max-sec 60] [--no-ffprobe] [--json]
              video-prep  <src> <dst> [--trigger word] [--width 832] [--height 480] [--fps 16] [--frames 49] [--no-transcode] [--dry-run]
              video-caption <dir> [--engine wd14|vlm] [--keyframes 3] [--trigger word] [--threshold 0.35] [--overwrite]
              tags        <dir> [--top 25] [--prepend word] [--strip "a,b"] [--strip-noise] [--replace "old=new"] [--spaces] [--dry-run]
              emit        <out_dir> [--profile file.loraforge.json] [--name lora_v1] [--arch sd15|sdxl|ponyxl|flux1|wan21|wan22|ltx2] [--backend cuda|tpu|cpu] [--fps 16] [--frames 49] [--tpu-type v6e-4]
              train-cpu   <work_dir> --data <dataset_dir> [--arch sd15|sdxl|ponyxl|flux1|wan21|wan22|ltx2] [--name lora_v1] [--trigger word] [--base-model id_or_path] [--max-steps 1000] [--save-every-steps 250] [--resume auto|none|path] [--device auto|cpu|cuda|xpu|mps] [--bucketing] [--min-snr-gamma 5.0] [--noise-offset 0.035] [--caption-dropout 0.10] [--sample-prompt "concept_style, portrait"] [--sample-steps 12] [--sample-seed 42] [--cache-batch 0] [--include-dupes] [--threads 0]
              inspect     <adapter.safetensors> [--write-sidecar] [--trigger word]
              convert     <in.safetensors> <out.safetensors> [--arch sd15|sdxl|ponyxl|flux1] [--alpha 16] [--trigger word]
              haven-check [--url http://127.0.0.1:1234]
              drives      [--json] (list local drives, mapped Windows network drives, active SMB shares & Linux NFS/CIFS mounts)
              serve       [--host 127.0.0.1|vpn_ip|0.0.0.0] [--port 7865] [--api-key secret] [--save-config] [--list-ips] [--open] [--allow-insecure-remote]
              --version   Show version and copyright metadata
              --license   Show AGPLv3 / Commercial / Resell license notices & source URL
            """);
    }

    private static void PrintVersion()
    {
        var asm = typeof(Program).Assembly;
        string ver = asm.GetName().Version?.ToString(3) ?? "0.4.3";
        Console.WriteLine($"LoRA Forge v{ver}");
        Console.WriteLine("Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.");
        Console.WriteLine("License: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial (run --license for details)");
        Console.WriteLine("Source : https://github.com/ssfdre38/lora-forge");
    }

    private static void PrintLicense()
    {
        PrintVersion();
        Console.WriteLine("""

            Multi-License Notice:
              1. GNU Affero General Public License v3.0 (AGPLv3) — see LICENSE.
                 Free for personal, academic, research, and AGPLv3-compliant open-source use
                 (including full Section 13 network-interaction Corresponding Source disclosure).
              2. LoRA Forge Commercial License — see COMMERCIAL_LICENSE.md.
                 Required for closed-source embedding, proprietary SaaS, or hosted APIs without AGPLv3 disclosure.
              3. LoRA Forge Resell, Marketplace & OEM Commercial License — see RESELL_COMMERCIAL_LICENSE.md.
                 Required for commercial redistribution, paid/metered agent-skill marketplaces, or white-label OEM bundles.

            User Outputs:
              Your datasets, generated captions, and trained LoRA .safetensors weights remain 100% yours
              with zero copyleft encumbrance.

            Commercial Licensing Contact: ssfdre38@gmail.com
            """);
    }

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => a.Equals(flag, StringComparison.OrdinalIgnoreCase));

    private static string GetStringArg(string[] args, string key, string fallback)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i].Equals(key, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
        }
        return fallback;
    }

    private static int GetIntArg(string[] args, string key, int fallback) =>
        int.TryParse(GetStringArg(args, key, ""), out int v) ? v : fallback;

    private static double GetDoubleArg(string[] args, string key, double fallback) =>
        double.TryParse(GetStringArg(args, key, ""), CultureInfo.InvariantCulture, out double v) ? v : fallback;

    public static string FormatSize(long bytes)
    {
        if (bytes >= 1024L * 1024 * 1024) return $"{bytes / (1024.0 * 1024 * 1024):0.00} GB";
        if (bytes >= 1024L * 1024) return $"{bytes / (1024.0 * 1024):0.00} MB";
        if (bytes >= 1024L) return $"{bytes / 1024.0:0.0} KB";
        return $"{bytes} B";
    }
}
