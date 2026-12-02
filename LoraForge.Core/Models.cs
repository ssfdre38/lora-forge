// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

namespace LoraForge.Core;

/// <summary>High-level classification of a scanned file in a candidate dataset folder.</summary>
public enum MediaKind
{
    StaticImage,
    AnimatedOrVideo,
    CaptionSidecar,
    Corrupt,
    Unsupported
}

/// <summary>Detected binary media container format based on file header magic bytes.</summary>
public enum MediaFormat
{
    Unknown,
    Png,
    Jpeg,
    WebP,
    Bmp,
    Gif,
    Mp4,
    WebM
}

/// <summary>Target diffusion model family for bucketing, defaults, and config emission.</summary>
public enum BaseModelArch
{
    Sd15,
    Sdxl,
    PonyXl,
    Flux1,
    Wan21,
    Wan22,
    Ltx2
}

/// <summary>Flags explaining why a video/animated clip is recommended for exclusion during video LoRA curation.</summary>
[Flags]
public enum VideoExclusionFlags
{
    None = 0,
    CorruptClip = 1 << 0,
    DuplicateHash = 1 << 1,
    LowResolution = 1 << 2,
    TooShort = 1 << 3,
    TooLong = 1 << 4,
    ExtremeAspectRatio = 1 << 5
}

/// <summary>Target training execution runtime.</summary>
public enum ComputeTarget
{
    CudaSdScripts,
    CloudTpuXla,
    LocalCpu
}

/// <summary>Flags explaining why an item is recommended for exclusion during dataset curation.</summary>
[Flags]
public enum ExclusionFlags
{
    None = 0,
    NonStaticMedia = 1 << 0,
    CorruptHeader = 1 << 1,
    DuplicateHash = 1 << 2,
    LowResolution = 1 << 3,
    ExtremeAspectRatio = 1 << 4,
    NearDuplicate = 1 << 5
}

/// <summary>Result returned by parsing binary image/video headers.</summary>
public readonly record struct HeaderProbeResult(
    MediaFormat Format,
    MediaKind Kind,
    int Width,
    int Height,
    bool IsAnimated,
    string? ErrorReason = null);

/// <summary>Controls how DatasetScanner evaluates images, duplicates, and aspect-ratio outliers.</summary>
public sealed record DatasetScanOptions
{
    public int TargetResolution { get; init; } = 512;
    public int MinShortSide { get; init; } = 384;
    public double MaxAspectRatio { get; init; } = 2.20;
    public int MinBucketResolution { get; init; } = 256;
    /// <summary>Maximum bucket dimension; when null or &lt;= 0, automatically scales to Math.Max(1024, TargetResolution * 2).</summary>
    public int? MaxBucketResolution { get; init; }
    public int BucketStep { get; init; } = 64;
    public bool ComputeContentHashes { get; init; } = true;
    public bool ComputePerceptualHashes { get; init; } = false;
    public int MaxNearDuplicateDistance { get; init; } = 6;
    /// <summary>Loads and updates a local .loraforge-index.json metadata/hash cache to skip re-hashing unchanged files.</summary>
    public bool UsePersistentIndex { get; init; } = true;

    public int EffectiveMaxBucketResolution =>
        MaxBucketResolution is > 0 ? MaxBucketResolution.Value : Math.Max(1024, TargetResolution * 2);
}

/// <summary>Metadata collected for a single file inside a dataset root.</summary>
public sealed record MediaEntry
{
    public required string FullPath { get; init; }
    public required string RelativePath { get; init; }
    public required string Subfolder { get; init; }
    public required long SizeBytes { get; init; }
    public required string Extension { get; init; }
    public required MediaFormat Format { get; init; }
    public required MediaKind Kind { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public string? Sha256 { get; init; }
    public string? DuplicateOf { get; init; }
    public ulong? PerceptualHash { get; init; }
    public string? NearDuplicateOf { get; init; }
    public bool HasCaption { get; init; }
    public string? CaptionPreview { get; init; }
    public string? BucketLabel { get; init; }
    public ExclusionFlags Flags { get; init; }

    public double AspectRatio => (Width > 0 && Height > 0)
        ? Math.Max((double)Width / Height, (double)Height / Width)
        : 0.0;

    public bool IsCleanCuratedCandidate => Kind == MediaKind.StaticImage && Flags == ExclusionFlags.None;
}

/// <summary>Aggregated audit report across an entire dataset folder tree.</summary>
public sealed record DatasetAuditReport
{
    public required string RootDirectory { get; init; }
    public required DateTimeOffset ScannedAtUtc { get; init; }
    public required DatasetScanOptions Options { get; init; }
    public int TotalFiles { get; init; }
    public int StaticImageCount { get; init; }
    public int CuratedCleanCount { get; init; }
    public int AnimatedOrVideoCount { get; init; }
    public int CorruptCount { get; init; }
    public int DuplicateCount { get; init; }
    public int NearDuplicateCount { get; init; }
    public int LowResCount { get; init; }
    public int ExtremeAspectCount { get; init; }
    public int CaptionSidecarCount { get; init; }
    public int ImagesWithCaptions { get; init; }
    public long TotalBytes { get; init; }
    public long CleanBytes { get; init; }
    public int IndexCacheHits { get; init; }
    public int IndexCacheMisses { get; init; }
    public string? IndexFilePath { get; init; }
    public IReadOnlyDictionary<string, int> ExtensionCounts { get; init; } = new Dictionary<string, int>();
    public IReadOnlyDictionary<string, int> BucketCounts { get; init; } = new Dictionary<string, int>();
    public IReadOnlyDictionary<string, int> SubfolderCleanCounts { get; init; } = new Dictionary<string, int>();
    public IReadOnlyList<MediaEntry> Entries { get; init; } = Array.Empty<MediaEntry>();
}

/// <summary>Options controlling non-destructive curation, export layout, and caption synthesis.</summary>
public sealed record DatasetPrepOptions
{
    public required string SourceDirectory { get; init; }
    public required string OutputDirectory { get; init; }
    public string TriggerWord { get; init; } = "subject_style";
    public int Repeats { get; init; } = 5;
    public bool IncludeLowResolution { get; init; }
    public bool IncludeExtremeAspect { get; init; }
    public bool IncludeDuplicates { get; init; }
    public bool IncludeNearDuplicates { get; init; }
    public bool UseKohyaFolderLayout { get; init; } = true;
    public bool PreserveExistingCaptions { get; init; } = true;
    public string DefaultFallbackTags { get; init; } = "";
    public bool NormalizeSubfolderTags { get; init; } = false;
    public bool HardlinkWhenPossible { get; init; } = false;
    public bool DryRun { get; init; } = false;
}

/// <summary>Summary produced after running DatasetPrepEngine.</summary>
public sealed record DatasetPrepSummary
{
    public required string OutputTrainDirectory { get; init; }
    public int ExportedImages { get; init; }
    public int HardlinkedImages { get; init; }
    public int CopiedImages { get; init; }
    public int CaptionsWritten { get; init; }
    public int CaptionsPreserved { get; init; }
    public int SkippedFiles { get; init; }
    public long ExportedBytes { get; init; }
    public bool DryRun { get; init; }
    public string ManifestPath { get; init; } = string.Empty;
}

/// <summary>Training hyperparameters and cloud target definition.</summary>
public sealed record TrainingProfile
{
    public required string ProjectName { get; init; }
    public required string TriggerWord { get; init; }
    public BaseModelArch Architecture { get; init; } = BaseModelArch.Sdxl;
    public ComputeTarget Backend { get; init; } = ComputeTarget.CudaSdScripts;
    public string BaseModelId { get; init; } = "";
    public int ImageCount { get; init; } = 200;
    public int Repeats { get; init; } = 5;
    public int Epochs { get; init; } = 10;
    public int BatchSize { get; init; } = 4;
    public int GradientAccumulation { get; init; } = 1;
    public int NetworkDim { get; init; } = 32;
    public int NetworkAlpha { get; init; } = 16;
    public int Resolution { get; init; } = 1024;
    /// <summary>Target FPS for Video LoRA architectures (Wan 2.1: 16, Wan 2.2 / LTX-2: 24).</summary>
    public int VideoFps { get; init; } = 16;
    /// <summary>Target frame count per clip for Video LoRA architectures (4n+1 for Wan, 8n+1 for LTX-2; e.g. 49).</summary>
    public int VideoFrameCount { get; init; } = 49;
    public double UnetLearningRate { get; init; } = 1e-4;
    public double TextEncoderLearningRate { get; init; } = 5e-5;
    public int WarmupSteps { get; init; } = 100;
    public string MixedPrecision { get; init; } = "bf16";
    public string GcpProjectId { get; init; } = "my-gcp-project";
    public string GcpZone { get; init; } = "us-central1-a";
    public string GcsBucketUri { get; init; } = "gs://my-lora-bucket";
    public string TpuAcceleratorType { get; init; } = "v5litepod-1";
    public bool UseSpotTpu { get; init; } = true;
    public bool EmitCloudAutoCaptioner { get; init; } = true;
    public bool EmitHavenSidecar { get; init; } = true;
}

/// <summary>Generated training schedule, hardware estimates, and ready-to-run scripts/configs.</summary>
public sealed record TrainingPlan
{
    public int EffectiveBatchSize { get; init; }
    public int StepsPerEpoch { get; init; }
    public int TotalSteps { get; init; }
    public double EstimatedVramGb { get; init; }
    public required IReadOnlyDictionary<string, string> EmittedFiles { get; init; }
}

/// <summary>Parsed SafeTensors header summary and LoRA adapter inspection metrics compatible with Haven Diffusion.</summary>
public sealed record SafeTensorsInspection
{
    public required string FilePath { get; init; }
    public long FileSizeBytes { get; init; }
    public int TensorCount { get; init; }
    public long TotalTensorBytes { get; init; }
    public int? InferredRank { get; init; }
    public double? NetworkAlpha { get; init; }
    public double RecommendedWeight { get; init; } = 0.8;
    public string? OutputName { get; init; }
    public string? BaseModelName { get; init; }
    public string? BaseModelVersion { get; init; }
    public string? DetectedArchitecture { get; init; }
    public string? Resolution { get; init; }
    public string? Optimizer { get; init; }
    public string? Steps { get; init; }
    public IReadOnlyList<string> Triggers { get; init; } = Array.Empty<string>();
    public IReadOnlyList<string> TopTags { get; init; } = Array.Empty<string>();
    public IReadOnlyList<string> CompatibilityWarnings { get; init; } = Array.Empty<string>();
    public string? SidecarPath { get; init; }
    public IReadOnlyDictionary<string, string> Metadata { get; init; } = new Dictionary<string, string>();
}

/// <summary>Aggregated tag statistics across all caption sidecars in a dataset.</summary>
public sealed record TagAnalyticsReport
{
    public required string RootDirectory { get; init; }
    public int CaptionFileCount { get; init; }
    public int EmptyCaptionCount { get; init; }
    public int UniqueTagCount { get; init; }
    public long TotalTagOccurrences { get; init; }
    public IReadOnlyList<TagFrequencyItem> TopTags { get; init; } = Array.Empty<TagFrequencyItem>();
    public IReadOnlyList<TagFrequencyItem> DetectedNoiseTags { get; init; } = Array.Empty<TagFrequencyItem>();
}

/// <summary>Single tag count and dataset coverage percentage.</summary>
public readonly record struct TagFrequencyItem(string Tag, int Count, double CoveragePercent);

/// <summary>Bulk caption cleaning and transformation options.</summary>
public sealed record TagMutationOptions
{
    public required string RootDirectory { get; init; }
    public string? EnsureTriggerPrefix { get; init; }
    public IReadOnlyList<string> StripTags { get; init; } = Array.Empty<string>();
    public IReadOnlyDictionary<string, string> ReplaceTags { get; init; } = new Dictionary<string, string>();
    public bool DeduplicateTags { get; init; } = true;
    public bool ReplaceUnderscoresWithSpaces { get; init; } = false;
    public bool SyncMetadataJsonl { get; init; } = true;
    public bool DryRun { get; init; } = false;
}

/// <summary>Summary returned after bulk caption hygiene operations.</summary>
public sealed record TagMutationSummary
{
    public int FilesScanned { get; init; }
    public int FilesModified { get; init; }
    public int TagsRemoved { get; init; }
    public int TagsReplaced { get; init; }
    public int TriggersPrepended { get; init; }
    public bool MetadataJsonlSynced { get; init; }
    public bool DryRun { get; init; }
}

/// <summary>Serializable LoRA Forge workspace project file (.loraforge.json).</summary>
public sealed record LoraForgeProjectFile
{
    public int SchemaVersion { get; init; } = 1;
    public DateTimeOffset SavedAtUtc { get; init; } = DateTimeOffset.UtcNow;
    public string DatasetDirectory { get; init; } = "";
    public string StagedOutputDirectory { get; init; } = "";
    public string HavenServerUrl { get; init; } = "http://127.0.0.1:1234";
    public DatasetScanOptions Scan { get; init; } = new();
    public DatasetPrepOptions Prep { get; init; } = new() { SourceDirectory = "", OutputDirectory = "" };
    public AutoCaptionOptions AutoCaption { get; init; } = new() { DatasetDirectory = "" };
    public TrainingProfile Training { get; init; } = new() { ProjectName = "lora_model_v1", TriggerWord = "concept_style" };
}

/// <summary>Telemetry snapshot fetched from a live Haven Diffusion (sd-server) instance.</summary>
public sealed record HavenTelemetrySnapshot
{
    public required string ServerUrl { get; init; }
    public bool IsReachable { get; init; }
    public string? ActiveModel { get; init; }
    public string? ActiveArchitecture { get; init; }
    public string? ErrorMessage { get; init; }
    public IReadOnlyList<HavenLoraInfo> DiscoveredLoras { get; init; } = Array.Empty<HavenLoraInfo>();
}

/// <summary>LoRA entry reported by Haven Diffusion /api/telemetry.</summary>
public sealed record HavenLoraInfo(
    string Name,
    string? BaseArch,
    double RecommendedWeight,
    IReadOnlyList<string> Triggers,
    bool? Compatible = null);

/// <summary>Options for streaming binary PEFT -> Haven/sd.cpp SafeTensors LoRA conversion.</summary>
public sealed record SafeTensorsConversionOptions
{
    public required string InputPath { get; init; }
    public required string OutputPath { get; init; }
    public string? TargetArchitecture { get; init; }
    public double? OverrideAlpha { get; init; }
    public string? TriggerWord { get; init; }
    public bool WriteHavenSidecar { get; init; } = true;
}

/// <summary>Result returned by SafeTensorsConverter.ConvertToHaven.</summary>
public sealed record SafeTensorsConversionSummary
{
    public required string OutputPath { get; init; }
    public string? SidecarPath { get; init; }
    public required string TargetArchitecture { get; init; }
    public int TotalOutputTensors { get; init; }
    public int RenamedTensors { get; init; }
    public int InjectedAlphaScalars { get; init; }
    public double EffectiveAlpha { get; init; }
    public long OutputFileBytes { get; init; }
}

/// <summary>Captioning backend engine used for dataset auto-captioning.</summary>
public enum CaptionEngine
{
    VisionLlm,
    Wd14Onnx
}

/// <summary>Caption formatting style guiding prompt presets and output normalization.</summary>
public enum CaptionStyle
{
    BooruTags,
    NaturalLanguage,
    ConceptFocus
}

/// <summary>Configuration for local/remote batch auto-captioning (Local WD14 ONNX Tagger or Ollama/OpenAI VLM).</summary>
public sealed record AutoCaptionOptions
{
    public required string DatasetDirectory { get; init; }
    public CaptionEngine Engine { get; init; } = CaptionEngine.VisionLlm;
    public string EndpointUrl { get; init; } = "http://127.0.0.1:11434";
    /// <summary>Model tag to use; when blank or "auto", automatically selects the best detected vision model from the endpoint.</summary>
    public string ModelName { get; init; } = "auto";
    public string? ApiKey { get; init; }
    public string TriggerWord { get; init; } = "";
    public CaptionStyle Style { get; init; } = CaptionStyle.BooruTags;
    public string Prompt { get; init; } = AutoCaptioner.GetPresetPrompt(CaptionStyle.BooruTags);
    /// <summary>Hugging Face repo ID or shorthand (swinv2, vit, convnext, eva02) for local WD14 ONNX tagging.</summary>
    public string Wd14ModelId { get; init; } = Wd14Tagger.DefaultModelId;
    public double Wd14Threshold { get; init; } = 0.35;
    public double Wd14CharacterThreshold { get; init; } = 0.75;
    public bool Wd14IncludeRating { get; init; } = false;
    public string Wd14ExcludeTags { get; init; } = "";
    public bool OverwriteExisting { get; init; } = false;
    public bool SkipDuplicates { get; init; } = true;
    public bool SkipNearDuplicates { get; init; } = false;
    public bool UsePersistentIndex { get; init; } = true;
    public bool RejectRefusals { get; init; } = true;
    public bool SyncMetadataJsonl { get; init; } = true;
    public int MaxTagCount { get; init; } = 40;
    public int MaxConcurrency { get; init; } = 1;
    public int TimeoutSeconds { get; init; } = 120;
    public int MaxImages { get; init; } = 0;
    /// <summary>Maximum image longest edge (px) sent to the vision encoder so llama.cpp/mtmd never OOMs on 4K images.</summary>
    public int MaxVisionEdge { get; init; } = 512;
    /// <summary>Context window size passed to Ollama (avoids allocating huge default 256K KV caches).</summary>
    public int OllamaNumCtx { get; init; } = 2048;
}

/// <summary>Summary produced after running batch auto-captioning.</summary>
public sealed record AutoCaptionSummary
{
    public string ResolvedModelName { get; init; } = "";
    public int TotalImages { get; init; }
    public int CaptionedCount { get; init; }
    public int SkippedExistingCount { get; init; }
    public int SkippedDuplicateCount { get; init; }
    public int IndexCacheHits { get; init; }
    public int RefusedCount { get; init; }
    public int FailedCount { get; init; }
    public bool MetadataJsonlSynced { get; init; }
    public string? AbortedReason { get; init; }
    public IReadOnlyList<string> Errors { get; init; } = Array.Empty<string>();
}

/// <summary>Single-image non-destructive caption test result.</summary>
public sealed record SingleCaptionTestResult
{
    public required string ImagePath { get; init; }
    public required string ResolvedModelName { get; init; }
    public required string RawOutput { get; init; }
    public required string NormalizedCaption { get; init; }
    public bool WasRefusal { get; init; }
    public long ElapsedMilliseconds { get; init; }
}

/// <summary>Cached image metadata and hash tuple stored inside .loraforge-index.json.</summary>
public sealed record DatasetIndexEntry
{
    public long SizeBytes { get; init; }
    public long LastWriteUtcTicks { get; init; }
    public MediaFormat Format { get; init; }
    public MediaKind Kind { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public string? Sha256 { get; init; }
    public ulong? PerceptualHash { get; init; }
    public string? PerceptualHashSource { get; init; }
}

/// <summary>Grouped duplicate cluster recorded in .loraforge-index.json for rapid lookup.</summary>
public sealed record DuplicateGroupEntry
{
    public required string PrimaryRelativePath { get; init; }
    public required string MatchType { get; init; }
    public string? Sha256 { get; init; }
    public IReadOnlyList<string> Duplicates { get; init; } = Array.Empty<string>();
}

/// <summary>Persistent dataset metadata and hash index stored as .loraforge-index.json in a dataset root.</summary>
public sealed record DatasetIndexDocument
{
    public int SchemaVersion { get; init; } = 1;
    public DateTimeOffset UpdatedAtUtc { get; init; } = DateTimeOffset.UtcNow;
    public int StaticImageCount { get; init; }
    public int DuplicateCount { get; init; }
    public int NearDuplicateCount { get; init; }
    public Dictionary<string, DatasetIndexEntry> Entries { get; init; } = new(StringComparer.OrdinalIgnoreCase);
    public List<DuplicateGroupEntry> DuplicateGroups { get; init; } = new();
}

/// <summary>Options controlling Video LoRA clip auditing (MP4, WebM, GIF, APNG, MOV, MKV).</summary>
public sealed record VideoScanOptions
{
    public int MinShortSide { get; init; } = 320;
    public double MinDurationSeconds { get; init; } = 0.8;
    public double MaxDurationSeconds { get; init; } = 60.0;
    public double MaxAspectRatio { get; init; } = 2.40;
    public bool ComputeContentHashes { get; init; } = true;
    public bool UseFfprobe { get; init; } = true;
}

/// <summary>Metadata collected for a single animated/video clip inside a dataset folder.</summary>
public sealed record VideoClipEntry
{
    public required string FullPath { get; init; }
    public required string RelativePath { get; init; }
    public required string Subfolder { get; init; }
    public required long SizeBytes { get; init; }
    public required string Extension { get; init; }
    public required MediaFormat Format { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public double Fps { get; init; }
    public double DurationSeconds { get; init; }
    public int FrameCount { get; init; }
    public string Codec { get; init; } = "";
    public bool HasAudio { get; init; }
    public string? Sha256 { get; init; }
    public string? DuplicateOf { get; init; }
    public bool HasCaption { get; init; }
    public string? CaptionPreview { get; init; }
    public VideoExclusionFlags Flags { get; init; }

    public double AspectRatio => (Width > 0 && Height > 0)
        ? Math.Max((double)Width / Height, (double)Height / Width)
        : 0.0;

    public bool IsCleanCandidate => Flags == VideoExclusionFlags.None;
}

/// <summary>Aggregated video clip audit report across a dataset directory tree.</summary>
public sealed record VideoAuditReport
{
    public required string RootDirectory { get; init; }
    public required DateTimeOffset ScannedAtUtc { get; init; }
    public required VideoScanOptions Options { get; init; }
    public bool UsedFfprobe { get; init; }
    public int TotalClips { get; init; }
    public int CleanClipCount { get; init; }
    public int CorruptCount { get; init; }
    public int DuplicateCount { get; init; }
    public int LowResCount { get; init; }
    public int TooShortCount { get; init; }
    public int TooLongCount { get; init; }
    public int ExtremeAspectCount { get; init; }
    public int ClipsWithCaptions { get; init; }
    public long TotalBytes { get; init; }
    public long CleanBytes { get; init; }
    public double TotalDurationSeconds { get; init; }
    public IReadOnlyDictionary<string, int> ExtensionCounts { get; init; } = new Dictionary<string, int>();
    public IReadOnlyList<VideoClipEntry> Entries { get; init; } = Array.Empty<VideoClipEntry>();
}

/// <summary>Options controlling Video LoRA dataset staging and ffmpeg normalization.</summary>
public sealed record VideoPrepOptions
{
    public required string SourceDirectory { get; init; }
    public required string OutputDirectory { get; init; }
    public string TriggerWord { get; init; } = "motion_style";
    public int TargetWidth { get; init; } = 832;
    public int TargetHeight { get; init; } = 480;
    public int TargetFps { get; init; } = 16;
    public int TargetFrameCount { get; init; } = 49;
    public bool TranscodeWithFfmpeg { get; init; } = true;
    public bool StripAudio { get; init; } = true;
    public bool HardlinkCleanMp4WhenPossible { get; init; } = true;
    public bool PreserveExistingCaptions { get; init; } = true;
    public string DefaultFallbackCaption { get; init; } = "";
    public bool IncludeLowResolution { get; init; }
    public bool IncludeTooShort { get; init; }
    public bool IncludeTooLong { get; init; }
    public bool IncludeDuplicates { get; init; }
    public bool DryRun { get; init; }
}

/// <summary>Summary produced after running VideoDatasetEngine.PrepareAsync.</summary>
public sealed record VideoPrepSummary
{
    public required string OutputVideoDirectory { get; init; }
    public required string ManifestPath { get; init; }
    public required string MusubiTomlPath { get; init; }
    public int ExportedClips { get; init; }
    public int TranscodedClips { get; init; }
    public int HardlinkedClips { get; init; }
    public int CopiedClips { get; init; }
    public int CaptionsPreserved { get; init; }
    public int CaptionsWritten { get; init; }
    public int SkippedClips { get; init; }
    public int FailedClips { get; init; }
    public long ExportedBytes { get; init; }
    public bool DryRun { get; init; }
    public IReadOnlyList<string> Errors { get; init; } = Array.Empty<string>();
}

/// <summary>Options controlling multi-keyframe video clip auto-captioning.</summary>
public sealed record VideoCaptionOptions
{
    public required string DatasetDirectory { get; init; }
    public CaptionEngine Engine { get; init; } = CaptionEngine.Wd14Onnx;
    public string TriggerWord { get; init; } = "";
    public int KeyframesPerClip { get; init; } = 3;
    public string Wd14ModelId { get; init; } = Wd14Tagger.DefaultModelId;
    public double Wd14Threshold { get; init; } = 0.35;
    public double Wd14CharacterThreshold { get; init; } = 0.75;
    public bool Wd14IncludeRating { get; init; } = false;
    public string Wd14ExcludeTags { get; init; } = "";
    public string EndpointUrl { get; init; } = "http://127.0.0.1:11434";
    public string ModelName { get; init; } = "auto";
    public string? ApiKey { get; init; }
    public string Prompt { get; init; } = "Describe the subject, appearance, clothing, setting, and implied motion in 2 concise factual sentences for video LoRA training. Output only the description with no preamble.";
    public bool OverwriteExisting { get; init; } = false;
    public bool SkipDuplicates { get; init; } = true;
    public int MaxTagCount { get; init; } = 45;
    public int MaxClips { get; init; } = 0;
}
