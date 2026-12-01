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
    Flux1
}

/// <summary>Target training execution runtime.</summary>
public enum ComputeTarget
{
    CudaSdScripts,
    CloudTpuXla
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
    ExtremeAspectRatio = 1 << 4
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
    public int LowResCount { get; init; }
    public int ExtremeAspectCount { get; init; }
    public int CaptionSidecarCount { get; init; }
    public int ImagesWithCaptions { get; init; }
    public long TotalBytes { get; init; }
    public long CleanBytes { get; init; }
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
    public string? SidecarPath { get; init; }
    public IReadOnlyDictionary<string, string> Metadata { get; init; } = new Dictionary<string, string>();
}

/// <summary>Configuration for local/remote vision-model batch auto-captioning (Ollama or OpenAI-compatible VLM).</summary>
public sealed record AutoCaptionOptions
{
    public required string DatasetDirectory { get; init; }
    public string EndpointUrl { get; init; } = "http://127.0.0.1:11434";
    public string ModelName { get; init; } = "llava";
    public string? ApiKey { get; init; }
    public string TriggerWord { get; init; } = "";
    public string Prompt { get; init; } = "Describe this image concisely as comma-separated visual tags for diffusion LoRA training. Focus on subject, clothing, pose, lighting, camera angle, and art style. Output only tags without preamble.";
    public bool OverwriteExisting { get; init; } = false;
    public int MaxConcurrency { get; init; } = 2;
    public int TimeoutSeconds { get; init; } = 90;
    public int MaxImages { get; init; } = 0;
}

/// <summary>Summary produced after running batch auto-captioning.</summary>
public sealed record AutoCaptionSummary
{
    public int TotalImages { get; init; }
    public int CaptionedCount { get; init; }
    public int SkippedExistingCount { get; init; }
    public int FailedCount { get; init; }
    public IReadOnlyList<string> Errors { get; init; } = Array.Empty<string>();
}
