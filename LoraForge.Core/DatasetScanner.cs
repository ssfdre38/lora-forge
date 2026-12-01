using System.Collections.Concurrent;

namespace LoraForge.Core;

/// <summary>
/// Parallel multi-threaded dataset auditor that classifies media files, parses image
/// headers, deduplicates identical payloads via SHA-256, and assigns aspect buckets.
/// </summary>
public static class DatasetScanner
{
    private static readonly HashSet<string> CaptionExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".txt", ".caption"
    };

    private static readonly HashSet<string> KnownVideoExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif"
    };

    /// <summary>Scans a directory tree and returns an aggregated DatasetAuditReport.</summary>
    public static DatasetAuditReport Scan(
        string rootDirectory,
        DatasetScanOptions? options = null,
        IProgress<int>? progress = null,
        CancellationToken ct = default,
        Func<string, ulong?>? perceptualHashProvider = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootDirectory);
        string fullRoot = Path.GetFullPath(rootDirectory);
        if (!Directory.Exists(fullRoot))
        {
            throw new DirectoryNotFoundException($"Dataset directory not found: {fullRoot}");
        }

        options ??= new DatasetScanOptions();
        Func<string, ulong?> hashFunc = perceptualHashProvider ?? PerceptualHasher.TryComputeDHash64;

        var allPaths = Directory.EnumerateFiles(fullRoot, "*", SearchOption.AllDirectories).ToArray();
        var captionFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (string p in allPaths)
        {
            if (CaptionExtensions.Contains(Path.GetExtension(p)))
            {
                captionFiles.Add(p);
            }
        }

        var rawEntries = new MediaEntry[allPaths.Length];
        int completed = 0;

        Parallel.For(0, allPaths.Length, new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(2, Environment.ProcessorCount),
            CancellationToken = ct
        }, i =>
        {
            rawEntries[i] = InspectSingleFile(fullRoot, allPaths[i], captionFiles, options, hashFunc);
            int current = Interlocked.Increment(ref completed);
            if (progress is not null && (current % 250 == 0 || current == allPaths.Length))
            {
                progress.Report(current);
            }
        });

        // Pass 1: Deterministic exact SHA-256 deduplication ordered by relative path.
        var seenHashes = new Dictionary<string, string>(StringComparer.Ordinal);
        var ordered = rawEntries.OrderBy(e => e.RelativePath, StringComparer.OrdinalIgnoreCase).ToArray();

        for (int i = 0; i < ordered.Length; i++)
        {
            MediaEntry item = ordered[i];
            if (item.Kind == MediaKind.StaticImage && !string.IsNullOrEmpty(item.Sha256))
            {
                if (!seenHashes.TryAdd(item.Sha256, item.RelativePath))
                {
                    ordered[i] = item with { Flags = item.Flags | ExclusionFlags.DuplicateHash };
                }
            }
        }

        // Pass 2: Perceptual dHash near-duplicate pass ordered by highest resolution first so the sharpest copy stays primary.
        if (options.ComputePerceptualHashes)
        {
            var nearIndex = new PerceptualHasher.NearDuplicateIndex(options.MaxNearDuplicateDistance);
            var byQualityIndices = Enumerable.Range(0, ordered.Length)
                .Where(i => ordered[i].Kind == MediaKind.StaticImage &&
                            ordered[i].PerceptualHash.HasValue &&
                            !ordered[i].Flags.HasFlag(ExclusionFlags.DuplicateHash))
                .OrderByDescending(i => (long)ordered[i].Width * ordered[i].Height)
                .ThenByDescending(i => ordered[i].SizeBytes)
                .ThenBy(i => ordered[i].RelativePath, StringComparer.OrdinalIgnoreCase);

            foreach (int i in byQualityIndices)
            {
                MediaEntry item = ordered[i];
                string? primary = nearIndex.FindMatchOrInsert(item.PerceptualHash!.Value, item.RelativePath);
                if (primary is not null)
                {
                    ordered[i] = item with
                    {
                        Flags = item.Flags | ExclusionFlags.NearDuplicate,
                        NearDuplicateOf = primary
                    };
                }
            }
        }

        var entries = new List<MediaEntry>(ordered.Length);
        var extCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var bucketCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        var subfolderCleanCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        int staticCount = 0, cleanCount = 0, animCount = 0, corruptCount = 0;
        int dupCount = 0, nearDupCount = 0, lowResCount = 0, aspectCount = 0, captionSidecars = 0, withCaptions = 0;
        long totalBytes = 0, cleanBytes = 0;

        foreach (MediaEntry resolved in ordered)
        {
            entries.Add(resolved);
            totalBytes += resolved.SizeBytes;

            string extKey = string.IsNullOrEmpty(resolved.Extension) ? "(none)" : resolved.Extension.ToLowerInvariant();
            extCounts[extKey] = extCounts.GetValueOrDefault(extKey) + 1;

            switch (resolved.Kind)
            {
                case MediaKind.StaticImage:
                    staticCount++;
                    if (resolved.HasCaption) withCaptions++;
                    if (resolved.Flags.HasFlag(ExclusionFlags.DuplicateHash)) dupCount++;
                    if (resolved.Flags.HasFlag(ExclusionFlags.NearDuplicate)) nearDupCount++;
                    if (resolved.Flags.HasFlag(ExclusionFlags.LowResolution)) lowResCount++;
                    if (resolved.Flags.HasFlag(ExclusionFlags.ExtremeAspectRatio)) aspectCount++;
                    if (resolved.IsCleanCuratedCandidate)
                    {
                        cleanCount++;
                        cleanBytes += resolved.SizeBytes;
                        subfolderCleanCounts[resolved.Subfolder] = subfolderCleanCounts.GetValueOrDefault(resolved.Subfolder) + 1;
                    }
                    if (!string.IsNullOrEmpty(resolved.BucketLabel))
                    {
                        bucketCounts[resolved.BucketLabel] = bucketCounts.GetValueOrDefault(resolved.BucketLabel) + 1;
                    }
                    break;
                case MediaKind.AnimatedOrVideo:
                    animCount++;
                    break;
                case MediaKind.Corrupt:
                    corruptCount++;
                    break;
                case MediaKind.CaptionSidecar:
                    captionSidecars++;
                    break;
            }
        }

        return new DatasetAuditReport
        {
            RootDirectory = fullRoot,
            ScannedAtUtc = DateTimeOffset.UtcNow,
            Options = options,
            TotalFiles = entries.Count,
            StaticImageCount = staticCount,
            CuratedCleanCount = cleanCount,
            AnimatedOrVideoCount = animCount,
            CorruptCount = corruptCount,
            DuplicateCount = dupCount,
            NearDuplicateCount = nearDupCount,
            LowResCount = lowResCount,
            ExtremeAspectCount = aspectCount,
            CaptionSidecarCount = captionSidecars,
            ImagesWithCaptions = withCaptions,
            TotalBytes = totalBytes,
            CleanBytes = cleanBytes,
            ExtensionCounts = extCounts,
            BucketCounts = bucketCounts,
            SubfolderCleanCounts = subfolderCleanCounts,
            Entries = entries
        };
    }

    /// <summary>Computes the nearest quantized width x height bucket preserving target pixel area.</summary>
    public static (int BucketW, int BucketH) ComputeAspectBucket(int width, int height, DatasetScanOptions options)
    {
        if (width <= 0 || height <= 0)
        {
            return (options.TargetResolution, options.TargetResolution);
        }

        double targetArea = (double)options.TargetResolution * options.TargetResolution;
        double aspect = (double)width / height;
        int step = Math.Max(8, options.BucketStep);

        double idealW = Math.Sqrt(targetArea * aspect);
        double idealH = targetArea / idealW;

        int maxBucket = options.EffectiveMaxBucketResolution;
        int bw = Math.Clamp((int)Math.Round(idealW / step) * step, options.MinBucketResolution, maxBucket);
        int bh = Math.Clamp((int)Math.Round(idealH / step) * step, options.MinBucketResolution, maxBucket);
        return (bw, bh);
    }

    private static MediaEntry InspectSingleFile(
        string fullRoot,
        string filePath,
        HashSet<string> captionFiles,
        DatasetScanOptions options,
        Func<string, ulong?> perceptualHashProvider)
    {
        var fi = new FileInfo(filePath);
        string relPath = Path.GetRelativePath(fullRoot, filePath);
        string? dirPart = Path.GetDirectoryName(relPath);
        string subfolder = string.IsNullOrEmpty(dirPart) ? "(root)" : dirPart.Replace('\\', '/');
        string ext = fi.Extension;

        if (CaptionExtensions.Contains(ext))
        {
            return new MediaEntry
            {
                FullPath = filePath,
                RelativePath = relPath,
                Subfolder = subfolder,
                SizeBytes = fi.Length,
                Extension = ext,
                Format = MediaFormat.Unknown,
                Kind = MediaKind.CaptionSidecar,
                Flags = ExclusionFlags.None
            };
        }

        if (KnownVideoExtensions.Contains(ext) && !ext.Equals(".gif", StringComparison.OrdinalIgnoreCase))
        {
            return new MediaEntry
            {
                FullPath = filePath,
                RelativePath = relPath,
                Subfolder = subfolder,
                SizeBytes = fi.Length,
                Extension = ext,
                Format = ext.Equals(".webm", StringComparison.OrdinalIgnoreCase) ? MediaFormat.WebM : MediaFormat.Mp4,
                Kind = MediaKind.AnimatedOrVideo,
                Flags = ExclusionFlags.NonStaticMedia
            };
        }

        HeaderProbeResult probe = ImageHeaderParser.ParseFile(filePath);
        ExclusionFlags flags = ExclusionFlags.None;

        if (probe.Kind == MediaKind.AnimatedOrVideo)
        {
            flags |= ExclusionFlags.NonStaticMedia;
        }
        else if (probe.Kind == MediaKind.Corrupt)
        {
            flags |= ExclusionFlags.CorruptHeader;
        }

        string? bucket = null;
        string? sha256 = null;
        ulong? dHash = null;
        bool hasCaption = false;
        string? captionPreview = null;

        if (probe.Kind == MediaKind.StaticImage)
        {
            int minDim = Math.Min(probe.Width, probe.Height);
            if (minDim < options.MinShortSide)
            {
                flags |= ExclusionFlags.LowResolution;
            }

            double ar = Math.Max((double)probe.Width / probe.Height, (double)probe.Height / probe.Width);
            if (ar > options.MaxAspectRatio)
            {
                flags |= ExclusionFlags.ExtremeAspectRatio;
            }

            var (bw, bh) = ComputeAspectBucket(probe.Width, probe.Height, options);
            bucket = $"{bw}x{bh}";

            if (options.ComputeContentHashes)
            {
                sha256 = ImageHeaderParser.ComputeSha256Hex(filePath);
            }

            if (options.ComputePerceptualHashes)
            {
                dHash = perceptualHashProvider(filePath);
            }

            string txtSidecar = Path.ChangeExtension(filePath, ".txt");
            string capSidecar = Path.ChangeExtension(filePath, ".caption");
            string? foundSidecar = captionFiles.Contains(txtSidecar)
                ? txtSidecar
                : (captionFiles.Contains(capSidecar) ? capSidecar : null);

            if (foundSidecar is not null)
            {
                hasCaption = true;
                captionPreview = ReadCaptionPreview(foundSidecar);
            }
        }

        return new MediaEntry
        {
            FullPath = filePath,
            RelativePath = relPath,
            Subfolder = subfolder,
            SizeBytes = fi.Length,
            Extension = ext,
            Format = probe.Format,
            Kind = probe.Kind,
            Width = probe.Width,
            Height = probe.Height,
            Sha256 = sha256,
            PerceptualHash = dHash,
            HasCaption = hasCaption,
            CaptionPreview = captionPreview,
            BucketLabel = bucket,
            Flags = flags
        };
    }

    private static string ReadCaptionPreview(string sidecarPath)
    {
        try
        {
            string raw = File.ReadAllText(sidecarPath).Trim();
            return raw.Length <= 120 ? raw : raw[..117] + "...";
        }
        catch
        {
            return string.Empty;
        }
    }
}
