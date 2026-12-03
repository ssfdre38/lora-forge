// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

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
        string hashSource = perceptualHashProvider is null ? "core" : "ext";

        DatasetIndexDocument? existingIndex = null;
        bool indexExisted = false;
        string? indexPath = null;
        if (options.UsePersistentIndex)
        {
            indexPath = DatasetIndexStore.GetIndexPath(fullRoot);
            (existingIndex, indexExisted) = DatasetIndexStore.TryLoad(fullRoot);
        }

        var allPaths = Directory.EnumerateFiles(fullRoot, "*", StorageBrowser.CreateSafeRecursiveOptions())
            .Where(p => !DatasetIndexStore.IsInternalMetadataFile(p) && !StorageBrowser.IsIgnoredNasOrSystemPath(fullRoot, p))
            .ToArray();
        var captionFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (string p in allPaths)
        {
            if (CaptionExtensions.Contains(Path.GetExtension(p)))
            {
                captionFiles.Add(p);
            }
        }

        var rawResults = new (MediaEntry Entry, DatasetIndexEntry? CacheRecord, bool CacheHit)[allPaths.Length];
        int completed = 0;
        int cacheHits = 0;
        int cacheMisses = 0;

        bool isNetwork = StorageBrowser.IsNetworkPath(fullRoot);
        int dop = isNetwork ? Math.Min(4, Math.Max(2, Environment.ProcessorCount)) : Math.Max(2, Environment.ProcessorCount);

        Parallel.For(0, allPaths.Length, new ParallelOptions
        {
            MaxDegreeOfParallelism = dop,
            CancellationToken = ct
        }, i =>
        {
            var inspected = InspectSingleFile(fullRoot, allPaths[i], captionFiles, options, hashFunc, hashSource, existingIndex);
            rawResults[i] = inspected;
            if (inspected.CacheRecord is not null)
            {
                if (inspected.CacheHit) Interlocked.Increment(ref cacheHits);
                else Interlocked.Increment(ref cacheMisses);
            }
            int current = Interlocked.Increment(ref completed);
            if (progress is not null && (current % 250 == 0 || current == allPaths.Length))
            {
                progress.Report(current);
            }
        });

        // Pass 1: Deterministic exact SHA-256 deduplication ordered by relative path.
        var seenHashes = new Dictionary<string, string>(StringComparer.Ordinal);
        var ordered = rawResults.Select(r => r.Entry).OrderBy(e => e.RelativePath, StringComparer.OrdinalIgnoreCase).ToArray();

        for (int i = 0; i < ordered.Length; i++)
        {
            MediaEntry item = ordered[i];
            if (item.Kind == MediaKind.StaticImage && !string.IsNullOrEmpty(item.Sha256))
            {
                if (!seenHashes.TryAdd(item.Sha256, item.RelativePath) &&
                    seenHashes.TryGetValue(item.Sha256, out string? primaryPath))
                {
                    ordered[i] = item with
                    {
                        Flags = item.Flags | ExclusionFlags.DuplicateHash,
                        DuplicateOf = primaryPath
                    };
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

        string? savedIndexPath = null;
        if (options.UsePersistentIndex)
        {
            var nextIndexEntries = new Dictionary<string, DatasetIndexEntry>(StringComparer.OrdinalIgnoreCase);
            foreach (var res in rawResults)
            {
                if (res.CacheRecord is not null)
                {
                    nextIndexEntries[DatasetIndexStore.NormalizeKey(res.Entry.RelativePath)] = res.CacheRecord;
                }
            }

            bool needsWrite = !indexExisted
                || cacheMisses > 0
                || existingIndex is null
                || existingIndex.Entries.Count != nextIndexEntries.Count
                || existingIndex.DuplicateCount != dupCount
                || existingIndex.NearDuplicateCount != nearDupCount;

            if (needsWrite)
            {
                var doc = new DatasetIndexDocument
                {
                    SchemaVersion = 1,
                    UpdatedAtUtc = DateTimeOffset.UtcNow,
                    StaticImageCount = staticCount,
                    DuplicateCount = dupCount,
                    NearDuplicateCount = nearDupCount,
                    Entries = nextIndexEntries,
                    DuplicateGroups = DatasetIndexStore.BuildDuplicateGroups(entries)
                };
                if (DatasetIndexStore.TrySave(fullRoot, doc))
                {
                    savedIndexPath = indexPath;
                }
            }
            else
            {
                savedIndexPath = indexPath;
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
            IndexCacheHits = cacheHits,
            IndexCacheMisses = cacheMisses,
            IndexFilePath = savedIndexPath,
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

    private static (MediaEntry Entry, DatasetIndexEntry? CacheRecord, bool CacheHit) InspectSingleFile(
        string fullRoot,
        string filePath,
        HashSet<string> captionFiles,
        DatasetScanOptions options,
        Func<string, ulong?> perceptualHashProvider,
        string hashSource,
        DatasetIndexDocument? existingIndex)
    {
        var fi = new FileInfo(filePath);
        string relPath = Path.GetRelativePath(fullRoot, filePath);
        string? dirPart = Path.GetDirectoryName(relPath);
        string subfolder = string.IsNullOrEmpty(dirPart) ? "(root)" : dirPart.Replace('\\', '/');
        string ext = fi.Extension;

        if (CaptionExtensions.Contains(ext))
        {
            return (new MediaEntry
            {
                FullPath = filePath,
                RelativePath = relPath,
                Subfolder = subfolder,
                SizeBytes = fi.Length,
                Extension = ext,
                Format = MediaFormat.Unknown,
                Kind = MediaKind.CaptionSidecar,
                Flags = ExclusionFlags.None
            }, null, false);
        }

        long lastWriteTicks = fi.LastWriteTimeUtc.Ticks;
        string indexKey = DatasetIndexStore.NormalizeKey(relPath);
        DatasetIndexEntry? cached = null;
        bool metadataMatch = existingIndex is not null
            && existingIndex.Entries.TryGetValue(indexKey, out cached)
            && cached is not null
            && cached.SizeBytes == fi.Length
            && cached.LastWriteUtcTicks == lastWriteTicks;

        if (KnownVideoExtensions.Contains(ext) && !ext.Equals(".gif", StringComparison.OrdinalIgnoreCase))
        {
            MediaFormat vidFormat = ext.Equals(".webm", StringComparison.OrdinalIgnoreCase) ? MediaFormat.WebM : MediaFormat.Mp4;
            var vidEntry = new MediaEntry
            {
                FullPath = filePath,
                RelativePath = relPath,
                Subfolder = subfolder,
                SizeBytes = fi.Length,
                Extension = ext,
                Format = vidFormat,
                Kind = MediaKind.AnimatedOrVideo,
                Flags = ExclusionFlags.NonStaticMedia
            };
            var vidCache = new DatasetIndexEntry
            {
                SizeBytes = fi.Length,
                LastWriteUtcTicks = lastWriteTicks,
                Format = vidFormat,
                Kind = MediaKind.AnimatedOrVideo
            };
            return (vidEntry, vidCache, metadataMatch);
        }

        HeaderProbeResult probe = metadataMatch
            ? new HeaderProbeResult(cached!.Format, cached.Kind, cached.Width, cached.Height, cached.Kind == MediaKind.AnimatedOrVideo)
            : ImageHeaderParser.ParseFile(filePath);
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
        bool shaHit = false;
        bool dHashHit = false;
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
                if (metadataMatch && !string.IsNullOrEmpty(cached!.Sha256))
                {
                    sha256 = cached.Sha256;
                    shaHit = true;
                }
                else
                {
                    sha256 = ImageHeaderParser.ComputeSha256Hex(filePath);
                }
            }

            string? attemptedHashSource = metadataMatch ? cached!.PerceptualHashSource : null;
            if (options.ComputePerceptualHashes)
            {
                if (metadataMatch && (cached!.PerceptualHash.HasValue || string.Equals(cached.PerceptualHashSource, hashSource, StringComparison.Ordinal)))
                {
                    dHash = cached.PerceptualHash;
                    dHashHit = true;
                }
                else
                {
                    dHash = perceptualHashProvider(filePath);
                    attemptedHashSource = hashSource;
                }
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

            var staticEntry = new MediaEntry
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

            var staticCache = new DatasetIndexEntry
            {
                SizeBytes = fi.Length,
                LastWriteUtcTicks = lastWriteTicks,
                Format = probe.Format,
                Kind = probe.Kind,
                Width = probe.Width,
                Height = probe.Height,
                Sha256 = sha256 ?? (metadataMatch ? cached!.Sha256 : null),
                PerceptualHash = dHash ?? (metadataMatch ? cached!.PerceptualHash : null),
                PerceptualHashSource = attemptedHashSource
            };

            bool staticHit = metadataMatch
                && (!options.ComputeContentHashes || shaHit)
                && (!options.ComputePerceptualHashes || dHashHit);

            return (staticEntry, staticCache, staticHit);
        }

        var entry = new MediaEntry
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

        var nextCache = new DatasetIndexEntry
        {
            SizeBytes = fi.Length,
            LastWriteUtcTicks = lastWriteTicks,
            Format = probe.Format,
            Kind = probe.Kind,
            Width = probe.Width,
            Height = probe.Height,
            Sha256 = sha256 ?? (metadataMatch ? cached!.Sha256 : null),
            PerceptualHash = dHash ?? (metadataMatch ? cached!.PerceptualHash : null),
            PerceptualHashSource = metadataMatch ? cached!.PerceptualHashSource : null
        };

        return (entry, nextCache, metadataMatch);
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
