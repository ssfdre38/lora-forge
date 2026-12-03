// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace LoraForge.Core;

/// <summary>
/// Zero-NuGet Video LoRA dataset scanner, ffmpeg normalizer/stager, and multi-keyframe auto-captioner
/// targeting Wan 2.1, Wan 2.2, and LTX-2.x video LoRA training pipelines (musubi-tuner & Cloud TPU).
/// </summary>
public static class VideoDatasetEngine
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly HashSet<string> VideoExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".gif", ".webp", ".png", ".apng"
    };

    private static readonly HashSet<string> AlwaysVideoExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".gif", ".apng"
    };

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool CreateHardLinkW(string lpFileName, string lpExistingFileName, IntPtr lpSecurityAttributes);

    [DllImport("libc", SetLastError = true)]
    private static extern int link(string oldpath, string newpath);

    /// <summary>Checks whether ffmpeg is available on PATH.</summary>
    public static bool IsFfmpegAvailable() => CheckToolAvailable("ffmpeg");

    /// <summary>Checks whether ffprobe is available on PATH.</summary>
    public static bool IsFfprobeAvailable() => CheckToolAvailable("ffprobe");

    /// <summary>Parses ffprobe rational frame rates such as "30000/1001" or "16/1" into frames per second.</summary>
    public static double ParseFrameRate(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return 0.0;
        string trimmed = raw.Trim();
        int slash = trimmed.IndexOf('/');
        if (slash > 0)
        {
            if (double.TryParse(trimmed[..slash], NumberStyles.Float, CultureInfo.InvariantCulture, out double num) &&
                double.TryParse(trimmed[(slash + 1)..], NumberStyles.Float, CultureInfo.InvariantCulture, out double den) &&
                den > 0)
            {
                return num / den;
            }
            return 0.0;
        }
        return double.TryParse(trimmed, NumberStyles.Float, CultureInfo.InvariantCulture, out double val) ? val : 0.0;
    }

    /// <summary>
    /// Merges per-keyframe tag lists from a single video clip into one deduplicated consensus caption,
    /// prioritizing tags detected across multiple keyframes and prepending the trigger token.
    /// </summary>
    public static string MergeKeyframeCaptions(
        IReadOnlyList<string> frameCaptions,
        string? triggerWord,
        int maxTags = 45)
    {
        if (frameCaptions is null || frameCaptions.Count == 0)
        {
            return triggerWord?.Trim() ?? string.Empty;
        }

        var tagStats = new Dictionary<string, (string Canonical, int Votes, int FirstOrder)>(StringComparer.OrdinalIgnoreCase);
        int order = 0;

        foreach (string cap in frameCaptions)
        {
            if (string.IsNullOrWhiteSpace(cap)) continue;
            var seenInFrame = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string raw in cap.Split([',', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                string tok = raw.Trim();
                if (tok.Length == 0 || !seenInFrame.Add(tok)) continue;
                if (tagStats.TryGetValue(tok, out var cur))
                {
                    tagStats[tok] = (cur.Canonical, cur.Votes + 1, cur.FirstOrder);
                }
                else
                {
                    tagStats[tok] = (tok, 1, order++);
                }
            }
        }

        var result = new List<string>();
        var emitted = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrWhiteSpace(triggerWord))
        {
            string trig = triggerWord.Trim();
            emitted.Add(trig);
            result.Add(trig);
        }

        int capLimit = maxTags > 0 ? maxTags : int.MaxValue;
        foreach (var item in tagStats.Values
            .OrderByDescending(v => v.Votes)
            .ThenBy(v => v.FirstOrder))
        {
            if (result.Count >= capLimit) break;
            if (emitted.Add(item.Canonical))
            {
                result.Add(item.Canonical);
            }
        }

        return string.Join(", ", result);
    }

    /// <summary>Audits all animated/video clips (MP4, WebM, MOV, MKV, GIF, APNG, animated WebP) under a folder tree.</summary>
    public static async Task<VideoAuditReport> ScanAsync(
        string rootDirectory,
        VideoScanOptions? options = null,
        IProgress<(int Done, int Total, string File)>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootDirectory);
        string root = Path.GetFullPath(rootDirectory);
        if (!Directory.Exists(root))
        {
            throw new DirectoryNotFoundException($"Video dataset directory not found: {root}");
        }

        options ??= new VideoScanOptions();
        bool useFfprobe = options.UseFfprobe && IsFfprobeAvailable();

        var candidateFiles = new List<string>();
        var allFiles = Directory.EnumerateFiles(root, "*", StorageBrowser.CreateSafeRecursiveOptions())
            .Where(f => !StorageBrowser.IsIgnoredNasOrSystemPath(root, f))
            .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
            .ToList();

        foreach (string file in allFiles)
        {
            string name = Path.GetFileName(file);
            if (name.Equals(DatasetIndexStore.IndexFileName, StringComparison.OrdinalIgnoreCase)) continue;
            string ext = Path.GetExtension(file);
            if (!VideoExtensions.Contains(ext)) continue;

            if (AlwaysVideoExtensions.Contains(ext))
            {
                candidateFiles.Add(file);
            }
            else
            {
                // For .png / .webp, include ONLY animated APNG / animated WebP files.
                var probe = ImageHeaderParser.ParseFile(file);
                if (probe.Kind == MediaKind.AnimatedOrVideo || probe.IsAnimated)
                {
                    candidateFiles.Add(file);
                }
            }
        }

        int total = candidateFiles.Count;
        int done = 0;
        var bag = new ConcurrentBag<VideoClipEntry>();

        bool isNetwork = StorageBrowser.IsNetworkPath(root);
        int dop = isNetwork ? Math.Clamp(Environment.ProcessorCount, 1, 2) : Math.Clamp(Environment.ProcessorCount, 1, 8);
        await Parallel.ForEachAsync(candidateFiles, new ParallelOptions { MaxDegreeOfParallelism = dop, CancellationToken = ct }, async (path, token) =>
        {
            var entry = await ProbeSingleClipAsync(root, path, options, useFfprobe, token).ConfigureAwait(false);
            bag.Add(entry);
            int cur = Interlocked.Increment(ref done);
            if (cur == total || cur % 10 == 0)
            {
                progress?.Report((cur, total, entry.RelativePath));
            }
        }).ConfigureAwait(false);

        var sorted = bag.OrderBy(e => e.RelativePath, StringComparer.OrdinalIgnoreCase).ToList();

        // Deterministic SHA-256 deduplication across clips.
        var seenHashes = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var finalEntries = new List<VideoClipEntry>(sorted.Count);
        var extCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        int cleanCount = 0, corruptCount = 0, dupCount = 0, lowResCount = 0;
        int tooShortCount = 0, tooLongCount = 0, aspectCount = 0, captionedCount = 0;
        long totalBytes = 0, cleanBytes = 0;
        double totalDuration = 0;

        foreach (var e in sorted)
        {
            totalBytes += e.SizeBytes;
            extCounts[e.Extension] = extCounts.GetValueOrDefault(e.Extension) + 1;
            if (e.DurationSeconds > 0) totalDuration += e.DurationSeconds;

            var flags = e.Flags;
            string? dupOf = null;
            if (!string.IsNullOrEmpty(e.Sha256))
            {
                if (seenHashes.TryGetValue(e.Sha256, out string? primary))
                {
                    flags |= VideoExclusionFlags.DuplicateHash;
                    dupOf = primary;
                }
                else
                {
                    seenHashes[e.Sha256] = e.RelativePath;
                }
            }

            var updated = e with { Flags = flags, DuplicateOf = dupOf };
            finalEntries.Add(updated);

            if (updated.HasCaption) captionedCount++;
            if (flags.HasFlag(VideoExclusionFlags.CorruptClip)) corruptCount++;
            if (flags.HasFlag(VideoExclusionFlags.DuplicateHash)) dupCount++;
            if (flags.HasFlag(VideoExclusionFlags.LowResolution)) lowResCount++;
            if (flags.HasFlag(VideoExclusionFlags.TooShort)) tooShortCount++;
            if (flags.HasFlag(VideoExclusionFlags.TooLong)) tooLongCount++;
            if (flags.HasFlag(VideoExclusionFlags.ExtremeAspectRatio)) aspectCount++;
            if (updated.IsCleanCandidate)
            {
                cleanCount++;
                cleanBytes += updated.SizeBytes;
            }
        }

        return new VideoAuditReport
        {
            RootDirectory = root,
            ScannedAtUtc = DateTimeOffset.UtcNow,
            Options = options,
            UsedFfprobe = useFfprobe,
            TotalClips = finalEntries.Count,
            CleanClipCount = cleanCount,
            CorruptCount = corruptCount,
            DuplicateCount = dupCount,
            LowResCount = lowResCount,
            TooShortCount = tooShortCount,
            TooLongCount = tooLongCount,
            ExtremeAspectCount = aspectCount,
            ClipsWithCaptions = captionedCount,
            TotalBytes = totalBytes,
            CleanBytes = cleanBytes,
            TotalDurationSeconds = totalDuration,
            ExtensionCounts = extCounts,
            Entries = finalEntries
        };
    }

    /// <summary>
    /// Stages curated video clips for Wan 2.1/2.2 or LTX-2 LoRA training, optionally normalizing GIFs/clips
    /// via ffmpeg to constant-FPS H.264 MP4s and emitting metadata.jsonl + musubi-tuner dataset_video.toml.
    /// </summary>
    public static async Task<VideoPrepSummary> PrepareAsync(
        VideoAuditReport report,
        VideoPrepOptions options,
        IProgress<(int Done, int Total, string File)>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(report);
        ArgumentNullException.ThrowIfNull(options);

        string outRoot = Path.GetFullPath(options.OutputDirectory);
        string videoDir = Path.Combine(outRoot, "videos");
        string manifestPath = Path.Combine(outRoot, "metadata.jsonl");
        string tomlPath = Path.Combine(outRoot, "dataset_video.toml");

        bool ffmpegAvailable = options.TranscodeWithFfmpeg && IsFfmpegAvailable();
        if (!options.DryRun)
        {
            Directory.CreateDirectory(videoDir);
        }

        var selected = new List<VideoClipEntry>();
        int skipped = 0;

        foreach (var clip in report.Entries)
        {
            if (clip.Flags.HasFlag(VideoExclusionFlags.CorruptClip))
            {
                skipped++;
                continue;
            }
            if (clip.Flags.HasFlag(VideoExclusionFlags.DuplicateHash) && !options.IncludeDuplicates)
            {
                skipped++;
                continue;
            }
            if (clip.Flags.HasFlag(VideoExclusionFlags.LowResolution) && !options.IncludeLowResolution)
            {
                skipped++;
                continue;
            }
            if (clip.Flags.HasFlag(VideoExclusionFlags.TooShort) && !options.IncludeTooShort)
            {
                skipped++;
                continue;
            }
            if (clip.Flags.HasFlag(VideoExclusionFlags.TooLong) && !options.IncludeTooLong)
            {
                skipped++;
                continue;
            }
            selected.Add(clip);
        }

        int exported = 0, transcoded = 0, hardlinked = 0, copied = 0, failed = 0;
        int capsPreserved = 0, capsWritten = 0;
        long exportedBytes = 0;
        var manifestLines = new List<string>(selected.Count);
        var errors = new List<string>();

        int targetW = Math.Max(64, (options.TargetWidth / 16) * 16);
        int targetH = Math.Max(64, (options.TargetHeight / 16) * 16);
        int targetFps = Math.Clamp(options.TargetFps, 4, 60);
        int targetFrames = Math.Clamp(options.TargetFrameCount, 9, 257);

        for (int i = 0; i < selected.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var clip = selected[i];
            string safeStem = DatasetPrepEngine.SanitizeFolderToken(Path.GetFileNameWithoutExtension(clip.FullPath));
            if (safeStem.Length > 48) safeStem = safeStem[..48];

            bool isMp4 = clip.Extension.Equals(".mp4", StringComparison.OrdinalIgnoreCase);
            bool alreadyCompliant = isMp4 &&
                                    clip.Width == targetW &&
                                    clip.Height == targetH &&
                                    Math.Abs(clip.Fps - targetFps) <= 0.5 &&
                                    clip.FrameCount > 0 && clip.FrameCount <= targetFrames &&
                                    (!options.StripAudio || !clip.HasAudio);

            bool shouldTranscode = ffmpegAvailable && !alreadyCompliant;
            string outExt = shouldTranscode ? ".mp4" : clip.Extension.ToLowerInvariant();
            string outFileName = $"{i + 1:D6}_{safeStem}{outExt}";
            string outFilePath = Path.Combine(videoDir, outFileName);
            string outTxtPath = Path.ChangeExtension(outFilePath, ".txt");

            // Resolve caption (preserve sibling .txt/.caption or synthesize with trigger).
            string caption = ResolveClipCaption(clip, options, out bool preserved);
            if (preserved) capsPreserved++; else capsWritten++;

            if (options.DryRun)
            {
                exported++;
                exportedBytes += clip.SizeBytes;
                if (shouldTranscode) transcoded++;
                else if (options.HardlinkCleanMp4WhenPossible) hardlinked++;
                else copied++;
                progress?.Report((i + 1, selected.Count, $"[dry-run] {clip.RelativePath} -> {outFileName}"));
                continue;
            }

            try
            {
                if (shouldTranscode)
                {
                    await TranscodeClipWithFfmpegAsync(
                        clip.FullPath,
                        outFilePath,
                        targetW,
                        targetH,
                        targetFps,
                        targetFrames,
                        options.StripAudio,
                        ct).ConfigureAwait(false);
                    transcoded++;
                }
                else if (options.HardlinkCleanMp4WhenPossible && TryHardlink(clip.FullPath, outFilePath))
                {
                    hardlinked++;
                }
                else
                {
                    File.Copy(clip.FullPath, outFilePath, overwrite: true);
                    copied++;
                }

                await File.WriteAllTextAsync(outTxtPath, caption, Utf8NoBom, ct).ConfigureAwait(false);
                long outLen = File.Exists(outFilePath) ? new FileInfo(outFilePath).Length : clip.SizeBytes;
                exportedBytes += outLen;
                exported++;

                manifestLines.Add(JsonSerializer.Serialize(new
                {
                    file_name = $"videos/{outFileName}",
                    text = caption
                }));

                progress?.Report((i + 1, selected.Count, $"{clip.RelativePath} -> {outFileName}"));
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception ex)
            {
                failed++;
                errors.Add($"{clip.RelativePath}: {ex.Message}");
                progress?.Report((i + 1, selected.Count, $"[ERR] {clip.RelativePath}"));
            }
        }

        if (!options.DryRun)
        {
            await File.WriteAllTextAsync(
                manifestPath,
                string.Join("\n", manifestLines) + (manifestLines.Count > 0 ? "\n" : ""),
                Utf8NoBom,
                ct).ConfigureAwait(false);

            string toml = BuildMusubiVideoDatasetToml(targetW, targetH, targetFrames, batchSize: 1);
            await File.WriteAllTextAsync(tomlPath, toml, Utf8NoBom, ct).ConfigureAwait(false);
        }

        return new VideoPrepSummary
        {
            OutputVideoDirectory = videoDir,
            ManifestPath = manifestPath,
            MusubiTomlPath = tomlPath,
            ExportedClips = exported,
            TranscodedClips = transcoded,
            HardlinkedClips = hardlinked,
            CopiedClips = copied,
            CaptionsPreserved = capsPreserved,
            CaptionsWritten = capsWritten,
            SkippedClips = skipped,
            FailedClips = failed,
            ExportedBytes = exportedBytes,
            DryRun = options.DryRun,
            Errors = errors
        };
    }

    /// <summary>
    /// Auto-captions all video/animated clips in a directory by extracting evenly spaced keyframes via ffmpeg
    /// and running either Local WD14 ONNX consensus tagging or Ollama/OpenAI VLM captioning.
    /// </summary>
    public static async Task<AutoCaptionSummary> CaptionVideosAsync(
        VideoCaptionOptions options,
        IProgress<(int Done, int Total, string CurrentFile)>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(options.DatasetDirectory) || !Directory.Exists(options.DatasetDirectory))
        {
            throw new DirectoryNotFoundException($"Video directory not found: {options.DatasetDirectory}");
        }
        if (!IsFfmpegAvailable())
        {
            throw new InvalidOperationException("ffmpeg was not found on PATH. Install ffmpeg to extract video keyframes for auto-captioning.");
        }

        progress?.Report((0, 0, "Scanning video/GIF clips..."));
        var scan = await ScanAsync(
            options.DatasetDirectory,
            new VideoScanOptions
            {
                MinShortSide = 1,
                MinDurationSeconds = 0,
                MaxDurationSeconds = 36000,
                MaxAspectRatio = 100,
                ComputeContentHashes = options.SkipDuplicates,
                UseFfprobe = true
            },
            ct: ct).ConfigureAwait(false);

        int skippedDupes = 0;
        var uniqueClips = new List<VideoClipEntry>();
        foreach (var c in scan.Entries)
        {
            if (c.Flags.HasFlag(VideoExclusionFlags.CorruptClip)) continue;
            if (options.SkipDuplicates && c.Flags.HasFlag(VideoExclusionFlags.DuplicateHash))
            {
                skippedDupes++;
                continue;
            }
            uniqueClips.Add(c);
        }

        var targets = uniqueClips
            .Take(options.MaxClips > 0 ? options.MaxClips : int.MaxValue)
            .ToList();

        int total = targets.Count;
        int skippedExisting = 0;
        var toCaption = new List<VideoClipEntry>();
        foreach (var clip in targets)
        {
            string txtPath = Path.ChangeExtension(clip.FullPath, ".txt");
            if (!options.OverwriteExisting && File.Exists(txtPath))
            {
                string existing = await File.ReadAllTextAsync(txtPath, ct).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(existing))
                {
                    skippedExisting++;
                    continue;
                }
            }
            toCaption.Add(clip);
        }

        if (toCaption.Count == 0)
        {
            return new AutoCaptionSummary
            {
                ResolvedModelName = options.Engine == CaptionEngine.Wd14Onnx
                    ? $"WD14 Video ({Wd14Tagger.ResolveModelId(options.Wd14ModelId)})"
                    : $"VLM Video ({options.ModelName})",
                TotalImages = total,
                SkippedExistingCount = skippedExisting,
                SkippedDuplicateCount = skippedDupes
            };
        }

        string tempFramesRoot = Path.Combine(Path.GetTempPath(), $"loraforge_vidframes_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempFramesRoot);

        int captioned = 0, failed = 0, refused = 0;
        var errors = new List<string>();
        var writtenByStem = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        string resolvedModel = options.Engine == CaptionEngine.Wd14Onnx
            ? $"WD14 Video ({Wd14Tagger.ResolveModelId(options.Wd14ModelId)})"
            : options.ModelName;

        try
        {
            int kFrames = Math.Clamp(options.KeyframesPerClip, 1, 5);
            var clipFrameMap = new List<(VideoClipEntry Clip, List<string> FramePaths)>(toCaption.Count);

            progress?.Report((0, 0, $"Extracting {kFrames} keyframes per clip ({toCaption.Count:N0} clips) via ffmpeg..."));
            for (int i = 0; i < toCaption.Count; i++)
            {
                ct.ThrowIfCancellationRequested();
                var clip = toCaption[i];
                try
                {
                    var frames = await ExtractKeyframesAsync(clip, tempFramesRoot, i, kFrames, ct).ConfigureAwait(false);
                    if (frames.Count == 0)
                    {
                        failed++;
                        errors.Add($"{clip.RelativePath}: ffmpeg extracted 0 keyframes");
                    }
                    else
                    {
                        clipFrameMap.Add((clip, frames));
                    }
                }
                catch (Exception ex)
                {
                    failed++;
                    errors.Add($"{clip.RelativePath}: keyframe extract failed: {ex.Message}");
                }
            }

            if (clipFrameMap.Count > 0)
            {
                // Run a single batched pass over all extracted keyframes (huge speed win for WD14 ONNX!).
                var frameCapOpts = new AutoCaptionOptions
                {
                    DatasetDirectory = tempFramesRoot,
                    Engine = options.Engine,
                    TriggerWord = "",
                    Wd14ModelId = options.Wd14ModelId,
                    Wd14Threshold = options.Wd14Threshold,
                    Wd14CharacterThreshold = options.Wd14CharacterThreshold,
                    Wd14IncludeRating = options.Wd14IncludeRating,
                    Wd14ExcludeTags = options.Wd14ExcludeTags,
                    EndpointUrl = options.EndpointUrl,
                    ModelName = options.ModelName,
                    ApiKey = options.ApiKey,
                    Style = options.Engine == CaptionEngine.Wd14Onnx ? CaptionStyle.BooruTags : CaptionStyle.NaturalLanguage,
                    Prompt = options.Prompt,
                    OverwriteExisting = true,
                    SkipDuplicates = false,
                    SkipNearDuplicates = false,
                    UsePersistentIndex = false,
                    SyncMetadataJsonl = false,
                    MaxTagCount = options.MaxTagCount
                };

                progress?.Report((0, 0, $"Tagging {clipFrameMap.Sum(x => x.FramePaths.Count):N0} extracted keyframes..."));
                AutoCaptionSummary frameRes = options.Engine == CaptionEngine.Wd14Onnx
                    ? await Wd14Tagger.TagDirectoryAsync(frameCapOpts, ct: ct).ConfigureAwait(false)
                    : await AutoCaptioner.CaptionDirectoryAsync(frameCapOpts, ct: ct).ConfigureAwait(false);

                if (!string.IsNullOrWhiteSpace(frameRes.ResolvedModelName))
                {
                    resolvedModel = frameRes.ResolvedModelName;
                }
                refused = frameRes.RefusedCount;

                int doneClips = skippedExisting + failed;
                foreach (var (clip, frames) in clipFrameMap)
                {
                    ct.ThrowIfCancellationRequested();
                    var frameTexts = new List<string>(frames.Count);
                    foreach (string fp in frames)
                    {
                        string fTxt = Path.ChangeExtension(fp, ".txt");
                        if (File.Exists(fTxt))
                        {
                            string t = (await File.ReadAllTextAsync(fTxt, ct).ConfigureAwait(false)).Trim();
                            if (!string.IsNullOrWhiteSpace(t)) frameTexts.Add(t);
                        }
                    }

                    if (frameTexts.Count == 0)
                    {
                        failed++;
                        doneClips++;
                        errors.Add($"{clip.RelativePath}: no caption produced for extracted keyframes");
                        continue;
                    }

                    string finalCaption = options.Engine == CaptionEngine.Wd14Onnx
                        ? MergeKeyframeCaptions(frameTexts, options.TriggerWord, options.MaxTagCount)
                        : AutoCaptioner.NormalizeCaption(frameTexts[frameTexts.Count / 2], options.TriggerWord, CaptionStyle.NaturalLanguage);

                    string sidecarPath = Path.ChangeExtension(clip.FullPath, ".txt");
                    await File.WriteAllTextAsync(sidecarPath, finalCaption, Utf8NoBom, ct).ConfigureAwait(false);
                    writtenByStem[Path.GetFileNameWithoutExtension(clip.FullPath)] = finalCaption;
                    captioned++;
                    doneClips++;
                    progress?.Report((doneClips, total, $"{clip.RelativePath} -> {(finalCaption.Length <= 80 ? finalCaption : finalCaption[..77] + "...")}"));
                }
            }
        }
        finally
        {
            try { if (Directory.Exists(tempFramesRoot)) Directory.Delete(tempFramesRoot, recursive: true); } catch { }
        }

        bool syncedJsonl = writtenByStem.Count > 0 &&
                           CaptionCurator.SyncMetadataJsonlFiles(Path.GetFullPath(options.DatasetDirectory), writtenByStem);

        return new AutoCaptionSummary
        {
            ResolvedModelName = resolvedModel,
            TotalImages = total,
            CaptionedCount = captioned,
            SkippedExistingCount = skippedExisting,
            SkippedDuplicateCount = skippedDupes,
            RefusedCount = refused,
            FailedCount = failed,
            MetadataJsonlSynced = syncedJsonl,
            Errors = errors
        };
    }

    /// <summary>Builds a musubi-tuner compatible dataset_video.toml configuration for Wan 2.1/2.2 and LTX-2.</summary>
    public static string BuildMusubiVideoDatasetToml(int width, int height, int targetFrames, int batchSize) => $"""
        # Generated by LoRA Forge (Video LoRA — musubi-tuner dataset config)
        [general]
        resolution = [{width}, {height}]
        caption_extension = ".txt"
        batch_size = {Math.Max(1, batchSize)}
        enable_bucket = true
        bucket_no_upscale = false

        [[datasets]]
        video_directory = "./videos"
        cache_directory = "./cache_latents"
        target_frames = [{targetFrames}]
        frame_extraction = "head"
        source_fps = 16.0
        """;

    /// <summary>Emits a cloud-side Python video keyframe auto-captioner (ffmpeg + WD14 ONNX) for remote GPU/TPU bundles.</summary>
    public static string EmitCloudVideoAutoCaptionScript(string triggerWord, int keyframesPerClip = 3)
    {
        string safeTrig = TrainingConfigEmitter.EscapeBashDoubleQuoted(triggerWord.Trim());
        int k = Math.Clamp(keyframesPerClip, 1, 5);
        return $$"""
            #!/usr/bin/env python3
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            '''
            LoRA Forge — Cloud-Side Video Keyframe Auto-Captioner (ffmpeg + WD14 Tagger v3 ONNX)
            Extracts evenly spaced keyframes per video/GIF clip and merges consensus Danbooru tags
            into sibling .txt sidecars and metadata.jsonl before Wan 2.1/2.2 or LTX-2 LoRA training.

            Usage:
              python3 auto_caption_video.py --dir ./videos --manifest ./metadata.jsonl --trigger "{{safeTrig}}"
            '''
            import argparse
            import csv
            import json
            import subprocess
            import tempfile
            from collections import Counter
            from pathlib import Path

            import numpy as np
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from PIL import Image, ImageOps

            VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".gif"}


            def probe_duration(path: Path) -> float:
                try:
                    out = subprocess.check_output(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                        stderr=subprocess.DEVNULL,
                        text=True,
                    ).strip()
                    return max(0.0, float(out))
                except Exception:
                    return 0.0


            def extract_frames(video_path: Path, out_dir: Path, count: int) -> list[Path]:
                dur = probe_duration(video_path)
                fracs = [0.5] if count == 1 else [0.2 + (0.6 * i / (count - 1)) for i in range(count)]
                frames = []
                for idx, frac in enumerate(fracs):
                    ts = max(0.0, dur * frac)
                    dst = out_dir / f"frame_{idx:02d}.jpg"
                    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(dst)]
                    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if dst.exists() and dst.stat().st_size > 0:
                        frames.append(dst)
                return frames


            def main():
                ap = argparse.ArgumentParser()
                ap.add_argument("--dir", required=True)
                ap.add_argument("--manifest", default="./metadata.jsonl")
                ap.add_argument("--trigger", default="{{safeTrig}}")
                ap.add_argument("--repo", default="SmilingWolf/wd-swinv2-tagger-v3")
                ap.add_argument("--threshold", type=float, default=0.35)
                ap.add_argument("--keyframes", type=int, default={{k}})
                ap.add_argument("--overwrite", action="store_true")
                args = ap.parse_args()

                root = Path(args.dir)
                clips = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
                if not clips:
                    print(f"No video clips found under {root}")
                    return

                model_path = hf_hub_download(repo_id=args.repo, filename="model.onnx")
                tags_path = hf_hub_download(repo_id=args.repo, filename="selected_tags.csv")
                tag_names, general_idx = [], []
                with open(tags_path, "r", encoding="utf-8") as f:
                    for idx, row in enumerate(csv.DictReader(f)):
                        tag_names.append(row["name"].replace("_", " "))
                        if int(row["category"]) == 0:
                            general_idx.append(idx)

                providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in ort.get_available_providers()]
                sess = ort.InferenceSession(model_path, providers=providers)
                in_name = sess.get_inputs()[0].name
                size = int(sess.get_inputs()[0].shape[1])

                captions = {}
                for idx, clip in enumerate(clips, 1):
                    txt_path = clip.with_suffix(".txt")
                    if not args.overwrite and txt_path.exists() and txt_path.read_text(encoding="utf-8").strip():
                        captions[clip.name] = txt_path.read_text(encoding="utf-8").strip()
                        continue

                    votes = Counter()
                    with tempfile.TemporaryDirectory() as tmp:
                        for fp in extract_frames(clip, Path(tmp), max(1, args.keyframes)):
                            img = ImageOps.exif_transpose(Image.open(fp)).convert("RGB")
                            side = max(img.size)
                            canvas = Image.new("RGB", (side, side), (255, 255, 255))
                            canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
                            arr = np.asarray(canvas.resize((size, size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]
                            probs = sess.run(None, {in_name: np.expand_dims(arr, 0)})[0][0]
                            for k_idx in general_idx:
                                if probs[k_idx] >= args.threshold:
                                    votes[tag_names[k_idx]] += 1

                    tags = [t for t, _ in votes.most_common(40)]
                    if args.trigger and args.trigger.lower() not in {t.lower() for t in tags}:
                        tags.insert(0, args.trigger)
                    cap = ", ".join(tags) if tags else args.trigger
                    txt_path.write_text(cap, encoding="utf-8")
                    captions[clip.name] = cap
                    if idx % 25 == 0 or idx == len(clips):
                        print(f"[WD14-Video] Captioned {idx}/{len(clips)} clips")

                manifest = Path(args.manifest)
                if manifest.exists():
                    rows = []
                    for line in manifest.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        name = Path(row.get("file_name", "")).name
                        if name in captions:
                            row["text"] = captions[name]
                        rows.append(json.dumps(row, ensure_ascii=False))
                    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")


            if __name__ == "__main__":
                main()
            """;
    }

    private static async Task<VideoClipEntry> ProbeSingleClipAsync(
        string root,
        string path,
        VideoScanOptions options,
        bool useFfprobe,
        CancellationToken ct)
    {
        var fi = new FileInfo(path);
        string rel = Path.GetRelativePath(root, path);
        string? relDir = Path.GetDirectoryName(rel);
        string subfolder = string.IsNullOrEmpty(relDir) ? "(root)" : relDir.Replace('\\', '/');
        string ext = fi.Extension.ToLowerInvariant();

        var header = ImageHeaderParser.ParseFile(path);
        MediaFormat format = header.Format;
        if (format == MediaFormat.Unknown)
        {
            format = ext switch
            {
                ".mp4" or ".m4v" or ".mov" => MediaFormat.Mp4,
                ".webm" or ".mkv" => MediaFormat.WebM,
                ".gif" => MediaFormat.Gif,
                ".webp" => MediaFormat.WebP,
                ".png" or ".apng" => MediaFormat.Png,
                _ => MediaFormat.Unknown
            };
        }

        int width = header.Width;
        int height = header.Height;
        double fps = 0.0;
        double duration = 0.0;
        int frameCount = 0;
        string codec = "";
        bool hasAudio = false;
        bool corrupt = header.Kind == MediaKind.Corrupt && !useFfprobe;

        if (useFfprobe)
        {
            var probed = await RunFfprobeAsync(path, ct).ConfigureAwait(false);
            if (probed is not null)
            {
                width = probed.Value.Width > 0 ? probed.Value.Width : width;
                height = probed.Value.Height > 0 ? probed.Value.Height : height;
                fps = probed.Value.Fps;
                duration = probed.Value.DurationSeconds;
                frameCount = probed.Value.FrameCount;
                codec = probed.Value.Codec;
                hasAudio = probed.Value.HasAudio;
                corrupt = width <= 0 || height <= 0;
            }
            else if (width <= 0 || height <= 0)
            {
                corrupt = true;
            }
        }
        else if (format == MediaFormat.Gif && width > 0 && height > 0)
        {
            codec = "gif";
            fps = 12.0;
            duration = 2.0;
            frameCount = 24;
        }
        else if (format == MediaFormat.Mp4 && fi.Length >= 24)
        {
            codec = "mp4";
            corrupt = false;
        }

        var flags = VideoExclusionFlags.None;
        if (corrupt)
        {
            flags |= VideoExclusionFlags.CorruptClip;
        }
        else
        {
            if (width > 0 && height > 0)
            {
                int shortSide = Math.Min(width, height);
                if (shortSide < options.MinShortSide) flags |= VideoExclusionFlags.LowResolution;
                double ar = Math.Max((double)width / height, (double)height / width);
                if (ar > options.MaxAspectRatio) flags |= VideoExclusionFlags.ExtremeAspectRatio;
            }
            if (duration > 0)
            {
                if (options.MinDurationSeconds > 0 && duration < options.MinDurationSeconds) flags |= VideoExclusionFlags.TooShort;
                if (options.MaxDurationSeconds > 0 && duration > options.MaxDurationSeconds) flags |= VideoExclusionFlags.TooLong;
            }
        }

        string? sha256 = null;
        if (options.ComputeContentHashes && !corrupt)
        {
            await using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 65536, useAsync: true);
            byte[] hash = await SHA256.HashDataAsync(fs, ct).ConfigureAwait(false);
            sha256 = Convert.ToHexString(hash);
        }

        string txtSidecar = Path.ChangeExtension(path, ".txt");
        string capSidecar = Path.ChangeExtension(path, ".caption");
        string? sidecar = File.Exists(txtSidecar) ? txtSidecar : (File.Exists(capSidecar) ? capSidecar : null);
        bool hasCaption = false;
        string? capPreview = null;
        if (sidecar is not null)
        {
            string rawCap = (await File.ReadAllTextAsync(sidecar, ct).ConfigureAwait(false)).Trim();
            if (!string.IsNullOrWhiteSpace(rawCap))
            {
                hasCaption = true;
                capPreview = rawCap.Length <= 110 ? rawCap : rawCap[..107] + "...";
            }
        }

        return new VideoClipEntry
        {
            FullPath = path,
            RelativePath = rel,
            Subfolder = subfolder,
            SizeBytes = fi.Length,
            Extension = ext,
            Format = format,
            Width = width,
            Height = height,
            Fps = Math.Round(fps, 2),
            DurationSeconds = Math.Round(duration, 2),
            FrameCount = frameCount,
            Codec = codec,
            HasAudio = hasAudio,
            Sha256 = sha256,
            HasCaption = hasCaption,
            CaptionPreview = capPreview,
            Flags = flags
        };
    }

    private readonly record struct FfprobeMetadata(
        int Width,
        int Height,
        double Fps,
        double DurationSeconds,
        int FrameCount,
        string Codec,
        bool HasAudio);

    private static async Task<FfprobeMetadata?> RunFfprobeAsync(string path, CancellationToken ct)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "ffprobe",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                StandardOutputEncoding = Encoding.UTF8
            };
            psi.ArgumentList.Add("-v");
            psi.ArgumentList.Add("quiet");
            psi.ArgumentList.Add("-print_format");
            psi.ArgumentList.Add("json");
            psi.ArgumentList.Add("-show_format");
            psi.ArgumentList.Add("-show_streams");
            psi.ArgumentList.Add(path);

            using var proc = Process.Start(psi);
            if (proc is null) return null;
            using var reg = ct.Register(() => { try { if (!proc.HasExited) proc.Kill(); } catch { } });

            string stdout = await proc.StandardOutput.ReadToEndAsync(ct).ConfigureAwait(false);
            await proc.WaitForExitAsync(ct).ConfigureAwait(false);
            if (proc.ExitCode != 0 || string.IsNullOrWhiteSpace(stdout)) return null;

            using var doc = JsonDocument.Parse(stdout);
            int width = 0, height = 0, frames = 0;
            double fps = 0.0, duration = 0.0;
            string codec = "";
            bool hasAudio = false;

            if (doc.RootElement.TryGetProperty("format", out var fmt) &&
                fmt.TryGetProperty("duration", out var fmtDur) &&
                double.TryParse(fmtDur.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double fd))
            {
                duration = fd;
            }

            if (doc.RootElement.TryGetProperty("streams", out var streams) && streams.ValueKind == JsonValueKind.Array)
            {
                foreach (var st in streams.EnumerateArray())
                {
                    string ctype = st.TryGetProperty("codec_type", out var ctEl) ? (ctEl.GetString() ?? "") : "";
                    if (ctype == "audio")
                    {
                        hasAudio = true;
                    }
                    else if (ctype == "video" && width == 0)
                    {
                        if (st.TryGetProperty("width", out var wEl) && wEl.TryGetInt32(out int w)) width = w;
                        if (st.TryGetProperty("height", out var hEl) && hEl.TryGetInt32(out int h)) height = h;
                        if (st.TryGetProperty("codec_name", out var cnEl)) codec = cnEl.GetString() ?? "";
                        if (st.TryGetProperty("avg_frame_rate", out var afr)) fps = ParseFrameRate(afr.GetString());
                        if (fps <= 0 && st.TryGetProperty("r_frame_rate", out var rfr)) fps = ParseFrameRate(rfr.GetString());
                        if (duration <= 0 && st.TryGetProperty("duration", out var sdEl) &&
                            double.TryParse(sdEl.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double sd))
                        {
                            duration = sd;
                        }
                        if (st.TryGetProperty("nb_frames", out var nfEl) && int.TryParse(nfEl.GetString(), out int nf))
                        {
                            frames = nf;
                        }
                    }
                }
            }

            if (frames <= 0 && duration > 0 && fps > 0)
            {
                frames = (int)Math.Round(duration * fps);
            }

            return new FfprobeMetadata(width, height, fps, duration, frames, codec, hasAudio);
        }
        catch
        {
            return null;
        }
    }

    private static async Task TranscodeClipWithFfmpegAsync(
        string inputPath,
        string outputPath,
        int targetW,
        int targetH,
        int targetFps,
        int targetFrames,
        bool stripAudio,
        CancellationToken ct)
    {
        // Fit inside targetW x targetH while preserving aspect ratio, then center-crop to 16px-aligned
        // dimensions (required by Wan 2.1/2.2 16x spatial VAE and libx264/yuv420p without black letterbox bars).
        string vf = $"fps={targetFps},scale={targetW}:{targetH}:force_original_aspect_ratio=decrease:flags=lanczos,crop=trunc(iw/16)*16:trunc(ih/16)*16";

        var psi = new ProcessStartInfo
        {
            FileName = "ffmpeg",
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true
        };
        psi.ArgumentList.Add("-y");
        psi.ArgumentList.Add("-v");
        psi.ArgumentList.Add("error");
        psi.ArgumentList.Add("-i");
        psi.ArgumentList.Add(inputPath);
        psi.ArgumentList.Add("-vf");
        psi.ArgumentList.Add(vf);
        psi.ArgumentList.Add("-frames:v");
        psi.ArgumentList.Add(targetFrames.ToString(CultureInfo.InvariantCulture));
        psi.ArgumentList.Add("-c:v");
        psi.ArgumentList.Add("libx264");
        psi.ArgumentList.Add("-pix_fmt");
        psi.ArgumentList.Add("yuv420p");
        psi.ArgumentList.Add("-crf");
        psi.ArgumentList.Add("18");
        psi.ArgumentList.Add("-preset");
        psi.ArgumentList.Add("medium");
        psi.ArgumentList.Add("-movflags");
        psi.ArgumentList.Add("+faststart");
        if (stripAudio)
        {
            psi.ArgumentList.Add("-an");
        }
        psi.ArgumentList.Add(outputPath);

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to launch ffmpeg.");
        using var reg = ct.Register(() => { try { if (!proc.HasExited) proc.Kill(); } catch { } });
        string stderr = await proc.StandardError.ReadToEndAsync(ct).ConfigureAwait(false);
        await proc.WaitForExitAsync(ct).ConfigureAwait(false);
        if (proc.ExitCode != 0)
        {
            throw new InvalidOperationException($"ffmpeg failed (exit {proc.ExitCode}): {stderr.Trim()}");
        }
    }

    private static async Task<List<string>> ExtractKeyframesAsync(
        VideoClipEntry clip,
        string tempRoot,
        int clipIndex,
        int count,
        CancellationToken ct)
    {
        var extracted = new List<string>(count);
        double dur = clip.DurationSeconds > 0.1 ? clip.DurationSeconds : 0.0;
        double[] fracs = count == 1
            ? [0.5]
            : Enumerable.Range(0, count).Select(i => 0.20 + (0.60 * i / (count - 1))).ToArray();

        for (int k = 0; k < fracs.Length; k++)
        {
            double ts = Math.Max(0.0, dur * fracs[k]);
            string dst = Path.Combine(tempRoot, $"c{clipIndex:D6}_f{k:D2}.jpg");

            var psi = new ProcessStartInfo
            {
                FileName = "ffmpeg",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            psi.ArgumentList.Add("-y");
            psi.ArgumentList.Add("-v");
            psi.ArgumentList.Add("error");
            if (ts > 0.01)
            {
                psi.ArgumentList.Add("-ss");
                psi.ArgumentList.Add(ts.ToString("0.###", CultureInfo.InvariantCulture));
            }
            psi.ArgumentList.Add("-i");
            psi.ArgumentList.Add(clip.FullPath);
            psi.ArgumentList.Add("-frames:v");
            psi.ArgumentList.Add("1");
            psi.ArgumentList.Add("-q:v");
            psi.ArgumentList.Add("2");
            psi.ArgumentList.Add(dst);

            using var proc = Process.Start(psi);
            if (proc is null) continue;
            using var reg = ct.Register(() => { try { if (!proc.HasExited) proc.Kill(); } catch { } });
            await proc.WaitForExitAsync(ct).ConfigureAwait(false);

            if (File.Exists(dst) && new FileInfo(dst).Length > 0)
            {
                extracted.Add(dst);
            }
        }

        return extracted;
    }

    private static string ResolveClipCaption(VideoClipEntry clip, VideoPrepOptions options, out bool preserved)
    {
        preserved = false;
        string trig = options.TriggerWord?.Trim() ?? string.Empty;

        if (options.PreserveExistingCaptions)
        {
            string txt = Path.ChangeExtension(clip.FullPath, ".txt");
            string cap = Path.ChangeExtension(clip.FullPath, ".caption");
            string? src = File.Exists(txt) ? txt : (File.Exists(cap) ? cap : null);
            if (src is not null)
            {
                string existing = File.ReadAllText(src).Trim();
                if (!string.IsNullOrWhiteSpace(existing))
                {
                    preserved = true;
                    if (!string.IsNullOrEmpty(trig) && !existing.Contains(trig, StringComparison.OrdinalIgnoreCase))
                    {
                        return $"{trig}, {existing}";
                    }
                    return existing;
                }
            }
        }

        string fallback = options.DefaultFallbackCaption?.Trim() ?? string.Empty;
        if (!string.IsNullOrEmpty(trig) && !string.IsNullOrEmpty(fallback)) return $"{trig}, {fallback}";
        return !string.IsNullOrEmpty(trig) ? trig : fallback;
    }

    private static bool TryHardlink(string existingFile, string newLinkPath)
    {
        try
        {
            if (File.Exists(newLinkPath)) File.Delete(newLinkPath);
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                return CreateHardLinkW(newLinkPath, existingFile, IntPtr.Zero);
            }
            return link(existingFile, newLinkPath) == 0;
        }
        catch
        {
            return false;
        }
    }

    private static bool CheckToolAvailable(string tool)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = tool,
                Arguments = "-version",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc is null) return false;
            return proc.WaitForExit(3000) && proc.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }
}
