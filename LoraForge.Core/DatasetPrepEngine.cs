// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace LoraForge.Core;

/// <summary>
/// Exports curated, deduplicated training images and synchronized caption sidecars into
/// clean Kohya/sd-scripts repeat folders or flat Diffusers JSONL layouts without mutating source files.
/// </summary>
public static partial class DatasetPrepEngine
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    /// <summary>Determines whether a scanned media entry passes the active curation filters.</summary>
    public static bool ShouldInclude(MediaEntry entry, DatasetPrepOptions options)
    {
        if (entry.Kind != MediaKind.StaticImage) return false;
        if (entry.Flags.HasFlag(ExclusionFlags.CorruptHeader)) return false;
        if (entry.Flags.HasFlag(ExclusionFlags.NonStaticMedia)) return false;
        if (!options.IncludeDuplicates && entry.Flags.HasFlag(ExclusionFlags.DuplicateHash)) return false;
        if (!options.IncludeNearDuplicates && entry.Flags.HasFlag(ExclusionFlags.NearDuplicate)) return false;
        if (!options.IncludeLowResolution && entry.Flags.HasFlag(ExclusionFlags.LowResolution)) return false;
        if (!options.IncludeExtremeAspect && entry.Flags.HasFlag(ExclusionFlags.ExtremeAspectRatio)) return false;
        return true;
    }

    /// <summary>Builds or previews a staged training directory and manifest from an audit report.</summary>
    public static DatasetPrepSummary Prepare(
        DatasetAuditReport report,
        DatasetPrepOptions options,
        IProgress<int>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(report);
        ArgumentNullException.ThrowIfNull(options);

        string safeTrigger = SanitizeFolderToken(options.TriggerWord);
        int repeats = Math.Max(1, options.Repeats);
        string outRoot = Path.GetFullPath(options.OutputDirectory);
        string trainDir = options.UseKohyaFolderLayout
            ? Path.Combine(outRoot, "train", $"{repeats}_{safeTrigger}")
            : Path.Combine(outRoot, "train", "images");

        int exported = 0, hardlinked = 0, copied = 0;
        int captionsWritten = 0, captionsPreserved = 0, skipped = 0;
        long exportedBytes = 0;

        if (!options.DryRun)
        {
            Directory.CreateDirectory(trainDir);
        }

        var manifestRecords = new List<object>();

        foreach (MediaEntry entry in report.Entries)
        {
            ct.ThrowIfCancellationRequested();

            if (entry.Kind == MediaKind.CaptionSidecar) continue;

            if (!ShouldInclude(entry, options))
            {
                skipped++;
                continue;
            }

            string stem = $"{exported + 1:D6}_{SanitizeFileStem(Path.GetFileNameWithoutExtension(entry.FullPath))}";
            string destExt = ResolveCanonicalExtension(entry);
            string destImagePath = Path.Combine(trainDir, stem + destExt);
            string destCaptionPath = Path.Combine(trainDir, stem + ".txt");

            (string captionText, bool wasPreserved) = BuildCaption(entry, options);

            if (!options.DryRun)
            {
                bool linked = options.HardlinkWhenPossible && TryCreateHardLink(entry.FullPath, destImagePath);
                if (linked)
                {
                    hardlinked++;
                }
                else
                {
                    File.Copy(entry.FullPath, destImagePath, overwrite: true);
                    copied++;
                }
                File.WriteAllText(destCaptionPath, captionText, Utf8NoBom);
            }

            if (wasPreserved) captionsPreserved++;
            else captionsWritten++;

            exported++;
            exportedBytes += entry.SizeBytes;

            if (progress is not null && (exported % 100 == 0))
            {
                progress.Report(exported);
            }

            manifestRecords.Add(new
            {
                file_name = Path.GetFileName(destImagePath),
                text = captionText,
                width = entry.Width,
                height = entry.Height,
                bucket = entry.BucketLabel,
                source = entry.RelativePath
            });
        }

        progress?.Report(exported);

        string manifestPath = Path.Combine(outRoot, "metadata.jsonl");
        if (!options.DryRun)
        {
            WriteJsonl(manifestPath, manifestRecords);
            if (!options.UseKohyaFolderLayout)
            {
                // Also write Hugging Face imagefolder-compatible metadata.jsonl alongside train/images.
                WriteJsonl(Path.Combine(trainDir, "metadata.jsonl"), manifestRecords);
            }
        }

        return new DatasetPrepSummary
        {
            OutputTrainDirectory = trainDir,
            ExportedImages = exported,
            HardlinkedImages = hardlinked,
            CopiedImages = copied,
            CaptionsWritten = captionsWritten,
            CaptionsPreserved = captionsPreserved,
            SkippedFiles = skipped,
            ExportedBytes = exportedBytes,
            DryRun = options.DryRun,
            ManifestPath = manifestPath
        };
    }

    /// <summary>Sanitizes a trigger token for deterministic Kohya repeat folder names.</summary>
    public static string SanitizeFolderToken(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return "concept";
        string cleaned = new string(raw.Trim()
            .Select(ch => char.IsLetterOrDigit(ch) || ch is '_' or '-' ? ch : '_')
            .ToArray());
        return string.IsNullOrWhiteSpace(cleaned) ? "concept" : cleaned;
    }

    private static void WriteJsonl(string path, List<object> records)
    {
        using var writer = new StreamWriter(path, append: false, Utf8NoBom);
        foreach (object rec in records)
        {
            writer.WriteLine(JsonSerializer.Serialize(rec));
        }
    }

    private static bool TryCreateHardLink(string existingSourcePath, string newLinkPath)
    {
        try
        {
            if (File.Exists(newLinkPath))
            {
                File.Delete(newLinkPath);
            }

            if (OperatingSystem.IsWindows())
            {
                return CreateHardLinkW(newLinkPath, existingSourcePath, IntPtr.Zero);
            }
            if (OperatingSystem.IsLinux() || OperatingSystem.IsMacOS())
            {
                return PosixLink(existingSourcePath, newLinkPath) == 0;
            }
            return false;
        }
        catch
        {
            return false;
        }
    }

    [LibraryImport("kernel32.dll", EntryPoint = "CreateHardLinkW", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CreateHardLinkW(string lpFileName, string lpExistingFileName, IntPtr lpSecurityAttributes);

    [LibraryImport("libc", EntryPoint = "link", SetLastError = true, StringMarshalling = StringMarshalling.Utf8)]
    private static partial int PosixLink(string oldpath, string newpath);

    private static (string Caption, bool WasPreserved) BuildCaption(MediaEntry entry, DatasetPrepOptions options)
    {
        if (options.PreserveExistingCaptions && entry.HasCaption)
        {
            string? sidecar = FindSidecarPath(entry.FullPath);
            if (sidecar is not null)
            {
                string existing = File.ReadAllText(sidecar).Trim();
                if (!string.IsNullOrWhiteSpace(existing))
                {
                    if (!string.IsNullOrWhiteSpace(options.TriggerWord) &&
                        !existing.Contains(options.TriggerWord, StringComparison.OrdinalIgnoreCase))
                    {
                        return ($"{options.TriggerWord.Trim()}, {existing}", true);
                    }
                    return (existing, true);
                }
            }
        }

        var parts = new List<string>();
        if (!string.IsNullOrWhiteSpace(options.TriggerWord))
        {
            parts.Add(options.TriggerWord.Trim());
        }

        if (options.NormalizeSubfolderTags && !string.IsNullOrWhiteSpace(entry.Subfolder) && entry.Subfolder != "(root)")
        {
            string cleaned = entry.Subfolder.Replace('/', ' ').Replace('_', ' ').Trim();
            if (!string.IsNullOrWhiteSpace(cleaned)) parts.Add(cleaned);
        }

        if (!string.IsNullOrWhiteSpace(options.DefaultFallbackTags))
        {
            parts.Add(options.DefaultFallbackTags.Trim());
        }

        return (string.Join(", ", parts), false);
    }

    private static string? FindSidecarPath(string imagePath)
    {
        string txt = Path.ChangeExtension(imagePath, ".txt");
        if (File.Exists(txt)) return txt;
        string cap = Path.ChangeExtension(imagePath, ".caption");
        return File.Exists(cap) ? cap : null;
    }

    private static string ResolveCanonicalExtension(MediaEntry entry) => entry.Format switch
    {
        MediaFormat.Png => ".png",
        MediaFormat.Jpeg => ".jpg",
        MediaFormat.WebP => ".webp",
        MediaFormat.Bmp => ".bmp",
        _ => entry.Extension.ToLowerInvariant()
    };

    private static string SanitizeFileStem(string raw)
    {
        string cleaned = new string(raw
            .Where(ch => char.IsLetterOrDigit(ch) || ch is '_' or '-')
            .Take(36)
            .ToArray());
        return string.IsNullOrWhiteSpace(cleaned) ? "sample" : cleaned;
    }
}
