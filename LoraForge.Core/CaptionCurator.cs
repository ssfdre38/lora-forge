// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace LoraForge.Core;

/// <summary>
/// Dataset-wide caption tag frequency analyzer and bulk hygiene mutator
/// (strip noise tags, find/replace, trigger prepend, dedupe, underscore cleanup, and metadata.jsonl sync).
/// </summary>
public static class CaptionCurator
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    public static readonly IReadOnlySet<string> DefaultNoiseTags = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "watermark", "web address", "twitter username", "instagram username",
        "patreon username", "patreon logo", "artist name", "signature", "dated",
        "copyright notice", "english text", "logo", "lowres", "blurry",
        "jpeg artifacts", "bad anatomy", "bad hands", "text"
    };

    /// <summary>Analyzes tag distribution and common training noise tags across all caption sidecars in a directory.</summary>
    public static TagAnalyticsReport Analyze(string rootDirectory, int topN = 50)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootDirectory);
        string fullRoot = Path.GetFullPath(rootDirectory);
        if (!Directory.Exists(fullRoot))
        {
            throw new DirectoryNotFoundException($"Directory not found: {fullRoot}");
        }

        string[] files = EnumerateCaptionFiles(fullRoot);
        var counts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var canonicalDisplay = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        int emptyCount = 0;
        long totalOccurrences = 0;

        foreach (string file in files)
        {
            string raw = File.ReadAllText(file);
            var tags = ParseTags(raw);
            if (tags.Count == 0)
            {
                emptyCount++;
                continue;
            }

            // Count per-file presence once for accurate coverage percentages while tracking total occurrences.
            var seenInFile = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string tag in tags)
            {
                totalOccurrences++;
                if (seenInFile.Add(tag))
                {
                    counts[tag] = counts.GetValueOrDefault(tag) + 1;
                    canonicalDisplay.TryAdd(tag, tag);
                }
            }
        }

        int denom = Math.Max(1, files.Length);
        var ordered = counts
            .OrderByDescending(kv => kv.Value)
            .ThenBy(kv => kv.Key, StringComparer.OrdinalIgnoreCase)
            .Select(kv => new TagFrequencyItem(
                canonicalDisplay[kv.Key],
                kv.Value,
                Math.Round(kv.Value * 100.0 / denom, 1)))
            .ToList();

        var noise = ordered
            .Where(item => DefaultNoiseTags.Contains(item.Tag))
            .ToList();

        return new TagAnalyticsReport
        {
            RootDirectory = fullRoot,
            CaptionFileCount = files.Length,
            EmptyCaptionCount = emptyCount,
            UniqueTagCount = counts.Count,
            TotalTagOccurrences = totalOccurrences,
            TopTags = ordered.Take(Math.Max(1, topN)).ToList(),
            DetectedNoiseTags = noise
        };
    }

    /// <summary>Applies bulk tag hygiene transformations across all caption sidecars in a directory.</summary>
    public static TagMutationSummary ApplyMutations(TagMutationOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        string fullRoot = Path.GetFullPath(options.RootDirectory);
        if (!Directory.Exists(fullRoot))
        {
            throw new DirectoryNotFoundException($"Directory not found: {fullRoot}");
        }

        string[] files = EnumerateCaptionFiles(fullRoot);
        var stripSet = new HashSet<string>(
            options.StripTags.Where(s => !string.IsNullOrWhiteSpace(s)).Select(s => s.Trim()),
            StringComparer.OrdinalIgnoreCase);

        var replaceMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (k, v) in options.ReplaceTags)
        {
            if (!string.IsNullOrWhiteSpace(k))
            {
                replaceMap[k.Trim()] = (v ?? string.Empty).Trim();
            }
        }

        string trigger = (options.EnsureTriggerPrefix ?? string.Empty).Trim();
        int modified = 0, removed = 0, replaced = 0, triggersPrepended = 0;
        var updatedByStem = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        foreach (string file in files)
        {
            string original = File.ReadAllText(file);
            var rawTags = ParseTags(original);
            var nextTags = new List<string>(rawTags.Count + 1);
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            foreach (string rawTag in rawTags)
            {
                string tag = rawTag;

                if (options.ReplaceUnderscoresWithSpaces &&
                    (string.IsNullOrEmpty(trigger) || !tag.Equals(trigger, StringComparison.OrdinalIgnoreCase)))
                {
                    tag = tag.Replace('_', ' ').Trim();
                }

                if (replaceMap.TryGetValue(tag, out string? replacement) ||
                    replaceMap.TryGetValue(rawTag, out replacement))
                {
                    if (string.IsNullOrWhiteSpace(replacement))
                    {
                        removed++;
                        continue;
                    }
                    if (!tag.Equals(replacement, StringComparison.Ordinal))
                    {
                        replaced++;
                        tag = replacement;
                    }
                }

                if (stripSet.Contains(tag) || stripSet.Contains(rawTag))
                {
                    removed++;
                    continue;
                }

                if (options.DeduplicateTags && !seen.Add(tag))
                {
                    removed++;
                    continue;
                }

                nextTags.Add(tag);
            }

            if (!string.IsNullOrEmpty(trigger) &&
                !nextTags.Any(t => t.Equals(trigger, StringComparison.OrdinalIgnoreCase)))
            {
                nextTags.Insert(0, trigger);
                triggersPrepended++;
            }

            string updated = string.Join(", ", nextTags);
            updatedByStem[Path.GetFileNameWithoutExtension(file)] = updated;

            if (!string.Equals(original.Trim(), updated, StringComparison.Ordinal))
            {
                modified++;
                if (!options.DryRun)
                {
                    File.WriteAllText(file, updated, Utf8NoBom);
                }
            }
        }

        bool syncedJsonl = false;
        if (options.SyncMetadataJsonl && !options.DryRun && modified > 0)
        {
            syncedJsonl = SyncMetadataJsonlFiles(fullRoot, updatedByStem);
        }

        return new TagMutationSummary
        {
            FilesScanned = files.Length,
            FilesModified = modified,
            TagsRemoved = removed,
            TagsReplaced = replaced,
            TriggersPrepended = triggersPrepended,
            MetadataJsonlSynced = syncedJsonl,
            DryRun = options.DryRun
        };
    }

    /// <summary>Parses a comma/newline delimited caption string into clean trimmed tags.</summary>
    public static List<string> ParseTags(string? raw)
    {
        var result = new List<string>();
        if (string.IsNullOrWhiteSpace(raw)) return result;

        foreach (string part in raw.Split([',', '\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string cleaned = part.Trim();
            if (cleaned.Length > 0)
            {
                result.Add(cleaned);
            }
        }
        return result;
    }

    private static string[] EnumerateCaptionFiles(string fullRoot) =>
        Directory.EnumerateFiles(fullRoot, "*", StorageBrowser.CreateSafeRecursiveOptions())
            .Where(f =>
            {
                if (StorageBrowser.IsIgnoredNasOrSystemPath(fullRoot, f)) return false;
                string ext = Path.GetExtension(f);
                return ext.Equals(".txt", StringComparison.OrdinalIgnoreCase)
                    || ext.Equals(".caption", StringComparison.OrdinalIgnoreCase);
            })
            .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
            .ToArray();

    /// <summary>Synchronizes updated sidecar captions into any matching metadata.jsonl manifests in or above <paramref name="fullRoot"/>.</summary>
    public static bool SyncMetadataJsonlFiles(string fullRoot, IReadOnlyDictionary<string, string> updatedByStem)
    {
        var candidates = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        string direct = Path.Combine(fullRoot, "metadata.jsonl");
        if (File.Exists(direct)) candidates.Add(direct);

        // Also check parent / grandparent (e.g. root/train/5_trigger -> root/metadata.jsonl)
        DirectoryInfo? parent = Directory.GetParent(fullRoot);
        if (parent is not null)
        {
            string p1 = Path.Combine(parent.FullName, "metadata.jsonl");
            if (File.Exists(p1)) candidates.Add(p1);
            DirectoryInfo? grand = parent.Parent;
            if (grand is not null)
            {
                string p2 = Path.Combine(grand.FullName, "metadata.jsonl");
                if (File.Exists(p2)) candidates.Add(p2);
            }
        }

        string nested = Path.Combine(fullRoot, "train", "images", "metadata.jsonl");
        if (File.Exists(nested)) candidates.Add(nested);

        bool anyUpdated = false;
        foreach (string jsonlPath in candidates)
        {
            var lines = File.ReadAllLines(jsonlPath);
            var outLines = new List<string>(lines.Length);
            bool changed = false;

            foreach (string line in lines)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                try
                {
                    JsonNode? node = JsonNode.Parse(line);
                    if (node is JsonObject obj && obj["file_name"]?.GetValue<string>() is string fn)
                    {
                        string stem = Path.GetFileNameWithoutExtension(fn);
                        if (updatedByStem.TryGetValue(stem, out string? newCaption))
                        {
                            obj["text"] = newCaption;
                            changed = true;
                        }
                        outLines.Add(obj.ToJsonString());
                        continue;
                    }
                }
                catch { }
                outLines.Add(line);
            }

            if (changed)
            {
                File.WriteAllText(jsonlPath, string.Join('\n', outLines) + "\n", Utf8NoBom);
                anyUpdated = true;
            }
        }

        return anyUpdated;
    }
}
