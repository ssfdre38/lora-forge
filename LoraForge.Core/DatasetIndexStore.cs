// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LoraForge.Core;

/// <summary>
/// Manages persistent per-dataset metadata/hash caches (.loraforge-index.json) so large
/// datasets only re-parse headers or recompute SHA-256 / perceptual dHash for new or modified files.
/// </summary>
public static class DatasetIndexStore
{
    public const string IndexFileName = ".loraforge-index.json";

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
        Converters = { new JsonStringEnumConverter() }
    };

    /// <summary>Returns the canonical index path inside <paramref name="rootDirectory"/>.</summary>
    public static string GetIndexPath(string rootDirectory) =>
        Path.Combine(Path.GetFullPath(rootDirectory), IndexFileName);

    /// <summary>Normalizes a relative path into forward-slash canonical key form.</summary>
    public static string NormalizeKey(string relativePath) =>
        relativePath.Replace('\\', '/');

    /// <summary>Returns true for LoRA Forge internal metadata and manifest files that should not be scanned as media.</summary>
    public static bool IsInternalMetadataFile(string filePath)
    {
        string name = Path.GetFileName(filePath);
        if (string.IsNullOrEmpty(name)) return false;

        return name.StartsWith(".loraforge", StringComparison.OrdinalIgnoreCase)
            || name.EndsWith(".loraforge.json", StringComparison.OrdinalIgnoreCase)
            || name.Equals("metadata.jsonl", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Attempts to load an existing dataset index from disk; returns an empty index if missing or unreadable.</summary>
    public static (DatasetIndexDocument Document, bool ExistsOnDisk) TryLoad(string rootDirectory)
    {
        string indexPath = GetIndexPath(rootDirectory);
        if (!File.Exists(indexPath))
        {
            return (new DatasetIndexDocument(), false);
        }

        try
        {
            string json = File.ReadAllText(indexPath, Utf8NoBom);
            var parsed = JsonSerializer.Deserialize<DatasetIndexDocument>(json, SerializerOptions);
            if (parsed is null)
            {
                return (new DatasetIndexDocument(), true);
            }

            var normalized = new Dictionary<string, DatasetIndexEntry>(StringComparer.OrdinalIgnoreCase);
            if (parsed.Entries is not null)
            {
                foreach (var (key, val) in parsed.Entries)
                {
                    if (!string.IsNullOrWhiteSpace(key) && val is not null)
                    {
                        normalized[NormalizeKey(key)] = val;
                    }
                }
            }

            return (parsed with
            {
                Entries = normalized,
                DuplicateGroups = parsed.DuplicateGroups ?? new List<DuplicateGroupEntry>()
            }, true);
        }
        catch
        {
            return (new DatasetIndexDocument(), false);
        }
    }

    /// <summary>Builds deterministic duplicate clusters grouped by primary image path from resolved scan entries.</summary>
    public static List<DuplicateGroupEntry> BuildDuplicateGroups(IReadOnlyList<MediaEntry> entries)
    {
        var exactGroups = new Dictionary<string, (string? Sha256, List<string> Dupes)>(StringComparer.OrdinalIgnoreCase);
        var nearGroups = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);

        foreach (MediaEntry entry in entries)
        {
            if (entry.Kind != MediaKind.StaticImage) continue;

            if (entry.Flags.HasFlag(ExclusionFlags.DuplicateHash) && !string.IsNullOrEmpty(entry.DuplicateOf))
            {
                string primary = NormalizeKey(entry.DuplicateOf);
                if (!exactGroups.TryGetValue(primary, out var group))
                {
                    group = (entry.Sha256, new List<string>());
                    exactGroups[primary] = group;
                }
                group.Dupes.Add(NormalizeKey(entry.RelativePath));
            }
            else if (entry.Flags.HasFlag(ExclusionFlags.NearDuplicate) && !string.IsNullOrEmpty(entry.NearDuplicateOf))
            {
                string primary = NormalizeKey(entry.NearDuplicateOf);
                if (!nearGroups.TryGetValue(primary, out var dupes))
                {
                    dupes = new List<string>();
                    nearGroups[primary] = dupes;
                }
                dupes.Add(NormalizeKey(entry.RelativePath));
            }
        }

        var result = new List<DuplicateGroupEntry>(exactGroups.Count + nearGroups.Count);
        foreach (var (primary, group) in exactGroups.OrderBy(kv => kv.Key, StringComparer.OrdinalIgnoreCase))
        {
            group.Dupes.Sort(StringComparer.OrdinalIgnoreCase);
            result.Add(new DuplicateGroupEntry
            {
                PrimaryRelativePath = primary,
                MatchType = "ExactSha256",
                Sha256 = group.Sha256,
                Duplicates = group.Dupes
            });
        }

        foreach (var (primary, dupes) in nearGroups.OrderBy(kv => kv.Key, StringComparer.OrdinalIgnoreCase))
        {
            dupes.Sort(StringComparer.OrdinalIgnoreCase);
            result.Add(new DuplicateGroupEntry
            {
                PrimaryRelativePath = primary,
                MatchType = "NearDHash",
                Duplicates = dupes
            });
        }

        return result;
    }

    /// <summary>Atomically writes the dataset index file into <paramref name="rootDirectory"/>; returns false on read-only mounts.</summary>
    public static bool TrySave(string rootDirectory, DatasetIndexDocument document)
    {
        ArgumentNullException.ThrowIfNull(document);
        string indexPath = GetIndexPath(rootDirectory);
        string tmpPath = $"{indexPath}.tmp.{Guid.NewGuid():N}";

        try
        {
            string json = JsonSerializer.Serialize(document, SerializerOptions);
            File.WriteAllText(tmpPath, json, Utf8NoBom);
            File.Move(tmpPath, indexPath, overwrite: true);
            return true;
        }
        catch
        {
            try
            {
                if (File.Exists(tmpPath)) File.Delete(tmpPath);
            }
            catch { }
            return false;
        }
    }
}
