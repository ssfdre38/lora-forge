// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace LoraForge.Core;

/// <summary>
/// Fast binary metadata reader for SafeTensors LoRA files (Kohya ss_* / ModelSpec / PEFT headers)
/// with architecture, trigger, top-tag, and sidecar inspection aligned with Haven Diffusion.
/// </summary>
public static class SafeTensorsInspector
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly HashSet<string> IgnoredConceptFolderNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "img", "images", "train", "dataset", "reg", "regularization"
    };

    /// <summary>Reads header length, metadata fields, tensor counts, inferred architecture/rank, triggers, and sidecar metadata.</summary>
    public static SafeTensorsInspection Inspect(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fullPath = Path.GetFullPath(filePath);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException($"SafeTensors file not found: {fullPath}");
        }

        using var fs = new FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        if (fs.Length < 16)
        {
            throw new InvalidDataException("SafeTensors file header truncated (<16 bytes).");
        }

        Span<byte> lenBuf = stackalloc byte[8];
        fs.ReadExactly(lenBuf);
        ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(lenBuf);
        if (headerLen == 0 || headerLen > 64 * 1024 * 1024 || (long)headerLen + 8 > fs.Length)
        {
            throw new InvalidDataException($"Invalid SafeTensors header size: {headerLen}");
        }

        byte[] jsonBytes = new byte[headerLen];
        fs.ReadExactly(jsonBytes);

        using JsonDocument doc = JsonDocument.Parse(jsonBytes);
        var metadata = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        int tensorCount = 0;
        long totalTensorBytes = 0;
        int? inferredRank = null;
        string? keyArch = null;
        bool sawFluxBlocks = false;
        bool sawWanBlocks = false;
        bool sawLtxBlocks = false;
        bool sawTe2 = false;
        bool sawRawPeftPrefix = false;
        bool sawAlphaScalar = false;
        int maxCrossAttnInDim = 0;

        foreach (JsonProperty prop in doc.RootElement.EnumerateObject())
        {
            if (prop.NameEquals("__metadata__") && prop.Value.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty mp in prop.Value.EnumerateObject())
                {
                    metadata[mp.Name] = mp.Value.ValueKind == JsonValueKind.String
                        ? (mp.Value.GetString() ?? string.Empty)
                        : mp.Value.GetRawText();
                }
                continue;
            }

            if (prop.Value.ValueKind != JsonValueKind.Object) continue;
            tensorCount++;

            string name = prop.Name;
            if (name.StartsWith("base_model.model.", StringComparison.OrdinalIgnoreCase))
            {
                sawRawPeftPrefix = true;
            }
            if (name.EndsWith(".alpha", StringComparison.OrdinalIgnoreCase) ||
                name.EndsWith(".scale", StringComparison.OrdinalIgnoreCase))
            {
                sawAlphaScalar = true;
            }
            if (name.Contains("lora_wan", StringComparison.OrdinalIgnoreCase) ||
                (name.Contains("blocks.", StringComparison.OrdinalIgnoreCase) &&
                 (name.Contains(".self_attn.", StringComparison.OrdinalIgnoreCase) || name.Contains(".cross_attn.", StringComparison.OrdinalIgnoreCase))))
            {
                sawWanBlocks = true;
            }
            if (name.Contains("lora_ltx", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("video_embeddings_connector", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("audio_embeddings_connector", StringComparison.OrdinalIgnoreCase))
            {
                sawLtxBlocks = true;
            }
            if (name.Contains("double_blocks", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("single_blocks", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("single_transformer_blocks", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("lora_flux", StringComparison.OrdinalIgnoreCase))
            {
                sawFluxBlocks = true;
            }
            if (name.Contains("lora_te2", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("text_encoder_2", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("add_embedding", StringComparison.OrdinalIgnoreCase))
            {
                sawTe2 = true;
            }

            if (prop.Value.TryGetProperty("data_offsets", out var offsets) &&
                offsets.ValueKind == JsonValueKind.Array &&
                offsets.GetArrayLength() == 2)
            {
                long start = offsets[0].GetInt64();
                long end = offsets[1].GetInt64();
                if (end >= start) totalTensorBytes += (end - start);
            }

            if (prop.Value.TryGetProperty("shape", out var shape) &&
                shape.ValueKind == JsonValueKind.Array &&
                shape.GetArrayLength() >= 2)
            {
                int d0 = shape[0].GetInt32();
                int d1 = shape[1].GetInt32();

                if (inferredRank is null &&
                    (name.Contains("lora_down", StringComparison.OrdinalIgnoreCase) ||
                     name.Contains("lora_A", StringComparison.OrdinalIgnoreCase)))
                {
                    int minRank = Math.Min(d0, d1);
                    if (minRank > 0 && minRank <= 512) inferredRank = minRank;
                }

                // Cross-attention K/V input projection dim distinguishes SD1.5 (768), SD2 (1024), SDXL (2048).
                if ((name.Contains("attn2", StringComparison.OrdinalIgnoreCase) &&
                     (name.Contains("to_k", StringComparison.OrdinalIgnoreCase) || name.Contains("to_v", StringComparison.OrdinalIgnoreCase))) &&
                    (name.Contains("lora_down", StringComparison.OrdinalIgnoreCase) || name.Contains("lora_A", StringComparison.OrdinalIgnoreCase)))
                {
                    int inDim = Math.Max(d0, d1);
                    if (inDim > maxCrossAttnInDim) maxCrossAttnInDim = inDim;
                }
            }
        }

        if (sawLtxBlocks) keyArch = "ltx2";
        else if (sawWanBlocks) keyArch = "wan21";
        else if (sawFluxBlocks) keyArch = "flux";
        else if (sawTe2 || maxCrossAttnInDim == 2048) keyArch = "sdxl";
        else if (maxCrossAttnInDim == 1024) keyArch = "sd2";
        else if (maxCrossAttnInDim == 768) keyArch = "sd15";

        if (metadata.TryGetValue("ss_network_dim", out string? ssDim) && int.TryParse(ssDim, out int parsedDim))
        {
            inferredRank = parsedDim;
        }

        double? networkAlpha = null;
        if (metadata.TryGetValue("ss_network_alpha", out string? ssAlpha) &&
            double.TryParse(ssAlpha, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsedAlpha))
        {
            networkAlpha = parsedAlpha;
        }

        string? metaArch = NormalizeArchLabel(
            metadata.GetValueOrDefault("modelspec.architecture"),
            metadata.GetValueOrDefault("ss_base_model_version"),
            metadata.GetValueOrDefault("ss_sd_model_name"));
        if (metadata.TryGetValue("ss_v2", out string? ssV2) && ssV2.Equals("true", StringComparison.OrdinalIgnoreCase))
        {
            metaArch = "sd2";
        }

        string? detectedArch = !string.IsNullOrEmpty(metaArch) ? metaArch : keyArch;
        if (detectedArch == "sd15" && keyArch is "sdxl" or "flux")
        {
            detectedArch = keyArch;
        }

        var triggers = new List<string>();
        foreach (string tk in new[] { "modelspec.trigger_phrase", "activation text", "ss_trigger_word", "trigger_word" })
        {
            if (metadata.TryGetValue(tk, out string? tv))
            {
                AppendSplitTokens(triggers, tv, 8);
            }
        }

        // Extract Kohya repeat folder concept names from ss_dataset_dirs (e.g. "5_forge_style" -> "forge_style").
        if (metadata.TryGetValue("ss_dataset_dirs", out string? dirsJson))
        {
            ExtractDatasetDirTriggers(dirsJson, triggers);
        }

        var topTags = new List<string>();
        if (metadata.TryGetValue("ss_tag_frequency", out string? tagFreqJson))
        {
            ExtractTopTags(tagFreqJson, topTags, 10);
        }

        string? sidecarPath = InspectSiblingSidecars(fullPath, triggers, ref detectedArch);

        string outputName = metadata.GetValueOrDefault("ss_output_name")
            ?? metadata.GetValueOrDefault("modelspec.title")
            ?? Path.GetFileNameWithoutExtension(fullPath);

        double recWeight = TrainingConfigEmitter.ComputeRecommendedWeight(
            outputName,
            inferredRank ?? 0,
            networkAlpha ?? 0);

        var warnings = new List<string>();
        if (sawRawPeftPrefix)
        {
            warnings.Add("Raw PEFT 'base_model.model.*' tensor prefix detected — Haven Diffusion / stable-diffusion.cpp requires 'unet.*' or 'transformer.*' prefixes (otherwise tensors are silently skipped).");
        }
        if (!sawAlphaScalar && !metadata.ContainsKey("alpha") && networkAlpha.HasValue && inferredRank.HasValue && Math.Abs(networkAlpha.Value - inferredRank.Value) > 0.001)
        {
            warnings.Add($"No per-tensor .alpha scalars or top-level 'alpha' metadata found (dim={inferredRank}, ss_network_alpha={networkAlpha}) — some loaders default alpha=rank.");
        }
        if (string.IsNullOrEmpty(detectedArch))
        {
            warnings.Add("Base architecture could not be inferred from metadata or tensor keys — write a Haven .json sidecar with 'baseModel' to prevent mismatch errors.");
        }

        return new SafeTensorsInspection
        {
            FilePath = fullPath,
            FileSizeBytes = fs.Length,
            TensorCount = tensorCount,
            TotalTensorBytes = totalTensorBytes,
            InferredRank = inferredRank,
            NetworkAlpha = networkAlpha,
            RecommendedWeight = recWeight,
            OutputName = metadata.GetValueOrDefault("ss_output_name") ?? metadata.GetValueOrDefault("modelspec.title"),
            BaseModelName = metadata.GetValueOrDefault("ss_sd_model_name"),
            BaseModelVersion = metadata.GetValueOrDefault("ss_base_model_version") ?? metadata.GetValueOrDefault("modelspec.architecture"),
            DetectedArchitecture = detectedArch,
            Resolution = metadata.GetValueOrDefault("ss_resolution") ?? metadata.GetValueOrDefault("modelspec.resolution"),
            Optimizer = metadata.GetValueOrDefault("ss_optimizer"),
            Steps = metadata.GetValueOrDefault("ss_steps") ?? metadata.GetValueOrDefault("ss_max_train_steps"),
            Triggers = triggers,
            TopTags = topTags,
            CompatibilityWarnings = warnings,
            SidecarPath = sidecarPath,
            Metadata = metadata
        };
    }

    /// <summary>Writes a Haven Diffusion-compatible .json sidecar next to an inspected .safetensors file.</summary>
    public static string WriteHavenSidecar(SafeTensorsInspection info, string? overrideTrigger = null, string? overrideBaseModel = null)
    {
        ArgumentNullException.ThrowIfNull(info);
        string dir = Path.GetDirectoryName(info.FilePath) ?? ".";
        string stem = Path.GetFileNameWithoutExtension(info.FilePath);
        string sidecarPath = Path.Combine(dir, stem + ".json");

        string baseModel = !string.IsNullOrWhiteSpace(overrideBaseModel)
            ? overrideBaseModel.Trim()
            : ToHavenBaseModelLabel(info.DetectedArchitecture ?? info.BaseModelVersion);

        var triggers = new List<string>();
        if (!string.IsNullOrWhiteSpace(overrideTrigger))
        {
            AppendSplitTokens(triggers, overrideTrigger, 8);
        }
        foreach (string t in info.Triggers)
        {
            if (!triggers.Contains(t, StringComparer.OrdinalIgnoreCase)) triggers.Add(t);
        }

        string json = TrainingConfigEmitter.BuildHavenSidecarJson(
            info.OutputName ?? stem,
            baseModel,
            triggers,
            info.InferredRank,
            info.NetworkAlpha,
            info.RecommendedWeight);

        File.WriteAllText(sidecarPath, json.Replace("\r\n", "\n") + "\n", Utf8NoBom);
        return sidecarPath;
    }

    private static string ToHavenBaseModelLabel(string? arch) => (arch ?? string.Empty).ToLowerInvariant() switch
    {
        "wan22" => "Wan 2.2",
        "wan21" or "wan" => "Wan 2.1",
        "ltx2" or "ltx" => "LTX-2",
        "flux" or "flux1" => "Flux.1 D",
        "pony" or "ponyxl" => "Pony",
        "sdxl" => "SDXL 1.0",
        "sd2" => "SD 2.1",
        _ => "SD 1.5"
    };

    private static string? NormalizeArchLabel(params string?[] candidates)
    {
        foreach (string? raw in candidates)
        {
            if (string.IsNullOrWhiteSpace(raw)) continue;
            string low = raw.ToLowerInvariant();
            if (low.Contains("wan-2.2") || low.Contains("wan2.2") || low.Contains("wan 2.2") || low.Contains("wan22")) return "wan22";
            if (low.Contains("wan-2.1") || low.Contains("wan2.1") || low.Contains("wan 2.1") || low.Contains("wan21") || low.Contains("wan_")) return "wan21";
            if (low.Contains("ltx-2") || low.Contains("ltx2") || low.Contains("ltx 2")) return "ltx2";
            if (low.Contains("flux")) return "flux";
            if (low.Contains("pony")) return "pony";
            if (low.Contains("sdxl") || low.Contains("xl-v1") || low.Contains("xl_base") || low.Contains("xl-base")) return "sdxl";
            if (low.Contains("sd2") || low.Contains("v2-1") || low.Contains("v2_1") || low.Contains("2.1")) return "sd2";
            if (low.Contains("sd1") || low.Contains("v1-5") || low.Contains("v1_5") || low.Contains("sd_v1") || low.Contains("1.5")) return "sd15";
        }
        return null;
    }

    private static string? InspectSiblingSidecars(string safetensorsPath, List<string> triggers, ref string? detectedArch)
    {
        string dir = Path.GetDirectoryName(safetensorsPath) ?? ".";
        string stem = Path.GetFileNameWithoutExtension(safetensorsPath);
        string[] candidates =
        [
            safetensorsPath + ".json",
            Path.Combine(dir, stem + ".civitai.info"),
            Path.Combine(dir, stem + ".json"),
            Path.Combine(dir, stem + ".txt")
        ];

        string? foundPath = null;
        foreach (string sc in candidates)
        {
            if (!File.Exists(sc)) continue;
            var fi = new FileInfo(sc);
            if (fi.Length == 0 || fi.Length > 262144) continue;

            foundPath ??= sc;
            try
            {
                string text = File.ReadAllText(sc);
                if (sc.EndsWith(".txt", StringComparison.OrdinalIgnoreCase))
                {
                    AppendSplitTokens(triggers, text, 8);
                    continue;
                }

                using JsonDocument doc = JsonDocument.Parse(text);
                if (doc.RootElement.ValueKind != JsonValueKind.Object) continue;

                if (doc.RootElement.TryGetProperty("trainedWords", out var tw) && tw.ValueKind == JsonValueKind.Array)
                {
                    foreach (var el in tw.EnumerateArray())
                    {
                        if (el.ValueKind == JsonValueKind.String) AppendSplitTokens(triggers, el.GetString(), 8);
                    }
                }

                foreach (string k in new[] { "activation text", "trigger", "triggers" })
                {
                    if (doc.RootElement.TryGetProperty(k, out var tv) && tv.ValueKind == JsonValueKind.String)
                    {
                        AppendSplitTokens(triggers, tv.GetString(), 8);
                    }
                }

                if (string.IsNullOrEmpty(detectedArch) &&
                    doc.RootElement.TryGetProperty("baseModel", out var bm) &&
                    bm.ValueKind == JsonValueKind.String)
                {
                    detectedArch = NormalizeArchLabel(bm.GetString());
                }
            }
            catch
            {
                // Ignore malformed optional sidecars.
            }
        }

        return foundPath;
    }

    private static void ExtractDatasetDirTriggers(string dirsJson, List<string> triggers)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(dirsJson);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return;
            foreach (JsonProperty p in doc.RootElement.EnumerateObject())
            {
                string dirName = p.Name;
                int us = dirName.IndexOf('_');
                if (us > 0 && us + 1 < dirName.Length && dirName[..us].All(char.IsDigit))
                {
                    string token = dirName[(us + 1)..].Trim();
                    if (!string.IsNullOrWhiteSpace(token) && !IgnoredConceptFolderNames.Contains(token))
                    {
                        AppendSplitTokens(triggers, token, 8);
                    }
                }
            }
        }
        catch { }
    }

    private static void ExtractTopTags(string tagFreqJson, List<string> topTags, int maxItems)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(tagFreqJson);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return;
            var counts = new Dictionary<string, long>(StringComparer.OrdinalIgnoreCase);

            foreach (JsonProperty dirProp in doc.RootElement.EnumerateObject())
            {
                if (dirProp.Value.ValueKind != JsonValueKind.Object) continue;
                foreach (JsonProperty tagProp in dirProp.Value.EnumerateObject())
                {
                    if (tagProp.Value.ValueKind != JsonValueKind.Number || !tagProp.Value.TryGetInt64(out long c)) continue;
                    string tag = tagProp.Name.Trim();
                    if (tag.Length >= 2)
                    {
                        counts[tag] = counts.GetValueOrDefault(tag) + c;
                    }
                }
            }

            foreach (var kv in counts.OrderByDescending(k => k.Value).ThenBy(k => k.Key, StringComparer.OrdinalIgnoreCase).Take(maxItems))
            {
                topTags.Add($"{kv.Key} ({kv.Value:N0})");
            }
        }
        catch { }
    }

    private static void AppendSplitTokens(List<string> dst, string? raw, int maxItems)
    {
        if (string.IsNullOrWhiteSpace(raw) || dst.Count >= maxItems) return;
        foreach (string part in raw.Split([',', ';', '\n', '\r'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (dst.Count >= maxItems) break;
            if (part.Length > 0 && !dst.Contains(part, StringComparer.OrdinalIgnoreCase))
            {
                dst.Add(part);
            }
        }
    }
}
