// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace LoraForge.Core;

/// <summary>
/// Streaming zero-dependency binary converter that rewrites raw Hugging Face PEFT LoRA
/// SafeTensors (base_model.model.*.lora_A/B.weight) into Haven Diffusion / stable-diffusion.cpp /
/// ComfyUI-native keys (unet.*/transformer.* + .lora_down/.lora_up + per-module F32 .alpha scalars)
/// without loading full tensor payloads into RAM.
/// </summary>
public static class SafeTensorsConverter
{
    private const int CopyBufferSize = 1024 * 1024;

    private static readonly string[] KnownComponentPrefixes =
    [
        "unet.", "transformer.", "lora_unet", "lora_te", "lora_flux",
        "text_encoder.", "text_encoder_2.", "te.", "te1.", "te2.", "te3.",
        "diffusion_model.", "model.diffusion_model.", "lycoris_"
    ];

    private sealed record TensorEntry(
        string OriginalName,
        string OutputName,
        string Dtype,
        int[] Shape,
        long SourceStart,
        long SourceEnd,
        long DestStart,
        long DestEnd);

    /// <summary>Converts a PEFT or unprefixed SafeTensors LoRA into Haven Diffusion-native format.</summary>
    public static SafeTensorsConversionSummary ConvertToHaven(SafeTensorsConversionOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        string inPath = Path.GetFullPath(options.InputPath);
        string outPath = Path.GetFullPath(options.OutputPath);
        if (!File.Exists(inPath))
        {
            throw new FileNotFoundException($"Input SafeTensors file not found: {inPath}");
        }

        SafeTensorsInspection inspection = SafeTensorsInspector.Inspect(inPath);
        string targetArch = NormalizeTargetArch(options.TargetArchitecture, inspection.DetectedArchitecture);
        string rootPrefix = targetArch switch
        {
            "wan21" or "wan22" or "ltx2" => "diffusion_model",
            "flux" => "transformer",
            _ => "unet"
        };

        using var srcStream = new FileStream(inPath, FileMode.Open, FileAccess.Read, FileShare.Read, 65536, FileOptions.SequentialScan);
        if (srcStream.Length < 16)
        {
            throw new InvalidDataException("SafeTensors file header truncated (<16 bytes).");
        }

        Span<byte> lenBuf = stackalloc byte[8];
        srcStream.ReadExactly(lenBuf);
        ulong srcHeaderLen = BinaryPrimitives.ReadUInt64LittleEndian(lenBuf);
        if (srcHeaderLen == 0 || srcHeaderLen > 64 * 1024 * 1024 || (long)srcHeaderLen + 8 > srcStream.Length)
        {
            throw new InvalidDataException($"Invalid SafeTensors header size: {srcHeaderLen}");
        }

        byte[] headerBytes = new byte[srcHeaderLen];
        srcStream.ReadExactly(headerBytes);
        long srcDataBase = 8L + (long)srcHeaderLen;

        var metadata = new Dictionary<string, string>(StringComparer.Ordinal);
        var rawTensors = new List<(string Name, string Dtype, int[] Shape, long Start, long End)>();

        using (JsonDocument doc = JsonDocument.Parse(headerBytes))
        {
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
                string dtype = prop.Value.GetProperty("dtype").GetString() ?? "F16";
                int[] shape = prop.Value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();
                if (shape.Any(d => d < 0))
                {
                    throw new InvalidDataException($"Negative tensor dimension in shape for '{prop.Name}'.");
                }
                var offs = prop.Value.GetProperty("data_offsets");
                long start = offs[0].GetInt64();
                long end = offs[1].GetInt64();
                if (start < 0 || end < start || checked(srcDataBase + end) > srcStream.Length)
                {
                    throw new InvalidDataException($"Invalid tensor data_offsets [{start}, {end}] for '{prop.Name}'.");
                }
                rawTensors.Add((prop.Name, dtype, shape, start, end));
            }
        }

        double effectiveAlpha = options.OverrideAlpha is > 0
            ? options.OverrideAlpha.Value
            : (inspection.NetworkAlpha ?? inspection.InferredRank ?? 16.0);

        var outputTensors = new List<TensorEntry>(rawTensors.Count);
        var seenOutputNames = new HashSet<string>(StringComparer.Ordinal);
        var loraModuleStems = new HashSet<string>(StringComparer.Ordinal);
        var stemsWithExistingAlpha = new HashSet<string>(StringComparer.Ordinal);
        int renamedCount = 0;
        long cursor = 0;

        foreach (var t in rawTensors)
        {
            string rewritten = RewriteTensorName(t.Name, rootPrefix, out string? moduleStem, out bool isAlphaOrScale);
            if (!seenOutputNames.Add(rewritten))
            {
                throw new InvalidDataException($"Duplicate SafeTensors output key collision detected: '{rewritten}' (from '{t.Name}').");
            }
            if (!string.Equals(rewritten, t.Name, StringComparison.Ordinal))
            {
                renamedCount++;
            }

            if (moduleStem is not null)
            {
                if (isAlphaOrScale) stemsWithExistingAlpha.Add(moduleStem);
                else loraModuleStems.Add(moduleStem);
            }

            long byteLen = checked(t.End - t.Start);
            long nextCursor = checked(cursor + byteLen);
            outputTensors.Add(new TensorEntry(
                t.Name,
                rewritten,
                t.Dtype,
                t.Shape,
                t.Start,
                t.End,
                cursor,
                nextCursor));
            cursor = nextCursor;
        }

        var missingAlphaStems = loraModuleStems
            .Where(s => !stemsWithExistingAlpha.Contains(s) && !seenOutputNames.Contains(s + ".alpha"))
            .OrderBy(s => s, StringComparer.Ordinal)
            .ToList();

        // Stamp Haven / sd.cpp / ModelSpec metadata cleanly.
        string alphaStr = effectiveAlpha.ToString("0.####", CultureInfo.InvariantCulture);
        metadata["alpha"] = alphaStr;
        metadata["ss_network_alpha"] = alphaStr;
        if (inspection.InferredRank is > 0 && !metadata.ContainsKey("ss_network_dim"))
        {
            metadata["ss_network_dim"] = inspection.InferredRank.Value.ToString(CultureInfo.InvariantCulture);
        }
        metadata["ss_base_model_version"] = ToHavenBaseLabel(targetArch);
        if (!metadata.ContainsKey("modelspec.architecture"))
        {
            metadata["modelspec.architecture"] = ToModelSpecArch(targetArch);
        }
        if (!string.IsNullOrWhiteSpace(options.TriggerWord))
        {
            metadata["modelspec.trigger_phrase"] = options.TriggerWord.Trim();
        }
        metadata["lora_forge.converted_from"] = "peft_to_haven";

        // Build output JSON header cleanly via Utf8JsonWriter.
        byte[] outHeaderBytes;
        using (var ms = new MemoryStream())
        {
            using (var jw = new Utf8JsonWriter(ms))
            {
                jw.WriteStartObject();

                jw.WritePropertyName("__metadata__");
                jw.WriteStartObject();
                foreach (var kv in metadata.OrderBy(k => k.Key, StringComparer.Ordinal))
                {
                    jw.WriteString(kv.Key, kv.Value);
                }
                jw.WriteEndObject();

                foreach (TensorEntry te in outputTensors)
                {
                    jw.WritePropertyName(te.OutputName);
                    jw.WriteStartObject();
                    jw.WriteString("dtype", te.Dtype);
                    jw.WritePropertyName("shape");
                    jw.WriteStartArray();
                    foreach (int dim in te.Shape) jw.WriteNumberValue(dim);
                    jw.WriteEndArray();
                    jw.WritePropertyName("data_offsets");
                    jw.WriteStartArray();
                    jw.WriteNumberValue(te.DestStart);
                    jw.WriteNumberValue(te.DestEnd);
                    jw.WriteEndArray();
                    jw.WriteEndObject();
                }

                long alphaCursor = cursor;
                foreach (string stem in missingAlphaStems)
                {
                    jw.WritePropertyName(stem + ".alpha");
                    jw.WriteStartObject();
                    jw.WriteString("dtype", "F32");
                    jw.WritePropertyName("shape");
                    jw.WriteStartArray();
                    jw.WriteEndArray();
                    jw.WritePropertyName("data_offsets");
                    jw.WriteStartArray();
                    jw.WriteNumberValue(alphaCursor);
                    jw.WriteNumberValue(alphaCursor + 4);
                    jw.WriteEndArray();
                    jw.WriteEndObject();
                    alphaCursor += 4;
                }

                jw.WriteEndObject();
            }

            // Pad JSON header with spaces to 8-byte alignment per SafeTensors best practice.
            int rem = (int)(ms.Length % 8);
            if (rem != 0)
            {
                int pad = 8 - rem;
                for (int i = 0; i < pad; i++) ms.WriteByte((byte)' ');
            }
            outHeaderBytes = ms.ToArray();
        }

        string? outDir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);

        string tempPath = outPath + $".tmp_{Guid.NewGuid():N}";
        long outputSize;
        try
        {
            using (var dstStream = new FileStream(tempPath, FileMode.Create, FileAccess.Write, FileShare.None, 65536))
            {
                Span<byte> outLenBuf = stackalloc byte[8];
                BinaryPrimitives.WriteUInt64LittleEndian(outLenBuf, (ulong)outHeaderBytes.Length);
                dstStream.Write(outLenBuf);
                dstStream.Write(outHeaderBytes);

                byte[] copyBuf = new byte[CopyBufferSize];
                foreach (TensorEntry te in outputTensors)
                {
                    long remaining = te.SourceEnd - te.SourceStart;
                    if (remaining <= 0) continue;
                    srcStream.Position = srcDataBase + te.SourceStart;
                    while (remaining > 0)
                    {
                        int chunk = (int)Math.Min(remaining, copyBuf.Length);
                        int read = srcStream.Read(copyBuf, 0, chunk);
                        if (read <= 0) throw new EndOfStreamException($"Unexpected EOF while streaming tensor '{te.OriginalName}'.");
                        dstStream.Write(copyBuf, 0, read);
                        remaining -= read;
                    }
                }

                Span<byte> alphaBytes = stackalloc byte[4];
                BinaryPrimitives.WriteSingleLittleEndian(alphaBytes, (float)effectiveAlpha);
                for (int i = 0; i < missingAlphaStems.Count; i++)
                {
                    dstStream.Write(alphaBytes);
                }

                dstStream.Flush();
                outputSize = dstStream.Length;
            }

            srcStream.Dispose();
            File.Move(tempPath, outPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tempPath)) File.Delete(tempPath); } catch { }
            throw;
        }

        string? sidecarPath = null;
        if (options.WriteHavenSidecar)
        {
            var reinspected = SafeTensorsInspector.Inspect(outPath);
            sidecarPath = SafeTensorsInspector.WriteHavenSidecar(reinspected, options.TriggerWord, ToHavenBaseLabel(targetArch));
        }

        return new SafeTensorsConversionSummary
        {
            OutputPath = outPath,
            SidecarPath = sidecarPath,
            TargetArchitecture = targetArch,
            TotalOutputTensors = outputTensors.Count + missingAlphaStems.Count,
            RenamedTensors = renamedCount,
            InjectedAlphaScalars = missingAlphaStems.Count,
            EffectiveAlpha = effectiveAlpha,
            OutputFileBytes = outputSize
        };
    }

    /// <summary>Rewrites a single PEFT/diffusers LoRA tensor key into Haven/sd.cpp native naming.</summary>
    public static string RewriteTensorName(string originalName, string defaultRootPrefix, out string? moduleStem, out bool isAlphaOrScale)
    {
        moduleStem = null;
        isAlphaOrScale = false;

        string clean = originalName;
        if (clean.StartsWith("base_model.model.", StringComparison.Ordinal))
        {
            clean = clean["base_model.model.".Length..];
        }

        string? suffix = null;
        if (clean.EndsWith(".lora_A.default.weight", StringComparison.Ordinal))
        {
            moduleStem = clean[..^".lora_A.default.weight".Length];
            suffix = ".lora_down.weight";
        }
        else if (clean.EndsWith(".lora_B.default.weight", StringComparison.Ordinal))
        {
            moduleStem = clean[..^".lora_B.default.weight".Length];
            suffix = ".lora_up.weight";
        }
        else if (clean.EndsWith(".lora_A.weight", StringComparison.Ordinal))
        {
            moduleStem = clean[..^".lora_A.weight".Length];
            suffix = ".lora_down.weight";
        }
        else if (clean.EndsWith(".lora_B.weight", StringComparison.Ordinal))
        {
            moduleStem = clean[..^".lora_B.weight".Length];
            suffix = ".lora_up.weight";
        }
        else if (clean.EndsWith(".lora_down.weight", StringComparison.Ordinal))
        {
            moduleStem = clean[..^".lora_down.weight".Length];
            suffix = ".lora_down.weight";
        }
        else if (clean.EndsWith(".lora_up.weight", StringComparison.Ordinal))
        {
            moduleStem = clean[..^".lora_up.weight".Length];
            suffix = ".lora_up.weight";
        }
        else if (clean.EndsWith(".alpha", StringComparison.Ordinal))
        {
            moduleStem = clean[..^".alpha".Length];
            suffix = ".alpha";
            isAlphaOrScale = true;
        }
        else if (clean.EndsWith(".scale", StringComparison.Ordinal))
        {
            moduleStem = clean[..^".scale".Length];
            suffix = ".scale";
            isAlphaOrScale = true;
        }

        if (moduleStem is null || suffix is null)
        {
            return clean;
        }

        string stem = moduleStem;
        bool hasKnownPrefix = KnownComponentPrefixes.Any(p => stem.StartsWith(p, StringComparison.OrdinalIgnoreCase));
        if (!hasKnownPrefix)
        {
            stem = $"{defaultRootPrefix}.{stem}";
        }

        moduleStem = stem;
        return stem + suffix;
    }

    private static string NormalizeTargetArch(string? requested, string? detected)
    {
        string raw = (!string.IsNullOrWhiteSpace(requested) ? requested : detected ?? "sdxl").Trim().ToLowerInvariant();
        if (raw.Contains("wan22") || raw.Contains("wan2.2") || raw.Contains("wan-2.2")) return "wan22";
        if (raw.Contains("wan")) return "wan21";
        if (raw.Contains("ltx")) return "ltx2";
        if (raw.Contains("flux")) return "flux";
        if (raw.Contains("pony")) return "pony";
        if (raw.Contains("sdxl") || raw.Contains("xl")) return "sdxl";
        if (raw.Contains("sd2") || raw.Contains("2.1")) return "sd2";
        return "sd15";
    }

    private static string ToHavenBaseLabel(string arch) => arch switch
    {
        "wan22" => "Wan 2.2",
        "wan21" => "Wan 2.1",
        "ltx2" => "LTX-2",
        "flux" => "Flux.1 D",
        "pony" => "Pony",
        "sdxl" => "SDXL 1.0",
        "sd2" => "SD 2.1",
        _ => "SD 1.5"
    };

    private static string ToModelSpecArch(string arch) => arch switch
    {
        "wan22" => "wan-2.2-ti2v",
        "wan21" => "wan-2.1-t2v",
        "ltx2" => "ltx-2.5",
        "flux" => "flux-1-dev",
        "pony" or "sdxl" => "stable-diffusion-xl-v1-base",
        "sd2" => "stable-diffusion-v2",
        _ => "stable-diffusion-v1"
    };
}
