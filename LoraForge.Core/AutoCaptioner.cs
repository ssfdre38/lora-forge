// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace LoraForge.Core;

/// <summary>
/// Zero-dependency batch captioning engine supporting local/remote Ollama and OpenAI-compatible
/// vision endpoints (with model discovery, fail-fast fatal error detection, and think=false),
/// plus cloud-side WD14 / Florence-2 auto-caption script generation.
/// </summary>
public static class AutoCaptioner
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly string[] ExplicitVisionHints =
    [
        "multimodal", "vision", "llava", "-vl", "vl:", "vl-", "minicpm-v", "moondream",
        "pixtral", "internvl", "florence", "bakllava", "cogvlm", "granite3.2-vision"
    ];

    private static readonly string[] FamilyVisionHints =
    [
        "qwen3.5", "qwen2.5vl", "gemma4:e2b", "gemma4:e4b", "gemma4:26b", "gemma4:31b", "gemma4"
    ];

    private static readonly string[] RefusalSnippets =
    [
        "i'm sorry, i cannot", "i am sorry, i cannot", "i'm sorry, but i cannot", "i'm sorry, i can't",
        "i cannot fulfill this request", "i cannot assist with", "i can't assist with",
        "i cannot describe this image", "i can't describe this image", "unable to describe this image",
        "unable to generate captions", "unable to assist with", "cannot provide a description",
        "as an ai language model", "as an ai assistant", "against my safety guidelines",
        "violates my usage policies", "cannot generate content", "explicit or adult content"
    ];

    private static readonly string[] BoilerplatePrefixes =
    [
        "sure, here are the visual tags:", "sure, here are the tags:", "here are the visual tags:",
        "here are the tags:", "here is a list of tags:", "here is the caption:", "here is a description:",
        "visual tags:", "tags:", "caption:", "description:",
        "the image shows ", "this image shows ", "this image depicts ", "this image features ",
        "this is an image of ", "this is an illustration of ", "in this image, "
    ];

    private sealed class FatalEndpointException(string message) : Exception(message);

    /// <summary>
    /// Per-request system prompt sent to Ollama and OpenAI-compatible vision endpoints so custom persona
    /// Modelfiles (e.g., companion models) act strictly as literal dataset taggers during caption runs.
    /// </summary>
    public const string DefaultSystemPrompt =
        "You are a literal, objective image dataset tagger for diffusion model training. Output only the requested visual tags or factual description with no conversational filler, persona, or commentary.";

    /// <summary>Returns the recommended prompt preset for a given LoRA caption style.</summary>
    public static string GetPresetPrompt(CaptionStyle style) => style switch
    {
        CaptionStyle.NaturalLanguage =>
            "Describe this image in 2 concise, literal factual sentences for FLUX LoRA training. Cover subject count, body type and physical features, hair, expression, clothing or state of dress, exact pose and action, camera framing, art style, lighting, and background. Output only the description with no preamble.",
        CaptionStyle.ConceptFocus =>
            "Output 15 to 30 concise comma-separated visual tags describing subject count, body build, pose, action, expression, clothing or state of dress, camera framing, lighting, and background without naming the recurring subject/style name. Short lowercase phrases only, no sentences or preamble.",
        _ =>
            "Output 20 to 35 concise comma-separated booru-style visual tags for diffusion LoRA training. Explicitly tag subject count, body type, physical anatomy and proportions, hair, expression, clothing or state of dress, exact pose and action, camera framing, art style, lighting, and background. Short lowercase phrases only, no full sentences, no numbering, no preamble."
    };

    /// <summary>Detects common VLM alignment/safety refusal responses so they are never written into training .txt files.</summary>
    public static bool LooksLikeRefusal(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return false;
        string trimmed = raw.Trim();
        foreach (string phrase in RefusalSnippets)
        {
            if (trimmed.Contains(phrase, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Runs a non-destructive 1-image caption test to preview model speed, raw output, and normalized tags.</summary>
    public static async Task<SingleCaptionTestResult> TestSingleImageAsync(
        string imagePath,
        AutoCaptionOptions options,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null,
        Func<string, int, (byte[] Bytes, MediaFormat Format)?>? imagePreprocessor = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(imagePath);
        ArgumentNullException.ThrowIfNull(options);
        string fullPath = Path.GetFullPath(imagePath);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException($"Image file not found: {fullPath}");
        }

        string resolvedModel = options.ModelName?.Trim() ?? string.Empty;
        if (string.IsNullOrWhiteSpace(resolvedModel) || resolvedModel.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            var detected = await ListModelsAsync(options.EndpointUrl, options.ApiKey, ct, httpHandler).ConfigureAwait(false);
            if (detected.Count == 0)
            {
                throw new InvalidOperationException($"No models detected on {options.EndpointUrl}.");
            }
            resolvedModel = detected[0];
        }

        var effectiveOptions = options with { ModelName = resolvedModel };
        var preprocessor = imagePreprocessor ?? DefaultImagePreprocessor;
        var probe = ImageHeaderParser.ParseFile(fullPath);
        var entry = new MediaEntry
        {
            FullPath = fullPath,
            RelativePath = Path.GetFileName(fullPath),
            Subfolder = "(test)",
            SizeBytes = new FileInfo(fullPath).Length,
            Extension = Path.GetExtension(fullPath),
            Format = probe.Format,
            Kind = probe.Kind,
            Width = probe.Width,
            Height = probe.Height
        };

        using var http = httpHandler is null
            ? new HttpClient()
            : new HttpClient(httpHandler, disposeHandler: false);
        http.Timeout = TimeSpan.FromSeconds(Math.Clamp(effectiveOptions.TimeoutSeconds, 10, 600));
        if (!string.IsNullOrWhiteSpace(effectiveOptions.ApiKey))
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", effectiveOptions.ApiKey.Trim());
        }

        var sw = Stopwatch.StartNew();
        string raw = await RequestCaptionAsync(http, entry, effectiveOptions, preprocessor, ct).ConfigureAwait(false);
        sw.Stop();

        bool refused = LooksLikeRefusal(raw);
        string norm = refused
            ? string.Empty
            : NormalizeCaption(raw, effectiveOptions.TriggerWord, effectiveOptions.Style, effectiveOptions.MaxTagCount);

        return new SingleCaptionTestResult
        {
            ImagePath = fullPath,
            ResolvedModelName = resolvedModel,
            RawOutput = raw.Trim(),
            NormalizedCaption = norm,
            WasRefusal = refused,
            ElapsedMilliseconds = sw.ElapsedMilliseconds
        };
    }

    /// <summary>
    /// Optional platform-specific image downscaler (e.g., Windows WIC in LoraForge.App) invoked before
    /// sending images to a vision endpoint so 4K/WebP/BMP files are converted into compact RGB JPEGs.
    /// </summary>
    public static Func<string, int, (byte[] Bytes, MediaFormat Format)?>? DefaultImagePreprocessor { get; set; }

    /// <summary>Queries Ollama (/api/tags + optional /api/show capability probe) or OpenAI-compatible (/v1/models) to list installed models, prioritizing fast vision-capable models.</summary>
    public static async Task<IReadOnlyList<string>> ListModelsAsync(
        string endpointUrl,
        string? apiKey = null,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        string baseUrl = HavenBridgeClient.ValidateHttpBaseUrl(endpointUrl, "http://127.0.0.1:11434");
        bool openAi = IsOpenAiCompatibleEndpoint(baseUrl);

        string root;
        string uri;
        if (openAi)
        {
            root = baseUrl.EndsWith("/chat/completions", StringComparison.OrdinalIgnoreCase)
                ? baseUrl[..^"/chat/completions".Length]
                : baseUrl;
            uri = $"{root.TrimEnd('/')}/models";
        }
        else
        {
            root = baseUrl.EndsWith("/api/generate", StringComparison.OrdinalIgnoreCase)
                ? baseUrl[..^"/api/generate".Length]
                : baseUrl;
            uri = $"{root.TrimEnd('/')}/api/tags";
        }

        using var http = httpHandler is null
            ? new HttpClient()
            : new HttpClient(httpHandler, disposeHandler: false);
        http.Timeout = TimeSpan.FromSeconds(10);

        if (!string.IsNullOrWhiteSpace(apiKey))
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey.Trim());
        }

        using HttpResponseMessage resp = await http.GetAsync(uri, ct).ConfigureAwait(false);
        string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        if (!resp.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"HTTP {(int)resp.StatusCode} from {uri}: {Truncate(body, 200)}");
        }

        var entries = new List<(string Name, long SizeBytes)>();
        using JsonDocument doc = JsonDocument.Parse(body);
        if (openAi)
        {
            if (doc.RootElement.TryGetProperty("data", out var data) && data.ValueKind == JsonValueKind.Array)
            {
                foreach (var el in data.EnumerateArray())
                {
                    if (el.TryGetProperty("id", out var id) && id.GetString() is string name && !string.IsNullOrWhiteSpace(name))
                    {
                        entries.Add((name, 0));
                    }
                }
            }
        }
        else
        {
            if (doc.RootElement.TryGetProperty("models", out var arr) && arr.ValueKind == JsonValueKind.Array)
            {
                foreach (var el in arr.EnumerateArray())
                {
                    if (el.TryGetProperty("name", out var n) && n.GetString() is string name && !string.IsNullOrWhiteSpace(name))
                    {
                        long size = el.TryGetProperty("size", out var sz) && sz.TryGetInt64(out long s) ? s : 0;
                        entries.Add((name, size));
                    }
                }
            }
        }

        var deduped = entries
            .GroupBy(e => e.Name, StringComparer.OrdinalIgnoreCase)
            .Select(g => g.First())
            .ToList();

        // For live Ollama endpoints (not mocked tests without /api/show), probe top candidates' real `capabilities` for `"vision"`.
        var confirmedVision = new ConcurrentDictionary<string, bool>(StringComparer.OrdinalIgnoreCase);
        if (!openAi && httpHandler is null)
        {
            string showUri = $"{root.TrimEnd('/')}/api/show";
            var probeTargets = deduped
                .Where(e => GetVisionRank(e.Name) > 0)
                .OrderByDescending(e => GetVisionRank(e.Name))
                .ThenBy(e => e.SizeBytes > 0 ? e.SizeBytes : long.MaxValue)
                .Take(12)
                .ToList();

            await Parallel.ForEachAsync(probeTargets, new ParallelOptions { MaxDegreeOfParallelism = 4, CancellationToken = ct }, async (item, token) =>
            {
                try
                {
                    using var req = new HttpRequestMessage(HttpMethod.Post, showUri)
                    {
                        Content = new StringContent(JsonSerializer.Serialize(new { model = item.Name }), Utf8NoBom, "application/json")
                    };
                    using var showResp = await http.SendAsync(req, token).ConfigureAwait(false);
                    if (!showResp.IsSuccessStatusCode) return;
                    string showText = await showResp.Content.ReadAsStringAsync(token).ConfigureAwait(false);
                    using var showDoc = JsonDocument.Parse(showText);
                    if (showDoc.RootElement.TryGetProperty("capabilities", out var caps) && caps.ValueKind == JsonValueKind.Array)
                    {
                        bool hasVision = caps.EnumerateArray().Any(c =>
                            c.ValueKind == JsonValueKind.String &&
                            string.Equals(c.GetString(), "vision", StringComparison.OrdinalIgnoreCase));
                        confirmedVision[item.Name] = hasVision;
                    }
                }
                catch { }
            }).ConfigureAwait(false);
        }

        int EffectiveRank(string name)
        {
            if (confirmedVision.TryGetValue(name, out bool verified))
            {
                return verified ? 3 : 0;
            }
            return GetVisionRank(name);
        }

        return deduped
            .OrderByDescending(e => EffectiveRank(e.Name))
            .ThenBy(e => EffectiveRank(e.Name) == 3 ? (e.SizeBytes > 0 ? e.SizeBytes : long.MaxValue) : 0L)
            .ThenBy(e => e.Name, StringComparer.OrdinalIgnoreCase)
            .Select(e => e.Name)
            .ToList();
    }

    /// <summary>Ranks model tags so explicitly multimodal/vision models sort ahead of potentially text-only family quants.</summary>
    public static int GetVisionRank(string modelName)
    {
        if (string.IsNullOrWhiteSpace(modelName)) return 0;
        foreach (string hint in ExplicitVisionHints)
        {
            if (modelName.Contains(hint, StringComparison.OrdinalIgnoreCase)) return 2;
        }
        foreach (string hint in FamilyVisionHints)
        {
            if (modelName.Contains(hint, StringComparison.OrdinalIgnoreCase)) return 1;
        }
        return 0;
    }

    /// <summary>Heuristic check for whether a model tag is likely vision/multimodal capable.</summary>
    public static bool IsLikelyVisionModel(string modelName) => GetVisionRank(modelName) > 0;

    /// <summary>Runs resumable bounded-concurrency auto-captioning off the caller thread with fail-fast detection on fatal endpoint/OOM errors.</summary>
    public static async Task<AutoCaptionSummary> CaptionDirectoryAsync(
        AutoCaptionOptions options,
        IProgress<(int Done, int Total, string CurrentFile)>? progress = null,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null,
        Func<string, int, (byte[] Bytes, MediaFormat Format)?>? imagePreprocessor = null,
        Func<string, ulong?>? perceptualHashProvider = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(options.DatasetDirectory) || !Directory.Exists(options.DatasetDirectory))
        {
            throw new DirectoryNotFoundException($"Dataset directory not found: {options.DatasetDirectory}");
        }

        // Auto-detect the best available vision model when ModelName is empty or "auto".
        string resolvedModel = options.ModelName?.Trim() ?? string.Empty;
        if (string.IsNullOrWhiteSpace(resolvedModel) || resolvedModel.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            var detected = await ListModelsAsync(options.EndpointUrl, options.ApiKey, ct, httpHandler).ConfigureAwait(false);
            if (detected.Count == 0)
            {
                throw new InvalidOperationException($"No models detected on {options.EndpointUrl}. Pull or load a vision model first.");
            }
            resolvedModel = detected[0];
        }
        AutoCaptionOptions effectiveOptions = options with { ModelName = resolvedModel };
        var preprocessor = imagePreprocessor ?? DefaultImagePreprocessor;

        // Always scan on a thread-pool thread so callers (like WPF UI) never freeze on 10k+ file folders.
        var scanOptions = new DatasetScanOptions
        {
            ComputeContentHashes = effectiveOptions.SkipDuplicates,
            ComputePerceptualHashes = effectiveOptions.SkipNearDuplicates,
            UsePersistentIndex = effectiveOptions.UsePersistentIndex
        };

        var report = await Task.Run(() => DatasetScanner.Scan(
            effectiveOptions.DatasetDirectory,
            scanOptions,
            ct: ct,
            perceptualHashProvider: perceptualHashProvider), ct).ConfigureAwait(false);

        int skippedDuplicates = 0;
        var targets = new List<MediaEntry>(report.Entries.Count);
        foreach (MediaEntry entry in report.Entries.Where(e => e.Kind == MediaKind.StaticImage).OrderBy(e => e.RelativePath, StringComparer.OrdinalIgnoreCase))
        {
            bool isExactDupe = effectiveOptions.SkipDuplicates && entry.Flags.HasFlag(ExclusionFlags.DuplicateHash);
            bool isNearDupe = effectiveOptions.SkipNearDuplicates && entry.Flags.HasFlag(ExclusionFlags.NearDuplicate);
            if (isExactDupe || isNearDupe)
            {
                skippedDuplicates++;
                continue;
            }
            targets.Add(entry);
        }

        if (effectiveOptions.MaxImages > 0 && targets.Count > effectiveOptions.MaxImages)
        {
            targets = targets.Take(effectiveOptions.MaxImages).ToList();
        }

        int total = targets.Count;
        int done = 0;
        int captioned = 0;
        int skipped = 0;
        int refused = 0;
        int failed = 0;
        int consecutiveInitialFailures = 0;
        string? abortedReason = null;
        var errors = new ConcurrentBag<string>();
        var writtenCaptionsByStem = new ConcurrentDictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        using var http = httpHandler is null
            ? new HttpClient()
            : new HttpClient(httpHandler, disposeHandler: false);
        http.Timeout = TimeSpan.FromSeconds(Math.Clamp(effectiveOptions.TimeoutSeconds, 10, 600));

        if (!string.IsNullOrWhiteSpace(effectiveOptions.ApiKey))
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", effectiveOptions.ApiKey.Trim());
        }

        using var abortCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var linkedCt = abortCts.Token;

        // Use bounded Parallel.ForEachAsync so we NEVER materialize 10,000+ Tasks up front.
        try
        {
            await Parallel.ForEachAsync(
                targets,
                new ParallelOptions
                {
                    MaxDegreeOfParallelism = Math.Clamp(effectiveOptions.MaxConcurrency, 1, 16),
                    CancellationToken = linkedCt
                },
                async (entry, token) =>
                {
                    try
                    {
                        token.ThrowIfCancellationRequested();
                        string sidecarPath = Path.ChangeExtension(entry.FullPath, ".txt");
                        if (!effectiveOptions.OverwriteExisting && File.Exists(sidecarPath))
                        {
                            string existing = await File.ReadAllTextAsync(sidecarPath, token).ConfigureAwait(false);
                            if (!string.IsNullOrWhiteSpace(existing))
                            {
                                Interlocked.Increment(ref skipped);
                                int curSkip = Interlocked.Increment(ref done);
                                progress?.Report((curSkip, total, $"[skip] {entry.RelativePath}"));
                                return;
                            }
                        }

                        string rawCaption = await RequestCaptionAsync(http, entry, effectiveOptions, preprocessor, token).ConfigureAwait(false);
                        if (effectiveOptions.RejectRefusals && LooksLikeRefusal(rawCaption))
                        {
                            Interlocked.Increment(ref refused);
                            errors.Add($"{entry.RelativePath}: [REFUSED] {Truncate(rawCaption.Trim(), 120)}");
                            int curRef = Interlocked.Increment(ref done);
                            progress?.Report((curRef, total, $"[REFUSED] {entry.RelativePath}"));
                            return;
                        }

                        string cleanCaption = NormalizeCaption(rawCaption, effectiveOptions.TriggerWord, effectiveOptions.Style, effectiveOptions.MaxTagCount);
                        if (string.IsNullOrWhiteSpace(cleanCaption))
                        {
                            throw new InvalidOperationException("Vision model returned an empty caption.");
                        }

                        await File.WriteAllTextAsync(sidecarPath, cleanCaption, Utf8NoBom, token).ConfigureAwait(false);
                        writtenCaptionsByStem[Path.GetFileNameWithoutExtension(entry.FullPath)] = cleanCaption;
                        Interlocked.Increment(ref captioned);
                        Interlocked.Exchange(ref consecutiveInitialFailures, 0);
                        int curOk = Interlocked.Increment(ref done);
                        progress?.Report((curOk, total, $"{entry.RelativePath} -> {Truncate(cleanCaption, 80)}"));
                    }
                    catch (FatalEndpointException fex)
                    {
                        Interlocked.Increment(ref failed);
                        errors.Add($"{entry.RelativePath}: {fex.Message}");
                        Interlocked.CompareExchange(ref abortedReason, fex.Message, null);
                        int curFail = Interlocked.Increment(ref done);
                        progress?.Report((curFail, total, $"[FATAL] {entry.RelativePath}"));
                        abortCts.Cancel();
                    }
                    catch (OperationCanceledException) when (!ct.IsCancellationRequested && abortedReason is not null)
                    {
                        // Stopped early due to fatal endpoint/model/OOM failure on another worker.
                    }
                    catch (OperationCanceledException)
                    {
                        throw;
                    }
                    catch (Exception ex)
                    {
                        Interlocked.Increment(ref failed);
                        errors.Add($"{entry.RelativePath}: {ex.Message}");
                        int curErr = Interlocked.Increment(ref done);
                        progress?.Report((curErr, total, $"[ERR] {entry.RelativePath}"));
                        if (Volatile.Read(ref captioned) == 0 && Interlocked.Increment(ref consecutiveInitialFailures) >= 5)
                        {
                            string reason = $"Aborted early after 5 consecutive initial failures (last error: {ex.Message})";
                            Interlocked.CompareExchange(ref abortedReason, reason, null);
                            abortCts.Cancel();
                        }
                    }
                }).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested && abortedReason is not null)
        {
            // Cleanly return summary with AbortedReason instead of throwing.
        }

        ct.ThrowIfCancellationRequested();

        bool syncedJsonl = false;
        if (effectiveOptions.SyncMetadataJsonl && !writtenCaptionsByStem.IsEmpty)
        {
            syncedJsonl = CaptionCurator.SyncMetadataJsonlFiles(
                Path.GetFullPath(effectiveOptions.DatasetDirectory),
                writtenCaptionsByStem);
        }

        return new AutoCaptionSummary
        {
            ResolvedModelName = resolvedModel,
            TotalImages = total,
            CaptionedCount = captioned,
            SkippedExistingCount = skipped,
            SkippedDuplicateCount = skippedDuplicates,
            IndexCacheHits = report.IndexCacheHits,
            RefusedCount = refused,
            FailedCount = failed,
            MetadataJsonlSynced = syncedJsonl,
            AbortedReason = abortedReason,
            Errors = errors.OrderBy(e => e, StringComparer.OrdinalIgnoreCase).ToList()
        };
    }

    /// <summary>Determines whether the endpoint targets native Ollama (/api/generate) vs OpenAI-compatible chat completions.</summary>
    public static bool IsOpenAiCompatibleEndpoint(string endpointUrl)
    {
        string trimmed = endpointUrl.Trim().TrimEnd('/');
        return trimmed.EndsWith("/v1", StringComparison.OrdinalIgnoreCase)
            || trimmed.Contains("/v1/", StringComparison.OrdinalIgnoreCase)
            || trimmed.EndsWith("/chat/completions", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Builds the exact request URI and JSON payload for either Ollama or OpenAI-compatible vision endpoints.</summary>
    public static (string RequestUri, string JsonBody) BuildVisionRequest(
        string endpointUrl,
        string modelName,
        string prompt,
        byte[] imageBytes,
        MediaFormat format,
        int ollamaNumCtx = 2048,
        string? systemPrompt = null)
    {
        string baseUrl = HavenBridgeClient.ValidateHttpBaseUrl(endpointUrl, "http://127.0.0.1:11434");
        string b64 = Convert.ToBase64String(imageBytes);
        string sys = string.IsNullOrWhiteSpace(systemPrompt) ? DefaultSystemPrompt : systemPrompt.Trim();

        if (IsOpenAiCompatibleEndpoint(baseUrl))
        {
            string uri = baseUrl.EndsWith("/chat/completions", StringComparison.OrdinalIgnoreCase)
                ? baseUrl
                : $"{baseUrl}/chat/completions";

            string mime = format switch
            {
                MediaFormat.Png => "image/png",
                MediaFormat.WebP => "image/webp",
                MediaFormat.Bmp => "image/bmp",
                _ => "image/jpeg"
            };

            var payload = new
            {
                model = modelName,
                temperature = 0.2,
                max_tokens = 220,
                messages = new object[]
                {
                    new
                    {
                        role = "system",
                        content = sys
                    },
                    new
                    {
                        role = "user",
                        content = new object[]
                        {
                            new { type = "text", text = prompt },
                            new { type = "image_url", image_url = new { url = $"data:{mime};base64,{b64}" } }
                        }
                    }
                }
            };
            return (uri, JsonSerializer.Serialize(payload));
        }
        else
        {
            string uri = baseUrl.EndsWith("/api/generate", StringComparison.OrdinalIgnoreCase)
                ? baseUrl
                : $"{baseUrl}/api/generate";

            // Set think=false, per-request system override (suppresses persona Modelfiles), and bounded num_ctx (2048 vs 262144 default).
            int safeCtx = Math.Clamp(ollamaNumCtx, 512, 16384);
            var payload = new
            {
                model = modelName,
                system = sys,
                prompt,
                images = new[] { b64 },
                stream = false,
                think = false,
                options = new { temperature = 0.2, num_predict = 220, num_ctx = safeCtx }
            };
            return (uri, JsonSerializer.Serialize(payload));
        }
    }

    /// <summary>Cleans raw VLM output (code fences, bullets, boilerplate chatter) into clean LoRA training captions with trigger prepended.</summary>
    public static string NormalizeCaption(
        string raw,
        string? triggerWord,
        CaptionStyle style = CaptionStyle.BooruTags,
        int maxTagCount = 40)
    {
        if (string.IsNullOrWhiteSpace(raw)) return string.Empty;

        string cleaned = raw.Trim();
        if (cleaned.StartsWith("```", StringComparison.Ordinal))
        {
            int nl = cleaned.IndexOf('\n');
            if (nl >= 0) cleaned = cleaned[(nl + 1)..];
            if (cleaned.EndsWith("```", StringComparison.Ordinal))
            {
                cleaned = cleaned[..^3];
            }
            cleaned = cleaned.Trim();
        }

        // Drop trailing "Note: ..." commentary lines often appended by VLMs.
        int noteIdx = cleaned.IndexOf("\nNote:", StringComparison.OrdinalIgnoreCase);
        if (noteIdx > 0) cleaned = cleaned[..noteIdx].Trim();

        // Strip conversational intros repeatedly (e.g. "Sure, here are the tags:\nTags: ...").
        bool strippedAny;
        do
        {
            strippedAny = false;
            foreach (string prefix in BoilerplatePrefixes)
            {
                if (cleaned.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                {
                    cleaned = cleaned[prefix.Length..].Trim();
                    strippedAny = true;
                }
            }
        } while (strippedAny);

        cleaned = cleaned.Trim().Trim('"', '\'');

        if (style == CaptionStyle.NaturalLanguage)
        {
            string prose = Regex.Replace(cleaned, @"\s+", " ").Trim();
            if (string.IsNullOrWhiteSpace(prose)) return string.Empty;
            if (!string.IsNullOrWhiteSpace(triggerWord) &&
                !prose.Contains(triggerWord.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                return $"{triggerWord.Trim()}, {prose}";
            }
            return prose;
        }

        // Tag-list mode: strip bullet/numbered list markers per line before splitting on commas.
        var lines = cleaned.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var normalizedLines = new List<string>(lines.Length);
        foreach (string line in lines)
        {
            string l = Regex.Replace(line, @"^(\s*[-*•]+|\s*\d+[\.\)])\s*", "").Trim();
            if (!string.IsNullOrEmpty(l)) normalizedLines.Add(l);
        }

        string joined = string.Join(", ", normalizedLines);

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var parts = new List<string>();

        if (!string.IsNullOrWhiteSpace(triggerWord))
        {
            string trig = triggerWord.Trim();
            seen.Add(trig);
            parts.Add(trig);
        }

        int cap = maxTagCount > 0 ? maxTagCount : int.MaxValue;
        foreach (string seg in joined.Split([',', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (parts.Count >= cap) break;
            string token = seg.Trim().Trim('"', '\'').TrimEnd('.');
            if (token.Length == 0) continue;
            if (seen.Add(token))
            {
                parts.Add(token);
            }
        }

        return string.Join(", ", parts);
    }

    /// <summary>Emits a resumable cloud-side Python auto-captioner supporting WD14 Tagger and Florence-2.</summary>
    public static string EmitCloudAutoCaptionScript(string triggerWord, string defaultEngine = "wd14")
    {
        string safeTrig = TrainingConfigEmitter.EscapeBashDoubleQuoted(triggerWord.Trim());
        string safeEngine = defaultEngine.Equals("florence2", StringComparison.OrdinalIgnoreCase) ? "florence2" : "wd14";
        return $$"""
            #!/usr/bin/env python3
            # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
            # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
            '''
            LoRA Forge — Cloud-Side Resumable Auto-Captioner (WD14 Tagger v3 / Florence-2)
            Runs on your remote CUDA GPU or TPU host right before training to replace placeholder
            captions with rich per-image tags and synchronize both .txt sidecars and metadata.jsonl.

            Usage:
              python3 auto_caption.py --dir ./train --manifest ./metadata.jsonl --trigger "{{safeTrig}}" --engine {{safeEngine}}
            '''
            import argparse
            import csv
            import json
            from pathlib import Path

            import numpy as np
            from PIL import Image, ImageOps

            IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


            def clean_tags(tags, trigger: str):
                seen = set()
                out = []
                if trigger:
                    seen.add(trigger.lower())
                    out.append(trigger)
                for t in tags:
                    tok = t.strip().replace("_", " ")
                    if tok and tok.lower() not in seen:
                        seen.add(tok.lower())
                        out.append(tok)
                return ", ".join(out)


            def run_wd14(images, trigger: str, threshold: float, repo_id: str, overwrite: bool):
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download

                model_path = hf_hub_download(repo_id=repo_id, filename="model.onnx")
                tags_path = hf_hub_download(repo_id=repo_id, filename="selected_tags.csv")

                tag_names = []
                general_indices = []
                char_indices = []
                with open(tags_path, "r", encoding="utf-8") as f:
                    for idx, row in enumerate(csv.DictReader(f)):
                        tag_names.append(row["name"])
                        cat = int(row["category"])
                        if cat == 0:
                            general_indices.append(idx)
                        elif cat == 4:
                            char_indices.append(idx)

                providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in ort.get_available_providers()]
                sess = ort.InferenceSession(model_path, providers=providers)
                input_name = sess.get_inputs()[0].name
                target_size = sess.get_inputs()[0].shape[1]

                results = {}
                for i, img_path in enumerate(images, 1):
                    txt_path = img_path.with_suffix(".txt")
                    if not overwrite and txt_path.exists():
                        existing = txt_path.read_text(encoding="utf-8").strip()
                        if existing and len(existing.split(",")) >= 4:
                            results[img_path.name] = existing
                            continue

                    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
                    # Pad to square on white canvas per SmilingWolf WD14 preprocessing spec.
                    side = max(img.size)
                    canvas = Image.new("RGB", (side, side), (255, 255, 255))
                    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
                    resized = canvas.resize((target_size, target_size), Image.BICUBIC)
                    arr = np.asarray(resized, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
                    arr = np.expand_dims(arr, axis=0)

                    probs = sess.run(None, {input_name: arr})[0][0]
                    picked = [tag_names[k] for k in char_indices if probs[k] >= max(0.75, threshold)]
                    picked += [tag_names[k] for k in general_indices if probs[k] >= threshold]
                    caption = clean_tags(picked, trigger)
                    txt_path.write_text(caption, encoding="utf-8")
                    results[img_path.name] = caption
                    if i % 100 == 0 or i == len(images):
                        print(f"[WD14] Captioned {i}/{len(images)} images")
                return results


            def run_florence(images, trigger: str, repo_id: str, overwrite: bool):
                import torch
                from transformers import AutoModelForCausalLM, AutoProcessor

                device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.bfloat16 if device == "cuda" else torch.float32
                processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)
                model = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=dtype, trust_remote_code=True).to(device).eval()

                task_prompt = "<MORE_DETAILED_CAPTION>"
                results = {}
                for i, img_path in enumerate(images, 1):
                    txt_path = img_path.with_suffix(".txt")
                    if not overwrite and txt_path.exists():
                        existing = txt_path.read_text(encoding="utf-8").strip()
                        if existing and len(existing.split(",")) >= 4:
                            results[img_path.name] = existing
                            continue

                    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
                    inputs = processor(text=task_prompt, images=img, return_tensors="pt").to(device, dtype)
                    with torch.no_grad():
                        gen = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], max_new_tokens=160, num_beams=3)
                    parsed = processor.post_process_generation(
                        processor.batch_decode(gen, skip_special_tokens=False)[0],
                        task=task_prompt,
                        image_size=img.size,
                    )
                    text = parsed.get(task_prompt, "").strip()
                    caption = f"{trigger}, {text}" if trigger and trigger.lower() not in text.lower() else text
                    txt_path.write_text(caption, encoding="utf-8")
                    results[img_path.name] = caption
                    if i % 50 == 0 or i == len(images):
                        print(f"[Florence-2] Captioned {i}/{len(images)} images")
                return results


            def sync_manifest(manifest_path: Path, captions: dict):
                if not manifest_path or not manifest_path.exists():
                    return
                updated = []
                for line in manifest_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    fn = row.get("file_name")
                    if fn in captions:
                        row["text"] = captions[fn]
                    updated.append(json.dumps(row, ensure_ascii=False))
                manifest_path.write_text("\n".join(updated) + "\n", encoding="utf-8")
                print(f"[Sync] Updated {manifest_path}")


            def main():
                ap = argparse.ArgumentParser()
                ap.add_argument("--dir", required=True, help="Root directory containing staged training images")
                ap.add_argument("--manifest", default="./metadata.jsonl", help="Optional metadata.jsonl to update in-place")
                ap.add_argument("--trigger", default="{{safeTrig}}")
                ap.add_argument("--engine", choices=["wd14", "florence2"], default="{{defaultEngine}}")
                ap.add_argument("--threshold", type=float, default=0.35)
                ap.add_argument("--repo", default="")
                ap.add_argument("--overwrite", action="store_true")
                args = ap.parse_args()

                root = Path(args.dir)
                images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
                if not images:
                    print(f"No images found under {root}")
                    return

                if args.engine == "florence2":
                    repo = args.repo or "microsoft/Florence-2-base"
                    captions = run_florence(images, args.trigger, repo, args.overwrite)
                else:
                    repo = args.repo or "SmilingWolf/wd-eva02-large-tagger-v3"
                    captions = run_wd14(images, args.trigger, args.threshold, repo, args.overwrite)

                sync_manifest(Path(args.manifest), captions)
                img_manifest = root / "images" / "metadata.jsonl"
                if img_manifest.exists():
                    sync_manifest(img_manifest, captions)


            if __name__ == "__main__":
                main()
            """;
    }

    private static async Task<string> RequestCaptionAsync(
        HttpClient http,
        MediaEntry entry,
        AutoCaptionOptions options,
        Func<string, int, (byte[] Bytes, MediaFormat Format)?>? imagePreprocessor,
        CancellationToken ct)
    {
        byte[] bytes;
        MediaFormat sendFormat;

        var pre = imagePreprocessor?.Invoke(entry.FullPath, options.MaxVisionEdge);
        if (pre is not null && pre.Value.Bytes.Length > 0)
        {
            bytes = pre.Value.Bytes;
            sendFormat = pre.Value.Format;
        }
        else
        {
            bytes = await File.ReadAllBytesAsync(entry.FullPath, ct).ConfigureAwait(false);
            sendFormat = entry.Format;
        }

        var (uri, body) = BuildVisionRequest(
            options.EndpointUrl,
            options.ModelName,
            options.Prompt,
            bytes,
            sendFormat,
            options.OllamaNumCtx);

        using var req = new HttpRequestMessage(HttpMethod.Post, uri)
        {
            Content = new StringContent(body, Utf8NoBom, "application/json")
        };

        HttpResponseMessage resp;
        try
        {
            resp = await http.SendAsync(req, ct).ConfigureAwait(false);
        }
        catch (HttpRequestException ex)
        {
            throw new FatalEndpointException($"Endpoint unreachable ({uri}): {ex.Message}");
        }

        using (resp)
        {
            string responseText = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                string detail = $"HTTP {(int)resp.StatusCode}: {Truncate(responseText, 240)}";
                if (resp.StatusCode is HttpStatusCode.NotFound or HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
                {
                    throw new FatalEndpointException($"{detail} — verify Endpoint URL, Model Name (use Detect Models), or API Key.");
                }
                if (resp.StatusCode == HttpStatusCode.BadRequest &&
                    (responseText.Contains("does not support", StringComparison.OrdinalIgnoreCase) ||
                     responseText.Contains("not a vision", StringComparison.OrdinalIgnoreCase) ||
                     responseText.Contains("missing image", StringComparison.OrdinalIgnoreCase)))
                {
                    throw new FatalEndpointException($"{detail} — selected model does not support vision inputs.");
                }
                if ((int)resp.StatusCode >= 500 &&
                    (responseText.Contains("runtime OOM", StringComparison.OrdinalIgnoreCase) ||
                     responseText.Contains("failed to allocate", StringComparison.OrdinalIgnoreCase) ||
                     responseText.Contains("failed to process mtmd", StringComparison.OrdinalIgnoreCase) ||
                     responseText.Contains("llama-server terminated", StringComparison.OrdinalIgnoreCase)))
                {
                    throw new FatalEndpointException($"{detail} — vision backend ran out of memory (try a smaller model or lower MaxVisionEdge).");
                }
                throw new HttpRequestException(detail);
            }

            using JsonDocument doc = JsonDocument.Parse(responseText);
            if (IsOpenAiCompatibleEndpoint(options.EndpointUrl))
            {
                if (doc.RootElement.TryGetProperty("choices", out var choices) &&
                    choices.ValueKind == JsonValueKind.Array &&
                    choices.GetArrayLength() > 0)
                {
                    var msg = choices[0].GetProperty("message");
                    if (msg.TryGetProperty("content", out var content))
                    {
                        return content.GetString() ?? string.Empty;
                    }
                }
                return string.Empty;
            }
            else
            {
                if (doc.RootElement.TryGetProperty("response", out var r) && r.GetString() is string text && !string.IsNullOrWhiteSpace(text))
                {
                    return text;
                }
                return string.Empty;
            }
        }
    }

    private static string Truncate(string s, int max) => s.Length <= max ? s : s[..max] + "...";
}
