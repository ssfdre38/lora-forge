using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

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

    private sealed class FatalEndpointException(string message) : Exception(message);

    /// <summary>Queries Ollama (/api/tags) or OpenAI-compatible (/v1/models) to list installed models, prioritizing vision-capable models.</summary>
    public static async Task<IReadOnlyList<string>> ListModelsAsync(
        string endpointUrl,
        string? apiKey = null,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        string baseUrl = (endpointUrl ?? "http://127.0.0.1:11434").Trim().TrimEnd('/');
        bool openAi = IsOpenAiCompatibleEndpoint(baseUrl);

        string uri;
        if (openAi)
        {
            string root = baseUrl.EndsWith("/chat/completions", StringComparison.OrdinalIgnoreCase)
                ? baseUrl[..^"/chat/completions".Length]
                : baseUrl;
            uri = $"{root.TrimEnd('/')}/models";
        }
        else
        {
            string root = baseUrl.EndsWith("/api/generate", StringComparison.OrdinalIgnoreCase)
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

        var models = new List<string>();
        using JsonDocument doc = JsonDocument.Parse(body);
        if (openAi)
        {
            if (doc.RootElement.TryGetProperty("data", out var data) && data.ValueKind == JsonValueKind.Array)
            {
                foreach (var el in data.EnumerateArray())
                {
                    if (el.TryGetProperty("id", out var id) && id.GetString() is string name && !string.IsNullOrWhiteSpace(name))
                    {
                        models.Add(name);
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
                        models.Add(name);
                    }
                }
            }
        }

        return models
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderByDescending(GetVisionRank)
            .ThenBy(m => m, StringComparer.OrdinalIgnoreCase)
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

    /// <summary>Runs resumable concurrent auto-captioning over static images with fail-fast detection on fatal endpoint/model errors.</summary>
    public static async Task<AutoCaptionSummary> CaptionDirectoryAsync(
        AutoCaptionOptions options,
        IProgress<(int Done, int Total, string CurrentFile)>? progress = null,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(options.DatasetDirectory) || !Directory.Exists(options.DatasetDirectory))
        {
            throw new DirectoryNotFoundException($"Dataset directory not found: {options.DatasetDirectory}");
        }

        // Fast header-only scan (no SHA-256 hashing needed for captioning).
        var report = DatasetScanner.Scan(
            options.DatasetDirectory,
            new DatasetScanOptions { ComputeContentHashes = false },
            ct: ct);

        var targets = report.Entries
            .Where(e => e.Kind == MediaKind.StaticImage)
            .OrderBy(e => e.RelativePath, StringComparer.OrdinalIgnoreCase)
            .ToList();

        if (options.MaxImages > 0 && targets.Count > options.MaxImages)
        {
            targets = targets.Take(options.MaxImages).ToList();
        }

        int total = targets.Count;
        int done = 0;
        int captioned = 0;
        int skipped = 0;
        int failed = 0;
        int consecutiveInitialFailures = 0;
        string? abortedReason = null;
        var errors = new ConcurrentBag<string>();

        using var http = httpHandler is null
            ? new HttpClient()
            : new HttpClient(httpHandler, disposeHandler: false);
        http.Timeout = TimeSpan.FromSeconds(Math.Clamp(options.TimeoutSeconds, 10, 600));

        if (!string.IsNullOrWhiteSpace(options.ApiKey))
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", options.ApiKey.Trim());
        }

        using var abortCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var linkedCt = abortCts.Token;

        using var sem = new SemaphoreSlim(Math.Clamp(options.MaxConcurrency, 1, 16));
        var tasks = targets.Select(async entry =>
        {
            try
            {
                await sem.WaitAsync(linkedCt).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                return;
            }

            try
            {
                linkedCt.ThrowIfCancellationRequested();
                string sidecarPath = Path.ChangeExtension(entry.FullPath, ".txt");
                if (!options.OverwriteExisting && File.Exists(sidecarPath))
                {
                    string existing = await File.ReadAllTextAsync(sidecarPath, linkedCt).ConfigureAwait(false);
                    if (!string.IsNullOrWhiteSpace(existing))
                    {
                        Interlocked.Increment(ref skipped);
                        int curSkip = Interlocked.Increment(ref done);
                        progress?.Report((curSkip, total, entry.RelativePath));
                        return;
                    }
                }

                string rawCaption = await RequestCaptionAsync(http, entry, options, linkedCt).ConfigureAwait(false);
                string cleanCaption = NormalizeCaption(rawCaption, options.TriggerWord);
                if (string.IsNullOrWhiteSpace(cleanCaption))
                {
                    throw new InvalidOperationException("Vision model returned an empty caption.");
                }

                await File.WriteAllTextAsync(sidecarPath, cleanCaption, Utf8NoBom, linkedCt).ConfigureAwait(false);
                Interlocked.Increment(ref captioned);
                Interlocked.Exchange(ref consecutiveInitialFailures, 0);
            }
            catch (FatalEndpointException fex)
            {
                Interlocked.Increment(ref failed);
                errors.Add($"{entry.RelativePath}: {fex.Message}");
                Interlocked.CompareExchange(ref abortedReason, fex.Message, null);
                abortCts.Cancel();
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested && abortedReason is not null)
            {
                // Stopped early due to fatal endpoint/model failure on another worker.
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception ex)
            {
                Interlocked.Increment(ref failed);
                errors.Add($"{entry.RelativePath}: {ex.Message}");
                if (Volatile.Read(ref captioned) == 0 && Interlocked.Increment(ref consecutiveInitialFailures) >= 5)
                {
                    string reason = $"Aborted early after 5 consecutive initial failures (last error: {ex.Message})";
                    Interlocked.CompareExchange(ref abortedReason, reason, null);
                    abortCts.Cancel();
                }
            }
            finally
            {
                int cur = Interlocked.Increment(ref done);
                progress?.Report((cur, total, entry.RelativePath));
                sem.Release();
            }
        });

        await Task.WhenAll(tasks).ConfigureAwait(false);
        ct.ThrowIfCancellationRequested();

        return new AutoCaptionSummary
        {
            TotalImages = total,
            CaptionedCount = captioned,
            SkippedExistingCount = skipped,
            FailedCount = failed,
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
        MediaFormat format)
    {
        string baseUrl = endpointUrl.Trim().TrimEnd('/');
        string b64 = Convert.ToBase64String(imageBytes);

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

            // Set think=false so reasoning-capable VLMs (Gemma 4, Qwen 3.5) emit tags directly into `response`.
            var payload = new
            {
                model = modelName,
                prompt,
                images = new[] { b64 },
                stream = false,
                think = false,
                options = new { temperature = 0.2, num_predict = 220 }
            };
            return (uri, JsonSerializer.Serialize(payload));
        }
    }

    /// <summary>Cleans raw VLM output into comma-separated LoRA training tags with trigger prepended.</summary>
    public static string NormalizeCaption(string raw, string? triggerWord)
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
        }

        // Strip common conversational preambles like "Tags:" or "Caption:".
        foreach (string prefix in new[] { "tags:", "caption:", "description:", "here are the tags:" })
        {
            if (cleaned.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                cleaned = cleaned[prefix.Length..].Trim();
            }
        }

        cleaned = cleaned.Replace("\r\n", ", ").Replace('\n', ',').Trim().Trim('"', '\'');

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var parts = new List<string>();

        if (!string.IsNullOrWhiteSpace(triggerWord))
        {
            string trig = triggerWord.Trim();
            seen.Add(trig);
            parts.Add(trig);
        }

        foreach (string seg in cleaned.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string token = seg.Trim().TrimEnd('.');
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
        string safeTrig = triggerWord.Trim().Replace("\"", "\\\"");
        return $$"""
            #!/usr/bin/env python3
            '''
            LoRA Forge — Cloud-Side Resumable Auto-Captioner (WD14 Tagger v3 / Florence-2)
            Runs on your remote CUDA GPU or TPU host right before training to replace placeholder
            captions with rich per-image tags and synchronize both .txt sidecars and metadata.jsonl.

            Usage:
              python3 auto_caption.py --dir ./train --manifest ./metadata.jsonl --trigger "{{safeTrig}}" --engine {{defaultEngine}}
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
        CancellationToken ct)
    {
        byte[] bytes = await File.ReadAllBytesAsync(entry.FullPath, ct).ConfigureAwait(false);
        var (uri, body) = BuildVisionRequest(options.EndpointUrl, options.ModelName, options.Prompt, bytes, entry.Format);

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
