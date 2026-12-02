// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace LoraForge.Core;

/// <summary>
/// Zero-dependency HTTP client bridging LoRA Forge to a running Haven Diffusion (sd-server)
/// instance for live LoRA discovery verification (/api/telemetry) and smoke-test rendering.
/// </summary>
public static class HavenBridgeClient
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    /// <summary>Validates that an endpoint URL uses http:// or https:// and returns its normalized base URI.</summary>
    public static string ValidateHttpBaseUrl(string? serverUrl, string fallback = "http://127.0.0.1:1234")
    {
        string raw = string.IsNullOrWhiteSpace(serverUrl) ? fallback : serverUrl.Trim();
        if (!Uri.TryCreate(raw, UriKind.Absolute, out Uri? parsed) ||
            (parsed.Scheme != Uri.UriSchemeHttp && parsed.Scheme != Uri.UriSchemeHttps))
        {
            throw new ArgumentException($"Invalid endpoint URL '{raw}'. Only http:// and https:// URLs are permitted.", nameof(serverUrl));
        }
        return raw.TrimEnd('/');
    }

    /// <summary>Probes Haven Diffusion /api/telemetry to inspect active checkpoint and discovered LoRAs.</summary>
    public static async Task<HavenTelemetrySnapshot> ProbeTelemetryAsync(
        string serverUrl = "http://127.0.0.1:1234",
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        string baseUrl;
        try
        {
            baseUrl = ValidateHttpBaseUrl(serverUrl);
        }
        catch (ArgumentException ex)
        {
            return new HavenTelemetrySnapshot
            {
                ServerUrl = (serverUrl ?? string.Empty).Trim(),
                IsReachable = false,
                ErrorMessage = ex.Message
            };
        }
        string uri = $"{baseUrl}/api/telemetry";

        using var http = httpHandler is null
            ? new HttpClient()
            : new HttpClient(httpHandler, disposeHandler: false);
        http.Timeout = TimeSpan.FromSeconds(10);

        try
        {
            using HttpResponseMessage resp = await http.GetAsync(uri, ct).ConfigureAwait(false);
            string text = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                return new HavenTelemetrySnapshot
                {
                    ServerUrl = baseUrl,
                    IsReachable = false,
                    ErrorMessage = $"HTTP {(int)resp.StatusCode}: {text}"
                };
            }

            using JsonDocument doc = JsonDocument.Parse(text);
            JsonElement root = doc.RootElement;

            string? activeModel = TryGetString(root, "active_model");
            string? activeArch = TryGetString(root, "active_arch");
            var loras = new List<HavenLoraInfo>();

            if (root.TryGetProperty("loras", out var lorasArr) && lorasArr.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement el in lorasArr.EnumerateArray())
                {
                    if (el.ValueKind != JsonValueKind.Object) continue;
                    string name = TryGetString(el, "name") ?? TryGetString(el, "id") ?? "(unnamed)";
                    string? baseArch = TryGetString(el, "base_arch")
                        ?? TryGetString(el, "arch")
                        ?? TryGetString(el, "architecture");
                    double recWeight = el.TryGetProperty("recommended_weight", out var rw) && rw.TryGetDouble(out double w) ? w : 0.8;
                    bool? compatible = el.TryGetProperty("compatible", out var cmp) &&
                        (cmp.ValueKind == JsonValueKind.True || cmp.ValueKind == JsonValueKind.False)
                        ? cmp.GetBoolean()
                        : null;

                    var triggers = new List<string>();
                    if (el.TryGetProperty("triggers", out var trArr) && trArr.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var t in trArr.EnumerateArray())
                        {
                            if (t.ValueKind == JsonValueKind.String && t.GetString() is string ts && !string.IsNullOrWhiteSpace(ts))
                            {
                                triggers.Add(ts);
                            }
                        }
                    }

                    loras.Add(new HavenLoraInfo(name, baseArch, recWeight, triggers, compatible));
                }
            }

            return new HavenTelemetrySnapshot
            {
                ServerUrl = baseUrl,
                IsReachable = true,
                ActiveModel = activeModel,
                ActiveArchitecture = activeArch,
                DiscoveredLoras = loras
            };
        }
        catch (Exception ex)
        {
            return new HavenTelemetrySnapshot
            {
                ServerUrl = baseUrl,
                IsReachable = false,
                ErrorMessage = ex.Message
            };
        }
    }

    /// <summary>Runs a quick smoke-test image generation on Haven Diffusion using a deployed LoRA.</summary>
    public static async Task<byte[]> SmokeTestRenderAsync(
        string serverUrl,
        string prompt,
        string loraName,
        double weight = 0.8,
        int width = 512,
        int height = 512,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        string baseUrl = ValidateHttpBaseUrl(serverUrl);
        string uri = $"{baseUrl}/v1/images/generations";

        using var http = httpHandler is null
            ? new HttpClient()
            : new HttpClient(httpHandler, disposeHandler: false);
        http.Timeout = TimeSpan.FromMinutes(3);

        string loraSpec = $"{loraName}:{weight.ToString("0.##", CultureInfo.InvariantCulture)}";
        var payload = new
        {
            prompt,
            size = $"{width}x{height}",
            lora = loraSpec,
            auto_triggers = true,
            response_format = "b64_json"
        };

        using var content = new StringContent(JsonSerializer.Serialize(payload), Utf8NoBom, "application/json");
        using HttpResponseMessage resp = await http.PostAsync(uri, content, ct).ConfigureAwait(false);
        string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        if (!resp.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"Haven render failed (HTTP {(int)resp.StatusCode}): {body}");
        }

        using JsonDocument doc = JsonDocument.Parse(body);
        if (doc.RootElement.TryGetProperty("data", out var data) &&
            data.ValueKind == JsonValueKind.Array &&
            data.GetArrayLength() > 0 &&
            data[0].TryGetProperty("b64_json", out var b64Prop) &&
            b64Prop.GetString() is string b64 &&
            !string.IsNullOrWhiteSpace(b64))
        {
            return Convert.FromBase64String(b64);
        }

        throw new InvalidDataException("Haven server did not return b64_json image bytes.");
    }

    private static string? TryGetString(JsonElement el, string prop) =>
        el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.String
            && !string.IsNullOrWhiteSpace(v.GetString())
            ? v.GetString()
            : null;
}
