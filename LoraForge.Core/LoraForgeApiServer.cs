// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Collections.Concurrent;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading.Channels;

namespace LoraForge.Core;

/// <summary>Configuration options for the zero-NuGet LoRA Forge HTTP REST &amp; SSE daemon.</summary>
public sealed record LoraForgeApiServerOptions
{
    public string Host { get; init; } = "127.0.0.1";
    public int Port { get; init; } = 7865;
    public string? ApiKey { get; init; }
    public bool AllowInsecureRemote { get; init; }
    public int MaxRequestBodyBytes { get; init; } = 2 * 1024 * 1024;
    public int MaxRetainedLogsPerJob { get; init; } = 2000;
}

/// <summary>Immutable status snapshot of a background API job.</summary>
public sealed record ApiJobSnapshot
{
    public required string Id { get; init; }
    public required string Kind { get; init; }
    public required string Status { get; init; } // queued | running | stopping | completed | stopped | failed
    public DateTimeOffset CreatedAtUtc { get; init; }
    public DateTimeOffset? StartedAtUtc { get; init; }
    public DateTimeOffset? FinishedAtUtc { get; init; }
    public double ElapsedSeconds { get; init; }
    public string? Summary { get; init; }
    public string? Error { get; init; }
    public object? Result { get; init; }
    public string? LatestSampleUrl { get; init; }
    public int LogCount { get; init; }
    public IReadOnlyList<string> RecentLogs { get; init; } = Array.Empty<string>();
}

/// <summary>
/// Zero-NuGet .NET 10 HTTP REST + Server-Sent Events (SSE) API server exposing LoRA Forge
/// dataset scanning, staging, tag hygiene, WD14/VLM captioning, training emission, Local CPU/GPU
/// training with graceful Stop &amp; Save, SafeTensors inspection/conversion, and Haven bridge checks.
/// </summary>
public sealed class LoraForgeApiServer : IDisposable
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private static readonly Regex SamplePreviewRx = new(
        @"Sample preview\b[^\r\n]*->\s*([^\r\n]+\.png)\b",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);
    private static readonly Lazy<byte[]> EmbeddedWebUiBytes = new(LoadEmbeddedWebUi);
    private static readonly Lazy<byte[]> EmbeddedFaviconSvgBytes = new(() => LoadEmbeddedResource("LoraForge.Core.WebUi.lora-forge.svg"));
    private static readonly Lazy<byte[]> EmbeddedFaviconIcoBytes = new(() => LoadEmbeddedResource("LoraForge.Core.WebUi.lora-forge.ico"));
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        Converters = { new JsonStringEnumConverter() }
    };

    private const int MaxHeaderBytes = 64 * 1024;

    private readonly LoraForgeApiServerOptions _options;
    private readonly byte[]? _apiKeyBytes;
    private readonly IPAddress _bindAddress;
    private readonly string _bindHostLabel;
    private readonly int _requestedPort;
    private TcpListener? _listener;
    private readonly ConcurrentDictionary<string, JobRecord> _jobs = new(StringComparer.Ordinal);
    private readonly DateTimeOffset _startedAtUtc = DateTimeOffset.UtcNow;
    private CancellationTokenSource? _serverCts;
    private Task? _acceptLoop;
    private bool _disposed;

    public string BindHost => _bindHostLabel;
    public int BoundPort { get; private set; }
    public string BaseUrl { get; private set; }
    public bool IsRunning => _listener is not null && _serverCts is { IsCancellationRequested: false };

    public LoraForgeApiServer(LoraForgeApiServerOptions? options = null)
    {
        _options = options ?? new LoraForgeApiServerOptions();
        if (_options.Port is < 0 or > 65535)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "Port must be between 0 and 65535.");
        }

        string host = string.IsNullOrWhiteSpace(_options.Host) ? "127.0.0.1" : _options.Host.Trim();
        _bindAddress = ServerConfigStore.ResolveBindAddress(host);
        _bindHostLabel = host is "*" or "+" ? "0.0.0.0" : host;
        bool isLoopback = ServerConfigStore.IsLoopbackHost(host);

        bool hasKey = !string.IsNullOrWhiteSpace(_options.ApiKey);
        if (!isLoopback && !hasKey && !_options.AllowInsecureRemote)
        {
            throw new InvalidOperationException(
                $"Refusing to bind non-loopback address '{host}' without --api-key (or LORAFORGE_API_KEY). " +
                "Provide --api-key <secret> or pass --allow-insecure-remote explicitly.");
        }

        if (hasKey)
        {
            _apiKeyBytes = Encoding.UTF8.GetBytes(_options.ApiKey!.Trim());
        }

        _requestedPort = _options.Port;
        BoundPort = _options.Port;
        BaseUrl = FormatBaseUrl(_bindAddress, BoundPort);
    }

    /// <summary>Starts listening for incoming HTTP REST, Web UI, and SSE requests (no admin/URLACL required).</summary>
    public void Start(CancellationToken externalCt = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_listener is not null) return;

        var listener = new TcpListener(_bindAddress, _requestedPort);
        try
        {
            if (OperatingSystem.IsWindows())
            {
                listener.ExclusiveAddressUse = true;
            }
            // Note: on Linux/Unix, .NET's SocketPal automatically applies SO_REUSEADDR (for fast TIME_WAIT restarts)
            // without enabling SO_REUSEPORT. Explicitly setting SocketOptionName.ReuseAddress=true on Linux would
            // also enable SO_REUSEPORT and allow duplicate processes to silently share/hijack the same port.
            listener.Start(backlog: 64);
        }
        catch (SocketException ex) when (ex.SocketErrorCode == SocketError.AddressAlreadyInUse)
        {
            try { listener.Dispose(); } catch { }
            throw new InvalidOperationException(
                $"Port {_requestedPort} on {_bindHostLabel} is already in use by another application. " +
                "Choose another port with --port <number>, LORAFORGE_PORT, or server.json.", ex);
        }
        catch (SocketException ex) when (ex.SocketErrorCode == SocketError.AddressNotAvailable)
        {
            try { listener.Dispose(); } catch { }
            throw new InvalidOperationException(
                $"Cannot bind IP address '{_bindHostLabel}' — it is not assigned to an active local or VPN network interface on this machine.", ex);
        }
        catch (SocketException ex) when (ex.SocketErrorCode == SocketError.AccessDenied)
        {
            try { listener.Dispose(); } catch { }
            throw new InvalidOperationException(
                $"Access denied binding {_bindHostLabel}:{_requestedPort}. Try a port >= 1024 (e.g. 7865 or 7890).", ex);
        }
        catch
        {
            try { listener.Dispose(); } catch { }
            throw;
        }

        _listener = listener;
        BoundPort = ((IPEndPoint)listener.LocalEndpoint).Port;
        BaseUrl = FormatBaseUrl(_bindAddress, BoundPort);
        _serverCts = CancellationTokenSource.CreateLinkedTokenSource(externalCt);
        _acceptLoop = Task.Run(() => AcceptLoopAsync(listener, _serverCts.Token), CancellationToken.None);
    }

    /// <summary>Returns all local / LAN / VPN URLs where this running server can be reached.</summary>
    public IReadOnlyList<string> GetReachableUrls()
    {
        if (_bindAddress.Equals(IPAddress.Any) || _bindAddress.Equals(IPAddress.IPv6Any))
        {
            var urls = new List<string> { $"http://127.0.0.1:{BoundPort}/" };
            foreach (var addr in ServerConfigStore.EnumerateBindableAddresses())
            {
                if (addr.Category is "Loopback" or "All") continue;
                urls.Add($"http://{addr.Address}:{BoundPort}/");
            }
            return urls;
        }
        return [BaseUrl + "/"];
    }

    private static string FormatBaseUrl(IPAddress bindIp, int port)
    {
        if (bindIp.Equals(IPAddress.Any)) return $"http://127.0.0.1:{port}";
        if (bindIp.Equals(IPAddress.IPv6Any)) return $"http://[::1]:{port}";
        return bindIp.AddressFamily == AddressFamily.InterNetworkV6
            ? $"http://[{bindIp}]:{port}"
            : $"http://{bindIp}:{port}";
    }

    /// <summary>Signals graceful stop to active jobs and stops the TCP listener.</summary>
    public async Task StopAsync()
    {
        if (_serverCts is null && _listener is null) return;
        try { _serverCts?.Cancel(); } catch { }
        foreach (var kv in _jobs)
        {
            kv.Value.RequestStop();
        }
        try { _listener?.Stop(); } catch { }
        _listener = null;
        if (_acceptLoop is not null)
        {
            try { await _acceptLoop.ConfigureAwait(false); } catch { }
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { _serverCts?.Cancel(); } catch { }
        foreach (var kv in _jobs) kv.Value.RequestStop();
        try { _listener?.Stop(); } catch { }
        _listener = null;
        try { _serverCts?.Dispose(); } catch { }
    }

    private async Task AcceptLoopAsync(TcpListener listener, CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            TcpClient client;
            try
            {
                client = await listener.AcceptTcpClientAsync(ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException) { break; }
            catch (SocketException) { break; }
            catch (ObjectDisposedException) { break; }
            catch (InvalidOperationException) { break; }

            _ = Task.Run(() => HandleClientSafeAsync(client, ct), CancellationToken.None);
        }
    }

    private async Task HandleClientSafeAsync(TcpClient client, CancellationToken ct)
    {
        using (client)
        {
            client.NoDelay = true;
            using NetworkStream stream = client.GetStream();
            try
            {
                RawHttpRequest? req = await ReadHttpRequestAsync(stream, _options.MaxRequestBodyBytes, ct).ConfigureAwait(false);
                if (req is null) return;
                await RouteRequestAsync(req, stream, ct).ConfigureAwait(false);
            }
            catch (RequestTooLargeException ex)
            {
                await SafeWriteErrorAsync(stream, 413, ex.Message, ct).ConfigureAwait(false);
            }
            catch (BadHttpRequestException ex)
            {
                await SafeWriteErrorAsync(stream, 400, ex.Message, ct).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is ArgumentException or JsonException or FileNotFoundException or DirectoryNotFoundException or InvalidDataException or InvalidOperationException)
            {
                await SafeWriteErrorAsync(stream, 400, ex.Message, ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException) { }
            catch (IOException) { }
            catch (SocketException) { }
            catch (Exception ex)
            {
                await SafeWriteErrorAsync(stream, 500, ex.Message, ct).ConfigureAwait(false);
            }
        }
    }

    private async Task RouteRequestAsync(RawHttpRequest req, Stream stream, CancellationToken ct)
    {
        string method = req.Method;
        string path = req.Path;

        // Public embedded dark Web UI & icons (shell only — API calls still enforce Bearer auth when configured)
        if (method == "GET" && path is "/" or "/index.html")
        {
            await WriteWebUiHtmlAsync(stream, ct).ConfigureAwait(false);
            return;
        }
        if (method == "GET" && path == "/favicon.svg" && EmbeddedFaviconSvgBytes.Value.Length > 0)
        {
            await WriteRawResponseAsync(stream, 200, "image/svg+xml; charset=utf-8", EmbeddedFaviconSvgBytes.Value, null, ct).ConfigureAwait(false);
            return;
        }
        if (method == "GET" && path == "/favicon.ico" && EmbeddedFaviconIcoBytes.Value.Length > 0)
        {
            await WriteRawResponseAsync(stream, 200, "image/x-icon", EmbeddedFaviconIcoBytes.Value, null, ct).ConfigureAwait(false);
            return;
        }

        // Public AGPLv3 Section 13 + health discovery endpoints
        if (method == "GET" && path == "/api/health")
        {
            await WriteJsonAsync(stream, 200, BuildHealthPayload(), ct).ConfigureAwait(false);
            return;
        }
        if (method == "GET" && path == "/api/license")
        {
            await WriteJsonAsync(stream, 200, BuildLicensePayload(), ct).ConfigureAwait(false);
            return;
        }

        if (!IsAuthorized(req))
        {
            var extra = new Dictionary<string, string> { ["WWW-Authenticate"] = "Bearer realm=\"LoRA Forge API\"" };
            await WriteErrorAsync(stream, 401, "Unauthorized. Provide a valid 'Authorization: Bearer <api_key>' header.", ct, extra).ConfigureAwait(false);
            return;
        }

        // Authenticated server & network storage browser (local drives, Windows mapped/SMB UNC shares, Linux NFS/CIFS mounts)
        if (method == "GET" && path == "/api/fs/roots")
        {
            var roots = StorageBrowser.ListRoots();
            await WriteJsonAsync(stream, 200, new
            {
                os = RuntimeInformation.OSDescription,
                is_windows = OperatingSystem.IsWindows(),
                roots
            }, ct).ConfigureAwait(false);
            return;
        }
        if (method == "POST" && path == "/api/fs/browse")
        {
            using var doc = ParseJsonBody(req.Body);
            string browsePath = RequireStr(doc.RootElement, "path");
            string mode = GetStr(doc.RootElement, "mode", "all");
            int maxEntries = GetInt(doc.RootElement, "max_entries", 500);
            var listing = StorageBrowser.Browse(browsePath, mode, maxEntries);
            await WriteJsonAsync(stream, 200, listing, ct).ConfigureAwait(false);
            return;
        }

        // Job management & live SSE endpoints
        if (method == "GET" && path == "/api/jobs")
        {
            var list = _jobs.Values
                .OrderByDescending(j => j.CreatedAtUtc)
                .Select(j => j.ToSnapshot(includeLogs: false))
                .ToList();
            await WriteJsonAsync(stream, 200, new { jobs = list }, ct).ConfigureAwait(false);
            return;
        }

        if (path.StartsWith("/api/jobs/", StringComparison.Ordinal))
        {
            string tail = path["/api/jobs/".Length..];
            if (method == "POST" && tail is "prep" or "wd14" or "caption" or "train-cpu" or "video-caption" or "video-prep")
            {
                using var doc = ParseJsonBody(req.Body);
                var job = tail switch
                {
                    "prep" => StartPrepJob(doc.RootElement),
                    "wd14" => StartWd14Job(doc.RootElement),
                    "caption" => StartCaptionJob(doc.RootElement),
                    "train-cpu" => StartTrainCpuJob(doc.RootElement),
                    "video-caption" => StartVideoCaptionJob(doc.RootElement),
                    "video-prep" => StartVideoPrepJob(doc.RootElement),
                    _ => throw new InvalidOperationException("Unknown job type.")
                };
                await WriteJsonAsync(stream, 202, new
                {
                    job_id = job.Id,
                    kind = job.Kind,
                    status = job.Status,
                    status_url = $"/api/jobs/{job.Id}",
                    events_url = $"/api/jobs/{job.Id}/events",
                    sample_url = $"/api/jobs/{job.Id}/sample",
                    stop_url = $"/api/jobs/{job.Id}/stop"
                }, ct).ConfigureAwait(false);
                return;
            }

            string[] segs = tail.Split('/', StringSplitOptions.RemoveEmptyEntries);
            if (segs.Length == 1 && method == "GET")
            {
                if (!_jobs.TryGetValue(segs[0], out var job))
                {
                    await WriteErrorAsync(stream, 404, $"Job not found: {segs[0]}", ct).ConfigureAwait(false);
                    return;
                }
                await WriteJsonAsync(stream, 200, job.ToSnapshot(includeLogs: true), ct).ConfigureAwait(false);
                return;
            }

            if (segs.Length == 2 && segs[1] == "events" && method == "GET")
            {
                if (!_jobs.TryGetValue(segs[0], out var job))
                {
                    await WriteErrorAsync(stream, 404, $"Job not found: {segs[0]}", ct).ConfigureAwait(false);
                    return;
                }
                await StreamJobEventsAsync(stream, job, ct).ConfigureAwait(false);
                return;
            }

            if (segs.Length == 2 && segs[1] == "sample" && method == "GET")
            {
                if (!_jobs.TryGetValue(segs[0], out var job))
                {
                    await WriteErrorAsync(stream, 404, $"Job not found: {segs[0]}", ct).ConfigureAwait(false);
                    return;
                }
                string? samplePath = job.GetVerifiedSamplePath();
                if (string.IsNullOrEmpty(samplePath) || !File.Exists(samplePath))
                {
                    await WriteErrorAsync(stream, 404, "No checkpoint sample image generated for this job yet.", ct).ConfigureAwait(false);
                    return;
                }
                byte[] pngBytes = await File.ReadAllBytesAsync(samplePath, ct).ConfigureAwait(false);
                await WriteRawResponseAsync(stream, 200, "image/png", pngBytes, null, ct).ConfigureAwait(false);
                return;
            }

            if (segs.Length == 2 && segs[1] == "stop" && method == "POST")
            {
                if (!_jobs.TryGetValue(segs[0], out var job))
                {
                    await WriteErrorAsync(stream, 404, $"Job not found: {segs[0]}", ct).ConfigureAwait(false);
                    return;
                }
                job.RequestStop();
                await WriteJsonAsync(stream, 202, new
                {
                    job_id = job.Id,
                    status = job.Status,
                    message = "Graceful stop signaled."
                }, ct).ConfigureAwait(false);
                return;
            }
        }

        // Synchronous core endpoints
        if (method == "POST")
        {
            switch (path)
            {
                case "/api/scan":
                {
                    using var doc = ParseJsonBody(req.Body);
                    var payload = HandleScan(doc.RootElement, ct);
                    await WriteJsonAsync(stream, 200, payload, ct).ConfigureAwait(false);
                    return;
                }
                case "/api/video/scan":
                {
                    using var doc = ParseJsonBody(req.Body);
                    var payload = await HandleVideoScanAsync(doc.RootElement, ct).ConfigureAwait(false);
                    await WriteJsonAsync(stream, 200, payload, ct).ConfigureAwait(false);
                    return;
                }
                case "/api/tags/analyze":
                {
                    using var doc = ParseJsonBody(req.Body);
                    var payload = HandleTagsAnalyze(doc.RootElement);
                    await WriteJsonAsync(stream, 200, payload, ct).ConfigureAwait(false);
                    return;
                }
                case "/api/tags/apply":
                {
                    using var doc = ParseJsonBody(req.Body);
                    var payload = HandleTagsApply(doc.RootElement);
                    await WriteJsonAsync(stream, 200, payload, ct).ConfigureAwait(false);
                    return;
                }
                case "/api/emit":
                {
                    using var doc = ParseJsonBody(req.Body);
                    var payload = HandleEmit(doc.RootElement);
                    await WriteJsonAsync(stream, 200, payload, ct).ConfigureAwait(false);
                    return;
                }
                case "/api/inspect":
                {
                    using var doc = ParseJsonBody(req.Body);
                    var payload = HandleInspect(doc.RootElement);
                    await WriteJsonAsync(stream, 200, payload, ct).ConfigureAwait(false);
                    return;
                }
                case "/api/convert":
                {
                    using var doc = ParseJsonBody(req.Body);
                    var payload = HandleConvert(doc.RootElement);
                    await WriteJsonAsync(stream, 200, payload, ct).ConfigureAwait(false);
                    return;
                }
                case "/api/haven/check":
                {
                    using var doc = ParseJsonBody(req.Body);
                    string url = GetStr(doc.RootElement, "url", "http://127.0.0.1:1234");
                    var snap = await HavenBridgeClient.ProbeTelemetryAsync(url, ct).ConfigureAwait(false);
                    await WriteJsonAsync(stream, 200, snap, ct).ConfigureAwait(false);
                    return;
                }
                case "/api/haven/render":
                {
                    using var doc = ParseJsonBody(req.Body);
                    string url = GetStr(doc.RootElement, "url", "http://127.0.0.1:1234");
                    string prompt = GetStr(doc.RootElement, "prompt", "cinematic portrait, high detail");
                    string lora = RequireStr(doc.RootElement, "lora");
                    double weight = GetDouble(doc.RootElement, "weight", 0.8);
                    int width = Math.Clamp(GetInt(doc.RootElement, "width", 512), 256, 2048);
                    int height = Math.Clamp(GetInt(doc.RootElement, "height", 512), 256, 2048);
                    byte[] png = await HavenBridgeClient.SmokeTestRenderAsync(url, prompt, lora, weight, width, height, ct).ConfigureAwait(false);
                    await WriteJsonAsync(stream, 200, new
                    {
                        content_type = "image/png",
                        bytes = png.Length,
                        image_base64 = Convert.ToBase64String(png)
                    }, ct).ConfigureAwait(false);
                    return;
                }
            }
        }

        await WriteErrorAsync(stream, 404, $"Unknown route: {method} {path}", ct).ConfigureAwait(false);
    }

    private bool IsAuthorized(RawHttpRequest req)
    {
        if (_apiKeyBytes is null) return true;
        if (!req.Headers.TryGetValue("Authorization", out string? auth) || string.IsNullOrWhiteSpace(auth)) return false;
        const string prefix = "Bearer ";
        if (!auth.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) return false;
        byte[] supplied = Encoding.UTF8.GetBytes(auth[prefix.Length..].Trim());
        return supplied.Length == _apiKeyBytes.Length
            && CryptographicOperations.FixedTimeEquals(supplied, _apiKeyBytes);
    }

    private object BuildHealthPayload()
    {
        string ver = typeof(LoraForgeApiServer).Assembly.GetName().Version?.ToString(3) ?? "0.4.4";
        int active = _jobs.Values.Count(j => j.Status is "queued" or "running" or "stopping");
        return new
        {
            status = "ok",
            service = "LoRA Forge API",
            version = ver,
            web_ui = true,
            bind_host = _bindHostLabel,
            bind_port = BoundPort,
            reachable_urls = GetReachableUrls(),
            os = RuntimeInformation.OSDescription,
            uptime_seconds = Math.Round((DateTimeOffset.UtcNow - _startedAtUtc).TotalSeconds, 1),
            cpu_logical_cores = Environment.ProcessorCount,
            auth_enabled = _apiKeyBytes is not null,
            auth_required = _apiKeyBytes is not null,
            active_jobs = active,
            total_jobs = _jobs.Count,
            copyright = "Copyright (C) 2026 Daniel Elliott / Barrer Software",
            license = "AGPL-3.0-only OR LicenseRef-LoraForge-Commercial",
            source_url = "https://github.com/ssfdre38/lora-forge"
        };
    }

    private static byte[] LoadEmbeddedResource(string logicalName)
    {
        Assembly asm = typeof(LoraForgeApiServer).Assembly;
        using Stream? stream = asm.GetManifestResourceStream(logicalName);
        if (stream is null) return Array.Empty<byte>();
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        return ms.ToArray();
    }

    private static byte[] LoadEmbeddedWebUi()
    {
        byte[] bytes = LoadEmbeddedResource("LoraForge.Core.WebUi.index.html");
        if (bytes.Length == 0)
        {
            return Encoding.UTF8.GetBytes("<!doctype html><html><body><h1>LoRA Forge API</h1><p>Embedded Web UI resource not found. Use /api/health.</p></body></html>");
        }
        return bytes;
    }

    private static Task WriteWebUiHtmlAsync(Stream stream, CancellationToken ct)
    {
        var extra = new Dictionary<string, string>
        {
            ["X-Frame-Options"] = "DENY",
            ["Referrer-Policy"] = "no-referrer",
            ["Content-Security-Policy"] =
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'"
        };
        return WriteRawResponseAsync(stream, 200, "text/html; charset=utf-8", EmbeddedWebUiBytes.Value, extra, ct);
    }

    private static object BuildLicensePayload() => new
    {
        product = "LoRA Forge (lora-forge)",
        copyright = "Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.",
        spdx = "AGPL-3.0-only OR LicenseRef-LoraForge-Commercial",
        source_url = "https://github.com/ssfdre38/lora-forge",
        licenses = new[]
        {
            "GNU Affero General Public License v3.0 (AGPLv3 — includes Section 13 network-interaction Corresponding Source disclosure)",
            "LoRA Forge Commercial License (COMMERCIAL_LICENSE.md)",
            "LoRA Forge Resell, Marketplace & OEM Commercial License (RESELL_COMMERCIAL_LICENSE.md)"
        },
        user_outputs = "Datasets, generated captions, and trained LoRA .safetensors weights belong 100% to the user with zero copyleft encumbrance.",
        commercial_contact = "ssfdre38@gmail.com"
    };

    private static object HandleScan(JsonElement root, CancellationToken ct)
    {
        string dir = RequireStr(root, "directory");
        int res = GetInt(root, "resolution", 512);
        var opts = new DatasetScanOptions
        {
            TargetResolution = res,
            MinShortSide = GetInt(root, "min_short_side", res >= 1024 ? 640 : 384),
            MaxAspectRatio = GetDouble(root, "max_aspect_ratio", 2.20),
            ComputeContentHashes = GetBool(root, "compute_hashes", true),
            ComputePerceptualHashes = GetBool(root, "near_dupes", false),
            MaxNearDuplicateDistance = GetInt(root, "hamming", 6),
            UsePersistentIndex = GetBool(root, "use_index", true)
        };
        var report = DatasetScanner.Scan(dir, opts, ct: ct);
        return new
        {
            report.RootDirectory,
            report.ScannedAtUtc,
            report.TotalFiles,
            report.StaticImageCount,
            report.CuratedCleanCount,
            report.AnimatedOrVideoCount,
            report.CorruptCount,
            report.DuplicateCount,
            report.NearDuplicateCount,
            report.LowResCount,
            report.ExtremeAspectCount,
            report.ImagesWithCaptions,
            report.TotalBytes,
            report.CleanBytes,
            report.IndexCacheHits,
            report.IndexCacheMisses,
            report.ExtensionCounts,
            report.BucketCounts,
            report.SubfolderCleanCounts
        };
    }

    private static async Task<object> HandleVideoScanAsync(JsonElement root, CancellationToken ct)
    {
        string dir = RequireStr(root, "directory");
        var report = await VideoDatasetEngine.ScanAsync(dir, new VideoScanOptions
        {
            MinShortSide = GetInt(root, "min_short_side", 320),
            MinDurationSeconds = GetDouble(root, "min_seconds", 0.8),
            MaxDurationSeconds = GetDouble(root, "max_seconds", 60.0),
            UseFfprobe = GetBool(root, "use_ffprobe", true),
            ComputeContentHashes = GetBool(root, "compute_hashes", true)
        }, ct: ct).ConfigureAwait(false);
        return new
        {
            report.RootDirectory,
            report.UsedFfprobe,
            report.TotalClips,
            report.CleanClipCount,
            report.CorruptCount,
            report.DuplicateCount,
            report.LowResCount,
            report.TooShortCount,
            report.TooLongCount,
            report.ClipsWithCaptions,
            report.TotalDurationSeconds,
            report.ExtensionCounts
        };
    }

    private static object HandleTagsAnalyze(JsonElement root)
    {
        string dir = RequireStr(root, "directory");
        int top = Math.Clamp(GetInt(root, "top", 40), 1, 500);
        var report = CaptionCurator.Analyze(dir, top);
        double avgTags = report.CaptionFileCount > 0
            ? Math.Round((double)report.TotalTagOccurrences / report.CaptionFileCount, 2)
            : 0.0;
        return new
        {
            report.RootDirectory,
            report.CaptionFileCount,
            report.EmptyCaptionCount,
            report.TotalTagOccurrences,
            report.UniqueTagCount,
            average_tags_per_caption = avgTags,
            report.DetectedNoiseTags,
            top_tags = report.TopTags
        };
    }

    private static object HandleTagsApply(JsonElement root)
    {
        string dir = RequireStr(root, "directory");
        var removeList = GetStrArray(root, "remove_tags").ToList();
        if (GetBool(root, "strip_noise", false))
        {
            removeList.AddRange(CaptionCurator.DefaultNoiseTags);
        }
        var replaceMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (root.TryGetProperty("replace_tags", out var repEl) && repEl.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in repEl.EnumerateObject())
            {
                if (p.Value.ValueKind == JsonValueKind.String)
                {
                    replaceMap[p.Name] = p.Value.GetString() ?? string.Empty;
                }
            }
        }

        return CaptionCurator.ApplyMutations(new TagMutationOptions
        {
            RootDirectory = dir,
            EnsureTriggerPrefix = GetStr(root, "prepend_trigger", ""),
            StripTags = removeList,
            ReplaceTags = replaceMap,
            DeduplicateTags = GetBool(root, "deduplicate", true),
            ReplaceUnderscoresWithSpaces = GetBool(root, "spaces", false),
            SyncMetadataJsonl = GetBool(root, "sync_jsonl", true),
            DryRun = GetBool(root, "dry_run", false)
        });
    }

    private static object HandleEmit(JsonElement root)
    {
        var profile = ParseTrainingProfile(root);
        var plan = TrainingConfigEmitter.BuildPlan(profile);
        string outDir = GetStr(root, "output_dir", "");
        if (!string.IsNullOrWhiteSpace(outDir))
        {
            TrainingConfigEmitter.WritePlanToDirectory(plan, outDir);
        }
        bool includeContents = GetBool(root, "include_contents", string.IsNullOrWhiteSpace(outDir));
        return new
        {
            plan.EffectiveBatchSize,
            plan.StepsPerEpoch,
            plan.TotalSteps,
            plan.EstimatedVramGb,
            written_to = string.IsNullOrWhiteSpace(outDir) ? null : Path.GetFullPath(outDir),
            file_names = plan.EmittedFiles.Keys.ToList(),
            emitted_files = includeContents ? plan.EmittedFiles : null
        };
    }

    private static object HandleInspect(JsonElement root)
    {
        string file = RequireStr(root, "path");
        var info = SafeTensorsInspector.Inspect(file);
        string? writtenSidecar = null;
        if (GetBool(root, "write_sidecar", false))
        {
            writtenSidecar = SafeTensorsInspector.WriteHavenSidecar(
                info,
                GetStr(root, "trigger", ""),
                GetStr(root, "base_model", ""));
        }
        return new { inspection = info, written_sidecar = writtenSidecar };
    }

    private static object HandleConvert(JsonElement root)
    {
        string input = RequireStr(root, "input_path");
        string output = RequireStr(root, "output_path");
        double alpha = GetDouble(root, "alpha", -1);
        return SafeTensorsConverter.ConvertToHaven(new SafeTensorsConversionOptions
        {
            InputPath = input,
            OutputPath = output,
            TargetArchitecture = GetStr(root, "arch", ""),
            OverrideAlpha = alpha > 0 ? alpha : null,
            TriggerWord = GetStr(root, "trigger", ""),
            WriteHavenSidecar = GetBool(root, "write_sidecar", true)
        });
    }

    private JobRecord StartPrepJob(JsonElement root)
    {
        string src = RequireStr(root, "source_directory");
        string dst = RequireStr(root, "output_directory");
        int res = GetInt(root, "resolution", 512);
        string trigger = GetStr(root, "trigger", "concept_style");
        int repeats = GetInt(root, "repeats", 5);
        bool kohya = GetBool(root, "kohya_layout", true);
        bool hardlink = GetBool(root, "hardlink", true);
        bool nearDupes = GetBool(root, "near_dupes", false);
        bool dryRun = GetBool(root, "dry_run", false);

        return SpawnJob("prep", async (log, ct) =>
        {
            log($"[PREP] Scanning source dataset: {src}");
            var report = DatasetScanner.Scan(src, new DatasetScanOptions
            {
                TargetResolution = res,
                ComputeContentHashes = true,
                ComputePerceptualHashes = nearDupes,
                UsePersistentIndex = true
            }, ct: ct);
            log($"[PREP] Scan complete: {report.CuratedCleanCount:N0} clean candidates / {report.TotalFiles:N0} total files.");

            var prog = new Progress<int>(n => log($"[PREP] Staged {n:N0} images..."));
            var summary = await Task.Run(() => DatasetPrepEngine.Prepare(report, new DatasetPrepOptions
            {
                SourceDirectory = src,
                OutputDirectory = dst,
                TriggerWord = trigger,
                Repeats = repeats,
                UseKohyaFolderLayout = kohya,
                HardlinkWhenPossible = hardlink,
                DryRun = dryRun
            }, prog, ct), ct).ConfigureAwait(false);
            log($"[PREP] Done: {summary.ExportedImages:N0} exported -> {summary.OutputTrainDirectory}");
            return ($"Exported {summary.ExportedImages:N0} images", (object)summary);
        });
    }

    private JobRecord StartWd14Job(JsonElement root)
    {
        string dir = RequireStr(root, "directory");
        var opts = new AutoCaptionOptions
        {
            DatasetDirectory = dir,
            Engine = CaptionEngine.Wd14Onnx,
            Wd14ModelId = GetStr(root, "wd14_model", "swinv2"),
            Wd14Threshold = GetDouble(root, "threshold", 0.35),
            Wd14CharacterThreshold = GetDouble(root, "char_threshold", 0.75),
            Wd14IncludeRating = GetBool(root, "include_rating", false),
            TriggerWord = GetStr(root, "trigger", ""),
            OverwriteExisting = GetBool(root, "overwrite", false),
            MaxImages = GetInt(root, "max_images", 0),
            SkipDuplicates = !GetBool(root, "include_dupes", false),
            SkipNearDuplicates = GetBool(root, "skip_near_dupes", false),
            SyncMetadataJsonl = GetBool(root, "sync_jsonl", true)
        };

        return SpawnJob("wd14", async (log, ct) =>
        {
            var prog = new Progress<(int Done, int Total, string CurrentFile)>(p =>
                log($"[WD14] {p.Done}/{p.Total} {p.CurrentFile}"));
            var summary = await Wd14Tagger.TagDirectoryAsync(opts, prog, ct).ConfigureAwait(false);
            log($"[WD14] Done: {summary.CaptionedCount:N0} captioned, {summary.SkippedExistingCount:N0} skipped, {summary.FailedCount:N0} failed.");
            return ($"Captioned {summary.CaptionedCount:N0} images", (object)summary);
        });
    }

    private JobRecord StartCaptionJob(JsonElement root)
    {
        string dir = RequireStr(root, "directory");
        var opts = new AutoCaptionOptions
        {
            DatasetDirectory = dir,
            Engine = CaptionEngine.VisionLlm,
            EndpointUrl = GetStr(root, "endpoint", "http://127.0.0.1:11434"),
            ModelName = GetStr(root, "model", "auto"),
            ApiKey = GetStr(root, "api_key", ""),
            TriggerWord = GetStr(root, "trigger", ""),
            OverwriteExisting = GetBool(root, "overwrite", false),
            MaxImages = GetInt(root, "max_images", 0),
            SkipDuplicates = !GetBool(root, "include_dupes", false),
            SyncMetadataJsonl = GetBool(root, "sync_jsonl", true)
        };

        return SpawnJob("caption", async (log, ct) =>
        {
            var prog = new Progress<(int Completed, int Total, string CurrentFile)>(p =>
                log($"[CAPTION] {p.Completed}/{p.Total} {p.CurrentFile}"));
            var summary = await AutoCaptioner.CaptionDirectoryAsync(opts, prog, ct).ConfigureAwait(false);
            log($"[CAPTION] Done: {summary.CaptionedCount:N0} captioned, {summary.RefusedCount:N0} refused, {summary.FailedCount:N0} failed.");
            return ($"Captioned {summary.CaptionedCount:N0} images", (object)summary);
        });
    }

    private JobRecord StartTrainCpuJob(JsonElement root)
    {
        string workDir = RequireStr(root, "work_directory");
        string dataDir = RequireStr(root, "dataset_directory");
        var profile = ParseTrainingProfile(root, forceCpu: true);
        int maxSteps = GetInt(root, "max_steps", 0);
        int maxSamples = GetInt(root, "max_samples", 0);
        int threads = GetInt(root, "threads", 0);
        int defaultSaveEvery = TrainingConfigEmitter.IsVideoArchitecture(profile.Architecture) ? 50 : 250;
        int saveEvery = GetInt(root, "save_every_steps", defaultSaveEvery);
        string resume = GetStr(root, "resume", "auto");
        int cacheBatch = GetInt(root, "cache_batch", 0);
        bool includeDupes = GetBool(root, "include_dupes", false);
        bool bucketing = GetBool(root, "bucketing", false);
        double minSnr = GetDouble(root, "min_snr_gamma", 5.0);
        double noiseOffset = GetDouble(root, "noise_offset", 0.035);
        double capDrop = GetDouble(root, "caption_dropout", 0.10);
        string device = GetStr(root, "device", "auto");
        string samplePrompt = GetStr(root, "sample_prompt", "");
        int sampleSteps = GetInt(root, "sample_steps", 12);
        int sampleSeed = GetInt(root, "sample_seed", 42);

        return SpawnJob("train-cpu", async (log, ct) =>
        {
            var prog = new Progress<string>(line => log(line));
            var res = await LocalCpuTrainer.RunTrainingAsync(
                profile,
                workDir,
                dataDir,
                maxSteps: maxSteps,
                maxSamples: maxSamples,
                threads: threads,
                log: prog,
                ct: ct,
                saveEverySteps: saveEvery,
                resumeMode: resume,
                cacheBatchSize: cacheBatch,
                includeDuplicates: includeDupes,
                enableBucketing: bucketing,
                minSnrGamma: minSnr,
                noiseOffset: noiseOffset,
                captionDropout: capDrop,
                device: device,
                samplePrompt: samplePrompt,
                sampleSteps: sampleSteps,
                sampleSeed: sampleSeed).ConfigureAwait(false);

            string summary = res.StoppedGracefully
                ? $"Stopped gracefully ({res.LatestCheckpointSafeTensors ?? "cache preserved"})"
                : (res.ExitCode == 0 ? $"Completed ({res.LatestCheckpointSafeTensors ?? res.ExpectedOutputSafeTensors})" : $"Exited with code {res.ExitCode}");
            return (summary, (object)res);
        }, workDirectory: Path.GetFullPath(workDir));
    }

    private JobRecord StartVideoCaptionJob(JsonElement root)
    {
        string dir = RequireStr(root, "directory");
        var opts = new VideoCaptionOptions
        {
            DatasetDirectory = dir,
            Engine = GetStr(root, "engine", "wd14").Equals("vlm", StringComparison.OrdinalIgnoreCase)
                ? CaptionEngine.VisionLlm
                : CaptionEngine.Wd14Onnx,
            TriggerWord = GetStr(root, "trigger", "motion_style"),
            KeyframesPerClip = Math.Clamp(GetInt(root, "keyframes", 3), 1, 5),
            Wd14ModelId = Wd14Tagger.ResolveModelId(GetStr(root, "wd14_model", Wd14Tagger.DefaultModelId)),
            Wd14Threshold = Math.Clamp(GetDouble(root, "threshold", 0.35), 0.05, 0.99),
            EndpointUrl = GetStr(root, "endpoint", "http://127.0.0.1:11434"),
            ModelName = GetStr(root, "model", "auto"),
            ApiKey = GetStr(root, "api_key", ""),
            OverwriteExisting = GetBool(root, "overwrite", false),
            MaxClips = Math.Max(0, GetInt(root, "max_clips", 0))
        };

        return SpawnJob("video-caption", async (log, ct) =>
        {
            var prog = new Progress<(int Done, int Total, string File)>(p =>
                log(p.Total > 0 ? $"[VIDEO-CAPTION] {p.Done}/{p.Total} {p.File}" : $"[VIDEO-CAPTION] {p.File}"));
            var summary = await VideoDatasetEngine.CaptionVideosAsync(opts, prog, ct).ConfigureAwait(false);
            log($"[VIDEO-CAPTION] Done ({summary.ResolvedModelName}): {summary.CaptionedCount:N0} captioned, {summary.SkippedExistingCount:N0} existing, {summary.SkippedDuplicateCount:N0} dupes skipped, {summary.FailedCount:N0} failed.");
            return ($"Captioned {summary.CaptionedCount:N0} video clips", (object)summary);
        });
    }

    private JobRecord StartVideoPrepJob(JsonElement root)
    {
        string src = RequireStr(root, "source_directory");
        string dst = RequireStr(root, "output_directory");
        var opts = new VideoPrepOptions
        {
            SourceDirectory = src,
            OutputDirectory = dst,
            TriggerWord = GetStr(root, "trigger", "motion_style"),
            TargetWidth = Math.Clamp(GetInt(root, "width", 832), 128, 1920),
            TargetHeight = Math.Clamp(GetInt(root, "height", 480), 128, 1920),
            TargetFps = Math.Clamp(GetInt(root, "fps", 16), 8, 60),
            TargetFrameCount = Math.Clamp(GetInt(root, "frames", 49), 9, 257),
            TranscodeWithFfmpeg = GetBool(root, "transcode", true),
            StripAudio = GetBool(root, "strip_audio", true),
            DryRun = GetBool(root, "dry_run", false)
        };

        return SpawnJob("video-prep", async (log, ct) =>
        {
            log($"[VIDEO-PREP] Scanning clips in {src}...");
            var report = await VideoDatasetEngine.ScanAsync(src, new VideoScanOptions(), null, ct).ConfigureAwait(false);
            log($"[VIDEO-PREP] Audited {report.TotalClips:N0} clips ({report.CleanClipCount:N0} clean). Staging -> {dst}...");
            var prog = new Progress<(int Done, int Total, string File)>(p =>
                log($"[VIDEO-PREP] {p.Done}/{p.Total} {p.File}"));
            var summary = await VideoDatasetEngine.PrepareAsync(report, opts, prog, ct).ConfigureAwait(false);
            log($"[VIDEO-PREP] Complete: {summary.ExportedClips:N0} exported (transcoded {summary.TranscodedClips:N0}) | TOML: {summary.MusubiTomlPath}");
            return ($"Staged {summary.ExportedClips:N0} video clips", (object)summary);
        });
    }

    private JobRecord SpawnJob(
        string kind,
        Func<Action<string>, CancellationToken, Task<(string Summary, object Result)>> work,
        string? workDirectory = null)
    {
        string id = $"{kind}-{DateTimeOffset.UtcNow:yyyyMMddHHmmss}-{Guid.NewGuid().ToString("N")[..6]}";
        var job = new JobRecord(id, kind, _options.MaxRetainedLogsPerJob, _serverCts?.Token ?? CancellationToken.None, workDirectory);
        _jobs[id] = job;

        _ = Task.Run(async () =>
        {
            job.MarkRunning();
            try
            {
                var (summary, result) = await work(job.AppendLog, job.Token).ConfigureAwait(false);
                if (result is LocalCpuTrainingResult cpuRes)
                {
                    if (cpuRes.StoppedGracefully) job.MarkStopped(summary, result);
                    else if (cpuRes.ExitCode == 0) job.MarkCompleted(summary, result);
                    else job.MarkFailed($"Training exited with code {cpuRes.ExitCode}.", result);
                }
                else
                {
                    job.MarkCompleted(summary, result);
                }
            }
            catch (OperationCanceledException)
            {
                job.MarkStopped("Stopped by request.", null);
            }
            catch (Exception ex)
            {
                job.AppendLog($"[ERROR] {ex.Message}");
                job.MarkFailed(ex.Message, null);
            }
        }, CancellationToken.None);

        return job;
    }

    private static async Task StreamJobEventsAsync(Stream stream, JobRecord job, CancellationToken ct)
    {
        byte[] hdr = Encoding.ASCII.GetBytes(
            "HTTP/1.1 200 OK\r\n" +
            "Content-Type: text/event-stream; charset=utf-8\r\n" +
            "X-Content-Type-Options: nosniff\r\n" +
            "Cache-Control: no-store\r\n" +
            "Connection: close\r\n\r\n");
        await stream.WriteAsync(hdr, ct).ConfigureAwait(false);
        await stream.FlushAsync(ct).ConfigureAwait(false);

        var (backlog, sub, alreadyDone) = job.Subscribe();
        try
        {
            await using var writer = new StreamWriter(stream, Utf8NoBom, 4096, leaveOpen: true);
            foreach (string line in backlog)
            {
                await WriteSseEventAsync(writer, "log", new { line }).ConfigureAwait(false);
            }

            if (alreadyDone)
            {
                await WriteSseEventAsync(writer, "done", job.ToSnapshot(includeLogs: false)).ConfigureAwait(false);
                return;
            }

            await foreach (var ev in sub.Reader.ReadAllAsync(ct).ConfigureAwait(false))
            {
                await WriteSseEventAsync(writer, ev.EventType, ev.Payload).ConfigureAwait(false);
                if (ev.EventType == "done") break;
            }
        }
        finally
        {
            job.Unsubscribe(sub);
        }
    }

    private static async Task WriteSseEventAsync(StreamWriter writer, string eventType, object payload)
    {
        string json = JsonSerializer.Serialize(payload, JsonOpts).Replace("\r", "").Replace("\n", " ");
        await writer.WriteAsync($"event: {eventType}\ndata: {json}\n\n").ConfigureAwait(false);
        await writer.FlushAsync().ConfigureAwait(false);
    }

    private static TrainingProfile ParseTrainingProfile(JsonElement root, bool forceCpu = false)
    {
        BaseModelArch arch = GetStr(root, "arch", forceCpu ? "sd15" : "sdxl").ToLowerInvariant() switch
        {
            "sd15" => BaseModelArch.Sd15,
            "pony" or "ponyxl" => BaseModelArch.PonyXl,
            "flux" or "flux1" => BaseModelArch.Flux1,
            "wan21" or "wan2.1" or "wan" => BaseModelArch.Wan21,
            "wan22" or "wan2.2" => BaseModelArch.Wan22,
            "ltx" or "ltx2" or "ltx2.3" or "ltx2.5" => BaseModelArch.Ltx2,
            _ => BaseModelArch.Sdxl
        };

        ComputeTarget backend = forceCpu
            ? ComputeTarget.LocalCpu
            : GetStr(root, "backend", "cpu").ToLowerInvariant() switch
            {
                "cuda" or "gpu" => ComputeTarget.CudaSdScripts,
                "tpu" or "xla" => ComputeTarget.CloudTpuXla,
                _ => ComputeTarget.LocalCpu
            };

        var defaults = TrainingConfigEmitter.CreateDefaultProfile(
            arch,
            backend,
            GetStr(root, "name", "lora_api_v1"),
            GetStr(root, "trigger", "concept_style"));

        return defaults with
        {
            BaseModelId = GetStr(root, "base_model", defaults.BaseModelId),
            ImageCount = GetInt(root, "images", defaults.ImageCount),
            Epochs = GetInt(root, "epochs", forceCpu ? 1 : defaults.Epochs),
            Repeats = GetInt(root, "repeats", defaults.Repeats),
            BatchSize = GetInt(root, "batch_size", defaults.BatchSize),
            GradientAccumulation = GetInt(root, "grad_accum", defaults.GradientAccumulation),
            NetworkDim = GetInt(root, "rank", defaults.NetworkDim),
            NetworkAlpha = GetInt(root, "alpha", defaults.NetworkAlpha),
            Resolution = GetInt(root, "resolution", defaults.Resolution),
            VideoFps = GetInt(root, "fps", defaults.VideoFps),
            VideoFrameCount = GetInt(root, "frames", defaults.VideoFrameCount),
            UnetLearningRate = GetDouble(root, "lr", defaults.UnetLearningRate),
            TextEncoderLearningRate = GetDouble(root, "te_lr", defaults.TextEncoderLearningRate),
            GcpProjectId = GetStr(root, "gcp_project", defaults.GcpProjectId),
            GcpZone = GetStr(root, "gcp_zone", defaults.GcpZone),
            GcsBucketUri = GetStr(root, "gcs_bucket", defaults.GcsBucketUri),
            TpuAcceleratorType = GetStr(root, "tpu_type", defaults.TpuAcceleratorType),
            UseSpotTpu = GetBool(root, "spot", defaults.UseSpotTpu),
            EmitCloudAutoCaptioner = GetBool(root, "emit_autocap", defaults.EmitCloudAutoCaptioner),
            EmitHavenSidecar = GetBool(root, "emit_sidecar", defaults.EmitHavenSidecar)
        };
    }

    private static JsonDocument ParseJsonBody(byte[] body)
    {
        if (body.Length == 0) return JsonDocument.Parse("{}");
        return JsonDocument.Parse(body);
    }

    private static async Task<RawHttpRequest?> ReadHttpRequestAsync(Stream stream, int maxBodyBytes, CancellationToken ct)
    {
        using var headerCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        headerCts.CancelAfter(TimeSpan.FromSeconds(15));

        byte[] scratch = new byte[4096];
        using var headerBuf = new MemoryStream();
        int headerEnd = -1;

        while (headerEnd < 0)
        {
            int n = await stream.ReadAsync(scratch, headerCts.Token).ConfigureAwait(false);
            if (n <= 0)
            {
                if (headerBuf.Length == 0) return null;
                throw new BadHttpRequestException("Connection closed before HTTP headers completed.");
            }
            if (headerBuf.Length + n > MaxHeaderBytes)
            {
                throw new BadHttpRequestException("HTTP request headers exceed maximum allowed size.");
            }
            headerBuf.Write(scratch, 0, n);
            headerEnd = FindHeaderTerminator(headerBuf.GetBuffer(), (int)headerBuf.Length);
        }

        byte[] all = headerBuf.GetBuffer();
        int totalRead = (int)headerBuf.Length;
        string headerText = Encoding.ASCII.GetString(all, 0, headerEnd);
        string[] lines = headerText.Split("\r\n", StringSplitOptions.None);
        if (lines.Length == 0 || string.IsNullOrWhiteSpace(lines[0]))
        {
            throw new BadHttpRequestException("Malformed HTTP request line.");
        }

        string[] reqParts = lines[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (reqParts.Length < 2)
        {
            throw new BadHttpRequestException("Malformed HTTP request line.");
        }

        string method = reqParts[0].ToUpperInvariant();
        string rawTarget = reqParts[1];
        int qIdx = rawTarget.IndexOf('?');
        string rawPath = qIdx >= 0 ? rawTarget[..qIdx] : rawTarget;
        string decodedPath;
        try { decodedPath = Uri.UnescapeDataString(rawPath); }
        catch { decodedPath = rawPath; }
        string path = decodedPath.TrimEnd('/');
        if (path.Length == 0) path = "/";

        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (int i = 1; i < lines.Length; i++)
        {
            int colon = lines[i].IndexOf(':');
            if (colon <= 0) continue;
            string name = lines[i][..colon].Trim();
            string val = lines[i][(colon + 1)..].Trim();
            headers[name] = val;
        }

        if (headers.TryGetValue("Expect", out string? expect) &&
            expect.Contains("100-continue", StringComparison.OrdinalIgnoreCase))
        {
            byte[] cont = Encoding.ASCII.GetBytes("HTTP/1.1 100 Continue\r\n\r\n");
            await stream.WriteAsync(cont, ct).ConfigureAwait(false);
            await stream.FlushAsync(ct).ConfigureAwait(false);
        }

        int bodyOffset = headerEnd + 4;
        int leftoverLen = totalRead - bodyOffset;
        byte[] leftover = leftoverLen > 0 ? all[bodyOffset..totalRead] : Array.Empty<byte>();

        byte[] body;
        if (headers.TryGetValue("Transfer-Encoding", out string? te) &&
            te.Contains("chunked", StringComparison.OrdinalIgnoreCase))
        {
            body = await ReadChunkedBodyAsync(stream, leftover, maxBodyBytes, ct).ConfigureAwait(false);
        }
        else if (headers.TryGetValue("Content-Length", out string? clStr) &&
                 long.TryParse(clStr, NumberStyles.Integer, CultureInfo.InvariantCulture, out long contentLength))
        {
            if (contentLength < 0) throw new BadHttpRequestException("Invalid negative Content-Length.");
            if (contentLength > maxBodyBytes)
            {
                throw new RequestTooLargeException($"Request body exceeds maximum allowed size ({maxBodyBytes} bytes).");
            }
            body = await ReadFixedBodyAsync(stream, leftover, (int)contentLength, ct).ConfigureAwait(false);
        }
        else
        {
            body = Array.Empty<byte>();
        }

        return new RawHttpRequest(method, path, headers, body);
    }

    private static int FindHeaderTerminator(byte[] buf, int len)
    {
        for (int i = 0; i <= len - 4; i++)
        {
            if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n')
            {
                return i;
            }
        }
        return -1;
    }

    private static async Task<byte[]> ReadFixedBodyAsync(Stream stream, byte[] leftover, int length, CancellationToken ct)
    {
        if (length == 0) return Array.Empty<byte>();
        byte[] result = new byte[length];
        int copied = Math.Min(leftover.Length, length);
        if (copied > 0) Buffer.BlockCopy(leftover, 0, result, 0, copied);
        int offset = copied;
        while (offset < length)
        {
            int n = await stream.ReadAsync(result.AsMemory(offset, length - offset), ct).ConfigureAwait(false);
            if (n <= 0) throw new BadHttpRequestException("Unexpected EOF while reading HTTP request body.");
            offset += n;
        }
        return result;
    }

    private static async Task<byte[]> ReadChunkedBodyAsync(Stream stream, byte[] leftover, int maxBodyBytes, CancellationToken ct)
    {
        using var bodyOut = new MemoryStream();
        var pending = new Queue<byte>(leftover);
        byte[] buf = new byte[4096];

        async Task<byte?> ReadByteAsync()
        {
            if (pending.Count == 0)
            {
                int n = await stream.ReadAsync(buf, ct).ConfigureAwait(false);
                if (n <= 0) return null;
                for (int i = 0; i < n; i++) pending.Enqueue(buf[i]);
            }
            return pending.Dequeue();
        }

        async Task<string> ReadLineAsync()
        {
            var sb = new StringBuilder();
            while (true)
            {
                byte? b = await ReadByteAsync().ConfigureAwait(false);
                if (b is null) throw new BadHttpRequestException("Unexpected EOF in chunked request body.");
                if (b == (byte)'\n') break;
                if (b != (byte)'\r') sb.Append((char)b.Value);
                if (sb.Length > 1024) throw new BadHttpRequestException("Chunk header line too long.");
            }
            return sb.ToString();
        }

        while (true)
        {
            string sizeLine = await ReadLineAsync().ConfigureAwait(false);
            int semi = sizeLine.IndexOf(';');
            if (semi >= 0) sizeLine = sizeLine[..semi];
            if (!int.TryParse(sizeLine.Trim(), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out int chunkSize) || chunkSize < 0)
            {
                throw new BadHttpRequestException("Invalid chunk size in Transfer-Encoding: chunked request.");
            }
            if (chunkSize == 0) break;
            if (bodyOut.Length + chunkSize > maxBodyBytes)
            {
                throw new RequestTooLargeException($"Request body exceeds maximum allowed size ({maxBodyBytes} bytes).");
            }
            for (int i = 0; i < chunkSize; i++)
            {
                byte? b = await ReadByteAsync().ConfigureAwait(false);
                if (b is null) throw new BadHttpRequestException("Unexpected EOF in chunk payload.");
                bodyOut.WriteByte(b.Value);
            }
            _ = await ReadLineAsync().ConfigureAwait(false); // trailing CRLF
        }
        return bodyOut.ToArray();
    }

    private static async Task WriteRawResponseAsync(
        Stream stream,
        int statusCode,
        string contentType,
        byte[] body,
        IDictionary<string, string>? extraHeaders,
        CancellationToken ct)
    {
        var sb = new StringBuilder(256);
        sb.Append("HTTP/1.1 ").Append(statusCode).Append(' ').Append(ReasonPhrase(statusCode)).Append("\r\n");
        sb.Append("Content-Type: ").Append(contentType).Append("\r\n");
        sb.Append("Content-Length: ").Append(body.Length).Append("\r\n");
        sb.Append("X-Content-Type-Options: nosniff\r\n");
        sb.Append("Cache-Control: no-store\r\n");
        sb.Append("Connection: close\r\n");
        if (extraHeaders is not null)
        {
            foreach (var kv in extraHeaders)
            {
                sb.Append(kv.Key).Append(": ").Append(kv.Value).Append("\r\n");
            }
        }
        sb.Append("\r\n");
        byte[] headerBytes = Encoding.ASCII.GetBytes(sb.ToString());
        await stream.WriteAsync(headerBytes, ct).ConfigureAwait(false);
        if (body.Length > 0)
        {
            await stream.WriteAsync(body, ct).ConfigureAwait(false);
        }
        await stream.FlushAsync(ct).ConfigureAwait(false);
    }

    private static string ReasonPhrase(int code) => code switch
    {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "Status"
    };

    private static Task WriteJsonAsync(
        Stream stream,
        int statusCode,
        object payload,
        CancellationToken ct,
        IDictionary<string, string>? extraHeaders = null)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(payload, JsonOpts) + "\n");
        return WriteRawResponseAsync(stream, statusCode, "application/json; charset=utf-8", bytes, extraHeaders, ct);
    }

    private static Task WriteErrorAsync(
        Stream stream,
        int statusCode,
        string message,
        CancellationToken ct,
        IDictionary<string, string>? extraHeaders = null) =>
        WriteJsonAsync(stream, statusCode, new { error = message, status = statusCode }, ct, extraHeaders);

    private static async Task SafeWriteErrorAsync(Stream stream, int statusCode, string message, CancellationToken ct)
    {
        try { await WriteErrorAsync(stream, statusCode, message, ct).ConfigureAwait(false); }
        catch { }
    }

    private static string RequireStr(JsonElement root, string prop)
    {
        string val = GetStr(root, prop, "");
        if (string.IsNullOrWhiteSpace(val)) throw new ArgumentException($"Missing required string field '{prop}'.");
        return val;
    }

    private static string GetStr(JsonElement root, string prop, string fallback)
    {
        if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty(prop, out var el) && el.ValueKind == JsonValueKind.String)
        {
            string? s = el.GetString();
            if (!string.IsNullOrWhiteSpace(s)) return s;
        }
        return fallback;
    }

    private static IEnumerable<string> GetStrArray(JsonElement root, string prop)
    {
        if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty(prop, out var el) && el.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in el.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.String && item.GetString() is string s && !string.IsNullOrWhiteSpace(s))
                {
                    yield return s;
                }
            }
        }
    }

    private static int GetInt(JsonElement root, string prop, int fallback)
    {
        if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty(prop, out var el))
        {
            if (el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out int v)) return v;
            if (el.ValueKind == JsonValueKind.String && int.TryParse(el.GetString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int vs)) return vs;
        }
        return fallback;
    }

    private static double GetDouble(JsonElement root, string prop, double fallback)
    {
        if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty(prop, out var el))
        {
            if (el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out double v)) return v;
            if (el.ValueKind == JsonValueKind.String && double.TryParse(el.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double vs)) return vs;
        }
        return fallback;
    }

    private static bool GetBool(JsonElement root, string prop, bool fallback)
    {
        if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty(prop, out var el))
        {
            if (el.ValueKind == JsonValueKind.True) return true;
            if (el.ValueKind == JsonValueKind.False) return false;
        }
        return fallback;
    }

    private sealed class RequestTooLargeException(string message) : Exception(message);
    private sealed class BadHttpRequestException(string message) : Exception(message);
    private sealed record RawHttpRequest(string Method, string Path, Dictionary<string, string> Headers, byte[] Body);

    private sealed record SseEvent(string EventType, object Payload);

    private sealed class JobRecord
    {
        private readonly object _gate = new();
        private readonly Queue<string> _logs = new();
        private readonly HashSet<Channel<SseEvent>> _subscribers = new();
        private readonly int _maxLogs;
        private readonly CancellationTokenSource _cts;
        private readonly string? _workDirectory;
        private string? _latestSamplePath;
        private int _totalLogLines;

        public string Id { get; }
        public string Kind { get; }
        public string Status { get; private set; } = "queued";
        public DateTimeOffset CreatedAtUtc { get; } = DateTimeOffset.UtcNow;
        public DateTimeOffset? StartedAtUtc { get; private set; }
        public DateTimeOffset? FinishedAtUtc { get; private set; }
        public string? Summary { get; private set; }
        public string? Error { get; private set; }
        public object? Result { get; private set; }
        public CancellationToken Token => _cts.Token;

        public JobRecord(string id, string kind, int maxLogs, CancellationToken serverCt, string? workDirectory = null)
        {
            Id = id;
            Kind = kind;
            _maxLogs = Math.Max(50, maxLogs);
            _cts = CancellationTokenSource.CreateLinkedTokenSource(serverCt);
            _workDirectory = string.IsNullOrWhiteSpace(workDirectory) ? null : Path.GetFullPath(workDirectory);
        }

        public string? GetVerifiedSamplePath()
        {
            lock (_gate)
            {
                return _latestSamplePath;
            }
        }

        public void MarkRunning()
        {
            lock (_gate)
            {
                Status = "running";
                StartedAtUtc = DateTimeOffset.UtcNow;
            }
        }

        public void RequestStop()
        {
            lock (_gate)
            {
                if (Status is "queued" or "running")
                {
                    Status = "stopping";
                }
            }
            try { _cts.Cancel(); } catch { }
        }

        public void AppendLog(string line)
        {
            if (string.IsNullOrWhiteSpace(line)) return;
            string? resolvedSample = TryResolveSafeSamplePath(line);
            lock (_gate)
            {
                _totalLogLines++;
                if (_logs.Count >= _maxLogs) _logs.Dequeue();
                _logs.Enqueue(line);
                var ev = new SseEvent("log", new { line });
                foreach (var sub in _subscribers)
                {
                    sub.Writer.TryWrite(ev);
                }

                if (resolvedSample is not null)
                {
                    _latestSamplePath = resolvedSample;
                    var sampleEv = new SseEvent("sample", new
                    {
                        sample_url = $"/api/jobs/{Id}/sample",
                        file = Path.GetFileName(resolvedSample)
                    });
                    foreach (var sub in _subscribers)
                    {
                        sub.Writer.TryWrite(sampleEv);
                    }
                }
            }
        }

        private string? TryResolveSafeSamplePath(string line)
        {
            if (string.IsNullOrEmpty(_workDirectory)) return null;
            var m = SamplePreviewRx.Match(line);
            if (!m.Success) return null;
            try
            {
                string raw = m.Groups[1].Value.Trim().Trim('"', '\'');
                string full = Path.IsPathRooted(raw) ? Path.GetFullPath(raw) : Path.GetFullPath(Path.Combine(_workDirectory, raw));
                string workPrefix = _workDirectory.EndsWith(Path.DirectorySeparatorChar)
                    ? _workDirectory
                    : _workDirectory + Path.DirectorySeparatorChar;
                StringComparison cmp = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
                if (!full.StartsWith(workPrefix, cmp) || !File.Exists(full)) return null;
                return full;
            }
            catch
            {
                return null;
            }
        }

        public void MarkCompleted(string summary, object? result) => Finish("completed", summary, null, result);
        public void MarkStopped(string summary, object? result) => Finish("stopped", summary, null, result);
        public void MarkFailed(string error, object? result) => Finish("failed", null, error, result);

        private void Finish(string terminalStatus, string? summary, string? error, object? result)
        {
            lock (_gate)
            {
                Status = terminalStatus;
                Summary = summary;
                Error = error;
                Result = result;
                FinishedAtUtc = DateTimeOffset.UtcNow;
                var done = new SseEvent("done", ToSnapshotLocked(includeLogs: false));
                foreach (var sub in _subscribers)
                {
                    sub.Writer.TryWrite(done);
                    sub.Writer.TryComplete();
                }
            }
        }

        public (List<string> Backlog, Channel<SseEvent> Sub, bool AlreadyDone) Subscribe()
        {
            var ch = Channel.CreateBounded<SseEvent>(new BoundedChannelOptions(512)
            {
                FullMode = BoundedChannelFullMode.DropOldest,
                SingleReader = true,
                SingleWriter = false
            });
            lock (_gate)
            {
                bool done = Status is "completed" or "stopped" or "failed";
                if (!done) _subscribers.Add(ch);
                return (_logs.ToList(), ch, done);
            }
        }

        public void Unsubscribe(Channel<SseEvent> ch)
        {
            lock (_gate)
            {
                _subscribers.Remove(ch);
            }
        }

        public ApiJobSnapshot ToSnapshot(bool includeLogs)
        {
            lock (_gate)
            {
                return ToSnapshotLocked(includeLogs);
            }
        }

        private ApiJobSnapshot ToSnapshotLocked(bool includeLogs)
        {
            DateTimeOffset end = FinishedAtUtc ?? DateTimeOffset.UtcNow;
            DateTimeOffset start = StartedAtUtc ?? CreatedAtUtc;
            return new ApiJobSnapshot
            {
                Id = Id,
                Kind = Kind,
                Status = Status,
                CreatedAtUtc = CreatedAtUtc,
                StartedAtUtc = StartedAtUtc,
                FinishedAtUtc = FinishedAtUtc,
                ElapsedSeconds = Math.Round(Math.Max(0, (end - start).TotalSeconds), 2),
                Summary = Summary,
                Error = Error,
                Result = Result,
                LatestSampleUrl = _latestSamplePath is not null ? $"/api/jobs/{Id}/sample" : null,
                LogCount = _totalLogLines,
                RecentLogs = includeLogs ? _logs.ToArray() : Array.Empty<string>()
            };
        }
    }
}
