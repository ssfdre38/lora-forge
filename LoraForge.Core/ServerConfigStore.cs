// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LoraForge.Core;

/// <summary>Persistent network bind &amp; authentication settings for the LoRA Forge Headless Web Studio / API daemon.</summary>
public sealed record LoraForgeServerConfig
{
    public string Host { get; init; } = "127.0.0.1";
    public int Port { get; init; } = 7865;
    public string? ApiKey { get; init; }
    public bool AllowInsecureRemote { get; init; }
}

/// <summary>Detected local, LAN, or VPN bindable network interface address.</summary>
public sealed record BindableAddressInfo(
    string Address,
    string Label,
    string Category);

/// <summary>
/// Loads and persists server.json (bind IP, custom port, Bearer API key) and resolves
/// effective settings with precedence: CLI flags &gt; environment variables &gt; server.json &gt; defaults.
/// </summary>
public static class ServerConfigStore
{
    private const long MaxConfigBytes = 64 * 1024;
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    public static string GetDefaultConfigPath()
    {
        if (OperatingSystem.IsWindows())
        {
            return Path.Combine(Wd14Tagger.GetAppDataRoot(), "server.json");
        }
        string xdg = Environment.GetEnvironmentVariable("XDG_CONFIG_HOME") ?? string.Empty;
        string baseDir = !string.IsNullOrWhiteSpace(xdg)
            ? xdg
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".config");
        return Path.Combine(baseDir, "lora-forge", "server.json");
    }

    public static LoraForgeServerConfig Load(string? customPath = null)
    {
        string path = string.IsNullOrWhiteSpace(customPath) ? GetDefaultConfigPath() : Path.GetFullPath(customPath);
        if (!File.Exists(path)) return new LoraForgeServerConfig();

        try
        {
            var fi = new FileInfo(path);
            if (fi.Length > MaxConfigBytes) return new LoraForgeServerConfig();
            string json = File.ReadAllText(path, Encoding.UTF8);
            var loaded = JsonSerializer.Deserialize<LoraForgeServerConfig>(json, JsonOpts);
            if (loaded is null) return new LoraForgeServerConfig();
            return new LoraForgeServerConfig
            {
                Host = string.IsNullOrWhiteSpace(loaded.Host) ? "127.0.0.1" : loaded.Host.Trim(),
                Port = loaded.Port is >= 1 and <= 65535 ? loaded.Port : 7865,
                ApiKey = string.IsNullOrWhiteSpace(loaded.ApiKey) ? null : loaded.ApiKey.Trim(),
                AllowInsecureRemote = loaded.AllowInsecureRemote
            };
        }
        catch
        {
            return new LoraForgeServerConfig();
        }
    }

    public static string Save(LoraForgeServerConfig config, string? customPath = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        string host = string.IsNullOrWhiteSpace(config.Host) ? "127.0.0.1" : config.Host.Trim();
        _ = ResolveBindAddress(host);
        if (config.Port is < 1 or > 65535)
        {
            throw new ArgumentOutOfRangeException(nameof(config), "Port must be between 1 and 65535.");
        }

        string path = string.IsNullOrWhiteSpace(customPath) ? GetDefaultConfigPath() : Path.GetFullPath(customPath);
        string dir = Path.GetDirectoryName(path) ?? ".";
        Directory.CreateDirectory(dir);

        var normalized = new LoraForgeServerConfig
        {
            Host = host,
            Port = config.Port,
            ApiKey = string.IsNullOrWhiteSpace(config.ApiKey) ? null : config.ApiKey.Trim(),
            AllowInsecureRemote = config.AllowInsecureRemote
        };

        string tmpPath = path + ".tmp";
        string json = JsonSerializer.Serialize(normalized, JsonOpts) + "\n";
        File.WriteAllText(tmpPath, json, Utf8NoBom);
        if (!OperatingSystem.IsWindows())
        {
            try
            {
                File.SetUnixFileMode(tmpPath, UnixFileMode.UserRead | UnixFileMode.UserWrite);
            }
            catch { /* best-effort on filesystems without POSIX perms */ }
        }
        File.Move(tmpPath, path, overwrite: true);
        return path;
    }

    public static LoraForgeServerConfig ResolveEffective(
        string? cliHost = null,
        int? cliPort = null,
        string? cliApiKey = null,
        bool cliAllowInsecure = false,
        string? configPath = null)
    {
        LoraForgeServerConfig fileCfg = Load(configPath);

        string? envHost = Environment.GetEnvironmentVariable("LORAFORGE_HOST");
        string? envPortRaw = Environment.GetEnvironmentVariable("LORAFORGE_PORT");
        string? envKey = Environment.GetEnvironmentVariable("LORAFORGE_API_KEY");

        string host = !string.IsNullOrWhiteSpace(cliHost)
            ? cliHost.Trim()
            : (!string.IsNullOrWhiteSpace(envHost) ? envHost.Trim() : fileCfg.Host);

        int port = fileCfg.Port;
        if (int.TryParse(envPortRaw, out int envPort) && envPort is >= 1 and <= 65535)
        {
            port = envPort;
        }
        if (cliPort.HasValue)
        {
            port = cliPort.Value;
        }

        string? apiKey = !string.IsNullOrWhiteSpace(cliApiKey)
            ? cliApiKey.Trim()
            : (!string.IsNullOrWhiteSpace(envKey) ? envKey.Trim() : fileCfg.ApiKey);

        return new LoraForgeServerConfig
        {
            Host = string.IsNullOrWhiteSpace(host) ? "127.0.0.1" : host,
            Port = port,
            ApiKey = string.IsNullOrWhiteSpace(apiKey) ? null : apiKey,
            AllowInsecureRemote = cliAllowInsecure || fileCfg.AllowInsecureRemote
        };
    }

    public static string GenerateSecureApiKey()
    {
        byte[] bytes = RandomNumberGenerator.GetBytes(32);
        return Convert.ToBase64String(bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_');
    }

    public static bool IsLoopbackHost(string? host)
    {
        string h = (host ?? string.Empty).Trim();
        if (h.Length == 0) return true;
        if (h.Equals("localhost", StringComparison.OrdinalIgnoreCase)
            || h.Equals("127.0.0.1", StringComparison.Ordinal)
            || h.Equals("::1", StringComparison.Ordinal)
            || h.Equals("[::1]", StringComparison.Ordinal))
        {
            return true;
        }
        string unbracketed = h.StartsWith('[') && h.EndsWith(']') ? h[1..^1] : h;
        return IPAddress.TryParse(unbracketed, out IPAddress? ip) && IPAddress.IsLoopback(ip);
    }

    public static IPAddress ResolveBindAddress(string? host)
    {
        string h = string.IsNullOrWhiteSpace(host) ? "127.0.0.1" : host.Trim();
        if (h.Equals("localhost", StringComparison.OrdinalIgnoreCase)) return IPAddress.Loopback;
        if (h is "0.0.0.0" or "*" or "+") return IPAddress.Any;
        if (h is "::" or "[::]") return IPAddress.IPv6Any;

        string unbracketed = h.StartsWith('[') && h.EndsWith(']') ? h[1..^1] : h;
        if (IPAddress.TryParse(unbracketed, out IPAddress? parsed))
        {
            return parsed;
        }
        throw new ArgumentException($"Invalid bind IP address '{host}'. Use 127.0.0.1, a local LAN/VPN IPv4/IPv6 address, or 0.0.0.0.", nameof(host));
    }

    public static IReadOnlyList<BindableAddressInfo> EnumerateBindableAddresses()
    {
        var list = new List<BindableAddressInfo>
        {
            new("127.0.0.1", "127.0.0.1 — Localhost Only (Safest)", "Loopback")
        };

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "127.0.0.1" };
        try
        {
            foreach (NetworkInterface ni in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (ni.OperationalStatus != OperationalStatus.Up) continue;
                if (ni.NetworkInterfaceType == NetworkInterfaceType.Loopback) continue;

                string nameDesc = $"{ni.Name} {ni.Description}";
                IPInterfaceProperties props;
                try { props = ni.GetIPProperties(); } catch { continue; }

                foreach (UnicastIPAddressInformation uni in props.UnicastAddresses)
                {
                    if (uni.Address.AddressFamily != AddressFamily.InterNetwork) continue;
                    string ipStr = uni.Address.ToString();
                    if (!seen.Add(ipStr)) continue;
                    if (ipStr.StartsWith("169.254.", StringComparison.Ordinal)) continue; // link-local APIPA

                    string cat = ClassifyAddress(uni.Address, nameDesc);
                    list.Add(new BindableAddressInfo(ipStr, $"{ipStr} — {cat} ({ni.Name})", cat));
                }
            }
        }
        catch { /* restricted container/sandbox */ }

        list.Add(new BindableAddressInfo("0.0.0.0", "0.0.0.0 — All Interfaces (LAN + VPN; requires API key)", "All"));
        return list;
    }

    private static string ClassifyAddress(IPAddress ip, string ifaceNameDesc)
    {
        byte[] b = ip.GetAddressBytes();
        bool vpnName = ifaceNameDesc.Contains("netbird", StringComparison.OrdinalIgnoreCase)
            || ifaceNameDesc.Contains("tailscale", StringComparison.OrdinalIgnoreCase)
            || ifaceNameDesc.Contains("wireguard", StringComparison.OrdinalIgnoreCase)
            || ifaceNameDesc.Contains("wg", StringComparison.OrdinalIgnoreCase)
            || ifaceNameDesc.Contains("zerotier", StringComparison.OrdinalIgnoreCase)
            || ifaceNameDesc.Contains("vpn", StringComparison.OrdinalIgnoreCase)
            || ifaceNameDesc.Contains("tun", StringComparison.OrdinalIgnoreCase)
            || ifaceNameDesc.Contains("tap", StringComparison.OrdinalIgnoreCase);

        // RFC 6598 CGNAT 100.64.0.0/10 (NetBird / Tailscale / WireGuard mesh standard)
        if (vpnName || (b.Length == 4 && b[0] == 100 && b[1] >= 64 && b[1] <= 127))
        {
            return "VPN";
        }
        if (b.Length == 4 && (b[0] == 10 || (b[0] == 172 && b[1] >= 16 && b[1] <= 31) || (b[0] == 192 && b[1] == 168)))
        {
            return "LAN";
        }
        return "Network";
    }
}
