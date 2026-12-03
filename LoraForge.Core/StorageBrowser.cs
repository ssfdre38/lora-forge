// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Runtime.InteropServices;
using System.Text;

namespace LoraForge.Core;

/// <summary>Represents a discoverable local drive, mapped Windows network drive, active SMB UNC share, or Linux NFS/CIFS mount.</summary>
public sealed record StorageRootInfo(
    string Path,
    string Label,
    string Kind,
    string? RemoteTarget,
    long? TotalBytes,
    long? FreeBytes,
    bool IsNetwork,
    bool IsReady);

/// <summary>Single folder or file entry returned by <see cref="StorageBrowser.Browse"/>.</summary>
public sealed record StorageEntryInfo(
    string Name,
    string FullPath,
    bool IsDirectory,
    long SizeBytes,
    DateTimeOffset LastWriteUtc);

/// <summary>Directory listing payload returned to the CLI and Headless Web Studio storage browser.</summary>
public sealed record StorageBrowseResult(
    string CurrentPath,
    string? ParentPath,
    bool IsNetworkPath,
    string? RemoteTarget,
    IReadOnlyList<StorageEntryInfo> Entries,
    bool Truncated);

/// <summary>
/// Cross-platform local and network storage discovery &amp; browsing engine (zero-NuGet).
/// Supports Windows local/mapped drives (with WNetGetConnectionW UNC target resolution),
/// active unmapped SMB UNC shares (\\server\share), and Linux NFS/CIFS/SSHFS/FUSE mounts via /proc/mounts.
/// </summary>
public static class StorageBrowser
{
    private static readonly HashSet<string> NetworkFsTypes = new(StringComparer.OrdinalIgnoreCase)
    {
        "cifs", "smb3", "smbfs", "nfs", "nfs4", "fuse.sshfs", "fuse.rclone",
        "fuse.gcsfuse", "9p", "davfs", "glusterfs", "ceph", "lustre", "afpfs"
    };

    private static readonly HashSet<string> IgnoredNasSegments = new(StringComparer.OrdinalIgnoreCase)
    {
        "#recycle", "@eaDir", ".recycle", "$recycle.bin", "system volume information",
        ".trash", ".trash-1000", "@snapshot", "#snapshot", ".spotlight-v100", ".fseventsd"
    };

    private static readonly HashSet<string> IgnoredJunkFiles = new(StringComparer.OrdinalIgnoreCase)
    {
        "thumbs.db", ".ds_store", "desktop.ini"
    };

    /// <summary>Standard safe recursive enumeration options that skip inaccessible NAS/system subfolders without aborting scans.</summary>
    public static EnumerationOptions CreateSafeRecursiveOptions() => new()
    {
        RecurseSubdirectories = true,
        IgnoreInaccessible = true,
        ReturnSpecialDirectories = false,
        AttributesToSkip = FileAttributes.System
    };

    /// <summary>Returns true if a file lives inside a known NAS recycle/thumbnail/snapshot directory (e.g. Synology @eaDir, #recycle) or is OS metadata junk.</summary>
    public static bool IsIgnoredNasOrSystemPath(string rootDirectory, string fullPath)
    {
        string fileName = Path.GetFileName(fullPath);
        if (!string.IsNullOrEmpty(fileName) && IgnoredJunkFiles.Contains(fileName))
        {
            return true;
        }

        string rel;
        try { rel = Path.GetRelativePath(rootDirectory, fullPath); }
        catch { rel = fullPath; }

        foreach (string seg in rel.Split(['\\', '/'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (IgnoredNasSegments.Contains(seg) || seg.StartsWith(".Trash-", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Returns true if the path points to an SMB/UNC share, a mapped Windows network drive, or a Linux network filesystem mount.</summary>
    public static bool IsNetworkPath(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return false;
        string trimmed = path.Trim();
        if (IsUncPath(trimmed)) return true;

        if (OperatingSystem.IsWindows())
        {
            try
            {
                string? root = Path.GetPathRoot(Path.GetFullPath(trimmed));
                if (!string.IsNullOrEmpty(root))
                {
                    if (IsUncPath(root)) return true;
                    var di = new DriveInfo(root);
                    return di.DriveType == DriveType.Network;
                }
            }
            catch { }
            return false;
        }

        if (OperatingSystem.IsLinux())
        {
            string full;
            try { full = Path.GetFullPath(trimmed); } catch { full = trimmed; }
            return FindLinuxNetworkMount(full) is not null;
        }

        return false;
    }

    /// <summary>Resolves the remote UNC/NFS target for a mapped network drive or mount point when available.</summary>
    public static string? TryResolveRemoteTarget(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return null;
        string trimmed = path.Trim();
        if (IsUncPath(trimmed)) return trimmed.Replace('/', '\\');

        if (OperatingSystem.IsWindows())
        {
            try
            {
                string full = Path.GetFullPath(trimmed);
                if (full.Length >= 2 && full[1] == ':')
                {
                    string driveLetter = full[..2];
                    return TryGetWindowsUncConnection(driveLetter);
                }
            }
            catch { }
            return null;
        }

        if (OperatingSystem.IsLinux())
        {
            try
            {
                var m = FindLinuxNetworkMount(Path.GetFullPath(trimmed));
                return m?.Source;
            }
            catch { }
        }
        return null;
    }

    /// <summary>Enumerates all ready local drives, mapped network drives, active Windows SMB UNC shares, and Linux network/data mounts.</summary>
    public static IReadOnlyList<StorageRootInfo> ListRoots()
    {
        var roots = new List<StorageRootInfo>();
        var seen = new HashSet<string>(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);

        if (OperatingSystem.IsWindows())
        {
            var mappedTargets = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (DriveInfo d in DriveInfo.GetDrives())
            {
                try
                {
                    if (d.DriveType == DriveType.CDRom && !d.IsReady) continue;

                    bool isNet = d.DriveType == DriveType.Network;
                    string driveRoot = d.Name;
                    string? remote = isNet ? TryGetWindowsUncConnection(driveRoot.TrimEnd('\\')) : null;
                    if (!string.IsNullOrWhiteSpace(remote))
                    {
                        mappedTargets.Add(remote.TrimEnd('\\'));
                    }

                    bool ready = false;
                    string volLabel = string.Empty;
                    long? total = null;
                    long? free = null;
                    try
                    {
                        ready = d.IsReady;
                        if (ready)
                        {
                            volLabel = d.VolumeLabel ?? string.Empty;
                            total = d.TotalSize;
                            free = d.AvailableFreeSpace;
                        }
                    }
                    catch { /* unreachable network share should still be listed gracefully */ }

                    string kind = isNet ? "Network" : d.DriveType.ToString();
                    string label = isNet
                        ? (!string.IsNullOrWhiteSpace(remote) ? $"{driveRoot} ({remote})" : $"{driveRoot} (Network Drive)")
                        : (!string.IsNullOrWhiteSpace(volLabel) ? $"{driveRoot} ({volLabel})" : $"{driveRoot} ({kind})");

                    if (seen.Add(driveRoot))
                    {
                        roots.Add(new StorageRootInfo(driveRoot, label, kind, remote, total, free, isNet, ready));
                    }
                }
                catch { }
            }

            // Also surface active unmapped Windows SMB UNC connections (e.g. \\nas\datasets opened without a drive letter)
            foreach (string unc in TryEnumerateConnectedUncShares())
            {
                string norm = unc.TrimEnd('\\');
                if (mappedTargets.Contains(norm)) continue;
                if (seen.Add(norm))
                {
                    bool ready = false;
                    try { ready = Directory.Exists(norm); } catch { }
                    roots.Add(new StorageRootInfo(norm, $"{norm} (SMB Share)", "Network", norm, null, null, true, ready));
                }
            }

            string userHome = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!string.IsNullOrWhiteSpace(userHome) && Directory.Exists(userHome) && seen.Add(userHome))
            {
                roots.Add(new StorageRootInfo(userHome, "Home", "Home", null, null, null, false, true));
            }
        }
        else
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!string.IsNullOrWhiteSpace(home) && Directory.Exists(home) && seen.Add(home))
            {
                roots.Add(new StorageRootInfo(home, $"Home ({home})", "Home", null, null, null, false, true));
            }

            if (OperatingSystem.IsLinux())
            {
                foreach (var m in ReadLinuxMounts())
                {
                    bool isNet = NetworkFsTypes.Contains(m.FsType);
                    bool isInterestingLocal = !isNet && (
                        m.MountPoint.StartsWith("/mnt/", StringComparison.Ordinal) ||
                        m.MountPoint.StartsWith("/media/", StringComparison.Ordinal) ||
                        m.MountPoint.StartsWith("/run/media/", StringComparison.Ordinal) ||
                        m.MountPoint.StartsWith("/srv/", StringComparison.Ordinal) ||
                        m.MountPoint.StartsWith("/data", StringComparison.Ordinal));

                    if (!isNet && !isInterestingLocal) continue;
                    if (!seen.Add(m.MountPoint)) continue;

                    long? total = null, free = null;
                    bool ready = false;
                    try
                    {
                        ready = Directory.Exists(m.MountPoint);
                        if (ready)
                        {
                            var di = new DriveInfo(m.MountPoint);
                            total = di.TotalSize;
                            free = di.AvailableFreeSpace;
                        }
                    }
                    catch { }

                    string kind = isNet ? "Network" : "Mount";
                    string label = isNet
                        ? $"{m.MountPoint} ({m.FsType}: {m.Source})"
                        : $"{m.MountPoint} ({m.FsType})";

                    roots.Add(new StorageRootInfo(m.MountPoint, label, kind, isNet ? m.Source : null, total, free, isNet, ready));
                }
            }

            if (seen.Add("/"))
            {
                long? total = null, free = null;
                try
                {
                    var di = new DriveInfo("/");
                    total = di.TotalSize;
                    free = di.AvailableFreeSpace;
                }
                catch { }
                roots.Add(new StorageRootInfo("/", "/ (Root Filesystem)", "Fixed", null, total, free, false, true));
            }
        }

        return roots;
    }

    /// <summary>Browses a local directory, mapped network drive, UNC SMB share, or Linux mount point safely.</summary>
    public static StorageBrowseResult Browse(string path, string? filterMode = "all", int maxEntries = 500)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string raw = path.Trim();
        maxEntries = Math.Clamp(maxEntries, 10, 2000);
        string mode = string.IsNullOrWhiteSpace(filterMode) ? "all" : filterMode.Trim().ToLowerInvariant();

        // Catch bare Windows server name like "\\nas" without a share name and return a clear hint.
        if (OperatingSystem.IsWindows() && IsUncPath(raw))
        {
            string normalizedUnc = raw.Replace('/', '\\').TrimEnd('\\');
            string[] parts = normalizedUnc.TrimStart('\\').Split('\\', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 2)
            {
                throw new ArgumentException($"Enter a full SMB share path like \\\\{parts.FirstOrDefault() ?? "server"}\\sharename.");
            }
        }

        string fullPath = Path.GetFullPath(raw);
        if (!Directory.Exists(fullPath) && File.Exists(fullPath))
        {
            fullPath = Path.GetDirectoryName(fullPath) ?? fullPath;
        }
        if (!Directory.Exists(fullPath))
        {
            throw new DirectoryNotFoundException($"Directory not found or unreachable: {fullPath}");
        }

        bool isNet = IsNetworkPath(fullPath);
        string? remote = TryResolveRemoteTarget(fullPath);

        var enumOpts = new EnumerationOptions
        {
            RecurseSubdirectories = false,
            IgnoreInaccessible = true,
            ReturnSpecialDirectories = false,
            AttributesToSkip = FileAttributes.System
        };

        var dirs = new List<StorageEntryInfo>();
        var files = new List<StorageEntryInfo>();
        bool truncated = false;

        foreach (string dirPath in Directory.EnumerateDirectories(fullPath, "*", enumOpts))
        {
            string name = Path.GetFileName(dirPath);
            if (string.IsNullOrEmpty(name) || IgnoredNasSegments.Contains(name) || name.StartsWith(".Trash-", StringComparison.OrdinalIgnoreCase)) continue;
            DateTimeOffset mtime = DateTimeOffset.MinValue;
            try { mtime = Directory.GetLastWriteTimeUtc(dirPath); } catch { }
            dirs.Add(new StorageEntryInfo(name, dirPath, true, 0, mtime));
        }

        if (mode != "dirs")
        {
            foreach (string filePath in Directory.EnumerateFiles(fullPath, "*", enumOpts))
            {
                string name = Path.GetFileName(filePath);
                if (string.IsNullOrEmpty(name) || IgnoredJunkFiles.Contains(name)) continue;
                if (mode == "safetensors" && !name.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }
                long sz = 0;
                DateTimeOffset mtime = DateTimeOffset.MinValue;
                try
                {
                    var fi = new FileInfo(filePath);
                    sz = fi.Length;
                    mtime = fi.LastWriteTimeUtc;
                }
                catch { }
                files.Add(new StorageEntryInfo(name, filePath, false, sz, mtime));
            }
        }

        dirs.Sort((a, b) => StringComparer.OrdinalIgnoreCase.Compare(a.Name, b.Name));
        files.Sort((a, b) => StringComparer.OrdinalIgnoreCase.Compare(a.Name, b.Name));

        var combined = new List<StorageEntryInfo>(Math.Min(maxEntries, dirs.Count + files.Count));
        foreach (var d in dirs)
        {
            if (combined.Count >= maxEntries) { truncated = true; break; }
            combined.Add(d);
        }
        if (!truncated)
        {
            foreach (var f in files)
            {
                if (combined.Count >= maxEntries) { truncated = true; break; }
                combined.Add(f);
            }
        }

        string? parentPath = null;
        try
        {
            DirectoryInfo? parent = Directory.GetParent(fullPath.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            if (parent is not null && !string.Equals(parent.FullName, fullPath, StringComparison.OrdinalIgnoreCase))
            {
                parentPath = parent.FullName;
            }
        }
        catch { }

        return new StorageBrowseResult(fullPath, parentPath, isNet, remote, combined, truncated);
    }

    private static bool IsUncPath(string path) =>
        path.StartsWith(@"\\", StringComparison.Ordinal) || path.StartsWith("//", StringComparison.Ordinal);

    private sealed record LinuxMountEntry(string Source, string MountPoint, string FsType);

    private static LinuxMountEntry? FindLinuxNetworkMount(string fullPath)
    {
        LinuxMountEntry? best = null;
        foreach (var m in ReadLinuxMounts())
        {
            if (!NetworkFsTypes.Contains(m.FsType)) continue;
            string mp = m.MountPoint.TrimEnd('/');
            if (mp.Length == 0) continue;
            if (fullPath.Equals(mp, StringComparison.Ordinal) || fullPath.StartsWith(mp + "/", StringComparison.Ordinal))
            {
                if (best is null || mp.Length > best.MountPoint.Length)
                {
                    best = m;
                }
            }
        }
        return best;
    }

    private static List<LinuxMountEntry> ReadLinuxMounts()
    {
        var list = new List<LinuxMountEntry>();
        if (!OperatingSystem.IsLinux() || !File.Exists("/proc/mounts")) return list;
        try
        {
            foreach (string line in File.ReadLines("/proc/mounts"))
            {
                string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length < 3) continue;
                string src = UnescapeMountPath(parts[0]);
                string mp = UnescapeMountPath(parts[1]);
                string fs = parts[2];
                list.Add(new LinuxMountEntry(src, mp, fs));
            }
        }
        catch { }
        return list;
    }

    private static string UnescapeMountPath(string raw) =>
        raw.Replace(@"\040", " ", StringComparison.Ordinal)
           .Replace(@"\011", "\t", StringComparison.Ordinal)
           .Replace(@"\012", "\n", StringComparison.Ordinal)
           .Replace(@"\134", "\\", StringComparison.Ordinal);

    private static string? TryGetWindowsUncConnection(string localDriveNoSlash)
    {
        if (!OperatingSystem.IsWindows()) return null;
        try
        {
            int len = 1024;
            char[] buf = new char[len];
            int rc = WNetGetConnectionW(localDriveNoSlash, buf, ref len);
            if (rc == 0)
            {
                int nul = Array.IndexOf(buf, '\0');
                string s = nul >= 0 ? new string(buf, 0, nul) : new string(buf, 0, Math.Min(len, buf.Length));
                return string.IsNullOrWhiteSpace(s) ? null : s.Trim();
            }
        }
        catch { }
        return null;
    }

    private static List<string> TryEnumerateConnectedUncShares()
    {
        var shares = new List<string>();
        if (!OperatingSystem.IsWindows()) return shares;

        IntPtr hEnum = IntPtr.Zero;
        IntPtr buf = IntPtr.Zero;
        try
        {
            // RESOURCE_CONNECTED = 1, RESOURCETYPE_DISK = 1
            if (WNetOpenEnumW(1, 1, 0, IntPtr.Zero, out hEnum) != 0 || hEnum == IntPtr.Zero)
            {
                return shares;
            }

            const int bufSize = 16384;
            buf = Marshal.AllocHGlobal(bufSize);
            int structSize = Marshal.SizeOf<NETRESOURCE>();

            while (shares.Count < 64)
            {
                int count = -1; // all available in buffer
                int size = bufSize;
                int rc = WNetEnumResourceW(hEnum, ref count, buf, ref size);
                if (rc != 0 || count <= 0) break;

                for (int i = 0; i < count && shares.Count < 64; i++)
                {
                    IntPtr itemPtr = IntPtr.Add(buf, i * structSize);
                    var nr = Marshal.PtrToStructure<NETRESOURCE>(itemPtr);
                    string? remote = nr.lpRemoteName != IntPtr.Zero ? Marshal.PtrToStringUni(nr.lpRemoteName) : null;
                    if (string.IsNullOrWhiteSpace(remote) || !remote.StartsWith(@"\\", StringComparison.Ordinal)) continue;
                    // Skip hidden IPC$ / admin$ shares
                    if (remote.EndsWith("$", StringComparison.Ordinal)) continue;
                    shares.Add(remote.Trim());
                }
            }
        }
        catch { }
        finally
        {
            if (buf != IntPtr.Zero) Marshal.FreeHGlobal(buf);
            if (hEnum != IntPtr.Zero) try { WNetCloseEnum(hEnum); } catch { }
        }
        return shares;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct NETRESOURCE
    {
        public uint dwScope;
        public uint dwType;
        public uint dwDisplayType;
        public uint dwUsage;
        public IntPtr lpLocalName;
        public IntPtr lpRemoteName;
        public IntPtr lpComment;
        public IntPtr lpProvider;
    }

    [DllImport("mpr.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int WNetGetConnectionW(string lpLocalName, [Out] char[] lpRemoteName, ref int lpnLength);

    [DllImport("mpr.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int WNetOpenEnumW(uint dwScope, uint dwType, uint dwUsage, IntPtr lpNetResource, out IntPtr lphEnum);

    [DllImport("mpr.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int WNetEnumResourceW(IntPtr hEnum, ref int lpcCount, IntPtr lpBuffer, ref int lpBufferSize);

    [DllImport("mpr.dll", ExactSpelling = true)]
    private static extern int WNetCloseEnum(IntPtr hEnum);
}
