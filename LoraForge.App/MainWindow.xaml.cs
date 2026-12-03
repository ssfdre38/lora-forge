// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using LoraForge.Core;
using Microsoft.Win32;

namespace LoraForge.App;

public partial class MainWindow : Window
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private static readonly Regex CacheProgressRx = new(
        @"Cached\s+(\d+)/(\d+)\s+\(([\d.]+)%\s*\|\s*([^|]+?)\s*\|\s*ETA\s+([^)]+)\)",
        RegexOptions.Compiled);
    private static readonly Regex TrainStepRx = new(
        @"epoch=(\d+)/(\d+)\s+step=(\d+)/(\d+)\s+loss=([0-9.eE+-]+)(?:\s+ema=([0-9.eE+-]+))?\s+lr=([0-9.eE+-]+)\s+speed=([0-9.]+)\s+step/s\s+eta=([^\s]+)",
        RegexOptions.Compiled);
    private static readonly Regex SavedSafetensorsRx = new(
        @"->\s*([^\r\n]+\.safetensors)\b",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);
    private static readonly Regex SavedSamplePngRx = new(
        @"Sample preview\b[^\r\n]*->\s*([^\r\n]+\.png)\b",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private DatasetAuditReport? _lastReport;
    private VideoAuditReport? _lastVideoReport;
    private SafeTensorsInspection? _lastInspection;
    private TagAnalyticsReport? _lastTagReport;
    private IReadOnlyDictionary<string, string> _lastEmittedFiles = new Dictionary<string, string>();
    private List<EntryGridRow> _allGridRows = new();
    private CancellationTokenSource? _activeCts;
    private EntryGridRow? _selectedRow;
    private byte[]? _lastSmokePngBytes;
    private string? _lastTrainedOutputPath;
    private string? _lastTrainedSamplePath;
    private LoraForgeApiServer? _embeddedWebServer;
    private IReadOnlyList<BindableAddressInfo> _detectedInterfaces = Array.Empty<BindableAddressInfo>();
    private bool _isTrainingActive;
    private bool _restoreOnDrag;
    private bool _isLoaded;
    private bool _syncingTrigger;

    // Win32 interop for proper maximized work-area clamping (never covers the Windows taskbar)
    private const int WM_GETMINMAXINFO = 0x0024;
    private const uint MONITOR_DEFAULTTONEAREST = 0x00000002;
    private const uint ABM_GETSTATE = 0x00000004;
    private const uint ABM_GETTASKBARPOS = 0x00000005;
    private const int ABS_AUTOHIDE = 0x0000001;
    private const uint ABE_LEFT = 0;
    private const uint ABE_TOP = 1;
    private const uint ABE_RIGHT = 2;
    private const uint ABE_BOTTOM = 3;

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT { public int X; public int Y; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MINMAXINFO
    {
        public POINT ptReserved;
        public POINT ptMaxSize;
        public POINT ptMaxPosition;
        public POINT ptMinTrackSize;
        public POINT ptMaxTrackSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT { public int Left; public int Top; public int Right; public int Bottom; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MONITORINFO
    {
        public int cbSize;
        public RECT rcMonitor;
        public RECT rcWork;
        public uint dwFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct APPBARDATA
    {
        public int cbSize;
        public IntPtr hWnd;
        public uint uCallbackMessage;
        public uint uEdge;
        public RECT rc;
        public IntPtr lParam;
    }

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint dwFlags);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetMonitorInfo(IntPtr hMonitor, ref MONITORINFO lpmi);

    [DllImport("shell32.dll")]
    private static extern IntPtr SHAppBarMessage(uint dwMessage, ref APPBARDATA pData);

    public sealed record EntryGridRow(
        string FullPath,
        string RelativePath,
        MediaKind Kind,
        string DimsDisplay,
        string BucketLabel,
        ExclusionFlags Flags,
        bool HasCaption,
        string CaptionPreview);

    public MainWindow()
    {
        InitializeComponent();
        SourceInitialized += MainWindow_SourceInitialized;
        AutoCaptioner.DefaultImagePreprocessor = WicPerceptualHasher.PrepareVisionJpeg;
        CapPromptBox.Text = AutoCaptioner.GetPresetPrompt(CaptionStyle.BooruTags);
        _isLoaded = true;
        UpdateBackendPanels();
        RefreshEmitPreview();
        Loaded += (_, _) => _ = AutoDetectCaptionModelsAsync(silent: true);
    }

    private void MainWindow_SourceInitialized(object? sender, EventArgs e)
    {
        var handle = new WindowInteropHelper(this).Handle;
        HwndSource.FromHwnd(handle)?.AddHook(WndProc);
    }

    private IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == WM_GETMINMAXINFO)
        {
            ApplyWorkAreaMaxBounds(hwnd, lParam);
            handled = true;
        }
        return IntPtr.Zero;
    }

    private void ApplyWorkAreaMaxBounds(IntPtr hwnd, IntPtr lParam)
    {
        MINMAXINFO mmi = Marshal.PtrToStructure<MINMAXINFO>(lParam);
        IntPtr monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        if (monitor != IntPtr.Zero)
        {
            MONITORINFO mi = new() { cbSize = Marshal.SizeOf<MONITORINFO>() };
            if (GetMonitorInfo(monitor, ref mi))
            {
                RECT work = mi.rcWork;
                RECT mon = mi.rcMonitor;

                // Preserve auto-hide taskbar reveal edge if work area equals full monitor
                if (work.Left == mon.Left && work.Top == mon.Top && work.Right == mon.Right && work.Bottom == mon.Bottom)
                {
                    APPBARDATA abd = new() { cbSize = Marshal.SizeOf<APPBARDATA>() };
                    if (((int)SHAppBarMessage(ABM_GETSTATE, ref abd) & ABS_AUTOHIDE) != 0 &&
                        SHAppBarMessage(ABM_GETTASKBARPOS, ref abd) != IntPtr.Zero)
                    {
                        switch (abd.uEdge)
                        {
                            case ABE_LEFT: work.Left += 2; break;
                            case ABE_TOP: work.Top += 2; break;
                            case ABE_RIGHT: work.Right -= 2; break;
                            case ABE_BOTTOM: work.Bottom -= 2; break;
                        }
                    }
                }

                mmi.ptMaxPosition.X = work.Left - mon.Left;
                mmi.ptMaxPosition.Y = work.Top - mon.Top;
                mmi.ptMaxSize.X = work.Right - work.Left;
                mmi.ptMaxSize.Y = work.Bottom - work.Top;
            }
        }

        DpiScale dpi = VisualTreeHelper.GetDpi(this);
        mmi.ptMinTrackSize.X = Math.Max(mmi.ptMinTrackSize.X, (int)Math.Ceiling(MinWidth * dpi.DpiScaleX));
        mmi.ptMinTrackSize.Y = Math.Max(mmi.ptMinTrackSize.Y, (int)Math.Ceiling(MinHeight * dpi.DpiScaleY));
        Marshal.StructureToPtr(mmi, lParam, true);
    }

    private void Window_StateChanged(object? sender, EventArgs e)
    {
        bool isMax = WindowState == WindowState.Maximized;
        RootFrameBorder.Margin = new Thickness(0);
        RootFrameBorder.CornerRadius = isMax ? new CornerRadius(0) : new CornerRadius(8);
        RootFrameBorder.BorderThickness = isMax ? new Thickness(0) : new Thickness(1);
        MaxBtnIcon.Visibility = isMax ? Visibility.Collapsed : Visibility.Visible;
        RestoreBtnIcon.Visibility = isMax ? Visibility.Visible : Visibility.Collapsed;
        MaximizeBtn.ToolTip = isMax ? "Restore" : "Maximize";
    }

    private void TitleBar_MouseDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ClickCount == 2)
        {
            _restoreOnDrag = false;
            Maximize_Click(sender, e);
            return;
        }
        if (e.LeftButton == MouseButtonState.Pressed)
        {
            if (WindowState == WindowState.Maximized)
            {
                _restoreOnDrag = true;
            }
            else
            {
                DragMove();
            }
        }
    }

    private void TitleBar_MouseMove(object sender, MouseEventArgs e)
    {
        if (_restoreOnDrag && e.LeftButton == MouseButtonState.Pressed && WindowState == WindowState.Maximized)
        {
            _restoreOnDrag = false;
            Point pos = e.GetPosition(this);
            double ratioX = ActualWidth > 0 ? pos.X / ActualWidth : 0.5;
            Point screenPos = PointToScreen(pos);
            DpiScale dpi = VisualTreeHelper.GetDpi(this);

            WindowState = WindowState.Normal;
            Left = (screenPos.X / dpi.DpiScaleX) - (RestoreBounds.Width * ratioX);
            Top = (screenPos.Y / dpi.DpiScaleY) - Math.Min(pos.Y, 20);
            try { DragMove(); } catch { /* ignore if button released mid-restore */ }
        }
        else if (e.LeftButton != MouseButtonState.Pressed)
        {
            _restoreOnDrag = false;
        }
    }

    private void SetGlobalProgress(bool visible, bool indeterminate = false, double percent = 0)
    {
        GlobalProgressBar.Visibility = visible ? Visibility.Visible : Visibility.Collapsed;
        GlobalProgressBar.IsIndeterminate = indeterminate;
        if (!indeterminate)
        {
            GlobalProgressBar.Value = Math.Clamp(percent, 0, 100);
        }
    }

    private static void AppendBoundedLog(TextBox box, string line, int maxChars = 160_000)
    {
        if (box.Text.Length > maxChars)
        {
            int cut = box.Text.IndexOf('\n', box.Text.Length - (maxChars * 3 / 4));
            if (cut > 0)
            {
                box.Text = "[... earlier log lines trimmed for UI responsiveness ...]\n" + box.Text[(cut + 1)..];
            }
        }
        box.AppendText(line + "\n");
        box.ScrollToEnd();
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;

    private void Maximize_Click(object sender, RoutedEventArgs e) =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void Close_Click(object sender, RoutedEventArgs e)
    {
        _activeCts?.Cancel();
        try { _embeddedWebServer?.Dispose(); } catch { }
        _embeddedWebServer = null;
        Close();
    }

    // ==================== HEADLESS WEB UI / SERVER SETTINGS ====================

    private void OpenWebServerModal_Click(object sender, RoutedEventArgs e)
    {
        _detectedInterfaces = ServerConfigStore.EnumerateBindableAddresses();
        SrvInterfaceBox.ItemsSource = _detectedInterfaces.Select(a => a.Label).ToList();

        LoraForgeServerConfig cfg = ServerConfigStore.ResolveEffective();
        if (_embeddedWebServer is { IsRunning: true })
        {
            SrvHostBox.Text = _embeddedWebServer.BindHost;
            SrvPortBox.Text = _embeddedWebServer.BoundPort.ToString(CultureInfo.InvariantCulture);
            UpdateWebServerUiState();
        }
        else
        {
            SrvHostBox.Text = cfg.Host;
            SrvPortBox.Text = cfg.Port.ToString(CultureInfo.InvariantCulture);
            SrvApiKeyBox.Text = cfg.ApiKey ?? string.Empty;
            SrvStatusBox.Text = $"Stopped.\nConfig file: {ServerConfigStore.GetDefaultConfigPath()}";
        }

        int matchIdx = -1;
        for (int i = 0; i < _detectedInterfaces.Count; i++)
        {
            if (_detectedInterfaces[i].Address.Equals(SrvHostBox.Text.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                matchIdx = i;
                break;
            }
        }
        SrvInterfaceBox.SelectedIndex = matchIdx;
        WebServerModal.Visibility = Visibility.Visible;
    }

    private void CloseWebServerModal_Click(object sender, RoutedEventArgs e) =>
        WebServerModal.Visibility = Visibility.Collapsed;

    private void SrvInterface_Changed(object sender, SelectionChangedEventArgs e)
    {
        int idx = SrvInterfaceBox.SelectedIndex;
        if (idx >= 0 && idx < _detectedInterfaces.Count)
        {
            SrvHostBox.Text = _detectedInterfaces[idx].Address;
            if (!ServerConfigStore.IsLoopbackHost(_detectedInterfaces[idx].Address) && string.IsNullOrWhiteSpace(SrvApiKeyBox.Text))
            {
                SrvApiKeyBox.Text = ServerConfigStore.GenerateSecureApiKey();
            }
        }
    }

    private void GenerateSrvKey_Click(object sender, RoutedEventArgs e)
    {
        SrvApiKeyBox.Text = ServerConfigStore.GenerateSecureApiKey();
        StatusText.Text = "Generated a fresh 256-bit Bearer API key.";
    }

    private LoraForgeServerConfig ReadWebServerConfigFromUi()
    {
        string host = string.IsNullOrWhiteSpace(SrvHostBox.Text) ? "127.0.0.1" : SrvHostBox.Text.Trim();
        _ = ServerConfigStore.ResolveBindAddress(host);
        if (!int.TryParse(SrvPortBox.Text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int port) || port is < 1 or > 65535)
        {
            throw new ArgumentException("Port must be a number between 1 and 65535.");
        }
        string? apiKey = string.IsNullOrWhiteSpace(SrvApiKeyBox.Text) ? null : SrvApiKeyBox.Text.Trim();
        return new LoraForgeServerConfig
        {
            Host = host,
            Port = port,
            ApiKey = apiKey
        };
    }

    private void SaveWebServerConfig_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            LoraForgeServerConfig cfg = ReadWebServerConfigFromUi();
            if (!ServerConfigStore.IsLoopbackHost(cfg.Host) && string.IsNullOrWhiteSpace(cfg.ApiKey))
            {
                throw new InvalidOperationException($"Binding non-loopback address '{cfg.Host}' requires a Bearer API key. Click 'Generate Key' first.");
            }
            string path = ServerConfigStore.Save(cfg);
            SrvStatusBox.Text = $"Saved network settings ({cfg.Host}:{cfg.Port}) -> {path}";
            StatusText.Text = $"Saved Web UI server settings ({cfg.Host}:{cfg.Port}).";
        }
        catch (Exception ex)
        {
            SrvStatusBox.Text = $"Config error: {ex.Message}";
        }
    }

    private async void ToggleWebServer_Click(object sender, RoutedEventArgs e)
    {
        if (_embeddedWebServer is { IsRunning: true })
        {
            SrvStartStopBtn.IsEnabled = false;
            try
            {
                await _embeddedWebServer.StopAsync();
                _embeddedWebServer.Dispose();
                _embeddedWebServer = null;
                UpdateWebServerUiState();
                SrvStatusBox.Text = "Headless Web Studio server stopped.";
                StatusText.Text = "Headless Web Studio server stopped.";
            }
            finally
            {
                SrvStartStopBtn.IsEnabled = true;
            }
            return;
        }

        try
        {
            LoraForgeServerConfig cfg = ReadWebServerConfigFromUi();
            if (!ServerConfigStore.IsLoopbackHost(cfg.Host) && string.IsNullOrWhiteSpace(cfg.ApiKey))
            {
                throw new InvalidOperationException($"Binding non-loopback address '{cfg.Host}' requires a Bearer API key. Click 'Generate Key' first.");
            }
            ServerConfigStore.Save(cfg);

            var srv = new LoraForgeApiServer(new LoraForgeApiServerOptions
            {
                Host = cfg.Host,
                Port = cfg.Port,
                ApiKey = cfg.ApiKey
            });
            srv.Start();
            _embeddedWebServer = srv;
            UpdateWebServerUiState();
            StatusText.Text = $"Headless Web Studio live at {srv.BaseUrl}/";
        }
        catch (Exception ex)
        {
            SrvStatusBox.Text = $"Failed to start server:\n{ex.Message}";
            StatusText.Text = $"Web UI server error: {ex.Message}";
        }
    }

    private void UpdateWebServerUiState()
    {
        bool live = _embeddedWebServer is { IsRunning: true };
        WebServerDot.Fill = new SolidColorBrush(live ? Color.FromRgb(16, 185, 129) : Color.FromRgb(100, 116, 139));
        WebServerBtnLabel.Text = live ? $"Web UI :{_embeddedWebServer!.BoundPort}" : "Web UI Server";
        SrvStartStopBtn.Content = live ? "Stop Server" : "Start Server";
        SrvOpenBrowserBtn.IsEnabled = live;
        SrvHostBox.IsEnabled = !live;
        SrvPortBox.IsEnabled = !live;
        SrvInterfaceBox.IsEnabled = !live;
        if (live)
        {
            var sb = new StringBuilder();
            sb.AppendLine($"ONLINE ({_embeddedWebServer!.BindHost}:{_embeddedWebServer.BoundPort})");
            foreach (string url in _embeddedWebServer.GetReachableUrls())
            {
                sb.AppendLine($"  {url}");
            }
            SrvStatusBox.Text = sb.ToString().TrimEnd();
        }
    }

    private void OpenWebUiBrowser_Click(object sender, RoutedEventArgs e)
    {
        if (_embeddedWebServer is not { IsRunning: true }) return;
        try
        {
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo
            {
                FileName = $"{_embeddedWebServer.BaseUrl}/",
                UseShellExecute = true
            });
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Could not open browser: {ex.Message}";
        }
    }

    private void CancelActiveOp_Click(object sender, RoutedEventArgs e)
    {
        _activeCts?.Cancel();
        StatusText.Text = "Cancelling active operation...";
    }

    private void NavChanged(object sender, RoutedEventArgs e)
    {
        if (!_isLoaded) return;
        ViewScan.Visibility = NavScan.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        ViewPrep.Visibility = NavPrep.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        ViewTags.Visibility = NavTags.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        ViewEmit.Visibility = NavEmit.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        ViewInspect.Visibility = NavInspect.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        ViewVideo.Visibility = NavVideo.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;

        // First-time-user polish: auto-analyze tags when opening Tab 3 with an active dataset directory.
        if (NavTags.IsChecked == true && _lastTagReport is null)
        {
            string candidate = !string.IsNullOrWhiteSpace(TagDirBox.Text) ? TagDirBox.Text.Trim() : ScanDirBox.Text.Trim();
            if (!string.IsNullOrWhiteSpace(candidate) && Directory.Exists(candidate))
            {
                AnalyzeTags_Click(this, new RoutedEventArgs());
            }
        }
    }

    private void Window_Drop(object sender, DragEventArgs e)
    {
        if (!e.Data.GetDataPresent(DataFormats.FileDrop)) return;
        string[]? items = e.Data.GetData(DataFormats.FileDrop) as string[];
        if (items is null || items.Length == 0) return;

        string target = items[0];
        if (Directory.Exists(target))
        {
            ScanDirBox.Text = target;
            NavScan.IsChecked = true;
            _ = ExecuteScanAsync(target);
        }
        else if (target.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            InspectPathBox.Text = target;
            NavInspect.IsChecked = true;
            InspectAdapter(target);
        }
        else if (target.EndsWith(".loraforge.json", StringComparison.OrdinalIgnoreCase))
        {
            LoadProjectFromPath(target);
        }
    }

    private void BrowseScanDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Candidate Dataset Directory" };
        if (dlg.ShowDialog() == true)
        {
            ScanDirBox.Text = dlg.FolderName;
            PrepOutDirBox.Text = Path.Combine(dlg.FolderName, "_lora_forge_staged");
            if (string.IsNullOrWhiteSpace(CapTargetDirBox.Text))
            {
                CapTargetDirBox.Text = dlg.FolderName;
            }
        }
    }

    private async void RunScan_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(ScanDirBox.Text))
        {
            StatusText.Text = "Select or drop a dataset folder first.";
            return;
        }
        await ExecuteScanAsync(ScanDirBox.Text.Trim());
    }

    private async Task ExecuteScanAsync(string rootDir)
    {
        _activeCts?.Cancel();
        _activeCts = new CancellationTokenSource();
        var ct = _activeCts.Token;

        ScanBtn.IsEnabled = false;
        ScanCancelBtn.IsEnabled = true;
        SetGlobalProgress(true, indeterminate: true);
        bool isNet = StorageBrowser.IsNetworkPath(rootDir);
        string? remoteTarget = isNet ? StorageBrowser.TryResolveRemoteTarget(rootDir) : null;
        StatusText.Text = isNet
            ? $"Scanning network storage {rootDir}{(remoteTarget is not null && !remoteTarget.Equals(rootDir, StringComparison.OrdinalIgnoreCase) ? $" ({remoteTarget})" : "")} (NAS-safe concurrency)..."
            : $"Scanning {rootDir}...";

        int targetRes = int.TryParse((ScanTargetResBox.SelectedItem as ComboBoxItem)?.Content?.ToString(), out int r) ? r : 512;
        int minSide = int.TryParse(ScanMinSideBox.Text, out int ms) ? ms : 384;
        double maxAr = double.TryParse(ScanMaxAspectBox.Text, CultureInfo.InvariantCulture, out double ar) ? ar : 2.2;
        bool hash = ScanHashCheck.IsChecked == true;
        bool nearDupe = ScanNearDupeCheck.IsChecked == true;
        bool useIndex = ScanUseIndexCheck.IsChecked == true;

        var opts = new DatasetScanOptions
        {
            TargetResolution = targetRes,
            MinShortSide = minSide,
            MaxAspectRatio = maxAr,
            ComputeContentHashes = hash,
            ComputePerceptualHashes = nearDupe,
            UsePersistentIndex = useIndex
        };

        var progress = new Progress<int>(cnt => StatusText.Text = $"Scanned {cnt:N0} files...");

        try
        {
            var report = await Task.Run(() => DatasetScanner.Scan(rootDir, opts, progress, ct, WicPerceptualHasher.ComputeDHash64), ct);
            _lastReport = report;
            BindAuditReport(report);
            string cacheNote = opts.UsePersistentIndex
                ? $" | Index: {report.IndexCacheHits:N0} cached / {report.IndexCacheMisses:N0} hashed"
                : string.Empty;
            StatusText.Text = $"Scan complete: {report.CuratedCleanCount:N0} clean candidates out of {report.TotalFiles:N0} files ({LoraForge.Core.Program.FormatSize(report.CleanBytes)}){cacheNote}.";
        }
        catch (OperationCanceledException)
        {
            StatusText.Text = "Dataset scan cancelled.";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Scan error: {ex.Message}";
            MessageBox.Show(ex.Message, "Scan Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            ScanBtn.IsEnabled = true;
            ScanCancelBtn.IsEnabled = false;
            SetGlobalProgress(false);
        }
    }

    private void BindAuditReport(DatasetAuditReport report)
    {
        KpiClean.Text = report.CuratedCleanCount.ToString("N0");
        KpiDupes.Text = report.NearDuplicateCount > 0
            ? $"{report.DuplicateCount:N0} + {report.NearDuplicateCount:N0} near"
            : report.DuplicateCount.ToString("N0");
        KpiAnim.Text = report.AnimatedOrVideoCount.ToString("N0");
        KpiOutliers.Text = $"{report.LowResCount + report.ExtremeAspectCount:N0}";
        KpiCaptions.Text = $"{report.ImagesWithCaptions:N0} / {report.StaticImageCount:N0}";

        SideStatClean.Text = $"Clean: {report.CuratedCleanCount:N0}";
        SideStatTotal.Text = $"Total: {report.TotalFiles:N0} ({LoraForge.Core.Program.FormatSize(report.TotalBytes)})";
        SideStatSkipped.Text = $"Flagged: {report.TotalFiles - report.CuratedCleanCount:N0}";

        var sb = new StringBuilder();
        sb.AppendLine("TOP ASPECT BUCKETS:");
        foreach (var kv in report.BucketCounts.OrderByDescending(k => k.Value).Take(14))
        {
            sb.AppendLine($"  {kv.Key,-10} : {kv.Value,6:N0}");
        }
        sb.AppendLine("\nCLEAN IMAGES BY SUBFOLDER:");
        foreach (var kv in report.SubfolderCleanCounts.OrderByDescending(k => k.Value))
        {
            sb.AppendLine($"  {kv.Key}: {kv.Value:N0}");
        }
        sb.AppendLine("\nEXTENSIONS:");
        foreach (var kv in report.ExtensionCounts.OrderByDescending(k => k.Value))
        {
            sb.AppendLine($"  {kv.Key,-8} : {kv.Value,6:N0}");
        }
        BucketsSummaryBox.Text = sb.ToString();

        _allGridRows = report.Entries
            .Select(e => new EntryGridRow(
                e.FullPath,
                e.RelativePath,
                e.Kind,
                e.Width > 0 ? $"{e.Width}x{e.Height}" : "—",
                e.BucketLabel ?? "—",
                e.Flags,
                e.HasCaption,
                e.CaptionPreview ?? string.Empty))
            .ToList();

        ApplyEntriesFilter();

        EmitImagesBox.Text = Math.Max(1, report.CuratedCleanCount).ToString();
        if (string.IsNullOrWhiteSpace(PrepOutDirBox.Text))
        {
            PrepOutDirBox.Text = Path.Combine(report.RootDirectory, "_lora_forge_staged");
        }
        if (string.IsNullOrWhiteSpace(CapTargetDirBox.Text))
        {
            CapTargetDirBox.Text = report.RootDirectory;
        }
        if (string.IsNullOrWhiteSpace(TagDirBox.Text))
        {
            TagDirBox.Text = report.RootDirectory;
        }
        if (string.IsNullOrWhiteSpace(EmitCpuDataDirBox.Text))
        {
            EmitCpuDataDirBox.Text = report.RootDirectory;
        }
        RefreshEmitPreview();
    }

    private void EntryFilter_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (_isLoaded) ApplyEntriesFilter();
    }

    private void EntrySearch_Changed(object sender, TextChangedEventArgs e)
    {
        if (_isLoaded) ApplyEntriesFilter();
    }

    private void ApplyEntriesFilter()
    {
        if (_allGridRows.Count == 0)
        {
            EntriesGrid.ItemsSource = null;
            EntryCountLbl.Text = "0 rows";
            return;
        }

        int mode = EntryFilterBox.SelectedIndex;
        string q = EntrySearchBox.Text.Trim();

        IEnumerable<EntryGridRow> filtered = _allGridRows;
        filtered = mode switch
        {
            1 => filtered.Where(r => r.Kind == MediaKind.StaticImage && r.Flags == ExclusionFlags.None),
            2 => filtered.Where(r => r.Flags != ExclusionFlags.None),
            3 => filtered.Where(r => r.Flags.HasFlag(ExclusionFlags.DuplicateHash) || r.Flags.HasFlag(ExclusionFlags.NearDuplicate)),
            4 => filtered.Where(r => r.Kind == MediaKind.StaticImage && !r.HasCaption),
            5 => filtered.Where(r => r.Kind == MediaKind.StaticImage && r.HasCaption),
            _ => filtered
        };

        if (!string.IsNullOrEmpty(q))
        {
            filtered = filtered.Where(r =>
                r.RelativePath.Contains(q, StringComparison.OrdinalIgnoreCase) ||
                r.CaptionPreview.Contains(q, StringComparison.OrdinalIgnoreCase));
        }

        var list = filtered.ToList();
        EntriesGrid.ItemsSource = list;
        EntryCountLbl.Text = $"{list.Count:N0} / {_allGridRows.Count:N0}";
    }

    private void EntriesGrid_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (EntriesGrid.SelectedItem is not EntryGridRow row)
        {
            _selectedRow = null;
            PreviewImage.Source = null;
            PreviewCaptionBox.Text = string.Empty;
            SaveCaptionBtn.IsEnabled = false;
            return;
        }

        _selectedRow = row;
        if (row.Kind != MediaKind.StaticImage || !File.Exists(row.FullPath))
        {
            PreviewImage.Source = null;
            PreviewMetaText.Text = $"{row.RelativePath}\nKind: {row.Kind} | Flags: {row.Flags}";
            PreviewCaptionBox.Text = string.Empty;
            SaveCaptionBtn.IsEnabled = false;
            return;
        }

        try
        {
            var bmp = new BitmapImage();
            bmp.BeginInit();
            bmp.CacheOption = BitmapCacheOption.OnLoad;
            bmp.DecodePixelWidth = 360;
            bmp.UriSource = new Uri(row.FullPath, UriKind.Absolute);
            bmp.EndInit();
            bmp.Freeze();
            PreviewImage.Source = bmp;
        }
        catch
        {
            PreviewImage.Source = null;
        }

        PreviewMetaText.Text = $"{row.RelativePath}\n{row.DimsDisplay} -> Bucket {row.BucketLabel} | Flags: {row.Flags}";
        string txtPath = Path.ChangeExtension(row.FullPath, ".txt");
        string capPath = Path.ChangeExtension(row.FullPath, ".caption");
        if (File.Exists(txtPath))
        {
            PreviewCaptionBox.Text = File.ReadAllText(txtPath);
        }
        else if (File.Exists(capPath))
        {
            PreviewCaptionBox.Text = File.ReadAllText(capPath);
        }
        else
        {
            PreviewCaptionBox.Text = string.Empty;
        }
        SaveCaptionBtn.IsEnabled = true;
    }

    private void SaveCaption_Click(object sender, RoutedEventArgs e)
    {
        if (_selectedRow is null || _selectedRow.Kind != MediaKind.StaticImage) return;
        string txtPath = Path.ChangeExtension(_selectedRow.FullPath, ".txt");
        string content = PreviewCaptionBox.Text.Trim();
        try
        {
            File.WriteAllText(txtPath, content, Utf8NoBom);
            string preview = content.Length <= 120 ? content : content[..117] + "...";
            int idx = _allGridRows.FindIndex(r => r.FullPath.Equals(_selectedRow.FullPath, StringComparison.OrdinalIgnoreCase));
            if (idx >= 0)
            {
                _allGridRows[idx] = _allGridRows[idx] with { HasCaption = !string.IsNullOrWhiteSpace(content), CaptionPreview = preview };
            }
            StatusText.Text = $"Saved caption sidecar: {Path.GetFileName(txtPath)}";
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Save Caption Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void BrowsePrepOutDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Staging Output Directory" };
        if (dlg.ShowDialog() == true) PrepOutDirBox.Text = dlg.FolderName;
    }

    private void PrepTrigger_Changed(object sender, TextChangedEventArgs e)
    {
        if (!_isLoaded || _syncingTrigger) return;
        _syncingTrigger = true;
        EmitTriggerBox.Text = PrepTriggerBox.Text;
        _syncingTrigger = false;
        RefreshEmitPreview();
    }

    private async void DryRunPrep_Click(object sender, RoutedEventArgs e) => await RunPrepAsync(dryRun: true);
    private async void ExportPrep_Click(object sender, RoutedEventArgs e) => await RunPrepAsync(dryRun: false);

    private async Task RunPrepAsync(bool dryRun)
    {
        if (_lastReport is null)
        {
            PrepLogBox.Text = "Scan a source dataset folder first in tab '1. Dataset Scanner'.";
            return;
        }
        if (string.IsNullOrWhiteSpace(PrepOutDirBox.Text))
        {
            PrepLogBox.Text = "Specify a target output directory.";
            return;
        }

        _activeCts?.Cancel();
        _activeCts = new CancellationTokenSource();
        var ct = _activeCts.Token;

        DryRunPrepBtn.IsEnabled = false;
        ExportPrepBtn.IsEnabled = false;
        PrepCancelBtn.IsEnabled = true;

        var opts = new DatasetPrepOptions
        {
            SourceDirectory = _lastReport.RootDirectory,
            OutputDirectory = PrepOutDirBox.Text.Trim(),
            TriggerWord = PrepTriggerBox.Text.Trim(),
            Repeats = int.TryParse(PrepRepeatsBox.Text, out int rep) ? Math.Max(1, rep) : 5,
            UseKohyaFolderLayout = PrepLayoutBox.SelectedIndex == 0,
            HardlinkWhenPossible = PrepHardlink.IsChecked == true,
            PreserveExistingCaptions = PrepPreserveCaptions.IsChecked == true,
            NormalizeSubfolderTags = PrepSubfolderTags.IsChecked == true,
            DefaultFallbackTags = PrepFallbackTagsBox.Text.Trim(),
            IncludeLowResolution = PrepIncludeLowRes.IsChecked == true,
            IncludeExtremeAspect = PrepIncludeAspect.IsChecked == true,
            IncludeDuplicates = PrepIncludeDupes.IsChecked == true,
            DryRun = dryRun
        };

        var report = _lastReport;
        var progress = new Progress<int>(n => StatusText.Text = dryRun ? $"Previewing {n:N0} items..." : $"Staged {n:N0} images...");

        try
        {
            var summary = await Task.Run(() => DatasetPrepEngine.Prepare(report, opts, progress, ct), ct);
            PrepLogBox.Text = $"""
                {(summary.DryRun ? "[DRY RUN PREVIEW]" : "[EXPORT COMPLETE]")}
                Destination       : {summary.OutputTrainDirectory}
                Exported Images   : {summary.ExportedImages:N0} ({LoraForge.Core.Program.FormatSize(summary.ExportedBytes)})
                Link / Copy Split : Hardlinked {summary.HardlinkedImages:N0} | Copied {summary.CopiedImages:N0}
                Captions Preserved: {summary.CaptionsPreserved:N0}
                Captions Created  : {summary.CaptionsWritten:N0}
                Outliers Excluded : {summary.SkippedFiles:N0}
                JSONL Manifest    : {summary.ManifestPath}
                """;

            if (!summary.DryRun)
            {
                CapTargetDirBox.Text = summary.OutputTrainDirectory;
                TagDirBox.Text = summary.OutputTrainDirectory;
            }
            EmitImagesBox.Text = Math.Max(1, summary.ExportedImages).ToString();
            EmitRepeatsBox.Text = opts.Repeats.ToString();
            RefreshEmitPreview();
            StatusText.Text = summary.DryRun
                ? $"Dry run: {summary.ExportedImages:N0} images queued for staging."
                : $"Staged {summary.ExportedImages:N0} curated images ({summary.HardlinkedImages:N0} hardlinked) to {summary.OutputTrainDirectory}.";
        }
        catch (OperationCanceledException)
        {
            PrepLogBox.AppendText("\n[Cancelled by user]");
            StatusText.Text = "Staging cancelled.";
        }
        catch (Exception ex)
        {
            PrepLogBox.Text = $"Prep error: {ex.Message}";
            StatusText.Text = $"Prep error: {ex.Message}";
        }
        finally
        {
            DryRunPrepBtn.IsEnabled = true;
            ExportPrepBtn.IsEnabled = true;
            PrepCancelBtn.IsEnabled = false;
        }
    }

    private async void RunAutoCaption_Click(object sender, RoutedEventArgs e)
    {
        string targetDir = !string.IsNullOrWhiteSpace(CapTargetDirBox.Text)
            ? CapTargetDirBox.Text.Trim()
            : ScanDirBox.Text.Trim();

        if (string.IsNullOrWhiteSpace(targetDir) || !Directory.Exists(targetDir))
        {
            PrepLogBox.Text = "Specify a valid dataset directory for auto-captioning first.";
            return;
        }

        _activeCts?.Cancel();
        _activeCts = new CancellationTokenSource();
        var ct = _activeCts.Token;

        RunAutoCaptionBtn.IsEnabled = false;
        TestCaptionBtn.IsEnabled = false;
        CapCancelBtn.IsEnabled = true;
        SetGlobalProgress(true, indeterminate: true);

        var opts = BuildAutoCaptionOptions(targetDir);
        var sw = System.Diagnostics.Stopwatch.StartNew();

        if (opts.Engine == CaptionEngine.Wd14Onnx)
        {
            PrepLogBox.Text = $"[AUTO-CAPTION STARTED — LOCAL WD14 ONNX]\nDirectory : {targetDir}\nModel     : {Wd14Tagger.ResolveModelId(opts.Wd14ModelId)} | Threshold={opts.Wd14Threshold:0.00} | Char={opts.Wd14CharacterThreshold:0.00} | Trigger='{opts.TriggerWord}'\nInitializing...\n";
        }
        else
        {
            string gemmaWarn = !AutoCaptioner.IsOpenAiCompatibleEndpoint(opts.EndpointUrl) &&
                               opts.ModelName.Contains("gemma4", StringComparison.OrdinalIgnoreCase)
                ? "[WARN] Ollama 0.40.x CPU runner has a known Gemma 4 mtmd vision spatial bug; prefer Local WD14 ONNX, Qwen-VL, or a standalone llama-server /v1 endpoint.\n"
                : "";
            PrepLogBox.Text = $"[AUTO-CAPTION STARTED — VISION LLM]\n{gemmaWarn}Directory : {targetDir}\nEndpoint  : {opts.EndpointUrl} ({opts.ModelName}) | Style={opts.Style} | MaxEdge={opts.MaxVisionEdge}px, num_ctx={opts.OllamaNumCtx}\nScanning images...\n";
        }

        int loggedLive = 0;
        int processedInRun = 0;
        System.Diagnostics.Stopwatch? rateSw = null;
        var progress = new Progress<(int Done, int Total, string File)>(p =>
        {
            if (p.Total <= 0)
            {
                StatusText.Text = p.File;
                PrepLogBox.AppendText($"  {p.File}\n");
                PrepLogBox.ScrollToEnd();
                return;
            }

            bool isSkip = p.File.StartsWith("[skip]", StringComparison.Ordinal);
            if (!isSkip)
            {
                rateSw ??= System.Diagnostics.Stopwatch.StartNew();
                processedInRun++;
            }

            string rateSuffix = "";
            if (rateSw is not null && processedInRun >= 2 && rateSw.Elapsed.TotalSeconds > 0.5)
            {
                double rate = processedInRun / rateSw.Elapsed.TotalSeconds;
                double remSec = Math.Max(0, (p.Total - p.Done) / Math.Max(rate, 0.001));
                rateSuffix = $" ({rate:F1} img/s, ETA ~{TimeSpan.FromSeconds(remSec):hh\\:mm\\:ss})";
            }

            SetGlobalProgress(true, indeterminate: false, percent: (double)p.Done * 100.0 / Math.Max(1, p.Total));
            StatusText.Text = $"Auto-captioning {p.Done:N0} / {p.Total:N0}{rateSuffix}: {p.File}";
            if (!isSkip && (loggedLive < 60 || p.Done % 100 == 0 || p.Done == p.Total))
            {
                loggedLive++;
                PrepLogBox.AppendText($"  [{p.Done}/{p.Total}] {p.File}\n");
                PrepLogBox.ScrollToEnd();
            }
        });

        try
        {
            AutoCaptionSummary summary = opts.Engine == CaptionEngine.Wd14Onnx
                ? await Task.Run(
                    () => Wd14Tagger.TagDirectoryAsync(
                        opts,
                        progress,
                        ct,
                        perceptualHashProvider: WicPerceptualHasher.ComputeDHash64),
                    ct)
                : await Task.Run(
                    () => AutoCaptioner.CaptionDirectoryAsync(
                        opts,
                        progress,
                        ct,
                        imagePreprocessor: WicPerceptualHasher.PrepareVisionJpeg,
                        perceptualHashProvider: WicPerceptualHasher.ComputeDHash64),
                    ct);

            sw.Stop();
            var sb = new StringBuilder(PrepLogBox.Text);
            sb.AppendLine();
            if (!string.IsNullOrWhiteSpace(summary.ResolvedModelName))
            {
                sb.AppendLine($"Resolved Model : {summary.ResolvedModelName}");
            }
            if (!string.IsNullOrWhiteSpace(summary.AbortedReason))
            {
                sb.AppendLine($"[STOPPED EARLY] {summary.AbortedReason}");
            }
            sb.AppendLine($"Elapsed        : {sw.Elapsed:hh\\:mm\\:ss}");
            sb.AppendLine($"Total Images   : {summary.TotalImages:N0} (Skipped Dupes: {summary.SkippedDuplicateCount:N0} | Index Hits: {summary.IndexCacheHits:N0})");
            sb.AppendLine($"Captioned      : {summary.CaptionedCount:N0}");
            sb.AppendLine($"Skipped        : {summary.SkippedExistingCount:N0}");
            sb.AppendLine($"Refused (safe) : {summary.RefusedCount:N0}");
            sb.AppendLine($"Failed         : {summary.FailedCount:N0}");
            sb.AppendLine($"JSONL Synced   : {(summary.MetadataJsonlSynced ? "Yes" : "N/A")}");
            foreach (string err in summary.Errors.Take(15))
            {
                sb.AppendLine($"  ERR: {err}");
            }
            PrepLogBox.Text = sb.ToString();
            PrepLogBox.ScrollToEnd();
            StatusText.Text = !string.IsNullOrWhiteSpace(summary.AbortedReason)
                ? $"Auto-caption stopped early: {summary.AbortedReason}"
                : $"Auto-caption complete in {sw.Elapsed:hh\\:mm\\:ss}: {summary.CaptionedCount:N0} written, {summary.SkippedDuplicateCount:N0} dupes skipped, {summary.RefusedCount:N0} refused, {summary.FailedCount:N0} failed.";
        }
        catch (OperationCanceledException)
        {
            PrepLogBox.AppendText("\n[Auto-caption cancelled by user]");
            StatusText.Text = "Auto-captioning cancelled.";
        }
        catch (Exception ex)
        {
            PrepLogBox.AppendText($"\n[Auto-caption error] {ex.Message}");
            StatusText.Text = $"Auto-caption error: {ex.Message}";
        }
        finally
        {
            RunAutoCaptionBtn.IsEnabled = true;
            TestCaptionBtn.IsEnabled = true;
            CapCancelBtn.IsEnabled = false;
            SetGlobalProgress(false);
        }
    }

    private CaptionEngine GetSelectedCaptionEngine() => CapEngineBox.SelectedIndex == 0
        ? CaptionEngine.Wd14Onnx
        : CaptionEngine.VisionLlm;

    private void CapEngine_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_isLoaded) return;
        UpdateCaptionEnginePanels();
    }

    private void UpdateCaptionEnginePanels()
    {
        bool isWd14 = GetSelectedCaptionEngine() == CaptionEngine.Wd14Onnx;
        Wd14SettingsPanel.Visibility = isWd14 ? Visibility.Visible : Visibility.Collapsed;
        VlmSettingsPanel.Visibility = isWd14 ? Visibility.Collapsed : Visibility.Visible;
    }

    private CaptionStyle GetSelectedCaptionStyle() => CapStyleBox.SelectedIndex switch
    {
        1 => CaptionStyle.NaturalLanguage,
        2 => CaptionStyle.ConceptFocus,
        _ => CaptionStyle.BooruTags
    };

    private AutoCaptionOptions BuildAutoCaptionOptions(string targetDir)
    {
        var style = GetSelectedCaptionStyle();
        string prompt = string.IsNullOrWhiteSpace(CapPromptBox.Text)
            ? AutoCaptioner.GetPresetPrompt(style)
            : CapPromptBox.Text.Trim();

        string wd14Model = (CapWd14ModelBox.SelectedItem as ComboBoxItem)?.Content?.ToString()
            ?? Wd14Tagger.DefaultModelId;
        double wd14Thresh = double.TryParse(CapWd14ThresholdBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double th)
            ? Math.Clamp(th, 0.05, 0.99) : 0.35;
        double wd14CharThresh = double.TryParse(CapWd14CharThresholdBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double cth)
            ? Math.Clamp(cth, 0.05, 0.99) : 0.75;
        int maxTags = int.TryParse(CapMaxTagsBox.Text, out int mt) ? Math.Clamp(mt, 5, 120) : 45;

        return new AutoCaptionOptions
        {
            DatasetDirectory = targetDir,
            Engine = GetSelectedCaptionEngine(),
            EndpointUrl = CapEndpointBox.Text.Trim(),
            ModelName = CapModelBox.Text.Trim(),
            ApiKey = CapApiKeyBox.Text.Trim(),
            TriggerWord = PrepTriggerBox.Text.Trim(),
            Style = style,
            Prompt = prompt,
            Wd14ModelId = wd14Model,
            Wd14Threshold = wd14Thresh,
            Wd14CharacterThreshold = wd14CharThresh,
            Wd14IncludeRating = CapWd14RatingCheck.IsChecked == true,
            Wd14ExcludeTags = CapWd14ExcludeBox.Text.Trim(),
            MaxTagCount = maxTags,
            MaxConcurrency = int.TryParse(CapConcurrencyBox.Text, out int c) ? Math.Clamp(c, 1, 16) : 1,
            MaxImages = int.TryParse(CapMaxBox.Text, out int mx) ? Math.Max(0, mx) : 0,
            OverwriteExisting = CapOverwriteCheck.IsChecked == true,
            SkipDuplicates = CapSkipDupesCheck.IsChecked == true,
            SkipNearDuplicates = CapSkipNearDupesCheck.IsChecked == true,
            UsePersistentIndex = ScanUseIndexCheck.IsChecked == true,
            RejectRefusals = CapRejectRefusalsCheck.IsChecked == true
        };
    }

    private void CapStyle_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_isLoaded) return;
        CapPromptBox.Text = AutoCaptioner.GetPresetPrompt(GetSelectedCaptionStyle());
    }

    private async void TestSingleCaption_Click(object sender, RoutedEventArgs e)
    {
        string targetDir = !string.IsNullOrWhiteSpace(CapTargetDirBox.Text)
            ? CapTargetDirBox.Text.Trim()
            : ScanDirBox.Text.Trim();

        string? sampleImage = null;
        if (_selectedRow is not null && _selectedRow.Kind == MediaKind.StaticImage && File.Exists(_selectedRow.FullPath))
        {
            sampleImage = _selectedRow.FullPath;
        }
        else if (!string.IsNullOrWhiteSpace(targetDir) && Directory.Exists(targetDir))
        {
            sampleImage = await Task.Run(() => Directory.EnumerateFiles(targetDir, "*", SearchOption.AllDirectories)
                .FirstOrDefault(f => ImageHeaderParser.ParseFile(f).Kind == MediaKind.StaticImage));
        }

        if (string.IsNullOrEmpty(sampleImage))
        {
            var dlg = new OpenFileDialog { Filter = "Images (*.png;*.jpg;*.jpeg;*.webp;*.bmp)|*.png;*.jpg;*.jpeg;*.webp;*.bmp" };
            if (dlg.ShowDialog() == true) sampleImage = dlg.FileName;
        }
        if (string.IsNullOrEmpty(sampleImage)) return;

        _activeCts?.Cancel();
        _activeCts = new CancellationTokenSource();
        var ct = _activeCts.Token;

        TestCaptionBtn.IsEnabled = false;
        RunAutoCaptionBtn.IsEnabled = false;
        CapCancelBtn.IsEnabled = true;

        var opts = BuildAutoCaptionOptions(Path.GetDirectoryName(sampleImage) ?? ".");
        string engineDesc = opts.Engine == CaptionEngine.Wd14Onnx
            ? $"Local WD14 ONNX ({Wd14Tagger.ResolveModelId(opts.Wd14ModelId)} | th={opts.Wd14Threshold:0.00})"
            : $"{opts.EndpointUrl} ({opts.ModelName}) | Style={opts.Style}";

        PrepLogBox.Text = $"[SINGLE-IMAGE CAPTION TEST (non-destructive)]\nImage  : {sampleImage}\nEngine : {engineDesc}\nRunning...\n";
        StatusText.Text = $"Testing caption on {Path.GetFileName(sampleImage)}...";

        var statusProgress = new Progress<string>(msg =>
        {
            StatusText.Text = msg;
            PrepLogBox.AppendText($"  {msg}\n");
            PrepLogBox.ScrollToEnd();
        });

        try
        {
            SingleCaptionTestResult res = opts.Engine == CaptionEngine.Wd14Onnx
                ? await Task.Run(() => Wd14Tagger.TestSingleImageAsync(sampleImage, opts, statusProgress, ct), ct)
                : await Task.Run(() => AutoCaptioner.TestSingleImageAsync(sampleImage, opts, ct, imagePreprocessor: WicPerceptualHasher.PrepareVisionJpeg), ct);

            PrepLogBox.Text = $"""
                [SINGLE-IMAGE CAPTION TEST COMPLETE]
                Image        : {res.ImagePath}
                Model        : {res.ResolvedModelName}
                Latency      : {res.ElapsedMilliseconds / 1000.0:0.00}s
                Refusal Flag : {(res.WasRefusal ? "YES (would be rejected)" : "No")}

                --- NORMALIZED CAPTION (what gets written to .txt) ---
                {(string.IsNullOrEmpty(res.NormalizedCaption) ? "(rejected / empty)" : res.NormalizedCaption)}

                --- RAW MODEL / TAGGER OUTPUT ---
                {res.RawOutput}
                """;
            StatusText.Text = res.WasRefusal
                ? $"Test image was REFUSED by {res.ResolvedModelName} ({res.ElapsedMilliseconds / 1000.0:0.0}s) — try WD14 or another model."
                : $"Test caption succeeded on {res.ResolvedModelName} in {res.ElapsedMilliseconds / 1000.0:0.00}s.";
        }
        catch (OperationCanceledException)
        {
            PrepLogBox.AppendText("\n[Cancelled]");
            StatusText.Text = "Single-image caption test cancelled.";
        }
        catch (Exception ex)
        {
            PrepLogBox.AppendText($"\n[Test Error] {ex.Message}");
            StatusText.Text = $"Caption test error: {ex.Message}";
        }
        finally
        {
            TestCaptionBtn.IsEnabled = true;
            RunAutoCaptionBtn.IsEnabled = true;
            CapCancelBtn.IsEnabled = false;
        }
    }

    private async void DetectCapModels_Click(object sender, RoutedEventArgs e)
    {
        await AutoDetectCaptionModelsAsync(silent: false);
    }

    private async Task AutoDetectCaptionModelsAsync(bool silent)
    {
        DetectCapModelsBtn.IsEnabled = false;
        string endpoint = CapEndpointBox.Text.Trim();
        if (!silent)
        {
            StatusText.Text = $"Querying available vision models on {endpoint}...";
        }

        try
        {
            var models = await AutoCaptioner.ListModelsAsync(endpoint, CapApiKeyBox.Text.Trim());
            CapDetectedModelsBox.ItemsSource = models;
            if (models.Count > 0)
            {
                string current = CapModelBox.Text.Trim();
                bool needsAutoPick = string.IsNullOrWhiteSpace(current)
                    || current.Equals("auto", StringComparison.OrdinalIgnoreCase)
                    || !models.Contains(current, StringComparer.OrdinalIgnoreCase);

                if (needsAutoPick)
                {
                    CapDetectedModelsBox.SelectedIndex = 0;
                    CapModelBox.Text = models[0];
                }
                else
                {
                    CapDetectedModelsBox.SelectedItem = models.First(m => m.Equals(current, StringComparison.OrdinalIgnoreCase));
                }

                if (!silent)
                {
                    int visionCount = models.Count(AutoCaptioner.IsLikelyVisionModel);
                    PrepLogBox.Text = $"[DETECTED {models.Count} MODELS ON {endpoint}] ({visionCount} vision-capable, fastest verified vision sorted first)\n" +
                        string.Join("\n", models.Take(20).Select(m => (AutoCaptioner.IsLikelyVisionModel(m) ? "  [vision] " : "           ") + m));
                    StatusText.Text = $"Detected {models.Count} models on {endpoint}. Selected '{CapModelBox.Text}'.";
                }
                else
                {
                    StatusText.Text = $"Ready — Auto-detected vision model '{CapModelBox.Text}' on {endpoint}.";
                }
            }
            else if (!silent)
            {
                PrepLogBox.Text = $"No models returned by {endpoint}.";
                StatusText.Text = $"No models found on {endpoint}.";
            }
        }
        catch (Exception ex)
        {
            if (!silent)
            {
                PrepLogBox.Text = $"Model detection error ({endpoint}): {ex.Message}";
                StatusText.Text = $"Model detection failed: {ex.Message}";
            }
        }
        finally
        {
            DetectCapModelsBtn.IsEnabled = true;
        }
    }

    private void CapDetectedModels_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (_isLoaded && CapDetectedModelsBox.SelectedItem is string picked && !string.IsNullOrWhiteSpace(picked))
        {
            CapModelBox.Text = picked;
        }
    }

    private void EmitArchChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_isLoaded) return;
        BaseModelArch arch = GetSelectedArch();
        var defaults = TrainingConfigEmitter.CreateDefaultProfile(arch, GetSelectedBackend());
        EmitResBox.Text = defaults.Resolution.ToString();
        EmitRankBox.Text = defaults.NetworkDim.ToString();
        EmitBatchBox.Text = defaults.BatchSize.ToString();
        EmitGradAccumBox.Text = defaults.GradientAccumulation.ToString();
        EmitVideoFpsBox.Text = defaults.VideoFps.ToString();
        EmitVideoFramesBox.Text = defaults.VideoFrameCount.ToString();
        EmitVideoParamsPanel.Visibility = TrainingConfigEmitter.IsVideoArchitecture(arch) ? Visibility.Visible : Visibility.Collapsed;
        RefreshEmitPreview();
    }

    private void UpdateBackendPanels()
    {
        ComputeTarget backend = GetSelectedBackend();
        EmitGcpPanel.Visibility = backend == ComputeTarget.CloudTpuXla ? Visibility.Visible : Visibility.Collapsed;
        EmitCpuRunPanel.Visibility = backend == ComputeTarget.LocalCpu ? Visibility.Visible : Visibility.Collapsed;
    }

    private void BrowseCpuDataDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Captioned Dataset Folder for Local CPU Training" };
        if (dlg.ShowDialog() == true)
        {
            EmitCpuDataDirBox.Text = dlg.FolderName;
        }
    }

    private void BrowseCpuWorkDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Work / Checkpoints Folder for Local CPU Training" };
        if (dlg.ShowDialog() == true)
        {
            EmitCpuWorkDirBox.Text = dlg.FolderName;
        }
    }

    private void OpenTrainedOutput_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_lastTrainedOutputPath) || !File.Exists(_lastTrainedOutputPath))
        {
            StatusText.Text = "Trained output file not found on disk yet.";
            return;
        }
        InspectPathBox.Text = _lastTrainedOutputPath;
        NavInspect.IsChecked = true;
        InspectAdapter(_lastTrainedOutputPath);
    }

    private void TrainSampleThumb_Click(object sender, MouseButtonEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_lastTrainedSamplePath) || !File.Exists(_lastTrainedSamplePath)) return;
        try
        {
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo
            {
                FileName = _lastTrainedSamplePath,
                UseShellExecute = true
            });
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Could not open preview image: {ex.Message}";
        }
    }

    private void EmitParamChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_isLoaded) return;
        ComputeTarget backend = GetSelectedBackend();
        UpdateBackendPanels();
        if (ReferenceEquals(sender, EmitBackendBox))
        {
            var defaults = TrainingConfigEmitter.CreateDefaultProfile(GetSelectedArch(), backend);
            EmitBatchBox.Text = defaults.BatchSize.ToString();
            EmitGradAccumBox.Text = defaults.GradientAccumulation.ToString();
            if (backend == ComputeTarget.LocalCpu)
            {
                EmitResBox.Text = defaults.Resolution.ToString();
                EmitRankBox.Text = defaults.NetworkDim.ToString();
            }
        }
        RefreshEmitPreview();
    }

    private void EmitText_Changed(object sender, TextChangedEventArgs e)
    {
        if (!_isLoaded) return;
        if (ReferenceEquals(sender, EmitTriggerBox) && !_syncingTrigger)
        {
            _syncingTrigger = true;
            PrepTriggerBox.Text = EmitTriggerBox.Text;
            _syncingTrigger = false;
        }
        RefreshEmitPreview();
    }

    private void EmitToggle_Changed(object sender, RoutedEventArgs e)
    {
        if (_isLoaded) RefreshEmitPreview();
    }

    private BaseModelArch GetSelectedArch() => EmitArchBox.SelectedIndex switch
    {
        0 => BaseModelArch.Sd15,
        2 => BaseModelArch.PonyXl,
        3 => BaseModelArch.Flux1,
        4 => BaseModelArch.Wan21,
        5 => BaseModelArch.Wan22,
        6 => BaseModelArch.Ltx2,
        _ => BaseModelArch.Sdxl
    };

    private ComputeTarget GetSelectedBackend() => EmitBackendBox.SelectedIndex switch
    {
        1 => ComputeTarget.CloudTpuXla,
        2 => ComputeTarget.LocalCpu,
        _ => ComputeTarget.CudaSdScripts
    };

    private TrainingPlan RefreshEmitPreview()
    {
        BaseModelArch arch = GetSelectedArch();
        ComputeTarget backend = GetSelectedBackend();
        var defaults = TrainingConfigEmitter.CreateDefaultProfile(
            arch,
            backend,
            string.IsNullOrWhiteSpace(EmitNameBox.Text) ? "lora_model_v1" : EmitNameBox.Text.Trim(),
            string.IsNullOrWhiteSpace(EmitTriggerBox.Text) ? "concept_style" : EmitTriggerBox.Text.Trim());

        var profile = defaults with
        {
            BaseModelId = string.IsNullOrWhiteSpace(EmitBaseModelBox.Text) ? defaults.BaseModelId : EmitBaseModelBox.Text.Trim(),
            ImageCount = int.TryParse(EmitImagesBox.Text, out int imgs) ? Math.Max(1, imgs) : 200,
            Repeats = int.TryParse(EmitRepeatsBox.Text, out int rep) ? Math.Max(1, rep) : 5,
            Epochs = int.TryParse(EmitEpochsBox.Text, out int ep) ? Math.Max(1, ep) : 10,
            BatchSize = int.TryParse(EmitBatchBox.Text, out int bs) ? Math.Max(1, bs) : 4,
            GradientAccumulation = int.TryParse(EmitGradAccumBox.Text, out int ga) ? Math.Max(1, ga) : 1,
            Resolution = int.TryParse(EmitResBox.Text, out int res) ? Math.Clamp(res, 256, 2048) : defaults.Resolution,
            VideoFps = int.TryParse(EmitVideoFpsBox.Text, out int vfps) ? Math.Clamp(vfps, 8, 60) : defaults.VideoFps,
            VideoFrameCount = int.TryParse(EmitVideoFramesBox.Text, out int vfr) ? Math.Clamp(vfr, 17, 161) : defaults.VideoFrameCount,
            NetworkDim = int.TryParse(EmitRankBox.Text, out int rk) ? Math.Max(4, rk) : defaults.NetworkDim,
            NetworkAlpha = int.TryParse(EmitAlphaBox.Text, out int al) ? Math.Max(1, al) : defaults.NetworkAlpha,
            UnetLearningRate = double.TryParse(EmitLrBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double lr) && lr > 0 ? lr : defaults.UnetLearningRate,
            TextEncoderLearningRate = double.TryParse(EmitTeLrBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double telr) && telr > 0 ? telr : defaults.TextEncoderLearningRate,
            GcpProjectId = EmitGcpProjBox.Text.Trim(),
            GcpZone = EmitGcpZoneBox.Text.Trim(),
            TpuAcceleratorType = EmitTpuTypeBox.Text.Trim(),
            GcsBucketUri = EmitGcsBucketBox.Text.Trim(),
            UseSpotTpu = EmitSpotCheck.IsChecked == true,
            EmitCloudAutoCaptioner = EmitAutoCapCheck.IsChecked == true,
            EmitHavenSidecar = EmitHavenSidecarCheck.IsChecked == true
        };

        TrainingPlan plan = TrainingConfigEmitter.BuildPlan(profile);
        _lastEmittedFiles = plan.EmittedFiles;
        string memUnit = backend == ComputeTarget.LocalCpu ? "GB Sys RAM" : "GB VRAM/HBM";
        if (backend == ComputeTarget.LocalCpu)
        {
            int maxSteps = int.TryParse(EmitCpuMaxStepsBox.Text, out int ms) ? Math.Max(0, ms) : 0;
            int saveEvery = int.TryParse(EmitCpuSaveEveryBox.Text, out int se) ? Math.Max(0, se) : 0;
            string stepSummary = maxSteps > 0
                ? $"{maxSteps:N0} steps (capped from {plan.TotalSteps:N0})"
                : $"{plan.TotalSteps:N0} steps ({plan.StepsPerEpoch:N0}/epoch)";
            string saveNote = saveEvery > 0 ? $" | Save every {saveEvery:N0}" : "";
            EmitScheduleLbl.Text = $"Schedule: {stepSummary}{saveNote} | Eff. Batch {plan.EffectiveBatchSize} | Est. ~{plan.EstimatedVramGb:0.0} {memUnit}";
        }
        else
        {
            EmitScheduleLbl.Text = $"Schedule: {plan.TotalSteps:N0} steps ({plan.StepsPerEpoch:N0}/epoch) | Eff. Batch {plan.EffectiveBatchSize} | Est. ~{plan.EstimatedVramGb:0.0} {memUnit}";
        }

        string? prevSelection = EmitPreviewFileSelect.SelectedItem?.ToString();
        EmitPreviewFileSelect.ItemsSource = plan.EmittedFiles.Keys.ToList();
        if (prevSelection is not null && plan.EmittedFiles.ContainsKey(prevSelection))
        {
            EmitPreviewFileSelect.SelectedItem = prevSelection;
        }
        else if (plan.EmittedFiles.Count > 0)
        {
            EmitPreviewFileSelect.SelectedIndex = 0;
        }
        if (!_isTrainingActive)
        {
            ShowSelectedEmittedFile();
        }
        return plan;
    }

    private void EmitPreviewFileSelect_Changed(object sender, SelectionChangedEventArgs e) => ShowSelectedEmittedFile();

    private void ShowSelectedEmittedFile()
    {
        if (_isTrainingActive) return;
        if (EmitPreviewFileSelect.SelectedItem is string key && _lastEmittedFiles.TryGetValue(key, out string? content))
        {
            EmitPreviewBox.Text = content;
        }
    }

    private void SaveEmitBundle_Click(object sender, RoutedEventArgs e)
    {
        var plan = RefreshEmitPreview();
        var dlg = new OpenFolderDialog { Title = "Select Destination Folder for Training Bundle" };
        if (dlg.ShowDialog() != true) return;

        TrainingConfigEmitter.WritePlanToDirectory(plan, dlg.FolderName);
        StatusText.Text = $"Saved {plan.EmittedFiles.Count} training files to {dlg.FolderName}.";
    }

    private async void RunLocalCpuTrain_Click(object sender, RoutedEventArgs e)
    {
        BaseModelArch arch = GetSelectedArch();
        bool isVideo = TrainingConfigEmitter.IsVideoArchitecture(arch);
        string dataDir = !string.IsNullOrWhiteSpace(EmitCpuDataDirBox.Text) && Directory.Exists(EmitCpuDataDirBox.Text.Trim())
            ? EmitCpuDataDirBox.Text.Trim()
            : isVideo
                ? (!string.IsNullOrWhiteSpace(VidOutDirBox.Text) && Directory.Exists(VidOutDirBox.Text.Trim()) ? VidOutDirBox.Text.Trim() : VidSrcDirBox.Text.Trim())
                : (!string.IsNullOrWhiteSpace(PrepOutDirBox.Text) && Directory.Exists(PrepOutDirBox.Text.Trim()) ? PrepOutDirBox.Text.Trim() : ScanDirBox.Text.Trim());

        if (string.IsNullOrWhiteSpace(dataDir) || !Directory.Exists(dataDir))
        {
            var dataDlg = new OpenFolderDialog { Title = "Select Captioned Dataset Folder for Local CPU Training" };
            if (dataDlg.ShowDialog() != true) return;
            dataDir = dataDlg.FolderName;
        }
        EmitCpuDataDirBox.Text = dataDir;

        string workDir = EmitCpuWorkDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(workDir))
        {
            var workDlg = new OpenFolderDialog { Title = "Select Work / Output Folder for Local CPU Training Run" };
            if (workDlg.ShowDialog() != true) return;
            workDir = workDlg.FolderName;
            EmitCpuWorkDirBox.Text = workDir;
        }

        var profile = BuildProjectSnapshot().Training with { Backend = ComputeTarget.LocalCpu };
        int maxSteps = int.TryParse(EmitCpuMaxStepsBox.Text, out int ms) ? Math.Max(0, ms) : 0;
        int defaultSaveEvery = isVideo ? 50 : 250;
        int saveEvery = int.TryParse(EmitCpuSaveEveryBox.Text, out int se) ? Math.Max(0, se) : defaultSaveEvery;
        int maxSamples = int.TryParse(EmitCpuMaxSamplesBox.Text, out int msamp) ? Math.Max(0, msamp) : 0;
        int threads = int.TryParse(EmitCpuThreadsBox.Text, out int th) ? Math.Max(0, th) : 0;
        string resumeMode = EmitCpuResumeCheck.IsChecked == true ? "auto" : "none";
        bool useBucketing = EmitCpuBucketingCheck.IsChecked == true;
        string samplePrompt = EmitCpuSamplePromptBox.Text.Trim();
        int sampleSteps = int.TryParse(EmitCpuSampleStepsBox.Text, out int sst) ? Math.Clamp(sst, 4, 50) : 12;

        _activeCts?.Cancel();
        _activeCts = new CancellationTokenSource();
        var ct = _activeCts.Token;

        _isTrainingActive = true;
        _lastTrainedOutputPath = null;
        _lastTrainedSamplePath = null;
        RunCpuTrainBtn.IsEnabled = false;
        CancelCpuTrainBtn.IsEnabled = true;
        OpenTrainedOutputBtn.Visibility = Visibility.Collapsed;
        TrainSampleThumbBorder.Visibility = Visibility.Collapsed;
        TrainSampleImage.Source = null;
        TrainHudPanel.Visibility = Visibility.Visible;
        TrainHudPhaseLbl.Text = "LOCAL CPU TRAINING • INITIALIZING";
        TrainHudEtaLbl.Text = "ETA —";
        TrainHudStepLbl.Text = "Step: —";
        TrainHudLossLbl.Text = "Loss / EMA: —";
        TrainHudLrLbl.Text = "LR: —";
        TrainHudSpeedLbl.Text = "Speed: —";
        TrainProgressBar.IsIndeterminate = true;
        TrainProgressBar.Value = 0;
        SetGlobalProgress(true, indeterminate: true);

        EmitPreviewBox.Text = $"[LOCAL CPU TRAINING STARTED]\nArch       : {profile.Architecture}\nDataset    : {dataDir}\nWorkDir    : {workDir}\nModel      : {profile.BaseModelId}\nSave Every : {(saveEvery > 0 ? $"{saveEvery} steps" : "epochs only")} | Auto-Resume: {resumeMode} | Bucketing: {(useBucketing ? "ON" : "Square")}\n\n";
        StatusText.Text = $"Running local CPU LoRA training ({profile.ProjectName})...";

        var log = new Progress<string>(line =>
        {
            AppendBoundedLog(EmitPreviewBox, line);
            UpdateTrainingHudFromLine(line, workDir);
            if (line.StartsWith("[CPU-", StringComparison.Ordinal))
            {
                StatusText.Text = line;
            }
        });

        try
        {
            var res = await Task.Run(
                () => LocalCpuTrainer.RunTrainingAsync(
                    profile,
                    workDir,
                    dataDir,
                    maxSteps,
                    maxSamples,
                    threads,
                    log,
                    ct,
                    saveEverySteps: saveEvery,
                    resumeMode: resumeMode,
                    enableBucketing: useBucketing,
                    samplePrompt: samplePrompt,
                    sampleSteps: sampleSteps));

            string bestOut = res.OutputExists
                ? res.ExpectedOutputSafeTensors
                : (!string.IsNullOrEmpty(res.LatestCheckpointSafeTensors) ? res.LatestCheckpointSafeTensors : "(not written)");
            string stateLabel = res.StoppedGracefully ? "STOPPED GRACEFULLY" : "FINISHED";
            AppendBoundedLog(EmitPreviewBox, $"\n[LOCAL CPU TRAINING {stateLabel}] exit={res.ExitCode} | elapsed={res.Elapsed:hh\\:mm\\:ss} | output={bestOut}");

            TrainProgressBar.IsIndeterminate = false;
            if (res.OutputExists || (!string.IsNullOrEmpty(res.LatestCheckpointSafeTensors) && File.Exists(res.LatestCheckpointSafeTensors)))
            {
                _lastTrainedOutputPath = res.OutputExists ? res.ExpectedOutputSafeTensors : res.LatestCheckpointSafeTensors;
                InspectPathBox.Text = _lastTrainedOutputPath;
                OpenTrainedOutputBtn.Visibility = Visibility.Visible;
            }

            if (res.StoppedGracefully)
            {
                TrainHudPhaseLbl.Text = $"PAUSED & SAVED ({res.Elapsed:hh\\:mm\\:ss})";
                TrainHudEtaLbl.Text = "Resumable";
            }
            else if (res.ExitCode == 0)
            {
                TrainProgressBar.Value = 100;
                TrainHudPhaseLbl.Text = $"COMPLETE ({res.Elapsed:hh\\:mm\\:ss})";
                TrainHudEtaLbl.Text = "Done";
            }
            else
            {
                TrainHudPhaseLbl.Text = $"EXITED WITH CODE {res.ExitCode}";
                TrainHudEtaLbl.Text = "Check log";
            }

            StatusText.Text = res.StoppedGracefully
                ? $"Local CPU training paused cleanly. Saved: {bestOut}"
                : (res.ExitCode == 0 && (res.OutputExists || !string.IsNullOrEmpty(res.LatestCheckpointSafeTensors))
                    ? $"Local CPU LoRA training complete! Saved: {bestOut}"
                    : $"Local CPU training exited with code {res.ExitCode}.");
        }
        catch (OperationCanceledException)
        {
            AppendBoundedLog(EmitPreviewBox, "\n[Local CPU training cancelled by user]");
            TrainProgressBar.IsIndeterminate = false;
            TrainHudPhaseLbl.Text = "CANCELLED";
            StatusText.Text = "Local CPU training cancelled.";
        }
        catch (Exception ex)
        {
            AppendBoundedLog(EmitPreviewBox, $"\n[Local CPU training error] {ex.Message}");
            TrainProgressBar.IsIndeterminate = false;
            TrainHudPhaseLbl.Text = "ERROR";
            StatusText.Text = $"Local CPU training error: {ex.Message}";
        }
        finally
        {
            _isTrainingActive = false;
            RunCpuTrainBtn.IsEnabled = true;
            CancelCpuTrainBtn.IsEnabled = false;
            SetGlobalProgress(false);
        }
    }

    private void UpdateTrainingHudFromLine(string line, string workDir)
    {
        var cacheMatch = CacheProgressRx.Match(line);
        if (cacheMatch.Success)
        {
            double pct = double.TryParse(cacheMatch.Groups[3].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double p) ? p : 0;
            TrainHudPhaseLbl.Text = "PHASE 1 • CACHING VAE LATENTS & TEXT EMBEDDINGS";
            TrainProgressBar.IsIndeterminate = false;
            TrainProgressBar.Value = Math.Clamp(pct, 0, 100);
            TrainHudStepLbl.Text = $"Cached: {cacheMatch.Groups[1].Value}/{cacheMatch.Groups[2].Value} ({pct:0.0}%)";
            TrainHudLossLbl.Text = "Loss / EMA: —";
            TrainHudLrLbl.Text = "LR: —";
            TrainHudSpeedLbl.Text = $"Speed: {cacheMatch.Groups[4].Value.Trim()}";
            TrainHudEtaLbl.Text = $"ETA {cacheMatch.Groups[5].Value.Trim()}";
            SetGlobalProgress(true, indeterminate: false, percent: pct);
            return;
        }

        var stepMatch = TrainStepRx.Match(line);
        if (stepMatch.Success)
        {
            int step = int.TryParse(stepMatch.Groups[3].Value, out int s) ? s : 0;
            int total = int.TryParse(stepMatch.Groups[4].Value, out int t) ? Math.Max(1, t) : 1;
            double pct = Math.Clamp(step * 100.0 / total, 0, 100);
            TrainHudPhaseLbl.Text = $"PHASE 2 • UNET LORA TRAINING (Epoch {stepMatch.Groups[1].Value}/{stepMatch.Groups[2].Value})";
            TrainProgressBar.IsIndeterminate = false;
            TrainProgressBar.Value = pct;
            TrainHudStepLbl.Text = $"Step: {step:N0}/{total:N0} ({pct:0.0}%)";
            string emaPart = stepMatch.Groups[6].Success ? $" | EMA {stepMatch.Groups[6].Value}" : "";
            TrainHudLossLbl.Text = $"Loss: {stepMatch.Groups[5].Value}{emaPart}";
            TrainHudLrLbl.Text = $"LR: {stepMatch.Groups[7].Value}";
            TrainHudSpeedLbl.Text = $"Speed: {stepMatch.Groups[8].Value} step/s";
            TrainHudEtaLbl.Text = $"ETA {stepMatch.Groups[9].Value}";
            SetGlobalProgress(true, indeterminate: false, percent: pct);
            return;
        }

        var savedMatch = SavedSafetensorsRx.Match(line);
        if (savedMatch.Success)
        {
            string rawPath = savedMatch.Groups[1].Value.Trim().Trim('"', '\'');
            string fullPath = Path.IsPathRooted(rawPath) ? rawPath : Path.GetFullPath(Path.Combine(workDir, rawPath));
            if (File.Exists(fullPath))
            {
                _lastTrainedOutputPath = fullPath;
                InspectPathBox.Text = fullPath;
                OpenTrainedOutputBtn.Visibility = Visibility.Visible;
            }
            return;
        }

        var sampleMatch = SavedSamplePngRx.Match(line);
        if (sampleMatch.Success)
        {
            string rawPath = sampleMatch.Groups[1].Value.Trim().Trim('"', '\'');
            string fullPath = Path.IsPathRooted(rawPath) ? rawPath : Path.GetFullPath(Path.Combine(workDir, rawPath));
            if (File.Exists(fullPath))
            {
                try
                {
                    _lastTrainedSamplePath = fullPath;
                    byte[] bytes = File.ReadAllBytes(fullPath);
                    using var ms = new MemoryStream(bytes);
                    var bmp = new BitmapImage();
                    bmp.BeginInit();
                    bmp.CacheOption = BitmapCacheOption.OnLoad;
                    bmp.DecodePixelWidth = 160;
                    bmp.StreamSource = ms;
                    bmp.EndInit();
                    bmp.Freeze();
                    TrainSampleImage.Source = bmp;
                    TrainSampleThumbBorder.ToolTip = $"Latest checkpoint preview ({Path.GetFileName(fullPath)}) — click to open full-size PNG";
                    TrainSampleThumbBorder.Visibility = Visibility.Visible;
                }
                catch { /* non-fatal UI preview load */ }
            }
        }
    }

    private void BrowseInspect_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "SafeTensors LoRA (*.safetensors)|*.safetensors|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true)
        {
            InspectPathBox.Text = dlg.FileName;
            InspectAdapter(dlg.FileName);
        }
    }

    private void RunInspect_Click(object sender, RoutedEventArgs e)
    {
        if (!string.IsNullOrWhiteSpace(InspectPathBox.Text)) InspectAdapter(InspectPathBox.Text.Trim());
    }

    private void InspectAdapter(string path)
    {
        try
        {
            SafeTensorsInspection info = SafeTensorsInspector.Inspect(path);
            _lastInspection = info;
            ConvertPeftBtn.IsEnabled = true;
            WriteSidecarBtn.IsEnabled = true;
            DeployHavenBtn.IsEnabled = true;
            HavenWeightBox.Text = info.RecommendedWeight.ToString("0.00", CultureInfo.InvariantCulture);

            var sb = new StringBuilder();
            if (info.CompatibilityWarnings.Count > 0)
            {
                sb.AppendLine("COMPATIBILITY WARNINGS:");
                foreach (string w in info.CompatibilityWarnings)
                {
                    sb.AppendLine($"  [!] {w}");
                }
                sb.AppendLine();
            }
            sb.AppendLine($"File              : {info.FilePath}");
            sb.AppendLine($"File Size         : {LoraForge.Core.Program.FormatSize(info.FileSizeBytes)}");
            sb.AppendLine($"Tensors / Data    : {info.TensorCount:N0} tensors ({LoraForge.Core.Program.FormatSize(info.TotalTensorBytes)})");
            sb.AppendLine($"Detected Arch     : {info.DetectedArchitecture ?? "Unknown"}");
            sb.AppendLine($"Rank / Alpha      : dim={info.InferredRank?.ToString() ?? "?"} | alpha={info.NetworkAlpha?.ToString("0.##", CultureInfo.InvariantCulture) ?? "?"}");
            sb.AppendLine($"Recommended Weight: {info.RecommendedWeight:0.00} (suggested heuristic)");
            sb.AppendLine($"Output Name       : {info.OutputName ?? "N/A"}");
            sb.AppendLine($"Base Model        : {info.BaseModelName ?? info.BaseModelVersion ?? "N/A"}");
            sb.AppendLine($"Resolution        : {info.Resolution ?? "N/A"}");
            sb.AppendLine($"Steps / Optimizer : {info.Steps ?? "N/A"} | {info.Optimizer ?? "N/A"}");
            sb.AppendLine($"Triggers          : {(info.Triggers.Count > 0 ? string.Join(", ", info.Triggers) : "None detected")}");
            if (info.TopTags.Count > 0)
            {
                sb.AppendLine($"Top Tags          : {string.Join(", ", info.TopTags)}");
            }
            sb.AppendLine($"Sibling Sidecar   : {info.SidecarPath ?? "None (click 'Write Metadata .json' to create)"}");
            sb.AppendLine("\nRAW __metadata__ KEYS:");
            foreach (var kv in info.Metadata.OrderBy(k => k.Key))
            {
                if (kv.Key.Contains("tag_frequency", StringComparison.OrdinalIgnoreCase)) continue;
                string val = kv.Value.Length > 200 ? kv.Value[..197] + "..." : kv.Value;
                sb.AppendLine($"  {kv.Key,-34} = {val}");
            }
            InspectOutputBox.Text = sb.ToString();
            StatusText.Text = $"Inspected {Path.GetFileName(path)} (Arch={info.DetectedArchitecture ?? "?"}, Rank={info.InferredRank?.ToString() ?? "?"}).";
        }
        catch (Exception ex)
        {
            _lastInspection = null;
            ConvertPeftBtn.IsEnabled = false;
            WriteSidecarBtn.IsEnabled = false;
            DeployHavenBtn.IsEnabled = false;
            InspectOutputBox.Text = $"Inspection error: {ex.Message}";
        }
    }

    private async void ConvertPeftToHaven_Click(object sender, RoutedEventArgs e)
    {
        if (_lastInspection is null) return;

        string dir = Path.GetDirectoryName(_lastInspection.FilePath) ?? ".";
        string stem = Path.GetFileNameWithoutExtension(_lastInspection.FilePath);
        var dlg = new SaveFileDialog
        {
            Title = "Save Universal Standard SafeTensors LoRA",
            Filter = "SafeTensors LoRA (*.safetensors)|*.safetensors",
            InitialDirectory = dir,
            FileName = $"{stem}_lora.safetensors"
        };
        if (dlg.ShowDialog() != true) return;

        ConvertPeftBtn.IsEnabled = false;
        string inPath = _lastInspection.FilePath;
        string outPath = dlg.FileName;
        string trigger = InspectTriggerOverrideBox.Text.Trim();
        StatusText.Text = $"Streaming binary conversion -> {Path.GetFileName(outPath)}...";

        try
        {
            var summary = await Task.Run(() => SafeTensorsConverter.ConvertToHaven(new SafeTensorsConversionOptions
            {
                InputPath = inPath,
                OutputPath = outPath,
                TriggerWord = trigger,
                WriteHavenSidecar = true
            }));

            InspectPathBox.Text = summary.OutputPath;
            InspectAdapter(summary.OutputPath);
            StatusText.Text = $"Converted to universal LoRA format: {summary.RenamedTensors:N0} renamed, {summary.InjectedAlphaScalars:N0} .alpha scalars injected.";
            MessageBox.Show(
                $"Converted LoRA successfully! Compatible with ComfyUI, A1111/Forge, Diffusers, sd.cpp, and Haven.\n\nFile: {summary.OutputPath}\nArch: {summary.TargetArchitecture}\nRenamed tensors: {summary.RenamedTensors:N0}\nInjected .alpha scalars: {summary.InjectedAlphaScalars:N0} (alpha={summary.EffectiveAlpha:0.##})",
                "PEFT -> Standard LoRA Conversion Complete",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Conversion Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            ConvertPeftBtn.IsEnabled = _lastInspection is not null;
        }
    }

    private void WriteHavenSidecar_Click(object sender, RoutedEventArgs e)
    {
        if (_lastInspection is null) return;
        try
        {
            string written = SafeTensorsInspector.WriteHavenSidecar(_lastInspection, InspectTriggerOverrideBox.Text.Trim());
            InspectAdapter(_lastInspection.FilePath);
            StatusText.Text = $"Wrote metadata sidecar: {written}";
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Sidecar Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void DeployToHaven_Click(object sender, RoutedEventArgs e)
    {
        if (_lastInspection is null) return;

        string defaultHavenDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "stable-diffusion-cpp", "models", "lora-models");

        var dlg = new OpenFolderDialog
        {
            Title = "Select Target LoRA Models Folder (ComfyUI / A1111 / Forge / Haven)",
            InitialDirectory = Directory.Exists(defaultHavenDir) ? defaultHavenDir : Path.GetDirectoryName(_lastInspection.FilePath)
        };
        if (dlg.ShowDialog() != true) return;

        try
        {
            string dstWeights = Path.Combine(dlg.FolderName, Path.GetFileName(_lastInspection.FilePath));
            File.Copy(_lastInspection.FilePath, dstWeights, overwrite: true);

            string dstInfoPath = SafeTensorsInspector.WriteHavenSidecar(
                _lastInspection with { FilePath = dstWeights },
                InspectTriggerOverrideBox.Text.Trim());

            StatusText.Text = $"Copied {Path.GetFileName(dstWeights)} + {Path.GetFileName(dstInfoPath)} to {dlg.FolderName}.";
            MessageBox.Show(
                $"Copied universal LoRA and metadata sidecar:\n\n{dstWeights}\n{dstInfoPath}",
                "Copied to LoRA Folder",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Deploy Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    // ==================== PROJECT PROFILES (.loraforge.json) ====================

    private void SaveProject_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new SaveFileDialog
        {
            Filter = "LoRA Forge Project (*.loraforge.json)|*.loraforge.json|JSON (*.json)|*.json",
            FileName = $"{DatasetPrepEngine.SanitizeFolderToken(EmitNameBox.Text)}.loraforge.json"
        };
        if (dlg.ShowDialog() != true) return;

        try
        {
            var project = BuildProjectSnapshot();
            ProjectProfileStore.Save(dlg.FileName, project);
            StatusText.Text = $"Saved project profile: {dlg.FileName}";
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Save Project Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void LoadProject_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Filter = "LoRA Forge Project (*.loraforge.json)|*.loraforge.json|JSON (*.json)|*.json"
        };
        if (dlg.ShowDialog() == true)
        {
            LoadProjectFromPath(dlg.FileName);
        }
    }

    private LoraForgeProjectFile BuildProjectSnapshot()
    {
        int scanRes = int.TryParse((ScanTargetResBox.SelectedItem as ComboBoxItem)?.Content?.ToString(), out int sr) ? sr : 512;
        int minSide = int.TryParse(ScanMinSideBox.Text, out int ms) ? ms : 384;
        double maxAr = double.TryParse(ScanMaxAspectBox.Text, CultureInfo.InvariantCulture, out double ar) ? ar : 2.2;

        BaseModelArch arch = GetSelectedArch();
        ComputeTarget backend = GetSelectedBackend();
        var defaults = TrainingConfigEmitter.CreateDefaultProfile(arch, backend, EmitNameBox.Text.Trim(), EmitTriggerBox.Text.Trim());

        return new LoraForgeProjectFile
        {
            DatasetDirectory = ScanDirBox.Text.Trim(),
            StagedOutputDirectory = PrepOutDirBox.Text.Trim(),
            HavenServerUrl = HavenUrlBox.Text.Trim(),
            Scan = new DatasetScanOptions
            {
                TargetResolution = scanRes,
                MinShortSide = minSide,
                MaxAspectRatio = maxAr,
                ComputeContentHashes = ScanHashCheck.IsChecked == true,
                ComputePerceptualHashes = ScanNearDupeCheck.IsChecked == true,
                UsePersistentIndex = ScanUseIndexCheck.IsChecked == true
            },
            Prep = new DatasetPrepOptions
            {
                SourceDirectory = ScanDirBox.Text.Trim(),
                OutputDirectory = PrepOutDirBox.Text.Trim(),
                TriggerWord = PrepTriggerBox.Text.Trim(),
                Repeats = int.TryParse(PrepRepeatsBox.Text, out int rep) ? Math.Max(1, rep) : 5,
                UseKohyaFolderLayout = PrepLayoutBox.SelectedIndex == 0,
                HardlinkWhenPossible = PrepHardlink.IsChecked == true,
                PreserveExistingCaptions = PrepPreserveCaptions.IsChecked == true,
                NormalizeSubfolderTags = PrepSubfolderTags.IsChecked == true,
                DefaultFallbackTags = PrepFallbackTagsBox.Text.Trim(),
                IncludeLowResolution = PrepIncludeLowRes.IsChecked == true,
                IncludeExtremeAspect = PrepIncludeAspect.IsChecked == true,
                IncludeDuplicates = PrepIncludeDupes.IsChecked == true
            },
            AutoCaption = BuildAutoCaptionOptions(CapTargetDirBox.Text.Trim()),
            Training = defaults with
            {
                BaseModelId = string.IsNullOrWhiteSpace(EmitBaseModelBox.Text) ? defaults.BaseModelId : EmitBaseModelBox.Text.Trim(),
                ImageCount = int.TryParse(EmitImagesBox.Text, out int imgs) ? Math.Max(1, imgs) : 200,
                Repeats = int.TryParse(EmitRepeatsBox.Text, out int er) ? Math.Max(1, er) : 5,
                Epochs = int.TryParse(EmitEpochsBox.Text, out int ep) ? Math.Max(1, ep) : 10,
                BatchSize = int.TryParse(EmitBatchBox.Text, out int bs) ? Math.Max(1, bs) : 4,
                GradientAccumulation = int.TryParse(EmitGradAccumBox.Text, out int ga) ? Math.Max(1, ga) : 1,
                Resolution = int.TryParse(EmitResBox.Text, out int r) ? Math.Clamp(r, 256, 2048) : defaults.Resolution,
                VideoFps = int.TryParse(EmitVideoFpsBox.Text, out int vf) ? Math.Clamp(vf, 8, 60) : defaults.VideoFps,
                VideoFrameCount = int.TryParse(EmitVideoFramesBox.Text, out int vfc) ? Math.Clamp(vfc, 17, 161) : defaults.VideoFrameCount,
                NetworkDim = int.TryParse(EmitRankBox.Text, out int rk) ? Math.Max(4, rk) : defaults.NetworkDim,
                NetworkAlpha = int.TryParse(EmitAlphaBox.Text, out int al) ? Math.Max(1, al) : defaults.NetworkAlpha,
                UnetLearningRate = double.TryParse(EmitLrBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double lr) && lr > 0 ? lr : defaults.UnetLearningRate,
                TextEncoderLearningRate = double.TryParse(EmitTeLrBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double telr) && telr > 0 ? telr : defaults.TextEncoderLearningRate,
                GcpProjectId = EmitGcpProjBox.Text.Trim(),
                GcpZone = EmitGcpZoneBox.Text.Trim(),
                TpuAcceleratorType = EmitTpuTypeBox.Text.Trim(),
                GcsBucketUri = EmitGcsBucketBox.Text.Trim(),
                UseSpotTpu = EmitSpotCheck.IsChecked == true,
                EmitCloudAutoCaptioner = EmitAutoCapCheck.IsChecked == true,
                EmitHavenSidecar = EmitHavenSidecarCheck.IsChecked == true
            }
        };
    }

    private void LoadProjectFromPath(string filePath)
    {
        try
        {
            var proj = ProjectProfileStore.Load(filePath);
            _isLoaded = false;

            ScanDirBox.Text = proj.DatasetDirectory;
            PrepOutDirBox.Text = proj.StagedOutputDirectory;
            TagDirBox.Text = !string.IsNullOrWhiteSpace(proj.StagedOutputDirectory) ? proj.StagedOutputDirectory : proj.DatasetDirectory;
            HavenUrlBox.Text = string.IsNullOrWhiteSpace(proj.HavenServerUrl) ? "http://127.0.0.1:1234" : proj.HavenServerUrl;

            ScanTargetResBox.SelectedIndex = proj.Scan.TargetResolution switch { 768 => 1, >= 1024 => 2, _ => 0 };
            ScanMinSideBox.Text = proj.Scan.MinShortSide.ToString();
            ScanMaxAspectBox.Text = proj.Scan.MaxAspectRatio.ToString("0.##", CultureInfo.InvariantCulture);
            ScanHashCheck.IsChecked = proj.Scan.ComputeContentHashes;
            ScanNearDupeCheck.IsChecked = proj.Scan.ComputePerceptualHashes;
            ScanUseIndexCheck.IsChecked = proj.Scan.UsePersistentIndex;

            PrepTriggerBox.Text = proj.Prep.TriggerWord;
            PrepRepeatsBox.Text = proj.Prep.Repeats.ToString();
            PrepLayoutBox.SelectedIndex = proj.Prep.UseKohyaFolderLayout ? 0 : 1;
            PrepHardlink.IsChecked = proj.Prep.HardlinkWhenPossible;
            PrepPreserveCaptions.IsChecked = proj.Prep.PreserveExistingCaptions;
            PrepSubfolderTags.IsChecked = proj.Prep.NormalizeSubfolderTags;
            PrepFallbackTagsBox.Text = proj.Prep.DefaultFallbackTags;
            PrepIncludeLowRes.IsChecked = proj.Prep.IncludeLowResolution;
            PrepIncludeAspect.IsChecked = proj.Prep.IncludeExtremeAspect;
            PrepIncludeDupes.IsChecked = proj.Prep.IncludeDuplicates;

            CapTargetDirBox.Text = proj.AutoCaption.DatasetDirectory;
            CapEngineBox.SelectedIndex = proj.AutoCaption.Engine == CaptionEngine.VisionLlm ? 1 : 0;
            UpdateCaptionEnginePanels();
            string resolvedWd14 = Wd14Tagger.ResolveModelId(proj.AutoCaption.Wd14ModelId);
            CapWd14ModelBox.SelectedIndex = resolvedWd14 switch
            {
                "SmilingWolf/wd-vit-tagger-v3" => 1,
                "SmilingWolf/wd-convnext-tagger-v3" => 2,
                "SmilingWolf/wd-eva02-large-tagger-v3" => 3,
                _ => 0
            };
            CapWd14ThresholdBox.Text = proj.AutoCaption.Wd14Threshold.ToString("0.##", CultureInfo.InvariantCulture);
            CapWd14CharThresholdBox.Text = proj.AutoCaption.Wd14CharacterThreshold.ToString("0.##", CultureInfo.InvariantCulture);
            CapWd14RatingCheck.IsChecked = proj.AutoCaption.Wd14IncludeRating;
            CapWd14ExcludeBox.Text = proj.AutoCaption.Wd14ExcludeTags;
            CapMaxTagsBox.Text = proj.AutoCaption.MaxTagCount.ToString();
            CapEndpointBox.Text = proj.AutoCaption.EndpointUrl;
            CapModelBox.Text = proj.AutoCaption.ModelName;
            CapStyleBox.SelectedIndex = proj.AutoCaption.Style switch
            {
                CaptionStyle.NaturalLanguage => 1,
                CaptionStyle.ConceptFocus => 2,
                _ => 0
            };
            CapPromptBox.Text = string.IsNullOrWhiteSpace(proj.AutoCaption.Prompt)
                ? AutoCaptioner.GetPresetPrompt(proj.AutoCaption.Style)
                : proj.AutoCaption.Prompt;
            CapConcurrencyBox.Text = proj.AutoCaption.MaxConcurrency.ToString();
            CapMaxBox.Text = proj.AutoCaption.MaxImages.ToString();
            CapOverwriteCheck.IsChecked = proj.AutoCaption.OverwriteExisting;
            CapSkipDupesCheck.IsChecked = proj.AutoCaption.SkipDuplicates;
            CapSkipNearDupesCheck.IsChecked = proj.AutoCaption.SkipNearDuplicates;
            CapRejectRefusalsCheck.IsChecked = proj.AutoCaption.RejectRefusals;

            EmitNameBox.Text = proj.Training.ProjectName;
            EmitTriggerBox.Text = proj.Training.TriggerWord;
            EmitArchBox.SelectedIndex = proj.Training.Architecture switch
            {
                BaseModelArch.Sd15 => 0,
                BaseModelArch.PonyXl => 2,
                BaseModelArch.Flux1 => 3,
                BaseModelArch.Wan21 => 4,
                BaseModelArch.Wan22 => 5,
                BaseModelArch.Ltx2 => 6,
                _ => 1
            };
            EmitVideoFpsBox.Text = proj.Training.VideoFps.ToString();
            EmitVideoFramesBox.Text = proj.Training.VideoFrameCount.ToString();
            EmitVideoParamsPanel.Visibility = TrainingConfigEmitter.IsVideoArchitecture(proj.Training.Architecture) ? Visibility.Visible : Visibility.Collapsed;
            EmitBackendBox.SelectedIndex = proj.Training.Backend switch
            {
                ComputeTarget.CloudTpuXla => 1,
                ComputeTarget.LocalCpu => 2,
                _ => 0
            };
            UpdateBackendPanels();
            EmitBaseModelBox.Text = proj.Training.BaseModelId;
            EmitImagesBox.Text = proj.Training.ImageCount.ToString();
            EmitRepeatsBox.Text = proj.Training.Repeats.ToString();
            EmitEpochsBox.Text = proj.Training.Epochs.ToString();
            EmitBatchBox.Text = proj.Training.BatchSize.ToString();
            EmitGradAccumBox.Text = proj.Training.GradientAccumulation.ToString();
            EmitResBox.Text = proj.Training.Resolution.ToString();
            EmitRankBox.Text = proj.Training.NetworkDim.ToString();
            EmitAlphaBox.Text = proj.Training.NetworkAlpha.ToString();
            EmitLrBox.Text = proj.Training.UnetLearningRate.ToString("G", CultureInfo.InvariantCulture);
            EmitTeLrBox.Text = proj.Training.TextEncoderLearningRate.ToString("G", CultureInfo.InvariantCulture);
            EmitGcpProjBox.Text = proj.Training.GcpProjectId;
            EmitGcpZoneBox.Text = proj.Training.GcpZone;
            EmitTpuTypeBox.Text = proj.Training.TpuAcceleratorType;
            EmitGcsBucketBox.Text = proj.Training.GcsBucketUri;
            EmitSpotCheck.IsChecked = proj.Training.UseSpotTpu;
            EmitAutoCapCheck.IsChecked = proj.Training.EmitCloudAutoCaptioner;
            EmitHavenSidecarCheck.IsChecked = proj.Training.EmitHavenSidecar;

            _isLoaded = true;
            RefreshEmitPreview();
            StatusText.Text = $"Loaded project profile: {Path.GetFileName(filePath)}";
        }
        catch (Exception ex)
        {
            _isLoaded = true;
            MessageBox.Show(ex.Message, "Load Project Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    // ==================== TAG HYGIENE & ANALYTICS ====================

    private void BrowseTagDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Directory Containing Caption Sidecars" };
        if (dlg.ShowDialog() == true) TagDirBox.Text = dlg.FolderName;
    }

    private async void AnalyzeTags_Click(object sender, RoutedEventArgs e)
    {
        string dir = !string.IsNullOrWhiteSpace(TagDirBox.Text) ? TagDirBox.Text.Trim() : ScanDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
        {
            TagSummaryLbl.Text = "Select an existing dataset or staged directory first.";
            return;
        }
        TagDirBox.Text = dir;
        StatusText.Text = $"Analyzing captions in {dir}...";
        try
        {
            var report = await Task.Run(() => CaptionCurator.Analyze(dir, topN: 200));
            _lastTagReport = report;
            TagsGrid.ItemsSource = report.TopTags;
            string noiseNote = report.DetectedNoiseTags.Count > 0
                ? $" | Noise detected: {string.Join(", ", report.DetectedNoiseTags.Take(6).Select(t => $"{t.Tag}({t.Count})"))}"
                : " | No common noise tags detected.";
            TagSummaryLbl.Text = $"{report.CaptionFileCount:N0} captions ({report.EmptyCaptionCount:N0} empty) | {report.UniqueTagCount:N0} unique tags{noiseNote}";
            StatusText.Text = $"Tag analysis complete: {report.UniqueTagCount:N0} unique tags across {report.CaptionFileCount:N0} captions.";
        }
        catch (Exception ex)
        {
            TagSummaryLbl.Text = $"Analysis error: {ex.Message}";
        }
    }

    private void LoadNoiseTags_Click(object sender, RoutedEventArgs e)
    {
        if (_lastTagReport is not null && _lastTagReport.DetectedNoiseTags.Count > 0)
        {
            TagStripBox.Text = string.Join(", ", _lastTagReport.DetectedNoiseTags.Select(t => t.Tag));
        }
        else
        {
            TagStripBox.Text = string.Join(", ", CaptionCurator.DefaultNoiseTags.OrderBy(t => t));
        }
    }

    private async void DryRunTagHygiene_Click(object sender, RoutedEventArgs e) => await RunTagHygieneAsync(dryRun: true);
    private async void ApplyTagHygiene_Click(object sender, RoutedEventArgs e) => await RunTagHygieneAsync(dryRun: false);

    private async Task RunTagHygieneAsync(bool dryRun)
    {
        string dir = TagDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
        {
            TagLogBox.Text = "Specify a valid directory containing .txt / .caption files first.";
            return;
        }

        var opts = new TagMutationOptions
        {
            RootDirectory = dir,
            EnsureTriggerPrefix = TagPrependBox.Text.Trim(),
            StripTags = CaptionCurator.ParseTags(TagStripBox.Text),
            ReplaceTags = LoraForge.Core.Program.ParseReplacePairs(TagReplaceBox.Text),
            DeduplicateTags = TagDedupeCheck.IsChecked == true,
            ReplaceUnderscoresWithSpaces = TagSpacesCheck.IsChecked == true,
            SyncMetadataJsonl = TagSyncJsonlCheck.IsChecked == true,
            DryRun = dryRun
        };

        try
        {
            var summary = await Task.Run(() => CaptionCurator.ApplyMutations(opts));
            string jsonlStatus = summary.DryRun
                ? "Skipped (dry-run)"
                : (summary.MetadataJsonlSynced ? "Updated" : "No metadata.jsonl present (raw dataset folder)");
            bool noRules = string.IsNullOrWhiteSpace(opts.EnsureTriggerPrefix)
                && opts.StripTags.Count == 0
                && opts.ReplaceTags.Count == 0
                && !opts.ReplaceUnderscoresWithSpaces;
            string hint = noRules && summary.FilesModified == 0
                ? "\n[Hint] No strip/replace/prepend rules were entered — click 'Load Detected Noise' or fill in Find & Replace / Trigger Prefix above."
                : "";
            TagLogBox.Text = $"""
                {(summary.DryRun ? "[DRY RUN PREVIEW]" : "[TAG HYGIENE APPLIED]")}
                Directory          : {dir}
                Captions Scanned   : {summary.FilesScanned:N0}
                Captions Modified  : {summary.FilesModified:N0}
                Tags Removed       : {summary.TagsRemoved:N0}
                Tags Replaced      : {summary.TagsReplaced:N0}
                Triggers Prepended : {summary.TriggersPrepended:N0}
                metadata.jsonl Sync: {jsonlStatus}{hint}
                """;
            StatusText.Text = summary.DryRun
                ? $"Tag hygiene dry run: {summary.FilesModified:N0} caption files would change."
                : $"Updated {summary.FilesModified:N0} caption files ({summary.TagsRemoved:N0} tags removed).";
            if (!dryRun)
            {
                AnalyzeTags_Click(this, new RoutedEventArgs());
            }
        }
        catch (Exception ex)
        {
            TagLogBox.Text = $"Tag hygiene error: {ex.Message}";
        }
    }

    // ==================== LIVE HAVEN DIFFUSION BRIDGE ====================

    private async void ProbeHaven_Click(object sender, RoutedEventArgs e)
    {
        ProbeHavenBtn.IsEnabled = false;
        string url = HavenUrlBox.Text.Trim();
        StatusText.Text = $"Probing Haven Diffusion at {url}...";
        try
        {
            var snap = await HavenBridgeClient.ProbeTelemetryAsync(url);
            if (!snap.IsReachable)
            {
                HavenTelemetryBox.Text = $"OFFLINE ({snap.ServerUrl})\n{snap.ErrorMessage}";
                StatusText.Text = $"Haven Diffusion not reachable at {snap.ServerUrl}.";
                return;
            }

            var sb = new StringBuilder();
            sb.AppendLine($"ONLINE: {snap.ServerUrl}");
            sb.AppendLine($"Model : {snap.ActiveModel ?? "N/A"} ({snap.ActiveArchitecture ?? "?"})");
            int compatCount = snap.DiscoveredLoras.Count(l => l.Compatible == true);
            string compatSummary = snap.DiscoveredLoras.Any(l => l.Compatible.HasValue)
                ? $" ({compatCount:N0} compatible)"
                : "";
            sb.AppendLine($"LoRAs : {snap.DiscoveredLoras.Count:N0} discovered{compatSummary}");

            string? inspectedStem = _lastInspection is not null ? Path.GetFileNameWithoutExtension(_lastInspection.FilePath) : null;
            if (inspectedStem is not null)
            {
                var matched = snap.DiscoveredLoras.FirstOrDefault(l => l.Name.Contains(inspectedStem, StringComparison.OrdinalIgnoreCase));
                if (matched is not null)
                {
                    string mArch = $"{matched.BaseArch ?? "?"}{(matched.Compatible == false ? " !" : "")}";
                    sb.AppendLine($"Match : {matched.Name} [{mArch}] wt={matched.RecommendedWeight:0.00}");
                }
            }
            foreach (var l in snap.DiscoveredLoras)
            {
                bool match = inspectedStem is not null && l.Name.Contains(inspectedStem, StringComparison.OrdinalIgnoreCase);
                string trigs = l.Triggers.Count > 0 ? string.Join(", ", l.Triggers) : "none";
                string archTag = $"{l.BaseArch ?? "?"}{(l.Compatible == false ? " !" : "")}";
                sb.AppendLine($"{(match ? "* " : "  ")}{l.Name} [{archTag}] wt={l.RecommendedWeight:0.00} ({trigs})");
            }
            HavenTelemetryBox.Text = sb.ToString();
            StatusText.Text = $"Connected to Haven Diffusion ({snap.DiscoveredLoras.Count:N0} LoRAs live).";
        }
        finally
        {
            ProbeHavenBtn.IsEnabled = true;
        }
    }

    private async void HavenSmokeRender_Click(object sender, RoutedEventArgs e)
    {
        if (_lastInspection is null)
        {
            HavenTelemetryBox.Text = "Inspect a deployed .safetensors LoRA first so LoRA Forge knows which adapter to test.";
            return;
        }

        HavenSmokeBtn.IsEnabled = false;
        SaveSmokeBtn.IsEnabled = false;
        SetGlobalProgress(true, indeterminate: true);
        string url = HavenUrlBox.Text.Trim();
        string loraName = Path.GetFileNameWithoutExtension(_lastInspection.FilePath);
        double weight = double.TryParse(HavenWeightBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double w) ? w : _lastInspection.RecommendedWeight;
        string prompt = string.IsNullOrWhiteSpace(HavenPromptBox.Text) ? "high quality showcase render" : HavenPromptBox.Text.Trim();

        StatusText.Text = $"Rendering Haven smoke test with <lora:{loraName}:{weight:0.00}>...";
        try
        {
            byte[] pngBytes = await HavenBridgeClient.SmokeTestRenderAsync(url, prompt, loraName, weight);
            _lastSmokePngBytes = pngBytes;
            using var ms = new MemoryStream(pngBytes);
            var bmp = new BitmapImage();
            bmp.BeginInit();
            bmp.CacheOption = BitmapCacheOption.OnLoad;
            bmp.StreamSource = ms;
            bmp.EndInit();
            bmp.Freeze();
            HavenSmokeImage.Source = bmp;
            HavenSmokePlaceholder.Visibility = Visibility.Collapsed;
            SaveSmokeBtn.IsEnabled = true;
            StatusText.Text = $"Haven smoke-test render complete for {loraName} ({LoraForge.Core.Program.FormatSize(pngBytes.Length)}).";
        }
        catch (Exception ex)
        {
            HavenTelemetryBox.Text = $"Smoke-test render error:\n{ex.Message}";
            StatusText.Text = "Haven smoke-test render failed.";
        }
        finally
        {
            HavenSmokeBtn.IsEnabled = true;
            SaveSmokeBtn.IsEnabled = _lastSmokePngBytes is { Length: > 0 };
            SetGlobalProgress(false);
        }
    }

    private void SaveSmokeRender_Click(object sender, RoutedEventArgs e)
    {
        if (_lastSmokePngBytes is null || _lastSmokePngBytes.Length == 0) return;
        string stem = _lastInspection is not null ? Path.GetFileNameWithoutExtension(_lastInspection.FilePath) : "haven_smoke";
        var dlg = new SaveFileDialog
        {
            Title = "Save Haven Smoke-Test Render",
            Filter = "PNG Image (*.png)|*.png",
            FileName = $"{stem}_smoke.png"
        };
        if (dlg.ShowDialog() != true) return;
        try
        {
            File.WriteAllBytes(dlg.FileName, _lastSmokePngBytes);
            StatusText.Text = $"Saved smoke-test render: {dlg.FileName}";
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Save Render Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    // ==================== VIDEO LORA STUDIO (WAN 2.1 / WAN 2.2 / LTX-2) ====================

    public sealed record VideoGridRow(
        string RelativePath,
        string Codec,
        string DimsDisplay,
        string FpsDisplay,
        string DurDisplay,
        bool HasCaption,
        VideoExclusionFlags Flags);

    private void BrowseVidSrc_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Directory Containing Video / GIF Clips" };
        if (dlg.ShowDialog() == true)
        {
            VidSrcDirBox.Text = dlg.FolderName;
            if (string.IsNullOrWhiteSpace(VidOutDirBox.Text))
            {
                VidOutDirBox.Text = Path.Combine(dlg.FolderName, "_lora_forge_video_staged");
            }
        }
    }

    private void BrowseVidOut_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Output Directory for Staged Video Dataset" };
        if (dlg.ShowDialog() == true) VidOutDirBox.Text = dlg.FolderName;
    }

    private void OpenVideoInTab4_Click(object sender, RoutedEventArgs e)
    {
        if (!TrainingConfigEmitter.IsVideoArchitecture(GetSelectedArch()))
        {
            EmitArchBox.SelectedIndex = 4; // Wan 2.1 T2V
        }
        if (!string.IsNullOrWhiteSpace(VidTriggerBox.Text))
        {
            EmitTriggerBox.Text = VidTriggerBox.Text.Trim();
        }
        EmitVideoFpsBox.Text = VidFpsBox.Text.Trim();
        EmitVideoFramesBox.Text = VidFramesBox.Text.Trim();
        string stagedDir = !string.IsNullOrWhiteSpace(VidOutDirBox.Text) && Directory.Exists(VidOutDirBox.Text.Trim())
            ? VidOutDirBox.Text.Trim()
            : VidSrcDirBox.Text.Trim();
        if (!string.IsNullOrWhiteSpace(stagedDir))
        {
            EmitCpuDataDirBox.Text = stagedDir;
        }
        NavEmit.IsChecked = true;
        StatusText.Text = "Switched to Tab 4 configured for Video LoRA training.";
    }

    private async void ScanVideos_Click(object sender, RoutedEventArgs e)
    {
        string dir = !string.IsNullOrWhiteSpace(VidSrcDirBox.Text) ? VidSrcDirBox.Text.Trim() : ScanDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
        {
            VidSummaryLbl.Text = "Select an existing folder containing MP4/WebM/GIF/APNG clips first.";
            return;
        }

        VidSrcDirBox.Text = dir;
        if (string.IsNullOrWhiteSpace(VidOutDirBox.Text))
        {
            VidOutDirBox.Text = Path.Combine(dir, "_lora_forge_video_staged");
        }

        _activeCts?.Cancel();
        _activeCts = new CancellationTokenSource();
        var ct = _activeCts.Token;

        ScanVideosBtn.IsEnabled = false;
        VidCancelBtn.IsEnabled = true;
        SetGlobalProgress(true, indeterminate: true);
        VidSummaryLbl.Text = "Scanning video & animated clips...";
        StatusText.Text = $"Scanning video clips in {dir}...";

        var progress = new Progress<(int Done, int Total, string File)>(p =>
        {
            if (p.Total > 0) SetGlobalProgress(true, indeterminate: false, percent: p.Done * 100.0 / p.Total);
            StatusText.Text = $"Probing clips {p.Done:N0} / {p.Total:N0}: {p.File}";
        });

        try
        {
            var report = await Task.Run(() => VideoDatasetEngine.ScanAsync(dir, new VideoScanOptions(), progress, ct), ct);
            _lastVideoReport = report;

            VideoGrid.ItemsSource = report.Entries.Select(c => new VideoGridRow(
                c.RelativePath,
                string.IsNullOrWhiteSpace(c.Codec) ? c.Format.ToString().ToLowerInvariant() : c.Codec,
                c.Width > 0 ? $"{c.Width}x{c.Height}" : "—",
                c.Fps > 0 ? $"{c.Fps:0.#}" : "—",
                c.DurationSeconds > 0 ? $"{c.DurationSeconds:0.0}s" : "—",
                c.HasCaption,
                c.Flags)).ToList();

            string ffmpegState = VideoDatasetEngine.IsFfmpegAvailable() ? "ffmpeg: OK" : "ffmpeg: missing";
            VidSummaryLbl.Text = $"{report.TotalClips:N0} clips ({report.CleanClipCount:N0} clean, {report.ClipsWithCaptions:N0} captioned, {report.DuplicateCount:N0} dupes, {report.TotalDurationSeconds / 60.0:F1} min total) | {(report.UsedFfprobe ? "ffprobe: OK" : "header-only")} | {ffmpegState}";
            StatusText.Text = $"Video audit complete: {report.CleanClipCount:N0} clean clips out of {report.TotalClips:N0}.";
        }
        catch (OperationCanceledException)
        {
            VidSummaryLbl.Text = "Video scan cancelled.";
        }
        catch (Exception ex)
        {
            VidSummaryLbl.Text = $"Video scan error: {ex.Message}";
        }
        finally
        {
            ScanVideosBtn.IsEnabled = true;
            VidCancelBtn.IsEnabled = false;
            SetGlobalProgress(false);
        }
    }

    private async void CaptionVideos_Click(object sender, RoutedEventArgs e)
    {
        string dir = !string.IsNullOrWhiteSpace(VidSrcDirBox.Text) ? VidSrcDirBox.Text.Trim() : ScanDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
        {
            VidLogBox.Text = "Select a valid video directory first.";
            return;
        }

        _activeCts?.Cancel();
        _activeCts = new CancellationTokenSource();
        var ct = _activeCts.Token;

        VidCaptionBtn.IsEnabled = false;
        VidDryRunBtn.IsEnabled = false;
        VidStageBtn.IsEnabled = false;
        VidCancelBtn.IsEnabled = true;
        SetGlobalProgress(true, indeterminate: true);

        var opts = new VideoCaptionOptions
        {
            DatasetDirectory = dir,
            Engine = VidCapEngineBox.SelectedIndex == 0 ? CaptionEngine.Wd14Onnx : CaptionEngine.VisionLlm,
            TriggerWord = VidTriggerBox.Text.Trim(),
            KeyframesPerClip = int.TryParse(VidKeyframesBox.Text, out int kf) ? Math.Clamp(kf, 1, 5) : 3,
            Wd14ModelId = (CapWd14ModelBox.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? Wd14Tagger.DefaultModelId,
            Wd14Threshold = double.TryParse(CapWd14ThresholdBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double th) ? Math.Clamp(th, 0.05, 0.99) : 0.35,
            EndpointUrl = CapEndpointBox.Text.Trim(),
            ModelName = CapModelBox.Text.Trim(),
            ApiKey = CapApiKeyBox.Text.Trim(),
            OverwriteExisting = VidOverwriteCapCheck.IsChecked == true,
            MaxClips = int.TryParse(VidMaxClipsBox.Text, out int mc) ? Math.Max(0, mc) : 0
        };

        VidLogBox.Text = $"[VIDEO KEYFRAME AUTO-CAPTION STARTED]\nDirectory : {dir}\nEngine    : {opts.Engine} | Keyframes/Clip={opts.KeyframesPerClip} | Trigger='{opts.TriggerWord}'\n";

        var progress = new Progress<(int Done, int Total, string File)>(p =>
        {
            if (p.Total > 0) SetGlobalProgress(true, indeterminate: false, percent: p.Done * 100.0 / p.Total);
            StatusText.Text = p.Total > 0 ? $"Captioning clips {p.Done:N0} / {p.Total:N0}: {p.File}" : p.File;
            AppendBoundedLog(VidLogBox, p.Total > 0 ? $"  [{p.Done}/{p.Total}] {p.File}" : $"  {p.File}");
        });

        try
        {
            var summary = await Task.Run(() => VideoDatasetEngine.CaptionVideosAsync(opts, progress, ct), ct);
            VidLogBox.AppendText($"\nDone ({summary.ResolvedModelName}): {summary.CaptionedCount:N0} captioned, {summary.SkippedExistingCount:N0} existing, {summary.SkippedDuplicateCount:N0} dupes skipped, {summary.FailedCount:N0} failed.\n");
            foreach (string err in summary.Errors.Take(10)) VidLogBox.AppendText($"  ERR: {err}\n");
            StatusText.Text = $"Video captioning complete: {summary.CaptionedCount:N0} clip captions written.";
        }
        catch (OperationCanceledException)
        {
            VidLogBox.AppendText("\n[Cancelled]\n");
        }
        catch (Exception ex)
        {
            VidLogBox.AppendText($"\n[Error] {ex.Message}\n");
        }
        finally
        {
            VidCaptionBtn.IsEnabled = true;
            VidDryRunBtn.IsEnabled = true;
            VidStageBtn.IsEnabled = true;
            VidCancelBtn.IsEnabled = false;
            SetGlobalProgress(false);
        }
    }

    private async void DryRunVideoPrep_Click(object sender, RoutedEventArgs e) => await RunVideoPrepAsync(dryRun: true);
    private async void StageVideoDataset_Click(object sender, RoutedEventArgs e) => await RunVideoPrepAsync(dryRun: false);

    private async Task RunVideoPrepAsync(bool dryRun)
    {
        if (_lastVideoReport is null)
        {
            VidLogBox.Text = "Scan a folder of video/GIF clips first.";
            return;
        }

        string outDir = string.IsNullOrWhiteSpace(VidOutDirBox.Text)
            ? Path.Combine(_lastVideoReport.RootDirectory, "_lora_forge_video_staged")
            : VidOutDirBox.Text.Trim();

        _activeCts?.Cancel();
        _activeCts = new CancellationTokenSource();
        var ct = _activeCts.Token;

        VidCaptionBtn.IsEnabled = false;
        VidDryRunBtn.IsEnabled = false;
        VidStageBtn.IsEnabled = false;
        VidCancelBtn.IsEnabled = true;
        SetGlobalProgress(true, indeterminate: true);

        var opts = new VideoPrepOptions
        {
            SourceDirectory = _lastVideoReport.RootDirectory,
            OutputDirectory = outDir,
            TriggerWord = VidTriggerBox.Text.Trim(),
            TargetWidth = int.TryParse(VidWidthBox.Text, out int w) ? Math.Clamp(w, 128, 1920) : 832,
            TargetHeight = int.TryParse(VidHeightBox.Text, out int h) ? Math.Clamp(h, 128, 1920) : 480,
            TargetFps = int.TryParse(VidFpsBox.Text, out int fps) ? Math.Clamp(fps, 8, 60) : 16,
            TargetFrameCount = int.TryParse(VidFramesBox.Text, out int fr) ? Math.Clamp(fr, 9, 257) : 49,
            TranscodeWithFfmpeg = VidTranscodeCheck.IsChecked == true,
            StripAudio = VidStripAudioCheck.IsChecked == true,
            DryRun = dryRun
        };

        VidLogBox.Text = $"{(dryRun ? "[VIDEO PREP DRY-RUN]" : "[STAGING VIDEO DATASET]")}\nTarget: {opts.TargetWidth}x{opts.TargetHeight} @ {opts.TargetFps}fps ({opts.TargetFrameCount} frames)\n";
        var progress = new Progress<(int Done, int Total, string File)>(p =>
        {
            StatusText.Text = $"Staging video clips {p.Done:N0} / {p.Total:N0}: {p.File}";
            if (p.Done <= 30 || p.Done % 25 == 0 || p.Done == p.Total)
            {
                VidLogBox.AppendText($"  [{p.Done}/{p.Total}] {p.File}\n");
                VidLogBox.ScrollToEnd();
            }
        });

        try
        {
            var summary = await Task.Run(() => VideoDatasetEngine.PrepareAsync(_lastVideoReport, opts, progress, ct), ct);
            VidLogBox.AppendText($"""

                {(summary.DryRun ? "[DRY-RUN SUMMARY]" : "[VIDEO DATASET STAGED]")}
                Output Videos : {summary.OutputVideoDirectory}
                Exported      : {summary.ExportedClips:N0} (Transcoded: {summary.TranscodedClips:N0}, Hardlinked: {summary.HardlinkedClips:N0}, Copied: {summary.CopiedClips:N0})
                Captions      : {summary.CaptionsPreserved:N0} preserved, {summary.CaptionsWritten:N0} synthesized
                Skipped/Fail  : {summary.SkippedClips:N0} skipped, {summary.FailedClips:N0} failed
                Manifest      : {summary.ManifestPath}
                Musubi TOML   : {summary.MusubiTomlPath}
                """);
            foreach (string err in summary.Errors.Take(10)) VidLogBox.AppendText($"\n  ERR: {err}");
            StatusText.Text = $"Video staging complete: {summary.ExportedClips:N0} clips ready for Wan/LTX training.";
        }
        catch (OperationCanceledException)
        {
            VidLogBox.AppendText("\n[Cancelled]\n");
        }
        catch (Exception ex)
        {
            VidLogBox.AppendText($"\n[Error] {ex.Message}\n");
        }
        finally
        {
            VidCaptionBtn.IsEnabled = true;
            VidDryRunBtn.IsEnabled = true;
            VidStageBtn.IsEnabled = true;
            VidCancelBtn.IsEnabled = false;
            SetGlobalProgress(false);
        }
    }
}
