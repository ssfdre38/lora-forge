using System.Globalization;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media.Imaging;
using LoraForge.Core;
using Microsoft.Win32;

namespace LoraForge.App;

public partial class MainWindow : Window
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private DatasetAuditReport? _lastReport;
    private SafeTensorsInspection? _lastInspection;
    private IReadOnlyDictionary<string, string> _lastEmittedFiles = new Dictionary<string, string>();
    private List<EntryGridRow> _allGridRows = new();
    private CancellationTokenSource? _activeCts;
    private EntryGridRow? _selectedRow;
    private bool _isLoaded;
    private bool _syncingTrigger;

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
        _isLoaded = true;
        RefreshEmitPreview();
    }

    private void Window_StateChanged(object? sender, EventArgs e)
    {
        RootFrameBorder.Margin = WindowState == WindowState.Maximized ? new Thickness(7) : new Thickness(0);
    }

    private void TitleBar_MouseDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ClickCount == 2)
        {
            Maximize_Click(sender, e);
            return;
        }
        if (e.LeftButton == MouseButtonState.Pressed) DragMove();
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;

    private void Maximize_Click(object sender, RoutedEventArgs e) =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void Close_Click(object sender, RoutedEventArgs e)
    {
        _activeCts?.Cancel();
        Close();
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
        ViewEmit.Visibility = NavEmit.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        ViewInspect.Visibility = NavInspect.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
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
        StatusText.Text = $"Scanning {rootDir}...";

        int targetRes = int.TryParse((ScanTargetResBox.SelectedItem as ComboBoxItem)?.Content?.ToString(), out int r) ? r : 512;
        int minSide = int.TryParse(ScanMinSideBox.Text, out int ms) ? ms : 384;
        double maxAr = double.TryParse(ScanMaxAspectBox.Text, CultureInfo.InvariantCulture, out double ar) ? ar : 2.2;
        bool hash = ScanHashCheck.IsChecked == true;

        var opts = new DatasetScanOptions
        {
            TargetResolution = targetRes,
            MinShortSide = minSide,
            MaxAspectRatio = maxAr,
            ComputeContentHashes = hash
        };

        var progress = new Progress<int>(cnt => StatusText.Text = $"Scanned {cnt:N0} files...");

        try
        {
            var report = await Task.Run(() => DatasetScanner.Scan(rootDir, opts, progress, ct), ct);
            _lastReport = report;
            BindAuditReport(report);
            StatusText.Text = $"Scan complete: {report.CuratedCleanCount:N0} clean candidates out of {report.TotalFiles:N0} files ({LoraForge.Core.Program.FormatSize(report.CleanBytes)}).";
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
        }
    }

    private void BindAuditReport(DatasetAuditReport report)
    {
        KpiClean.Text = report.CuratedCleanCount.ToString("N0");
        KpiDupes.Text = report.DuplicateCount.ToString("N0");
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
            3 => filtered.Where(r => r.Flags.HasFlag(ExclusionFlags.DuplicateHash)),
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
        CapCancelBtn.IsEnabled = true;

        var opts = new AutoCaptionOptions
        {
            DatasetDirectory = targetDir,
            EndpointUrl = CapEndpointBox.Text.Trim(),
            ModelName = CapModelBox.Text.Trim(),
            ApiKey = CapApiKeyBox.Text.Trim(),
            TriggerWord = PrepTriggerBox.Text.Trim(),
            MaxConcurrency = int.TryParse(CapConcurrencyBox.Text, out int c) ? Math.Clamp(c, 1, 16) : 2,
            MaxImages = int.TryParse(CapMaxBox.Text, out int mx) ? Math.Max(0, mx) : 0,
            OverwriteExisting = CapOverwriteCheck.IsChecked == true
        };

        PrepLogBox.Text = $"[AUTO-CAPTION STARTED]\nDirectory : {targetDir}\nEndpoint  : {opts.EndpointUrl} ({opts.ModelName})\n";
        var progress = new Progress<(int Done, int Total, string File)>(p =>
        {
            StatusText.Text = $"Auto-captioning {p.Done:N0} / {p.Total:N0}: {p.File}";
        });

        try
        {
            var summary = await AutoCaptioner.CaptionDirectoryAsync(opts, progress, ct);
            var sb = new StringBuilder(PrepLogBox.Text);
            sb.AppendLine($"Total Images : {summary.TotalImages:N0}");
            sb.AppendLine($"Captioned    : {summary.CaptionedCount:N0}");
            sb.AppendLine($"Skipped      : {summary.SkippedExistingCount:N0}");
            sb.AppendLine($"Failed       : {summary.FailedCount:N0}");
            foreach (string err in summary.Errors.Take(15))
            {
                sb.AppendLine($"  ERR: {err}");
            }
            PrepLogBox.Text = sb.ToString();
            StatusText.Text = $"Auto-caption complete: {summary.CaptionedCount:N0} written, {summary.SkippedExistingCount:N0} skipped, {summary.FailedCount:N0} failed.";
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
            CapCancelBtn.IsEnabled = false;
        }
    }

    private void EmitArchChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_isLoaded) return;
        BaseModelArch arch = GetSelectedArch();
        var defaults = TrainingConfigEmitter.CreateDefaultProfile(arch, GetSelectedBackend());
        EmitResBox.Text = defaults.Resolution.ToString();
        EmitRankBox.Text = defaults.NetworkDim.ToString();
        RefreshEmitPreview();
    }

    private void EmitParamChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_isLoaded) return;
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
        _ => BaseModelArch.Sdxl
    };

    private ComputeTarget GetSelectedBackend() =>
        EmitBackendBox.SelectedIndex == 1 ? ComputeTarget.CloudTpuXla : ComputeTarget.CudaSdScripts;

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
        EmitScheduleLbl.Text = $"Schedule: {plan.TotalSteps:N0} steps ({plan.StepsPerEpoch:N0}/epoch) | Eff. Batch {plan.EffectiveBatchSize} | Est. ~{plan.EstimatedVramGb:0.0} GB VRAM";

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
        ShowSelectedEmittedFile();
        return plan;
    }

    private void EmitPreviewFileSelect_Changed(object sender, SelectionChangedEventArgs e) => ShowSelectedEmittedFile();

    private void ShowSelectedEmittedFile()
    {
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
            WriteSidecarBtn.IsEnabled = true;
            DeployHavenBtn.IsEnabled = true;

            var sb = new StringBuilder();
            sb.AppendLine($"File              : {info.FilePath}");
            sb.AppendLine($"File Size         : {LoraForge.Core.Program.FormatSize(info.FileSizeBytes)}");
            sb.AppendLine($"Tensors / Data    : {info.TensorCount:N0} tensors ({LoraForge.Core.Program.FormatSize(info.TotalTensorBytes)})");
            sb.AppendLine($"Detected Arch     : {info.DetectedArchitecture ?? "Unknown"}");
            sb.AppendLine($"Rank / Alpha      : dim={info.InferredRank?.ToString() ?? "?"} | alpha={info.NetworkAlpha?.ToString("0.##", CultureInfo.InvariantCulture) ?? "?"}");
            sb.AppendLine($"Recommended Weight: {info.RecommendedWeight:0.00} (Haven Diffusion heuristic)");
            sb.AppendLine($"Output Name       : {info.OutputName ?? "N/A"}");
            sb.AppendLine($"Base Model        : {info.BaseModelName ?? info.BaseModelVersion ?? "N/A"}");
            sb.AppendLine($"Resolution        : {info.Resolution ?? "N/A"}");
            sb.AppendLine($"Steps / Optimizer : {info.Steps ?? "N/A"} | {info.Optimizer ?? "N/A"}");
            sb.AppendLine($"Triggers          : {(info.Triggers.Count > 0 ? string.Join(", ", info.Triggers) : "None detected")}");
            if (info.TopTags.Count > 0)
            {
                sb.AppendLine($"Top Tags          : {string.Join(", ", info.TopTags)}");
            }
            sb.AppendLine($"Sibling Sidecar   : {info.SidecarPath ?? "None (click 'Write Haven .json Sidecar' to create)"}");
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
            WriteSidecarBtn.IsEnabled = false;
            DeployHavenBtn.IsEnabled = false;
            InspectOutputBox.Text = $"Inspection error: {ex.Message}";
        }
    }

    private void WriteHavenSidecar_Click(object sender, RoutedEventArgs e)
    {
        if (_lastInspection is null) return;
        try
        {
            string written = SafeTensorsInspector.WriteHavenSidecar(_lastInspection, InspectTriggerOverrideBox.Text.Trim());
            InspectAdapter(_lastInspection.FilePath);
            StatusText.Text = $"Wrote Haven Diffusion sidecar: {written}";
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
            Title = "Select Haven Diffusion lora-models Directory",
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

            StatusText.Text = $"Deployed {Path.GetFileName(dstWeights)} + {Path.GetFileName(dstInfoPath)} to {dlg.FolderName}.";
            MessageBox.Show(
                $"Deployed LoRA and Haven sidecar:\n\n{dstWeights}\n{dstInfoPath}",
                "Deployed to Haven",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Deploy Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }
}
