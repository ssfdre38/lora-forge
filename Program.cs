namespace LoraForge.Launcher;

/// <summary>
/// Unified root entrypoint so `dotnet run` works directly from the repository root:
/// - `dotnet run`                    -> Launches the WPF Workbench on Windows (or prints CLI help on Linux/macOS)
/// - `dotnet run -- ui`              -> Explicitly launches the WPF Workbench on Windows
/// - `dotnet run -- test`            -> Runs the full LoRA Forge unit test suite
/// - `dotnet run -- <cli-command>`   -> Delegates to LoraForge.Core CLI (scan, prep, caption, tags, emit, inspect, convert, haven-check)
/// </summary>
internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
#if LORAFORGE_WINDOWS_UI
        LoraForge.Core.AutoCaptioner.DefaultImagePreprocessor = LoraForge.App.WicPerceptualHasher.PrepareVisionJpeg;
#endif
        if (args.Length == 0)
        {
#if LORAFORGE_WINDOWS_UI
            return LaunchWpfWorkbench();
#else
            PrintRootUsage();
            return 0;
#endif
        }

        string cmd = args[0].ToLowerInvariant();
        return cmd switch
        {
            "-h" or "--help" or "help" => PrintHelpAndExit(),
            "ui" or "gui" or "app" or "workbench" => LaunchUiOrNotify(),
            "test" or "tests" => LoraForge.Tests.TestRunner.Main(),
            _ => LoraForge.Core.Program.Main(args)
        };
    }

    private static int LaunchUiOrNotify()
    {
#if LORAFORGE_WINDOWS_UI
        return LaunchWpfWorkbench();
#else
        Console.Error.WriteLine("The LoRA Forge WPF Workbench requires Windows. All CLI commands and `dotnet run -- test` run natively on Linux/macOS.");
        return 1;
#endif
    }

#if LORAFORGE_WINDOWS_UI
    private static int LaunchWpfWorkbench()
    {
        var app = new System.Windows.Application
        {
            ShutdownMode = System.Windows.ShutdownMode.OnMainWindowClose
        };
        app.DispatcherUnhandledException += (_, exArgs) =>
        {
            System.Windows.MessageBox.Show(
                exArgs.Exception.Message,
                "LoRA Forge Error",
                System.Windows.MessageBoxButton.OK,
                System.Windows.MessageBoxImage.Error);
            exArgs.Handled = true;
        };
        var window = new LoraForge.App.MainWindow();
        app.Run(window);
        return 0;
    }
#endif

    private static int PrintHelpAndExit()
    {
        PrintRootUsage();
        return 0;
    }

    private static void PrintRootUsage()
    {
        Console.WriteLine("""
            LoRA Forge — Unified Root Launcher (.NET 10)

            Quick Usage (from repo root):
              dotnet run                           Launch WPF Workbench (Windows)
              dotnet run -- ui                     Launch WPF Workbench (Windows)
              dotnet run -- test                   Run full unit test suite
              dotnet run -- scan        <dir>      Audit dataset headers, SHA-256 & dHash near-dupes
              dotnet run -- prep        <src> <dst> Stage curated Kohya/Diffusers dataset (--hardlink)
              dotnet run -- caption     <dir>      Batch VLM auto-captioning (Ollama / OpenAI API)
              dotnet run -- tags        <dir>      Tag coverage analytics & bulk caption hygiene
              dotnet run -- emit        <out_dir>  Emit CUDA sd-scripts or multi-chip Cloud TPU jobs
              dotnet run -- inspect     <file>     Inspect .safetensors rank, arch, triggers & warnings
              dotnet run -- convert     <in> <out> Streaming binary PEFT -> Haven .safetensors converter
              dotnet run -- haven-check            Probe live Haven Diffusion /api/telemetry
            """);
    }
}
