using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

namespace LoraForge.Core;

/// <summary>Result returned by LocalCpuTrainer.RunTrainingAsync.</summary>
public sealed record LocalCpuTrainingResult
{
    public required string WorkDirectory { get; init; }
    public required string ScriptPath { get; init; }
    public required string ExpectedOutputSafeTensors { get; init; }
    public bool OutputExists { get; init; }
    public int ExitCode { get; init; }
    public TimeSpan Elapsed { get; init; }
}

/// <summary>
/// Zero-NuGet local CPU-only PyTorch/diffusers LoRA training runner.
/// Bootstraps an isolated private Python venv under LocalAppData (never touches global pip),
/// emits CPU-optimized pre-caching trainers, and streams live step/loss telemetry back to UI or CLI.
/// </summary>
public static class LocalCpuTrainer
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    public static string GetVenvDirectory() => Path.Combine(Wd14Tagger.GetAppDataRoot(), "train-cpu-venv");

    public static string GetVenvPythonPath(string? venvDir = null)
    {
        string root = venvDir ?? GetVenvDirectory();
        return RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? Path.Combine(root, "Scripts", "python.exe")
            : Path.Combine(root, "bin", "python");
    }

    public static string GetVenvPipPath(string? venvDir = null)
    {
        string root = venvDir ?? GetVenvDirectory();
        return RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? Path.Combine(root, "Scripts", "pip.exe")
            : Path.Combine(root, "bin", "pip");
    }

    /// <summary>Ensures the isolated private CPU training venv has PyTorch CPU, diffusers, peft, transformers, and safetensors.</summary>
    public static async Task<string> EnsureEnvironmentAsync(
        bool includeVideoDeps = false,
        IProgress<string>? log = null,
        CancellationToken ct = default,
        string? customVenvDir = null)
    {
        string venvDir = customVenvDir ?? GetVenvDirectory();
        Directory.CreateDirectory(Path.GetDirectoryName(venvDir) ?? Wd14Tagger.GetAppDataRoot());

        string venvPython = GetVenvPythonPath(venvDir);
        string venvPip = GetVenvPipPath(venvDir);

        if (!File.Exists(venvPython))
        {
            var (hostExe, hostPrefix) = await FindSystemPythonAsync(ct).ConfigureAwait(false);
            log?.Report($"[CPU-ENV] Creating isolated PyTorch CPU training venv at {venvDir}...");
            var createArgs = new List<string>(hostPrefix) { "-m", "venv", venvDir };
            var (code, _, stderr) = await RunCapturedAsync(hostExe, createArgs, ct).ConfigureAwait(false);
            if (code != 0 || !File.Exists(venvPython))
            {
                throw new InvalidOperationException($"Failed to create Python venv at {venvDir}: {stderr.Trim()}");
            }
        }

        string probeImport = includeVideoDeps
            ? "import torch, diffusers, peft, transformers, accelerate, safetensors, PIL, imageio"
            : "import torch, diffusers, peft, transformers, accelerate, safetensors, PIL";

        var (probeCode, _, _) = await RunCapturedAsync(venvPython, ["-c", probeImport], ct).ConfigureAwait(false);
        if (probeCode != 0)
        {
            log?.Report("[CPU-ENV] Installing official PyTorch CPU wheel into isolated venv (one-time setup)...");
            int torchCode = await RunStreamingAsync(
                venvPip,
                ["install", "--disable-pip-version-check", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"],
                workingDir: venvDir,
                log,
                ct).ConfigureAwait(false);
            if (torchCode != 0)
            {
                throw new InvalidOperationException($"Failed installing PyTorch CPU wheel in isolated venv (exit {torchCode}).");
            }

            var extraPkgs = new List<string>
            {
                "install", "--disable-pip-version-check",
                "diffusers", "peft", "transformers", "accelerate", "safetensors", "pillow", "sentencepiece"
            };
            if (includeVideoDeps)
            {
                extraPkgs.Add("imageio[ffmpeg]");
            }

            log?.Report("[CPU-ENV] Installing diffusers, peft, transformers, accelerate, and safetensors into isolated venv...");
            int depsCode = await RunStreamingAsync(venvPip, extraPkgs, workingDir: venvDir, log, ct).ConfigureAwait(false);
            if (depsCode != 0)
            {
                throw new InvalidOperationException($"Failed installing diffusers/peft dependencies in isolated venv (exit {depsCode}).");
            }

            var (freezeCode, freezeOut, _) = await RunCapturedAsync(venvPip, ["freeze"], ct).ConfigureAwait(false);
            if (freezeCode == 0 && !string.IsNullOrWhiteSpace(freezeOut))
            {
                await File.WriteAllTextAsync(Path.Combine(venvDir, "requirements.txt"), freezeOut, Utf8NoBom, ct).ConfigureAwait(false);
            }
        }

        return venvPython;
    }

    /// <summary>
    /// Emits a LocalCpu training bundle into <paramref name="workDirectory"/> and runs CPU LoRA training
    /// directly on the local CPU with live streaming logs and clean process-tree cancellation.
    /// </summary>
    public static async Task<LocalCpuTrainingResult> RunTrainingAsync(
        TrainingProfile profile,
        string workDirectory,
        string datasetDirectory,
        int maxSteps = 0,
        int maxSamples = 0,
        int threads = 0,
        IProgress<string>? log = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(profile);
        if (string.IsNullOrWhiteSpace(datasetDirectory) || !Directory.Exists(datasetDirectory))
        {
            throw new DirectoryNotFoundException($"Dataset directory not found: {datasetDirectory}");
        }

        string workDir = Path.GetFullPath(workDirectory);
        string dataDir = Path.GetFullPath(datasetDirectory);
        Directory.CreateDirectory(workDir);

        var cpuProfile = profile with { Backend = ComputeTarget.LocalCpu };
        bool isVideo = TrainingConfigEmitter.IsVideoArchitecture(cpuProfile.Architecture);
        string scriptName = isVideo ? "train_video_lora_cpu.py" : "train_lora_cpu.py";

        log?.Report($"[CPU-TRAIN] Writing Local CPU training bundle to {workDir}...");
        var plan = TrainingConfigEmitter.BuildPlan(cpuProfile);
        TrainingConfigEmitter.WritePlanToDirectory(plan, workDir);

        string pythonExe = await EnsureEnvironmentAsync(includeVideoDeps: isVideo, log, ct).ConfigureAwait(false);
        string scriptPath = Path.Combine(workDir, scriptName);
        string safeProject = DatasetPrepEngine.SanitizeFolderToken(cpuProfile.ProjectName);
        string expectedOut = Path.Combine(workDir, "output", safeProject, $"{safeProject}.safetensors");

        var args = new List<string>
        {
            scriptPath,
            "--data-dir", dataDir,
            "--epochs", Math.Max(1, cpuProfile.Epochs).ToString(CultureInfo.InvariantCulture)
        };
        if (!string.IsNullOrWhiteSpace(cpuProfile.BaseModelId))
        {
            args.Add("--model");
            args.Add(cpuProfile.BaseModelId.Trim());
        }
        if (maxSteps > 0)
        {
            args.Add("--max-steps");
            args.Add(maxSteps.ToString(CultureInfo.InvariantCulture));
        }
        if (maxSamples > 0)
        {
            args.Add("--max-samples");
            args.Add(maxSamples.ToString(CultureInfo.InvariantCulture));
        }
        if (threads > 0)
        {
            args.Add("--threads");
            args.Add(threads.ToString(CultureInfo.InvariantCulture));
        }

        log?.Report($"[CPU-TRAIN] Launching {scriptName} on local CPU (dataset: {dataDir})...");
        var sw = Stopwatch.StartNew();
        int exitCode = await RunStreamingAsync(pythonExe, args, workDir, log, ct).ConfigureAwait(false);
        sw.Stop();

        return new LocalCpuTrainingResult
        {
            WorkDirectory = workDir,
            ScriptPath = scriptPath,
            ExpectedOutputSafeTensors = expectedOut,
            OutputExists = File.Exists(expectedOut),
            ExitCode = exitCode,
            Elapsed = sw.Elapsed
        };
    }

    private static async Task<int> RunStreamingAsync(
        string fileName,
        IEnumerable<string> arguments,
        string workingDir,
        IProgress<string>? log,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            WorkingDirectory = workingDir,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        psi.Environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1";
        psi.Environment["KMP_BLOCKTIME"] = "0";
        psi.Environment["OMP_WAIT_POLICY"] = "PASSIVE";
        foreach (string a in arguments)
        {
            psi.ArgumentList.Add(a);
        }

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to start '{fileName}'.");
        using var cancelReg = ct.Register(() =>
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
        });

        async Task PumpAsync(StreamReader reader, string prefix)
        {
            while (true)
            {
                string? line = await reader.ReadLineAsync(CancellationToken.None).ConfigureAwait(false);
                if (line is null) break;
                if (!string.IsNullOrWhiteSpace(line))
                {
                    log?.Report(string.IsNullOrEmpty(prefix) ? line : $"{prefix}{line}");
                }
            }
        }

        var tOut = PumpAsync(proc.StandardOutput, "");
        var tErr = PumpAsync(proc.StandardError, "[stderr] ");
        await proc.WaitForExitAsync(ct).ConfigureAwait(false);
        await Task.WhenAll(tOut, tErr).ConfigureAwait(false);
        return proc.ExitCode;
    }

    private static async Task<(string Exe, string[] Prefix)> FindSystemPythonAsync(CancellationToken ct)
    {
        var candidates = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? new (string, string[])[] { ("python", []), ("py", ["-3"]), ("python3", []) }
            : new (string, string[])[] { ("python3", []), ("python", []) };

        foreach (var (exe, prefix) in candidates)
        {
            try
            {
                var args = new List<string>(prefix) { "--version" };
                var (code, _, _) = await RunCapturedAsync(exe, args, ct).ConfigureAwait(false);
                if (code == 0) return (exe, prefix);
            }
            catch { }
        }
        throw new InvalidOperationException("Python 3 was not found on PATH. Install Python 3.10+ for Local CPU Training.");
    }

    private static async Task<(int ExitCode, string Stdout, string Stderr)> RunCapturedAsync(
        string fileName,
        IEnumerable<string> arguments,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        foreach (string a in arguments) psi.ArgumentList.Add(a);

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to start '{fileName}'.");
        using var cancelReg = ct.Register(() =>
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
        });

        var outTask = proc.StandardOutput.ReadToEndAsync(CancellationToken.None);
        var errTask = proc.StandardError.ReadToEndAsync(CancellationToken.None);
        await proc.WaitForExitAsync(ct).ConfigureAwait(false);
        return (proc.ExitCode, await outTask.ConfigureAwait(false), await errTask.ConfigureAwait(false));
    }
}
