// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.IO;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using LoraForge.Core;

namespace LoraForge.App;

/// <summary>
/// Hardware-backed Windows Imaging Component (WIC) perceptual hasher supporting JPEG, WebP, PNG,
/// and BMP via WPF's native imaging stack with zero NuGet packages.
/// </summary>
public static class WicPerceptualHasher
{
    /// <summary>Decodes any WIC-supported static image to a 9x8 grayscale grid and computes its 64-bit dHash.</summary>
    public static ulong? ComputeDHash64(string filePath)
    {
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            var decoder = BitmapDecoder.Create(fs, BitmapCreateOptions.IgnoreColorProfile, BitmapCacheOption.OnLoad);
            if (decoder.Frames.Count == 0) return null;

            BitmapSource frame = decoder.Frames[0];
            if (frame.PixelWidth <= 0 || frame.PixelHeight <= 0) return null;

            var scaled = new TransformedBitmap(
                frame,
                new ScaleTransform(9.0 / frame.PixelWidth, 8.0 / frame.PixelHeight));

            var gray = new FormatConvertedBitmap(scaled, PixelFormats.Gray8, null, 0);
            int w = gray.PixelWidth;
            int h = gray.PixelHeight;
            if (w <= 0 || h <= 0) return null;

            byte[] pixels = new byte[w * h];
            gray.CopyPixels(pixels, w, 0);

            if (w == 9 && h == 8)
            {
                return PerceptualHasher.ComputeDHash64FromGrayscale9x8(pixels);
            }

            return PerceptualHasher.ComputeDHash64FromPixels(w, h, pixels, bytesPerPixel: 1);
        }
        catch
        {
            return PerceptualHasher.TryComputeDHash64(filePath);
        }
    }

    /// <summary>
    /// Decodes any WIC-supported image (JPEG, PNG, WebP, BMP), scales its longest edge to at most
    /// <paramref name="maxEdge"/> pixels, and encodes a compact RGB JPEG safe for llama.cpp / Ollama mtmd.
    /// </summary>
    public static (byte[] Bytes, MediaFormat Format)? PrepareVisionJpeg(string filePath, int maxEdge = 512)
    {
        try
        {
            int cap = Math.Clamp(maxEdge, 128, 2048);
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            var decoder = BitmapDecoder.Create(fs, BitmapCreateOptions.IgnoreColorProfile, BitmapCacheOption.OnLoad);
            if (decoder.Frames.Count == 0) return null;

            BitmapSource frame = decoder.Frames[0];
            int w = frame.PixelWidth;
            int h = frame.PixelHeight;
            if (w <= 0 || h <= 0) return null;

            BitmapSource source = frame;
            int longest = Math.Max(w, h);
            if (longest > cap)
            {
                double scale = (double)cap / longest;
                source = new TransformedBitmap(frame, new ScaleTransform(scale, scale));
            }

            if (source.Format != PixelFormats.Bgr24)
            {
                source = new FormatConvertedBitmap(source, PixelFormats.Bgr24, null, 0);
            }

            var encoder = new JpegBitmapEncoder { QualityLevel = 85 };
            encoder.Frames.Add(BitmapFrame.Create(source));
            using var ms = new MemoryStream();
            encoder.Save(ms);
            return (ms.ToArray(), MediaFormat.Jpeg);
        }
        catch
        {
            return null;
        }
    }
}
