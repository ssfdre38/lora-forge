// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Buffers.Binary;
using System.IO.Compression;
using System.Numerics;

namespace LoraForge.Core;

/// <summary>
/// Zero-dependency 64-bit Difference Hash (dHash) perceptual fingerprinting engine and
/// exact pigeonhole-banded Hamming matcher for detecting resized or re-encoded near-duplicates.
/// </summary>
public static class PerceptualHasher
{
    /// <summary>Computes hardware POPCNT Hamming distance between two 64-bit perceptual hashes.</summary>
    public static int HammingDistance(ulong a, ulong b) => BitOperations.PopCount(a ^ b);

    /// <summary>Computes a 64-bit horizontal gradient dHash from a 9x8 (72-byte) row-major grayscale grid.</summary>
    public static ulong ComputeDHash64FromGrayscale9x8(ReadOnlySpan<byte> grid9x8)
    {
        if (grid9x8.Length < 72)
        {
            throw new ArgumentException("Expected at least 72 grayscale bytes (9x8 grid).", nameof(grid9x8));
        }

        ulong hash = 0;
        int bit = 0;
        for (int y = 0; y < 8; y++)
        {
            int row = y * 9;
            for (int x = 0; x < 8; x++)
            {
                if (grid9x8[row + x] > grid9x8[row + x + 1])
                {
                    hash |= 1UL << bit;
                }
                bit++;
            }
        }
        return hash;
    }

    /// <summary>Downsamples an arbitrary RGB/RGBA/BGR/BGRA/Gray pixel buffer via area averaging into a 9x8 dHash.</summary>
    public static ulong ComputeDHash64FromPixels(
        int width,
        int height,
        ReadOnlySpan<byte> pixels,
        int bytesPerPixel,
        bool isBgr = false,
        bool bottomUp = false,
        int stride = 0)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (bytesPerPixel is not (1 or 2 or 3 or 4)) throw new ArgumentOutOfRangeException(nameof(bytesPerPixel));

        int rowStride = stride > 0 ? stride : width * bytesPerPixel;
        Span<byte> grid = stackalloc byte[72];

        for (int gy = 0; gy < 8; gy++)
        {
            int y0 = gy * height / 8;
            int y1 = Math.Max(y0 + 1, (gy + 1) * height / 8);

            for (int gx = 0; gx < 9; gx++)
            {
                int x0 = gx * width / 9;
                int x1 = Math.Max(x0 + 1, (gx + 1) * width / 9);

                long sum = 0;
                int count = 0;
                for (int y = y0; y < y1; y++)
                {
                    int srcY = bottomUp ? (height - 1 - y) : y;
                    int rowOff = srcY * rowStride;
                    for (int x = x0; x < x1; x++)
                    {
                        int off = rowOff + x * bytesPerPixel;
                        if (off + bytesPerPixel > pixels.Length) continue;
                        int lum;
                        if (bytesPerPixel <= 2)
                        {
                            lum = pixels[off];
                        }
                        else
                        {
                            byte r = isBgr ? pixels[off + 2] : pixels[off];
                            byte g = pixels[off + 1];
                            byte b = isBgr ? pixels[off] : pixels[off + 2];
                            lum = (77 * r + 150 * g + 29 * b) >> 8;
                        }
                        sum += lum;
                        count++;
                    }
                }

                grid[gy * 9 + gx] = count > 0 ? (byte)(sum / count) : (byte)0;
            }
        }

        return ComputeDHash64FromGrayscale9x8(grid);
    }

    /// <summary>
    /// Built-in zero-dependency perceptual hash extractor supporting uncompressed BMP and
    /// 8-bit non-interlaced PNG (Gray/RGB/RGBA) cross-platform. Returns null for unsupported formats.
    /// </summary>
    public static ulong? TryComputeDHash64(string filePath)
    {
        try
        {
            var fi = new FileInfo(filePath);
            if (!fi.Exists || fi.Length < 24 || fi.Length > 32 * 1024 * 1024) return null;

            byte[] data = File.ReadAllBytes(filePath);
            if (data.Length >= 26 && data[0] == (byte)'B' && data[1] == (byte)'M')
            {
                return TryHashBmp(data);
            }
            if (data.Length >= 33 && data.AsSpan(0, 8).SequenceEqual(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A }))
            {
                return TryHashPng(data);
            }
            return null;
        }
        catch
        {
            return null;
        }
    }

    private static ulong? TryHashBmp(ReadOnlySpan<byte> data)
    {
        int pixelOffset = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(10, 4));
        int dibSize = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(14, 4));
        if (dibSize < 40 || pixelOffset < 54 || pixelOffset >= data.Length) return null;

        int width = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(18, 4));
        int rawHeight = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(22, 4));
        ushort bpp = BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(28, 2));
        int compression = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(30, 4));
        if (width <= 0 || rawHeight == 0 || compression != 0 || (bpp != 24 && bpp != 32)) return null;

        int height = Math.Abs(rawHeight);
        bool bottomUp = rawHeight > 0;
        int bytesPerPx = bpp / 8;
        int stride = ((width * bytesPerPx + 3) / 4) * 4;
        if ((long)pixelOffset + (long)stride * height > data.Length) return null;

        return ComputeDHash64FromPixels(width, height, data[pixelOffset..], bytesPerPx, isBgr: true, bottomUp: bottomUp, stride: stride);
    }

    private static ulong? TryHashPng(byte[] data)
    {
        ReadOnlySpan<byte> span = data;
        if (!span.Slice(12, 4).SequenceEqual("IHDR"u8)) return null;

        int width = (int)BinaryPrimitives.ReadUInt32BigEndian(span.Slice(16, 4));
        int height = (int)BinaryPrimitives.ReadUInt32BigEndian(span.Slice(20, 4));
        byte bitDepth = span[24];
        byte colorType = span[25];
        byte interlace = span[28];

        if (width <= 0 || height <= 0 || width > 8192 || height > 8192 || bitDepth != 8 || interlace != 0)
        {
            return null;
        }

        int bpp = colorType switch
        {
            0 => 1, // Grayscale
            2 => 3, // RGB
            4 => 2, // Gray + Alpha
            6 => 4, // RGBA
            _ => 0  // Indexed palette (3) omitted for simplicity
        };
        if (bpp == 0) return null;

        // Gather IDAT payload chunks.
        using var idatStream = new MemoryStream();
        int offset = 8;
        while (offset + 12 <= data.Length)
        {
            uint len = BinaryPrimitives.ReadUInt32BigEndian(span.Slice(offset, 4));
            ReadOnlySpan<byte> type = span.Slice(offset + 4, 4);
            long dataStart = (long)offset + 8;
            long next = dataStart + len + 4;
            if (next > data.Length || next <= offset) break;

            if (type.SequenceEqual("IDAT"u8))
            {
                idatStream.Write(data, (int)dataStart, (int)len);
            }
            else if (type.SequenceEqual("IEND"u8))
            {
                break;
            }
            offset = (int)next;
        }

        if (idatStream.Length == 0) return null;
        idatStream.Position = 0;

        int rowBytes = width * bpp;
        long expectedRaw = (long)(rowBytes + 1) * height;
        if (expectedRaw > 64 * 1024 * 1024) return null;

        byte[] raw = new byte[expectedRaw];
        using (var zlib = new ZLibStream(idatStream, CompressionMode.Decompress))
        {
            int filled = 0;
            while (filled < raw.Length)
            {
                int n = zlib.Read(raw, filled, raw.Length - filled);
                if (n <= 0) break;
                filled += n;
            }
            if (filled < raw.Length) return null;
        }

        // Unfilter PNG scanlines into contiguous pixel buffer.
        byte[] pixels = new byte[(long)rowBytes * height];
        for (int y = 0; y < height; y++)
        {
            int srcOff = y * (rowBytes + 1);
            byte filter = raw[srcOff];
            int dstOff = y * rowBytes;
            int prevOff = (y - 1) * rowBytes;

            for (int x = 0; x < rowBytes; x++)
            {
                byte val = raw[srcOff + 1 + x];
                byte a = x >= bpp ? pixels[dstOff + x - bpp] : (byte)0;
                byte b = y > 0 ? pixels[prevOff + x] : (byte)0;
                byte c = (x >= bpp && y > 0) ? pixels[prevOff + x - bpp] : (byte)0;

                byte recon = filter switch
                {
                    0 => val,
                    1 => (byte)(val + a),
                    2 => (byte)(val + b),
                    3 => (byte)(val + ((a + b) >> 1)),
                    4 => (byte)(val + PaethPredictor(a, b, c)),
                    _ => val
                };
                pixels[dstOff + x] = recon;
            }
        }

        return ComputeDHash64FromPixels(width, height, pixels, bpp, isBgr: false, bottomUp: false, stride: rowBytes);
    }

    private static byte PaethPredictor(byte a, byte b, byte c)
    {
        int p = a + b - c;
        int pa = Math.Abs(p - a);
        int pb = Math.Abs(p - b);
        int pc = Math.Abs(p - c);
        if (pa <= pb && pa <= pc) return a;
        return pb <= pc ? b : c;
    }

    /// <summary>
    /// Fast exact near-duplicate index using 8-band 8-bit pigeonhole bucketing for Hamming distances &lt;= 7
    /// (with linear fallback for higher thresholds).
    /// </summary>
    public sealed class NearDuplicateIndex
    {
        private readonly int _maxDistance;
        private readonly List<(ulong Hash, string Path)> _primaries = new();
        private readonly List<int>[]? _bands;

        public NearDuplicateIndex(int maxDistance)
        {
            _maxDistance = Math.Clamp(maxDistance, 0, 32);
            if (_maxDistance <= 7)
            {
                _bands = new List<int>[8 * 256];
            }
        }

        /// <summary>Returns the relative path of an existing primary match within threshold, or adds this image as a new primary.</summary>
        public string? FindMatchOrInsert(ulong hash, string relativePath)
        {
            if (_bands is not null)
            {
                // By the pigeonhole principle, two 64-bit hashes with Hamming distance <= 7 must agree in at least one 8-bit band.
                for (int band = 0; band < 8; band++)
                {
                    int bucket = (band << 8) | (int)((hash >> (band * 8)) & 0xFFUL);
                    List<int>? candidates = _bands[bucket];
                    if (candidates is null) continue;
                    foreach (int idx in candidates)
                    {
                        var entry = _primaries[idx];
                        if (HammingDistance(hash, entry.Hash) <= _maxDistance)
                        {
                            return entry.Path;
                        }
                    }
                }

                int newIdx = _primaries.Count;
                _primaries.Add((hash, relativePath));
                for (int band = 0; band < 8; band++)
                {
                    int bucket = (band << 8) | (int)((hash >> (band * 8)) & 0xFFUL);
                    (_bands[bucket] ??= new List<int>()).Add(newIdx);
                }
                return null;
            }

            foreach (var entry in _primaries)
            {
                if (HammingDistance(hash, entry.Hash) <= _maxDistance)
                {
                    return entry.Path;
                }
            }
            _primaries.Add((hash, relativePath));
            return null;
        }
    }
}
