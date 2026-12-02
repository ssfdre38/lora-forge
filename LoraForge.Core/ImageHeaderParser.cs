// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial

using System.Buffers.Binary;
using System.Security.Cryptography;

namespace LoraForge.Core;

/// <summary>
/// Zero-dependency binary parser reading dimensions, animation flags, and format magic
/// bytes directly from image and video file headers via ReadOnlySpan.
/// </summary>
public static class ImageHeaderParser
{
    private const int InitialReadBytes = 65536;
    private const int MaxJpegScanBytes = 2 * 1024 * 1024;
    private const int PngTailProbeBytes = 1024;
    private const int JpegTailProbeBytes = 4096;

    private static ReadOnlySpan<byte> PngMagic => [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    private static ReadOnlySpan<byte> PngIendMarker => [0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82];
    private static ReadOnlySpan<byte> JpegEoiMarker => [0xFF, 0xD9];

    /// <summary>Inspects the file header on disk without decoding full pixel buffers.</summary>
    public static HeaderProbeResult ParseFile(string filePath)
    {
        try
        {
            using var fs = new FileStream(
                filePath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.ReadWrite,
                bufferSize: 4096,
                FileOptions.SequentialScan);

            if (fs.Length < 8)
            {
                return new HeaderProbeResult(MediaFormat.Unknown, MediaKind.Corrupt, 0, 0, false, "File too small (<8 bytes)");
            }

            byte[] buffer = new byte[(int)Math.Min(fs.Length, InitialReadBytes)];
            int bytesRead = ReadExactUpTo(fs, buffer);
            ReadOnlySpan<byte> span = buffer.AsSpan(0, bytesRead);

            if (span.Length >= 8 && span[..8].SequenceEqual(PngMagic))
            {
                var png = ParsePng(span);
                if (png.Kind != MediaKind.Corrupt && !HasTailMarker(fs, span, bytesRead, PngTailProbeBytes, PngIendMarker))
                {
                    return new HeaderProbeResult(MediaFormat.Png, MediaKind.Corrupt, png.Width, png.Height, png.IsAnimated, "Truncated PNG (missing IEND chunk)");
                }
                return png;
            }

            if (span.Length >= 12 && span[..4].SequenceEqual("RIFF"u8) && span.Slice(8, 4).SequenceEqual("WEBP"u8))
            {
                return ParseWebP(span);
            }

            if (span.Length >= 6 && (span[..6].SequenceEqual("GIF87a"u8) || span[..6].SequenceEqual("GIF89a"u8)))
            {
                if (span.Length < 10)
                {
                    return new HeaderProbeResult(MediaFormat.Gif, MediaKind.Corrupt, 0, 0, false, "Truncated GIF header");
                }
                int w = BinaryPrimitives.ReadUInt16LittleEndian(span.Slice(6, 2));
                int h = BinaryPrimitives.ReadUInt16LittleEndian(span.Slice(8, 2));
                return new HeaderProbeResult(MediaFormat.Gif, MediaKind.AnimatedOrVideo, w, h, true);
            }

            if (span.Length >= 2 && span[..2].SequenceEqual("BM"u8))
            {
                return ParseBmp(span);
            }

            if (span.Length >= 12 && span.Slice(4, 4).SequenceEqual("ftyp"u8))
            {
                return new HeaderProbeResult(MediaFormat.Mp4, MediaKind.AnimatedOrVideo, 0, 0, true);
            }

            if (span.Length >= 4 && span[0] == 0x1A && span[1] == 0x45 && span[2] == 0xDF && span[3] == 0xA3)
            {
                return new HeaderProbeResult(MediaFormat.WebM, MediaKind.AnimatedOrVideo, 0, 0, true);
            }

            if (span.Length >= 2 && span[0] == 0xFF && span[1] == 0xD8)
            {
                HeaderProbeResult jpeg = ParseJpeg(span);
                if ((jpeg.Format != MediaFormat.Jpeg || jpeg.Width <= 0 || jpeg.Height <= 0) && fs.Length > bytesRead)
                {
                    // Some cameras place giant EXIF/ICC APP segments (>64 KB) before SOF0/SOF2.
                    int extendedSize = (int)Math.Min(fs.Length, MaxJpegScanBytes);
                    byte[] bigBuf = new byte[extendedSize];
                    fs.Position = 0;
                    int bigRead = ReadExactUpTo(fs, bigBuf);
                    jpeg = ParseJpeg(bigBuf.AsSpan(0, bigRead));
                }

                if (jpeg.Kind == MediaKind.StaticImage && !HasValidJpegTrailer(fs, span, bytesRead))
                {
                    return new HeaderProbeResult(MediaFormat.Jpeg, MediaKind.Corrupt, jpeg.Width, jpeg.Height, false, "Truncated JPEG (missing EOI marker 0xFFD9)");
                }
                return jpeg;
            }

            return new HeaderProbeResult(MediaFormat.Unknown, MediaKind.Unsupported, 0, 0, false, "Unrecognized header signature");
        }
        catch (Exception ex)
        {
            return new HeaderProbeResult(MediaFormat.Unknown, MediaKind.Corrupt, 0, 0, false, ex.Message);
        }
    }

    /// <summary>Computes a streaming lowercase SHA-256 hex digest for exact file deduplication.</summary>
    public static string ComputeSha256Hex(string filePath)
    {
        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 131072, FileOptions.SequentialScan);
        Span<byte> digest = stackalloc byte[32];
        SHA256.HashData(fs, digest);
        return Convert.ToHexStringLower(digest);
    }

    private static int ReadExactUpTo(Stream stream, byte[] destination)
    {
        int total = 0;
        while (total < destination.Length)
        {
            int n = stream.Read(destination, total, destination.Length - total);
            if (n == 0) break;
            total += n;
        }
        return total;
    }

    private static bool HasTailMarker(
        FileStream fs,
        ReadOnlySpan<byte> initialSpan,
        int initialBytesRead,
        int tailWindowBytes,
        ReadOnlySpan<byte> marker)
    {
        if (fs.Length <= initialBytesRead)
        {
            int start = Math.Max(0, initialBytesRead - tailWindowBytes);
            return initialSpan[start..].IndexOf(marker) >= 0;
        }

        int readLen = (int)Math.Min(fs.Length, tailWindowBytes);
        byte[] tailBuf = new byte[readLen];
        fs.Seek(fs.Length - readLen, SeekOrigin.Begin);
        int read = ReadExactUpTo(fs, tailBuf);
        return tailBuf.AsSpan(0, read).IndexOf(marker) >= 0;
    }

    private static bool HasValidJpegTrailer(FileStream fs, ReadOnlySpan<byte> initialSpan, int initialBytesRead)
    {
        if (HasTailMarker(fs, initialSpan, initialBytesRead, JpegTailProbeBytes, JpegEoiMarker))
        {
            return true;
        }

        // Allow mobile Motion Photos / Live Photos that append an MP4 container after the JPEG EOI marker.
        if (fs.Length > JpegTailProbeBytes &&
            (HasTailMarker(fs, initialSpan, initialBytesRead, 65536, "moov"u8) ||
             HasTailMarker(fs, initialSpan, initialBytesRead, 65536, "mdat"u8)))
        {
            return true;
        }

        return false;
    }

    private static HeaderProbeResult ParsePng(ReadOnlySpan<byte> data)
    {
        if (data.Length < 24)
        {
            return new HeaderProbeResult(MediaFormat.Png, MediaKind.Corrupt, 0, 0, false, "Truncated PNG header");
        }
        // Bytes 8..12 = IHDR length (13), 12..16 = "IHDR", 16..20 = width BE, 20..24 = height BE.
        if (!data.Slice(12, 4).SequenceEqual("IHDR"u8))
        {
            return new HeaderProbeResult(MediaFormat.Png, MediaKind.Corrupt, 0, 0, false, "Missing IHDR chunk");
        }

        int width = (int)BinaryPrimitives.ReadUInt32BigEndian(data.Slice(16, 4));
        int height = (int)BinaryPrimitives.ReadUInt32BigEndian(data.Slice(20, 4));
        if (width <= 0 || height <= 0)
        {
            return new HeaderProbeResult(MediaFormat.Png, MediaKind.Corrupt, width, height, false, "Invalid PNG dimensions");
        }

        // Scan chunk headers before IDAT to detect Animated PNG (APNG acTL chunk).
        bool isAnimated = false;
        int offset = 8;
        while (offset + 12 <= data.Length)
        {
            uint chunkLen = BinaryPrimitives.ReadUInt32BigEndian(data.Slice(offset, 4));
            ReadOnlySpan<byte> chunkType = data.Slice(offset + 4, 4);
            if (chunkType.SequenceEqual("acTL"u8))
            {
                isAnimated = true;
                break;
            }
            if (chunkType.SequenceEqual("IDAT"u8) || chunkType.SequenceEqual("IEND"u8))
            {
                break;
            }

            long nextOffset = (long)offset + 12L + chunkLen;
            if (nextOffset <= offset || nextOffset > data.Length)
            {
                break;
            }
            offset = (int)nextOffset;
        }

        return new HeaderProbeResult(
            MediaFormat.Png,
            isAnimated ? MediaKind.AnimatedOrVideo : MediaKind.StaticImage,
            width,
            height,
            isAnimated);
    }

    private static HeaderProbeResult ParseBmp(ReadOnlySpan<byte> data)
    {
        if (data.Length < 26)
        {
            return new HeaderProbeResult(MediaFormat.Bmp, MediaKind.Corrupt, 0, 0, false, "Truncated BMP header");
        }
        int dibSize = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(14, 4));
        if (dibSize < 12)
        {
            return new HeaderProbeResult(MediaFormat.Bmp, MediaKind.Corrupt, 0, 0, false, "Unsupported BMP DIB header");
        }

        int width = dibSize == 12
            ? BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(18, 2))
            : BinaryPrimitives.ReadInt32LittleEndian(data.Slice(18, 4));
        int rawHeight = dibSize == 12
            ? BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(20, 2))
            : BinaryPrimitives.ReadInt32LittleEndian(data.Slice(22, 4));
        int height = Math.Abs(rawHeight);

        return width > 0 && height > 0
            ? new HeaderProbeResult(MediaFormat.Bmp, MediaKind.StaticImage, width, height, false)
            : new HeaderProbeResult(MediaFormat.Bmp, MediaKind.Corrupt, width, height, false, "Invalid BMP dimensions");
    }

    private static HeaderProbeResult ParseWebP(ReadOnlySpan<byte> data)
    {
        if (data.Length < 25)
        {
            return new HeaderProbeResult(MediaFormat.WebP, MediaKind.Corrupt, 0, 0, false, "Truncated WebP header");
        }

        ReadOnlySpan<byte> chunk = data.Slice(12, 4);
        if (chunk.SequenceEqual("VP8X"u8))
        {
            if (data.Length < 30)
            {
                return new HeaderProbeResult(MediaFormat.WebP, MediaKind.Corrupt, 0, 0, false, "Truncated WebP VP8X header");
            }
            byte flags = data[20];
            bool animated = (flags & 0x02) != 0;
            int width = 1 + (data[24] | (data[25] << 8) | (data[26] << 16));
            int height = 1 + (data[27] | (data[28] << 8) | (data[29] << 16));
            if (width <= 0 || height <= 0)
            {
                return new HeaderProbeResult(MediaFormat.WebP, MediaKind.Corrupt, width, height, animated, "Invalid WebP dimensions");
            }
            return new HeaderProbeResult(
                MediaFormat.WebP,
                animated ? MediaKind.AnimatedOrVideo : MediaKind.StaticImage,
                width,
                height,
                animated);
        }

        if (chunk.SequenceEqual("VP8 "u8))
        {
            if (data.Length >= 30 && data[23] == 0x9D && data[24] == 0x01 && data[25] == 0x2A)
            {
                int width = BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(26, 2)) & 0x3FFF;
                int height = BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(28, 2)) & 0x3FFF;
                return width > 0 && height > 0
                    ? new HeaderProbeResult(MediaFormat.WebP, MediaKind.StaticImage, width, height, false)
                    : new HeaderProbeResult(MediaFormat.WebP, MediaKind.Corrupt, width, height, false, "Invalid WebP VP8 dimensions");
            }
        }
        else if (chunk.SequenceEqual("VP8L"u8) && data[20] == 0x2F)
        {
            uint bits = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(21, 4));
            int width = (int)(bits & 0x3FFF) + 1;
            int height = (int)((bits >> 14) & 0x3FFF) + 1;
            return new HeaderProbeResult(MediaFormat.WebP, MediaKind.StaticImage, width, height, false);
        }

        return new HeaderProbeResult(MediaFormat.WebP, MediaKind.Corrupt, 0, 0, false, "Unrecognized WebP chunk");
    }

    private static HeaderProbeResult ParseJpeg(ReadOnlySpan<byte> data)
    {
        int i = 2;
        bool swapDimensions = false;

        while (i + 3 < data.Length)
        {
            if (data[i] != 0xFF)
            {
                i++;
                continue;
            }

            while (i < data.Length && data[i] == 0xFF) i++;
            if (i >= data.Length) break;

            byte marker = data[i++];
            if (marker == 0x00 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7))
            {
                continue;
            }

            if (marker == 0xD9 || marker == 0xDA) // EOI or SOS before SOF
            {
                break;
            }

            if (i + 1 >= data.Length) break;
            int segLen = BinaryPrimitives.ReadUInt16BigEndian(data.Slice(i, 2));
            if (segLen < 2 || i + segLen > data.Length)
            {
                return new HeaderProbeResult(MediaFormat.Jpeg, MediaKind.Corrupt, 0, 0, false, "Truncated JPEG segment");
            }

            // Inspect APP1 EXIF orientation (values 5..8 rotate 90/270 degrees, swapping visual width/height).
            if (marker == 0xE1 && segLen > 16)
            {
                int orient = TryReadExifOrientation(data.Slice(i + 2, segLen - 2));
                if (orient is >= 5 and <= 8)
                {
                    swapDimensions = true;
                }
            }

            bool isSof = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
            if (isSof)
            {
                if (segLen < 7)
                {
                    return new HeaderProbeResult(MediaFormat.Jpeg, MediaKind.Corrupt, 0, 0, false, "Short JPEG SOF segment");
                }
                int height = BinaryPrimitives.ReadUInt16BigEndian(data.Slice(i + 3, 2));
                int width = BinaryPrimitives.ReadUInt16BigEndian(data.Slice(i + 5, 2));
                if (swapDimensions)
                {
                    (width, height) = (height, width);
                }
                return width > 0 && height > 0
                    ? new HeaderProbeResult(MediaFormat.Jpeg, MediaKind.StaticImage, width, height, false)
                    : new HeaderProbeResult(MediaFormat.Jpeg, MediaKind.Corrupt, width, height, false, "Invalid JPEG dimensions");
            }

            i += segLen;
        }

        return new HeaderProbeResult(MediaFormat.Jpeg, MediaKind.Corrupt, 0, 0, false, "Missing JPEG SOF frame header");
    }

    private static int TryReadExifOrientation(ReadOnlySpan<byte> app1Payload)
    {
        if (app1Payload.Length < 14 || !app1Payload[..6].SequenceEqual("Exif\0\0"u8))
        {
            return 1;
        }

        ReadOnlySpan<byte> tiff = app1Payload[6..];
        bool littleEndian;
        if (tiff[..2].SequenceEqual("II"u8)) littleEndian = true;
        else if (tiff[..2].SequenceEqual("MM"u8)) littleEndian = false;
        else return 1;

        ushort magic = ReadU16(tiff.Slice(2, 2), littleEndian);
        if (magic != 42) return 1;

        uint ifd0Offset = ReadU32(tiff.Slice(4, 4), littleEndian);
        if (ifd0Offset > int.MaxValue - 2 || (int)ifd0Offset + 2 > tiff.Length) return 1;

        int pos = (int)ifd0Offset;
        ushort entryCount = ReadU16(tiff.Slice(pos, 2), littleEndian);
        pos += 2;

        for (int e = 0; e < entryCount && pos + 12 <= tiff.Length; e++, pos += 12)
        {
            ushort tag = ReadU16(tiff.Slice(pos, 2), littleEndian);
            if (tag == 0x0112) // Orientation
            {
                return ReadU16(tiff.Slice(pos + 8, 2), littleEndian);
            }
        }

        return 1;
    }

    private static ushort ReadU16(ReadOnlySpan<byte> s, bool littleEndian) =>
        littleEndian ? BinaryPrimitives.ReadUInt16LittleEndian(s) : BinaryPrimitives.ReadUInt16BigEndian(s);

    private static uint ReadU32(ReadOnlySpan<byte> s, bool littleEndian) =>
        littleEndian ? BinaryPrimitives.ReadUInt32LittleEndian(s) : BinaryPrimitives.ReadUInt32BigEndian(s);
}
