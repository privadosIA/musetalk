using System.IO.Compression;
using MuseTalk.Core.Video;

namespace MuseTalk.Tests.Support;

/// <summary>A minimal PNG encoder (8-bit RGB, no filter), enough to write the side-by-side strips the tests leave for the eyes.</summary>
public static class PngWriter
{
    public static void Write(string path, RgbFrame image)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var file = File.Create(path);
        file.Write([0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        var header = new byte[13];
        BigEndian(image.Width, header, 0); BigEndian(image.Height, header, 4);
        header[8] = 8; header[9] = 2; // 8 bits, RGB
        Chunk(file, "IHDR", header);

        using var raw = new MemoryStream();
        using (var z = new ZLibStream(raw, CompressionLevel.Optimal, true))
            for (var y = 0; y < image.Height; y++)
            {
                z.WriteByte(0); // filter: none
                z.Write(image.Data, y * image.Width * 3, image.Width * 3);
            }
        Chunk(file, "IDAT", raw.ToArray());
        Chunk(file, "IEND", []);
    }

    private static void Chunk(Stream s, string type, byte[] data)
    {
        var length = new byte[4];
        BigEndian(data.Length, length, 0);
        s.Write(length);
        var body = new byte[4 + data.Length];
        for (var i = 0; i < 4; i++) body[i] = (byte)type[i];
        data.CopyTo(body, 4);
        s.Write(body);
        var crc = new byte[4];
        BigEndian((int)Crc(body), crc, 0);
        s.Write(crc);
    }

    private static void BigEndian(int value, byte[] to, int at)
    {
        to[at] = (byte)(value >> 24); to[at + 1] = (byte)(value >> 16); to[at + 2] = (byte)(value >> 8); to[at + 3] = (byte)value;
    }

    private static readonly uint[] Table = Enumerable.Range(0, 256).Select(n =>
    {
        var c = (uint)n;
        for (var k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        return c;
    }).ToArray();

    private static uint Crc(byte[] data)
    {
        var c = 0xFFFFFFFFu;
        foreach (var b in data) c = Table[(c ^ b) & 0xFF] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
    }
}
