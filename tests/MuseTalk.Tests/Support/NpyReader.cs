using System.Buffers.Binary;
using System.Text.RegularExpressions;

namespace MuseTalk.Tests.Support;

/// <summary>A NumPy .npy array read as floats (the fixtures are float32, int32, uint8 or bool, C order).</summary>
public sealed record NpyArray(float[] Data, int[] Shape)
{
    public int Length => Data.Length;
}

public static partial class NpyReader
{
    public static NpyArray Read(string path) => Parse(File.ReadAllBytes(path), path);

    /// <summary>One array of an .npz file (np.savez, uncompressed or deflated).</summary>
    public static NpyArray ReadNpz(string path, string entry)
    {
        using var zip = System.IO.Compression.ZipFile.OpenRead(path);
        var e = zip.GetEntry(entry + ".npy") ?? throw new InvalidDataException($"{path}: no array '{entry}'");
        using var ms = new MemoryStream();
        using (var s = e.Open()) s.CopyTo(ms);
        return Parse(ms.ToArray(), $"{path}:{entry}");
    }

    private static NpyArray Parse(byte[] b, string path)
    {
        if (b.Length < 10 || b[0] != 0x93 || b[1] != (byte)'N') throw new InvalidDataException($"{path}: not a .npy file");
        var major = b[6];
        var headerLength = major == 1 ? BinaryPrimitives.ReadUInt16LittleEndian(b.AsSpan(8, 2)) : (int)BinaryPrimitives.ReadUInt32LittleEndian(b.AsSpan(8, 4));
        var start = (major == 1 ? 10 : 12) + headerLength;
        var header = System.Text.Encoding.ASCII.GetString(b, major == 1 ? 10 : 12, headerLength);

        var descr = Descr().Match(header).Groups[1].Value;
        if (header.Contains("'fortran_order': True")) throw new NotSupportedException($"{path}: Fortran order");
        var shape = Shape().Match(header).Groups[1].Value
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToArray();
        var count = shape.Aggregate(1, (a, s) => a * s);

        var data = new float[count];
        for (var i = 0; i < count; i++)
            data[i] = descr switch
            {
                "<f4" => BinaryPrimitives.ReadSingleLittleEndian(b.AsSpan(start + i * 4, 4)),
                "<f8" => (float)BinaryPrimitives.ReadDoubleLittleEndian(b.AsSpan(start + i * 8, 8)),
                "<i4" => BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(start + i * 4, 4)),
                "<i8" => BinaryPrimitives.ReadInt64LittleEndian(b.AsSpan(start + i * 8, 8)),
                "|u1" or "|b1" => b[start + i],
                _ => throw new NotSupportedException($"{path}: dtype {descr}"),
            };
        return new NpyArray(data, shape);
    }

    [GeneratedRegex(@"'descr':\s*'([^']+)'")] private static partial Regex Descr();
    [GeneratedRegex(@"'shape':\s*\(([^)]*)\)")] private static partial Regex Shape();
}
