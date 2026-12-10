using System.Buffers.Binary;

namespace MuseTalk.Core.Audio;

/// <summary>Mono audio at its own sample rate, samples in [-1, 1].</summary>
public sealed record AudioClip(float[] Samples, int SampleRate)
{
    public double Seconds => (double)Samples.Length / SampleRate;
}

/// <summary>
/// Reads a RIFF/WAVE file (PCM 8/16/24/32 bit or float 32/64, plain or WAVE_FORMAT_EXTENSIBLE) and mixes the channels to mono by the mean,
/// as <c>librosa.load</c> does. Other formats are the caller's to convert (the CLI uses ffmpeg for them).
/// </summary>
public static class WavReader
{
    public static AudioClip Read(string path) => Read(File.ReadAllBytes(path), path);

    public static AudioClip Read(ReadOnlySpan<byte> file, string name = "audio")
    {
        if (file.Length < 12 || !file[..4].SequenceEqual("RIFF"u8) || !file.Slice(8, 4).SequenceEqual("WAVE"u8))
            throw new InvalidDataException($"{name}: not a RIFF/WAVE file");

        int format = 0, channels = 0, rate = 0, bits = 0;
        ReadOnlySpan<byte> data = default;
        var haveData = false;
        var pos = 12;
        while (pos + 8 <= file.Length)
        {
            var id = file.Slice(pos, 4);
            long size = BinaryPrimitives.ReadUInt32LittleEndian(file.Slice(pos + 4, 4));
            var body = pos + 8;
            if (id.SequenceEqual("fmt "u8))
            {
                if (size < 16 || body + 16 > file.Length) throw new InvalidDataException($"{name}: bad fmt chunk");
                format = BinaryPrimitives.ReadUInt16LittleEndian(file.Slice(body, 2));
                channels = BinaryPrimitives.ReadUInt16LittleEndian(file.Slice(body + 2, 2));
                rate = (int)BinaryPrimitives.ReadUInt32LittleEndian(file.Slice(body + 4, 4));
                bits = BinaryPrimitives.ReadUInt16LittleEndian(file.Slice(body + 14, 2));
                if (format == 0xFFFE && size >= 26) format = BinaryPrimitives.ReadUInt16LittleEndian(file.Slice(body + 24, 2)); // sub-format
            }
            else if (id.SequenceEqual("data"u8))
            {
                var length = (int)Math.Min(size, file.Length - body); // a streamed file can say 0xFFFFFFFF
                data = file.Slice(body, length);
                haveData = true;
                break;
            }
            pos = (int)Math.Min(file.Length, body + size + (size & 1)); // chunks are word-aligned
        }

        if (channels == 0 || rate == 0) throw new InvalidDataException($"{name}: no fmt chunk");
        if (!haveData) throw new InvalidDataException($"{name}: no data chunk");
        var bytesPerSample = bits / 8;
        var supported = (format == 1 && bits is 8 or 16 or 24 or 32) || (format == 3 && bits is 32 or 64);
        if (!supported) throw new NotSupportedException($"{name}: WAV format {format} with {bits} bits is not supported");

        var frames = data.Length / (bytesPerSample * channels);
        var mono = new float[frames];
        for (var i = 0; i < frames; i++)
        {
            double sum = 0;
            for (var c = 0; c < channels; c++)
                sum += Sample(data.Slice((i * channels + c) * bytesPerSample, bytesPerSample), format, bits);
            mono[i] = (float)(sum / channels);
        }
        return new AudioClip(mono, rate);
    }

    private static double Sample(ReadOnlySpan<byte> b, int format, int bits) => (format, bits) switch
    {
        (1, 8) => (b[0] - 128) / 128.0,
        (1, 16) => BinaryPrimitives.ReadInt16LittleEndian(b) / 32768.0,
        (1, 24) => (((b[2] << 24) | (b[1] << 16) | (b[0] << 8)) >> 8) / 8388608.0,
        (1, 32) => BinaryPrimitives.ReadInt32LittleEndian(b) / 2147483648.0,
        (3, 32) => BinaryPrimitives.ReadSingleLittleEndian(b),
        _ => BinaryPrimitives.ReadDoubleLittleEndian(b),
    };
}
