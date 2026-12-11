using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace MuseTalk.Core.Pipeline;

/// <summary>
/// The device the networks run on, chosen at start (design D2): <c>auto</c> tries CUDA and DirectML in that order and takes the first that loads, never CoreML (measured on an M4 with 16 GB: no faster than the CPU, and in fp32 the system kills the process; it is chosen only by name),
/// else the CPU; a named device that does not load falls back to the CPU. Either way the fallback is said (the log, the service's /health), never silent.
/// A provider is tried by running a one-convolution model on it, so "it loads" means the runtime really accepted it (library found, driver there),
/// not only that the build contains it.
/// </summary>
public sealed class DeviceSelection
{
    public const string Auto = "auto", Cuda = "cuda", DirectMl = "directml", CoreMl = "coreml", Cpu = "cpu";
    public static readonly string[] Names = [Auto, Cuda, DirectMl, CoreMl, Cpu];
    /// <summary>CoreML is not here on purpose: with the default fp32 it would take a Mac's memory and be no faster than the CPU (task 5.3).</summary>
    private static readonly string[] AutoOrder = [Cuda, DirectMl];

    /// <summary>What was asked for (auto, cuda, ...).</summary>
    public string Requested { get; }

    /// <summary>What is used: cuda, directml, coreml or cpu.</summary>
    public string Device { get; }

    /// <summary>Why the device is not the one asked for (or, for auto, what was tried and refused); null when there is nothing to say.</summary>
    public string? Fallback { get; }

    public int DeviceId { get; }

    private DeviceSelection(string requested, string device, string? fallback, int deviceId) => (Requested, Device, Fallback, DeviceId) = (requested, device, fallback, deviceId);

    /// <summary>New options for one session on this device; the caller keeps them for the session's life.</summary>
    public SessionOptions Options() => Configure(Device, DeviceId);

    public static DeviceSelection Select(string? requested, int deviceId = 0)
    {
        var asked = (requested ?? Auto).Trim().ToLowerInvariant();
        if (!Names.Contains(asked)) throw new ArgumentException($"device '{requested}' is not one of: {string.Join(", ", Names)}", nameof(requested));
        if (deviceId < 0) throw new ArgumentOutOfRangeException(nameof(deviceId), "the device number is 0 or more");
        if (asked == Cpu) return new(asked, Cpu, null, deviceId);

        var refused = new List<string>();
        foreach (var candidate in asked == Auto ? AutoOrder : [asked])
        {
            if (Probe(candidate, deviceId) is { } reason) { refused.Add($"{candidate}: {reason}"); continue; }
            // for auto, refusals of the providers tried before are worth saying only if there were any
            return new(asked, candidate, refused.Count == 0 ? null : $"{string.Join("; ", refused)}", deviceId);
        }
        var why = string.Join("; ", refused);
        return new(asked, Cpu, asked == Auto ? $"no GPU provider loaded ({why}); using the CPU" : $"{why}; using the CPU", deviceId);
    }

    private static SessionOptions Configure(string device, int deviceId)
    {
        var options = new SessionOptions();
        switch (device)
        {
            case Cuda:
                // the NVIDIA libraries bundled beside the application, if any, have to be in the process before the provider asks for them
                if (CudaRuntime.EnsureLoaded() is { } problem) throw new DllNotFoundException($"the bundled CUDA runtime is damaged: {problem}");
                options.AppendExecutionProvider_CUDA(deviceId);
                break;
            case DirectMl:
                options.EnableMemoryPattern = false;               // what DirectML's provider requires
                options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
                options.AppendExecutionProvider_DML(deviceId);
                break;
            case CoreMl: options.AppendExecutionProvider_CoreML(CoreMLFlags.COREML_FLAG_USE_NONE); break;
        }
        return options;
    }

    /// <summary>Null if a session on <paramref name="device"/> runs; otherwise the runtime's own reason.</summary>
    internal static string? Probe(string device, int deviceId)
    {
        try
        {
            using var options = Configure(device, deviceId);
            using var session = new InferenceSession(ProbeModel, options);
            using var result = session.Run([NamedOnnxValue.CreateFromTensor("x", new DenseTensor<float>(new float[] { 1 }, [1, 1, 1, 1]))]);
            return result.First().AsTensor<float>().ToArray()[0] == 1 ? null : "the probe model gave a wrong answer";
        }
        catch (Exception e) when (e is OnnxRuntimeException or DllNotFoundException or EntryPointNotFoundException or PlatformNotSupportedException or NotSupportedException)
        {
            return FirstLine(e.Message);
        }
    }

    private static string FirstLine(string message) => message.Split('\n', 2)[0].Trim();

    /// <summary>
    /// A model of one convolution, y = Conv(x, w) with w = 1 on a float tensor of one element, written by hand in ONNX's protobuf (all lengths are under 128, so one byte
    /// each). A convolution and not an identity because a CUDA build without cuDNN accepts the provider and runs the identity, then fails at the first real convolution,
    /// in the middle of a run: the probe has to hit what the networks need.
    /// </summary>
    internal static readonly byte[] ProbeModel = BuildProbe();

    private static byte[] BuildProbe()
    {
        static byte[] Field(int number, byte[] content) => [(byte)(number << 3 | 2), (byte)content.Length, .. content];
        static byte[] Text(int number, string text) => Field(number, System.Text.Encoding.ASCII.GetBytes(text));
        static byte[] Varint(int number, int value) => [(byte)(number << 3), (byte)value];

        byte[] dimension = Field(1, Varint(1, 1));                                                          // TensorShapeProto.dim { dim_value: 1 }
        byte[] shape = [.. dimension, .. dimension, .. dimension, .. dimension];                          // 1 x 1 x 1 x 1
        byte[] tensorType = Field(1, [.. Varint(1, 1), .. Field(2, shape)]);                              // TypeProto.tensor_type { elem_type: FLOAT, shape }
        byte[] ValueInfo(string name) => [.. Text(1, name), .. Field(2, tensorType)];                    // ValueInfoProto { name, type }
        byte[] weights = [.. Varint(1, 1), .. Varint(1, 1), .. Varint(1, 1), .. Varint(1, 1), .. Varint(2, 1), .. Text(8, "w"), .. Field(9, [0x00, 0x00, 0x80, 0x3F])]; // TensorProto { dims 1x1x1x1, FLOAT, name, raw_data 1.0f }
        byte[] node = [.. Text(1, "x"), .. Text(1, "w"), .. Text(2, "y"), .. Text(4, "Conv")];            // NodeProto { input x, w; output y; op_type }
        byte[] graph = [.. Field(1, node), .. Text(2, "probe"), .. Field(5, weights), .. Field(11, ValueInfo("x")), .. Field(12, ValueInfo("y"))];
        return [.. Varint(1, 7), .. Field(7, graph), .. Field(8, Varint(2, 13))];                        // ModelProto { ir_version: 7, graph, opset_import { version: 13 } }
    }
}
