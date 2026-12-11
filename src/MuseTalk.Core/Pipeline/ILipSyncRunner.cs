using MuseTalk.Core.Pipeline;

namespace MuseTalk.Core.Pipeline;

/// <summary>What the CLI and the service need of the pipeline; the service's tests put a fake in its place.</summary>
public interface ILipSyncRunner : IDisposable
{
    /// <summary>The models folder and precision this runner works with.</summary>
    ModelSet Models { get; }

    /// <summary>The device the networks run on: cuda, directml, coreml or cpu.</summary>
    string Device { get; }

    /// <summary>What was asked for (auto, cuda, ...) and why the device is not that, or null: the fallback, said (design D2).</summary>
    string RequestedDevice { get; }
    string? DeviceFallback { get; }

    /// <summary>The networks already loaded into the runtime (they load on first use).</summary>
    IReadOnlyList<string> LoadedModels { get; }

    LipSyncResult Run(LipSyncOptions options, Action<string>? log = null, CancellationToken cancel = default);
}
