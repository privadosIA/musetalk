using MuseTalk.Core.Pipeline;
using MuseTalk.Service;

// musetalk-service [--models <dir>] [--precision fp32|fp16] [--device auto|cuda|directml|coreml|cpu] [--device-id <n>] [--face-detector full|short] [--urls http://127.0.0.1:5090]
// (MUSETALK_MODELS, MUSETALK_PRECISION, MUSETALK_DEVICE, MUSETALK_DEVICE_ID and MUSETALK_FACE_DETECTOR stand in for the options)
// The service listens on the local machine only by default: it takes paths of files on this machine.
string? Option(string name) => args.SkipWhile(a => a != name).Skip(1).FirstOrDefault();

ModelSet models;
try { models = ModelSet.Open(Option("--models"), Option("--precision") ?? Environment.GetEnvironmentVariable("MUSETALK_PRECISION") ?? ModelSet.Fp32, ModelSet.ParseDetector(Option("--face-detector") ?? Environment.GetEnvironmentVariable("MUSETALK_FACE_DETECTOR"))); }
catch (Exception e) when (e is DirectoryNotFoundException or ArgumentException)
{
    Console.Error.WriteLine($"musetalk-service: {e.Message}");
    return 1;
}

DeviceSelection device;
try { device = DeviceSelection.Select(Option("--device") ?? Environment.GetEnvironmentVariable("MUSETALK_DEVICE"), int.Parse(Option("--device-id") ?? Environment.GetEnvironmentVariable("MUSETALK_DEVICE_ID") ?? "0")); }
catch (Exception e) when (e is ArgumentException or FormatException)
{
    Console.Error.WriteLine($"musetalk-service: {e.Message}");
    return 1;
}
Console.Error.WriteLine($"musetalk-service: device {device.Device}" + (device.Fallback is null ? "" : $" (asked for {device.Requested}; {device.Fallback})"));

using var pipeline = new LipSyncPipeline(models, device);
var app = ServiceApp.Build(pipeline, args.Contains("--urls") || Environment.GetEnvironmentVariable("ASPNETCORE_URLS") is not null ? args : [.. args, "--urls", "http://127.0.0.1:5090"]);
app.Run();
return 0;
