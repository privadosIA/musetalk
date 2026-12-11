using System.Reflection;
using System.Text.Json;
using MuseTalk.Core.Pipeline;

namespace MuseTalk.Service;

/// <summary>
/// <c>POST /lipsync</c> body: local paths on the machine the service runs on (absolute, so that the answer does not depend on its working folder).
/// </summary>
public sealed record LipSyncRequest(string? Video, string? Audio, string? Out, int? BboxShift, int? Batch, double? ColorMatch, int? FaceHold = null);

/// <summary>
/// The HTTP service (design D2): <c>GET /health</c> and <c>POST /lipsync</c>. One job runs at a time; a second gets 409 and the first is not disturbed.
/// JSON is snake_case. Errors are <c>{"error": "..."}</c> with the file or field named: 400 for a request that is wrong, 422 for a clip that cannot be
/// processed (no face, not a video), 503 when models are missing, 500 for the rest.
/// </summary>
public static class ServiceApp
{
    public static WebApplication Build(ILipSyncRunner runner, string[] args)
    {
        var builder = WebApplication.CreateBuilder(args);
        builder.Services.ConfigureHttpJsonOptions(o => o.SerializerOptions.PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower);
        var app = builder.Build();
        Map(app, runner);
        return app;
    }

    private sealed record Job(string Video, string Out, DateTimeOffset Started);

    public static void Map(WebApplication app, ILipSyncRunner runner)
    {
        var gate = new SemaphoreSlim(1, 1);
        Job? current = null;
        var version = typeof(ServiceApp).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "0.0.0";

        app.MapGet("/health", () =>
        {
            var missing = runner.Models.Missing();
            var job = current;
            var body = new
            {
                status = missing.Count == 0 ? "ok" : "degraded",
                version,
                device = runner.Device,
                device_requested = runner.RequestedDevice,
                device_fallback = runner.DeviceFallback,
                models = new { folder = runner.Models.Folder, precision = runner.Models.Precision, face_detector = runner.Models.Detector == Core.Pipeline.FaceDetectorKind.ShortRange ? "short" : "full", loaded = runner.LoadedModels, missing },
                busy = job is not null,
                job = job is null ? null : new { video = job.Video, @out = job.Out, started = job.Started, seconds = (DateTimeOffset.UtcNow - job.Started).TotalSeconds },
            };
            return Results.Json(body, statusCode: missing.Count == 0 ? 200 : 503, options: Snake);
        });

        app.MapPost("/lipsync", async (LipSyncRequest? request, CancellationToken aborted) =>
        {
            if (Validate(request) is { } problem) return Error(400, problem);
            if (runner.Models.Missing() is { Count: > 0 } missing) return Error(503, $"models missing in {runner.Models.Folder}: {string.Join(", ", missing)}");

            // one job at a time: the second is refused at once, the first is not touched
            if (!await gate.WaitAsync(0, CancellationToken.None))
            {
                var running = current;
                return Error(409, $"a job is running{(running is null ? "" : $" ({running.Video} -> {running.Out}, {(DateTimeOffset.UtcNow - running.Started).TotalSeconds:0} s so far)")}; try again when it is done");
            }
            try
            {
                var r = request!;
                current = new Job(r.Video!, r.Out!, DateTimeOffset.UtcNow);
                var options = new LipSyncOptions(r.Video!, r.Audio!, r.Out!, r.ColorMatch ?? 1.0, r.BboxShift ?? 0, r.Batch ?? Core.Latents.UNet.DefaultBatchSize, r.FaceHold ?? Core.Face.FaceTracker.DefaultHold);
                var result = await Task.Run(() => runner.Run(options, m => app.Logger.LogInformation("{Message}", m), aborted), CancellationToken.None);
                return Results.Json(new
                {
                    @out = r.Out,
                    frames = result.Frames,
                    fps = result.Fps,
                    width = result.Width,
                    height = result.Height,
                    video_seconds = result.VideoSeconds,
                    audio_seconds = result.AudioSeconds,
                    frames_without_face = result.PassedThrough,
                    frames_followed = result.Followed,
                    device = runner.Device,
                    timings = result.Timings,
                }, options: Snake);
            }
            catch (OperationCanceledException) { return Error(499, "the request was cancelled; the job was stopped and no output was left"); }
            catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException) { return Error(400, e.Message); }
            catch (Exception e) when (e is InvalidDataException or ArgumentException) { return Error(422, e.Message); }
            catch (Exception e)
            {
                app.Logger.LogError(e, "lipsync failed");
                return Error(500, e.Message);
            }
            finally
            {
                current = null;
                gate.Release();
            }
        });
    }

    private static readonly JsonSerializerOptions Snake = new(JsonSerializerDefaults.Web) { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    private static IResult Error(int status, string message) => Results.Json(new { error = message }, statusCode: status, options: Snake);

    /// <summary>The first thing wrong with the request, naming the field or the file; null if it can run.</summary>
    internal static string? Validate(LipSyncRequest? r)
    {
        if (r is null) return "the body must be JSON: {\"video\": ..., \"audio\": ..., \"out\": ...}";
        foreach (var (name, value) in new[] { ("video", r.Video), ("audio", r.Audio), ("out", r.Out) })
        {
            if (string.IsNullOrWhiteSpace(value)) return $"{name} is required";
            if (!Path.IsPathRooted(value)) return $"{name} must be an absolute path on the machine the service runs on, not '{value}'";
        }
        if (!File.Exists(r.Video)) return $"video file not found: {r.Video}";
        if (!File.Exists(r.Audio)) return $"audio file not found: {r.Audio}";
        if (Path.GetFullPath(r.Out!) == Path.GetFullPath(r.Video!)) return "out is the input video: it would be overwritten";
        if (Path.GetDirectoryName(Path.GetFullPath(r.Out!)) is { } dir && !Directory.Exists(dir)) return $"the folder of out does not exist: {dir}";
        if (r.ColorMatch is < 0 or > 1) return "color_match is between 0 and 1";
        if (r.Batch is < 1) return "batch is at least 1";
        if (r.FaceHold is < 0) return "face_hold is at least 0";
        return null;
    }
}
