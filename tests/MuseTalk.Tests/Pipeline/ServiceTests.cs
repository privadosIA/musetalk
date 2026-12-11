using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using MuseTalk.Core.Pipeline;
using MuseTalk.Service;
using MuseTalk.Tests.Support;

namespace MuseTalk.Tests.Pipeline;

/// <summary>The service with a fake pipeline: the HTTP behaviour, not the networks.</summary>
public sealed class ServiceTests : IAsyncLifetime
{
    private sealed class FakeRunner(ModelSet models, Func<LipSyncOptions, CancellationToken, LipSyncResult> run) : ILipSyncRunner
    {
        public ModelSet Models => models;
        public string Device => "cpu";
        public string RequestedDevice => "auto";
        public string? DeviceFallback => "cuda: not built in; using the CPU";
        public IReadOnlyList<string> LoadedModels => ["unet"];
        public LipSyncOptions? Last;
        public LipSyncResult Run(LipSyncOptions options, Action<string>? log = null, CancellationToken cancel = default) { Last = options; return run(options, cancel); }
        public void Dispose() { }
    }

    private readonly TempFolder _temp = new();
    private WebApplication _app = null!;
    private HttpClient _http = null!;
    private FakeRunner _runner = null!;
    private Func<LipSyncOptions, CancellationToken, LipSyncResult> _behaviour = (_, _) => Done();

    private static LipSyncResult Done() => new(50, 25, 896, 896, 0, 2, 2, new StageTimings(0.1, 0.2, 0.3, 1.0, 0.4, 0.5, 0.6, 3.1));

    public async Task InitializeAsync()
    {
        foreach (var f in new ModelSet(_temp.Path, ModelSet.Fp32).Files.Where(f => !f.EndsWith(".data"))) File.WriteAllText(f, "x");
        File.WriteAllText(_temp.File("in.mp4"), "x");
        File.WriteAllText(_temp.File("in.wav"), "x");
        _runner = new FakeRunner(new ModelSet(_temp.Path, ModelSet.Fp32), (o, c) => _behaviour(o, c));
        _app = ServiceApp.Build(_runner, ["--urls", "http://127.0.0.1:0"]);
        await _app.StartAsync();
        _http = new HttpClient { BaseAddress = new Uri(_app.Urls.First()), Timeout = TimeSpan.FromSeconds(30) };
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        await _app.DisposeAsync();
        _temp.Dispose();
    }

    private object Body(object? changes = null)
    {
        var d = new Dictionary<string, object?> { ["video"] = _temp.File("in.mp4"), ["audio"] = _temp.File("in.wav"), ["out"] = _temp.File("out.mp4") };
        if (changes is not null) foreach (var p in changes.GetType().GetProperties()) d[p.Name] = p.GetValue(changes);
        return d;
    }

    private static async Task<(HttpStatusCode Status, JsonElement Json)> Read(HttpResponseMessage r)
    {
        using var doc = JsonDocument.Parse(await r.Content.ReadAsStringAsync());
        return (r.StatusCode, doc.RootElement.Clone());
    }

    [Fact]
    public async Task Health_gives_the_device_the_models_and_whether_a_job_runs()
    {
        var (status, json) = await Read(await _http.GetAsync("/health"));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("ok", json.GetProperty("status").GetString());
        Assert.Equal("cpu", json.GetProperty("device").GetString());
        Assert.Equal("auto", json.GetProperty("device_requested").GetString());
        Assert.Contains("using the CPU", json.GetProperty("device_fallback").GetString());   // the fallback is in /health
        Assert.Equal("fp32", json.GetProperty("models").GetProperty("precision").GetString());
        Assert.Equal("full", json.GetProperty("models").GetProperty("face_detector").GetString());   // the detector in use is in /health
        Assert.Equal("unet", json.GetProperty("models").GetProperty("loaded")[0].GetString());
        Assert.Equal(0, json.GetProperty("models").GetProperty("missing").GetArrayLength());
        Assert.False(json.GetProperty("busy").GetBoolean());
    }

    [Fact]
    public async Task Health_is_503_and_names_the_models_that_are_missing()
    {
        File.Delete(_temp.File("vae_decoder.fp32.onnx"));
        var (status, json) = await Read(await _http.GetAsync("/health"));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Equal("degraded", json.GetProperty("status").GetString());
        Assert.Equal("vae_decoder.fp32.onnx", json.GetProperty("models").GetProperty("missing")[0].GetString());

        var (postStatus, postJson) = await Read(await _http.PostAsJsonAsync("/lipsync", Body()));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, postStatus);
        Assert.Contains("vae_decoder.fp32.onnx", postJson.GetProperty("error").GetString());
    }

    [Fact]
    public async Task A_job_gives_the_output_the_frames_and_the_timings_and_the_options_reach_the_pipeline()
    {
        var (status, json) = await Read(await _http.PostAsJsonAsync("/lipsync", Body(new { bbox_shift = -4, batch = 2, color_match = 0.5, face_hold = 3 })));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(_temp.File("out.mp4"), json.GetProperty("out").GetString());
        Assert.Equal(50, json.GetProperty("frames").GetInt32());
        Assert.Equal(2.0, json.GetProperty("video_seconds").GetDouble());
        Assert.Equal(3.1, json.GetProperty("timings").GetProperty("total").GetDouble());
        Assert.Equal(1.0, json.GetProperty("timings").GetProperty("u_net").GetDouble(), 3);
        Assert.Equal(("cpu", 0), (json.GetProperty("device").GetString(), json.GetProperty("frames_without_face").GetInt32()));
        Assert.Equal((-4, 2, 0.5, 3), (_runner.Last!.BboxShift, _runner.Last.BatchSize, _runner.Last.ColorStrength, _runner.Last.FaceHold));
        Assert.Equal(0, json.GetProperty("frames_followed").GetInt32());

        await _http.PostAsJsonAsync("/lipsync", Body());                          // the defaults
        Assert.Equal((0, 8, 1.0, 12), (_runner.Last!.BboxShift, _runner.Last.BatchSize, _runner.Last.ColorStrength, _runner.Last.FaceHold));
    }

    [Fact]
    public async Task A_request_that_is_wrong_is_400_and_names_the_field_or_the_file()
    {
        async Task<string> Error(object body)
        {
            var (status, json) = await Read(await _http.PostAsJsonAsync("/lipsync", body));
            Assert.Equal(HttpStatusCode.BadRequest, status);
            return json.GetProperty("error").GetString()!;
        }
        Assert.Contains("video is required", await Error(new { audio = "/a", @out = "/b" }));
        Assert.Contains("absolute path", await Error(Body(new { video = "in.mp4" })));
        Assert.Contains("nowhere.mp4", await Error(Body(new { video = _temp.File("nowhere.mp4") })));
        Assert.Contains("nowhere.wav", await Error(Body(new { audio = _temp.File("nowhere.wav") })));
        Assert.Contains("would be overwritten", await Error(Body(new { @out = _temp.File("in.mp4") })));
        Assert.Contains("missing", await Error(Body(new { @out = _temp.File("missing/out.mp4") })));
        Assert.Contains("color_match", await Error(Body(new { color_match = 2.0 })));
        Assert.Contains("batch", await Error(Body(new { batch = 0 })));
        Assert.Contains("face_hold", await Error(Body(new { face_hold = -1 })));
        Assert.Null(_runner.Last);                                                // none of them reached the pipeline

        var empty = await _http.PostAsync("/lipsync", new StringContent("", System.Text.Encoding.UTF8, "application/json"));
        Assert.True(empty.StatusCode is HttpStatusCode.BadRequest or HttpStatusCode.UnsupportedMediaType);
    }

    [Fact]
    public async Task A_second_job_while_one_runs_is_409_and_the_first_finishes_undisturbed()
    {
        using var started = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var completed = false;
        _behaviour = (_, cancel) => { started.Set(); release.Wait(cancel); completed = true; return Done(); };

        var first = _http.PostAsJsonAsync("/lipsync", Body());
        Assert.True(started.Wait(TimeSpan.FromSeconds(10)), "the first job did not start");

        var (busyStatus, busy) = await Read(await _http.GetAsync("/health"));
        Assert.Equal(HttpStatusCode.OK, busyStatus);
        Assert.True(busy.GetProperty("busy").GetBoolean());
        Assert.Equal(_temp.File("in.mp4"), busy.GetProperty("job").GetProperty("video").GetString());

        var (status, json) = await Read(await _http.PostAsJsonAsync("/lipsync", Body(new { @out = _temp.File("other.mp4") })));
        Assert.Equal(HttpStatusCode.Conflict, status);
        Assert.Contains("a job is running", json.GetProperty("error").GetString());
        Assert.Contains("in.mp4", json.GetProperty("error").GetString());
        Assert.False(completed, "the refusal must not wait for the first job");

        release.Set();
        var (firstStatus, firstJson) = await Read(await first);
        Assert.Equal(HttpStatusCode.OK, firstStatus);
        Assert.True(completed);
        Assert.Equal(50, firstJson.GetProperty("frames").GetInt32());

        _behaviour = (_, _) => Done();
        Assert.Equal(HttpStatusCode.OK, (await _http.PostAsJsonAsync("/lipsync", Body())).StatusCode);   // the gate is free again
    }

    [Fact]
    public async Task A_clip_that_cannot_be_processed_is_422_a_failure_is_500_and_neither_leaves_the_service_busy()
    {
        _behaviour = (o, _) => throw new InvalidDataException($"{o.Video}: no face found in any of the 50 frames");
        var (status, json) = await Read(await _http.PostAsJsonAsync("/lipsync", Body()));
        Assert.Equal(HttpStatusCode.UnprocessableEntity, status);
        Assert.Contains("in.mp4", json.GetProperty("error").GetString());
        Assert.Contains("no face", json.GetProperty("error").GetString());

        _behaviour = (_, _) => throw new InvalidOperationException("ffmpeg failed writing out.mp4: no space left");
        (status, json) = await Read(await _http.PostAsJsonAsync("/lipsync", Body()));
        Assert.Equal(HttpStatusCode.InternalServerError, status);
        Assert.Contains("out.mp4", json.GetProperty("error").GetString());
        Assert.DoesNotContain("   at ", json.GetProperty("error").GetString());      // the message, not a stack trace

        _behaviour = (_, _) => Done();
        Assert.Equal(HttpStatusCode.OK, (await _http.PostAsJsonAsync("/lipsync", Body())).StatusCode);
        Assert.False((await Read(await _http.GetAsync("/health"))).Json.GetProperty("busy").GetBoolean());
    }
}
