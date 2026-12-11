using System.Security.Cryptography;
using System.Text;
using MuseTalk.Cli;
using MuseTalk.Core;
using MuseTalk.Core.Pipeline;
using MuseTalk.Core.Video;
using MuseTalk.Tests.Support;

namespace MuseTalk.Tests.Pipeline;

/// <summary>The command line and the model check, with no models: they must fail clearly, and say which file.</summary>
public class CliTests
{
    private static (int Code, string Out, string Err) Run(params string[] args)
    {
        var o = new StringWriter();
        var e = new StringWriter();
        var code = Commands.Run(args, o, e);
        return (code, o.ToString(), e.ToString());
    }

    [Fact]
    public void Help_and_version_say_what_there_is()
    {
        var help = Run("--help");
        Assert.Equal(0, help.Code);
        Assert.Contains("lipsync", help.Out);
        Assert.Contains("check", help.Out);
        Assert.Contains("--face-detector", help.Out);
        Assert.Contains("--face-hold", help.Out);
        Assert.Equal(0, Run("--version").Code);
        Assert.Equal(0, Run().Code);
    }

    [Fact]
    public void A_wrong_command_line_is_a_usage_error_and_says_what_is_wrong()
    {
        Assert.Equal((2, true), Test(Run("frobnicate"), "unknown command 'frobnicate'"));
        Assert.Equal((2, true), Test(Run("lipsync", "--video", "a.mp4"), "--audio is required"));
        Assert.Equal((2, true), Test(Run("lipsync", "--video"), "--video needs a value"));
        Assert.Equal((2, true), Test(Run("lipsync", "--colour", "1"), "unknown option '--colour'"));
        Assert.Equal((2, true), Test(Run("lipsync", "--video", "a", "--audio", "b", "--out", "c", "--lip-color", "1.5"), "--lip-color is between 0 and 1"));
        Assert.Equal((2, true), Test(Run("lipsync", "--video", "a", "--audio", "b", "--out", "c", "--batch", "many"), "'many' is not a number"));
        Assert.Equal((2, true), Test(Run("lipsync", "--video", "a", "--audio", "b", "--out", "c", "--face-detector", "yunet"), "--face-detector 'yunet' is not full or short"));
        Assert.Equal((2, true), Test(Run("lipsync", "--video", "a", "--audio", "b", "--out", "c", "--face-hold", "-1"), "--face-hold is at least 0"));
        Assert.Equal((2, true), Test(Run("lipsync", "--video", "a", "--audio", "b", "--out", "c", "--face-hold", "some"), "'some' is not a number"));

        static (int, bool) Test((int Code, string Out, string Err) r, string text) => (r.Code, r.Err.Contains(text));
    }

    [Fact]
    public void A_missing_input_file_is_named()
    {
        using var temp = new TempFolder();
        File.WriteAllText(temp.File("audio.wav"), "x");
        var r = Run("lipsync", "--video", temp.File("nothing.mp4"), "--audio", temp.File("audio.wav"), "--out", temp.File("out.mp4"));
        Assert.Equal(1, r.Code);
        Assert.Contains("nothing.mp4", r.Err);

        File.WriteAllText(temp.File("video.mp4"), "x");
        r = Run("lipsync", "--video", temp.File("video.mp4"), "--audio", temp.File("no-audio.wav"), "--out", temp.File("out.mp4"));
        Assert.Equal(1, r.Code);
        Assert.Contains("no-audio.wav", r.Err);
    }

    [Fact]
    public void The_output_may_not_be_the_input_and_its_folder_must_exist()
    {
        using var temp = new TempFolder();
        File.WriteAllText(temp.File("video.mp4"), "x");
        File.WriteAllText(temp.File("audio.wav"), "x");
        var same = Run("lipsync", "--video", temp.File("video.mp4"), "--audio", temp.File("audio.wav"), "--out", temp.File("video.mp4"));
        Assert.Equal(2, same.Code);
        Assert.Contains("would be overwritten", same.Err);
        var nowhere = Run("lipsync", "--video", temp.File("video.mp4"), "--audio", temp.File("audio.wav"), "--out", temp.File("missing-folder/out.mp4"));
        Assert.Equal(1, nowhere.Code);
        Assert.Contains("missing-folder", nowhere.Err);
    }

    [Fact]
    public void Without_a_models_folder_the_message_says_how_to_give_one()
    {
        var saved = Environment.GetEnvironmentVariable(ModelsFolder.EnvironmentVariable);
        try
        {
            Environment.SetEnvironmentVariable(ModelsFolder.EnvironmentVariable, null);
            var r = Run("check");
            Assert.Equal(1, r.Code);
            Assert.Contains("--models", r.Err);
            Assert.Contains(ModelsFolder.EnvironmentVariable, r.Err);
        }
        finally { Environment.SetEnvironmentVariable(ModelsFolder.EnvironmentVariable, saved); }
    }

    // ---------------------------------------------------------------- the model check, on small files
    private static string Hex(string text) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

    private static string Folder(TempFolder temp, Dictionary<string, string> files, Func<string, string>? manifestHash = null, bool manifest = true)
    {
        foreach (var (name, text) in files) File.WriteAllText(temp.File(name), text);
        if (manifest)
        {
            var entries = files.Select(f => $$"""{"file": "{{f.Key}}", "size": {{Encoding.UTF8.GetByteCount(f.Value)}}, "sha256": "{{(manifestHash ?? Hex)(f.Value)}}"}""");
            File.WriteAllText(temp.File("models.json"), $$"""{"models": [{{string.Join(",", entries)}}]}""");
        }
        return temp.Path;
    }

    private static Dictionary<string, string> All() => new()
    {
        ["face_detector_full_range.onnx"] = "a", ["face_landmarker.onnx"] = "b", ["whisper_tiny_encoder.fp32.onnx"] = "c",
        ["vae_encoder.fp32.onnx"] = "d", ["vae_decoder.fp32.onnx"] = "e", ["unet.fp32.onnx"] = "f",
    };

    [Fact]
    public void A_complete_folder_checks_out_and_the_unets_weights_beside_its_graph_count_only_when_the_manifest_lists_them()
    {
        using var temp = new TempFolder();
        var files = All();
        files["unet.fp32.onnx.data"] = "weights";
        var results = ModelCheck.Run(ModelSet.Open(Folder(temp, files)));
        Assert.All(results, r => Assert.True(r.Ok, $"{r.File}: {r.Problem}"));
        Assert.Equal(7, results.Count);
        Assert.All(results, r => Assert.True(r.HashMatches));

        using var small = new TempFolder();   // a UNet with no external weights: the .data file is not required
        var noData = ModelCheck.Run(ModelSet.Open(Folder(small, All())));
        Assert.Equal(6, noData.Count);
        Assert.All(noData, r => Assert.True(r.Ok));
    }

    [Fact]
    public void A_missing_a_short_or_a_damaged_file_is_found_and_named()
    {
        using var temp = new TempFolder();
        var files = All();
        Folder(temp, files);
        File.Delete(temp.File("face_detector_full_range.onnx"));
        File.WriteAllText(temp.File("vae_encoder.fp32.onnx"), "");                 // truncated: size differs
        File.WriteAllText(temp.File("vae_decoder.fp32.onnx"), "X");                 // same size, other bytes: hash differs
        var results = ModelCheck.Run(ModelSet.Open(temp.Path)).ToDictionary(r => r.File);

        Assert.False(results["face_detector_full_range.onnx"].Present);
        Assert.Equal("missing", results["face_detector_full_range.onnx"].Problem);
        Assert.False(results["vae_encoder.fp32.onnx"].Ok);
        Assert.Contains("size", results["vae_encoder.fp32.onnx"].Problem);
        Assert.False(results["vae_decoder.fp32.onnx"].Ok);
        Assert.Contains("SHA-256", results["vae_decoder.fp32.onnx"].Problem);
        Assert.True(results["unet.fp32.onnx"].Ok);

        var cli = Run("check", "--models", temp.Path);
        Assert.Equal(1, cli.Code);
        Assert.Contains("face_detector_full_range.onnx", cli.Out);
        Assert.Contains("PROBLEMS", cli.Out);
    }

    [Fact]
    public void Without_the_hash_only_the_size_is_judged_and_without_a_manifest_nothing_can_be()
    {
        using var temp = new TempFolder();
        Folder(temp, All());
        File.WriteAllText(temp.File("vae_decoder.fp32.onnx"), "X");
        var quick = ModelCheck.Run(ModelSet.Open(temp.Path), hash: false).ToDictionary(r => r.File);
        Assert.True(quick["vae_decoder.fp32.onnx"].Ok);
        Assert.Null(quick["vae_decoder.fp32.onnx"].HashMatches);

        using var bare = new TempFolder();
        Folder(bare, All(), manifest: false);
        var results = ModelCheck.Run(ModelSet.Open(bare.Path));
        Assert.All(results, r => Assert.Contains("models.json is not in the folder", r.Problem));
    }

    [Fact]
    public void The_precision_picks_the_files_and_anything_else_is_refused()
    {
        var half = new ModelSet("/m", ModelSet.Fp16);
        Assert.EndsWith("unet.fp16.onnx", half.UNet);
        Assert.EndsWith("face_detector_full_range.onnx", half.FaceDetector);   // the face models have one precision; the full range detector is the default
        Assert.Throws<ArgumentException>(() => ModelSet.Open(Path.GetTempPath(), "fp8"));
    }

    [Fact]
    public void The_short_range_detector_is_asked_for_by_name_and_only_the_chosen_detectors_file_is_required()
    {
        Assert.Equal(FaceDetectorKind.FullRange, ModelSet.ParseDetector(null));
        Assert.Equal(FaceDetectorKind.FullRange, ModelSet.ParseDetector("full"));
        Assert.Equal(FaceDetectorKind.ShortRange, ModelSet.ParseDetector("short"));
        Assert.Throws<ArgumentException>(() => ModelSet.ParseDetector("yunet"));

        using var temp = new TempFolder();
        var files = All();
        files.Remove("face_detector_full_range.onnx");
        files["face_detector.onnx"] = "a";                                          // a folder made by port-musetalk: only the short range detector
        Folder(temp, files);

        var full = ModelCheck.Run(ModelSet.Open(temp.Path)).ToDictionary(r => r.File);
        Assert.Equal("missing", full["face_detector_full_range.onnx"].Problem);      // the default needs the new file, and names it
        Assert.DoesNotContain("face_detector.onnx", full.Keys);

        var shortRange = ModelCheck.Run(ModelSet.Open(temp.Path, detector: FaceDetectorKind.ShortRange));
        Assert.All(shortRange, r => Assert.True(r.Ok, $"{r.File}: {r.Problem}"));
        Assert.DoesNotContain(shortRange, r => r.File == "face_detector_full_range.onnx");
    }

    [Fact]
    public void Check_lists_the_file_of_the_detector_that_was_asked_for()
    {
        using var temp = new TempFolder();
        var files = All();
        files["face_detector.onnx"] = "a";
        Folder(temp, files);

        var byDefault = Run("check", "--models", temp.Path);
        Assert.Contains("face_detector_full_range.onnx", byDefault.Out);
        Assert.DoesNotContain("face_detector.onnx", byDefault.Out);

        var asked = Run("check", "--models", temp.Path, "--face-detector", "short");
        Assert.Contains("face_detector.onnx", asked.Out);
        Assert.DoesNotContain("face_detector_full_range.onnx", asked.Out);
        Assert.Equal(2, Run("check", "--models", temp.Path, "--face-detector", "yunet").Code);
    }

    [Fact]
    public void A_full_range_file_with_another_hash_than_the_manifests_is_named()
    {
        using var temp = new TempFolder();
        Folder(temp, All());
        File.WriteAllText(temp.File("face_detector_full_range.onnx"), "Z");           // same size as "a", other bytes
        var bad = ModelCheck.Run(ModelSet.Open(temp.Path)).Single(r => !r.Ok);
        Assert.Equal("face_detector_full_range.onnx", bad.File);
        Assert.Contains("SHA-256", bad.Problem);
    }

    [Fact]
    public void Odd_sides_are_refused_by_the_writer_before_anything_is_written()
    {
        using var temp = new TempFolder();
        var e = Assert.Throws<ArgumentException>(() => new VideoWriter(temp.File("out.mp4"), new VideoInfo(895, 896, 25, "25/1")));
        Assert.Contains("even", e.Message);
        Assert.Empty(Directory.GetFiles(temp.Path));
    }
}
