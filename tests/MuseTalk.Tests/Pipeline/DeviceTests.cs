using Microsoft.ML.OnnxRuntime;
using MuseTalk.Cli;
using MuseTalk.Core.Pipeline;

namespace MuseTalk.Tests.Pipeline;

/// <summary>Device choice. On CI there is only the CPU; the GPU providers are tried by hand on the server and the Macs (task 5.4).</summary>
public class DeviceTests
{
    private static readonly string[] Available = OrtEnv.Instance().GetAvailableProviders();

    [Fact]
    public void The_probe_model_is_a_valid_onnx_graph_the_runtime_runs()
    {
        Assert.Null(DeviceSelection.Probe(DeviceSelection.Cpu, 0));
    }

    [Fact]
    public void The_cpu_is_always_there_and_has_nothing_to_explain()
    {
        var cpu = DeviceSelection.Select("cpu");
        Assert.Equal(("cpu", "cpu", null), (cpu.Requested, cpu.Device, cpu.Fallback));
        using var options = cpu.Options();
        Assert.NotNull(options);
    }

    [Theory]
    [InlineData("cuda", "CUDAExecutionProvider")]
    [InlineData("directml", "DmlExecutionProvider")]
    [InlineData("coreml", "CoreMLExecutionProvider")]
    public void A_named_device_is_used_if_it_loads_and_otherwise_the_cpu_is_used_and_the_refusal_is_said(string name, string provider)
    {
        var choice = DeviceSelection.Select(name);
        Assert.Equal(name, choice.Requested);
        if (choice.Device == name) return;                           // a machine with that provider: nothing to refuse
        Assert.Equal("cpu", choice.Device);
        Assert.NotNull(choice.Fallback);
        Assert.Contains(name, choice.Fallback);
        Assert.Contains("using the CPU", choice.Fallback);
        // a build that does not carry the provider cannot have loaded it
        if (!Available.Contains(provider)) Assert.NotEqual(name, choice.Device);
    }

    [Fact]
    public void Auto_takes_the_first_that_loads_and_says_what_was_refused_before_it()
    {
        var auto = DeviceSelection.Select("auto");
        Assert.Equal("auto", auto.Requested);
        Assert.Contains(auto.Device, new[] { "cuda", "directml", "cpu" });        // never coreml: only by name
        if (auto.Device == "cpu")
        {
            Assert.NotNull(auto.Fallback);
            foreach (var tried in new[] { "cuda", "directml" }) Assert.Contains(tried, auto.Fallback);   // every one was tried and is named
            Assert.DoesNotContain("coreml", auto.Fallback);
        }
        Assert.Equal(auto.Device, DeviceSelection.Select(null).Device);                                           // no value is auto
    }

    [Fact]
    public void A_name_that_is_not_a_device_or_a_negative_number_is_refused()
    {
        var e = Assert.Throws<ArgumentException>(() => DeviceSelection.Select("tpu"));
        Assert.Contains("auto, cuda, directml, coreml, cpu", e.Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => DeviceSelection.Select("cuda", -1));
        Assert.Equal("cpu", DeviceSelection.Select("CPU").Device);   // case does not matter
    }

    [Fact]
    public void The_command_line_takes_the_device_and_refuses_a_wrong_one()
    {
        var o = new StringWriter();
        var e = new StringWriter();
        Assert.Equal(2, Commands.Run(["lipsync", "--video", "a", "--audio", "b", "--out", "c", "--device", "tpu"], o, e));
        Assert.Contains("tpu", e.ToString());
        Assert.Contains("--device", Commands.Run(["--help"], o, e) == 0 ? o.ToString() : "");
    }
}
