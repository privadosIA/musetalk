using MuseTalk.Core.Pipeline;
using MuseTalk.Tests.Support;

namespace MuseTalk.Tests.Pipeline;

/// <summary>The loading of the NVIDIA libraries a CUDA build carries; with the real ones it is tried by hand on a machine with a GPU (task 5.3).</summary>
public class CudaRuntimeTests
{
    [Fact]
    public void No_bundled_folder_means_nothing_to_load()
    {
        using var temp = new TempFolder();
        Assert.Null(CudaRuntime.Folder(null, temp.Path));                         // no cuda-runtime beside the application
        Assert.Null(CudaRuntime.Folder(temp.File("nowhere"), temp.Path));         // a folder asked for that does not exist
        Assert.Null(CudaRuntime.Preload(null));
    }

    [Fact]
    public void The_folder_is_found_beside_the_application_or_where_the_variable_says()
    {
        using var temp = new TempFolder();
        Directory.CreateDirectory(temp.File("cuda-runtime"));
        Assert.Equal(temp.File("cuda-runtime"), CudaRuntime.Folder(null, temp.Path));

        using var other = new TempFolder();
        Assert.Equal(other.Path, CudaRuntime.Folder(other.Path, temp.Path));
    }

    [Fact]
    public void A_folder_without_the_libraries_or_with_broken_ones_says_which_and_why()
    {
        if (!OperatingSystem.IsLinux()) return;                                   // on Windows the DLLs beside the executable are found as they are
        using var temp = new TempFolder();
        var empty = CudaRuntime.Preload(temp.Path);
        Assert.NotNull(empty);
        foreach (var name in CudaRuntime.Libraries) Assert.Contains($"{name} is not in", empty);

        File.WriteAllText(temp.File("libcudart.so.13"), "this is not an ELF file");
        var broken = CudaRuntime.Preload(temp.Path)!;
        Assert.Contains("libcudart.so.13", broken);
        Assert.Contains("could not be loaded", broken);
        Assert.Contains("libcudnn.so.9 is not in", broken);
    }
}
