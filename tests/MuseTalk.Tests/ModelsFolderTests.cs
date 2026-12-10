using MuseTalk.Core;

namespace MuseTalk.Tests;

public class ModelsFolderTests
{
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    public void Resolve_without_a_path_is_null(string? path) => Assert.Null(ModelsFolder.Resolve(path));

    [Fact]
    public void Resolve_a_missing_folder_is_null() =>
        Assert.Null(ModelsFolder.Resolve(Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"))));

    [Fact]
    public void Resolve_an_existing_folder_gives_its_full_path()
    {
        var dir = Directory.CreateTempSubdirectory("musetalk-models-");
        try { Assert.Equal(dir.FullName, ModelsFolder.Resolve(dir.FullName)); }
        finally { dir.Delete(); }
    }

    [Fact]
    public void RequiresModels_skips_exactly_when_there_is_no_models_folder()
    {
        var attribute = new RequiresModelsAttribute();
        Assert.Equal(ModelsFolder.FromEnvironment() is null, attribute.Skip is not null);
    }

    [RequiresModels]
    public void The_models_folder_is_there() => Assert.NotNull(ModelsFolder.FromEnvironment());
}
