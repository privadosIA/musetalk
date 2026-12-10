using MuseTalk.Core;

namespace MuseTalk.Tests;

/// <summary>
/// A test that needs the ONNX models. It is skipped, saying why, when MUSETALK_MODELS does not point to an existing folder
/// (models and weights are never in the repository).
/// </summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class RequiresModelsAttribute : FactAttribute
{
    public RequiresModelsAttribute()
    {
        if (ModelsFolder.FromEnvironment() is null)
            Skip = $"needs the models: set {ModelsFolder.EnvironmentVariable} to the folder with the .onnx files and models.json";
    }
}
