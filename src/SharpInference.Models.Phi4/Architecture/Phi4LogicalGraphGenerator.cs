using SharpInference.Gguf;
using SharpInference.Graphs.Logical;
using SharpInference.ModelLoading;

namespace SharpInference.Architectures.Phi4;

/// <summary>Builds the existing text graph from the supported Phi-4 multimodal package.</summary>
public sealed class Phi4LogicalGraphGenerator : ILogicalGraphGenerator
{
    private readonly Phi4TextGraphModule module;

    public Phi4LogicalGraphGenerator(int maximumContext = 4096, Phi4Adapter adapter = Phi4Adapter.None)
    {
        module = new(maximumContext, adapter: adapter);
    }

    public string Id => "phi4.multimodal.text";

    public bool CanProcess(ModelLoadingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var files = FindComponents(context);
        if (files is null)
        {
            return false;
        }
        var structures = files.Take(4)
            .Select(file => GgufModelFile.ReadStructure(context.GetFilePath(file))).ToArray();
        // Parsing errors propagate; only model incompatibility becomes a non-candidate.
        try
        {
            using var catalog = CreateCatalog(structures);
            ValidateGraphs(catalog);
            return true;
        }
        catch (Exception error) when (error is InvalidDataException or OverflowException)
        {
            return false;
        }
    }

    public LogicalGraphPackage Build(ModelLoadingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var files = FindComponents(context) ??
            throw new InvalidDataException("The Phi-4 package files or component architecture metadata do not match.");
        var structures = files.Take(4)
            .Select(file => GgufModelFile.ReadStructure(context.GetFilePath(file))).ToArray();
        using var catalog = CreateCatalog(structures);
        ValidateGraphs(catalog);
        return module.Build(catalog);
    }

    private static ModelLoadingFile[]? FindComponents(ModelLoadingContext context)
    {
        var files = new List<ModelLoadingFile>();
        foreach (var name in Phi4ModelPackage.FileNames)
        {
            var matches = context.Files.Where(file => file.FileName == name).ToArray();
            if (matches.Length != 1)
            {
                return null;
            }
            files.Add(matches[0]);
        }
        if (!Matches(files[0].GgufMetadata, "general.architecture", "phi3") ||
            !Matches(files[1].GgufMetadata, "general.architecture", "clip") ||
            !Matches(files[2].GgufMetadata, "general.architecture", "phi3") ||
            !Matches(files[2].GgufMetadata, "adapter.type", "lora") ||
            !Matches(files[2].GgufMetadata, "general.name", "Vision Lora") ||
            !Matches(files[3].GgufMetadata, "general.architecture", "phi3") ||
            !Matches(files[3].GgufMetadata, "adapter.type", "lora") ||
            !Matches(files[3].GgufMetadata, "general.name", "Speech Lora"))
        {
            return null;
        }
        return files.ToArray();
    }

    private static bool Matches(IReadOnlyDictionary<string, object>? metadata, string key, string expected) =>
        metadata is not null && metadata.TryGetValue(key, out var value) &&
        value is string text && text == expected;

    private static Phi4PackageTensorCatalog CreateCatalog(GgufModelStructure[] structures)
    {
        if (!Matches(structures[0].Metadata, "general.architecture", "phi3") ||
            !Matches(structures[1].Metadata, "general.architecture", "clip") ||
            !Matches(structures[2].Metadata, "general.architecture", "phi3") ||
            !Matches(structures[3].Metadata, "general.architecture", "phi3") ||
            !Matches(structures[2].Metadata, "adapter.type", "lora") ||
            !Matches(structures[3].Metadata, "adapter.type", "lora") ||
            !Matches(structures[2].Metadata, "general.name", "Vision Lora") ||
            !Matches(structures[3].Metadata, "general.name", "Speech Lora"))
        {
            throw new InvalidDataException("Phi-4 component architecture or adapter metadata does not match.");
        }
        var parameters = Phi4PackageGraphReader.ReadParameters(structures[0]);
        foreach (var structure in structures)
        {
            foreach (var tensor in structure.Tensors.Values)
            {
                if (tensor.Type is not (GgufModelTensorType.Float16 or GgufModelTensorType.Float32) ||
                    tensor.Dimensions.Any(value => value > int.MaxValue))
                {
                    throw new InvalidDataException($"Phi-4 tensor '{tensor.Name}' requires supported FP16/FP32 dimensions.");
                }
                if (structure != structures[1] && tensor.Name.StartsWith("blk.", StringComparison.Ordinal))
                {
                    var end = tensor.Name.IndexOf('.', 4);
                    if (end < 0 || !int.TryParse(tensor.Name.AsSpan(4, end - 4),
                            System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture,
                            out var layer) || layer < 0 || layer >= parameters.Layers)
                    {
                        throw new InvalidDataException($"Phi-4 tensor '{tensor.Name}' has a layer index inconsistent with metadata.");
                    }
                }
            }
        }
        var root = Path.GetDirectoryName(structures[0].Path)!;
        return new(root, parameters,
            new GgufStructureTensorCatalog(structures[0], reverseDimensions: true),
            new GgufStructureTensorCatalog(structures[1], reverseDimensions: true),
            new GgufStructureTensorCatalog(structures[2], reverseDimensions: true),
            new GgufStructureTensorCatalog(structures[3], reverseDimensions: true),
            visionAdapterAlpha: structures[2].GetMetadata<float>("adapter.lora.alpha"),
            speechAdapterAlpha: structures[3].GetMetadata<float>("adapter.lora.alpha"));
    }

    private void ValidateGraphs(Phi4PackageTensorCatalog catalog)
    {
        _ = module.ReadMetadata(catalog);
        _ = new Phi4TextGraphModule(adapter: Phi4Adapter.Vision).ReadMetadata(catalog);
        _ = new Phi4TextGraphModule(adapter: Phi4Adapter.Speech).ReadMetadata(catalog);
    }
}
