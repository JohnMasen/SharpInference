using SharpInference.Gguf;
using SharpInference.Graphs.Logical;
using SharpInference.ModelLoading;

namespace SharpInference.Architectures.Rwkv7;

/// <summary>Recognizes RWKV-7 GGUF weights and builds the portable RWKV-7 graph.</summary>
public sealed class Rwkv7LogicalGraphGenerator : ILogicalGraphGenerator
{
    public string Id => "rwkv7.portable";

    public bool CanProcess(ModelLoadingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var files = RwkvGraphValidation.FindFiles(context, "rwkv7", "rwkv-7");
        if (files.Length != 1)
        {
            return false;
        }
        var structure = GgufModelFile.ReadStructure(context.GetFilePath(files[0]));
        return Validate(structure) is null;
    }

    public LogicalGraphPackage Build(ModelLoadingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var files = RwkvGraphValidation.FindFiles(context, "rwkv7", "rwkv-7");
        if (files.Length != 1)
        {
            throw new InvalidDataException($"Generator '{Id}' requires exactly one compatible RWKV GGUF file.");
        }
        var structure = GgufModelFile.ReadStructure(context.GetFilePath(files[0]));
        var error = Validate(structure);
        if (error is not null)
        {
            throw new InvalidDataException($"Generator '{Id}': {error}");
        }
        using var catalog = new GgufStructureTensorCatalog(structure);
        return new PortableRwkv7GraphProvider().Build(catalog);
    }

    private static string? Validate(GgufModelStructure structure)
    {
        if (!RwkvGraphValidation.MatchesArchitecture(structure.Metadata, "rwkv7", "rwkv-7"))
        {
            return "The architecture metadata does not match.";
        }
        var validation = new RwkvGraphValidation(structure);
        var error = validation.ValidateCommon("rwkv7.block_count");
        if (error is not null)
        {
            return error;
        }
        var tensors = validation.Tensors;
        var width = validation.Width;
        IReadOnlyList<ulong>? headShape = null;
        for (var layer = 0; layer < validation.Layers; layer++)
        {
            var prefix = $"blocks.{layer}.";
            var att = prefix + "att.";
            error = validation.ValidateLayer(prefix);
            if (error is not null)
            {
                return error;
            }
            var headName = att + "r_k";
            if (!tensors.TryGetValue(headName, out var head) || head.Dimensions.Count != 2 ||
                validation.Vector(headName, width) is not null ||
                headShape is not null && !head.Dimensions.SequenceEqual(headShape))
            {
                return $"Tensor '{headName}' has inconsistent attention head dimensions.";
            }
            headShape = head.Dimensions;
            if (tensors.ContainsKey(att + "time_maa_x"))
            {
                return "RWKV-6 mixing weights cannot be used by the RWKV-7 generator.";
            }
            foreach (var name in new[] { "w0", "a0", "k_k", "k_a" })
            {
                if (validation.Vector(att + name, width) is { } failure)
                {
                    return failure;
                }
            }
            error = validation.Vector(att + "x_rwkvag", checked(6 * width)) ??
                validation.Vector(prefix + "ffn.x_k", width);
            foreach (var branch in layer == 0 ? new[] { "w", "a", "g" } : new[] { "w", "a", "g", "v" })
            {
                error ??= validation.LowRank(att + branch + "1", att + branch + "2", width, width);
            }
            if (layer > 0)
            {
                error ??= validation.Vector(att + "v0", width);
            }
            if (error is not null)
            {
                return error;
            }
        }
        return null;
    }
}
