using SharpInference.Gguf;
using SharpInference.Graphs.Logical;
using SharpInference.ModelLoading;

namespace SharpInference.Architectures.Rwkv6;

/// <summary>Recognizes RWKV-6 GGUF weights and builds the portable RWKV-6 graph.</summary>
public sealed class Rwkv6LogicalGraphGenerator : ILogicalGraphGenerator
{
    public string Id => "rwkv6.portable";

    public bool CanProcess(ModelLoadingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var files = RwkvGraphValidation.FindFiles(context, "rwkv6", "rwkv-6");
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
        var files = RwkvGraphValidation.FindFiles(context, "rwkv6", "rwkv-6");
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
        return new PortableRwkv6GraphProvider().Build(catalog);
    }

    private static string? Validate(GgufModelStructure structure)
    {
        if (!RwkvGraphValidation.MatchesArchitecture(structure.Metadata, "rwkv6", "rwkv-6"))
        {
            return "The architecture metadata does not match.";
        }
        var validation = new RwkvGraphValidation(structure);
        var error = validation.ValidateCommon("rwkv6.block_count");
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
            var headName = att + "time_faaaa";
            if (!tensors.TryGetValue(headName, out var head) || head.Dimensions.Count != 3 ||
                head.Dimensions[0] != 1 || validation.Vector(headName, width) is not null ||
                headShape is not null && !head.Dimensions.SequenceEqual(headShape))
            {
                return $"Tensor '{headName}' has inconsistent attention head dimensions.";
            }
            headShape = head.Dimensions;
            if (tensors.ContainsKey(att + "r_k") || tensors.ContainsKey(att + "k_k"))
            {
                return "RWKV-7 weights cannot be used by the RWKV-6 generator.";
            }
            foreach (var name in new[] { "x", "w", "k", "v", "r", "g" })
            {
                error ??= validation.Vector(att + "time_maa_" + name, width);
            }
            error ??= validation.Vector(att + "time_decay", width) ??
                validation.Vector(prefix + "ffn.time_maa_k", width) ??
                validation.Vector(prefix + "ffn.time_maa_r", width) ??
                validation.Matrix(prefix + "ffn.receptance.weight", width, width) ??
                validation.Matrix(att + "gate.weight", width, width) ??
                validation.LowRank(att + "time_decay_w1", att + "time_decay_w2", width, width) ??
                validation.Matrix(att + "time_maa_w1", width, null);
            if (error is null)
            {
                var grouped = tensors[att + "time_maa_w1"].Dimensions[1];
                if (grouped % 5 != 0 || !tensors.TryGetValue(att + "time_maa_w2", out var w2) ||
                    !w2.Dimensions.SequenceEqual(new[] { grouped / 5, width, 5ul }))
                {
                    error = $"Tensor '{att}time_maa_w2' must match the five mixing groups.";
                }
            }
            if (error is not null)
            {
                return error;
            }
        }
        return null;
    }
}
