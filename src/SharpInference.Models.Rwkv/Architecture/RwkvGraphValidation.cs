using System.Globalization;
using SharpInference.Gguf;
using SharpInference.ModelLoading;

namespace SharpInference.Architectures;

internal sealed class RwkvGraphValidation(GgufModelStructure structure)
{
    public IReadOnlyDictionary<string, GgufTensorDescriptor> Tensors => structure.Tensors;
    public uint Layers { get; private set; }
    public ulong Width { get; private set; }

    public static bool MatchesArchitecture(IReadOnlyDictionary<string, object>? metadata,
        string architecture, string alias) =>
        metadata is not null && metadata.TryGetValue("general.architecture", out var value) &&
        value is string name && (name == architecture || name == alias);

    public static ModelLoadingFile[] FindFiles(ModelLoadingContext context, string architecture, string alias) =>
        context.Files.Where(file => MatchesArchitecture(file.GgufMetadata, architecture, alias)).ToArray();

    public string? ValidateCommon(string layerCountKey)
    {
        if (!structure.Metadata.TryGetValue(layerCountKey, out var layerValue) ||
            layerValue is not uint layers || layers == 0 || layers > int.MaxValue)
        {
            return $"A positive {layerCountKey} UInt32 value is required.";
        }
        Layers = layers;
        foreach (var tensor in Tensors.Values)
        {
            if (tensor.Type is not (GgufModelTensorType.Float16 or GgufModelTensorType.Float32) ||
                tensor.Dimensions.Any(value => value > int.MaxValue))
            {
                return $"Tensor '{tensor.Name}' requires supported FP16/FP32 dimensions.";
            }
            if (tensor.Name.StartsWith("blocks.", StringComparison.Ordinal))
            {
                var end = tensor.Name.IndexOf('.', 7);
                if (end < 0 || !uint.TryParse(tensor.Name.AsSpan(7, end - 7), NumberStyles.None,
                        CultureInfo.InvariantCulture, out var index) || index >= layers)
                {
                    return $"Tensor '{tensor.Name}' has a layer index inconsistent with metadata.";
                }
            }
        }
        if (!Tensors.TryGetValue("emb.weight", out var embedding) || embedding.Dimensions.Count != 2)
        {
            return "The emb.weight matrix is missing or invalid.";
        }
        Width = embedding.Dimensions[0];
        var vocabulary = embedding.Dimensions[1];
        return Matrix("head.weight", Width, vocabulary) ??
            Vector("ln_out.weight", Width) ?? Vector("ln_out.bias", Width) ??
            Vector("blocks.0.ln0.weight", Width) ?? Vector("blocks.0.ln0.bias", Width);
    }

    public string? ValidateLayer(string prefix)
    {
        foreach (var name in new[] { "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias",
                     "att.ln_x.weight", "att.ln_x.bias" })
        {
            if (Vector(prefix + name, Width) is { } failure)
            {
                return failure;
            }
        }
        foreach (var name in new[] { "receptance.weight", "key.weight", "value.weight", "output.weight" })
        {
            if (Matrix(prefix + "att." + name, Width, Width) is { } failure)
            {
                return failure;
            }
        }
        var error = Matrix(prefix + "ffn.key.weight", Width, null);
        return error ?? Matrix(prefix + "ffn.value.weight",
            Tensors[prefix + "ffn.key.weight"].Dimensions[1], Width);
    }

    public string? Vector(string name, ulong count) =>
        Tensors.TryGetValue(name, out var tensor) &&
        tensor.Dimensions.Aggregate(1ul, (size, dimension) => checked(size * dimension)) == count
            ? null : $"Tensor '{name}' is missing or must contain {count} elements.";

    public string? Matrix(string name, ulong input, ulong? output) =>
        Tensors.TryGetValue(name, out var tensor) && tensor.Dimensions.Count == 2 &&
        tensor.Dimensions[0] == input && (output is null || tensor.Dimensions[1] == output)
            ? null : $"Tensor '{name}' has missing or incompatible projection dimensions.";

    public string? LowRank(string first, string second, ulong input, ulong output)
    {
        var failure = Matrix(first, input, null);
        return failure ?? Matrix(second, Tensors[first].Dimensions[1], output);
    }
}
