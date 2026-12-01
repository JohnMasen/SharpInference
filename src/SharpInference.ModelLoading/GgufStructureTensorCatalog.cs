using SharpInference.Gguf;

namespace SharpInference.ModelLoading;

/// <summary>Adapts tensor descriptions for graph construction, never for weight binding.</summary>
public sealed class GgufStructureTensorCatalog : IModelFile
{
    private readonly Dictionary<string, IModelTensor> tensors;
    private bool disposed;

    public GgufStructureTensorCatalog(GgufModelStructure structure, bool reverseDimensions = false)
    {
        ArgumentNullException.ThrowIfNull(structure);
        Path = structure.Path;
        tensors = structure.Tensors.ToDictionary(pair => pair.Key,
            pair => (IModelTensor)new Tensor(pair.Value, reverseDimensions), StringComparer.Ordinal);
        Names = Array.AsReadOnly(tensors.Keys.ToArray());
    }

    public string Path { get; }
    public IReadOnlyCollection<string> Names { get; }

    public bool TryGet(string name, out IModelTensor tensor)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return tensors.TryGetValue(name, out tensor!);
    }

    public IModelTensor GetRequired(string name) => TryGet(name, out var tensor) ? tensor :
        throw new InvalidDataException($"GGUF tensor '{name}' is missing.");

    public void Dispose() => disposed = true;

    private sealed class Tensor : IModelTensor
    {
        public Tensor(GgufTensorDescriptor descriptor, bool reverseDimensions)
        {
            Name = descriptor.Name;
            DataType = descriptor.Type switch
            {
                GgufModelTensorType.Float32 => TensorDataType.Float32,
                GgufModelTensorType.Float16 => TensorDataType.Float16,
                _ => throw new NotSupportedException($"Tensor '{Name}' requires FP16 or FP32 graph storage."),
            };
            Dimensions = Array.AsReadOnly((reverseDimensions
                ? descriptor.Dimensions.Reverse() : descriptor.Dimensions)
                .Select(dimension => checked((int)dimension)).ToArray());
        }

        public string Name { get; }
        public TensorDataType DataType { get; }
        public IReadOnlyList<int> Dimensions { get; }
        public ReadOnlySpan<float> FloatValues =>
            throw new InvalidOperationException("A structure-only catalog does not expose weight values.");
        public ReadOnlySpan<Half> HalfValues =>
            throw new InvalidOperationException("A structure-only catalog does not expose weight values.");
    }
}
