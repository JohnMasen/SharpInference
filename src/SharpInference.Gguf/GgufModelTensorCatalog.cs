namespace SharpInference.Gguf;

/// <summary>Adapts mapped FP16/FP32 GGUF weights to the model tensor catalog contract without copying.</summary>
public sealed class GgufModelTensorCatalog : IModelFile
{
    private readonly GgufModelFile model;
    private readonly bool ownsModel;
    private readonly IReadOnlyDictionary<string, IModelTensor> tensors;
    private bool disposed;

    /// <summary>Borrows a mapped file. The caller must keep it open until all catalog consumers finish.</summary>
    public GgufModelTensorCatalog(GgufModelFile model) : this(model, false)
    {
    }

    private GgufModelTensorCatalog(GgufModelFile model, bool ownsModel)
    {
        ArgumentNullException.ThrowIfNull(model);
        model.ThrowIfDisposed();
        this.model = model;
        this.ownsModel = ownsModel;
        tensors = model.Tensors.ToDictionary(
            pair => pair.Key,
            pair => (IModelTensor)new Tensor(this, pair.Value),
            StringComparer.Ordinal);
        Names = Array.AsReadOnly(tensors.Keys.Order(StringComparer.Ordinal).ToArray());
    }

    /// <summary>Gets the mapped file's normalized path.</summary>
    public string Path => model.Path;

    /// <summary>Gets the available binding names in ordinal order.</summary>
    public IReadOnlyCollection<string> Names { get; }

    /// <summary>Opens a catalog which owns its mapping and releases it on disposal.</summary>
    public static GgufModelTensorCatalog Open(string path) => Open(GgufModelFile.ReadStructure(path));

    /// <summary>Maps a previously validated structure and owns the resulting mapping.</summary>
    public static GgufModelTensorCatalog Open(GgufModelStructure structure)
    {
        var model = GgufModelFile.Open(structure);
        try
        {
            return new(model, true);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Looks up a tensor by its unmodified GGUF name.</summary>
    public bool TryGet(string name, out IModelTensor tensor)
    {
        ThrowIfDisposed();
        return tensors.TryGetValue(name, out tensor!);
    }

    /// <summary>Gets a required tensor or reports the missing binding.</summary>
    public IModelTensor GetRequired(string name) =>
        TryGet(name, out var tensor)
            ? tensor
            : throw new InvalidDataException($"The GGUF model is missing required tensor '{name}'.");

    /// <summary>Invalidates this catalog and, for catalogs opened with Open, releases the mapping.</summary>
    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        disposed = true;
        if (ownsModel)
        {
            model.Dispose();
        }
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        model.ThrowIfDisposed();
    }

    private sealed class Tensor : IModelTensor
    {
        private readonly GgufModelTensorCatalog catalog;
        private readonly GgufModelTensor tensor;

        internal Tensor(GgufModelTensorCatalog catalog, GgufModelTensor tensor)
        {
            this.catalog = catalog;
            this.tensor = tensor;
            DataType = tensor.Type switch
            {
                GgufModelTensorType.Float32 => TensorDataType.Float32,
                GgufModelTensorType.Float16 => TensorDataType.Float16,
                _ => throw new NotSupportedException(
                    $"Tensor '{tensor.Name}' uses '{tensor.Type}'; model catalogs require FP16 or FP32 storage."),
            };
            Dimensions = Array.AsReadOnly(tensor.Dimensions.Select(value => checked((int)value)).ToArray());
        }

        public string Name => tensor.Name;
        public TensorDataType DataType { get; }
        public IReadOnlyList<int> Dimensions { get; }
        public ReadOnlySpan<float> FloatValues
        {
            get
            {
                catalog.ThrowIfDisposed();
                return tensor.FloatValues;
            }
        }
        public ReadOnlySpan<Half> HalfValues
        {
            get
            {
                catalog.ThrowIfDisposed();
                return tensor.HalfValues;
            }
        }
    }
}
