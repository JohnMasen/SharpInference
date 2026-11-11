namespace SharpInference.Gguf;

/// <summary>Describes a GGUF file without retaining streams or mapped weight data.</summary>
public sealed class GgufModelStructure
{
    internal GgufModelStructure(string path, long fileLength, DateTime lastWriteTimeUtc,
        IReadOnlyDictionary<string, object> metadata,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors)
    {
        Path = path;
        FileLength = fileLength;
        LastWriteTimeUtc = lastWriteTimeUtc;
        Metadata = metadata;
        Tensors = tensors;
    }

    public string Path { get; }
    public long FileLength { get; }
    public DateTime LastWriteTimeUtc { get; }
    public IReadOnlyDictionary<string, object> Metadata { get; }
    public IReadOnlyDictionary<string, GgufTensorDescriptor> Tensors { get; }

    public T GetMetadata<T>(string key) => GgufModelFile.ReadMetadata<T>(Metadata, key);
}
