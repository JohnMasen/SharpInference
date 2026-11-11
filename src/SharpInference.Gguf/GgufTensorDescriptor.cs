namespace SharpInference.Gguf;

/// <summary>Describes tensor storage without exposing or mapping its values.</summary>
public sealed record GgufTensorDescriptor(
    string Name,
    GgufModelTensorType Type,
    IReadOnlyList<ulong> Dimensions,
    long AbsoluteOffset,
    long ByteLength);
