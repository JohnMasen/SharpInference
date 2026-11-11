namespace SharpInference.ModelLoading;

public sealed record ModelLoadingFile(
    string FileName,
    IReadOnlyDictionary<string, object>? GgufMetadata);
