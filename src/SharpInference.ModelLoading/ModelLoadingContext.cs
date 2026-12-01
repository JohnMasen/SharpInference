namespace SharpInference.ModelLoading;

public sealed record ModelLoadingContext(
    string SourcePath,
    IReadOnlyList<ModelLoadingFile> Files,
    ModelLoadingPreferences? Preferences = null)
{
    public string GetFilePath(ModelLoadingFile file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var root = Directory.Exists(SourcePath) ? SourcePath : Path.GetDirectoryName(SourcePath)!;
        return Path.GetFullPath(Path.Combine(root, file.FileName));
    }
}
