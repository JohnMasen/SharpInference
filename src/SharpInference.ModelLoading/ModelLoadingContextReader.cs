using System.Buffers.Binary;
using System.Text.Json;
using SharpInference.Gguf;

namespace SharpInference.ModelLoading;

public static class ModelLoadingContextReader
{
    public static ModelLoadingContext Read(string sourcePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);
        sourcePath = Path.GetFullPath(sourcePath);
        var attributes = File.GetAttributes(sourcePath);
        var isDirectory = (attributes & FileAttributes.Directory) != 0;
        var root = isDirectory ? sourcePath : Path.GetDirectoryName(sourcePath)!;
        var paths = isDirectory
            ? Directory.GetFiles(root).Order(StringComparer.Ordinal).ToList()
            : new List<string> { sourcePath };
        var descriptionPath = Path.Combine(root, "model.json");
        ModelLoadingPreferences? preferences = null;
        if (File.Exists(descriptionPath))
        {
            preferences = ReadPreferences(descriptionPath);
            if (!paths.Contains(descriptionPath, StringComparer.OrdinalIgnoreCase))
            {
                paths.Add(descriptionPath);
            }
        }

        var files = new List<ModelLoadingFile>(paths.Count);
        Span<byte> magic = stackalloc byte[4];
        foreach (var path in paths.Order(StringComparer.Ordinal))
        {
            using var stream = File.OpenRead(path);
            var count = stream.ReadAtLeast(magic, magic.Length, throwOnEndOfStream: false);
            var isGguf = count == magic.Length &&
                BinaryPrimitives.ReadUInt32LittleEndian(magic) == 0x46554747;
            var metadata = isGguf || Path.GetExtension(path).Equals(".gguf", StringComparison.OrdinalIgnoreCase)
                ? GgufModelFile.ReadStructure(path).Metadata
                : null;
            files.Add(new(Path.GetRelativePath(root, path), metadata));
        }
        return new(sourcePath, files.AsReadOnly(), preferences);
    }

    private static ModelLoadingPreferences ReadPreferences(string path)
    {
        using var stream = File.OpenRead(path);
        using var document = JsonDocument.Parse(stream);
        if (document.RootElement.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException($"Model preferences '{path}' must be an object.");
        }

        string? generator = null;
        string? backend = null;
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var property in document.RootElement.EnumerateObject())
        {
            if (!seen.Add(property.Name) ||
                property.Name is not ("graphGeneratorId" or "backendId") ||
                property.Value.ValueKind != JsonValueKind.String ||
                string.IsNullOrWhiteSpace(property.Value.GetString()))
            {
                throw new InvalidDataException($"Invalid model preference '{property.Name}' in '{path}'.");
            }
            if (property.Name == "graphGeneratorId")
            {
                generator = property.Value.GetString();
            }
            else
            {
                backend = property.Value.GetString();
            }
        }
        return new(generator, backend);
    }
}
