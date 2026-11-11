using System.Text;
using SharpInference.Gguf;

namespace SharpInference.Tests;

internal sealed class ModelLoadingTestFiles : IDisposable
{
    public string DirectoryPath { get; } = Path.Combine(Path.GetTempPath(), $"sharp-loading-{Guid.NewGuid():N}");

    public ModelLoadingTestFiles() => Directory.CreateDirectory(DirectoryPath);

    public string WriteText(string name, string text)
    {
        var path = Path.Combine(DirectoryPath, name);
        File.WriteAllText(path, text);
        return path;
    }

    public string WriteGguf(string name, Dictionary<string, object> metadata,
        Dictionary<string, ulong[]> tensors, GgufModelTensorType type = GgufModelTensorType.Float32)
    {
        var path = Path.Combine(DirectoryPath, name);
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        writer.Write(0x46554747u);
        writer.Write(3u);
        writer.Write((ulong)tensors.Count);
        writer.Write((ulong)metadata.Count);
        foreach (var (key, value) in metadata)
        {
            WriteString(key);
            switch (value)
            {
                case string text:
                    writer.Write((uint)GgufMetadataType.String);
                    WriteString(text);
                    break;
                case uint number:
                    writer.Write((uint)GgufMetadataType.UInt32);
                    writer.Write(number);
                    break;
                case float number:
                    writer.Write((uint)GgufMetadataType.Float32);
                    writer.Write(number);
                    break;
                default:
                    throw new ArgumentException($"Unsupported test metadata value '{key}'.");
            }
        }
        ulong offset = 0;
        foreach (var (key, dimensions) in tensors)
        {
            WriteString(key);
            writer.Write((uint)dimensions.Length);
            foreach (var dimension in dimensions)
            {
                writer.Write(dimension);
            }
            writer.Write((uint)type);
            writer.Write(offset);
            offset += dimensions.Aggregate(1ul, (count, dimension) => count * dimension) *
                (type == GgufModelTensorType.Float16 ? 2ul : 4ul);
        }
        while (stream.Position % 32 != 0)
        {
            writer.Write((byte)0);
        }
        writer.Flush();
        stream.SetLength(checked(stream.Position + (long)offset));
        return path;

        void WriteString(string value)
        {
            var bytes = Encoding.UTF8.GetBytes(value);
            writer.Write((ulong)bytes.Length);
            writer.Write(bytes);
        }
    }

    public void Dispose()
    {
        foreach (var path in Directory.GetFiles(DirectoryPath))
        {
            File.Delete(path);
        }
        Directory.Delete(DirectoryPath);
    }
}
