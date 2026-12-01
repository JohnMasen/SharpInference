using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Text;

namespace SharpInference.Gguf.Tests;

public sealed class GgufModelTensorCatalogTests
{
    [Theory]
    [InlineData(GgufModelTensorType.Float32)]
    [InlineData(GgufModelTensorType.Float16)]
    public void CatalogPreservesNamesNativeDimensionsTypeAndMappedValues(GgufModelTensorType type)
    {
        WithModel(type, path =>
        {
            using var model = GgufModelFile.Open(path);
            using var catalog = new GgufModelTensorCatalog(model);
            Assert.Equal(model.Path, catalog.Path);
            Assert.Equal("weight", Assert.Single(catalog.Names));
            Assert.False(catalog.TryGet("missing", out _));
            Assert.Throws<InvalidDataException>(() => catalog.GetRequired("missing"));
            var tensor = catalog.GetRequired("weight");
            Assert.True(catalog.TryGet("weight", out var same));
            Assert.Same(tensor, same);
            Assert.Equal("weight", tensor.Name);
            Assert.Equal(new[] { 2, 3 }, tensor.Dimensions);
            Assert.Equal(type == GgufModelTensorType.Float16
                ? TensorDataType.Float16 : TensorDataType.Float32, tensor.DataType);
            if (type == GgufModelTensorType.Float16)
            {
                Assert.True(Unsafe.AreSame(
                    ref MemoryMarshal.GetReference(tensor.HalfValues),
                    ref MemoryMarshal.GetReference(model.GetTensor("weight").HalfValues)));
                Assert.True(MemoryMarshal.Cast<Half, byte>(tensor.HalfValues).SequenceEqual(model.GetTensor("weight").Bytes));
                Assert.Equal(6, tensor.HalfValues.Length);
                Assert.Equal((Half)6, tensor.HalfValues[^1]);
                Assert.Throws<InvalidOperationException>(() => tensor.FloatValues.Length);
            }
            else
            {
                Assert.True(Unsafe.AreSame(
                    ref MemoryMarshal.GetReference(tensor.FloatValues),
                    ref MemoryMarshal.GetReference(model.GetTensor("weight").FloatValues)));
                Assert.True(MemoryMarshal.Cast<float, byte>(tensor.FloatValues).SequenceEqual(model.GetTensor("weight").Bytes));
                Assert.Equal(6, tensor.FloatValues.Length);
                Assert.Equal(6f, tensor.FloatValues[^1]);
                Assert.Throws<InvalidOperationException>(() => tensor.HalfValues.Length);
            }

            catalog.Dispose();
            Assert.Equal(6f, type == GgufModelTensorType.Float16
                ? model.GetTensor("weight").GetHalfValue(5) : model.GetTensor("weight").GetFloatValue(5));
            Assert.Throws<ObjectDisposedException>(() => catalog.GetRequired("weight"));
            Assert.Throws<ObjectDisposedException>(() => tensor.FloatValues.Length);
            Assert.Throws<ObjectDisposedException>(() => tensor.HalfValues.Length);
        });
    }

    [Fact]
    public void BorrowedCatalogRejectsValuesAfterMappingDisposed()
    {
        WithModel(GgufModelTensorType.Float32, path =>
        {
            using var model = GgufModelFile.Open(path);
            using var catalog = new GgufModelTensorCatalog(model);
            var tensor = catalog.GetRequired("weight");
            model.Dispose();
            Assert.Throws<ObjectDisposedException>(() => tensor.FloatValues.Length);
            Assert.Throws<ObjectDisposedException>(() => catalog.TryGet("weight", out _));
            Assert.Throws<ObjectDisposedException>(() => new GgufModelTensorCatalog(model));
        });
    }

    [Fact]
    public void OwnedCatalogReusesStructureAndReleasesFileOnDisposal()
    {
        WithModel(GgufModelTensorType.Float32, path =>
        {
            var structure = GgufModelFile.ReadStructure(path);
            var catalog = GgufModelTensorCatalog.Open(structure);
            var tensor = catalog.GetRequired("weight");
            Assert.Equal(1f, tensor.FloatValues[0]);
            catalog.Dispose();
            catalog.Dispose();
            Assert.Throws<ObjectDisposedException>(() => tensor.FloatValues.Length);
            using var exclusive = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            Assert.Equal(structure.FileLength, exclusive.Length);
        });
    }

    [Fact]
    public void UnsupportedStorageFailsWithoutConvertingOrRetainingMapping()
    {
        WithModel(GgufModelTensorType.Int8, path =>
        {
            Assert.Throws<NotSupportedException>(() => GgufModelTensorCatalog.Open(path));
            using var exclusive = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        });
    }

    private static void WithModel(GgufModelTensorType type, Action<string> action)
    {
        var path = Path.Combine(Directory.GetCurrentDirectory(), $"catalog-test-{Guid.NewGuid():N}.gguf");
        try
        {
            using (var stream = File.Create(path))
            using (var writer = new BinaryWriter(stream))
            {
                writer.Write(0x46554747u);
                writer.Write(3u);
                writer.Write(1ul);
                writer.Write(0ul);
                var name = Encoding.UTF8.GetBytes("weight");
                writer.Write((ulong)name.Length);
                writer.Write(name);
                writer.Write(2u);
                writer.Write(2ul);
                writer.Write(3ul);
                writer.Write((uint)type);
                writer.Write(0ul);
                while (stream.Position % 32 != 0)
                {
                    writer.Write((byte)0);
                }

                for (var value = 1; value <= 6; value++)
                {
                    if (type == GgufModelTensorType.Float32)
                    {
                        writer.Write((float)value);
                    }
                    else if (type == GgufModelTensorType.Float16)
                    {
                        writer.Write(BitConverter.HalfToUInt16Bits((Half)value));
                    }
                    else
                    {
                        writer.Write((byte)value);
                    }
                }
            }

            action(path);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
