using System.Text.Json;
using SharpInference.Gguf;
using SharpInference.Graphs.Logical;
using SharpInference.ModelLoading;

namespace SharpInference.Tests;

public sealed class ModelLoadingTests
{
    [Fact]
    public void Reader_PreservesPerFileMetadataAndUnresolvedPreferences()
    {
        using var files = new ModelLoadingTestFiles();
        files.WriteGguf("a.gguf", new() { ["general.architecture"] = "first" }, new());
        files.WriteGguf("b.data", new() { ["general.architecture"] = "second" }, new());
        files.WriteText("model.json", """{"graphGeneratorId":"not-registered","backendId":"custom"}""");
        var context = ModelLoadingContextReader.Read(files.DirectoryPath);
        Assert.Equal(Path.GetFullPath(files.DirectoryPath), context.SourcePath);
        Assert.Equal("first", context.Files.Single(file => file.FileName == "a.gguf").GgufMetadata!["general.architecture"]);
        Assert.Equal("second", context.Files.Single(file => file.FileName == "b.data").GgufMetadata!["general.architecture"]);
        Assert.Null(context.Files.Single(file => file.FileName == "model.json").GgufMetadata);
        Assert.Equal(new ModelLoadingPreferences("not-registered", "custom"), context.Preferences);
        Assert.Equal(3, context.Files.Count);
    }

    [Fact]
    public void Reader_SingleFileDoesNotIncludeSiblingModels()
    {
        using var files = new ModelLoadingTestFiles();
        var path = files.WriteGguf("a.gguf", new(), new());
        files.WriteGguf("b.gguf", new(), new());
        files.WriteText("model.json", """{"backendId":"cpu"}""");
        var context = ModelLoadingContextReader.Read(path);
        Assert.Equal(new[] { "a.gguf", "model.json" }, context.Files.Select(file => file.FileName));
        Assert.Equal(path, context.GetFilePath(context.Files[0]));
        Assert.Equal("cpu", context.Preferences!.BackendId);
        Assert.Null(context.Preferences.GraphGeneratorId);
    }

    [Fact]
    public void Reader_AbsentPreferencesAndNonGgufAreSupported()
    {
        using var files = new ModelLoadingTestFiles();
        files.WriteText("notes.txt", "a");
        var context = ModelLoadingContextReader.Read(files.DirectoryPath);
        Assert.Null(context.Preferences);
        Assert.Null(Assert.Single(context.Files).GgufMetadata);
    }

    [Theory]
    [InlineData("""{"backendId":""}""")]
    [InlineData("""{"backendId":null}""")]
    [InlineData("""{"backendId":1}""")]
    [InlineData("""{"unknown":"cpu"}""")]
    [InlineData("""{"backendId":"cpu","backendId":"gpu"}""")]
    [InlineData("[]")]
    public void Reader_RejectsInvalidPreferences(string json)
    {
        using var files = new ModelLoadingTestFiles();
        files.WriteText("model.json", json);
        Assert.Throws<InvalidDataException>(() => ModelLoadingContextReader.Read(files.DirectoryPath));
    }

    [Fact]
    public void Reader_DoesNotRecurseIntoSubdirectories()
    {
        using var files = new ModelLoadingTestFiles();
        var nested = Directory.CreateDirectory(Path.Combine(files.DirectoryPath, "nested")).FullName;
        var nestedFile = Path.Combine(nested, "broken.gguf");
        try
        {
            File.WriteAllText(nestedFile, "invalid");
            Assert.Empty(ModelLoadingContextReader.Read(files.DirectoryPath).Files);
        }
        finally
        {
            File.Delete(nestedFile);
            Directory.Delete(nested);
        }
    }

    [Fact]
    public void Reader_EmptyPreferencesObjectDoesNotSelectAnything()
    {
        using var files = new ModelLoadingTestFiles();
        files.WriteText("model.json", "{}");
        Assert.Equal(new ModelLoadingPreferences(null, null),
            ModelLoadingContextReader.Read(files.DirectoryPath).Preferences);
    }

    [Fact]
    public void Reader_PropagatesMalformedJsonAndGgufErrors()
    {
        using var files = new ModelLoadingTestFiles();
        var description = files.WriteText("model.json", "{");
        Assert.ThrowsAny<JsonException>(() => ModelLoadingContextReader.Read(files.DirectoryPath));
        File.Delete(description);
        files.WriteText("broken.gguf", "invalid");
        Assert.Throws<InvalidDataException>(() => ModelLoadingContextReader.Read(files.DirectoryPath));
    }

    [Fact]
    public void Registry_ListsAllAndFiltersCandidatesWithoutSelectingOrApplyingPreferences()
    {
        var registry = new LogicalGraphGeneratorRegistry();
        var context = new ModelLoadingContext("unused", [], new("unsupported", "unused"));
        registry.Register(new StubGenerator("one", true));
        registry.Register(new StubGenerator("two", true));
        registry.Register(new StubGenerator("unsupported", false));
        Assert.Equal(new[] { "one", "two", "unsupported" }, registry.GetRegisteredIds());
        Assert.Equal(new[] { "one", "two" }, registry.FindCandidates(context));
        Assert.Equal("unsupported", registry.GetRequired("unsupported").Id);
        Assert.Throws<ArgumentException>(() => registry.Register(new StubGenerator("one", true)));
        Assert.Throws<KeyNotFoundException>(() => registry.GetRequired("ONE"));
        Assert.Empty(new LogicalGraphGeneratorRegistry().FindCandidates(context));
    }

    [Fact]
    public void Registry_DoesNotHidePluginErrors()
    {
        var registry = new LogicalGraphGeneratorRegistry();
        registry.Register(new ThrowingGenerator());
        Assert.Throws<IOException>(() => registry.FindCandidates(new("unused", [])));
    }

    [Fact]
    public void StructureCatalog_DoesNotExposeWeightValues()
    {
        using var files = new ModelLoadingTestFiles();
        var path = files.WriteGguf("a.gguf", new(), new() { ["weight"] = [2, 3] });
        using var catalog = new GgufStructureTensorCatalog(GgufModelFile.ReadStructure(path), reverseDimensions: true);
        var tensor = catalog.GetRequired("weight");
        Assert.Equal(new[] { 3, 2 }, tensor.Dimensions);
        Assert.Throws<InvalidOperationException>(() => tensor.FloatValues.ToArray());
    }

    private sealed record StubGenerator(string Id, bool Supported) : ILogicalGraphGenerator
    {
        public bool CanProcess(ModelLoadingContext context) => Supported;
        public LogicalGraphPackage Build(ModelLoadingContext context) => throw new NotSupportedException();
    }

    private sealed class ThrowingGenerator : ILogicalGraphGenerator
    {
        public string Id => "throws";
        public bool CanProcess(ModelLoadingContext context) => throw new IOException("test");
        public LogicalGraphPackage Build(ModelLoadingContext context) => throw new NotSupportedException();
    }
}
