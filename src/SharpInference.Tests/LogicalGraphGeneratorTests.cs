using SharpInference.Architectures.Phi4;
using SharpInference.Architectures.Rwkv6;
using SharpInference.Architectures.Rwkv7;
using SharpInference.Gguf;
using SharpInference.Graphs;
using SharpInference.Graphs.Logical;
using SharpInference.ModelLoading;

namespace SharpInference.Tests;

public sealed class LogicalGraphGeneratorTests
{
    [Theory]
    [InlineData(6, 2, 1, GgufModelTensorType.Float32)]
    [InlineData(6, 4, 3, GgufModelTensorType.Float16)]
    [InlineData(7, 2, 1, GgufModelTensorType.Float16)]
    [InlineData(7, 4, 3, GgufModelTensorType.Float32)]
    public void Rwkv_AcceptsVariableSizesAndMatchesExistingGraphs(
        int version, int width, int layers, GgufModelTensorType type)
    {
        using var files = new ModelLoadingTestFiles();
        var path = files.WriteGguf("model.gguf", RwkvMetadata(version, layers),
            RwkvTensors(version, width, layers), type);
        var context = ModelLoadingContextReader.Read(path);
        var generator = CreateRwkvGenerator(version);
        Assert.True(generator.CanProcess(context));
        Assert.False(CreateRwkvGenerator(version == 6 ? 7 : 6).CanProcess(context));
        var graph = generator.Build(context);
        using var catalog = new GgufStructureTensorCatalog(GgufModelFile.ReadStructure(path));
        var expected = version == 6 ? new PortableRwkv6GraphProvider().Build(catalog) :
            new PortableRwkv7GraphProvider().Build(catalog);
        Assert.Equal(LogicalGraphPackageXml.Serialize(expected), LogicalGraphPackageXml.Serialize(graph));
        Assert.DoesNotContain(graph.Validate(), diagnostic => diagnostic.Severity == GraphDiagnosticSeverity.Error);
    }

    [Theory]
    [InlineData(6, "missing")]
    [InlineData(6, "shape")]
    [InlineData(6, "layers")]
    [InlineData(7, "missing")]
    [InlineData(7, "shape")]
    [InlineData(7, "layers")]
    public void Rwkv_RejectsMissingLayerWeightsAndInconsistentShapes(int version, string defect)
    {
        using var files = new ModelLoadingTestFiles();
        var tensors = RwkvTensors(version, 4, 3);
        var metadata = RwkvMetadata(version, 3);
        if (defect == "missing")
        {
            tensors.Remove("blocks.1.att.key.weight");
        }
        else if (defect == "shape")
        {
            tensors["blocks.1.att.key.weight"] = [3, 4];
        }
        else
        {
            metadata[$"rwkv{version}.block_count"] = 2u;
        }
        var path = files.WriteGguf("model.gguf", metadata, tensors);
        var context = ModelLoadingContextReader.Read(path);
        var generator = CreateRwkvGenerator(version);
        Assert.False(generator.CanProcess(context));
        Assert.Throws<InvalidDataException>(() => generator.Build(context));
    }

    [Theory]
    [InlineData(6)]
    [InlineData(7)]
    public void Rwkv_DoesNotOpenFilesWhenArchitectureDoesNotMatch(int version)
    {
        var context = new ModelLoadingContext(@"Z:\missing", [
            new("missing.gguf", new Dictionary<string, object> { ["general.architecture"] = "phi3" })]);
        Assert.False(CreateRwkvGenerator(version).CanProcess(context));
    }

    [Theory]
    [InlineData(6)]
    [InlineData(7)]
    public void Rwkv_PropagatesFileErrorsAfterArchitectureMatch(int version)
    {
        using var files = new ModelLoadingTestFiles();
        var path = files.WriteGguf("model.gguf", RwkvMetadata(version, 1), RwkvTensors(version, 2, 1));
        var context = ModelLoadingContextReader.Read(path);
        File.Delete(path);
        Assert.Throws<FileNotFoundException>(() => CreateRwkvGenerator(version).CanProcess(context));
    }

    [Fact]
    public void Rwkv_RegistersIndependentGeneratorsWithStableIds()
    {
        var registry = new LogicalGraphGeneratorRegistry();
        var rwkv6 = new Rwkv6LogicalGraphGenerator();
        var rwkv7 = new Rwkv7LogicalGraphGenerator();
        registry.Register(rwkv6);
        registry.Register(rwkv7);
        Assert.Same(rwkv6, registry.GetRequired("rwkv6.portable"));
        Assert.Same(rwkv7, registry.GetRequired("rwkv7.portable"));
    }

    [Theory]
    [InlineData(6)]
    [InlineData(7)]
    public void Rwkv_AcceptsArchitectureAliasAndRejectsAmbiguousFiles(int version)
    {
        using var files = new ModelLoadingTestFiles();
        var metadata = RwkvMetadata(version, 1);
        metadata["general.architecture"] = $"rwkv-{version}";
        var path = files.WriteGguf("first.gguf", metadata, RwkvTensors(version, 2, 1));
        var generator = CreateRwkvGenerator(version);
        var context = ModelLoadingContextReader.Read(path);
        Assert.True(generator.CanProcess(context));
        generator.Build(context);

        files.WriteGguf("second.gguf", metadata, RwkvTensors(version, 2, 1));
        context = ModelLoadingContextReader.Read(files.DirectoryPath);
        Assert.False(generator.CanProcess(context));
        Assert.Throws<InvalidDataException>(() => generator.Build(context));
    }

    [Theory]
    [InlineData(6, "mixed")]
    [InlineData(6, "low-rank")]
    [InlineData(6, "head")]
    [InlineData(6, "mixing-groups")]
    [InlineData(7, "mixed")]
    [InlineData(7, "low-rank")]
    [InlineData(7, "head")]
    [InlineData(7, "later-value")]
    public void Rwkv_RejectsVersionSpecificWeightDefects(int version, string defect)
    {
        using var files = new ModelLoadingTestFiles();
        var tensors = RwkvTensors(version, 4, 3);
        if (defect == "mixed")
        {
            tensors[version == 6 ? "blocks.1.att.r_k" : "blocks.1.att.time_maa_x"] = [4];
        }
        else if (defect == "low-rank")
        {
            tensors[version == 6 ? "blocks.1.att.time_decay_w2" : "blocks.1.att.a2"] = [2, 4];
        }
        else if (defect == "head")
        {
            tensors[version == 6 ? "blocks.1.att.time_faaaa" : "blocks.1.att.r_k"] =
                version == 6 ? [1, 2, 2] : [2, 2];
        }
        else if (defect == "mixing-groups")
        {
            tensors["blocks.1.att.time_maa_w2"] = [2, 4, 5];
        }
        else
        {
            tensors.Remove("blocks.1.att.v0");
        }
        var path = files.WriteGguf("model.gguf", RwkvMetadata(version, 3), tensors);
        var context = ModelLoadingContextReader.Read(path);
        var generator = CreateRwkvGenerator(version);
        Assert.False(generator.CanProcess(context));
        Assert.Throws<InvalidDataException>(() => generator.Build(context));
    }

    [Theory]
    [InlineData(2, 1, Phi4Adapter.None)]
    [InlineData(4, 3, Phi4Adapter.Vision)]
    [InlineData(4, 3, Phi4Adapter.Speech)]
    public void Phi4_UsesComponentMetadataAndValidatesAllDecoderAndAdapterLayers(
        int width, int layers, Phi4Adapter adapter)
    {
        using var files = new ModelLoadingTestFiles();
        WritePhi4(files, width, layers);
        var context = ModelLoadingContextReader.Read(files.DirectoryPath);
        var generator = new Phi4LogicalGraphGenerator(adapter: adapter);
        Assert.True(generator.CanProcess(context));
        var graph = generator.Build(context);
        Assert.Equal("phi4.text", graph.MainGraphId);
        Assert.DoesNotContain(graph.Validate(), diagnostic => diagnostic.Severity == GraphDiagnosticSeverity.Error);
        using var catalog = OpenPhi4Descriptors(context, width, layers);
        Assert.Equal(LogicalGraphPackageXml.Serialize(new Phi4TextGraphModule(adapter: adapter).Build(catalog)),
            LogicalGraphPackageXml.Serialize(graph));
    }

    [Theory]
    [InlineData("architecture")]
    [InlineData("missing-layer")]
    [InlineData("adapter")]
    [InlineData("shape")]
    [InlineData("layer-count")]
    public void Phi4_RejectsMismatchedComponentsAndRequiredWeightStructure(string defect)
    {
        using var files = new ModelLoadingTestFiles();
        WritePhi4(files, 4, 3, defect);
        var context = ModelLoadingContextReader.Read(files.DirectoryPath);
        var generator = new Phi4LogicalGraphGenerator();
        Assert.False(generator.CanProcess(context));
        Assert.Throws<InvalidDataException>(() => generator.Build(context));
    }

    private static ILogicalGraphGenerator CreateRwkvGenerator(int version) => version switch
    {
        6 => new Rwkv6LogicalGraphGenerator(),
        7 => new Rwkv7LogicalGraphGenerator(),
        _ => throw new ArgumentOutOfRangeException(nameof(version)),
    };

    private static Dictionary<string, object> RwkvMetadata(int version, int layers) => new()
    {
        ["general.architecture"] = $"rwkv{version}",
        [$"rwkv{version}.block_count"] = (uint)layers,
    };

    private static Dictionary<string, ulong[]> RwkvTensors(int version, int width, int layers)
    {
        var tensors = new Dictionary<string, ulong[]>();
        void Add(string name, params ulong[] shape) => tensors.Add(name, shape);
        var w = (ulong)width;
        Add("emb.weight", w, 3);
        Add("head.weight", w, 3);
        foreach (var name in new[] { "blocks.0.ln0", "ln_out" })
        {
            Add(name + ".weight", w);
            Add(name + ".bias", w);
        }
        for (var layer = 0; layer < layers; layer++)
        {
            var prefix = $"blocks.{layer}.";
            var att = prefix + "att.";
            foreach (var name in new[] { "ln1", "ln2", "att.ln_x" })
            {
                Add(prefix + name + ".weight", w);
                Add(prefix + name + ".bias", w);
            }
            foreach (var name in new[] { "receptance.weight", "key.weight", "value.weight", "output.weight" })
            {
                Add(att + name, w, w);
            }
            Add(prefix + "ffn.key.weight", w, w + 1);
            Add(prefix + "ffn.value.weight", w + 1, w);
            if (version == 7)
            {
                Add(att + "r_k", 1, w);
                Add(att + "x_rwkvag", 6, w);
                foreach (var name in new[] { "w0", "a0", "k_k", "k_a" })
                {
                    Add(att + name, w);
                }
                foreach (var name in layer == 0 ? new[] { "w", "a", "g" } : new[] { "w", "a", "g", "v" })
                {
                    Add(att + name + "1", w, 1);
                    Add(att + name + "2", 1, w);
                }
                if (layer > 0)
                {
                    Add(att + "v0", w);
                }
                Add(prefix + "ffn.x_k", w);
            }
            else
            {
                Add(att + "time_faaaa", 1, 1, w);
                foreach (var name in new[] { "x", "w", "k", "v", "r", "g" })
                {
                    Add(att + "time_maa_" + name, w);
                }
                Add(att + "time_maa_w1", w, 5);
                Add(att + "time_maa_w2", 1, w, 5);
                Add(att + "time_decay", w);
                Add(att + "time_decay_w1", w, 1);
                Add(att + "time_decay_w2", 1, w);
                Add(att + "gate.weight", w, w);
                Add(prefix + "ffn.time_maa_k", w);
                Add(prefix + "ffn.time_maa_r", w);
                Add(prefix + "ffn.receptance.weight", w, w);
            }
        }
        return tensors;
    }

    private static void WritePhi4(ModelLoadingTestFiles files, int width, int layers, string? defect = null)
    {
        var w = (ulong)width;
        var text = new Dictionary<string, ulong[]>
        {
            ["token_embd.weight"] = [w, 3],
            ["output_norm.weight"] = [w],
        };
        var adapters = new Dictionary<string, ulong[]>();
        for (var layer = 0; layer < layers; layer++)
        {
            var prefix = $"blk.{layer}.";
            text[prefix + "attn_norm.weight"] = [w];
            text[prefix + "ffn_norm.weight"] = [w];
            foreach (var (name, input, output) in new[]
            {
                ("attn_qkv.weight", w, w + 4),
                ("attn_output.weight", w, w),
                ("ffn_up.weight", w, 6ul),
                ("ffn_down.weight", 3ul, w),
            })
            {
                text[prefix + name] = [input, output];
                adapters[prefix + name + ".lora_a"] = [input, 1];
                adapters[prefix + name + ".lora_b"] = [1, output];
            }
        }
        if (defect == "missing-layer")
        {
            text.Remove("blk.1.attn_qkv.weight");
        }
        if (defect == "shape")
        {
            text["blk.1.attn_output.weight"] = [w + 1, w];
        }
        var metadata = new Dictionary<string, object>
        {
            ["general.architecture"] = "phi3",
            ["phi3.block_count"] = (uint)(defect == "layer-count" ? layers - 1 : layers),
            ["phi3.attention.head_count"] = (uint)(width / 2),
            ["phi3.attention.head_count_kv"] = 1u,
            ["phi3.rope.dimension_count"] = 2u,
            ["phi3.rope.freq_base"] = 10000f,
            ["phi3.attention.layer_norm_rms_epsilon"] = 1e-5f,
            ["phi3.rope.scaling.attn_factor"] = 1f,
        };
        files.WriteGguf("Phi-4-multimodal-text-f16.gguf", metadata, text);
        files.WriteGguf("Phi-4-multimodal-omni-f16.gguf",
            new() { ["general.architecture"] = defect == "architecture" ? "phi3" : "clip" }, new());
        files.WriteGguf("Phi-4-multimodal-vision-lora-f16.gguf", AdapterMetadata("Vision Lora"), adapters);
        var speech = new Dictionary<string, ulong[]>(adapters);
        if (defect == "adapter")
        {
            speech.Remove("blk.1.ffn_down.weight.lora_b");
        }
        files.WriteGguf("Phi-4-multimodal-speech-lora-f16.gguf", AdapterMetadata("Speech Lora"), speech);
        files.WriteText("tokenizer.json", "{}");
    }

    private static Dictionary<string, object> AdapterMetadata(string name) => new()
    {
        ["general.architecture"] = "phi3",
        ["general.name"] = name,
        ["adapter.type"] = "lora",
        ["adapter.lora.alpha"] = 1f,
    };

    private static Phi4PackageTensorCatalog OpenPhi4Descriptors(ModelLoadingContext context, int width, int layers)
    {
        GgufStructureTensorCatalog Open(string name) => new(
            GgufModelFile.ReadStructure(Path.Combine(context.SourcePath, name)), reverseDimensions: true);
        return new(context.SourcePath, new(layers, width / 2, 1, 2, 10000, 1e-5f),
            Open("Phi-4-multimodal-text-f16.gguf"), Open("Phi-4-multimodal-omni-f16.gguf"),
            Open("Phi-4-multimodal-vision-lora-f16.gguf"), Open("Phi-4-multimodal-speech-lora-f16.gguf"),
            visionAdapterAlpha: 1, speechAdapterAlpha: 1);
    }
}
