using System.Runtime.InteropServices;
using SharpInference.Architectures.Rwkv6;
using SharpInference.Architectures.Rwkv7;
using SharpInference.Backends.CpuVm;
using SharpInference.Backends.D3D12Vm;
using SharpInference.Gguf;
using SharpInference.Instructions;
using SharpInference.Instructions.Cpu;
using SharpInference.Instructions.D3D12;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;
using SharpInference.Vm.Optimization.GraphHelper;
using Xunit.Abstractions;

namespace SharpInference.Tests;

public sealed class RwkvTinyExecutionPipelineTests(ITestOutputHelper output)
{
    [RwkvModelTheory]
    [InlineData("rwkv-6", "6v0-3m", "FP32")]
    [InlineData("rwkv-6", "6v0-3m", "FP16")]
    [InlineData("rwkv-7", "7v0-834K", "FP32")]
    [InlineData("rwkv-7", "7v0-834K", "FP16")]
    public void TinyModelBuildsAndEmitsCpuProgram(string architecture, string model, string precision)
    {
        using var catalog = Open(model, precision);
        Assert.Equal(architecture, RwkvModelArchitectureDetector.Detect(catalog));
        Assert.Equal(architecture, RwkvModelArchitectureDetector.Detect(catalog.Path));
        var logical = architecture == "rwkv-6"
            ? new PortableRwkv6GraphProvider().Build(catalog)
            : new PortableRwkv7GraphProvider().Build(catalog);
        IInstructionCollectionProvider[] providers =
        [
            new CpuFloat32InstructionCollection(),
            new CpuFloat16InstructionCollection(),
        ];
        var policy = CpuExecutionBackendPolicy.Instance;
        var execution = new DefaultExecutionGraphConverter(providers, policy).Convert(logical, new(architecture, "cpu-vm"));
        var program = new VmExecutionGraphEmitter(policy, providers).Emit(execution);
        var rootDefinition = program.Definitions.Single(definition =>
            definition.Id == $"graph.{execution.MainGraphId}");

        Assert.Equal("forward", Assert.Single(program.Entries).Name);
        Assert.Equal(execution.MainGraph!.Actions.Select(node => node.Id),
            rootDefinition.Nodes.Select(node => node.Id));
        Assert.Contains(program.Slots, slot => slot.BindingKey is not null);
        Assert.Contains(program.Slots, slot => slot.Id == "token");
        Assert.Contains(program.Slots, slot => slot.Id == "logits");
        Assert.NotEmpty(new CpuVmCompiler(providers).GenerateSource(program).Source);
    }

    [RwkvModelTheory]
    [InlineData("rwkv-6", "6v0-3m", "FP32", false)]
    [InlineData("rwkv-6", "6v0-3m", "FP16", false)]
    [InlineData("rwkv-7", "7v0-834K", "FP32", false)]
    [InlineData("rwkv-7", "7v0-834K", "FP16", false)]
    [InlineData("rwkv-6", "6v0-3m", "FP32", true)]
    [InlineData("rwkv-6", "6v0-3m", "FP16", true)]
    [InlineData("rwkv-7", "7v0-834K", "FP32", true)]
    [InlineData("rwkv-7", "7v0-834K", "FP16", true)]
    public void TinyGgufMatchesIndependentMultiTokenLogitsAndIsolatesSessions(
        string architecture, string model, string precision, bool gpu)
    {
        using var catalog = Open(model, precision);
        var logical = architecture == "rwkv-6"
            ? new PortableRwkv6GraphProvider().Build(catalog)
            : new PortableRwkv7GraphProvider().Build(catalog);
        IInstructionCollectionProvider[] providers = gpu
            ? [new GpuFloat32InstructionCollection(), new GpuFloat16InstructionCollection()]
            : [new CpuFloat32InstructionCollection(), new CpuFloat16InstructionCollection()];
        var backend = gpu ? "d3d12-vm" : "cpu-vm";
        IExecutionBackendPolicy policy = gpu
            ? D3D12ExecutionBackendPolicy.Instance : CpuExecutionBackendPolicy.Instance;
        var execution = new DefaultExecutionGraphConverter(providers, policy).Convert(logical, new(architecture, backend));
        var program = new VmExecutionGraphEmitter(policy, providers).Emit(execution);
        var first = CreateBuffers(program, catalog);
        var second = CreateBuffers(program, catalog);
        var tokenIndex = program.Slots.ToList().FindIndex(slot => slot.Id == "token");
        var logitsIndex = program.Slots.ToList().FindIndex(slot => slot.Id == "logits");
        var expected = RwkvTestModels.ReadExpectedLogits($"{model}-{precision}-sequence");
        Assert.Equal(3 * 256, expected.Length);
        var maximumMae = 0f;

        if (gpu)
        {
            var artifact = new D3D12VmCompiler(providers).Compile(program);
            using var firstExecutor = artifact.CreateExecutorForExplicitGlobalUploads();
            using var secondExecutor = artifact.CreateExecutorForExplicitGlobalUploads();
            var globals = Enumerable.Range(0, program.Slots.Count)
                .Where(index => program.Slots[index].Scope == VmSlotScope.Global).ToArray();
            firstExecutor.UploadSlots(first, globals);
            secondExecutor.UploadSlots(second, globals);
            VerifyInterleavedSessions(
                (session, buffers) =>
                {
                    var executor = session == 0 ? firstExecutor : secondExecutor;
                    executor.Upload(tokenIndex, buffers[tokenIndex]);
                    executor.Execute("forward");
                    executor.Readback(logitsIndex, buffers[logitsIndex]);
                });
        }
        else
        {
            var artifact = new CpuVmCompiler(providers).Compile(program);
            using var firstExecutor = artifact.CreateExecutor();
            using var secondExecutor = artifact.CreateExecutor();
            VerifyInterleavedSessions(
                (session, buffers) => (session == 0 ? firstExecutor : secondExecutor).Execute("forward", buffers));
        }

        output.WriteLine(
            $"REFERENCE,{architecture},{precision},{backend},MaxMae={maximumMae:G9},Limit=0.0011,IndependentSessions=2");

        void VerifyInterleavedSessions(Action<int, byte[][]> execute)
        {
            // Stagger the two streams so accidental shared recurrent state cannot produce a valid replay.
            Run(0, 0);
            Run(0, 1);
            Run(1, 0);
            Run(0, 2);
            var completedFirst = first[logitsIndex].ToArray();
            Run(1, 1);
            Run(1, 2);
            Assert.Equal(completedFirst, first[logitsIndex]);
            Assert.Equal(first[logitsIndex], second[logitsIndex]);

            void Run(int session, int step)
            {
                var buffers = session == 0 ? first : second;
                var token = new[] { (int)'"', (int)'i', (int)'n' }[step];
                MemoryMarshal.Write(buffers[tokenIndex], token);
                execute(session, buffers);
                var actual = MemoryMarshal.Cast<byte, float>(buffers[logitsIndex]).ToArray();
                maximumMae = MathF.Max(maximumMae,
                    AssertLogits(actual, expected.AsSpan(step * 256, 256).ToArray(),
                        $"{architecture}/{precision}/{backend}/session{session}/token{step}"));
                if (step == 2)
                {
                    maximumMae = MathF.Max(maximumMae,
                        AssertLogits(actual, RwkvTestModels.ReadExpectedLogits(model),
                            $"{architecture}/{precision}/{backend}/original-rwkv.cpp-reference"));
                }
            }
        }
    }

    private static GgufModelTensorCatalog Open(string model, string precision) =>
        GgufModelTensorCatalog.Open(Path.Combine(
            RwkvTestModels.GetDirectory(), $"tiny-rwkv-{model}-{precision}.gguf"));

    private static byte[][] CreateBuffers(VmProgram program, IModelTensorCatalog catalog)
    {
        var buffers = program.Slots.Select(slot => new byte[checked((int)slot.Tensor.ByteLength)]).ToArray();
        for (var index = 0; index < program.Slots.Count; index++)
        {
            var slot = program.Slots[index];
            if (slot.Scope != VmSlotScope.Global)
            {
                continue;
            }

            using var storage = new VmMemoryStorage(buffers[index].Length);
            VmModelBindings.InitializeGlobal(catalog, slot, storage);
            storage.Read(0, buffers[index]);
        }

        return buffers;
    }

    private static float AssertLogits(float[] actual, float[] expected, string context)
    {
        Assert.Equal(expected.Length, actual.Length);
        Assert.All(actual, value => Assert.True(float.IsFinite(value), context));
        Assert.Contains(actual, value => value != 0f);
        var mae = actual.Zip(expected, (value, reference) => MathF.Abs(value - reference)).Average();
        Assert.True(mae <= 0.0011f, $"{context}: mean absolute error {mae:G9}.");
        return mae;
    }
}
