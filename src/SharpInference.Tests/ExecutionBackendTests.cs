using System.Runtime.InteropServices;
using SharpInference.Backends.CpuVm;
using SharpInference.Backends.D3D12Vm;
using SharpInference.Graphs;
using SharpInference.Graphs.Execution;
using SharpInference.Graphs.Logical;
using SharpInference.Instructions;
using SharpInference.Instructions.Cpu;
using SharpInference.Instructions.D3D12;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;
using SharpInference.Vm.Optimization.GraphHelper;

namespace SharpInference.Tests;

public sealed class ExecutionBackendTests
{
    private static readonly IInstructionCollectionProvider[] Cpu = [new CpuFloat32InstructionCollection()];

    [Fact]
    public void RegistriesRejectDuplicatesUnknownIdsAndIncompatibleOptimizers()
    {
        var registry = new ExecutionBackendRegistry();
        Assert.Empty(registry.GetRegisteredIds());
        var backend = new CpuVmBackend(Cpu);
        registry.Register(backend);
        Assert.Equal(["cpu-vm"], registry.GetRegisteredIds());
        Assert.Throws<ArgumentException>(() => registry.Register(backend));
        Assert.Throws<KeyNotFoundException>(() => registry.Get("unknown"));
        var context = new ExecutionGraphCompilationContext("test", backend.Id);
        Assert.Equal(2, backend.Optimizers.FindCandidates(context).Count);
        var modelOnly = new ExecutionGraphOptimizer("model.only", Cpu, backend.Policy,
            compatible: compilation => compilation.ModelType == "model");
        backend.Optimizers.Register(modelOnly);
        Assert.Throws<ArgumentException>(() => backend.Optimizers.Register(modelOnly));
        Assert.Throws<KeyNotFoundException>(() => registry.Compile(Copy(), context, backend.Id, "unknown"));
        Assert.Throws<NotSupportedException>(() => registry.Compile(Copy(), context, backend.Id, "model.only"));
        Assert.Throws<InvalidOperationException>(() =>
            registry.Compile(Copy(), new("test", "another-backend"), backend.Id, "cpu.default"));
    }

    [Fact]
    public void NonBuiltInTargetCompilesAndRoundTripsWithoutPublicBackendBranches()
    {
        var backend = new FutureBackend();
        var registry = new ExecutionBackendRegistry();
        registry.Register(backend);
        var artifact = registry.Compile(new(new LogicalGraph { Id = "main" }),
            new("test", backend.Id), backend.Id, "future.default");
        Assert.Equal("future.shader", artifact.Program.Target.Architecture);
        var xml = VmProgramXml.Serialize(artifact.Program);
        Assert.Equal(xml, VmProgramXml.Serialize(VmProgramXml.Deserialize(xml)));

        var configuration = new InstructionExecutionConfiguration(new("future.shader"), new("future.variant"));
        var program = new VmProgram("future", "test", backend.Policy.Target, [],
            [new VmDefinition("body", VmDefinitionKind.Function, [],
                [new VmNode("op", new VmOperator(new(ElementType.Float32, ElementType.Float32),
                    Guid.NewGuid(), "future.op", [], executionConfiguration: configuration))])],
            [new VmEntry("forward", "body", [])], new VmState("test", 1, []));
        var restored = VmProgramXml.Deserialize(VmProgramXml.Serialize(program));
        Assert.Equal(configuration, Assert.IsType<VmOperator>(restored.Definitions[0].Nodes[0].Instruction)
            .ExecutionConfiguration);
    }

    [Fact]
    public void ModelSelectedVariantSurvivesPassPreparationGraphXmlAndVmEmission()
    {
        IInstructionCollectionProvider[] providers = [new GpuFloat32InstructionCollection()];
        var policy = D3D12ExecutionBackendPolicy.Instance;
        var graph = new LogicalGraph { Id = "matrix" };
        var left = graph.Resource("left", new(ElementType.Float32, [2, 2]), GraphIO.In);
        var right = graph.Resource("right", left.Tensor, GraphIO.In);
        var output = graph.Resource("output", left.Tensor, GraphIO.Out);
        var product = graph.Operation("product", PrimitiveOperations.MatrixMultiply);
        product.Bind("left", left, ResourceAccess.Read).Bind("right", right, ResourceAccess.Read)
            .Bind("output", output, ResourceAccess.Write);
        product.Attributes.Add("transpose_left", "false");
        product.Attributes.Add("transpose_right", "false");
        var compiler = new ExecutionGraphCompiler(providers, policy, [new CooperativePass()]);
        var execution = compiler.Compile(new(graph), new("matrix", policy.Id));
        var restored = ExecutionGraphPackageXml.Deserialize(ExecutionGraphPackageXml.Serialize(execution));
        var selected = Assert.IsType<ExecutionOperation>(restored.MainGraph!.Actions[0]).SelectedImplementation!;
        Assert.Equal(GpuMatrixMultiplyExecution.Cooperative.Implementation.Value, selected.ImplementationId);
        var program = restored.Compile(policy, providers);
        var operation = Assert.Single(program.Definitions.SelectMany(definition => definition.Nodes)
            .Select(node => node.Instruction).OfType<VmOperator>());
        Assert.Equal(GpuMatrixMultiplyExecution.Cooperative, operation.ExecutionConfiguration);
        var vmRestored = VmProgramXml.Deserialize(VmProgramXml.Serialize(program));
        var sources = new D3D12VmCompiler(providers).GenerateSources(vmRestored);
        Assert.Contains("GroupMemoryBarrierWithGroupSync();", Assert.Single(sources).Value);
        Assert.NotEmpty(new D3D12VmCompiler(providers).Compile(vmRestored).Kernels);
        Assert.IsType<ExecutionOperation>(restored.MainGraph.Actions[0]).SelectedImplementation =
            selected with { Dispatch = selected.Dispatch! with { ThreadsX = 32 } };
        var invalid = restored.Compile(policy, providers);
        Assert.Throws<InvalidDataException>(() => new D3D12VmCompiler(providers).GenerateSources(invalid));
    }

    [Fact]
    public void SourceOnlyCpuArtifactAcceptsExplicitStaticCodeWithoutRuntimeCompilation()
    {
        var registry = new ExecutionBackendRegistry();
        registry.Register(new CpuVmBackend(Cpu, sourceOnly: true));
        var artifact = Assert.IsType<CpuVmCompiledArtifact>(
            registry.Compile(Copy(), new("test", "cpu-vm"), "cpu-vm", "cpu.default"));
        Assert.NotEmpty(artifact.Source);
        using var environment = new CpuVmExecutionEnvironment(compiled => new StaticCopy(compiled));
        using var executable = environment.CreateExecutable(artifact);
        var buffers = artifact.Program.Slots.Select(slot => new byte[checked((int)slot.Tensor.ByteLength)]).ToArray();
        var input = artifact.Program.Slots.ToList().FindIndex(slot => slot.Id == "input");
        var output = artifact.Program.Slots.ToList().FindIndex(slot => slot.Id == "output");
        new float[] { 1, 2, 3, 4 }.AsSpan().CopyTo(MemoryMarshal.Cast<byte, float>(buffers[input].AsSpan()));
        executable.Execute("forward", buffers);
        Assert.Equal(buffers[input], buffers[output]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task UnifiedHostPreservesStateIsolationCancellationAndStateTransfer(bool gpu)
    {
        IExecutionBackend backend = gpu
            ? new D3D12VmBackend([new GpuFloat32InstructionCollection()])
            : new CpuVmBackend(Cpu);
        var registry = new ExecutionBackendRegistry();
        registry.Register(backend);
        var artifact = registry.Compile(Stateful(), new("test", backend.Id), backend.Id,
            gpu ? "d3d12.default" : "cpu.default", new(EntryAliases: ["prefill.1"]));
        var nativeEnvironment = artifact.CreateEnvironment();
        var environment = new TrackingEnvironment(nativeEnvironment, trackAllocations: !gpu);
        var engine = await VmInferenceEngine.CreateAsync(artifact, "token", "output", InitializeToyWeights,
            new(4, 4, 1, 2, 8), environment);
        try
        {
            await using var first = engine.CreateSession();
            await using var second = engine.CreateSession();
            Assert.Equal(new float[] { 4, 5, 6, 7 }, await first.PrefillAsync(new int[] { 1 }));
            var results = await Task.WhenAll(first.ForwardAsync(2).AsTask(), second.ForwardAsync(2).AsTask());
            Assert.Equal(new float[] { 12, 14, 16, 18 }, results[0]);
            Assert.Equal(new float[] { 8, 9, 10, 11 }, results[1]);
            using var cancellation = new CancellationTokenSource();
            cancellation.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
                first.ForwardAsync(0, cancellation.Token).AsTask());
            using var state = new MemoryStream();
            await first.ExportStateAsync(state, "toy");
            await first.ResetAsync();
            state.Position = 0;
            await first.ImportStateAsync(state, "toy", 1024 * 1024);
            Assert.Equal(new float[] { 12, 15, 18, 21 }, await first.ForwardAsync(0));
            if (nativeEnvironment is D3D12VmExecutionEnvironment resident)
            {
                Assert.Equal(1UL, resident.ResourcePool.GlobalUploadCount);
            }
        }
        finally
        {
            await engine.DisposeAsync();
        }
        Assert.True(environment.Disposed);
        Assert.Equal(environment.Allocations, environment.Releases);
        if (nativeEnvironment is D3D12VmExecutionEnvironment d3d12)
        {
            Assert.Equal(0, d3d12.ResourcePool.AllocationCount);
            Assert.Equal(0, d3d12.ResourcePool.ExecutorCount);
        }
    }

    [Fact]
    public async Task StateTransfersBetweenCpuAndD3D12WithoutChangingTheHostContract()
    {
        var registry = new ExecutionBackendRegistry();
        registry.Register(new CpuVmBackend(Cpu));
        registry.Register(new D3D12VmBackend([new GpuFloat32InstructionCollection()]));
        var cpu = registry.Compile(Stateful(), new("test", "cpu-vm"), "cpu-vm", "cpu.default",
            new(EntryAliases: ["prefill.1"]));
        var gpu = registry.Compile(Stateful(), new("test", "d3d12-vm"), "d3d12-vm", "d3d12.default",
            new(EntryAliases: ["prefill.1"]));
        await using var cpuEngine = await VmInferenceEngine.CreateAsync(cpu, "token", "output",
            InitializeToyWeights, new(2, 2, 1, 1));
        await using var gpuEngine = await VmInferenceEngine.CreateAsync(gpu, "token", "output",
            InitializeToyWeights, new(2, 2, 1, 1));
        await using var cpuSession = cpuEngine.CreateSession();
        await using var gpuSession = gpuEngine.CreateSession();
        await cpuSession.PrefillAsync(new int[] { 1 });
        using var state = new MemoryStream();
        await cpuSession.ExportStateAsync(state, "cross-backend");
        state.Position = 0;
        await gpuSession.ImportStateAsync(state, "cross-backend", 1024 * 1024);
        Assert.Equal(await cpuSession.ForwardAsync(2), await gpuSession.ForwardAsync(2));
    }

    [Fact]
    public async Task UnifiedHostDisposesEnvironmentAndAllocationsOnWorkerCreationFailure()
    {
        var registry = new ExecutionBackendRegistry();
        registry.Register(new CpuVmBackend(Cpu));
        var artifact = registry.Compile(Stateful(), new("test", "cpu-vm"), "cpu-vm", "cpu.default",
            new(EntryAliases: ["prefill.1"]));
        var environment = new TrackingEnvironment(artifact.CreateEnvironment(), failAtCreation: 2);
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            VmInferenceEngine.CreateAsync(artifact, "token", "output", (_, _) => { },
                new(1, 1, 1, 1), environment).AsTask());
        Assert.True(environment.Disposed);
        Assert.Equal(environment.Allocations, environment.Releases);
    }

    [Fact]
    public void HardwareLaunchLimitsAreValidatedByTheBackendRatherThanPublicVmStructure()
    {
        VmProgram Program(VmTarget target) => new("launch", "test", target, [],
            [
                new VmDefinition("kernel", VmDefinitionKind.Kernel, [], [], new(2048)),
                new VmDefinition("main", VmDefinitionKind.Orchestration, [],
                    [new VmNode("dispatch", new VmDispatch("kernel", [], new(1)))]),
            ], [new VmEntry("forward", "main", [])], new VmState("test", 1, []));
        VmProgramValidator.Validate(Program(new("future.shader")));
        var gpu = Program(VmTarget.Direct3D12);
        Assert.Throws<InvalidDataException>(() =>
            new D3D12VmCompiler([new GpuFloat32InstructionCollection()]).GenerateSources(gpu));
        Assert.Throws<NotSupportedException>(() => new CpuVmCompiler(Cpu).GenerateSource(Program(VmTarget.Cpu)));
    }

    [Fact]
    public void BackendSynchronizationMustBeExplicitAndDoesNotLeakHlslIntoTheRecorder()
    {
        var generic = new SourceInstructionRecorder(new("future.shader"));
        var recording = new InstructionRecording("body", synchronization: InstructionSynchronization.GroupMemoryBarrier);
        Assert.Throws<NotSupportedException>(() => generic.Record(recording));
        var custom = new SourceInstructionRecorder(new("future.shader"), _ => "future_barrier();");
        custom.Record(recording);
        Assert.Contains("future_barrier();", custom.GetSource());
        Assert.DoesNotContain("GroupMemoryBarrierWithGroupSync", custom.GetSource());
        var hlsl = D3D12VmCompiler.CreateRecorder();
        hlsl.Record(recording);
        Assert.Contains("GroupMemoryBarrierWithGroupSync();", hlsl.GetSource());
    }

    private static LogicalGraphPackage Copy()
    {
        var graph = new LogicalGraph { Id = "copy" };
        var input = graph.Resource("input", new(ElementType.Float32, [4]), GraphIO.In);
        var output = graph.Resource("output", input.Tensor, GraphIO.Out);
        graph.Operation("copy", Operations.Copy).Bind("input", input, ResourceAccess.Read)
            .Bind("output", output, ResourceAccess.Write);
        return new(graph);
    }

    private static void InitializeToyWeights(VmSlot slot, IVmStorage storage)
    {
        var weights = Enumerable.Range(0, 16).Select(value => (float)value).ToArray();
        storage.Write(0, MemoryMarshal.AsBytes(weights.AsSpan()));
    }

    private static LogicalGraphPackage Stateful()
    {
        var graph = new LogicalGraph { Id = "stateful" };
        var token = graph.Resource("token", new(ElementType.Int32, [1]), GraphIO.In);
        var output = graph.Resource("output", new(ElementType.Float32, [4]), GraphIO.Out);
        var table = graph.Resource("table", new(ElementType.Float32, [4, 4]), scope: ResourceScope.Global,
            permission: ResourcePermission.ReadOnly, bindingKey: "table");
        var state = graph.Resource("state", output.Tensor, GraphIO.InOut, scope: ResourceScope.Session, isState: true);
        var gathered = graph.Resource("gathered", output.Tensor);
        var gather = graph.Operation("gather", PrimitiveOperations.GatherRow);
        gather.Bind("table", table, ResourceAccess.Read).Bind("index", token, ResourceAccess.Read)
            .Bind("output", gathered, ResourceAccess.Write);
        var add = graph.Operation("add", Operations.Add);
        add.Bind("left", gathered, ResourceAccess.Read).Bind("right", state, ResourceAccess.Read)
            .Bind("output", output, ResourceAccess.Write);
        var save = graph.Operation("save", Operations.Copy);
        save.Bind("input", output, ResourceAccess.Read).Bind("output", state, ResourceAccess.Write);
        gather.Then(add);
        add.Then(save);
        return new(graph);
    }

    private sealed class StaticCopy(CpuVmCompiledArtifact artifact) : ICpuVmCode
    {
        public string ProgramHash => artifact.ProgramHash;
        public void Invoke(string entry, CpuVmContext context)
        {
            var input = artifact.Program.Slots.ToList().FindIndex(slot => slot.Id == "input");
            var output = artifact.Program.Slots.ToList().FindIndex(slot => slot.Id == "output");
            context.Read(input, 0, 16).CopyTo(context.Write(output, 0, 16));
        }

    }

    private sealed class CooperativePass : IExecutionGraphPostprocessor
    {
        public string Name => "model-cooperative-matrix";
        public ExecutionGraphPackage Process(ExecutionGraphPackage package, ExecutionPassContext context)
        {
            var result = package.Snapshot();
            var operation = Assert.IsType<ExecutionOperation>(result.MainGraph!.Actions[0]);
            operation.SelectedImplementation = operation.SelectedImplementation! with
            {
                ImplementationId = GpuMatrixMultiplyExecution.Cooperative.Implementation.Value,
                Dispatch = new(64, 1, 1, 4, 1, 1),
            };
            return result;
        }
    }

    private sealed class FuturePolicy : IExecutionBackendPolicy
    {
        public string Id => "future-vm";
        public VmTarget Target => new("future.shader");
        public bool UsesDispatch => false;
        public ExecutionDispatch? SelectDispatch(ExecutionOperation operation,
            IReadOnlyDictionary<string, TensorDescriptor> tensors, GraphInstructionBinding? mapping) => null;
        public void ValidateDispatch(ExecutionDispatch? dispatch, string operation)
        {
            if (dispatch is not null)
            {
                throw new InvalidDataException("This test backend does not dispatch.");
            }
        }
    }

    private sealed class FutureBackend : IExecutionBackend
    {
        public FutureBackend() => Optimizers.Register(new ExecutionGraphOptimizer("future.default", [], Policy));
        public string Id => Policy.Id;
        public IExecutionBackendPolicy Policy { get; } = new FuturePolicy();
        public ExecutionGraphOptimizerRegistry Optimizers { get; } = new();
        public IVmCompiledArtifact Compile(ExecutionGraphPackage package, VmExecutionGraphEmitterOptions? options = null) =>
            new FutureArtifact(package.Compile(Policy, [], options));
    }

    private sealed record FutureArtifact(VmProgram Program) : IVmCompiledArtifact
    {
        public IVmExecutionEnvironment CreateEnvironment() => throw new NotSupportedException("Compile-only test backend.");
    }

    private sealed class TrackingEnvironment(
        IVmExecutionEnvironment inner, int failAtCreation = 0, bool trackAllocations = true) : IVmExecutionEnvironment
    {
        private int creations;
        public int Allocations;
        public int Releases;
        public bool Disposed { get; private set; }
        public IVmStorage Allocate(VmSlot slot)
        {
            var storage = inner.Allocate(slot);
            if (!trackAllocations)
            {
                return storage;
            }
            Interlocked.Increment(ref Allocations);
            return new TrackingStorage(storage, () => Interlocked.Increment(ref Releases));
        }
        public IVmExecutable CreateExecutable(IVmCompiledArtifact artifact) =>
            Interlocked.Increment(ref creations) == failAtCreation
                ? throw new InvalidOperationException("Test factory failure.") : inner.CreateExecutable(artifact);
        public void Dispose()
        {
            Assert.Equal(Allocations, Releases);
            inner.Dispose();
            Disposed = true;
        }
    }

    private sealed class TrackingStorage(IVmStorage inner, Action released) : IVmManagedStorage
    {
        public ulong ByteLength => inner.ByteLength;
        public byte[] Buffer => inner is IVmManagedStorage managed
            ? managed.Buffer : throw new NotSupportedException("Test storage requires a managed shadow.");
        public void Read(ulong offset, Span<byte> destination) => inner.Read(offset, destination);
        public void Write(ulong offset, ReadOnlySpan<byte> source) => inner.Write(offset, source);
        public void Dispose()
        {
            inner.Dispose();
            released();
        }
    }
}
