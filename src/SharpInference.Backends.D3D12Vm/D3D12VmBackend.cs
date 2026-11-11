using SharpInference.Graphs.Execution;
using SharpInference.Instructions;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;

namespace SharpInference.Backends.D3D12Vm;

public sealed class D3D12VmBackend : IExecutionBackend
{
    private readonly IInstructionCollectionProvider[] providers;
    private readonly D3D12VmCompilerOptions? options;

    public D3D12VmBackend(IEnumerable<IInstructionCollectionProvider> providers, D3D12VmCompilerOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(providers);
        this.providers = providers.ToArray();
        this.options = options;
        Optimizers.Register(new ExecutionGraphOptimizer("d3d12.default", this.providers, Policy));
        Optimizers.Register(new ExecutionGraphOptimizer("d3d12.affine", this.providers, Policy,
            [new AffinePostprocessor(this.providers, Policy)]));
    }

    public string Id => Policy.Id;
    public IExecutionBackendPolicy Policy => D3D12ExecutionBackendPolicy.Instance;
    public ExecutionGraphOptimizerRegistry Optimizers { get; } = new();

    public IVmCompiledArtifact Compile(ExecutionGraphPackage package, VmExecutionGraphEmitterOptions? options = null) =>
        new D3D12VmCompiler(providers).Compile(package.Compile(Policy, providers, options), this.options);
}
