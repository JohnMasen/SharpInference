using SharpInference.Graphs.Execution;
using SharpInference.Instructions;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;

namespace SharpInference.Backends.CpuVm;

public sealed class CpuVmBackend : IExecutionBackend
{
    private readonly IInstructionCollectionProvider[] providers;
    private readonly CpuVmCompilerOptions? options;
    private readonly bool sourceOnly;

    public CpuVmBackend(IEnumerable<IInstructionCollectionProvider> providers,
        bool sourceOnly = false, CpuVmCompilerOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(providers);
        this.providers = providers.ToArray();
        this.sourceOnly = sourceOnly;
        this.options = options;
        Optimizers.Register(new ExecutionGraphOptimizer("cpu.default", this.providers, Policy));
        Optimizers.Register(new ExecutionGraphOptimizer("cpu.affine", this.providers, Policy,
            [new AffinePostprocessor(this.providers, Policy)]));
    }

    public string Id => Policy.Id;
    public IExecutionBackendPolicy Policy => CpuExecutionBackendPolicy.Instance;
    public ExecutionGraphOptimizerRegistry Optimizers { get; } = new();

    public IVmCompiledArtifact Compile(ExecutionGraphPackage package, VmExecutionGraphEmitterOptions? options = null)
    {
        var program = package.Compile(Policy, providers, options);
        var compiler = new CpuVmCompiler(providers);
        return sourceOnly ? compiler.GenerateSource(program, this.options) : compiler.Compile(program, this.options);
    }
}
