using SharpInference.Graphs.Execution;
using SharpInference.Graphs.Logical;
using SharpInference.Instructions;
using SharpInference.Vm.Optimization.GraphHelper;

namespace SharpInference.Vm.Optimization;

/// <summary>Reusable graph-pass orchestration configured and registered by a backend.</summary>
public sealed class ExecutionGraphOptimizer : IExecutionGraphOptimizer
{
    private readonly ExecutionGraphCompiler compiler;
    private readonly IExecutionBackendPolicy policy;
    private readonly Func<ExecutionGraphCompilationContext, bool>? compatible;

    public ExecutionGraphOptimizer(string id, IEnumerable<IInstructionCollectionProvider> providers,
        IExecutionBackendPolicy policy, IEnumerable<IExecutionGraphPostprocessor>? passes = null,
        Func<ExecutionGraphCompilationContext, bool>? compatible = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(id);
        Id = id;
        this.policy = policy ?? throw new ArgumentNullException(nameof(policy));
        this.compatible = compatible;
        compiler = new(providers, policy, passes);
    }

    public string Id { get; }
    public bool CanProcess(ExecutionGraphCompilationContext context) =>
        policy.SupportsId(context.Backend) && (compatible?.Invoke(context) ?? true);

    public ExecutionGraphPackage Optimize(LogicalGraphPackage package, ExecutionGraphCompilationContext context)
    {
        if (!CanProcess(context))
        {
            throw new NotSupportedException($"Optimizer '{Id}' cannot process this compilation context.");
        }
        return compiler.Compile(package, context);
    }
}
