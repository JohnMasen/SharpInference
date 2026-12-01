using SharpInference.Graphs.Execution;
using SharpInference.Graphs.Logical;
using SharpInference.Vm.Optimization.GraphHelper;

namespace SharpInference.Vm.Optimization;

public interface IExecutionGraphOptimizer
{
    string Id { get; }
    bool CanProcess(ExecutionGraphCompilationContext context);
    ExecutionGraphPackage Optimize(LogicalGraphPackage package, ExecutionGraphCompilationContext context);
}

public interface IExecutionBackend
{
    string Id { get; }
    IExecutionBackendPolicy Policy { get; }
    ExecutionGraphOptimizerRegistry Optimizers { get; }
    IVmCompiledArtifact Compile(ExecutionGraphPackage package, VmExecutionGraphEmitterOptions? options = null);
}

/// <summary>Explicit optimizer registrations; listing candidates never selects one.</summary>
public sealed class ExecutionGraphOptimizerRegistry
{
    private readonly Dictionary<string, IExecutionGraphOptimizer> optimizers = new(StringComparer.Ordinal);

    public void Register(IExecutionGraphOptimizer optimizer)
    {
        ArgumentNullException.ThrowIfNull(optimizer);
        ArgumentException.ThrowIfNullOrWhiteSpace(optimizer.Id);
        if (!optimizers.TryAdd(optimizer.Id, optimizer))
        {
            throw new ArgumentException($"Optimizer '{optimizer.Id}' is already registered.", nameof(optimizer));
        }
    }

    public IExecutionGraphOptimizer Get(string id) => optimizers.TryGetValue(id, out var optimizer)
        ? optimizer : throw new KeyNotFoundException($"Optimizer '{id}' is not registered.");

    public IReadOnlyList<string> GetRegisteredIds() => Array.AsReadOnly(optimizers.Keys.ToArray());

    public IReadOnlyList<IExecutionGraphOptimizer> FindCandidates(ExecutionGraphCompilationContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        return Array.AsReadOnly(optimizers.Values.Where(optimizer => optimizer.CanProcess(context)).ToArray());
    }
}

/// <summary>Caller-populated backend registrations with explicit backend and optimizer selection.</summary>
public sealed class ExecutionBackendRegistry
{
    private readonly Dictionary<string, IExecutionBackend> backends = new(StringComparer.Ordinal);

    public void Register(IExecutionBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentException.ThrowIfNullOrWhiteSpace(backend.Id);
        if (backend.Id != backend.Policy.Id)
        {
            throw new ArgumentException("Backend and policy identities must match.", nameof(backend));
        }
        if (!backends.TryAdd(backend.Id, backend))
        {
            throw new ArgumentException($"Backend '{backend.Id}' is already registered.", nameof(backend));
        }
    }

    public IExecutionBackend Get(string id) => backends.TryGetValue(id, out var backend)
        ? backend : throw new KeyNotFoundException($"Backend '{id}' is not registered.");

    public IReadOnlyList<string> GetRegisteredIds() => Array.AsReadOnly(backends.Keys.ToArray());

    public IVmCompiledArtifact Compile(LogicalGraphPackage package, ExecutionGraphCompilationContext context,
        string backendId, string optimizerId, VmExecutionGraphEmitterOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(package);
        ArgumentNullException.ThrowIfNull(context);
        var backend = Get(backendId);
        if (!backend.Policy.SupportsId(context.Backend))
        {
            throw new InvalidOperationException($"Context backend '{context.Backend}' does not match '{backendId}'.");
        }
        var optimizer = backend.Optimizers.Get(optimizerId);
        if (!optimizer.CanProcess(context))
        {
            throw new NotSupportedException($"Optimizer '{optimizerId}' cannot process this compilation context.");
        }
        var execution = optimizer.Optimize(package, context)
            ?? throw new InvalidOperationException($"Optimizer '{optimizerId}' returned null.");
        var artifact = backend.Compile(execution, options)
            ?? throw new InvalidOperationException($"Backend '{backendId}' returned null.");
        if (artifact.Program.Target != backend.Policy.Target)
        {
            throw new InvalidDataException($"Backend '{backendId}' produced a program for another target.");
        }
        return artifact;
    }
}
