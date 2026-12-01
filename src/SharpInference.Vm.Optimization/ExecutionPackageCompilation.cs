using SharpInference.Graphs;
using SharpInference.Graphs.Execution;
using SharpInference.Graphs.Core;
using SharpInference.Instructions;

namespace SharpInference.Vm.Optimization;

public static class ExecutionPackageCompilation
{
    internal static ExecutionStorage DefaultStorage(Resource resource) => new(resource.Scope == ResourceScope.Global
        ? ResourceStorageKind.SharedBinding
        : resource.Scope == ResourceScope.Session || resource.GraphIO != GraphIO.Internal || resource.BindingKey is not null
            ? ResourceStorageKind.ExternalArgument : ResourceStorageKind.LocalBuffer);

    internal static void Prepare(
        ExecutionGraphPackage source, string backend, ExecutionImplementationSelector selector)
    {
        var diagnostics = source.Validate();
        GraphValidation.ThrowIfErrors(diagnostics);
        if (source.GetTarget() is { } requested && !selector.Policy.SupportsId(requested))
        {
            throw new InvalidDataException($"Package target '{requested}' does not match '{backend}'.");
        }

        var analyses = source.Analyze();
        foreach (var graph in source)
        {
            var analysis = analyses[graph.Id];
            GraphValidation.ThrowIfErrors(analysis.Diagnostics);
            graph.GraphFlow.Clear();
            graph.GraphFlow.AddRange(analysis.Dependencies);
            foreach (var resource in graph.Resources)
            {
                graph.Storage.TryAdd(resource.Id, DefaultStorage(resource));
            }
        }
        selector.Select(source, backend);
        GraphValidation.ThrowIfErrors(ExecutionPlanValidation.ValidatePlan(source));
    }

    public static VmProgram Compile(
        this ExecutionGraphPackage package, IExecutionBackendPolicy policy,
        IEnumerable<IInstructionCollectionProvider> providers, VmExecutionGraphEmitterOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(package);
        ArgumentNullException.ThrowIfNull(providers);
        var collections = providers.ToArray();
        var source = package.Snapshot();
        ArgumentNullException.ThrowIfNull(policy);
        Prepare(source, policy.Id, new(collections, policy));
        return new VmExecutionGraphEmitter(policy, collections).Emit(source, options);
    }
}
