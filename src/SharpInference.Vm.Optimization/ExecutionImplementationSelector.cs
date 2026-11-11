using SharpInference.Graphs;
using SharpInference.Graphs.Execution;
using SharpInference.Instructions;
using ComputationGraph = SharpInference.Graphs.Graph;

namespace SharpInference.Vm.Optimization;

/// <summary>Resolves graph operations to installed implementations before VM emission.</summary>
public sealed class ExecutionImplementationSelector(
    IEnumerable<IInstructionCollectionProvider> providers, IExecutionBackendPolicy policy)
{
    private readonly InstructionRegistry registry = new(providers);
    public IExecutionBackendPolicy Policy { get; } = policy ?? throw new ArgumentNullException(nameof(policy));

    public void Select(ExecutionGraphPackage package, string backend)
    {
        Resolve(package, backend, select: true);
    }

    public void Validate(ExecutionGraphPackage package, string backend)
    {
        Resolve(package, backend, select: false);
    }

    private void Resolve(ExecutionGraphPackage package, string backend, bool select)
    {
        ArgumentNullException.ThrowIfNull(package);
        ArgumentException.ThrowIfNullOrWhiteSpace(backend);
        if (!Policy.SupportsId(backend))
        {
            throw new InvalidDataException($"Backend '{backend}' does not match policy '{Policy.Id}'.");
        }
        var target = new ExecutionTarget(Policy.Target.Architecture);
        var index = package.ToDictionary(graph => graph.Id, graph => (ComputationGraph)graph, StringComparer.Ordinal);
        var mappings = registry.QueryGraphInstructionBindings().Where(binding => binding.Target == target)
            .ToDictionary(binding => binding.Operation);
        foreach (var graph in package)
        {
            foreach (var operation in graph.Actions.OfType<ExecutionOperation>())
            {
                var tensors = operation.Bindings.ToDictionary(binding => binding.SourceProperty, binding =>
                    GraphValidation.TryResolve(graph, binding.Target, index, out var resource)
                        ? resource.Tensor : throw new InvalidDataException($"Cannot resolve '{graph.Id}/{operation.Id}/{binding.SourceProperty}'."),
                    StringComparer.Ordinal);
                var access = operation.Bindings.ToDictionary(binding => binding.SourceProperty, binding => binding.Access,
                    StringComparer.Ordinal);
                bool Matches(InstructionSignature signature) =>
                    signature.Ports.Count == tensors.Count &&
                    operation.Attributes.Keys.ToHashSet(StringComparer.Ordinal).SetEquals(signature.Attributes) &&
                    signature.Ports.All(port => tensors.TryGetValue(port.Name, out var tensor) &&
                        tensor.ElementType == port.ElementType &&
                        (access[port.Name] == ResourceAccess.ReadWrite || access[port.Name] == port.Access));
                var parameters = operation.Bindings.Select(binding => (InstructionParameter)new InstructionTensorParameter(
                    binding.SourceProperty, tensors[binding.SourceProperty], binding.Access, binding.SourceProperty,
                    binding.SourceProperty, "0")).Concat(operation.Attributes.Select(pair =>
                        (InstructionParameter)new InstructionAttributeParameter(pair.Key, pair.Value))).ToArray();
                if (operation.SelectedImplementation is { } selected)
                {
                    if (selected.Target != target)
                    {
                        throw new InvalidDataException($"Implementation '{graph.Id}/{operation.Id}' targets '{selected.Target}', not '{target}'.");
                    }

                    var instruction = registry.Resolve(selected.CollectionId, selected.InstructionName, target);
                    var signature = instruction.Adapt(parameters, operation.Precision ??
                        new(selected.Precision.ArithmeticType, selected.Precision.AccumulatorType),
                        selected.ImplementationId is { } implementationId
                            ? new(target, new(implementationId)) : null);
                    if (signature.Precision != selected.Precision)
                    {
                        throw new InvalidDataException($"Implementation precision conflicts with '{graph.Id}/{operation.Id}'.");
                    }

                    if (!Matches(signature))
                    {
                        throw new InvalidDataException($"Implementation access or parameter contracts conflict with '{graph.Id}/{operation.Id}'.");
                    }

                    Policy.ValidateDispatch(selected.Dispatch, operation.Id);
                    continue;
                }
                if (!select)
                {
                    throw new InvalidDataException($"Action '{graph.Id}/{operation.Id}' has no selected implementation.");
                }

                mappings.TryGetValue(operation.Operation, out var mapping);
                var candidates = mapping is not null
                    ? [registry.Resolve(mapping.CollectionId, mapping.InstructionName, target)]
                    : operation.Operation.Version == 1
                        ? registry.QueryInstructionCollection().Where(collection => collection.Architecture == target)
                            .OrderBy(collection => collection.Tier).ThenBy(collection => collection.Id)
                            .SelectMany(collection => registry.QueryInstruction(collection.Id, operation.Operation.Name))
                            .Where(instruction => instruction.Target == target).ToArray()
                        : [];
                var errors = new List<string>();
                foreach (var instruction in candidates)
                {
                    var matching = instruction.Signatures.Where(Matches).ToArray();
                    if (matching.Length == 0)
                    {
                        continue;
                    }

                    try
                    {
                        var requirement = operation.Precision ?? new PrecisionRequirement(
                            matching[0].Precision.ArithmeticType, matching[0].Precision.AccumulatorType);
                        var signature = instruction.Adapt(parameters, requirement);
                        var dispatch = Policy.SelectDispatch(operation, tensors, mapping);
                        Policy.ValidateDispatch(dispatch, operation.Id);
                        operation.SelectedImplementation = new(
                            instruction.CollectionId, instruction.Name, target, signature.Precision, dispatch);
                        break;
                    }
                    catch (InstructionAdaptationException error)
                    {
                        errors.Add(error.Message);
                    }
                }
                if (operation.SelectedImplementation is null)
                {
                    throw new NotSupportedException(
                        $"Backend '{target}' cannot implement '{operation.Operation}' at '{graph.Id}/{operation.Id}'. " +
                        string.Join(Environment.NewLine, errors));
                }
            }
        }
        if (select)
        {
            package.SetTarget(backend);
        }
    }

}
