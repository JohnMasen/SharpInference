using SharpInference.Graphs;
using SharpInference.Graphs.Execution;
using SharpInference.Instructions;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;

namespace SharpInference.Backends.D3D12Vm;

public sealed class D3D12ExecutionBackendPolicy : IExecutionBackendPolicy
{
    public static D3D12ExecutionBackendPolicy Instance { get; } = new();
    public string Id => "d3d12-vm";
    public VmTarget Target => VmTarget.Direct3D12;
    public bool UsesDispatch => true;
    public bool SupportsId(string id) => id is "d3d12-vm" or "d3d12" or "direct3d12";

    public ExecutionDispatch SelectDispatch(ExecutionOperation operation,
        IReadOnlyDictionary<string, TensorDescriptor> tensors, GraphInstructionBinding? mapping)
    {
        if (mapping?.Dispatch is { } dispatch)
        {
            return dispatch(new(tensors, operation.Attributes));
        }
        var outputs = tensors.Where(pair => operation.Bindings.Any(binding =>
            binding.SourceProperty == pair.Key && binding.Access != ResourceAccess.Read))
            .Select(pair => pair.Value).ToArray();
        if (outputs.Length == 0)
        {
            throw new InvalidDataException($"D3D12 operation '{operation.Id}' requires an explicit dispatch.");
        }
        var count = outputs.Max(tensor => tensor.Dimensions.Aggregate(1UL,
            (size, dimension) => checked(size * (ulong)dimension)));
        return new(64, 1, 1, checked((uint)((count + 63) / 64)), 1, 1);
    }

    public void ValidateDispatch(ExecutionDispatch? dispatch, string operation)
    {
        if (dispatch is null || dispatch.ThreadsX is 0 or > 1024 || dispatch.ThreadsY is 0 or > 1024 ||
            dispatch.ThreadsZ is 0 or > 64 || (ulong)dispatch.ThreadsX * dispatch.ThreadsY * dispatch.ThreadsZ > 1024 ||
            dispatch.GroupsX is 0 or > 65535 || dispatch.GroupsY is 0 or > 65535 || dispatch.GroupsZ is 0 or > 65535)
        {
            throw new InvalidDataException($"Invalid D3D12 dispatch for '{operation}'.");
        }
    }
}
