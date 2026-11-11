using SharpInference.Graphs;
using SharpInference.Graphs.Execution;
using SharpInference.Instructions;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;

namespace SharpInference.Backends.CpuVm;

public sealed class CpuExecutionBackendPolicy : IExecutionBackendPolicy
{
    public static CpuExecutionBackendPolicy Instance { get; } = new();
    public string Id => "cpu-vm";
    public VmTarget Target => VmTarget.Cpu;
    public bool UsesDispatch => false;
    public bool SupportsId(string id) => id is "cpu-vm" or "cpu" or "cpu.managed";

    public ExecutionDispatch? SelectDispatch(ExecutionOperation operation,
        IReadOnlyDictionary<string, TensorDescriptor> tensors, GraphInstructionBinding? mapping) => null;

    public void ValidateDispatch(ExecutionDispatch? dispatch, string operation)
    {
        if (dispatch is not null)
        {
            throw new InvalidDataException($"CPU operation '{operation}' cannot have a dispatch.");
        }
    }
}
