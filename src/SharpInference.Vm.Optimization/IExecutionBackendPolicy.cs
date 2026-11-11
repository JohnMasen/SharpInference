using SharpInference.Graphs;
using SharpInference.Graphs.Execution;
using SharpInference.Instructions;

namespace SharpInference.Vm.Optimization;

/// <summary>Backend-owned implementation selection and execution-domain rules.</summary>
public interface IExecutionBackendPolicy
{
    string Id { get; }
    VmTarget Target { get; }
    bool UsesDispatch { get; }
    bool SupportsId(string id) => id == Id;
    ExecutionDispatch? SelectDispatch(ExecutionOperation operation,
        IReadOnlyDictionary<string, TensorDescriptor> tensors, GraphInstructionBinding? mapping);
    void ValidateDispatch(ExecutionDispatch? dispatch, string operation);
}
