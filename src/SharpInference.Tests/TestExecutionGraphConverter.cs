using SharpInference.Backends.CpuVm;
using SharpInference.Backends.D3D12Vm;
using SharpInference.Graphs.Execution;
using SharpInference.Graphs.Logical;
using SharpInference.Instructions;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;
using SharpInference.Vm.Optimization.GraphHelper;

namespace SharpInference.Tests;

internal sealed class TestExecutionGraphConverter(IEnumerable<IInstructionCollectionProvider> providers) : IExecutionGraphConverter
{
    public ExecutionGraphPackage Convert(LogicalGraphPackage package, ExecutionGraphCompilationContext context) =>
        new DefaultExecutionGraphConverter(providers, TestBackendPolicies.For(context.Backend)).Convert(package, context);
}

internal static class TestBackendPolicies
{
    public static IExecutionBackendPolicy For(string backend) => backend switch
    {
        "cpu-vm" or "cpu" or "cpu.managed" => CpuExecutionBackendPolicy.Instance,
        "d3d12-vm" or "d3d12" or "direct3d12" => D3D12ExecutionBackendPolicy.Instance,
        _ => throw new NotSupportedException($"Test backend '{backend}' is not configured."),
    };

    public static IExecutionBackendPolicy For(VmTarget target) => For(target.Architecture);

    public static VmProgram Compile(this ExecutionGraphPackage package, VmTarget target,
        IEnumerable<IInstructionCollectionProvider> providers, VmExecutionGraphEmitterOptions? options = null) =>
        package.Compile(For(target), providers, options);
}
