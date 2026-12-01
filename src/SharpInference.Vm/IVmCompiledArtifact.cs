namespace SharpInference.Vm;

/// <summary>A compiled program whose backend creates its resource and executable environment.</summary>
public interface IVmCompiledArtifact
{
    VmProgram Program { get; }
    IVmExecutionEnvironment CreateEnvironment();
}

/// <summary>Owns backend resources until all executables, leases, and allocations have been released.</summary>
public interface IVmExecutionEnvironment : IDisposable
{
    IVmStorage Allocate(VmSlot slot);
    IVmExecutable CreateExecutable(IVmCompiledArtifact artifact);
}
