using SharpInference.Vm;

namespace SharpInference.Backends.CpuVm;

public sealed class CpuVmExecutionEnvironment(
    Func<CpuVmCompiledArtifact, ICpuVmCode>? staticCode = null) : IVmExecutionEnvironment
{
    private bool disposed;

    public IVmStorage Allocate(VmSlot slot)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return new VmMemoryStorage(checked((int)slot.Tensor.ByteLength));
    }

    public IVmExecutable CreateExecutable(IVmCompiledArtifact artifact)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (artifact is not CpuVmCompiledArtifact cpu)
        {
            throw new ArgumentException("The CPU environment requires a CPU artifact.", nameof(artifact));
        }
        return staticCode is null ? cpu.CreateExecutor() : cpu.CreateExecutor(staticCode(cpu));
    }

    public void Dispose() => disposed = true;
}
