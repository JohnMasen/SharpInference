using SharpInference.Vm;
using Vortice.Direct3D12;

namespace SharpInference.Backends.D3D12Vm;

public sealed class D3D12VmExecutionEnvironment : IVmExecutionEnvironment
{
    private readonly ID3D12Device device;
    private readonly D3D12VmResourcePool pool;
    private readonly bool ownsDevice;
    private bool disposed;
    public D3D12VmResourcePool ResourcePool => pool;

    public D3D12VmExecutionEnvironment(int adapterIndex = 0)
    {
        (device, _) = D3D12VmDeviceFactory.Create(adapterIndex);
        ownsDevice = true;
        try
        {
            pool = new(device);
        }
        catch
        {
            device.Dispose();
            throw;
        }
    }

    public D3D12VmExecutionEnvironment(ID3D12Device device)
    {
        this.device = device ?? throw new ArgumentNullException(nameof(device));
        pool = new(device);
    }

    public IVmStorage Allocate(VmSlot slot)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return pool.Allocate(slot);
    }

    public IVmExecutable CreateExecutable(IVmCompiledArtifact artifact)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (artifact is not D3D12VmArtifact gpu)
        {
            throw new ArgumentException("The D3D12 environment requires a D3D12 artifact.", nameof(artifact));
        }
        return gpu.CreateExecutor(pool);
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }
        pool.Dispose();
        disposed = true;
        if (ownsDevice)
        {
            device.Dispose();
        }
    }
}
