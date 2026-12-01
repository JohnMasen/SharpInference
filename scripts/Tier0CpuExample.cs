#:project ..\src\SharpInference.Instructions.Tier0.CPU\SharpInference.Instructions.Tier0.CPU.csproj
#:project ..\src\SharpInference.Backends.CpuVm\SharpInference.Backends.CpuVm.csproj
#:project ..\src\SharpInference.Vm.Optimization\SharpInference.Vm.Optimization.csproj
#:property PublishAot=false

using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using SharpInference.Backends.CpuVm;
using SharpInference.Graphs;
using SharpInference.Graphs.Execution;
using SharpInference.Graphs.Logical;
using SharpInference.Instructions;
using SharpInference.Instructions.Cpu;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;
using SharpInference.Vm.Optimization.GraphHelper;

// Run from the repository root: dotnet run --file scripts\Tier0CpuExample.cs
var services = new ServiceCollection();
// Scanning this assembly installs all its T0 CPU sets, not just core.add.
services.AddInstructions(typeof(CpuFloat32InstructionCollection).Assembly);
using var container = services.BuildServiceProvider(
    new ServiceProviderOptions { ValidateOnBuild = true, ValidateScopes = true });
var catalog = container.GetRequiredService<IInstructionCatalog>();

Console.WriteLine("1. Registered collections");
foreach (var collection in catalog.QueryInstructionCollection())
{
    Console.WriteLine($"   {collection.Name}: tier={collection.Tier}, target={collection.Architecture}, id={collection.Id}");
}

var setId = TierZeroInstructionCollectionIds.Float32;
var row = catalog.Rows.Single(row => row.Architecture == ExecutionTarget.Cpu &&
    row.InstructionSet == setId && row.Instruction == "core.add");
Console.WriteLine($"2. Query: {row.Instruction}, category={row.Category}, domain={row.Domain}");
foreach (var parameter in catalog.Parameters.Where(parameter => parameter.Architecture == row.Architecture &&
    parameter.InstructionSet == row.InstructionSet && parameter.Instruction == row.Instruction))
{
    Console.WriteLine($"   signature={parameter.Signature}: {parameter.Name}, {parameter.Access}, " +
        $"storage={parameter.DataType}, internal={parameter.InternalPrecision}");
}

var add = catalog.Resolve(setId, "core.add", ExecutionTarget.Cpu);
var tensor = new TensorDescriptor(ElementType.Float32, [4]);
var precision = new PrecisionRequirement(ElementType.Float32, ElementType.Float32);
InstructionParameter[] parameters =
[
    new InstructionTensorParameter("left", tensor, ResourceAccess.Read, "left", "leftBytes", "0"),
    new InstructionTensorParameter("right", tensor, ResourceAccess.Read, "right", "rightBytes", "0"),
    new InstructionTensorParameter("output", tensor, ResourceAccess.Write, "output", "outputBytes", "0"),
];
var signature = add.Adapt(parameters, precision);
Console.WriteLine($"3. Adapt: arithmetic={signature.Precision.ArithmeticType}, accumulator={signature.Precision.AccumulatorType}");
var recorder = new SourceInstructionRecorder(ExecutionTarget.Cpu);
// Invoke validates and records C# source; it does not execute the addition.
add.Invoke(recorder, parameters, precision);
Console.WriteLine(recorder.GetSource());

// The VM compiler consumes the same catalog and supplies real buffer expressions.
Console.WriteLine("4. Compile and execute through the CPU VM");
IInstructionCollectionProvider[] providers = [catalog];
var graph = new LogicalGraph { Id = "tier0-cpu-add" };
var left = graph.Resource("left", tensor, GraphIO.In);
var right = graph.Resource("right", tensor, GraphIO.In);
var output = graph.Resource("output", tensor, GraphIO.Out);
var operation = graph.Operation("add", PrimitiveOperations.Add);
operation.Bind("left", left, ResourceAccess.Read)
    .Bind("right", right, ResourceAccess.Read)
    .Bind("output", output, ResourceAccess.Write);
operation.Precision = precision;

var backends = new ExecutionBackendRegistry();
backends.Register(new CpuVmBackend(providers));
var artifact = backends.Compile(new(graph), new("example", "cpu-vm"), "cpu-vm", "cpu.default");
var program = artifact.Program;
using var environment = artifact.CreateEnvironment();
using var executor = environment.CreateExecutable(artifact);

var buffersById = program.Slots.ToDictionary(slot => slot.Id,
    slot => new byte[checked((int)slot.Tensor.ByteLength)]);
float[] leftValues = [1, 2, 3, 4];
float[] rightValues = [10, 20, 30, 40];
leftValues.AsSpan().CopyTo(MemoryMarshal.Cast<byte, float>(buffersById["left"].AsSpan()));
rightValues.AsSpan().CopyTo(MemoryMarshal.Cast<byte, float>(buffersById["right"].AsSpan()));
executor.Execute("forward", program.Slots.Select(slot => buffersById[slot.Id]).ToArray());

var actual = MemoryMarshal.Cast<byte, float>(buffersById["output"].AsSpan()).ToArray();
float[] expected = [11, 22, 33, 44];
if (!actual.SequenceEqual(expected))
{
    throw new InvalidOperationException($"Unexpected core.add result: [{string.Join(", ", actual)}]");
}
Console.WriteLine($"   [{string.Join(", ", leftValues)}] + [{string.Join(", ", rightValues)}] = [{string.Join(", ", actual)}]");
Console.WriteLine("tier0-cpu-example-ok");
