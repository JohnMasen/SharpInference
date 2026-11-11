#:project ..\src\SharpInference.Models.Rwkv\SharpInference.Models.Rwkv.csproj
#:project ..\src\SharpInference.Backends.CpuVm\SharpInference.Backends.CpuVm.csproj
#:project ..\src\SharpInference.Backends.D3D12Vm\SharpInference.Backends.D3D12Vm.csproj
#:project ..\src\SharpInference.Instructions.Tier0.CPU\SharpInference.Instructions.Tier0.CPU.csproj
#:project ..\src\SharpInference.Instructions.Tier0.DirectX\SharpInference.Instructions.Tier0.DirectX.csproj
#:property TargetFramework=net10.0-windows10.0.19041.0
#:property PublishAot=false

using System.Globalization;
using SharpInference;
using SharpInference.Architectures.Rwkv6;
using SharpInference.Architectures.Rwkv7;
using SharpInference.Backends.CpuVm;
using SharpInference.Backends.D3D12Vm;
using SharpInference.Gguf;
using SharpInference.Instructions.Cpu;
using SharpInference.Instructions.D3D12;
using SharpInference.ModelLoading;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;
using SharpInference.Vm.Optimization.GraphHelper;

if (args.Length is < 4 or > 5)
{
    throw new ArgumentException(
        "Usage: RwkvGgufExample.cs <model.gguf> <generatorId> <backendId> <optimizerId> [comma-separated-token-ids]");
}

var path = Path.GetFullPath(args[0]);
if (!File.Exists(path))
{
    throw new FileNotFoundException("The example requires one GGUF file.", path);
}
var context = ModelLoadingContextReader.Read(path);
var generators = new LogicalGraphGeneratorRegistry();
generators.Register(new Rwkv6LogicalGraphGenerator());
generators.Register(new Rwkv7LogicalGraphGenerator());
var generator = generators.GetRequired(args[1]);
if (!generator.CanProcess(context))
{
    throw new InvalidDataException($"Generator '{generator.Id}' cannot process '{path}'.");
}

var backends = new ExecutionBackendRegistry();
backends.Register(new CpuVmBackend([new CpuFloat32InstructionCollection(), new CpuFloat16InstructionCollection()]));
backends.Register(new D3D12VmBackend([new GpuFloat32InstructionCollection(), new GpuFloat16InstructionCollection()]));
var backendId = args[2];
var optimizerId = args[3];
var logical = generator.Build(context);
var artifact = backends.Compile(logical, new ExecutionGraphCompilationContext(generator.Id, backendId),
    backendId, optimizerId, new(EntryAliases: ["prefill.1"]));

using var weights = GgufModelTensorCatalog.Open(path);
await using var engine = await VmInferenceEngine.CreateAsync(artifact, "token", "logits",
    (slot, storage) => VmModelBindings.InitializeGlobal(weights, slot, storage), new(4, 4, 1, 1, 128));
await using var session = engine.CreateSession();
var tokens = args.Length == 5
    ? args[4].Split(',').Select(value => int.Parse(value, CultureInfo.InvariantCulture)).ToArray()
    : new[] { 34, 105, 110 };
var logits = await session.PrefillAsync(tokens);
if (logits.Any(value => !float.IsFinite(value)) || logits.All(value => value == 0))
{
    throw new InvalidDataException("Inference did not produce finite, nonzero logits.");
}

using var state = new MemoryStream();
await session.ExportStateAsync(state, path);
await using var restored = engine.CreateSession();
state.Position = 0;
await restored.ImportStateAsync(state, path, 64UL * 1024 * 1024);
var continued = await session.ForwardAsync(tokens[^1]);
var replayed = await restored.ForwardAsync(tokens[^1]);
if (!continued.SequenceEqual(replayed))
{
    throw new InvalidDataException("State transfer did not reproduce the continuation logits.");
}

Console.WriteLine($"generator={generator.Id}, backend={backendId}, optimizer={optimizerId}, vocabulary={logits.Length}");
Console.WriteLine("top-logits=" + string.Join(", ", logits.Select((value, index) => (value, index))
    .OrderByDescending(item => item.value).Take(5)
    .Select(item => $"{item.index}:{item.value.ToString("G9", CultureInfo.InvariantCulture)}")));
Console.WriteLine("rwkv-gguf-example-ok; independent-session-state-replay-ok");
