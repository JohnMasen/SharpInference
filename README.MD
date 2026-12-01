# SharpInference

English | [简体中文](./README_CN.MD)

SharpInference is an experimental .NET inference compiler with CPU and
Direct3D 12 VM backends. The repository is under active development.

## Current architecture

```text
model tensor catalog + model graph provider
  -> LogicalGraphPackage
  -> ExecutionGraphPackage
  -> VmExecutionGraphEmitter
  -> VmProgram
  -> CpuVmCompiler / D3D12VmCompiler
  -> CPU assembly / GPU DXIL
```

The computation source model has three layers: `Graph` defines resources,
operations/calls, named bindings, and explicit `GraphFlow`; `LogicalGraph` adds
compilation intent; `ExecutionGraph` adds selected implementations, storage, and
source origins. Structure/algorithm projections use the unchanged
`SharpInference.Graphs.Core` library.

- Experiments may explicitly insert `XmlExecutionPackagePostprocessor` to
  replace a converted program with a validated, prewritten execution-graph XML.

Previous graph and runtime execution paths have been removed. There is no
compatibility execution path or silent fallback.

## Model loading and logical graph generators

`SharpInference.ModelLoading` builds a `ModelLoadingContext` from a file or directory.
`SourcePath` is the absolute input path; `Files` contains relative names and per-file
GGUF metadata. Directory enumeration is non-recursive, and a single-file input does
not include sibling models. GGUF detection uses the file magic; invalid `.gguf`
files report errors.

An optional `model.json` in the source directory (the parent directory for a file)
provides preferences:

```json
{
  "graphGeneratorId": "rwkv7.portable",
  "backendId": "cpu-vm"
}
```

Both fields are optional non-blank strings. Invalid JSON, duplicate/unknown fields,
and invalid values fail explicitly. The loader exposes `context.Preferences`; it
never resolves plugins, applies preferences, or selects a fallback.

Register `Rwkv6LogicalGraphGenerator`, `Rwkv7LogicalGraphGenerator`, and/or
`Phi4LogicalGraphGenerator` explicitly with `LogicalGraphGeneratorRegistry`.
`GetRegisteredIds()` lists all generators for UI selection, `FindCandidates(context)`
lists compatible IDs, and `GetRequired(id)` resolves the caller's choice. IDs are
ordinal and duplicates are rejected. The caller decides whether to use preferences,
a UI selection, or a hardcoded ID, verifies `CanProcess(context)`, then calls
`Build(context)`. Backend preferences belong to subsequent optimization/compilation.
See the [Chinese README example](README_CN.MD#模型加载与逻辑图生成器) for the complete flow.

Candidate checks use architecture metadata followed by required tensor names,
per-layer completeness, and dimension relationships, without mapping weights.
RWKV adapters currently accept `rwkv6`/`rwkv7` (also `rwkv-6`/`rwkv-7`), require
UInt32 `rwkv6.block_count`/`rwkv7.block_count`, and use existing portable-graph names
(`emb.weight`, `blocks.{layer}.*`) and native GGUF dimension order. They do not
translate arbitrary exporter naming conventions. RWKV model loading now uses GGUF;
the legacy GGML model reader and one-off conversion tool have been removed.

`phi4.multimodal.text` recognizes the existing four fixed-name Phi-4 GGUF components
and `tokenizer.json`, validates decoder/adapter layers, and builds the package's
text graph, not the complete vision/audio pipeline. Dimensions follow metadata and
tensor relationships within existing text-graph constraints; the original full
package reader keeps its existing test-package restrictions. Description-only
catalogs cannot supply weight values; use `GgufModelTensorCatalog` for mapped FP16/FP32
weight binding, or the existing Phi-4 package reader for its component-specific bindings.
See [GGUF model reading](src/SharpInference.Gguf/README.md#model-structure-and-weight-access).

`GgufModelTensorCatalog.Open(path)` (or `Open(structure)`) owns a read-only mapping
and exposes `IModelTensorCatalog` without copying weights. Names, FP16/FP32 dtype,
and native dimension order are preserved; unsupported storage fails explicitly.
Keep the catalog alive through weight upload/execution. A catalog constructed from
an existing `GgufModelFile` borrows that file and never disposes it.

## Named construction, validation, and XML

`SharpInference.Graphs` provides editable computation definitions. Construction
registers declarations; explicit validation reports problems without changing the
source. The package is the collection itself, with an explicitly selected main graph:

```csharp
using SharpInference.Graphs;
using SharpInference.Graphs.Logical;

var vector = new TensorDescriptor(ElementType.Float32, [4]);
var logical = InferenceGraphBuilder.Builder<LogicalGraph>("relu", graph =>
{
    var input = graph.Resource("input", vector, GraphIO.In);
    var output = graph.Resource("output", vector, GraphIO.Out);
    // output = ReLU(input)
    var relu = graph.Operation("relu", Operations.ReLU);
    relu.Bind("input", input, ResourceAccess.Read);
    relu.Bind("output", output, ResourceAccess.Write);
});
var package = new LogicalGraphPackage(logical);
var diagnostics = package.Validate();
var analyses = package.Analyze(); // Graph ID -> GraphAnalysis; does not add edges.
var analysis = package.Analyze(logical);
LogicalGraphPackage snapshot = package.Snapshot();
var xml = LogicalGraphPackageXml.Serialize(package);
var restored = LogicalGraphPackageXml.Deserialize(xml);
```

Names use ordinal comparison. Objects and string IDs are both accepted by binding
helpers. Calls explicitly bind the callee interface; definitions can be reused.
`first.Then(second)` records a completion-to-start constraint, not an insertion-order
schedule. Conversion/compilation captures a snapshot, validates the entire package,
and analyzes value dependencies. `CompileBoundary` is logical author intent; it is
not retained as an execution field or an enforced inlining restriction.

`Graph.Validate()` is public and virtual; each stage overrides its own checks.
Stage-package `Validate()` includes read-only value/dependency validation, while
`ValidateStructure()` checks declarations, references, and structure without requiring
a complete value plan. Explicit graph operations and optimizers can therefore work
on unfinished sources. Stage packages support `new(main, helpers)` and preserve their
concrete type through `Snapshot()`. `Analyze()` returns an
`IReadOnlyDictionary<string, GraphAnalysis>` for all definitions; `Analyze(graph)`
returns one result. Neither analysis nor validation inserts dependency edges.

Resources declare `GraphIO`, `Scope` (`Call`, `Session`, `Global`), optional `Usage`,
independent `IsState`, permission, and optional `BindingKey`. Resources and actions
have extensible string `Category` values.

The **version 1** XML shape is retained, with
`stage="business|logical|execution"`. Use `GraphPackageXml.Serialize` /
`Deserialize<Graph>` for the common business format only, and
`LogicalGraphPackageXml.Serialize/Deserialize` or
`ExecutionGraphPackageXml.Serialize/Deserialize` for the corresponding stage.
Tensor shapes use `Tensor/Dimension`,
metadata uses `Metadata/Entry`, and actions own `Binding` entries. Explicit
ordering uses `GraphFlow/Then`. Execution packages additionally use a `Target`
child, resource `Storage`, and action `Implementation`/`Dispatch`/`Sources`.
Earlier graph XML and candidate draft XML are incompatible. XML stores declarations,
not tensor contents; parsing is separate from package validation. DTD/external
entity restrictions and document limits remain. See the
[GraphView tool](tools/GraphView/README.md) for viewer-specific capabilities.

## Optional execution-graph postprocessors

Backends are explicit plugins: populate `ExecutionBackendRegistry` with
`CpuVmBackend`, `D3D12VmBackend`, or third-party implementations. Each backend owns
its optimizer registry and compiler. Call `Compile(logical, context, backendId,
optimizerId)` with both caller-selected IDs; candidate discovery never selects a
default. Built-in optimizer IDs are `cpu.default`, `cpu.affine`,
`d3d12.default`, and `d3d12.affine`. Duplicate, unknown, and incompatible choices
fail explicitly. Model-specific optimizers can be registered alongside these.

Postprocessors are model-independent and explicitly enabled; the default
converter and emitter remain unoptimized. Each pass returns an execution graph
program using the existing nodes, edges, and graph calls:

```csharp
using SharpInference.Instructions.Cpu;
using SharpInference.Instructions;
using SharpInference.Vm;
using SharpInference.Vm.Optimization;
using SharpInference.Vm.Optimization.GraphHelper;
using SharpInference.Backends.CpuVm;

IInstructionCollectionProvider[] providers = [new CpuFloat32InstructionCollection()];
var context = new ExecutionGraphCompilationContext("example", "cpu-vm");
var backend = new CpuVmBackend(providers);
backend.Optimizers.Register(new ExecutionGraphOptimizer("example.pipeline", providers, backend.Policy,
[
    new DependencyReductionPostprocessor(),
    new TemporaryResourceReusePostprocessor(),
    new OperationTemplateSharingPostprocessor(),
]));
var backends = new ExecutionBackendRegistry();
backends.Register(backend);
var artifact = backends.Compile(package, context, "cpu-vm", "example.pipeline");
var program = artifact.Program;
```

The reusable converter and compiler require providers and an explicit
`IExecutionBackendPolicy`. Backend IDs, dispatch rules, device launch limits,
and concrete compilation belong to backend implementations, not common graph,
instruction, or VM control code. Conversion and direct execution-package
`Compile` select/prepare implementations and precision; `VmExecutionGraphEmitter`
consumes an already prepared execution package and does not select implementations.
The low-level compiler constructor is `(providers, policy, postprocessors: null, converter: null)`;
custom conversion uses `new ExecutionGraphCompiler(providers, policy, converter: customConverter)`.
Direct execution-package compilation uses `execution.Compile(policy, providers)`.
After conversion and every postprocessor, preparation recomputes dependencies,
fills missing storage, and selects/validates implementations. The emitter performs
read-only implementation-contract validation; it never selects implementations.
For standalone execution-package postprocessing, use
`new ExecutionPassContext(context, index, processor.Name)`; its logical `Source`
is nullable, so no synthetic logical graph is needed.

Both backend artifacts implement `IVmCompiledArtifact`. The backend-created
`IVmExecutionEnvironment` supplies compatible executables and storage, including
the resident shared D3D12 resource pool. `VmInferenceEngine.CreateAsync(artifact, ...)`
owns that environment and disposes it after workers, sessions, leases, and storage.
Inference requires `forward` and `prefill.1`; compile a single-token program with
`new VmExecutionGraphEmitterOptions(EntryAliases: ["prefill.1"])`, or supply
separately compiled prefill and inference artifacts. CPU `sourceOnly: true` and
an explicit `CpuVmExecutionEnvironment(artifact => staticCode)` retain static-code
publication without runtime compilation. VM target identities and instruction
configuration XML are extensible strings; recompile artifacts using the old enum
target XML format. See [architecture boundaries](docs/instruction-architecture.md)
and the executable [CPU example](scripts/Tier0CpuExample.cs).

The [RWKV GGUF example](scripts/RwkvGgufExample.cs) runs the complete path:
metadata/weight-name validation, caller-selected graph generator, backend and
optimizer, mapped GGUF weight binding, resident inference, and independent-session
state replay. All three plugin IDs are explicit arguments; loading preferences
do not override them. For the converted tiny fixtures:

```powershell
dotnet run --file scripts\RwkvGgufExample.cs -- D:\RWKVModels\tiny-rwkv-7v0-834K-FP16.gguf rwkv7.portable cpu-vm cpu.default
dotnet run --file scripts\RwkvGgufExample.cs -- D:\RWKVModels\tiny-rwkv-7v0-834K-FP16.gguf rwkv7.portable d3d12-vm d3d12.default
```

An optional fifth argument supplies comma-separated token IDs; the default is
`34,105,110`. This is a token/logits and state-lifecycle example, not a tokenizer
or text-generation UI. Phi-4 real-weight integration remains deferred.

The execution project owns read-only
`ExecutionPlanValidation.ValidatePlan(package)` diagnostics and
`ExecutionPlanValidation.StorageSlot(graph, id)` alias resolution. It also owns
`ExecutionGraphRewriter` for explicit replace/fuse/extract/inline operations;
external optimizers decide when and why to apply them. These APIs neither select
instructions nor depend on VM compilation. Execution packages expose instance
`SetTarget` / `GetTarget` methods and the `BackendMetadataKey` constant; the former
`ExecutionPackage` helper is removed.

- Dependency reduction preserves dependency reachability, including parallel
  edges, without changing resource bindings.
- Temporary reuse requires identical tensor descriptors and dependency-proven
  disjoint lifetimes, not merely nonoverlapping positions in one topological
  order. Only unbound parent-owned temporaries initialized by known complete
  version-one primitive output contracts are eligible. Calls, externally bound
  resources, unknown/partial writes, and same-operation aliases are excluded.
- Template sharing replaces repeated operation contracts with calls to shared
  single-operation atomic graphs. Every invocation still executes. Signatures
  include version, attributes, precision, ordered ports, access, and tensor
  descriptors. Instance-scoped and alias-bearing bindings are excluded.

The passes are independent and can be omitted individually. Run temporary reuse
before template sharing so it can inspect primitive initialization. Sharing
benefits depend on the backend; CPU and D3D12 need separate measurements.
No VM, backend compiler, instruction contract, or logical graph is changed.
In the tiny RWKV-6/7 measurements, template sharing substantially reduced GPU
preparation cost, while temporary reuse reduced slots but regressed CPU
steady-state execution. Do not treat enabling all passes as a universal speedup.

### Postprocessor benefit ratings

The abbreviations below identify the concrete postprocessors:

| Abbreviation | Postprocessor | Purpose |
|---|---|---|
| D | `DependencyReductionPostprocessor` | Dependency reduction |
| T | `TemporaryResourceReusePostprocessor` | Temporary resource reuse |
| S | `OperationTemplateSharingPostprocessor` | Operation template sharing |

Each dimension uses a qualitative 1-5 benefit score; higher is better:
1 = no clear benefit or a regression, 2 = slight or inconsistent benefit,
3 = moderate benefit, 4 = clear benefit, and 5 = substantial benefit.

- Inference-time reduction includes per-invocation validation, execution
  wrappers, and computation with a prepared execution context.
- Preparation-time reduction considers pass overhead, emission, compilation,
  and executor creation rather than compilation alone.
- Inference-memory reduction concerns tensor and temporary buffers, not
  compilation caches or generated code.

| Backend | Postprocessor | Inference-time reduction | Preparation-time reduction | Inference-memory reduction |
|---|---|---:|---:|---:|
| CPU | D | 1 | 1 | 1 |
| CPU | T | 1 | 2 | 4 |
| CPU | S | 4 | 2 | 1 |
| D3D12 | D | 1 | 1 | 1 |
| D3D12 | T | 2 | 2 | 4 |
| D3D12 | S | 1 | 5 | 1 |

These ratings describe the current implementations enabled individually in the
tiny RWKV-6/7 experiments, not guarantees for other models or hardware. T refers
to the current maximal-reuse pass, not the experimental bounded-reuse graphs.
Memory ratings are qualitative: complete peak memory was not measured, and slot
count reductions must not be interpreted as equal percentage memory reductions.
Combinations require separate evaluation; scores are not additive.

## Supported validation scope

- RWKV-6 and RWKV-7 graph construction from compatible GGUF models.
- CPU VM compilation and execution.
- Direct3D 12 VM shader compilation and execution.
- Phi-4 graph construction and tokenizer/GGUF components.

The test suite includes end-to-end RWKV-6/7 tiny-model comparisons on CPU and
D3D12 for all eight postprocessor switch combinations. It checks bitwise-equal
logits after each of three tokens and records pass/emission/compilation/executor
times, slots, kernels, dependencies, and resident steady-state forward timings.
External model files are not included in the repository.

To reproduce the isolated matrix (30 warmups and 200 samples per configuration,
both configuration orders), supply the rwkv.cpp test-model directory:

```powershell
$env:DOTNET_TieredCompilation = "0"
dotnet test src\SharpInference.Tests\SharpInference.Tests.csproj -c Release `
  -p:RwkvTestModelDirectory="D:\RWKVModels" `
  --filter FullyQualifiedName~RwkvPostprocessorTests `
  --logger "console;verbosity=detailed"
```

Switch masks are `1` for dependency reduction, `2` for temporary reuse, and `4`
for template sharing; `0` disables all and `7` enables all. GPU forward excludes
uploads/readbacks. Compilation includes backend source generation. Timings are
diagnostic, not test thresholds; compare repeated runs rather than cold-start
or noisy single samples. External-model tests use the default directory described
below when the model-directory property is not supplied; unavailable defaults
are reported as skipped tests rather than passing without executing inference.

## Requirements

- .NET 10 SDK.
- Windows for D3D12 projects and the complete solution.
- A compatible Direct3D 12 adapter for GPU tests.

## Build and test

```powershell
dotnet build .\SharpInference.slnx
dotnet test .\SharpInference.slnx
```

To run the external tiny RWKV inference tests:

```powershell
dotnet test .\src\SharpInference.Tests\SharpInference.Tests.csproj `
  -p:RwkvTestModelDirectory="D:\path\to\gguf-models"
```

The directory must contain `tiny-rwkv-6v0-3m-FP16.gguf`,
`tiny-rwkv-6v0-3m-FP32.gguf`, `tiny-rwkv-7v0-834K-FP16.gguf`, and
`tiny-rwkv-7v0-834K-FP32.gguf`. Reference logits are embedded test fixtures under
`src/SharpInference.Tests/Fixtures/Rwkv`, not external model files. They include
the original rwkv.cpp final logits plus independent CPU rwkv.cpp FP16/FP32 logits
after each token of `"in` (token IDs 34, 105, 110). Tests check all four models on
CPU and D3D12, interleave two independent sessions, and retain the original
0.0011 mean-absolute-error limit against the original final reference as well as
each precision-specific per-token reference. No rwkv.cpp installation or GGML
model directory is required to run them.

Visual Studio can run or debug these tests directly without supplying a property.
The shared [model configuration](src/SharpInference.Tests/RwkvTestModels.cs)
uses `D:\RWKVModels` as its default directory. An explicit
`RwkvTestModelDirectory` build property takes priority. If no property is supplied
and the default directory is absent, model tests are reported as skipped with a
configuration message. Invalid explicit paths or missing model/embedded reference files
fail the tests instead of silently falling back. Rebuild and refresh test
discovery after changing the build property or the default directory.

## Project layout

| Area | Responsibility |
| --- | --- |
| `src/SharpInference.Graphs.Core` | Generic strongly typed graph, views, algorithms, patterns, and rewrites |
| `src/SharpInference.Graphs` | Common business graph, tensor/operation/access/precision values, construction, queries, validation, and common XML |
| `src/SharpInference.Graphs.Logical` | Logical graph/package, compilation-boundary intent, analysis, and logical XML |
| `src/SharpInference.Graphs.Execution` | Execution graph/package, execution value contracts, plan validation, explicit rewrites, and execution XML |
| `src/SharpInference.Models.Rwkv` | RWKV logical graph providers |
| `src/SharpInference.Models.Phi4` | Phi-4 graph and model components |
| `src/SharpInference.Instructions*` | Instruction contracts, selection support, and CPU/D3D12 implementations; reuses graph value contracts |
| `src/SharpInference.Vm` | VM program contracts |
| `src/SharpInference.Vm.Optimization` | Neutral backend/optimizer registries and reusable conversion, selection, passes, and VM emission |
| `src/SharpInference.Backends.CpuVm` | CPU backend plugin, optimizer registrations, compiler, artifact, execution environment and executor |
| `src/SharpInference.Backends.D3D12Vm` | D3D12 backend plugin, dispatch/launch policy, compiler, artifact, resident execution environment and executor |
| `src/SharpInference.Tests` | Graph, emitter, and end-to-end inference tests |
| `tools/GraphView` | Logical and execution graph XML viewer |

### Graph domain namespaces

The graph domain namespaces are organized by responsibility:

- `SharpInference.Graphs` ([project](src/SharpInference.Graphs)):
  `ElementType`, `TensorDescriptor`, `ResourceAccess`, `PrecisionRequirement`,
  `NumericTypeCompatibility`, `OperationId`, editable `Graph`, resources/actions,
  bindings, common packages, diagnostics, queries, and business `GraphPackageXml`.
- `SharpInference.Graphs.Logical` ([project](src/SharpInference.Graphs.Logical)):
  `LogicalGraph`, `GraphCompileBoundary`, `LogicalGraphPackage`, and `LogicalGraphPackageXml`.
- `SharpInference.Graphs.Execution` ([project](src/SharpInference.Graphs.Execution)):
  `ExecutionGraph`, `ExecutionGraphPackage`, `ExecutionGraphPackageXml`, selected
  implementations, storage, source origins, `ExecutionTarget` (formerly
  `InstructionTarget`), `ExecutionPrecision` (formerly `KernelPrecisionProfile`),
  and `ExecutionDispatch` (formerly `GraphInstructionDispatch`).
- `SharpInference.Instructions`: concrete instruction contracts and
  `PrimitiveOperations`; directly reuses the execution value contracts.
- `SharpInference.Vm.Optimization.GraphHelper` ([GraphHelper](src/SharpInference.Vm.Optimization/GraphHelper)):
  conversion, compilation, and postprocessing contracts; not execution graph models or rewrites.
- `SharpInference.Graphs.Internal`: shared construction, validation, XML support,
  and the stage-neutral fixed-point analysis mechanism.
  XML implementation details, including `GraphXmlSupport`, are internal.

Public analysis entry points belong to the stage packages; the shared engine
does not identify stages. Generic `GraphPackage<TGraph>` remains the common base,
not the logical/execution production API. Public `GraphPackageXml.Serialize(GraphPackage<Graph>)`
is non-generic. `Deserialize<Graph>(xml)` remains available; any derived `TGraph`
throws `NotSupportedException`, preventing stage fields from being lost through
the business facade. Stage-specific entry points are unchanged. Older `GraphXml`,
`LogicalGraphXml`, and `ExecutionGraphXml` entry points remain removed.
Consumers reference the corresponding Logical or Execution project and namespace.
Constructing, querying, validating, or serializing an execution graph does not require
Vm.Optimization. The optimizer references both graph models, never the reverse.
Graphs depends only on Graphs.Core. Logical and Execution are independent projects,
each referencing only Graphs and Graphs.Core, not each other, Instructions, VM,
optimizers, or models. Instructions references the graph layers, never the reverse.
Model construction, concrete instruction selection, conversion/compilation, and
VM `Compile` extensions remain in their existing consumer projects.

## License

The project is licensed under the [MIT License](./LICENSE). See
[third-party notices](./THIRD-PARTY-NOTICES.txt) for bundled dependencies and
assets. Model weights and external datasets remain subject to their own
licenses.
