# SharpInference GGUF state files

`GgufStateFile.Write(stream, new GgufState(schemaName, tensors))` writes a GGUF v3 state file from the stream's current position. It requires a writable, seekable stream and does not truncate it: any existing bytes before the start position or after the written file remain in place. `GgufStateFile.Read(stream)` requires a readable, seekable stream and reads from its current position to the end of the stream, rejecting any extra trailing bytes. To read a file written into the middle of a longer stream, use a bounded stream containing only that file. The caller retains ownership of either stream; both remain open.

State-only files contain `general.architecture = "sharpinference"` and `sharpinference.state_schema.name = schemaName` as string metadata. The architecture identifies this generic state archive format, not an RWKV model architecture; callers may supply any schema name. Tensor data starts at the default 32-byte GGUF alignment; tensor offsets are relative to that start. Only unquantized 8/16/32/64-bit integer or 16/32/64-bit floating-point GGML types are accepted. No model identity or checksum is stored. Readers validate exact tensor length, shape, type, ordering, padding, and complete file length; application-level schema/tensor compatibility remains the caller's responsibility.

## Model structure and weight access

`GgufModelFile.ReadStructure(path)` reads the existing GGUF v3 header, typed metadata,
and tensor directory without mapping weights. It returns an independently usable
`GgufModelStructure`; streams are closed before returning. Tensor descriptions retain
native GGUF dimensions (fastest-varying dimension first), storage type, absolute
file offset, and byte length. Storage sizes and file ranges are validated by the
same parser used for full model opening.

```csharp
var structure = GgufModelFile.ReadStructure(path);
var architecture = structure.GetMetadata<string>("general.architecture");
using var model = GgufModelFile.Open(structure);
// model.GetTensor(name) now exposes mapped weight data.
```

`Open(structure)` reuses the parsed directory and rejects files whose length or
last-write time has changed. This is not a content hash: callers must not modify or
replace model files between inspection and mapping. `Open(path)` performs both
stages with one open file and one structure parse. Existing mapped tensor lifetimes
and disposal requirements are unchanged; `model.Structure` remains usable after
the mapping is disposed.

## Mapped model tensor catalogs

`GgufModelTensorCatalog.Open(path)` or `Open(structure)` owns the mapped file and
implements `IModelFile` / `IModelTensorCatalog`. It preserves names, native GGUF
dimensions, and each tensor's FP16/FP32 storage, exposing zero-copy typed spans.
It does not transpose, preprocess, dequantize, or silently convert weights.
Other storage types and dimensions exceeding the catalog's `Int32` shape contract
are rejected explicitly.

`new GgufModelTensorCatalog(model)` borrows an already mapped `GgufModelFile`;
disposing this catalog does not dispose the file. Keep both alive through all
weight consumers, including deferred uploads. Catalog lookups and tensor value
access reject disposal of either owner. Previously obtained spans must never be
used after the mapping or catalog is disposed; disposal must not race a reader.
