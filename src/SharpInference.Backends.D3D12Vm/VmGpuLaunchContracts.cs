using SharpInference.Instructions;
using SharpInference.Vm;

namespace SharpInference.Backends.D3D12Vm;

internal static class VmGpuLaunchContracts
{
    private static bool ValidMatrixCollection(VmOperator operation) =>
        operation.InstructionCollectionId == (operation.Operation == "core.affine"
            ? TierOneAffineOperations.CollectionFloat32
            : TierZeroInstructionCollectionIds.Float32);

    /// <summary>Validates GPU kernel thread groups and dispatch grids against VM operations.</summary>
    /// <param name="program">The VM program containing kernels and dispatches.</param>
    /// <param name="definitions">Definitions used to expand called operations.</param>
    /// <exception cref="InvalidDataException">A kernel or dispatch violates a supported GPU launch contract.</exception>
    public static void Validate(VmProgram program, IReadOnlyDictionary<string, VmDefinition> definitions)
    {
        foreach (var definition in program.Definitions)
        {
            if (definition.Threads is { } threads &&
                (threads.X > 1024 || threads.Y > 1024 || threads.Z > 64 ||
                    (ulong)threads.X * threads.Y * threads.Z > 1024))
            {
                throw new InvalidDataException($"Invalid D3D12 thread group in '{definition.Id}'.");
            }
            foreach (var dispatch in definition.Nodes.Select(node => node.Instruction).OfType<VmDispatch>())
            {
                if (dispatch.Groups.X > 65535 || dispatch.Groups.Y > 65535 || dispatch.Groups.Z > 65535)
                {
                    throw new InvalidDataException($"Invalid D3D12 dispatch in '{definition.Id}'.");
                }
            }
            if (definition.Kind == VmDefinitionKind.Orchestration &&
                definition.Nodes.Select(node => node.Instruction).OfType<VmCall>()
                    .Any(call => definitions[call.Definition].Kind == VmDefinitionKind.Function))
            {
                throw new InvalidDataException($"D3D12 orchestration '{definition.Id}' cannot call a device function directly.");
            }
        }
        var grids = new Dictionary<string, VmThreadGroup>(StringComparer.Ordinal);
        IEnumerable<(VmOperator Operation, VmDefinition Definition)> Operations(VmDefinition definition)
        {
            foreach (var node in definition.Nodes)
            {
                if (node.Instruction is VmOperator operation)
                {
                    yield return (operation, definition);
                }
                else if (node.Instruction is VmCall call)
                {
                    foreach (var item in Operations(definitions[call.Definition]))
                    {
                        yield return item;
                    }
                }
            }
        }
        foreach (var kernel in program.Definitions.Where(definition => definition.Kind == VmDefinitionKind.Kernel))
        {
            var operations = Operations(kernel).ToArray();
            var cooperativeMatVec = operations.Where(item =>
                item.Operation.ExecutionConfiguration == GpuMatVecExecution.Cooperative).ToArray();
            var cooperativeMatrix = operations.Where(item =>
                item.Operation.ExecutionConfiguration ==
                    GpuMatrixMultiplyExecution.Cooperative).ToArray();
            var tiledMatrix = operations.Where(item =>
                item.Operation.ExecutionConfiguration ==
                    GpuMatrixMultiplyExecution.Tiled).ToArray();
            if (cooperativeMatVec.Length > 0)
            {
                if (operations.Length != 1 ||
                    cooperativeMatVec[0].Operation.Operation != "core.mat-vec" ||
                    cooperativeMatVec[0].Operation.InstructionCollectionId !=
                        TierZeroInstructionCollectionIds.Float32 &&
                    cooperativeMatVec[0].Operation.InstructionCollectionId !=
                        TierZeroInstructionCollectionIds.Float16 ||
                    kernel.Threads != new VmThreadGroup(GpuMatVecExecution.Threads))
                {
                    throw new InvalidDataException(
                        $"Kernel '{kernel.Id}' requires one isolated cooperative MatVec and a 64x1x1 thread group.");
                }

                var (operation, definition) = cooperativeMatVec[0];
                var output = operation.Arguments.SingleOrDefault(
                        argument => argument.Parameter == "output")
                    ?? throw new InvalidDataException(
                        $"Kernel '{kernel.Id}' has no MatVec output.");
                var tensor = definition.Parameters.Single(
                    parameter => parameter.Name == output.Source).Tensor;
                var grid = GpuMatVecExecution.Groups(tensor.ElementCount);
                grids.Add(kernel.Id, new(grid.X, grid.Y));
            }
            else if (cooperativeMatrix.Length > 0)
            {
                if (operations.Length != 1 ||
                    cooperativeMatrix[0].Operation.Operation is not (
                        "core.matrix-multiply" or "core.affine") ||
                    !ValidMatrixCollection(cooperativeMatrix[0].Operation) ||
                    kernel.Threads != new VmThreadGroup(GpuMatrixMultiplyExecution.Threads))
                {
                    throw new InvalidDataException(
                        $"Kernel '{kernel.Id}' requires one isolated cooperative matrix operation and a 64x1x1 thread group.");
                }

                var (operation, definition) = cooperativeMatrix[0];
                var output = operation.Arguments.SingleOrDefault(
                        argument => argument.Parameter == "output")
                    ?? throw new InvalidDataException(
                        $"Kernel '{kernel.Id}' has no matrix output.");
                var tensor = definition.Parameters.Single(
                    parameter => parameter.Name == output.Source).Tensor;
                var grid = GpuMatrixMultiplyExecution.Groups(tensor.ElementCount);
                grids.Add(kernel.Id, new(grid.X, grid.Y));
            }
            else if (tiledMatrix.Length > 0)
            {
                if (operations.Length != 1 ||
                    tiledMatrix[0].Operation.Operation is not (
                        "core.matrix-multiply" or "core.affine") ||
                    !ValidMatrixCollection(tiledMatrix[0].Operation) ||
                    kernel.Threads != new VmThreadGroup(
                        GpuMatrixMultiplyExecution.TileSize,
                        GpuMatrixMultiplyExecution.TileSize))
                {
                    throw new InvalidDataException(
                        $"Kernel '{kernel.Id}' requires one isolated tiled matrix operation and an 8x8x1 thread group.");
                }

                var (operation, definition) = tiledMatrix[0];
                var output = operation.Arguments.SingleOrDefault(
                        argument => argument.Parameter == "output")
                    ?? throw new InvalidDataException(
                        $"Kernel '{kernel.Id}' has no matrix output.");
                var tensor = definition.Parameters.Single(
                    parameter => parameter.Name == output.Source).Tensor;
                if (tensor.Dimensions.Count != 2)
                {
                    throw new InvalidDataException(
                        $"Kernel '{kernel.Id}' requires a rank-two matrix output.");
                }

                var grid = GpuMatrixMultiplyExecution.TileGroups(
                    tensor.Dimensions[0], tensor.Dimensions[1]);
                grids.Add(kernel.Id, new(grid.X, grid.Y));
            }
        }
        foreach (var dispatch in program.Definitions.SelectMany(definition => definition.Nodes)
                     .Select(node => node.Instruction).OfType<VmDispatch>())
        {
            if (grids.TryGetValue(dispatch.Definition, out var grid) && dispatch.Groups != grid)
            {
                throw new InvalidDataException(
                    $"Dispatch of '{dispatch.Definition}' does not match its cooperative grid.");
            }
        }
    }
}
