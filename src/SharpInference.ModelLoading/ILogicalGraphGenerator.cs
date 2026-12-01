using SharpInference.Graphs.Logical;

namespace SharpInference.ModelLoading;

public interface ILogicalGraphGenerator
{
    string Id { get; }
    bool CanProcess(ModelLoadingContext context);
    LogicalGraphPackage Build(ModelLoadingContext context);
}
