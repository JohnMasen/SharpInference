namespace SharpInference.ModelLoading;

public sealed class LogicalGraphGeneratorRegistry
{
    private readonly Dictionary<string, ILogicalGraphGenerator> generators = new(StringComparer.Ordinal);

    public void Register(ILogicalGraphGenerator generator)
    {
        ArgumentNullException.ThrowIfNull(generator);
        ArgumentException.ThrowIfNullOrWhiteSpace(generator.Id);
        generators.Add(generator.Id, generator);
    }

    public IReadOnlyList<string> GetRegisteredIds() => Array.AsReadOnly(generators.Keys.ToArray());

    public ILogicalGraphGenerator GetRequired(string id)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(id);
        return generators.TryGetValue(id, out var generator) ? generator :
            throw new KeyNotFoundException($"Logical graph generator '{id}' is not registered.");
    }

    public IReadOnlyList<string> FindCandidates(ModelLoadingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        return Array.AsReadOnly(generators.Where(pair => pair.Value.CanProcess(context))
            .Select(pair => pair.Key).ToArray());
    }
}
