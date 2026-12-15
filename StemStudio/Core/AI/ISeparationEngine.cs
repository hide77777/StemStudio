using StemStudio.Core.Audio;

namespace StemStudio.Core.AI;

public sealed record SeparationOptions(
    bool UseGpu,
    float OverlapRatio,
    IReadOnlySet<string> RequestedStems);

public sealed record SeparationProgress(
    double Percentage,
    string StatusText);

public interface ISeparationEngine : IDisposable
{
    ModelArchitecture Architecture { get; }
    IReadOnlyList<string> AvailableStems { get; }

    Task<Dictionary<string, AudioBuffer>> SeparateAsync(
        AudioBuffer inputAudio,
        SeparationOptions options,
        IProgress<SeparationProgress>? progress = null,
        CancellationToken cancellationToken = default);
}

