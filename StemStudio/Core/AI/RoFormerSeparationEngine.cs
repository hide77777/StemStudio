using System.Buffers;
using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using StemStudio.Core.Audio;

namespace StemStudio.Core.AI;

/// <summary>
/// BS-RoFormer / Mel-Band RoFormer 系 ONNX モデル用の音源分離推論エンジン。
/// <c>io_mode</c>（<c>waveform</c> / <c>stft_complex</c>）および
/// <c>output_layout</c>（<c>B_C_T</c> / <c>B_S_C_T</c> / <c>B_C_F_T_2</c> / <c>B_S_C_F_T_2</c>）の両方に対応する。
/// </summary>
public sealed class RoFormerSeparationEngine : ISeparationEngine
{
    private const int DefaultChunkSize = 352800;

    private readonly InferenceSession _session;
    private readonly ModelMetadata _metadata;
    private readonly ChunkedOverlapProcessor _chunkProcessor;
    private readonly StftProcessor? _stftProcessor;
    private readonly string _inputName;
    private readonly string _outputName;
    private readonly bool _isStftComplexMode;
    private readonly bool _inputIsChannelInterleavedComplex;
    private readonly int _effectiveChunkSize;
    private readonly IReadOnlyList<string> _availableStems;
    private bool _disposed;

    public RoFormerSeparationEngine(
        string onnxModelPath,
        int gpuDeviceId = 0,
        bool useGpu = true,
        ModelMetadata? metadata = null,
        ModelArchitecture defaultArchitecture = ModelArchitecture.BsRoFormer)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(onnxModelPath);

        _session = CreateSession(onnxModelPath, gpuDeviceId, useGpu);

        try
        {
            _metadata = NormalizeMetadata(metadata, defaultArchitecture);
            _inputName = ResolveTensorName(_session.InputMetadata, _metadata.InputTensorName);
            _outputName = ResolveTensorName(_session.OutputMetadata, _metadata.OutputTensorName);

            _isStftComplexMode = string.Equals(_metadata.IoMode, "stft_complex", StringComparison.OrdinalIgnoreCase);

            int[] inputDims = _session.InputMetadata[_inputName].Dimensions;
            if (_isStftComplexMode)
            {
                _stftProcessor = new StftProcessor(_metadata.Stft ?? new StftMetadata());
                // Rank 4 ([1, C*2, F, T]) 形式の複素入力にも自動対応
                _inputIsChannelInterleavedComplex = inputDims.Length == 4;
                _effectiveChunkSize = _metadata.ChunkSize > 0 ? _metadata.ChunkSize : DefaultChunkSize;
            }
            else
            {
                // waveform モードでモデル側が固定サンプル長を持つ場合はその長さを優先
                int fixedSamples = inputDims.Length >= 3 && inputDims[2] > 0 ? inputDims[2] : -1;
                _effectiveChunkSize = fixedSamples > 0
                    ? fixedSamples
                    : (_metadata.ChunkSize > 0 ? _metadata.ChunkSize : DefaultChunkSize);
            }

            ModelMetadata effectiveMetadata = _effectiveChunkSize == _metadata.ChunkSize
                ? _metadata
                : CloneWithChunkSize(_metadata, _effectiveChunkSize);

            _chunkProcessor = new ChunkedOverlapProcessor(effectiveMetadata);
            _availableStems = effectiveMetadata.GetEffectiveStems();
        }
        catch
        {
            _session.Dispose();
            throw;
        }
    }

    public ModelArchitecture Architecture => _metadata.Architecture;

    public IReadOnlyList<string> AvailableStems => _availableStems;

    public async Task<Dictionary<string, AudioBuffer>> SeparateAsync(
        AudioBuffer inputAudio,
        SeparationOptions options,
        IProgress<SeparationProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        int channels = _metadata.Channels > 0 ? _metadata.Channels : 2;
        int chunkSize = _effectiveChunkSize;

        if (_isStftComplexMode)
        {
            StftProcessor stft = _stftProcessor!;
            int numFrames = stft.GetFrameCount(chunkSize);
            int freqBins = stft.FreqBins;
            int specLength = channels * freqBins * numFrames * 2;

            float[] specBuffer = ArrayPool<float>.Shared.Rent(specLength);
            float[]? interleavedBuffer = _inputIsChannelInterleavedComplex
                ? ArrayPool<float>.Shared.Rent(specLength)
                : null;
            float[] stemSpecTemp = ArrayPool<float>.Shared.Rent(specLength);

            try
            {
                float[] tensorBacking = interleavedBuffer ?? specBuffer;
                int[] inputShape = _inputIsChannelInterleavedComplex
                    ? [1, channels * 2, freqBins, numFrames]
                    : [1, channels, freqBins, numFrames, 2];

                var inputTensor = new DenseTensor<float>(tensorBacking.AsMemory(0, specLength), inputShape);
                var inputs = new[] { NamedOnnxValue.CreateFromTensor(_inputName, inputTensor) };

                return await _chunkProcessor.ProcessAsync(
                    inputAudio,
                    options,
                    (inChunk, outChunk, cSize, stemCount) =>
                    {
                        RunStftComplexChunk(
                            stft,
                            inChunk,
                            outChunk,
                            cSize,
                            channels,
                            freqBins,
                            numFrames,
                            stemCount,
                            specBuffer.AsSpan(0, specLength),
                            interleavedBuffer is not null ? interleavedBuffer.AsSpan(0, specLength) : default,
                            stemSpecTemp.AsSpan(0, specLength),
                            inputs);
                    },
                    progress,
                    cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(stemSpecTemp);
                if (interleavedBuffer is not null)
                    ArrayPool<float>.Shared.Return(interleavedBuffer);
                ArrayPool<float>.Shared.Return(specBuffer);
            }
        }
        else
        {
            int inputLength = channels * chunkSize;
            float[] inputBuffer = ArrayPool<float>.Shared.Rent(inputLength);

            try
            {
                var inputTensor = new DenseTensor<float>(
                    inputBuffer.AsMemory(0, inputLength),
                    [1, channels, chunkSize]);
                var inputs = new[] { NamedOnnxValue.CreateFromTensor(_inputName, inputTensor) };

                return await _chunkProcessor.ProcessAsync(
                    inputAudio,
                    options,
                    (inChunk, outChunk, cSize, stemCount) =>
                    {
                        RunWaveformChunk(
                            inChunk,
                            outChunk,
                            cSize,
                            channels,
                            stemCount,
                            inputBuffer.AsSpan(0, inputLength),
                            inputs);
                    },
                    progress,
                    cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(inputBuffer);
            }
        }
    }

    private void RunWaveformChunk(
        ReadOnlySpan<float> inChunk,
        Span<float> outChunk,
        int chunkSize,
        int channels,
        int stemCount,
        Span<float> tensorInputSpan,
        NamedOnnxValue[] inputs)
    {
        inChunk.Slice(0, channels * chunkSize).CopyTo(tensorInputSpan);

        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
        Tensor<float> outputTensor = FindOutputTensor(results, _outputName);

        ExtractWaveformOutput(outputTensor, outChunk, chunkSize, channels, stemCount, _metadata.OutputLayout);
    }

    private void RunStftComplexChunk(
        StftProcessor stft,
        ReadOnlySpan<float> inChunk,
        Span<float> outChunk,
        int chunkSize,
        int channels,
        int freqBins,
        int numFrames,
        int stemCount,
        Span<float> specSpan,
        Span<float> interleavedSpan,
        Span<float> stemSpecTemp,
        NamedOnnxValue[] inputs)
    {
        stft.Forward(inChunk, channels, chunkSize, specSpan, out _);

        if (_inputIsChannelInterleavedComplex)
        {
            ConvertComplexLastToChannelInterleaved(specSpan, interleavedSpan, channels, freqBins, numFrames);
        }

        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
        Tensor<float> outputTensor = FindOutputTensor(results, _outputName);

        ExtractStftComplexOutput(
            stft,
            outputTensor,
            outChunk,
            stemSpecTemp,
            chunkSize,
            channels,
            freqBins,
            numFrames,
            stemCount,
            _metadata.OutputLayout);
    }

    private static void ExtractWaveformOutput(
        Tensor<float> outputTensor,
        Span<float> outChunk,
        int chunkSize,
        int channels,
        int stemCount,
        string outputLayout)
    {
        ReadOnlySpan<int> dims = outputTensor.Dimensions;
        int rank = outputTensor.Rank;

        // Multi-stem / B_S_C_T: [1, S, C, T]
        if (rank == 4)
        {
            int outS = Math.Min(stemCount, dims[1]);
            int outCh = Math.Min(channels, dims[2]);
            int outLen = Math.Min(chunkSize, dims[3]);
            int tensorCh = dims[2];
            int tensorLen = dims[3];
            int dstStemStride = channels * chunkSize;

            if (outputTensor is DenseTensor<float> dense4)
            {
                ReadOnlySpan<float> flat = dense4.Buffer.Span;
                int srcStemStride = tensorCh * tensorLen;

                for (int s = 0; s < outS; s++)
                {
                    int srcStemOffset = s * srcStemStride;
                    int dstStemOffset = s * dstStemStride;

                    for (int c = 0; c < outCh; c++)
                    {
                        flat.Slice(srcStemOffset + c * tensorLen, outLen)
                            .CopyTo(outChunk.Slice(dstStemOffset + c * chunkSize, outLen));
                    }

                    if (outCh == 1 && channels >= 2)
                    {
                        outChunk.Slice(dstStemOffset, outLen)
                            .CopyTo(outChunk.Slice(dstStemOffset + chunkSize, outLen));
                    }
                }
            }
            else
            {
                for (int s = 0; s < outS; s++)
                {
                    int dstStemOffset = s * dstStemStride;
                    for (int c = 0; c < outCh; c++)
                    {
                        Span<float> dst = outChunk.Slice(dstStemOffset + c * chunkSize, outLen);
                        for (int t = 0; t < outLen; t++)
                        {
                            dst[t] = outputTensor[0, s, c, t];
                        }
                    }

                    if (outCh == 1 && channels >= 2)
                    {
                        outChunk.Slice(dstStemOffset, outLen)
                            .CopyTo(outChunk.Slice(dstStemOffset + chunkSize, outLen));
                    }
                }
            }
            return;
        }

        // Single-stem / B_C_T: [1, C, T]
        if (rank == 3 || string.Equals(outputLayout, "B_C_T", StringComparison.OrdinalIgnoreCase))
        {
            int outCh = Math.Min(channels, dims[1]);
            int outLen = Math.Min(chunkSize, dims[2]);
            int tensorLen = dims[2];

            if (outputTensor is DenseTensor<float> dense3)
            {
                ReadOnlySpan<float> flat = dense3.Buffer.Span;
                for (int c = 0; c < outCh; c++)
                {
                    flat.Slice(c * tensorLen, outLen).CopyTo(outChunk.Slice(c * chunkSize, outLen));
                }
            }
            else
            {
                for (int c = 0; c < outCh; c++)
                {
                    Span<float> dst = outChunk.Slice(c * chunkSize, outLen);
                    for (int t = 0; t < outLen; t++)
                    {
                        dst[t] = outputTensor[0, c, t];
                    }
                }
            }

            if (outCh == 1 && channels >= 2)
            {
                outChunk.Slice(0, outLen).CopyTo(outChunk.Slice(chunkSize, outLen));
            }
            return;
        }

        throw new InvalidOperationException($"RoFormer (waveform) の出力次元が未対応です: Rank={rank} [{string.Join(",", dims.ToArray())}]");
    }

    private static void ExtractStftComplexOutput(
        StftProcessor stft,
        Tensor<float> outputTensor,
        Span<float> outChunk,
        Span<float> stemSpecTemp,
        int chunkSize,
        int channels,
        int freqBins,
        int numFrames,
        int stemCount,
        string outputLayout)
    {
        ReadOnlySpan<int> dims = outputTensor.Dimensions;
        int rank = outputTensor.Rank;
        int specSizePerStem = channels * freqBins * numFrames * 2;
        int dstStemStride = channels * chunkSize;

        // Multi-stem: [1, S, C, F, T, 2] (B_S_C_F_T_2)
        if (rank == 6)
        {
            int outS = Math.Min(stemCount, dims[1]);
            int outF = Math.Min(freqBins, dims[3]);
            int outT = Math.Min(numFrames, dims[4]);

            for (int s = 0; s < outS; s++)
            {
                if (outputTensor is DenseTensor<float> dense6 &&
                    dims[2] == channels && dims[3] == freqBins && dims[4] == numFrames && dims[5] == 2)
                {
                    ReadOnlySpan<float> stemSlice = dense6.Buffer.Span.Slice(s * specSizePerStem, specSizePerStem);
                    stft.Inverse(stemSlice, channels, numFrames, outChunk.Slice(s * dstStemStride, dstStemStride), chunkSize);
                }
                else
                {
                    stemSpecTemp.Clear();
                    int outC = Math.Min(channels, dims[2]);
                    for (int c = 0; c < outC; c++)
                    {
                        for (int f = 0; f < outF; f++)
                        {
                            for (int t = 0; t < outT; t++)
                            {
                                int idx = ((c * freqBins + f) * numFrames + t) * 2;
                                stemSpecTemp[idx] = outputTensor[0, s, c, f, t, 0];
                                stemSpecTemp[idx + 1] = outputTensor[0, s, c, f, t, 1];
                            }
                        }
                    }

                    stft.Inverse(stemSpecTemp, channels, numFrames, outChunk.Slice(s * dstStemStride, dstStemStride), chunkSize);
                }
            }
            return;
        }

        // Single-stem [1, C, F, T, 2] (B_C_F_T_2) または Multi-stem [1, S, C*2, F, T]
        if (rank == 5)
        {
            bool isSingleStemComplexLast =
                string.Equals(outputLayout, "B_C_F_T_2", StringComparison.OrdinalIgnoreCase) ||
                dims[4] == 2;

            if (isSingleStemComplexLast)
            {
                if (outputTensor is DenseTensor<float> dense5 &&
                    dims[1] == channels && dims[2] == freqBins && dims[3] == numFrames && dims[4] == 2)
                {
                    stft.Inverse(dense5.Buffer.Span.Slice(0, specSizePerStem), channels, numFrames, outChunk.Slice(0, dstStemStride), chunkSize);
                }
                else
                {
                    stemSpecTemp.Clear();
                    int outC = Math.Min(channels, dims[1]);
                    int outF = Math.Min(freqBins, dims[2]);
                    int outT = Math.Min(numFrames, dims[3]);
                    for (int c = 0; c < outC; c++)
                    {
                        for (int f = 0; f < outF; f++)
                        {
                            for (int t = 0; t < outT; t++)
                            {
                                int idx = ((c * freqBins + f) * numFrames + t) * 2;
                                stemSpecTemp[idx] = outputTensor[0, c, f, t, 0];
                                stemSpecTemp[idx + 1] = outputTensor[0, c, f, t, 1];
                            }
                        }
                    }
                    stft.Inverse(stemSpecTemp, channels, numFrames, outChunk.Slice(0, dstStemStride), chunkSize);
                }
                return;
            }

            // [1, S, C*2, F, T]
            int outS = Math.Min(stemCount, dims[1]);
            int outF5 = Math.Min(freqBins, dims[3]);
            int outT5 = Math.Min(numFrames, dims[4]);
            for (int s = 0; s < outS; s++)
            {
                stemSpecTemp.Clear();
                for (int c = 0; c < channels && (c * 2 + 1) < dims[2]; c++)
                {
                    for (int f = 0; f < outF5; f++)
                    {
                        for (int t = 0; t < outT5; t++)
                        {
                            int idx = ((c * freqBins + f) * numFrames + t) * 2;
                            stemSpecTemp[idx] = outputTensor[0, s, c * 2, f, t];
                            stemSpecTemp[idx + 1] = outputTensor[0, s, c * 2 + 1, f, t];
                        }
                    }
                }
                stft.Inverse(stemSpecTemp, channels, numFrames, outChunk.Slice(s * dstStemStride, dstStemStride), chunkSize);
            }
            return;
        }

        // Single-stem [1, C*2, F, T]
        if (rank == 4)
        {
            stemSpecTemp.Clear();
            int outF4 = Math.Min(freqBins, dims[2]);
            int outT4 = Math.Min(numFrames, dims[3]);
            for (int c = 0; c < channels && (c * 2 + 1) < dims[1]; c++)
            {
                for (int f = 0; f < outF4; f++)
                {
                    for (int t = 0; t < outT4; t++)
                    {
                        int idx = ((c * freqBins + f) * numFrames + t) * 2;
                        stemSpecTemp[idx] = outputTensor[0, c * 2, f, t];
                        stemSpecTemp[idx + 1] = outputTensor[0, c * 2 + 1, f, t];
                    }
                }
            }
            stft.Inverse(stemSpecTemp, channels, numFrames, outChunk.Slice(0, dstStemStride), chunkSize);
            return;
        }

        throw new InvalidOperationException($"RoFormer (stft_complex) の出力次元が未対応です: Rank={rank} [{string.Join(",", dims.ToArray())}]");
    }

    private static void ConvertComplexLastToChannelInterleaved(
        ReadOnlySpan<float> specComplexLast,
        Span<float> specChannelInterleaved,
        int channels,
        int freqBins,
        int numFrames)
    {
        int ftStride = freqBins * numFrames;
        for (int c = 0; c < channels; c++)
        {
            int reBase = (c * 2) * ftStride;
            int imBase = (c * 2 + 1) * ftStride;
            for (int f = 0; f < freqBins; f++)
            {
                int rowOffset = f * numFrames;
                for (int t = 0; t < numFrames; t++)
                {
                    int srcIdx = ((c * freqBins + f) * numFrames + t) * 2;
                    specChannelInterleaved[reBase + rowOffset + t] = specComplexLast[srcIdx];
                    specChannelInterleaved[imBase + rowOffset + t] = specComplexLast[srcIdx + 1];
                }
            }
        }
    }

    private static InferenceSession CreateSession(string onnxModelPath, int gpuDeviceId, bool useGpu)
    {
        using var options = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            EnableMemoryPattern = true
        };

        if (useGpu)
        {
            try
            {
                options.AppendExecutionProvider_CUDA(gpuDeviceId);
            }
            catch (Exception ex)
            {
                Debug.WriteLine($"[RoFormerSeparationEngine] CUDA EP 初期化に失敗したため CPU EP へフォールバックします: {ex.Message}");
            }
        }

        return new InferenceSession(onnxModelPath, options);
    }

    private static string ResolveTensorName(IReadOnlyDictionary<string, NodeMetadata> metadataMap, string? preferredName)
    {
        if (!string.IsNullOrWhiteSpace(preferredName) && metadataMap.ContainsKey(preferredName))
            return preferredName;

        return metadataMap.Keys.First();
    }

    private static Tensor<float> FindOutputTensor(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results,
        string outputName)
    {
        foreach (var r in results)
        {
            if (r.Name == outputName)
                return r.AsTensor<float>();
        }
        throw new InvalidOperationException($"出力テンソル '{outputName}' が見つかりませんでした。");
    }

    private static ModelMetadata NormalizeMetadata(ModelMetadata? metadata, ModelArchitecture defaultArchitecture)
    {
        if (metadata is not null && metadata.Stems.Count > 0)
            return metadata;

        string defaultStem = !string.IsNullOrWhiteSpace(metadata?.TargetInstrument) &&
                             !string.Equals(metadata.TargetInstrument, "all", StringComparison.OrdinalIgnoreCase)
            ? metadata.TargetInstrument.ToLowerInvariant()
            : "vocals";

        return new ModelMetadata
        {
            SchemaVersion = metadata?.SchemaVersion ?? 1,
            Id = metadata?.Id ?? "roformer",
            DisplayName = metadata?.DisplayName ?? "RoFormer",
            Architecture = metadata?.Architecture ?? defaultArchitecture,
            TargetInstrument = metadata?.TargetInstrument ?? defaultStem,
            Description = metadata?.Description ?? string.Empty,
            Descriptions = metadata?.Descriptions,
            IoMode = string.IsNullOrWhiteSpace(metadata?.IoMode) ? "waveform" : metadata.IoMode,
            SampleRate = metadata is { SampleRate: > 0 } ? metadata.SampleRate : 44100,
            Channels = metadata is { Channels: > 0 } ? metadata.Channels : 2,
            ChunkSize = metadata is { ChunkSize: > 0 } ? metadata.ChunkSize : DefaultChunkSize,
            DefaultOverlapRatio = metadata is { DefaultOverlapRatio: > 0f } ? metadata.DefaultOverlapRatio : 0.5f,
            WindowType = string.IsNullOrWhiteSpace(metadata?.WindowType) ? "fade_linear" : metadata.WindowType,
            InputTensorName = string.IsNullOrWhiteSpace(metadata?.InputTensorName) ? "input" : metadata.InputTensorName,
            OutputTensorName = string.IsNullOrWhiteSpace(metadata?.OutputTensorName) ? "output" : metadata.OutputTensorName,
            OutputLayout = string.IsNullOrWhiteSpace(metadata?.OutputLayout) ? "B_C_T" : metadata.OutputLayout,
            Stems = [defaultStem],
            DeriveResidualStem = metadata?.DeriveResidualStem ?? true,
            ResidualStemName = string.IsNullOrWhiteSpace(metadata?.ResidualStemName) ? "other" : metadata.ResidualStemName,
            Stft = metadata?.Stft,
            Normalization = metadata?.Normalization
        };
    }

    private static ModelMetadata CloneWithChunkSize(ModelMetadata src, int chunkSize) => new()
    {
        SchemaVersion = src.SchemaVersion,
        Id = src.Id,
        DisplayName = src.DisplayName,
        Architecture = src.Architecture,
        TargetInstrument = src.TargetInstrument,
        Description = src.Description,
        Descriptions = src.Descriptions,
        IoMode = src.IoMode,
        SampleRate = src.SampleRate,
        Channels = src.Channels,
        ChunkSize = chunkSize,
        DefaultOverlapRatio = src.DefaultOverlapRatio,
        WindowType = src.WindowType,
        InputTensorName = src.InputTensorName,
        OutputTensorName = src.OutputTensorName,
        OutputLayout = src.OutputLayout,
        Stems = [.. src.Stems],
        DeriveResidualStem = src.DeriveResidualStem,
        ResidualStemName = src.ResidualStemName,
        Stft = src.Stft,
        Normalization = src.Normalization
    };

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _session.Dispose();
    }
}

