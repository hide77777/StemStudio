using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using StemStudio.Core.Audio;

namespace StemStudio.Core.AI;

public sealed class OnnxSeparationEngine : ISeparationEngine
{
    private static readonly string[] FourStemNames = ["drums", "bass", "other", "vocals"];
    private static readonly string[] SixStemNames = ["drums", "bass", "other", "vocals", "guitar", "piano"];

    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly string _outputName;
    private readonly int _modelFixedSamples;
    private readonly string[] _stemNames;
    private readonly int _defaultChunkSamples;
    private bool _disposed;

    public OnnxSeparationEngine(
        string onnxModelPath,
        int gpuDeviceId = 0,
        bool useGpu = true,
        ModelMetadata? metadata = null)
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
                Debug.WriteLine($"[OnnxSeparationEngine] CUDA EP 初期化に失敗したため CPU EP へフォールバックします: {ex.Message}");
            }
        }

        _session = new InferenceSession(onnxModelPath, options);
        _inputName = (!string.IsNullOrWhiteSpace(metadata?.InputTensorName) &&
                      _session.InputMetadata.ContainsKey(metadata.InputTensorName))
            ? metadata.InputTensorName
            : _session.InputMetadata.Keys.First();
        _outputName = (!string.IsNullOrWhiteSpace(metadata?.OutputTensorName) &&
                       _session.OutputMetadata.ContainsKey(metadata.OutputTensorName))
            ? metadata.OutputTensorName
            : _session.OutputMetadata.Keys.First();

        // モデルの入力テンソル次元 [1, 2, samples] から固定長を取得（動的軸なら -1）
        var dims = _session.InputMetadata[_inputName].Dimensions;
        _modelFixedSamples = (dims.Length >= 3 && dims[2] > 0) ? dims[2] : -1;

        _defaultChunkSamples = metadata is { ChunkSize: > 0 } ? metadata.ChunkSize : 343980;
        _stemNames = metadata is { Stems.Count: > 0 }
            ? [.. metadata.Stems]
            : (OutputStemCount == 4 ? FourStemNames : SixStemNames);
    }

    public ModelArchitecture Architecture =>
        OutputStemCount == 4 ? ModelArchitecture.HtDemucs4 : ModelArchitecture.HtDemucs6;

    public IReadOnlyList<string> AvailableStems => _stemNames;

    public Task<Dictionary<string, AudioBuffer>> SeparateAsync(
        AudioBuffer inputAudio,
        SeparationOptions options,
        IProgress<SeparationProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        IProgress<double>? ratioProgress = progress is null
            ? null
            : new Progress<double>(r =>
                progress.Report(new SeparationProgress(Math.Clamp(r * 100.0, 0.0, 100.0), string.Empty)));

        return SeparateWaveformModelAsync(
            inputAudio,
            _stemNames,
            defaultChunkSamples: _defaultChunkSamples,
            overlapRatio: options.OverlapRatio,
            progress: ratioProgress,
            ct: cancellationToken);
    }

    public string GetModelMetadataSummary()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var inputs = string.Join(", ", _session.InputMetadata.Select(kv => $"{kv.Key}:[{string.Join(",", kv.Value.Dimensions)}]"));
        var outputs = string.Join(", ", _session.OutputMetadata.Select(kv => $"{kv.Key}:[{string.Join(",", kv.Value.Dimensions)}]"));
        return $"Inputs: {inputs} | Outputs: {outputs}";
    }

    /// <summary>
    /// モデルが出力するステム数（4 = htdemucs / htdemucs_ft, 6 = htdemucs_6s）を自動判定
    /// </summary>
    public int OutputStemCount
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var outMeta = _session.OutputMetadata.First().Value;
            if (outMeta.Dimensions.Length >= 2 && outMeta.Dimensions[1] > 0)
            {
                return outMeta.Dimensions[1];
            }
            return 6;
        }
    }

    public Task<Dictionary<string, AudioBuffer>> SeparateWaveformModelAsync(
        AudioBuffer input,
        string[] stemNames,
        int defaultChunkSamples = 343980,
        float overlapRatio = 0.5f,
        IProgress<double>? progress = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        return Task.Run(() =>
        {
            int totalSamples = input.SampleCount;
            if (totalSamples == 0)
                throw new InvalidOperationException("音声データが空です。");

            // モデルが固定長を持つ場合は必ずそのサイズを使う
            int chunkSamples = _modelFixedSamples > 0 ? _modelFixedSamples : defaultChunkSamples;
            int stemCount = stemNames.Length;

            // チャンク両端の受容野不安定領域（約0.5秒 = 22050サンプル）をマージンとして除外し、
            // 有効領域同士で overlapRatio 分だけ重ね合わせる
            int edgeMargin = Math.Min(22050, chunkSamples / 8);
            int validLen = chunkSamples - (edgeMargin * 2);
            int stepSize = Math.Max(1, (int)(validLen * (1.0f - Math.Clamp(overlapRatio, 0.1f, 0.85f))));

            var accumLeft = new float[stemCount][];
            var accumRight = new float[stemCount][];
            for (int s = 0; s < stemCount; s++)
            {
                accumLeft[s] = new float[totalSamples];
                accumRight[s] = new float[totalSamples];
            }

            // 全体をマージン分だけ前後拡張（Reflect Padding）して端の劣化を防ぐ
            int paddedTotal = totalSamples + edgeMargin * 2;
            int totalChunks = (int)Math.Ceiling((double)Math.Max(1, paddedTotal - chunkSamples) / stepSize) + 1;

            int chunkTensorLength = 2 * chunkSamples;
            float[] weightSum = ArrayPool<float>.Shared.Rent(totalSamples);
            float[] validWindow = ArrayPool<float>.Shared.Rent(validLen);
            float[] chunkData = ArrayPool<float>.Shared.Rent(chunkTensorLength);

            try
            {
                // ArrayPool 借用配列の残留データによるノイズ混入を防止するため必ずゼロ初期化
                weightSum.AsSpan(0, totalSamples).Clear();

                // 有効区間に対する滑らかなコサイン窓（エッジの境界ノイズを完全に消す）
                Span<float> validWindowSpan = validWindow.AsSpan(0, validLen);
                FillSmoothWindow(validWindowSpan);

                // 固定長スライスで入力テンソルおよび入力配列を1度だけ構築し全チャンクで再利用
                var inputTensor = new DenseTensor<float>(
                    chunkData.AsMemory(0, chunkTensorLength),
                    [1, 2, chunkSamples]);
                var inputs = new[] { NamedOnnxValue.CreateFromTensor(_inputName, inputTensor) };

                ReadOnlySpan<float> inLeft = input.Left.AsSpan(0, totalSamples);
                ReadOnlySpan<float> inRight = input.Right.AsSpan(0, totalSamples);
                Span<float> chunkLeft = chunkData.AsSpan(0, chunkSamples);
                Span<float> chunkRight = chunkData.AsSpan(chunkSamples, chunkSamples);
                Span<float> weightSpan = weightSum.AsSpan(0, totalSamples);

                for (int chunkIdx = 0; chunkIdx < totalChunks; chunkIdx++)
                {
                    ct.ThrowIfCancellationRequested();

                    // パディング済み空間での開始位置（実音声空間では -edgeMargin から開始）
                    int paddedStart = chunkIdx * stepSize;
                    if (paddedStart >= paddedTotal - edgeMargin && chunkIdx > 0) break;

                    // 最後のチャンクが終端を超える場合は後ろ合わせにシフトして余計なパディングを減らす
                    if (paddedStart + chunkSamples > paddedTotal && paddedTotal >= chunkSamples)
                    {
                        paddedStart = paddedTotal - chunkSamples;
                    }

                    // 1. Reflect Padding 付きで入力テンソルへコピー（境界内区間は一括コピー）
                    int srcBase = paddedStart - edgeMargin;
                    int leftPad = Math.Clamp(-srcBase, 0, chunkSamples);
                    int rightStart = Math.Clamp(totalSamples - srcBase, leftPad, chunkSamples);

                    for (int i = 0; i < leftPad; i++)
                    {
                        int srcIdx = ReflectIndex(srcBase + i, totalSamples);
                        chunkLeft[i] = inLeft[srcIdx];
                        chunkRight[i] = inRight[srcIdx];
                    }

                    int midLen = rightStart - leftPad;
                    if (midLen > 0)
                    {
                        inLeft.Slice(srcBase + leftPad, midLen).CopyTo(chunkLeft.Slice(leftPad, midLen));
                        inRight.Slice(srcBase + leftPad, midLen).CopyTo(chunkRight.Slice(leftPad, midLen));
                    }

                    for (int i = rightStart; i < chunkSamples; i++)
                    {
                        int srcIdx = ReflectIndex(srcBase + i, totalSamples);
                        chunkLeft[i] = inLeft[srcIdx];
                        chunkRight[i] = inRight[srcIdx];
                    }

                    // 2. GPU 推論実行
                    using var results = _session.Run(inputs);
                    Tensor<float> outputTensor = FindOutputTensor(results, _outputName);

                    // 3. マージンを除いた中央の有効区間のみを Overlap-Add
                    int validStartInOrig = paddedStart;
                    int iStart = Math.Max(0, -validStartInOrig);
                    int iEnd = Math.Min(validLen, totalSamples - validStartInOrig);
                    int copyLen = iEnd - iStart;

                    if (copyLen > 0)
                    {
                        int dstStart = validStartInOrig + iStart;
                        int tensorStart = edgeMargin + iStart;
                        ReadOnlySpan<float> winSlice = validWindowSpan.Slice(iStart, copyLen);

                        if (outputTensor is DenseTensor<float> denseOut &&
                            denseOut.Rank == 4 &&
                            denseOut.Dimensions[1] >= stemCount &&
                            denseOut.Dimensions[2] >= 2 &&
                            denseOut.Dimensions[3] == chunkSamples)
                        {
                            // フラット Span で連続メモリアクセスし、4次元インデクサ計算とキャッシュミスを削減
                            ReadOnlySpan<float> flatOut = denseOut.Buffer.Span;
                            int stemStride = 2 * chunkSamples;

                            for (int s = 0; s < stemCount; s++)
                            {
                                int baseOffset = s * stemStride;
                                ReadOnlySpan<float> srcL = flatOut.Slice(baseOffset + tensorStart, copyLen);
                                ReadOnlySpan<float> srcR = flatOut.Slice(baseOffset + chunkSamples + tensorStart, copyLen);
                                Span<float> dstL = accumLeft[s].AsSpan(dstStart, copyLen);
                                Span<float> dstR = accumRight[s].AsSpan(dstStart, copyLen);

                                for (int j = 0; j < copyLen; j++)
                                {
                                    float w = winSlice[j];
                                    dstL[j] += srcL[j] * w;
                                    dstR[j] += srcR[j] * w;
                                }
                            }
                        }
                        else
                        {
                            for (int s = 0; s < stemCount; s++)
                            {
                                Span<float> dstL = accumLeft[s].AsSpan(dstStart, copyLen);
                                Span<float> dstR = accumRight[s].AsSpan(dstStart, copyLen);

                                for (int j = 0; j < copyLen; j++)
                                {
                                    int tensorIdx = tensorStart + j;
                                    float w = winSlice[j];
                                    dstL[j] += outputTensor[0, s, 0, tensorIdx] * w;
                                    dstR[j] += outputTensor[0, s, 1, tensorIdx] * w;
                                }
                            }
                        }

                        Span<float> wDst = weightSpan.Slice(dstStart, copyLen);
                        for (int j = 0; j < copyLen; j++)
                        {
                            wDst[j] += winSlice[j];
                        }
                    }

                    progress?.Report((double)(chunkIdx + 1) / totalChunks);

                    if (paddedStart + chunkSamples >= paddedTotal) break;
                }

                // 4. 重み正規化
                var outputMap = new Dictionary<string, AudioBuffer>(stemCount);
                for (int s = 0; s < stemCount; s++)
                {
                    ct.ThrowIfCancellationRequested();

                    Span<float> dstL = accumLeft[s].AsSpan(0, totalSamples);
                    Span<float> dstR = accumRight[s].AsSpan(0, totalSamples);
                    for (int i = 0; i < totalSamples; i++)
                    {
                        float w = weightSpan[i];
                        if (w > 1e-6f)
                        {
                            dstL[i] /= w;
                            dstR[i] /= w;
                        }
                    }
                    outputMap[stemNames[s]] = new AudioBuffer(accumLeft[s], accumRight[s], input.SampleRate);
                }

                return outputMap;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(chunkData);
                ArrayPool<float>.Shared.Return(validWindow);
                ArrayPool<float>.Shared.Return(weightSum);
            }
        }, ct);
    }

    private static Tensor<float> FindOutputTensor(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results, string outputName)
    {
        foreach (var r in results)
        {
            if (r.Name == outputName)
            {
                return r.AsTensor<float>();
            }
        }
        throw new InvalidOperationException($"出力テンソル '{outputName}' が見つかりませんでした。");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ReflectIndex(int idx, int length)
    {
        if (length <= 1) return 0;
        while (idx < 0 || idx >= length)
        {
            if (idx < 0) idx = -idx;
            if (idx >= length) idx = 2 * length - 2 - idx;
        }
        return idx;
    }

    private static void FillSmoothWindow(Span<float> window)
    {
        int length = window.Length;
        for (int i = 0; i < length; i++)
        {
            float t = length > 1 ? (float)i / (length - 1) : 0f;
            // Tukey / Hann ベースの滑らかな窓（中央が平坦で両端が0へ滑らかに減衰）
            window[i] = 0.5f * (1.0f - MathF.Cos(2.0f * MathF.PI * t)) + 1e-3f;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _session.Dispose();
    }
}