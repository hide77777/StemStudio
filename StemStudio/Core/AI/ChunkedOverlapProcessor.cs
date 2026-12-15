using System.Buffers;
using System.Runtime.CompilerServices;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using AudioBuffer = StemStudio.Core.Audio.AudioBuffer;

namespace StemStudio.Core.AI;

/// <summary>
/// 1 チャンク分のモデル推論を行うコールバック。
/// </summary>
/// <param name="inputChunk">
/// 入力波形（Planar 形式: [0..chunkSize) が Left、[chunkSize..2*chunkSize) が Right）。
/// </param>
/// <param name="outputChunk">
/// 出力波形（Planar 形式: 各ステム s について [s*2*chunkSize .. +chunkSize) が Left、後半が Right）。
/// </param>
/// <param name="chunkSize">1 チャンクあたりのサンプル数。</param>
/// <param name="stemCount">モデルが直接出力するステム数。</param>
public delegate void ChunkInferenceAction(
    ReadOnlySpan<float> inputChunk,
    Span<float> outputChunk,
    int chunkSize,
    int stemCount);

/// <summary>
/// RoFormer / SCNet 等のチャンク推論モデルで共通利用する、
/// リサンプリング・リフレクトパディング・窓掛け Overlap-Add・残差ステム生成プロセッサ。
/// </summary>
public sealed class ChunkedOverlapProcessor
{
    private const float MinOverlapRatio = 0.10f;
    private const float MaxOverlapRatio = 0.85f;
    private const float MinWeightEpsilon = 1e-8f;

    private readonly ModelMetadata _metadata;

    public ChunkedOverlapProcessor(ModelMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        if (metadata.ChunkSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(metadata), "ChunkSize は正の整数である必要があります。");
        if (metadata.SampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(metadata), "SampleRate は正の整数である必要があります。");
        if (metadata.Stems.Count == 0)
            throw new ArgumentException("Stems には少なくとも 1 つのステム名が必要です。", nameof(metadata));

        _metadata = metadata;
    }

    /// <summary>
    /// 入力オーディオをチャンク分割して推論を実行し、Overlap-Add と必要に応じた残差ステム計算を行って返す。
    /// </summary>
    public Task<Dictionary<string, AudioBuffer>> ProcessAsync(
        AudioBuffer inputAudio,
        SeparationOptions options,
        ChunkInferenceAction inferChunk,
        IProgress<SeparationProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputAudio);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(inferChunk);

        return Task.Run(() => ProcessCore(inputAudio, options, inferChunk, progress, cancellationToken), cancellationToken);
    }

    private Dictionary<string, AudioBuffer> ProcessCore(
        AudioBuffer inputAudio,
        SeparationOptions options,
        ChunkInferenceAction inferChunk,
        IProgress<SeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        if (inputAudio.SampleCount == 0)
            throw new InvalidOperationException("音声データが空です。");

        int originalSampleRate = inputAudio.SampleRate;
        int originalSampleCount = inputAudio.SampleCount;
        int targetSampleRate = _metadata.SampleRate;

        // 1. 必要に応じてモデル規定のサンプルレートへリサンプリング
        AudioBuffer workingInput = originalSampleRate != targetSampleRate
            ? ResampleStereo(inputAudio, targetSampleRate)
            : inputAudio;

        int totalSamples = workingInput.SampleCount;
        int chunkSize = _metadata.ChunkSize;
        List<string> modelStems = _metadata.Stems;
        int modelStemCount = modelStems.Count;

        // 2. 入力正規化（メタデータで有効な場合のみ全体統計で正規化）
        bool useNormalization = _metadata.Normalization is { Enabled: true };
        float normMean = 0f;
        float normStd = 1f;
        float[]? normalizedLeft = null;
        float[]? normalizedRight = null;

        try
        {
            ReadOnlySpan<float> srcLeft;
            ReadOnlySpan<float> srcRight;

            if (useNormalization)
            {
                float eps = _metadata.Normalization!.Epsilon > 0f ? _metadata.Normalization.Epsilon : 1e-8f;
                ComputeGlobalMeanStd(workingInput.Left, workingInput.Right, out normMean, out float rawStd);
                normStd = rawStd + eps;

                normalizedLeft = ArrayPool<float>.Shared.Rent(totalSamples);
                normalizedRight = ArrayPool<float>.Shared.Rent(totalSamples);
                float invStd = 1.0f / normStd;

                for (int i = 0; i < totalSamples; i++)
                {
                    normalizedLeft[i] = (workingInput.Left[i] - normMean) * invStd;
                    normalizedRight[i] = (workingInput.Right[i] - normMean) * invStd;
                }

                srcLeft = normalizedLeft.AsSpan(0, totalSamples);
                srcRight = normalizedRight.AsSpan(0, totalSamples);
            }
            else
            {
                srcLeft = workingInput.Left.AsSpan(0, totalSamples);
                srcRight = workingInput.Right.AsSpan(0, totalSamples);
            }

            // 3. オーバーラップ・ステップ長・パディング長の算出
            float requestedOverlap = options.OverlapRatio > 0f
                ? options.OverlapRatio
                : _metadata.DefaultOverlapRatio;
            float overlapRatio = Math.Clamp(requestedOverlap, MinOverlapRatio, MaxOverlapRatio);
            int stepSize = Math.Max(1, (int)Math.Round(chunkSize * (1.0 - overlapRatio)));

            string windowType = string.IsNullOrWhiteSpace(_metadata.WindowType)
                ? "fade_linear"
                : _metadata.WindowType;
            int padSize = ComputeEdgePadSize(chunkSize, windowType);

            // パディング込みの仮想バッファ長とチャンク開始位置リストを決定
            int paddedTotal = totalSamples + padSize * 2;
            List<int> chunkStarts = BuildChunkStarts(paddedTotal, chunkSize, stepSize);
            int totalChunks = chunkStarts.Count;

            // 4. 蓄積バッファおよび一時バッファの確保（ArrayPool 活用）
            var accumLeft = new float[modelStemCount][];
            var accumRight = new float[modelStemCount][];
            for (int s = 0; s < modelStemCount; s++)
            {
                accumLeft[s] = new float[totalSamples];
                accumRight[s] = new float[totalSamples];
            }

            int inputBufferLength = 2 * chunkSize;
            int outputBufferLength = modelStemCount * 2 * chunkSize;
            float[] windowBuffer = ArrayPool<float>.Shared.Rent(chunkSize);
            float[] weightBuffer = ArrayPool<float>.Shared.Rent(totalSamples);
            float[] chunkInputBuffer = ArrayPool<float>.Shared.Rent(inputBufferLength);
            float[] chunkOutputBuffer = ArrayPool<float>.Shared.Rent(outputBufferLength);

            try
            {
                weightBuffer.AsSpan(0, totalSamples).Clear();
                Span<float> windowSpan = windowBuffer.AsSpan(0, chunkSize);
                FillWindow(windowSpan, windowType);

                Span<float> weightSpan = weightBuffer.AsSpan(0, totalSamples);
                Span<float> chunkInSpan = chunkInputBuffer.AsSpan(0, inputBufferLength);
                Span<float> chunkInLeft = chunkInSpan.Slice(0, chunkSize);
                Span<float> chunkInRight = chunkInSpan.Slice(chunkSize, chunkSize);
                Span<float> chunkOutSpan = chunkOutputBuffer.AsSpan(0, outputBufferLength);

                for (int chunkIdx = 0; chunkIdx < totalChunks; chunkIdx++)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    int paddedStart = chunkStarts[chunkIdx];
                    // 実音声空間（0..totalSamples-1）におけるチャンク先頭インデックス
                    int srcBase = paddedStart - padSize;

                    // 4a. Reflect Padding 付きでチャンク入力を構築
                    CopyWithReflectPadding(srcLeft, chunkInLeft, srcBase);
                    CopyWithReflectPadding(srcRight, chunkInRight, srcBase);

                    // 4b. モデル推論実行（出力バッファは念のためゼロ初期化）
                    chunkOutSpan.Clear();
                    inferChunk(chunkInSpan, chunkOutSpan, chunkSize, modelStemCount);

                    // 4c. 実音声領域に重なる区間のみ窓掛け Overlap-Add
                    int validStartInChunk = Math.Max(0, -srcBase);
                    int validEndInChunk = Math.Min(chunkSize, totalSamples - srcBase);
                    int copyLen = validEndInChunk - validStartInChunk;

                    if (copyLen > 0)
                    {
                        int dstStart = srcBase + validStartInChunk;
                        ReadOnlySpan<float> winSlice = windowSpan.Slice(validStartInChunk, copyLen);
                        int stemStride = 2 * chunkSize;

                        for (int s = 0; s < modelStemCount; s++)
                        {
                            int stemOffset = s * stemStride;
                            ReadOnlySpan<float> outL = chunkOutSpan.Slice(stemOffset + validStartInChunk, copyLen);
                            ReadOnlySpan<float> outR = chunkOutSpan.Slice(stemOffset + chunkSize + validStartInChunk, copyLen);
                            Span<float> dstL = accumLeft[s].AsSpan(dstStart, copyLen);
                            Span<float> dstR = accumRight[s].AsSpan(dstStart, copyLen);

                            for (int i = 0; i < copyLen; i++)
                            {
                                float w = winSlice[i];
                                dstL[i] += outL[i] * w;
                                dstR[i] += outR[i] * w;
                            }
                        }

                        Span<float> wDst = weightSpan.Slice(dstStart, copyLen);
                        for (int i = 0; i < copyLen; i++)
                        {
                            wDst[i] += winSlice[i];
                        }
                    }

                    double pct = Math.Clamp((double)(chunkIdx + 1) / totalChunks * 100.0, 0.0, 100.0);
                    progress?.Report(new SeparationProgress(pct, string.Empty));
                }

                // 5. 重み正規化および入力正規化の逆変換
                for (int s = 0; s < modelStemCount; s++)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    Span<float> dstL = accumLeft[s].AsSpan(0, totalSamples);
                    Span<float> dstR = accumRight[s].AsSpan(0, totalSamples);

                    for (int i = 0; i < totalSamples; i++)
                    {
                        float w = weightSpan[i];
                        if (w > MinWeightEpsilon)
                        {
                            float invW = 1.0f / w;
                            dstL[i] *= invW;
                            dstR[i] *= invW;
                        }
                        else
                        {
                            dstL[i] = 0f;
                            dstR[i] = 0f;
                        }

                        if (useNormalization)
                        {
                            dstL[i] = dstL[i] * normStd + normMean;
                            dstR[i] = dstR[i] * normStd + normMean;
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(chunkOutputBuffer);
                ArrayPool<float>.Shared.Return(chunkInputBuffer);
                ArrayPool<float>.Shared.Return(weightBuffer);
                ArrayPool<float>.Shared.Return(windowBuffer);
            }

            // 6. 要求されたステムの抽出および残差ステム（2-stem モデル向け）計算
            bool filterByRequested = options.RequestedStems is { Count: > 0 };
            var results = new Dictionary<string, AudioBuffer>(StringComparer.OrdinalIgnoreCase);

            for (int s = 0; s < modelStemCount; s++)
            {
                string stemName = modelStems[s];
                if (filterByRequested && !ContainsStem(options.RequestedStems, stemName))
                    continue;

                var stemBuffer = new AudioBuffer(accumLeft[s], accumRight[s], targetSampleRate);
                results[stemName] = originalSampleRate != targetSampleRate
                    ? ResampleStereoToLength(stemBuffer, originalSampleRate, originalSampleCount)
                    : stemBuffer;
            }

            if (_metadata.DeriveResidualStem &&
                !string.IsNullOrWhiteSpace(_metadata.ResidualStemName) &&
                !results.ContainsKey(_metadata.ResidualStemName) &&
                (!filterByRequested || ContainsStem(options.RequestedStems, _metadata.ResidualStemName)))
            {
                cancellationToken.ThrowIfCancellationRequested();

                AudioBuffer residualWorking = ComputeResidual(workingInput, accumLeft, accumRight);
                results[_metadata.ResidualStemName] = originalSampleRate != targetSampleRate
                    ? ResampleStereoToLength(residualWorking, originalSampleRate, originalSampleCount)
                    : residualWorking;
            }

            return results;
        }
        finally
        {
            if (normalizedLeft is not null)
                ArrayPool<float>.Shared.Return(normalizedLeft);
            if (normalizedRight is not null)
                ArrayPool<float>.Shared.Return(normalizedRight);
        }
    }

    /// <summary>
    /// 指定された窓種別に応じた重み窓を <paramref name="window"/> へ書き込む。
    /// </summary>
    public static void FillWindow(Span<float> window, string windowType)
    {
        int length = window.Length;
        if (length == 0) return;
        if (length == 1)
        {
            window[0] = 1.0f;
            return;
        }

        if (string.Equals(windowType, "hann", StringComparison.OrdinalIgnoreCase))
        {
            // 周期 Hann 窓（0..length-1）
            double scale = 2.0 * Math.PI / length;
            for (int i = 0; i < length; i++)
            {
                window[i] = (float)(0.5 * (1.0 - Math.Cos(scale * i)));
            }
            return;
        }

        // 既定: fade_linear（MSST 標準の台形フェード窓: 両端 chunkSize/10 を線形フェード、中央を 1.0）
        int fadeSize = Math.Max(1, length / 10);
        window.Fill(1.0f);

        if (fadeSize == 1)
        {
            window[0] = 0.5f;
            window[length - 1] = 0.5f;
            return;
        }

        float denom = fadeSize - 1;
        for (int i = 0; i < fadeSize; i++)
        {
            float fade = i / denom;
            window[i] = fade;
            window[length - 1 - i] = fade;
        }
    }

    /// <summary>
    /// 窓種別に応じた境界パディング幅を算出する。
    /// </summary>
    public static int ComputeEdgePadSize(int chunkSize, string windowType)
    {
        if (chunkSize <= 1) return 0;

        if (string.Equals(windowType, "hann", StringComparison.OrdinalIgnoreCase))
        {
            // Hann 窓は両端で 0 に落ちるため、先頭・末尾サンプルが十分に非ゼロの領域に収まるよう chunkSize / 4 を確保
            return Math.Max(1, chunkSize / 4);
        }

        // fade_linear は両端 fadeSize = chunkSize / 10 がフェード領域のため、同量をパディング
        return Math.Max(1, chunkSize / 10);
    }

    /// <summary>
    /// 境界反射（Reflect）インデックスを返す（PyTorch pad(mode="reflect") 互換）。
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ReflectIndex(int idx, int length)
    {
        if (length <= 1) return 0;
        while (idx < 0 || idx >= length)
        {
            if (idx < 0) idx = -idx;
            if (idx >= length) idx = 2 * length - 2 - idx;
        }
        return idx;
    }

    /// <summary>
    /// 入力波形から抽出済みステムの総和を差し引いた残差ステム（位相減算）を生成する。
    /// </summary>
    public static AudioBuffer ComputeResidual(
        AudioBuffer input,
        float[][] extractedLeftStems,
        float[][] extractedRightStems)
    {
        int totalSamples = input.SampleCount;
        int stemCount = extractedLeftStems.Length;

        var resLeft = new float[totalSamples];
        var resRight = new float[totalSamples];

        ReadOnlySpan<float> inL = input.Left.AsSpan(0, totalSamples);
        ReadOnlySpan<float> inR = input.Right.AsSpan(0, totalSamples);

        if (stemCount == 1)
        {
            ReadOnlySpan<float> extL = extractedLeftStems[0].AsSpan(0, totalSamples);
            ReadOnlySpan<float> extR = extractedRightStems[0].AsSpan(0, totalSamples);
            for (int i = 0; i < totalSamples; i++)
            {
                resLeft[i] = inL[i] - extL[i];
                resRight[i] = inR[i] - extR[i];
            }
        }
        else
        {
            inL.CopyTo(resLeft);
            inR.CopyTo(resRight);
            for (int s = 0; s < stemCount; s++)
            {
                ReadOnlySpan<float> extL = extractedLeftStems[s].AsSpan(0, totalSamples);
                ReadOnlySpan<float> extR = extractedRightStems[s].AsSpan(0, totalSamples);
                for (int i = 0; i < totalSamples; i++)
                {
                    resLeft[i] -= extL[i];
                    resRight[i] -= extR[i];
                }
            }
        }

        return new AudioBuffer(resLeft, resRight, input.SampleRate);
    }

    private static List<int> BuildChunkStarts(int paddedTotal, int chunkSize, int stepSize)
    {
        var starts = new List<int>();
        if (paddedTotal <= chunkSize)
        {
            starts.Add(0);
            return starts;
        }

        int pos = 0;
        while (pos + chunkSize < paddedTotal)
        {
            starts.Add(pos);
            pos += stepSize;
        }

        int lastStart = paddedTotal - chunkSize;
        if (starts.Count == 0 || starts[^1] != lastStart)
        {
            starts.Add(lastStart);
        }

        return starts;
    }

    private static void CopyWithReflectPadding(ReadOnlySpan<float> source, Span<float> destination, int srcBase)
    {
        int totalSamples = source.Length;
        int chunkSize = destination.Length;

        int leftPad = Math.Clamp(-srcBase, 0, chunkSize);
        int rightStart = Math.Clamp(totalSamples - srcBase, leftPad, chunkSize);

        for (int i = 0; i < leftPad; i++)
        {
            destination[i] = source[ReflectIndex(srcBase + i, totalSamples)];
        }

        int midLen = rightStart - leftPad;
        if (midLen > 0)
        {
            source.Slice(srcBase + leftPad, midLen).CopyTo(destination.Slice(leftPad, midLen));
        }

        for (int i = rightStart; i < chunkSize; i++)
        {
            destination[i] = source[ReflectIndex(srcBase + i, totalSamples)];
        }
    }

    private static void ComputeGlobalMeanStd(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right,
        out float mean,
        out float std)
    {
        int n = left.Length;
        if (n == 0)
        {
            mean = 0f;
            std = 1f;
            return;
        }

        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            sum += left[i] + right[i];
        }

        double totalCount = 2.0 * n;
        double meanD = sum / totalCount;

        double varSum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double dl = left[i] - meanD;
            double dr = right[i] - meanD;
            varSum += dl * dl + dr * dr;
        }

        mean = (float)meanD;
        std = (float)Math.Sqrt(varSum / totalCount);
    }

    private static bool ContainsStem(IReadOnlySet<string> requestedStems, string stemName)
    {
        if (requestedStems.Contains(stemName))
            return true;

        foreach (string requested in requestedStems)
        {
            if (string.Equals(requested, stemName, StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    private static AudioBuffer ResampleStereo(AudioBuffer source, int targetSampleRate)
    {
        int estimatedFrames = (int)Math.Ceiling((double)source.SampleCount * targetSampleRate / source.SampleRate) + 64;
        var provider = new PlanarStereoSampleProvider(source);
        var resampler = new WdlResamplingSampleProvider(provider, targetSampleRate);

        var leftList = new List<float>(estimatedFrames);
        var rightList = new List<float>(estimatedFrames);

        const int blockFrames = 4096;
        float[] buffer = ArrayPool<float>.Shared.Rent(blockFrames * 2);
        try
        {
            int samplesRead;
            while ((samplesRead = resampler.Read(buffer.AsSpan(0, blockFrames * 2))) > 0)
            {
                int frames = samplesRead / 2;
                for (int i = 0; i < frames; i++)
                {
                    leftList.Add(buffer[i * 2]);
                    rightList.Add(buffer[i * 2 + 1]);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }

        return new AudioBuffer(leftList.ToArray(), rightList.ToArray(), targetSampleRate);
    }

    private static AudioBuffer ResampleStereoToLength(AudioBuffer source, int targetSampleRate, int exactSampleCount)
    {
        AudioBuffer resampled = ResampleStereo(source, targetSampleRate);
        if (resampled.SampleCount == exactSampleCount)
            return resampled;

        var left = new float[exactSampleCount];
        var right = new float[exactSampleCount];
        int copyLen = Math.Min(exactSampleCount, resampled.SampleCount);
        resampled.Left.AsSpan(0, copyLen).CopyTo(left);
        resampled.Right.AsSpan(0, copyLen).CopyTo(right);

        return new AudioBuffer(left, right, targetSampleRate);
    }

    /// <summary>
    /// Planar 形式の AudioBuffer を NAudio のインターリーブ ISampleProvider として供給する軽量アダプタ。
    /// </summary>
    private sealed class PlanarStereoSampleProvider(AudioBuffer source) : ISampleProvider
    {
        private int _position;

        public WaveFormat WaveFormat { get; } = WaveFormat.CreateIeeeFloatWaveFormat(source.SampleRate, 2);

        public int Read(Span<float> buffer)
        {
            int requestedFrames = buffer.Length / 2;
            int remainingFrames = source.SampleCount - _position;
            int framesToCopy = Math.Min(requestedFrames, remainingFrames);
            if (framesToCopy <= 0)
                return 0;

            ReadOnlySpan<float> srcL = source.Left.AsSpan(_position, framesToCopy);
            ReadOnlySpan<float> srcR = source.Right.AsSpan(_position, framesToCopy);

            for (int i = 0; i < framesToCopy; i++)
            {
                buffer[i * 2] = srcL[i];
                buffer[i * 2 + 1] = srcR[i];
            }

            _position += framesToCopy;
            return framesToCopy * 2;
        }
    }
}

