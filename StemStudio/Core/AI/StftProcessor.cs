using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace StemStudio.Core.AI;

/// <summary>
/// PyTorch (<c>torch.stft</c> / <c>torch.istft</c>) 互換の複素 STFT / iSTFT プロセッサ。
/// <c>io_mode == "stft_complex"</c> の ONNX モデル（RoFormer / SCNet 等）向けに、
/// 周期 Hann 窓・<c>center=true</c>・<c>reflect</c> パディングおよび COLA 正規化を double 精度 FFT で実行する。
/// </summary>
public sealed class StftProcessor
{
    private const double ColaEpsilon = 1e-11;

    private readonly double[] _window;
    private readonly double[] _windowSquared;
    private readonly double _forwardScale;
    private readonly double _inverseScale;
    private readonly bool _isPowerOfTwo;

    // Radix-2 FFT 用事前計算テーブル
    private readonly int[]? _bitReverse;
    private readonly double[]? _twiddleCos;
    private readonly double[]? _twiddleSin;

    // 非 2 の冪乗向け Bluestein FFT 用事前計算テーブル
    private readonly int _bluesteinSize;
    private readonly int[]? _bluesteinBitReverse;
    private readonly double[]? _bluesteinTwiddleCos;
    private readonly double[]? _bluesteinTwiddleSin;
    private readonly double[]? _chirpReal;
    private readonly double[]? _chirpImag;
    private readonly double[]? _chirpFftReal;
    private readonly double[]? _chirpFftImag;

    public int NFft { get; }
    public int HopLength { get; }
    public int WinLength { get; }
    public bool Center { get; }
    public string PadMode { get; }
    public bool Normalized { get; }
    public int FreqBins => NFft / 2 + 1;

    public StftProcessor(StftMetadata metadata)
        : this(
            nFft: metadata.NFft,
            hopLength: metadata.HopLength,
            winLength: metadata.WinLength,
            windowName: metadata.Window,
            center: metadata.Center,
            padMode: metadata.PadMode,
            normalized: metadata.Normalized)
    {
    }

    public StftProcessor(
        int nFft = 2048,
        int hopLength = 441,
        int winLength = 2048,
        string windowName = "hann",
        bool center = true,
        string padMode = "reflect",
        bool normalized = false)
    {
        if (nFft < 2)
            throw new ArgumentOutOfRangeException(nameof(nFft), "n_fft は 2 以上である必要があります。");
        if (hopLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(hopLength), "hop_length は正の整数である必要があります。");
        if (winLength <= 0 || winLength > nFft)
            throw new ArgumentOutOfRangeException(nameof(winLength), "win_length は 1 以上 n_fft 以下である必要があります。");

        NFft = nFft;
        HopLength = hopLength;
        WinLength = winLength;
        Center = center;
        PadMode = string.IsNullOrWhiteSpace(padMode) ? "reflect" : padMode;
        Normalized = normalized;

        _window = BuildCenteredWindow(nFft, winLength, windowName);
        _windowSquared = new double[nFft];
        for (int i = 0; i < nFft; i++)
        {
            _windowSquared[i] = _window[i] * _window[i];
        }

        _forwardScale = normalized ? 1.0 / Math.Sqrt(nFft) : 1.0;
        _inverseScale = normalized ? 1.0 / Math.Sqrt(nFft) : 1.0 / nFft;

        _isPowerOfTwo = BitOperations.IsPow2(nFft);
        if (_isPowerOfTwo)
        {
            BuildRadix2Tables(nFft, out _bitReverse, out _twiddleCos, out _twiddleSin);
        }
        else
        {
            _bluesteinSize = (int)BitOperations.RoundUpToPowerOf2((uint)(2 * nFft - 1));
            BuildRadix2Tables(_bluesteinSize, out _bluesteinBitReverse, out _bluesteinTwiddleCos, out _bluesteinTwiddleSin);
            BuildBluesteinChirpTables(
                nFft,
                _bluesteinSize,
                _bluesteinBitReverse,
                _bluesteinTwiddleCos,
                _bluesteinTwiddleSin,
                out _chirpReal,
                out _chirpImag,
                out _chirpFftReal,
                out _chirpFftImag);
        }
    }

    /// <summary>
    /// 指定された入力サンプル長に対する STFT フレーム数を計算する。
    /// </summary>
    public int GetFrameCount(int sampleLength)
    {
        if (sampleLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleLength), "sampleLength は正の整数である必要があります。");

        int paddedLength = Center ? sampleLength + NFft : sampleLength;
        if (paddedLength < NFft)
            throw new ArgumentException($"パディング後の長さ ({paddedLength}) が n_fft ({NFft}) 未満です。", nameof(sampleLength));

        return (paddedLength - NFft) / HopLength + 1;
    }

    /// <summary>
    /// 多チャンネル（Planar）波形に対して複素 STFT を実行する。
    /// </summary>
    /// <param name="planarWaveform">
    /// [channels * sampleLength] の Planar 波形配列。
    /// </param>
    /// <param name="channels">チャンネル数（通常 2）。</param>
    /// <param name="sampleLength">1 チャンネルあたりのサンプル数。</param>
    /// <param name="numFrames">出力フレーム数。</param>
    /// <returns>
    /// 形状 [channels, FreqBins, numFrames, 2]（末尾 2 は Real / Imag）のフラット配列。
    /// </returns>
    public float[] Forward(ReadOnlySpan<float> planarWaveform, int channels, int sampleLength, out int numFrames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (planarWaveform.Length < channels * sampleLength)
            throw new ArgumentException("入力波形バッファ長が channels * sampleLength に足りません。", nameof(planarWaveform));

        numFrames = GetFrameCount(sampleLength);
        int freqBins = FreqBins;
        var output = new float[channels * freqBins * numFrames * 2];

        Forward(planarWaveform, channels, sampleLength, output, out _);
        return output;
    }

    /// <summary>
    /// 多チャンネル（Planar）波形に対して複素 STFT を実行し、既存の出力バッファへ書き込む。
    /// 出力形状は [channels, FreqBins, numFrames, 2]（Real / Imag）。
    /// </summary>
    public void Forward(
        ReadOnlySpan<float> planarWaveform,
        int channels,
        int sampleLength,
        Span<float> outputSpec,
        out int numFrames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (planarWaveform.Length < channels * sampleLength)
            throw new ArgumentException("入力波形バッファ長が channels * sampleLength に足りません。", nameof(planarWaveform));

        numFrames = GetFrameCount(sampleLength);
        int freqBins = FreqBins;
        int requiredOutputLength = channels * freqBins * numFrames * 2;
        if (outputSpec.Length < requiredOutputLength)
            throw new ArgumentException($"出力スペクトログラムバッファ長が不足しています（必要: {requiredOutputLength}）。", nameof(outputSpec));

        int pad = Center ? NFft / 2 : 0;
        int paddedLength = sampleLength + pad * 2;
        bool useReflect = string.Equals(PadMode, "reflect", StringComparison.OrdinalIgnoreCase);

        double[] paddedSignal = ArrayPool<double>.Shared.Rent(paddedLength);
        double[] fftReal = ArrayPool<double>.Shared.Rent(NFft);
        double[] fftImag = ArrayPool<double>.Shared.Rent(NFft);

        try
        {
            int channelStride = freqBins * numFrames * 2;
            int frameStride = numFrames * 2;

            for (int ch = 0; ch < channels; ch++)
            {
                ReadOnlySpan<float> chIn = planarWaveform.Slice(ch * sampleLength, sampleLength);
                FillPaddedSignal(chIn, paddedSignal.AsSpan(0, paddedLength), pad, useReflect);

                int chOffset = ch * channelStride;

                for (int t = 0; t < numFrames; t++)
                {
                    int frameStart = t * HopLength;
                    for (int n = 0; n < NFft; n++)
                    {
                        fftReal[n] = paddedSignal[frameStart + n] * _window[n];
                        fftImag[n] = 0.0;
                    }

                    Transform(fftReal, fftImag, inverse: false);

                    int tOffset = t * 2;
                    double scale = _forwardScale;
                    for (int f = 0; f < freqBins; f++)
                    {
                        int outIdx = chOffset + f * frameStride + tOffset;
                        outputSpec[outIdx] = (float)(fftReal[f] * scale);
                        outputSpec[outIdx + 1] = (float)(fftImag[f] * scale);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(fftImag);
            ArrayPool<double>.Shared.Return(fftReal);
            ArrayPool<double>.Shared.Return(paddedSignal);
        }
    }

    /// <summary>
    /// 複素スペクトログラム（形状 [channels, FreqBins, numFrames, 2]）から多チャンネル Planar 波形を復元する。
    /// </summary>
    public float[] Inverse(
        ReadOnlySpan<float> spectrogram,
        int channels,
        int numFrames,
        int? expectedLength = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numFrames);

        int paddedLength = NFft + (numFrames - 1) * HopLength;
        int trim = Center ? NFft / 2 : 0;
        int outputLength = expectedLength ?? Math.Max(0, paddedLength - trim * 2);

        var output = new float[channels * outputLength];
        Inverse(spectrogram, channels, numFrames, output, outputLength);
        return output;
    }

    /// <summary>
    /// 複素スペクトログラム（形状 [channels, FreqBins, numFrames, 2]）から多チャンネル Planar 波形を復元し、
    /// 既存の出力バッファへ書き込む。
    /// </summary>
    public void Inverse(
        ReadOnlySpan<float> spectrogram,
        int channels,
        int numFrames,
        Span<float> outputWaveform,
        int outputLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numFrames);
        ArgumentOutOfRangeException.ThrowIfNegative(outputLength);

        int freqBins = FreqBins;
        int requiredSpecLen = channels * freqBins * numFrames * 2;
        if (spectrogram.Length < requiredSpecLen)
            throw new ArgumentException($"入力スペクトログラム長が不足しています（必要: {requiredSpecLen}）。", nameof(spectrogram));
        if (outputWaveform.Length < channels * outputLength)
            throw new ArgumentException($"出力波形バッファ長が不足しています（必要: {channels * outputLength}）。", nameof(outputWaveform));

        int paddedLength = NFft + (numFrames - 1) * HopLength;
        int trim = Center ? NFft / 2 : 0;

        double[] olaBuffer = ArrayPool<double>.Shared.Rent(paddedLength);
        double[] winSqSum = ArrayPool<double>.Shared.Rent(paddedLength);
        double[] fftReal = ArrayPool<double>.Shared.Rent(NFft);
        double[] fftImag = ArrayPool<double>.Shared.Rent(NFft);

        try
        {
            // 窓二乗和（COLA 係数）は全チャンネル共通のため 1 度だけ計算
            winSqSum.AsSpan(0, paddedLength).Clear();
            for (int t = 0; t < numFrames; t++)
            {
                int frameStart = t * HopLength;
                for (int n = 0; n < NFft; n++)
                {
                    winSqSum[frameStart + n] += _windowSquared[n];
                }
            }

            int channelStride = freqBins * numFrames * 2;
            int frameStride = numFrames * 2;
            int nyquistExclusive = (NFft % 2 == 0) ? freqBins - 1 : freqBins;
            double invScale = _inverseScale;

            for (int ch = 0; ch < channels; ch++)
            {
                olaBuffer.AsSpan(0, paddedLength).Clear();
                int chOffset = ch * channelStride;

                for (int t = 0; t < numFrames; t++)
                {
                    int tOffset = t * 2;

                    // 0..FreqBins-1 をセット
                    for (int f = 0; f < freqBins; f++)
                    {
                        int specIdx = chOffset + f * frameStride + tOffset;
                        fftReal[f] = spectrogram[specIdx];
                        fftImag[f] = spectrogram[specIdx + 1];
                    }

                    // エルミート対称性により負の周波数成分を復元: X[N - k] = conj(X[k])
                    for (int f = 1; f < nyquistExclusive; f++)
                    {
                        fftReal[NFft - f] = fftReal[f];
                        fftImag[NFft - f] = -fftImag[f];
                    }

                    // 逆 FFT（Transform は非正規化の逆変換を返すため invScale を乗算）
                    Transform(fftReal, fftImag, inverse: true);

                    int frameStart = t * HopLength;
                    for (int n = 0; n < NFft; n++)
                    {
                        olaBuffer[frameStart + n] += (fftReal[n] * invScale) * _window[n];
                    }
                }

                // COLA 正規化 + 両端トリム
                Span<float> dstCh = outputWaveform.Slice(ch * outputLength, outputLength);
                int available = Math.Max(0, paddedLength - trim);
                int copyLen = Math.Min(outputLength, available);

                for (int i = 0; i < copyLen; i++)
                {
                    int srcIdx = trim + i;
                    double denom = winSqSum[srcIdx];
                    dstCh[i] = denom > ColaEpsilon
                        ? (float)(olaBuffer[srcIdx] / denom)
                        : 0f;
                }

                if (copyLen < outputLength)
                {
                    dstCh.Slice(copyLen).Clear();
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(fftImag);
            ArrayPool<double>.Shared.Return(fftReal);
            ArrayPool<double>.Shared.Return(winSqSum);
            ArrayPool<double>.Shared.Return(olaBuffer);
        }
    }

    /// <summary>
    /// STFT → iSTFT の往復（Round-trip）精度を検証し、最大絶対誤差と SNR (dB) を返す。
    /// 仕様要件: MaxAbsError &lt; 1e-5, SNR &gt; 100 dB。
    /// </summary>
    public (float MaxAbsError, double SnrDb) VerifyRoundTrip(int sampleLength = 44100, int channels = 2)
    {
        var input = new float[channels * sampleLength];
        // 複数周波数の合成波 + 擬似ノイズで広帯域信号を生成
        var rng = new Random(42);
        for (int ch = 0; ch < channels; ch++)
        {
            int offset = ch * sampleLength;
            double phaseOffset = ch * 0.7;
            for (int i = 0; i < sampleLength; i++)
            {
                double t = i / 44100.0;
                double sig = 0.4 * Math.Sin(2.0 * Math.PI * 110.0 * t + phaseOffset)
                           + 0.3 * Math.Sin(2.0 * Math.PI * 440.0 * t)
                           + 0.2 * Math.Sin(2.0 * Math.PI * 3520.0 * t)
                           + 0.1 * (rng.NextDouble() * 2.0 - 1.0);
                input[offset + i] = (float)sig;
            }
        }

        float[] spec = Forward(input, channels, sampleLength, out int numFrames);
        float[] reconstructed = Inverse(spec, channels, numFrames, sampleLength);

        float maxAbsError = 0f;
        double signalPower = 0.0;
        double noisePower = 0.0;

        for (int i = 0; i < input.Length; i++)
        {
            double s = input[i];
            double err = s - reconstructed[i];
            float absErr = (float)Math.Abs(err);
            if (absErr > maxAbsError)
                maxAbsError = absErr;

            signalPower += s * s;
            noisePower += err * err;
        }

        double snrDb = noisePower > 0.0
            ? 10.0 * Math.Log10(signalPower / noisePower)
            : double.PositiveInfinity;

        return (maxAbsError, snrDb);
    }

    private static double[] BuildCenteredWindow(int nFft, int winLength, string windowName)
    {
        var fullWindow = new double[nFft];
        int leftPad = (nFft - winLength) / 2;

        if (string.Equals(windowName, "hamming", StringComparison.OrdinalIgnoreCase))
        {
            // PyTorch hamming_window(win_length, periodic=True)
            double scale = 2.0 * Math.PI / winLength;
            for (int n = 0; n < winLength; n++)
            {
                fullWindow[leftPad + n] = 0.54 - 0.46 * Math.Cos(scale * n);
            }
        }
        else if (string.Equals(windowName, "rect", StringComparison.OrdinalIgnoreCase) ||
                 string.Equals(windowName, "boxcar", StringComparison.OrdinalIgnoreCase))
        {
            for (int n = 0; n < winLength; n++)
            {
                fullWindow[leftPad + n] = 1.0;
            }
        }
        else
        {
            // 既定: PyTorch hann_window(win_length, periodic=True)
            double scale = 2.0 * Math.PI / winLength;
            for (int n = 0; n < winLength; n++)
            {
                fullWindow[leftPad + n] = 0.5 * (1.0 - Math.Cos(scale * n));
            }
        }

        return fullWindow;
    }

    private static void FillPaddedSignal(
        ReadOnlySpan<float> input,
        Span<double> padded,
        int pad,
        bool useReflect)
    {
        int n = input.Length;
        if (pad == 0)
        {
            for (int i = 0; i < n; i++)
                padded[i] = input[i];
            return;
        }

        if (useReflect)
        {
            for (int i = 0; i < pad; i++)
            {
                padded[i] = input[ChunkedOverlapProcessor.ReflectIndex(i - pad, n)];
            }

            for (int i = 0; i < n; i++)
            {
                padded[pad + i] = input[i];
            }

            for (int i = 0; i < pad; i++)
            {
                padded[pad + n + i] = input[ChunkedOverlapProcessor.ReflectIndex(n + i, n)];
            }
        }
        else
        {
            padded.Slice(0, pad).Clear();
            for (int i = 0; i < n; i++)
            {
                padded[pad + i] = input[i];
            }
            padded.Slice(pad + n, pad).Clear();
        }
    }

    private void Transform(double[] real, double[] imag, bool inverse)
    {
        if (_isPowerOfTwo)
        {
            FftRadix2(real, imag, NFft, _bitReverse!, _twiddleCos!, _twiddleSin!, inverse);
        }
        else
        {
            FftBluestein(real, imag, inverse);
        }
    }

    private static void BuildRadix2Tables(int n, out int[] bitReverse, out double[] twiddleCos, out double[] twiddleSin)
    {
        int bits = BitOperations.Log2((uint)n);
        bitReverse = new int[n];
        for (int i = 0; i < n; i++)
        {
            int rev = 0;
            int x = i;
            for (int b = 0; b < bits; b++)
            {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            bitReverse[i] = rev;
        }

        int half = n / 2;
        twiddleCos = new double[half];
        twiddleSin = new double[half];
        double angleStep = -2.0 * Math.PI / n;
        for (int k = 0; k < half; k++)
        {
            double angle = angleStep * k;
            twiddleCos[k] = Math.Cos(angle);
            twiddleSin[k] = Math.Sin(angle);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FftRadix2(
        double[] real,
        double[] imag,
        int n,
        int[] bitReverse,
        double[] twiddleCos,
        double[] twiddleSin,
        bool inverse)
    {
        // 逆変換は虚部の符号反転で順変換と同一アルゴリズムを共有
        if (inverse)
        {
            for (int i = 0; i < n; i++)
                imag[i] = -imag[i];
        }

        // ビットリバース並べ替え
        for (int i = 0; i < n; i++)
        {
            int j = bitReverse[i];
            if (j > i)
            {
                (real[i], real[j]) = (real[j], real[i]);
                (imag[i], imag[j]) = (imag[j], imag[i]);
            }
        }

        // Cooley-Tukey バタフライ演算
        for (int size = 2; size <= n; size <<= 1)
        {
            int halfSize = size >> 1;
            int tableStep = n / size;

            for (int i = 0; i < n; i += size)
            {
                int k = 0;
                for (int j = i; j < i + halfSize; j++)
                {
                    int partner = j + halfSize;
                    double wr = twiddleCos[k];
                    double wi = twiddleSin[k];

                    double tr = real[partner] * wr - imag[partner] * wi;
                    double ti = real[partner] * wi + imag[partner] * wr;

                    real[partner] = real[j] - tr;
                    imag[partner] = imag[j] - ti;
                    real[j] += tr;
                    imag[j] += ti;

                    k += tableStep;
                }
            }
        }

        if (inverse)
        {
            for (int i = 0; i < n; i++)
                imag[i] = -imag[i];
        }
    }

    private static void BuildBluesteinChirpTables(
        int n,
        int m,
        int[] bitReverse,
        double[] twiddleCos,
        double[] twiddleSin,
        out double[] chirpReal,
        out double[] chirpImag,
        out double[] chirpFftReal,
        out double[] chirpFftImag)
    {
        chirpReal = new double[n];
        chirpImag = new double[n];
        chirpFftReal = new double[m];
        chirpFftImag = new double[m];

        for (int k = 0; k < n; k++)
        {
            long sq = (long)k * k % (2L * n);
            double angle = Math.PI * sq / n;
            chirpReal[k] = Math.Cos(angle);
            chirpImag[k] = -Math.Sin(angle);
        }

        chirpFftReal[0] = chirpReal[0];
        chirpFftImag[0] = -chirpImag[0];
        for (int k = 1; k < n; k++)
        {
            double cr = chirpReal[k];
            double ci = -chirpImag[k];
            chirpFftReal[k] = cr;
            chirpFftImag[k] = ci;
            chirpFftReal[m - k] = cr;
            chirpFftImag[m - k] = ci;
        }

        FftRadix2(chirpFftReal, chirpFftImag, m, bitReverse, twiddleCos, twiddleSin, inverse: false);
    }

    private void FftBluestein(double[] real, double[] imag, bool inverse)
    {
        int n = NFft;
        int m = _bluesteinSize;

        if (inverse)
        {
            for (int i = 0; i < n; i++)
                imag[i] = -imag[i];
        }

        double[] aReal = ArrayPool<double>.Shared.Rent(m);
        double[] aImag = ArrayPool<double>.Shared.Rent(m);

        try
        {
            aReal.AsSpan(0, m).Clear();
            aImag.AsSpan(0, m).Clear();

            double[] cr = _chirpReal!;
            double[] ci = _chirpImag!;
            for (int i = 0; i < n; i++)
            {
                aReal[i] = real[i] * cr[i] - imag[i] * ci[i];
                aImag[i] = real[i] * ci[i] + imag[i] * cr[i];
            }

            FftRadix2(aReal, aImag, m, _bluesteinBitReverse!, _bluesteinTwiddleCos!, _bluesteinTwiddleSin!, inverse: false);

            double[] br = _chirpFftReal!;
            double[] bi = _chirpFftImag!;
            for (int i = 0; i < m; i++)
            {
                double ar = aReal[i];
                double ai = aImag[i];
                aReal[i] = ar * br[i] - ai * bi[i];
                aImag[i] = ar * bi[i] + ai * br[i];
            }

            FftRadix2(aReal, aImag, m, _bluesteinBitReverse!, _bluesteinTwiddleCos!, _bluesteinTwiddleSin!, inverse: true);

            double invM = 1.0 / m;
            for (int i = 0; i < n; i++)
            {
                double xr = aReal[i] * invM;
                double xi = aImag[i] * invM;
                real[i] = xr * cr[i] - xi * ci[i];
                imag[i] = xr * ci[i] + xi * cr[i];
            }

            if (inverse)
            {
                for (int i = 0; i < n; i++)
                    imag[i] = -imag[i];
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(aImag);
            ArrayPool<double>.Shared.Return(aReal);
        }
    }
}

