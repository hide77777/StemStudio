using System.Runtime.CompilerServices;
using StemStudio.Core.Audio;

namespace StemStudio.Core.DSP;

/// <summary>
/// 曲ごとのベース音響特性の解析結果および DSP パラメータ
/// </summary>
public sealed class BassDspParameters
{
    public double LowEndDb { get; set; } = 1.0;        // 65Hz 付近（4弦開放の太さ: -4.0 〜 +6.0 dB）
    public double HighPosDb { get; set; } = 4.5;       // 225Hz & 480Hz（12F以上の音程: 0.0 〜 +8.0 dB）
    public double AttackDb { get; set; } = 5.0;        // 1350Hz（ピッキング輪郭: 0.0 〜 +8.0 dB）
    public double DenseBoostDb { get; set; } = 6.0;    // 密集パート(2:48等)の自動持ち上げ上限 (0.0 〜 +10.0 dB)
    public float ReverbReduceRatio { get; set; } = 0.25f; // Side成分(残響)の抑制率 (0.0 〜 0.65)
    public string AnalysisSummary { get; set; } = "未解析";
}

/// <summary>
/// AI 分離直後の生ベース波形を自動解析し、楽曲ごとの特性に合わせて動的に最適化する DSP エンジン
/// </summary>
public static class BassClarityProcessor
{
    /// <summary>
    /// 生のベース波形をスキャンし、曲ごとの最適な DSP パラメータを自動算出する
    /// </summary>
    public static BassDspParameters Analyze(AudioBuffer rawBass)
    {
        int n = rawBass.SampleCount;
        int sr = rawBass.SampleRate;
        if (n == 0) return new BassDspParameters();

        // 帯域分割フィルターで曲ごとのエネルギー分布とステレオ残響を測定
        var lowLp = BiquadFilter.CreateLowPass(sr, 130.0f, 0.707f);
        var midHp = BiquadFilter.CreateHighPass(sr, 130.0f, 0.707f);
        var midLp = BiquadFilter.CreateLowPass(sr, 650.0f, 0.707f);
        var highHp = BiquadFilter.CreateHighPass(sr, 650.0f, 0.707f);

        double lowSq = 0.0;
        double midSq = 0.0;
        double highSq = 0.0;
        double midChannelSq = 0.0;
        double sideChannelSq = 0.0;

        // 短時間窓（約0.4秒）ごとの音量ばらつき（密集パートでの音量落ち込み度）を計測
        int windowSamples = Math.Max(1, (int)(sr * 0.4));
        var windowRmsList = new List<float>(n / windowSamples + 1);
        double winSq = 0.0;
        int winCount = 0;

        ReadOnlySpan<float> srcLeft = rawBass.Left.AsSpan(0, n);
        ReadOnlySpan<float> srcRight = rawBass.Right.AsSpan(0, n);

        for (int i = 0; i < n; i++)
        {
            float l = srcLeft[i];
            float r = srcRight[i];
            float mono = 0.5f * (l + r);
            float side = 0.5f * (l - r);

            midChannelSq += (double)mono * mono;
            sideChannelSq += (double)side * side;

            float low = lowLp.Process(mono);
            float mid = midLp.Process(midHp.Process(mono));
            float high = highHp.Process(mono);

            lowSq += (double)low * low;
            midSq += (double)mid * mid;
            highSq += (double)high * high;

            winSq += (double)mono * mono;
            winCount++;
            if (winCount >= windowSamples)
            {
                float wRms = MathF.Sqrt((float)(winSq / winCount));
                if (wRms > 0.005f) windowRmsList.Add(wRms); // 無音区間を除外
                winSq = 0.0;
                winCount = 0;
            }
        }

        double totalBandSq = Math.Max(lowSq + midSq + highSq, 1e-12);
        double lowRatio = lowSq / totalBandSq;     // 低域(30-130Hz)の占有率
        double midRatio = midSq / totalBandSq;     // ハイポジ(130-650Hz)の占有率
        double highRatio = highSq / totalBandSq;   // アタック(650Hz+)の占有率

        // 1. ローエンド自動調整（低域がすでに強い曲はマイナス補正して4弦開放の潰れを防止）
        // 基準: lowRatio が 0.65 前後なら +0.5dB、0.80 以上と低音過多なら -2.0dB、0.45 以下なら +3.5dB
        double autoLowDb = Math.Clamp(Math.Round((0.68 - lowRatio) * 14.0, 1), -3.5, 5.5);

        // 2. ハイポジション自動調整（130-650Hz が薄い曲ほど強く持ち上げる）
        double autoHighPosDb = Math.Clamp(Math.Round((0.32 - midRatio) * 18.0 + 3.8, 1), 1.0, 7.5);

        // 3. ピッキングアタック自動調整（高域成分が少ない指弾き・丸い音色ほど輪郭を補う）
        double autoAttackDb = Math.Clamp(Math.Round((0.12 - highRatio) * 35.0 + 4.5, 1), 1.5, 7.5);

        // 4. 密集パート落ち込み度解析（上位25%音量と下位25%音量の差が大きい曲ほど強く補償）
        double autoDenseBoostDb = 5.5;
        if (windowRmsList.Count >= 8)
        {
            windowRmsList.Sort();
            float p25 = windowRmsList[windowRmsList.Count / 4];
            float p75 = windowRmsList[(windowRmsList.Count * 3) / 4];
            float dynamicDropDb = 20.0f * MathF.Log10(MathF.Max(p75 / MathF.Max(p25, 1e-5f), 1.0f));
            autoDenseBoostDb = Math.Clamp(Math.Round(dynamicDropDb * 0.85, 1), 2.5, 9.5);
        }

        // 5. リバーブ・残響抑制率（Side成分比が高い曲ほどセンターにフォーカスして輪郭を鮮明化）
        float sideRatio = (float)Math.Sqrt(sideChannelSq / Math.Max(midChannelSq, 1e-12));
        float reverbReduce = Math.Clamp(sideRatio * 1.4f, 0.10f, 0.60f);

        string lowDesc = autoLowDb < 0 ? $"低域抑制({autoLowDb:+0.0;-0.0}dB)" : $"低域({autoLowDb:+0.0}dB)";
        string summary = $"自動解析完了: {lowDesc} / ハイポジ({autoHighPosDb:+0.0}dB) / アタック({autoAttackDb:+0.0}dB) / 密集補償({autoDenseBoostDb:+0.0}dB)";

        return new BassDspParameters
        {
            LowEndDb = autoLowDb,
            HighPosDb = autoHighPosDb,
            AttackDb = autoAttackDb,
            DenseBoostDb = autoDenseBoostDb,
            ReverbReduceRatio = reverbReduce,
            AnalysisSummary = summary
        };
    }

    public static AudioBuffer Process(AudioBuffer input, BassDspParameters? parameters = null)
    {
        int n = input.SampleCount;
        int sr = input.SampleRate;
        if (n == 0) return input;

        parameters ??= Analyze(input);

        var left = new float[n];
        var right = new float[n];

        // 0. Mid/Side リバーブ抑制（空間系エフェクトや他楽器のステレオ漏れを軽減し、センターの芯を抽出）
        float sideKeep = 1.0f - Math.Clamp(parameters.ReverbReduceRatio, 0.0f, 0.75f);

        // 1. サブソニックカット (26Hz High-Pass) : 4弦開放 (E1/Eb1/D1) を削らず超低域ノイズのみカット
        var hpfL = BiquadFilter.CreateHighPass(sr, 26.0f, 0.707f);
        var hpfR = BiquadFilter.CreateHighPass(sr, 26.0f, 0.707f);

        // 2. ローエンド適応 EQ (65Hz Peaking) : 解析結果またはユーザー調整値を使用
        float lowGainDb = (float)Math.Clamp(parameters.LowEndDb, -6.0, 8.0);
        var lowEndEqL = BiquadFilter.CreatePeaking(sr, 65.0f, 1.0f, lowGainDb);
        var lowEndEqR = BiquadFilter.CreatePeaking(sr, 65.0f, 1.0f, lowGainDb);

        // 3. ハイポジション基音ブースト (225Hz Peaking, Q=0.95)
        float highPosGainDb = (float)Math.Clamp(parameters.HighPosDb, -3.0, 10.0);
        var highPosFundL = BiquadFilter.CreatePeaking(sr, 225.0f, 0.95f, highPosGainDb);
        var highPosFundR = BiquadFilter.CreatePeaking(sr, 225.0f, 0.95f, highPosGainDb);

        // 4. ハイポジション第2倍音ブースト (480Hz Peaking, Q=1.3)
        var highPosHarmL = BiquadFilter.CreatePeaking(sr, 480.0f, 1.3f, highPosGainDb * 0.8f);
        var highPosHarmR = BiquadFilter.CreatePeaking(sr, 480.0f, 1.3f, highPosGainDb * 0.8f);

        // 5. ピッキング＆フレット輪郭ブースト (1350Hz Peaking, Q=1.3)
        float attackGainDb = (float)Math.Clamp(parameters.AttackDb, -3.0, 10.0);
        var attackEqL = BiquadFilter.CreatePeaking(sr, 1350.0f, 1.3f, attackGainDb);
        var attackEqR = BiquadFilter.CreatePeaking(sr, 1350.0f, 1.3f, attackGainDb);

        // 6. 高域ノイズ抑制 (4500Hz Low-Pass)
        var lpfL = BiquadFilter.CreateLowPass(sr, 4500.0f, 0.707f);
        var lpfR = BiquadFilter.CreateLowPass(sr, 4500.0f, 0.707f);

        // 7. ハーモニック・エキサイター (140Hz〜1100Hz の中高域のみ。低音を通さず4弦開放の潰れを防止)
        var excHpL = BiquadFilter.CreateHighPass(sr, 140.0f, 0.707f);
        var excHpR = BiquadFilter.CreateHighPass(sr, 140.0f, 0.707f);
        var excLpL = BiquadFilter.CreateLowPass(sr, 1100.0f, 0.707f);
        var excLpR = BiquadFilter.CreateLowPass(sr, 1100.0f, 0.707f);

        ReadOnlySpan<float> srcLeft = input.Left.AsSpan(0, n);
        ReadOnlySpan<float> srcRight = input.Right.AsSpan(0, n);
        Span<float> dstLeft = left.AsSpan(0, n);
        Span<float> dstRight = right.AsSpan(0, n);

        // Mid/Side 抑制と EQ・エキサイター・LPF を単一パスで処理し中間読み書きを削減
        for (int i = 0; i < n; i++)
        {
            float inL = srcLeft[i];
            float inR = srcRight[i];
            float mid = 0.5f * (inL + inR);
            float side = 0.5f * (inL - inR) * sideKeep;

            float l = hpfL.Process(mid + side);
            float r = hpfR.Process(mid - side);

            l = lowEndEqL.Process(l);
            r = lowEndEqR.Process(r);

            l = highPosFundL.Process(l);
            r = highPosFundR.Process(r);

            l = highPosHarmL.Process(l);
            r = highPosHarmR.Process(r);

            l = attackEqL.Process(l);
            r = attackEqR.Process(r);

            float bandL = excLpL.Process(excHpL.Process(l));
            float bandR = excLpR.Process(excHpR.Process(r));

            float satL = MathF.Tanh(bandL * 2.4f) - bandL;
            float satR = MathF.Tanh(bandR * 2.4f) - bandR;

            dstLeft[i] = lpfL.Process(l + satL * 0.30f);
            dstRight[i] = lpfR.Process(r + satR * 0.30f);
        }

        // 8. トランジェント通過型 2バンド独立コンプレッサー (クロスオーバー 140Hz)
        ApplyTwoBandBassCompressor(dstLeft, dstRight, sr, (float)parameters.HighPosDb);

        // 9. 短時間窓オートレベラー (激しい演奏区間 2:48 等の音量落ち込みを自動補償)
        ApplyShortTermAutoLeveler(dstLeft, dstRight, sr, (float)parameters.DenseBoostDb);

        // 10. 最終ピーク保護付きラウドネス正規化
        ApplySmartLoudnessBoost(dstLeft, dstRight);

        return new AudioBuffer(left, right, sr);
    }

    private static void ApplyTwoBandBassCompressor(Span<float> left, Span<float> right, int sampleRate, float highPosDb)
    {
        int n = left.Length;
        const float crossoverFreq = 140.0f;

        var lowLp1L = BiquadFilter.CreateLowPass(sampleRate, crossoverFreq, 0.707f);
        var lowLp2L = BiquadFilter.CreateLowPass(sampleRate, crossoverFreq, 0.707f);
        var lowLp1R = BiquadFilter.CreateLowPass(sampleRate, crossoverFreq, 0.707f);
        var lowLp2R = BiquadFilter.CreateLowPass(sampleRate, crossoverFreq, 0.707f);

        var highHp1L = BiquadFilter.CreateHighPass(sampleRate, crossoverFreq, 0.707f);
        var highHp2L = BiquadFilter.CreateHighPass(sampleRate, crossoverFreq, 0.707f);
        var highHp1R = BiquadFilter.CreateHighPass(sampleRate, crossoverFreq, 0.707f);
        var highHp2R = BiquadFilter.CreateHighPass(sampleRate, crossoverFreq, 0.707f);

        // ローバンド（140Hz以下）：4弦開放の潰れを防ぐため緩やかな圧縮＆遅めアタック(24ms)
        float lowThreshDb = -18.5f;
        float lowRatio = 2.2f;
        float lowSlope = 1.0f - 1.0f / lowRatio;
        float lowAttack = MathF.Exp(-1.0f / (0.024f * sampleRate));
        float lowAttackInv = 1.0f - lowAttack;
        float lowRelease = MathF.Exp(-1.0f / (0.130f * sampleRate));
        float lowReleaseInv = 1.0f - lowRelease;
        float lowMakeup = DbToLinear(1.0f);
        float lowEnv = 0.0f;

        // ハイバンド（140Hz以上）：アタック 20ms でピッキング打撃を通過させ、サステインを持ち上げる
        float highThreshDb = -29.0f;
        float highRatio = 3.8f;
        float highSlope = 1.0f - 1.0f / highRatio;
        float highAttack = MathF.Exp(-1.0f / (0.020f * sampleRate));
        float highAttackInv = 1.0f - highAttack;
        float highRelease = MathF.Exp(-1.0f / (0.095f * sampleRate));
        float highReleaseInv = 1.0f - highRelease;
        float highMakeup = DbToLinear(Math.Clamp(4.0f + highPosDb * 0.45f, 3.0f, 8.0f));
        float highEnv = 0.0f;

        for (int i = 0; i < n; i++)
        {
            float inL = left[i];
            float inR = right[i];

            float lowL = lowLp2L.Process(lowLp1L.Process(inL));
            float lowR = lowLp2R.Process(lowLp1R.Process(inR));

            float highL = highHp2L.Process(highHp1L.Process(inL));
            float highR = highHp2R.Process(highHp1R.Process(inR));

            float lowPeak = MathF.Max(MathF.Abs(lowL), MathF.Abs(lowR));
            lowEnv = lowPeak > lowEnv
                ? lowAttack * lowEnv + lowAttackInv * lowPeak
                : lowRelease * lowEnv + lowReleaseInv * lowPeak;

            float lowEnvDb = 20.0f * MathF.Log10(MathF.Max(lowEnv, 1e-6f));
            float lowGain = lowEnvDb > lowThreshDb
                ? DbToLinear(-(lowEnvDb - lowThreshDb) * lowSlope) * lowMakeup
                : lowMakeup;

            float highPeak = MathF.Max(MathF.Abs(highL), MathF.Abs(highR));
            highEnv = highPeak > highEnv
                ? highAttack * highEnv + highAttackInv * highPeak
                : highRelease * highEnv + highReleaseInv * highPeak;

            float highEnvDb = 20.0f * MathF.Log10(MathF.Max(highEnv, 1e-6f));
            float highGain = highEnvDb > highThreshDb
                ? DbToLinear(-(highEnvDb - highThreshDb) * highSlope) * highMakeup
                : highMakeup;

            left[i] = lowL * lowGain + highL * highGain;
            right[i] = lowR * lowGain + highR * highGain;
        }
    }

    private static void ApplyShortTermAutoLeveler(Span<float> left, Span<float> right, int sampleRate, float maxBoostDb)
    {
        int n = left.Length;
        float clampedMaxDb = Math.Clamp(maxBoostDb, 0.0f, 12.0f);
        if (clampedMaxDb <= 0.1f) return;

        float maxBoostLinear = DbToLinear(clampedMaxDb);
        float rmsAttack = MathF.Exp(-1.0f / (0.140f * sampleRate));
        float rmsAttackInv = 1.0f - rmsAttack;
        float rmsRelease = MathF.Exp(-1.0f / (0.320f * sampleRate));
        float rmsReleaseInv = 1.0f - rmsRelease;
        float gainSmooth = MathF.Exp(-1.0f / (0.075f * sampleRate));
        float gainSmoothInv = 1.0f - gainSmooth;

        float targetRms = DbToLinear(-15.5f);
        float noiseGateRms = DbToLinear(-44.0f);

        float envSq = 0.0f;
        float currentGain = 1.0f;

        for (int i = 0; i < n; i++)
        {
            float l = left[i];
            float r = right[i];
            float monoSq = 0.5f * (l * l + r * r);
            envSq = monoSq > envSq
                ? rmsAttack * envSq + rmsAttackInv * monoSq
                : rmsRelease * envSq + rmsReleaseInv * monoSq;

            float localRms = MathF.Sqrt(MathF.Max(envSq, 1e-12f));
            float desiredGain = 1.0f;

            if (localRms > noiseGateRms)
            {
                desiredGain = Math.Clamp(targetRms / localRms, 0.75f, maxBoostLinear);
            }

            currentGain = gainSmooth * currentGain + gainSmoothInv * desiredGain;
            left[i] = l * currentGain;
            right[i] = r * currentGain;
        }
    }

    private static void ApplySmartLoudnessBoost(Span<float> left, Span<float> right)
    {
        int n = left.Length;
        double sumSq = 0.0;
        float maxPeak = 0.0f;

        for (int i = 0; i < n; i++)
        {
            float l = left[i];
            float r = right[i];
            sumSq += (double)l * l + (double)r * r;
            float absMax = MathF.Max(MathF.Abs(l), MathF.Abs(r));
            if (absMax > maxPeak) maxPeak = absMax;
        }

        if (maxPeak < 1e-5f) return;

        float rms = MathF.Sqrt((float)(sumSq / (2.0 * n)));
        float targetRms = DbToLinear(-14.2f);
        float desiredGain = Math.Clamp(targetRms / MathF.Max(rms, 1e-5f), 0.75f, 4.2f);

        // ピークが -1.5dBFS (0.841) を超えないようソフトリミッティング（4弦開放の飽和を防止）
        const float ceiling = 0.841f;
        float threshold = ceiling * 0.90f;
        float knee = ceiling * 0.10f;
        for (int i = 0; i < n; i++)
        {
            left[i] = SoftLimit(left[i] * desiredGain, threshold, knee);
            right[i] = SoftLimit(right[i] * desiredGain, threshold, knee);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SoftLimit(float x, float threshold, float knee)
    {
        float absX = MathF.Abs(x);
        if (absX <= threshold) return x;
        float sign = x >= 0 ? 1.0f : -1.0f;
        float excess = (absX - threshold) / knee;
        return sign * (threshold + knee * MathF.Tanh(excess));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DbToLinear(float db) => MathF.Pow(10.0f, db / 20.0f);

    private struct BiquadFilter
    {
        private float _b0, _b1, _b2, _a1, _a2;
        private float _z1, _z2;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float Process(float x)
        {
            float y = _b0 * x + _z1;
            _z1 = _b1 * x - _a1 * y + _z2;
            _z2 = _b2 * x - _a2 * y;
            return y;
        }

        public static BiquadFilter CreateHighPass(float sampleRate, float freq, float q)
        {
            float w0 = 2.0f * MathF.PI * freq / sampleRate;
            float cosW0 = MathF.Cos(w0);
            float alpha = MathF.Sin(w0) / (2.0f * q);

            float b0 = (1.0f + cosW0) / 2.0f;
            float b1 = -(1.0f + cosW0);
            float b2 = (1.0f + cosW0) / 2.0f;
            float a0 = 1.0f + alpha;
            float a1 = -2.0f * cosW0;
            float a2 = 1.0f - alpha;

            return Normalize(b0, b1, b2, a0, a1, a2);
        }

        public static BiquadFilter CreateLowPass(float sampleRate, float freq, float q)
        {
            float w0 = 2.0f * MathF.PI * freq / sampleRate;
            float cosW0 = MathF.Cos(w0);
            float alpha = MathF.Sin(w0) / (2.0f * q);

            float b0 = (1.0f - cosW0) / 2.0f;
            float b1 = 1.0f - cosW0;
            float b2 = (1.0f - cosW0) / 2.0f;
            float a0 = 1.0f + alpha;
            float a1 = -2.0f * cosW0;
            float a2 = 1.0f - alpha;

            return Normalize(b0, b1, b2, a0, a1, a2);
        }

        public static BiquadFilter CreatePeaking(float sampleRate, float freq, float q, float gainDb)
        {
            float a = MathF.Pow(10.0f, gainDb / 40.0f);
            float w0 = 2.0f * MathF.PI * freq / sampleRate;
            float cosW0 = MathF.Cos(w0);
            float alpha = MathF.Sin(w0) / (2.0f * q);

            float b0 = 1.0f + alpha * a;
            float b1 = -2.0f * cosW0;
            float b2 = 1.0f - alpha * a;
            float a0 = 1.0f + alpha / a;
            float a1 = -2.0f * cosW0;
            float a2 = 1.0f - alpha / a;

            return Normalize(b0, b1, b2, a0, a1, a2);
        }

        private static BiquadFilter Normalize(float b0, float b1, float b2, float a0, float a1, float a2) =>
            new()
            {
                _b0 = b0 / a0,
                _b1 = b1 / a0,
                _b2 = b2 / a0,
                _a1 = a1 / a0,
                _a2 = a2 / a0
            };
    }
}