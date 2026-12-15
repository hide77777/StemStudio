using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using StemStudio.Core.Audio;

namespace StemStudio.Core.DSP;

public sealed class InpaintingReport
{
    public string DetectedKey { get; set; } = "未解析";
    public int CleanDonorNoteCount { get; set; }
    public int RepairedFrameCount { get; set; }
    public double RepairedRatioPercent { get; set; }
    public string SummaryText { get; set; } = "AI分離を実行すると調・スケールと欠損区間を解析します";
}

/// <summary>
/// 楽曲の調・スケールと他パートの密集度を解析し、
/// クリーン区間から学習したベース固有の倍音指紋（第1〜第5倍音）を
/// 原音位相へソフトPLL同期させてシームレスに補完するエンジン（全コア並列 + SIMD + YIN）
/// </summary>
public static class BassInpaintingEngine
{
    private const int MaxHarmonics = 5;

    private static readonly string[] NoteNames =
        ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

    private static readonly float[] MajorTemplate =
        [1.0f, 0.0f, 0.8f, 0.0f, 0.9f, 0.7f, 0.0f, 0.95f, 0.0f, 0.75f, 0.0f, 0.8f];

    private static readonly float[] MinorTemplate =
        [1.0f, 0.0f, 0.8f, 0.9f, 0.0f, 0.75f, 0.0f, 0.95f, 0.8f, 0.0f, 0.75f, 0.0f];

    private sealed class HarmonicProfile
    {
        public float[] Amplitudes { get; } = new float[MaxHarmonics];
        public float[] RelativePhases { get; } = new float[MaxHarmonics];
        public int SampleCount { get; set; }
    }

    private struct FrameInfo
    {
        public int StartSample;
        public float BassRms;
        public float OtherRms;
        public float FreqHz;
        public float Clarity;        // YIN 信頼度 (0.0〜1.0)
        public float TargetPhaseRad; // 原音第1倍音のフレーム開始点位相
        public int MidiNote;
        public bool IsCleanDonor;
        public float RepairWeight;   // 0.0 (ノータッチ) 〜 1.0 (最大補完)
        public float TargetBoostRms; // 補完時の目標音量
    }

    public static (AudioBuffer Output, InpaintingReport Report) Process(
        AudioBuffer rawBass,
        IReadOnlyDictionary<string, AudioBuffer>? allStems,
        double strength,
        IProgress<double>? progress = null,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();

        int n = rawBass.SampleCount;
        int sr = rawBass.SampleRate;
        var report = new InpaintingReport();

        if (n < sr / 2 || strength <= 0.01)
        {
            progress?.Report(1.0);
            report.SummaryText = "生成補完オフ（原音のまま）";
            return (rawBass, report);
        }

        progress?.Report(0.05);

        float[]? mono = null;
        float[]? dsMono = null;
        double[]? dsPrefixSq = null;
        float[]? otherFrameRms = null;
        FrameInfo[]? frames = null;

        try
        {
            // 1. モノラル原音 & 2倍ダウンサンプリングした帯域制限信号（YINピッチ解析用）を作成
            mono = ArrayPool<float>.Shared.Rent(n);
            ReadOnlySpan<float> rawLeft = rawBass.Left.AsSpan(0, n);
            ReadOnlySpan<float> rawRight = rawBass.Right.AsSpan(0, n);
            Span<float> monoSpan = mono.AsSpan(0, n);

            double totalBassSq = 0.0;
            for (int i = 0; i < n; i++)
            {
                float m = 0.5f * (rawLeft[i] + rawRight[i]);
                monoSpan[i] = m;
                totalBassSq += (double)m * m;
            }
            float globalBassRms = MathF.Sqrt((float)(totalBassSq / n));
            if (globalBassRms < 1e-5f)
            {
                progress?.Report(1.0);
                report.SummaryText = "ベース信号が検出されませんでした";
                return (rawBass, report);
            }

            ct.ThrowIfCancellationRequested();

            // ピッチ解析用の簡易ローパス (750Hz付近) + 1/2ダウンサンプリング (22050Hz)
            int dsLen = n / 2;
            float dsSr = sr * 0.5f;
            dsMono = ArrayPool<float>.Shared.Rent(dsLen);
            dsPrefixSq = ArrayPool<double>.Shared.Rent(dsLen + 1);
            dsPrefixSq[0] = 0.0; // ArrayPool 借用配列の先頭を必ずゼロ初期化
            {
                // 2次バターワース LPF (750Hz @ 44.1kHz) でシンバル・ギターの高域漏れを除去
                float w0 = 2.0f * MathF.PI * 750.0f / sr;
                float cosW0 = MathF.Cos(w0);
                float alpha = MathF.Sin(w0) / (2.0f * 0.707f);
                float a0 = 1.0f + alpha;
                float b0 = ((1.0f - cosW0) * 0.5f) / a0;
                float b1 = (1.0f - cosW0) / a0;
                float b2 = b0;
                float a1 = (-2.0f * cosW0) / a0;
                float a2 = (1.0f - alpha) / a0;

                Span<float> dsMonoSpan = dsMono.AsSpan(0, dsLen);
                Span<double> dsPrefixSpan = dsPrefixSq.AsSpan(0, dsLen + 1);

                float z1 = 0f, z2 = 0f;
                double runSq = 0.0;
                for (int i = 0; i < dsLen; i++)
                {
                    int idx0 = i * 2;
                    float x0 = monoSpan[idx0];
                    float y0 = b0 * x0 + z1;
                    z1 = b1 * x0 - a1 * y0 + z2;
                    z2 = b2 * x0 - a2 * y0;

                    float x1 = monoSpan[idx0 + 1];
                    float y1 = b0 * x1 + z1;
                    z1 = b1 * x1 - a1 * y1 + z2;
                    z2 = b2 * x1 - a2 * y1;

                    float v = 0.5f * (y0 + y1);
                    dsMonoSpan[i] = v;
                    runSq += (double)v * v;
                    dsPrefixSpan[i + 1] = runSq;
                }
            }

            // 他パートのエネルギー分布を計算（2:48のような激しい密集パートを高精度に特定）
            int hopSize = Math.Max(1, sr / 100); // 10ms (441 samples)
            int dsHop = hopSize / 2;
            int yinWindow = Math.Max(256, (int)(dsSr / 30.0f)); // ~33.3ms (735 samples @ 22.05kHz)
            int minLag = Math.Max(8, (int)(dsSr / 350.0f));     // ~350Hz上限
            int maxLag = Math.Min(yinWindow - 2, (int)(dsSr / 29.5f)); // ~29.5Hz下限 (5弦開放対応)

            int frameCount = Math.Max(0, (dsLen - (yinWindow + maxLag)) / Math.Max(1, dsHop));
            if (frameCount < 10)
            {
                progress?.Report(1.0);
                report.SummaryText = "音声が短すぎるため補完をスキップしました";
                return (rawBass, report);
            }

            var parallelOptions = new ParallelOptions { CancellationToken = ct };

            otherFrameRms = ArrayPool<float>.Shared.Rent(frameCount);
            ComputeOtherStemsFrameRms(allStems, otherFrameRms, frameCount, hopSize, n, parallelOptions, out float globalOtherRms);

            // 2. 楽曲の調・スケール推定
            ct.ThrowIfCancellationRequested();
            var (keyName, scaleWeights) = DetectKeyAndScale(monoSpan, allStems, sr);
            report.DetectedKey = keyName;
            progress?.Report(0.15);

            // 3. 全 CPU コア並列 + SIMD による YIN ピッチ解析 ＆ 位相・埋もれ度測定
            frames = ArrayPool<FrameInfo>.Shared.Rent(frameCount);
            float activeThreshold = MathF.Max(globalBassRms * 0.12f, 0.002f);
            int completedFrames = 0;
            int reportInterval = Math.Max(1, frameCount / 40);

            float[] monoRef = mono;
            float[] dsMonoRef = dsMono;
            double[] dsPrefixRef = dsPrefixSq;
            float[] otherRmsRef = otherFrameRms;
            FrameInfo[] framesRef = frames;

            Parallel.For(0, frameCount, parallelOptions, f =>
            {
                int start = f * hopSize;
                int dsStart = f * dsHop;
                int winLenFull = Math.Min(hopSize * 3, n - start);

                double bSq = 0.0;
                float peak = 0.0f;
                for (int i = 0; i < winLenFull; i++)
                {
                    float v = monoRef[start + i];
                    bSq += (double)v * v;
                    float av = MathF.Abs(v);
                    if (av > peak) peak = av;
                }
                float bassRms = MathF.Sqrt((float)(bSq / Math.Max(1, winLenFull)));
                float oRms = otherRmsRef[f];

                var info = new FrameInfo
                {
                    StartSample = start,
                    BassRms = bassRms,
                    OtherRms = oRms,
                    MidiNote = -1
                };

                if (bassRms >= activeThreshold)
                {
                    // YIN (CMNDF) でオクターブ誤検出を抑えたピッチと信頼度を取得
                    var (periodDs, clarity) = EstimatePeriodYinSimd(
                        dsMonoRef.AsSpan(0, dsLen),
                        dsPrefixRef.AsSpan(0, dsLen + 1),
                        dsStart, yinWindow, minLag, maxLag);

                    float freq = periodDs > 0f ? dsSr / periodDs : 0f;
                    int rawMidi = freq is >= 29.0f and <= 360.0f
                        ? (int)MathF.Round(69.0f + 12.0f * MathF.Log2(freq / 440.0f))
                        : -1;

                    // 真のハードクリッピング（連続フラットトップ）のみ検出（正弦波ロングトーンには絶対に反応しない）
                    bool isHardClipped = DetectHardFlatTopClip(monoRef.AsSpan(0, n), start, winLenFull, peak);

                    info.FreqHz = freq;
                    info.Clarity = clarity;
                    info.MidiNote = rawMidi;

                    // クリーンなドナー候補：周期性が非常に高く、他楽器の被りも少なく、クリップもない
                    bool lowMasking = globalOtherRms < 1e-5f || oRms <= globalOtherRms * 1.15f;
                    info.IsCleanDonor = clarity >= 0.84f && !isHardClipped && lowMasking && rawMidi is >= 24 and <= 68;

                    // 補完対象判定：
                    // (A) 他楽器が激しい密集区間（2:48等）でベースが埋もれている / 音量が落ちている
                    bool isDenseMasked = globalOtherRms > 1e-5f &&
                                         oRms > globalOtherRms * 1.15f &&
                                         (bassRms < globalBassRms * 0.92f || clarity < 0.78f);

                    // (B) 他楽器情報が無い場合でも、周期性が明確に崩れている箇所（ロングトーンの clarity >= 0.80 は除外）
                    bool isClarityDegraded = clarity is >= 0.28f and < 0.68f;

                    if (rawMidi is >= 24 and <= 68 && (isDenseMasked || isClarityDegraded || isHardClipped))
                    {
                        float wDense = isDenseMasked
                            ? Math.Clamp((oRms / MathF.Max(globalOtherRms, 1e-5f) - 1.0f) * 0.85f +
                                         MathF.Max(0f, (globalBassRms - bassRms) / MathF.Max(globalBassRms, 1e-5f)), 0.35f, 1.0f)
                            : 0f;
                        float wDegrade = isClarityDegraded
                            ? Math.Clamp((0.70f - clarity) * 1.6f, 0.25f, 0.90f)
                            : 0f;
                        float wClip = isHardClipped ? 0.80f : 0f;

                        info.RepairWeight = MathF.Max(wDense, MathF.Max(wDegrade, wClip));

                        // 密集区間で音量が落ちている場合は、曲の標準ベース音量付近まで補強ターゲットを引き上げ
                        float boostRatio = isDenseMasked
                            ? Math.Clamp(globalBassRms * 1.05f / MathF.Max(bassRms, 1e-5f), 1.0f, 2.2f)
                            : 1.15f;
                        info.TargetBoostRms = bassRms * boostRatio;
                    }
                }

                framesRef[f] = info;

                int done = Interlocked.Increment(ref completedFrames);
                if (done % reportInterval == 0)
                {
                    progress?.Report(0.15 + 0.55 * ((double)done / frameCount));
                }
            });

            // 4. ピッチ軌跡の中央値フィルタリング（スパイク・オクターブ跳ね除去）＆ スケール誘導
            ct.ThrowIfCancellationRequested();
            Span<FrameInfo> frameSpan = frames.AsSpan(0, frameCount);
            StabilizePitchAndRepairMask(frameSpan, scaleWeights);
            progress?.Report(0.76);

            // 5. クリーンなドナーフレームから音域別の「倍音指紋（第1〜第5倍音の振幅・相対位相）」を学習
            ct.ThrowIfCancellationRequested();
            var (zoneProfiles, donorNotesCount) = LearnHarmonicProfilesFromDonors(monoSpan, frameSpan, sr);
            report.CleanDonorNoteCount = donorNotesCount;

            if (donorNotesCount == 0)
            {
                progress?.Report(1.0);
                report.SummaryText = $"推定調: {keyName} / クリーン基準区間の不足により補完スキップ";
                return (rawBass, report);
            }

            // 6. 修復対象フレームの原音第1倍音位相（TargetPhaseRad）を並列計測
            Parallel.For(0, frameCount, parallelOptions, f =>
            {
                if (framesRef[f].RepairWeight > 0.01f && framesRef[f].FreqHz >= 29.0f)
                {
                    framesRef[f].TargetPhaseRad = MeasureFundamentalPhase(
                        monoRef.AsSpan(0, n), framesRef[f].StartSample, framesRef[f].FreqHz, sr);
                }
            });
            progress?.Report(0.85);

            // 7. ソフト PLL 位相ロック ＆ 連続エンベロープによるノイズレス倍音再合成
            var outLeft = (float[])rawBass.Left.Clone();
            var outRight = (float[])rawBass.Right.Clone();
            Span<float> outLeftSpan = outLeft.AsSpan(0, n);
            Span<float> outRightSpan = outRight.AsSpan(0, n);

            float userStrength = (float)Math.Clamp(strength, 0.0, 1.0);
            int repairedFrames = 0;

            double oscPhase = 0.0;
            double smoothFreq = 82.4; // E2 初期値
            float smoothWetGain = 0.0f;
            float smoothTargetAmp = 0.0f;

            // サンプル単位の滑らかな追従係数（境界クリック・100Hzバズを物理的に不可能にする）
            float wetAttackCoeff = MathF.Exp(-1.0f / (0.022f * sr));   // 22ms フェードイン
            float wetAttackInv = 1.0f - wetAttackCoeff;
            float wetReleaseCoeff = MathF.Exp(-1.0f / (0.038f * sr));  // 38ms フェードアウト
            float wetReleaseInv = 1.0f - wetReleaseCoeff;
            float ampSmoothCoeff = MathF.Exp(-1.0f / (0.018f * sr));   // 18ms 音量追従
            float ampSmoothInv = 1.0f - ampSmoothCoeff;
            double freqSmoothCoeff = Math.Exp(-1.0 / (0.012 * sr));    // 12ms 周波数追従
            double freqSmoothInv = 1.0 - freqSmoothCoeff;
            const double pllLockGain = 0.006;                          // ソフトPLL位相同期ゲイン
            const double twoPi = Math.PI * 2.0;

            for (int f = 0; f < frameCount; f++)
            {
                if ((f & 0xFF) == 0) ct.ThrowIfCancellationRequested();

                ref readonly var fr = ref frameSpan[f];
                bool activeRepair = fr.RepairWeight > 0.01f && fr.FreqHz >= 29.0f;
                if (activeRepair) repairedFrames++;

                HarmonicProfile profile = SelectZoneProfile(zoneProfiles, fr.MidiNote);
                ReadOnlySpan<float> profAmps = profile.Amplitudes;
                ReadOnlySpan<float> profPhases = profile.RelativePhases;

                float desiredWet = activeRepair ? Math.Clamp(fr.RepairWeight * userStrength * 0.85f, 0f, 0.90f) : 0f;
                float desiredAmp = activeRepair ? fr.TargetBoostRms : 0f;
                double targetFreq = activeRepair ? fr.FreqHz : smoothFreq;

                // 新しく修復区間に入る瞬間（wetがほぼ0のとき）は、あらかじめ原音の位相と周波数に合わせる
                if (activeRepair && smoothWetGain < 0.005f)
                {
                    oscPhase = fr.TargetPhaseRad;
                    smoothFreq = fr.FreqHz;
                }

                int start = fr.StartSample;
                int end = Math.Min(start + hopSize, n);
                double frameOmega = 2.0 * Math.PI * targetFreq / sr;

                for (int pos = start; pos < end; pos++)
                {
                    // エンベロープをサンプル単位で滑らかに変化
                    if (desiredWet > smoothWetGain)
                    {
                        smoothWetGain = wetAttackCoeff * smoothWetGain + wetAttackInv * desiredWet;
                    }
                    else
                    {
                        smoothWetGain = wetReleaseCoeff * smoothWetGain + wetReleaseInv * desiredWet;
                    }
                    smoothTargetAmp = ampSmoothCoeff * smoothTargetAmp + ampSmoothInv * desiredAmp;

                    if (smoothWetGain < 0.0005f)
                    {
                        continue;
                    }

                    // 周波数も滑らかに追従
                    smoothFreq = freqSmoothCoeff * smoothFreq + freqSmoothInv * targetFreq;
                    double omega = 2.0 * Math.PI * smoothFreq / sr;

                    // ソフト PLL：原音の進行位相へ向かってクリックを出さずにじわっと位相同期
                    if (activeRepair)
                    {
                        double expectedOrigPhase = fr.TargetPhaseRad + frameOmega * (pos - start);
                        double phaseErr = WrapToPi(expectedOrigPhase - oscPhase);
                        oscPhase += omega + pllLockGain * phaseErr;
                    }
                    else
                    {
                        oscPhase += omega;
                    }

                    if (oscPhase > twoPi) oscPhase -= twoPi;
                    else if (oscPhase < -twoPi) oscPhase += twoPi;

                    // 学習したドナー倍音指紋（第1〜第5倍音）を位相ロックして合成
                    float synth = 0f;
                    for (int h = 0; h < MaxHarmonics; h++)
                    {
                        float a = profAmps[h];
                        if (a > 0.001f)
                        {
                            synth += a * MathF.Cos((float)((h + 1) * oscPhase + profPhases[h]));
                        }
                    }

                    // 原音のニュアンス・アタックを壊さず、同位相のドナー倍音で芯と音量を自然に補強
                    float addSample = synth * smoothTargetAmp * smoothWetGain;
                    float dryKeep = 1.0f - smoothWetGain * 0.25f;

                    outLeftSpan[pos] = outLeftSpan[pos] * dryKeep + addSample;
                    outRightSpan[pos] = outRightSpan[pos] * dryKeep + addSample;
                }
            }

            progress?.Report(1.0);
            report.RepairedFrameCount = repairedFrames;
            report.RepairedRatioPercent = frameCount > 0 ? (repairedFrames * 100.0 / frameCount) : 0.0;
            report.SummaryText =
                $"推定調: {keyName} | 倍音学習音数: {donorNotesCount}音 | 密集・欠損補完: {repairedFrames}区間 ({report.RepairedRatioPercent:F1}%)";

            return (new AudioBuffer(outLeft, outRight, sr), report);
        }
        finally
        {
            if (frames is not null) ArrayPool<FrameInfo>.Shared.Return(frames);
            if (otherFrameRms is not null) ArrayPool<float>.Shared.Return(otherFrameRms);
            if (dsPrefixSq is not null) ArrayPool<double>.Shared.Return(dsPrefixSq);
            if (dsMono is not null) ArrayPool<float>.Shared.Return(dsMono);
            if (mono is not null) ArrayPool<float>.Shared.Return(mono);
        }
    }

    private static void ComputeOtherStemsFrameRms(
        IReadOnlyDictionary<string, AudioBuffer>? allStems,
        float[] rmsArr,
        int frameCount,
        int hopSize,
        int totalSamples,
        ParallelOptions parallelOptions,
        out float globalOtherRms)
    {
        globalOtherRms = 0f;
        if (allStems is null)
        {
            rmsArr.AsSpan(0, frameCount).Clear();
            return;
        }

        var otherBuffers = new List<AudioBuffer>();
        foreach (var kv in allStems)
        {
            if (!string.Equals(kv.Key, "bass", StringComparison.OrdinalIgnoreCase) &&
                kv.Value.SampleCount >= totalSamples)
            {
                otherBuffers.Add(kv.Value);
            }
        }
        if (otherBuffers.Count == 0)
        {
            rmsArr.AsSpan(0, frameCount).Clear();
            return;
        }

        AudioBuffer[] otherArray = [.. otherBuffers];
        double totalSqSum = 0.0;
        object sumLock = new();

        Parallel.For(0, frameCount, parallelOptions, () => 0.0, (f, _, localSum) =>
        {
            int start = f * hopSize;
            int len = Math.Min(hopSize * 2, totalSamples - start);
            double sq = 0.0;
            for (int i = 0; i < len; i += 2)
            {
                float mix = 0f;
                int idx = start + i;
                for (int b = 0; b < otherArray.Length; b++)
                {
                    var buf = otherArray[b];
                    mix += 0.5f * (buf.Left[idx] + buf.Right[idx]);
                }
                sq += (double)mix * mix;
            }
            float r = MathF.Sqrt((float)(sq / Math.Max(1, len / 2)));
            rmsArr[f] = r;
            return localSum + r * r;
        },
        localSum =>
        {
            lock (sumLock) { totalSqSum += localSum; }
        });

        globalOtherRms = MathF.Sqrt((float)(totalSqSum / Math.Max(1, frameCount)));
    }

    /// <summary>
    /// 真のフラットトップ（デジタルクリップ・極限リミット張り付き）のみを検出
    /// </summary>
    private static bool DetectHardFlatTopClip(ReadOnlySpan<float> mono, int start, int len, float peak)
    {
        if (peak < 0.25f || len < 32) return false;
        float levelThresh = peak * 0.985f;
        float diffThresh = peak * 0.004f;
        int flatRun = 0;
        int maxFlatRun = 0;

        for (int i = start + 1; i < start + len; i++)
        {
            float curr = mono[i];
            if (MathF.Abs(curr) >= levelThresh && MathF.Abs(curr - mono[i - 1]) <= diffThresh)
            {
                flatRun++;
                if (flatRun > maxFlatRun) maxFlatRun = flatRun;
            }
            else
            {
                flatRun = 0;
            }
        }

        // 連続 10 サンプル以上ピークに完全張り付きしている場合のみハードクリップと判定
        return maxFlatRun >= 10;
    }

    /// <summary>
    /// YIN アルゴリズム (CMNDF) + SIMD + 累積二乗和テーブルによる高精度ピッチ検出
    /// </summary>
    private static (float Period, float Clarity) EstimatePeriodYinSimd(
        ReadOnlySpan<float> bufSpan, ReadOnlySpan<double> prefixSq, int start, int windowSize, int minLag, int maxLag)
    {
        Span<float> cmndf = stackalloc float[maxLag + 1];

        double e1 = prefixSq[start + windowSize] - prefixSq[start];
        if (e1 <= 1e-12) return (-1f, 0f);

        ReadOnlySpan<float> baseWindow = bufSpan.Slice(start, windowSize);
        double runningSum = 0.0;
        cmndf[0] = 1.0f;

        for (int lag = 1; lag <= maxLag; lag++)
        {
            double e2 = prefixSq[start + lag + windowSize] - prefixSq[start + lag];
            float dot = DotProductSimd(baseWindow, bufSpan.Slice(start + lag, windowSize));
            double diffSq = Math.Max(0.0, e1 + e2 - 2.0 * dot);
            runningSum += diffSq;
            cmndf[lag] = runningSum > 1e-12 ? (float)(diffSq * lag / runningSum) : 1.0f;
        }

        // 最初の深い谷（オクターブエラーを防ぐ絶対閾値 0.18）を探索
        int bestLag = -1;
        const float yinThreshold = 0.18f;

        for (int lag = minLag; lag < maxLag; lag++)
        {
            if (cmndf[lag] < yinThreshold)
            {
                while (lag + 1 < maxLag && cmndf[lag + 1] < cmndf[lag])
                {
                    lag++;
                }
                bestLag = lag;
                break;
            }
        }

        // 閾値未満の谷が無い場合は最小値（最良候補）を採用
        if (bestLag < 0)
        {
            float minVal = float.MaxValue;
            for (int lag = minLag; lag <= maxLag; lag++)
            {
                if (cmndf[lag] < minVal)
                {
                    minVal = cmndf[lag];
                    bestLag = lag;
                }
            }
        }

        if (bestLag <= minLag || bestLag >= maxLag)
        {
            float clarityEdge = bestLag > 0 ? Math.Clamp(1.0f - cmndf[bestLag], 0f, 1f) : 0f;
            return (bestLag, clarityEdge);
        }

        // 放物線補間でサブサンプル精度の周期を取得
        float y0 = cmndf[bestLag - 1];
        float y1 = cmndf[bestLag];
        float y2 = cmndf[bestLag + 1];
        float denom = 2.0f * (2.0f * y1 - y0 - y2);
        float delta = MathF.Abs(denom) > 1e-6f ? (y0 - y2) / denom : 0f;

        float refinedLag = bestLag + Math.Clamp(delta, -0.5f, 0.5f);
        float clarity = Math.Clamp(1.0f - y1, 0.0f, 1.0f);
        return (refinedLag, clarity);
    }

    /// <summary>
    /// 前後フレームの中央値フィルタで単発ピッチ跳ねを除去し、孤立した1〜2フレームの誤修復を抑止する
    /// </summary>
    private static void StabilizePitchAndRepairMask(Span<FrameInfo> frames, float[] scaleWeights)
    {
        int n = frames.Length;
        float[] smoothedFreqArr = ArrayPool<float>.Shared.Rent(n);
        float[] smoothedRepairArr = ArrayPool<float>.Shared.Rent(n);

        try
        {
            Span<float> smoothedFreq = smoothedFreqArr.AsSpan(0, n);
            Span<float> smoothedRepair = smoothedRepairArr.AsSpan(0, n);
            Span<float> winFreq = stackalloc float[5];

            for (int f = 0; f < n; f++)
            {
                // ピッチの中央値フィルタ（前後2フレーム計50ms）
                int validCount = 0;
                for (int d = -2; d <= 2; d++)
                {
                    int idx = f + d;
                    if (idx >= 0 && idx < n && frames[idx].FreqHz >= 29.0f && frames[idx].Clarity >= 0.30f)
                    {
                        winFreq[validCount++] = frames[idx].FreqHz;
                    }
                }

                if (validCount >= 3)
                {
                    winFreq[..validCount].Sort();
                    float medFreq = winFreq[validCount / 2];

                    // 埋もれて信頼度が低いフレームのみ、曲のスケール構成音へ軽く誘導
                    if (frames[f].Clarity < 0.65f)
                    {
                        int rawMidi = (int)MathF.Round(69.0f + 12.0f * MathF.Log2(medFreq / 440.0f));
                        int snappedMidi = SnapToScale(rawMidi, scaleWeights);
                        if (snappedMidi != rawMidi)
                        {
                            medFreq = 440.0f * MathF.Pow(2.0f, (snappedMidi - 69) / 12.0f);
                        }
                    }
                    smoothedFreq[f] = medFreq;
                }
                else
                {
                    smoothedFreq[f] = frames[f].FreqHz;
                }

                // 修復マスクの連続性チェック（単発の 10〜20ms スパイク修復は無視してロングトーンを保護）
                int repairNeighbors = 0;
                float sumWeight = 0f;
                for (int d = -2; d <= 2; d++)
                {
                    int idx = f + d;
                    if (idx >= 0 && idx < n && frames[idx].RepairWeight > 0.05f)
                    {
                        repairNeighbors++;
                        sumWeight += frames[idx].RepairWeight;
                    }
                }

                smoothedRepair[f] = repairNeighbors >= 3 ? (sumWeight / 5.0f) : 0f;
            }

            for (int f = 0; f < n; f++)
            {
                frames[f].FreqHz = smoothedFreq[f];
                if (smoothedFreq[f] >= 29.0f)
                {
                    frames[f].MidiNote = (int)MathF.Round(69.0f + 12.0f * MathF.Log2(smoothedFreq[f] / 440.0f));
                }
                frames[f].RepairWeight = smoothedRepair[f];
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(smoothedRepairArr);
            ArrayPool<float>.Shared.Return(smoothedFreqArr);
        }
    }

    /// <summary>
    /// クリーン区間から音域別（ロー弦 / ミッド / ハイポジ）の倍音指紋（振幅比＋相対位相）を学習
    /// </summary>
    private static (HarmonicProfile[] ZoneProfiles, int UniqueDonorNotes) LearnHarmonicProfilesFromDonors(
        ReadOnlySpan<float> mono, ReadOnlySpan<FrameInfo> frames, int sr)
    {
        // Zone 0: ロー弦 (MIDI < 43, G1未満), Zone 1: 中域 (43..54), Zone 2: ハイポジ (55以上), Zone 3: 全体フォールバック
        var accCos = new double[4, MaxHarmonics];
        var accSin = new double[4, MaxHarmonics];
        var accAmp = new double[4, MaxHarmonics];
        Span<int> counts = stackalloc int[4];
        counts.Clear();
        var seenNotes = new HashSet<int>();
        Span<float> amp = stackalloc float[MaxHarmonics];
        Span<float> ph = stackalloc float[MaxHarmonics];

        for (int f = 0; f < frames.Length; f++)
        {
            ref readonly var fr = ref frames[f];
            if (!fr.IsCleanDonor || fr.FreqHz < 29.0f) continue;

            float period = sr / fr.FreqHz;
            int len = (int)MathF.Round(period * 2.0f); // ちょうど2周期分で正確に DFT
            if (len < 32 || fr.StartSample + len >= mono.Length) continue;

            ReadOnlySpan<float> seg = mono.Slice(fr.StartSample, len);
            double invLen2 = 2.0 / len;
            for (int h = 0; h < MaxHarmonics; h++)
            {
                double kOmega = 2.0 * Math.PI * (h + 1) / period;
                double c = 0.0, s = 0.0;
                for (int i = 0; i < len; i++)
                {
                    float x = seg[i];
                    double ang = kOmega * i;
                    c += x * Math.Cos(ang);
                    s += x * Math.Sin(ang);
                }
                c *= invLen2;
                s *= invLen2;
                amp[h] = (float)Math.Sqrt(c * c + s * s);
                ph[h] = (float)Math.Atan2(-s, c);
            }

            // RMS=1.0 になるよう正規化
            float normSq = 0f;
            for (int h = 0; h < MaxHarmonics; h++) normSq += 0.5f * amp[h] * amp[h];
            float rms = MathF.Sqrt(normSq);
            if (rms < 1e-5f) continue;

            int zone = fr.MidiNote < 43 ? 0 : (fr.MidiNote <= 54 ? 1 : 2);
            seenNotes.Add(fr.MidiNote);

            // 音域別バケット(zone)と全体フォールバック(3)へ同時加算し、配列確保と三角関数重複計算を排除
            float basePhase = ph[0];
            for (int h = 0; h < MaxHarmonics; h++)
            {
                float aNorm = amp[h] / rms;
                float relPhase = (float)WrapToPi(ph[h] - (h + 1) * basePhase);
                double cNorm = aNorm * Math.Cos(relPhase);
                double sNorm = aNorm * Math.Sin(relPhase);

                accAmp[zone, h] += aNorm;
                accCos[zone, h] += cNorm;
                accSin[zone, h] += sNorm;

                accAmp[3, h] += aNorm;
                accCos[3, h] += cNorm;
                accSin[3, h] += sNorm;
            }
            counts[zone]++;
            counts[3]++;
        }

        var profiles = new HarmonicProfile[4];
        for (int z = 0; z < 4; z++)
        {
            var p = new HarmonicProfile { SampleCount = counts[z] };
            if (counts[z] > 0)
            {
                float normSq = 0f;
                for (int h = 0; h < MaxHarmonics; h++)
                {
                    float meanAmp = (float)(accAmp[z, h] / counts[z]);
                    p.Amplitudes[h] = meanAmp;
                    p.RelativePhases[h] = h == 0 ? 0f : (float)Math.Atan2(accSin[z, h], accCos[z, h]);
                    normSq += 0.5f * meanAmp * meanAmp;
                }
                float rms = MathF.Sqrt(MathF.Max(normSq, 1e-6f));
                for (int h = 0; h < MaxHarmonics; h++) p.Amplitudes[h] /= rms;
            }
            profiles[z] = p;
        }

        return (profiles, seenNotes.Count);
    }

    private static HarmonicProfile SelectZoneProfile(HarmonicProfile[] zoneProfiles, int midiNote)
    {
        int zone = midiNote < 43 ? 0 : (midiNote <= 54 ? 1 : 2);
        return zoneProfiles[zone].SampleCount >= 5 ? zoneProfiles[zone] : zoneProfiles[3];
    }

    /// <summary>
    /// フレーム開始点における原音の第1倍音（基音）の位相を正確に測定する
    /// </summary>
    private static float MeasureFundamentalPhase(ReadOnlySpan<float> mono, int start, float freqHz, int sr)
    {
        float period = sr / freqHz;
        int len = Math.Clamp((int)MathF.Round(period * 2.0f), 32, Math.Min(3000, mono.Length - start));
        double omega = 2.0 * Math.PI * freqHz / sr;
        double c = 0.0, s = 0.0;

        ReadOnlySpan<float> seg = mono.Slice(start, len);
        for (int i = 0; i < len; i++)
        {
            float x = seg[i];
            double ang = omega * i;
            c += x * Math.Cos(ang);
            s += x * Math.Sin(ang);
        }

        return (float)Math.Atan2(-s, c);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double WrapToPi(double angle)
    {
        while (angle > Math.PI) angle -= 2.0 * Math.PI;
        while (angle < -Math.PI) angle += 2.0 * Math.PI;
        return angle;
    }

    private static (string KeyName, float[] ScaleWeights) DetectKeyAndScale(
        ReadOnlySpan<float> bassMono,
        IReadOnlyDictionary<string, AudioBuffer>? allStems,
        int sr)
    {
        int analyzeLen = Math.Min(bassMono.Length, sr * 90);
        const int step = 8;
        int subLen = analyzeLen / step;
        float subSr = (float)sr / step;

        // 辞書ルックアップをサンプルループ外へ移動
        AudioBuffer? other = null;
        AudioBuffer? guitar = null;
        AudioBuffer? piano = null;
        if (allStems is not null)
        {
            allStems.TryGetValue("other", out other);
            allStems.TryGetValue("guitar", out guitar);
            allStems.TryGetValue("piano", out piano);
        }

        float[] mixArr = ArrayPool<float>.Shared.Rent(subLen);
        Span<float> chroma = stackalloc float[12];
        chroma.Clear();

        try
        {
            Span<float> mix = mixArr.AsSpan(0, subLen);
            for (int i = 0; i < subLen; i++)
            {
                int srcIdx = i * step;
                float v = bassMono[srcIdx] * 1.5f;
                if (other is not null && srcIdx < other.SampleCount)
                    v += 0.5f * (other.Left[srcIdx] + other.Right[srcIdx]);
                if (guitar is not null && srcIdx < guitar.SampleCount)
                    v += 0.5f * (guitar.Left[srcIdx] + guitar.Right[srcIdx]);
                if (piano is not null && srcIdx < piano.SampleCount)
                    v += 0.5f * (piano.Left[srcIdx] + piano.Right[srcIdx]);
                mix[i] = v;
            }

            for (int midi = 36; midi <= 71; midi++)
            {
                float freq = 440.0f * MathF.Pow(2.0f, (midi - 69) / 12.0f);
                float power = ComputeGoertzelPower(mix, subSr, freq);
                chroma[midi % 12] += power;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(mixArr);
        }

        float maxChroma = chroma[0];
        for (int c = 1; c < 12; c++)
        {
            if (chroma[c] > maxChroma) maxChroma = chroma[c];
        }
        if (maxChroma > 1e-9f)
        {
            for (int c = 0; c < 12; c++) chroma[c] /= maxChroma;
        }

        int bestRoot = 0;
        bool bestIsMinor = false;
        float bestScore = -1f;

        for (int root = 0; root < 12; root++)
        {
            float majScore = 0f;
            float minScore = 0f;
            for (int i = 0; i < 12; i++)
            {
                int pc = (root + i) % 12;
                majScore += chroma[pc] * MajorTemplate[i];
                minScore += chroma[pc] * MinorTemplate[i];
            }

            if (majScore > bestScore)
            {
                bestScore = majScore;
                bestRoot = root;
                bestIsMinor = false;
            }
            if (minScore > bestScore)
            {
                bestScore = minScore;
                bestRoot = root;
                bestIsMinor = true;
            }
        }

        var weights = new float[12];
        float[] activeTemplate = bestIsMinor ? MinorTemplate : MajorTemplate;
        for (int i = 0; i < 12; i++)
        {
            weights[(bestRoot + i) % 12] = activeTemplate[i] > 0.1f ? 1.0f : 0.35f;
        }

        string keyLabel = bestIsMinor
            ? $"{NoteNames[bestRoot]} Minor ({NoteNames[(bestRoot + 3) % 12]} Major)"
            : $"{NoteNames[bestRoot]} Major ({NoteNames[(bestRoot + 9) % 12]} Minor)";

        return (keyLabel, weights);
    }

    private static float ComputeGoertzelPower(ReadOnlySpan<float> samples, float sampleRate, float targetFreq)
    {
        float omega = 2.0f * MathF.PI * targetFreq / sampleRate;
        float coeff = 2.0f * MathF.Cos(omega);
        float q1 = 0f, q2 = 0f;

        for (int i = 0; i < samples.Length; i++)
        {
            float q0 = coeff * q1 - q2 + samples[i];
            q2 = q1;
            q1 = q0;
        }

        return MathF.Max(0f, q1 * q1 + q2 * q2 - q1 * q2 * coeff);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotProductSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length;
        int i = 0;
        float sum = 0f;

        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            int simdWidth = Vector<float>.Count;
            var vSum = Vector<float>.Zero;
            int limit = len - simdWidth;
            for (; i <= limit; i += simdWidth)
            {
                var va = new Vector<float>(a.Slice(i, simdWidth));
                var vb = new Vector<float>(b.Slice(i, simdWidth));
                vSum += va * vb;
            }
            sum = Vector.Dot(vSum, Vector<float>.One);
        }

        for (; i < len; i++)
        {
            sum += a[i] * b[i];
        }

        return sum;
    }

    private static int SnapToScale(int rawMidi, float[] scaleWeights)
    {
        if (rawMidi < 24 || rawMidi > 68) return rawMidi;
        int pc = rawMidi % 12;
        if (scaleWeights[pc] >= 0.8f) return rawMidi;

        int upPc = (rawMidi + 1) % 12;
        int downPc = (rawMidi - 1 + 12) % 12;
        if (scaleWeights[downPc] > scaleWeights[upPc]) return rawMidi - 1;
        if (scaleWeights[upPc] > scaleWeights[downPc]) return rawMidi + 1;
        return rawMidi;
    }
}