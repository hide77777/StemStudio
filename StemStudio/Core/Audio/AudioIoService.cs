using System.Buffers;
using System.Runtime.InteropServices;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace StemStudio.Core.Audio;

public static class AudioIoService
{
    public const int TargetSampleRate = 44100;
    private const int WriteChunkFrames = 4096;

    /// <summary>
    /// MP3 / WAV / FLAC / M4A 等を読み込み、44.1kHz ステレオの Planar 配列へ変換する
    /// </summary>
    public static Task<AudioBuffer> LoadAs44100StereoAsync(string filePath, CancellationToken ct = default)
    {
        return Task.Run(() =>
        {
            using var reader = new AudioFileReader(filePath);
            ISampleProvider provider = reader;

            // モノラル音源はステレオへ変換
            if (provider.WaveFormat.Channels == 1)
            {
                provider = new MonoToStereoSampleProvider(provider);
            }
            else if (provider.WaveFormat.Channels > 2)
            {
                throw new NotSupportedException($"多チャンネル音源 ({provider.WaveFormat.Channels}ch) は現在未対応です。");
            }

            // 44.1kHz 以外なら高品質リサンプリング
            if (provider.WaveFormat.SampleRate != TargetSampleRate)
            {
                provider = new WdlResamplingSampleProvider(provider, TargetSampleRate);
            }

            // 総再生時間から初期容量を推定して List の再確保を最小化
            double totalSeconds = reader.TotalTime.TotalSeconds;
            int estimatedFrames = totalSeconds is > 0 and < 36000
                ? (int)Math.Ceiling(totalSeconds * TargetSampleRate) + TargetSampleRate
                : TargetSampleRate * 60;

            var leftList = new List<float>(estimatedFrames);
            var rightList = new List<float>(estimatedFrames);

            // 1秒分の読み込みバッファを ArrayPool から借用して LOH アロケーションを回避
            int readBufferLength = TargetSampleRate * 2;
            float[] readBuffer = ArrayPool<float>.Shared.Rent(readBufferLength);
            try
            {
                int samplesRead;
                while ((samplesRead = provider.Read(readBuffer.AsSpan(0, readBufferLength))) > 0)
                {
                    ct.ThrowIfCancellationRequested();

                    int frameCount = samplesRead / 2;
                    if (frameCount == 0) continue;

                    int oldCount = leftList.Count;
                    int newCount = oldCount + frameCount;
                    CollectionsMarshal.SetCount(leftList, newCount);
                    CollectionsMarshal.SetCount(rightList, newCount);

                    ReadOnlySpan<float> src = readBuffer.AsSpan(0, frameCount * 2);
                    Span<float> dstL = CollectionsMarshal.AsSpan(leftList).Slice(oldCount, frameCount);
                    Span<float> dstR = CollectionsMarshal.AsSpan(rightList).Slice(oldCount, frameCount);

                    for (int i = 0; i < frameCount; i++)
                    {
                        int srcIdx = i * 2;
                        dstL[i] = src[srcIdx];
                        dstR[i] = src[srcIdx + 1];
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(readBuffer);
            }

            return new AudioBuffer(leftList.ToArray(), rightList.ToArray(), TargetSampleRate);
        }, ct);
    }

    /// <summary>
    /// 24-bit PCM または 32-bit IEEE Float WAV として書き出す
    /// </summary>
    public static Task SaveAsWavAsync(
        string outputPath,
        AudioBuffer buffer,
        bool as32BitFloat = false,
        CancellationToken ct = default)
    {
        return Task.Run(() =>
        {
            WaveFormat format = as32BitFloat
                ? WaveFormat.CreateIeeeFloatWaveFormat(buffer.SampleRate, 2)
                : new WaveFormat(buffer.SampleRate, 24, 2);

            using var writer = new WaveFileWriter(outputPath, format);

            int totalFrames = buffer.SampleCount;
            ReadOnlySpan<float> left = buffer.Left.AsSpan(0, totalFrames);
            ReadOnlySpan<float> right = buffer.Right.AsSpan(0, totalFrames);

            // チャンク単位でインターリーブし一括書き出し（WriteSample の毎サンプル呼び出しを回避）
            int chunkSampleCount = WriteChunkFrames * 2;
            float[] interleaved = ArrayPool<float>.Shared.Rent(chunkSampleCount);
            try
            {
                int offset = 0;
                while (offset < totalFrames)
                {
                    ct.ThrowIfCancellationRequested();

                    int frames = Math.Min(WriteChunkFrames, totalFrames - offset);
                    ReadOnlySpan<float> srcL = left.Slice(offset, frames);
                    ReadOnlySpan<float> srcR = right.Slice(offset, frames);
                    Span<float> dst = interleaved.AsSpan(0, frames * 2);

                    if (as32BitFloat)
                    {
                        for (int i = 0; i < frames; i++)
                        {
                            int dstIdx = i * 2;
                            dst[dstIdx] = srcL[i];
                            dst[dstIdx + 1] = srcR[i];
                        }
                    }
                    else
                    {
                        // クリップ防止（32-bit float以外の場合）
                        for (int i = 0; i < frames; i++)
                        {
                            int dstIdx = i * 2;
                            dst[dstIdx] = Math.Clamp(srcL[i], -1.0f, 1.0f);
                            dst[dstIdx + 1] = Math.Clamp(srcR[i], -1.0f, 1.0f);
                        }
                    }

                    writer.WriteSamples(interleaved, 0, frames * 2);
                    offset += frames;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(interleaved);
            }
        }, ct);
    }
}