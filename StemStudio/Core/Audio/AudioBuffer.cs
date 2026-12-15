namespace StemStudio.Core.Audio;

public sealed class AudioBuffer
{
    public float[] Left { get; }
    public float[] Right { get; }
    public int SampleRate { get; }
    public int SampleCount => Left.Length;
    public double DurationSeconds => (double)SampleCount / SampleRate;

    public AudioBuffer(float[] left, float[] right, int sampleRate)
    {
        if (left.Length != right.Length)
            throw new ArgumentException("Left and Right channels must have the same length.");

        Left = left;
        Right = right;
        SampleRate = sampleRate;
    }

    public static AudioBuffer CreateSilent(int sampleCount, int sampleRate) =>
        new(new float[sampleCount], new float[sampleCount], sampleRate);
}