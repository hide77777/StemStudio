using CommunityToolkit.Mvvm.ComponentModel;
using StemStudio.Core.Audio;
using StemStudio.Core.Localization;
using System.Text.Json;

namespace StemStudio.ViewModels;

public sealed class ExportedStemRecord
{
    public string StemKey { get; set; } = string.Empty;
    public string FileName { get; set; } = string.Empty;
    public bool IsReprocessed { get; set; }
    public bool Export32BitFloat { get; set; }
    public DateTimeOffset ExportedAt { get; set; }
}

public sealed class FolderSessionData
{
    public string SourceFilePath { get; set; } = string.Empty;
    public string BaseBassFileName { get; set; } = string.Empty;
    public string ModelFileName { get; set; } = string.Empty;
    public bool UseGpu { get; set; } = true;
    public float OverlapRatio { get; set; } = 0.75f;
    public bool Export32BitFloat { get; set; }
    public List<string> SelectedStemKeys { get; set; } = [];
    public bool EnableBassClarityDsp { get; set; } = true;
    public bool EnableBassInpainting { get; set; } = true;
    public double BassInpaintStrength { get; set; } = 0.65;
    public double BassLowEndDb { get; set; } = 1.0;
    public double BassHighPosDb { get; set; } = 4.5;
    public double BassAttackDb { get; set; } = 5.0;
    public double BassDenseBoostDb { get; set; } = 6.0;
    public float ReverbReduceRatio { get; set; } = 0.25f;
    public string BassAnalysisSummary { get; set; } = string.Empty;
    public string BassInpaintSummary { get; set; } = string.Empty;
    public List<ExportedStemRecord> ExportedStems { get; set; } = [];
}

public partial class FileSessionTab : ObservableObject
{
    public const string SessionFileName = "stemforge_session.json";
    private static readonly JsonSerializerOptions IndentedJsonOptions = new() { WriteIndented = true };

    public string FilePath { get; }
    public string? DirectBassStemOverridePath { get; set; }
    public string? BaseBassFileName { get; set; }

    [ObservableProperty]
    public partial string Title { get; set; }

    [ObservableProperty]
    public partial string AudioInfoText { get; set; }

    [ObservableProperty]
    public partial string StatusMessage { get; set; }

    [ObservableProperty]
    public partial double ProgressValue { get; set; }

    [ObservableProperty]
    public partial bool EnableBassClarityDsp { get; set; }

    [ObservableProperty]
    public partial bool EnableBassInpainting { get; set; }

    [ObservableProperty]
    public partial double BassInpaintStrength { get; set; }

    [ObservableProperty]
    public partial string BassInpaintSummary { get; set; }

    [ObservableProperty]
    public partial double BassLowEndDb { get; set; }

    [ObservableProperty]
    public partial double BassHighPosDb { get; set; }

    [ObservableProperty]
    public partial double BassAttackDb { get; set; }

    [ObservableProperty]
    public partial double BassDenseBoostDb { get; set; }

    [ObservableProperty]
    public partial string BassAnalysisSummary { get; set; }

    public Dictionary<string, AudioBuffer>? CachedRawStems { get; set; }
    public string? CachedModelFileName { get; set; }
    public float CachedOverlapRatio { get; set; } = 0.75f;
    public bool CachedUseGpu { get; set; } = true;
    public bool CachedExport32BitFloat { get; set; }
    public float CachedReverbReduceRatio { get; set; } = 0.25f;
    public List<string> CachedSelectedStemKeys { get; } = [];
    public List<ExportedStemRecord> ExportedStems { get; } = [];

    public string OutputDirectoryPath
    {
        get
        {
            if (Directory.Exists(FilePath)) return FilePath;
            string baseDir = Path.GetDirectoryName(FilePath) ?? AppContext.BaseDirectory;
            string songName = Path.GetFileNameWithoutExtension(FilePath);
            string stemsDir = Path.Combine(baseDir, $"{songName}_stems");
            if (Directory.Exists(stemsDir)) return stemsDir;
            if (File.Exists(Path.Combine(baseDir, SessionFileName))) return baseDir;
            return stemsDir;
        }
    }

    public string SessionJsonPath => Path.Combine(OutputDirectoryPath, SessionFileName);

    public string BassInpaintStrengthText => $"{(int)Math.Round(BassInpaintStrength * 100)}%";
    public string BassLowEndText => $"{BassLowEndDb:+0.0;-0.0;0.0} dB";
    public string BassHighPosText => $"{BassHighPosDb:+0.0;-0.0;0.0} dB";
    public string BassAttackText => $"{BassAttackDb:+0.0;-0.0;0.0} dB";
    public string BassDenseBoostText => $"{BassDenseBoostDb:+0.0;-0.0;0.0} dB";

    partial void OnBassInpaintStrengthChanged(double value) => OnPropertyChanged(nameof(BassInpaintStrengthText));
    partial void OnBassLowEndDbChanged(double value) => OnPropertyChanged(nameof(BassLowEndText));
    partial void OnBassHighPosDbChanged(double value) => OnPropertyChanged(nameof(BassHighPosText));
    partial void OnBassAttackDbChanged(double value) => OnPropertyChanged(nameof(BassAttackText));
    partial void OnBassDenseBoostDbChanged(double value) => OnPropertyChanged(nameof(BassDenseBoostText));

    public FileSessionTab(string filePath, string? directBassStemOverridePath = null)
    {
        var loc = LocalizationService.Instance;
        FilePath = filePath;
        DirectBassStemOverridePath = directBassStemOverridePath;
        ProgressValue = 0;
        EnableBassClarityDsp = true;
        EnableBassInpainting = true;
        BassInpaintStrength = 0.65;
        BassLowEndDb = 1.0;
        BassHighPosDb = 4.5;
        BassAttackDb = 5.0;
        BassDenseBoostDb = 6.0;
        Title = Directory.Exists(filePath)
            ? new DirectoryInfo(filePath).Name
            : Path.GetFileName(filePath);
        StatusMessage = loc.Get("StatusFileReady");
        BassInpaintSummary = loc.Get("InpaintDefaultSummary");
        BassAnalysisSummary = loc.Get("DspDefaultSummary");
        AudioInfoText = BuildAudioInfoText();

        TryLoadSessionFromFolder();
    }

    public string BuildAudioInfoText()
    {
        var loc = LocalizationService.Instance;
        if (Directory.Exists(FilePath))
        {
            return loc.Format("FolderInfoFormat", FilePath);
        }

        var ext = Path.GetExtension(FilePath).TrimStart('.').ToUpperInvariant();
        var sizeMb = File.Exists(FilePath) ? new FileInfo(FilePath).Length / (1024.0 * 1024.0) : 0.0;
        return loc.Format("FileInfoFormat", ext, sizeMb);
    }

    public void RefreshLocalizedTexts()
    {
        var loc = LocalizationService.Instance;
        AudioInfoText = BuildAudioInfoText();
        if (CachedRawStems is null && ExportedStems.Count == 0)
        {
            StatusMessage = loc.Get("StatusFileReady");
            BassInpaintSummary = loc.Get("InpaintDefaultSummary");
            BassAnalysisSummary = loc.Get("DspDefaultSummary");
        }
        else if (ExportedStems.Count > 0)
        {
            string modelInfo = string.IsNullOrWhiteSpace(CachedModelFileName) ? "" : $" / {CachedModelFileName}";
            StatusMessage = loc.Format("StatusSessionLoaded", ExportedStems.Count, modelInfo);
        }
    }

    public bool TryLoadSessionFromFolder()
    {
        try
        {
            if (!File.Exists(SessionJsonPath)) return false;

            string json = File.ReadAllText(SessionJsonPath);
            var data = JsonSerializer.Deserialize<FolderSessionData>(json);
            if (data is null) return false;

            EnableBassClarityDsp = data.EnableBassClarityDsp;
            EnableBassInpainting = data.EnableBassInpainting;
            BassInpaintStrength = data.BassInpaintStrength;
            BassLowEndDb = data.BassLowEndDb;
            BassHighPosDb = data.BassHighPosDb;
            BassAttackDb = data.BassAttackDb;
            BassDenseBoostDb = data.BassDenseBoostDb;
            CachedReverbReduceRatio = data.ReverbReduceRatio;
            CachedModelFileName = string.IsNullOrWhiteSpace(data.ModelFileName) ? null : data.ModelFileName;
            CachedOverlapRatio = data.OverlapRatio > 0 ? data.OverlapRatio : 0.75f;
            CachedUseGpu = data.UseGpu;
            CachedExport32BitFloat = data.Export32BitFloat;

            if (!string.IsNullOrWhiteSpace(data.BaseBassFileName))
                BaseBassFileName = data.BaseBassFileName;
            if (!string.IsNullOrWhiteSpace(data.BassAnalysisSummary))
                BassAnalysisSummary = data.BassAnalysisSummary;
            if (!string.IsNullOrWhiteSpace(data.BassInpaintSummary))
                BassInpaintSummary = data.BassInpaintSummary;

            CachedSelectedStemKeys.Clear();
            CachedSelectedStemKeys.AddRange(data.SelectedStemKeys);

            ExportedStems.Clear();
            ExportedStems.AddRange(data.ExportedStems);

            if (ExportedStems.Count > 0 || FindBaseBassFile() is not null)
            {
                string modelInfo = string.IsNullOrWhiteSpace(data.ModelFileName) ? "" : $" / {data.ModelFileName}";
                StatusMessage = LocalizationService.Instance.Format("StatusSessionLoaded", ExportedStems.Count, modelInfo);
            }

            return true;
        }
        catch
        {
            return false;
        }
    }

    public void SaveSessionToFolder(
        string modelFileName,
        bool useGpu,
        float overlapRatio,
        bool export32BitFloat,
        IEnumerable<string> selectedStemKeys)
    {
        try
        {
            Directory.CreateDirectory(OutputDirectoryPath);

            CachedModelFileName = modelFileName;
            CachedUseGpu = useGpu;
            CachedOverlapRatio = overlapRatio;
            CachedExport32BitFloat = export32BitFloat;
            CachedSelectedStemKeys.Clear();
            CachedSelectedStemKeys.AddRange(selectedStemKeys);

            var data = new FolderSessionData
            {
                SourceFilePath = Directory.Exists(FilePath) ? string.Empty : FilePath,
                BaseBassFileName = BaseBassFileName ?? string.Empty,
                ModelFileName = modelFileName,
                UseGpu = useGpu,
                OverlapRatio = overlapRatio,
                Export32BitFloat = export32BitFloat,
                SelectedStemKeys = [.. CachedSelectedStemKeys],
                EnableBassClarityDsp = EnableBassClarityDsp,
                EnableBassInpainting = EnableBassInpainting,
                BassInpaintStrength = BassInpaintStrength,
                BassLowEndDb = BassLowEndDb,
                BassHighPosDb = BassHighPosDb,
                BassAttackDb = BassAttackDb,
                BassDenseBoostDb = BassDenseBoostDb,
                ReverbReduceRatio = CachedReverbReduceRatio,
                BassAnalysisSummary = BassAnalysisSummary,
                BassInpaintSummary = BassInpaintSummary,
                ExportedStems = [.. ExportedStems]
            };

            File.WriteAllText(SessionJsonPath, JsonSerializer.Serialize(data, IndentedJsonOptions));
        }
        catch
        {
            // セッション保存失敗時は本処理を止めない
        }
    }

    public string? FindBaseBassFile()
    {
        if (!string.IsNullOrWhiteSpace(DirectBassStemOverridePath) &&
            File.Exists(DirectBassStemOverridePath))
        {
            return DirectBassStemOverridePath;
        }

        if (!Directory.Exists(OutputDirectoryPath)) return null;

        if (!string.IsNullOrWhiteSpace(BaseBassFileName))
        {
            string recordedPath = Path.Combine(OutputDirectoryPath, BaseBassFileName);
            if (File.Exists(recordedPath)) return recordedPath;
        }

        var initialRecord = ExportedStems
            .Where(r => string.Equals(r.StemKey, "bass", StringComparison.OrdinalIgnoreCase) && !r.IsReprocessed)
            .OrderByDescending(r => r.ExportedAt)
            .FirstOrDefault();

        if (initialRecord is not null)
        {
            string initialPath = Path.Combine(OutputDirectoryPath, initialRecord.FileName);
            if (File.Exists(initialPath)) return initialPath;
        }

        string songName = Path.GetFileNameWithoutExtension(FilePath);
        string prefix = $"{songName}_bass";

        var exactOrNumbered = Directory.GetFiles(OutputDirectoryPath, "*.wav")
            .Where(p =>
            {
                string name = Path.GetFileNameWithoutExtension(p);
                return string.Equals(name, prefix, StringComparison.OrdinalIgnoreCase) ||
                       name.StartsWith(prefix + "_", StringComparison.OrdinalIgnoreCase);
            })
            .OrderBy(File.GetCreationTimeUtc)
            .ToList();

        if (exactOrNumbered.Count > 0) return exactOrNumbered.First();

        return Directory.GetFiles(OutputDirectoryPath, "*.wav")
            .Where(p => Path.GetFileNameWithoutExtension(p)
                .Contains("_bass", StringComparison.OrdinalIgnoreCase))
            .OrderBy(File.GetCreationTimeUtc)
            .FirstOrDefault();
    }
}

