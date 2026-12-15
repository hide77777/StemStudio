using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Microsoft.UI.Dispatching;
using StemStudio.Core.AI;
using StemStudio.Core.Audio;
using StemStudio.Core.DSP;
using StemStudio.Core.Localization;
using StemStudio.Core.Settings;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Text.Json;

namespace StemStudio.ViewModels;

public partial class MainViewModel : ObservableObject
{
    private const string DefaultModelFileName = "htdemucs_6s.onnx";
    private const float MinOverlapRatio = 0.10f;
    private const float MaxOverlapRatio = 0.85f;

    private static readonly string[] SixStemOrder =
        ["drums", "bass", "other", "vocals", "guitar", "piano"];

    private readonly DispatcherQueue? _dispatcherQueue;
    private bool _isInitializingSettings = true;
    private bool _isSwitchingTab;
    private ModelOptionItem? _lastValidSelectedModel;

    public LocalizationService Loc => LocalizationService.Instance;
    public IReadOnlyList<LanguageOption> SupportedLanguages => Loc.SupportedLanguages;

    [ObservableProperty]
    public partial LanguageOption? SelectedLanguage { get; set; }

    partial void OnSelectedLanguageChanged(LanguageOption? value)
    {
        if (value is null) return;
        Loc.CurrentLanguageCode = value.Code;
        ApplyLocalizationToDynamicTexts();
        SaveUserSettings();
    }

    public ObservableCollection<FileSessionTab> FileTabs { get; } = [];

    [ObservableProperty]
    public partial FileSessionTab? SelectedTab { get; set; }

    [ObservableProperty]
    public partial string InputFilePath { get; set; }

    [ObservableProperty]
    public partial string InputFileName { get; set; }

    [ObservableProperty]
    public partial string AudioInfoText { get; set; }

    [ObservableProperty]
    public partial string StatusMessage { get; set; }

    [ObservableProperty]
    public partial double ProgressValue { get; set; }

    [ObservableProperty]
    public partial bool IsProcessing { get; set; }

    [ObservableProperty]
    public partial bool UseGpu { get; set; }

    [ObservableProperty]
    public partial bool Export32BitFloat { get; set; }

    [ObservableProperty]
    public partial float OverlapRatio { get; set; }

    [ObservableProperty]
    public partial bool EnableBassClarityDsp { get; set; }

    [ObservableProperty]
    public partial bool EnableBassInpainting { get; set; }

    [ObservableProperty]
    public partial double BassInpaintStrength { get; set; }

    [ObservableProperty]
    public partial string BassInpaintSummary { get; set; }

    public string BassInpaintStrengthText => $"{(int)Math.Round(BassInpaintStrength * 100)}%";

    partial void OnBassInpaintStrengthChanged(double value)
    {
        OnPropertyChanged(nameof(BassInpaintStrengthText));
        SyncToSelectedTab(tab => tab.BassInpaintStrength = value);
    }

    [ObservableProperty]
    public partial ModelOptionItem? SelectedModel { get; set; }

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

    public string BassLowEndText => $"{BassLowEndDb:+0.0;-0.0;0.0} dB";
    public string BassHighPosText => $"{BassHighPosDb:+0.0;-0.0;0.0} dB";
    public string BassAttackText => $"{BassAttackDb:+0.0;-0.0;0.0} dB";
    public string BassDenseBoostText => $"{BassDenseBoostDb:+0.0;-0.0;0.0} dB";

    partial void OnBassLowEndDbChanged(double value)
    {
        OnPropertyChanged(nameof(BassLowEndText));
        SyncToSelectedTab(tab => tab.BassLowEndDb = value);
    }

    partial void OnBassHighPosDbChanged(double value)
    {
        OnPropertyChanged(nameof(BassHighPosText));
        SyncToSelectedTab(tab => tab.BassHighPosDb = value);
    }

    partial void OnBassAttackDbChanged(double value)
    {
        OnPropertyChanged(nameof(BassAttackText));
        SyncToSelectedTab(tab => tab.BassAttackDb = value);
    }

    partial void OnBassDenseBoostDbChanged(double value)
    {
        OnPropertyChanged(nameof(BassDenseBoostText));
        SyncToSelectedTab(tab => tab.BassDenseBoostDb = value);
    }

    public bool HasCachedBassStem =>
        !IsProcessing &&
        SelectedTab is not null &&
        (SelectedTab.CachedRawStems?.ContainsKey("bass") == true ||
         SelectedTab.FindBaseBassFile() is not null);

    public ObservableCollection<ModelOptionItem> AvailableModels { get; } = [];

    public string? LastDirectory { get; private set; }

    public ObservableCollection<StemOptionItem> StemOptions { get; } =
    [
        new("vocals", "StemVocalsName", "StemVocalsDesc"),
        new("guitar", "StemGuitarName", "StemGuitarDesc"),
        new("bass", "StemBassName", "StemBassDesc"),
        new("drums", "StemDrumsName", "StemDrumsDesc"),
        new("piano", "StemPianoName", "StemPianoDesc"),
        new("other", "StemOtherName", "StemOtherDesc")
    ];

    public MainViewModel()
    {
        InputFilePath = string.Empty;
        InputFileName = string.Empty;
        AudioInfoText = string.Empty;
        StatusMessage = string.Empty;
        ProgressValue = 0;
        IsProcessing = false;
        UseGpu = true;
        Export32BitFloat = false;
        OverlapRatio = 0.75f;
        EnableBassClarityDsp = true;
        EnableBassInpainting = true;
        BassInpaintStrength = 0.65;
        BassInpaintSummary = string.Empty;
        BassLowEndDb = 1.0;
        BassHighPosDb = 4.5;
        BassAttackDb = 5.0;
        BassDenseBoostDb = 6.0;
        BassAnalysisSummary = string.Empty;

        _dispatcherQueue = DispatcherQueue.GetForCurrentThread();
        RefreshAvailableModels();
        LoadUserSettings();
        ApplyLocalizationToDynamicTexts();
    }

    private void RunWithoutTabSync(Action action)
    {
        bool previous = _isSwitchingTab;
        _isSwitchingTab = true;
        try
        {
            action();
        }
        finally
        {
            _isSwitchingTab = previous;
        }
    }

    private void SyncToSelectedTab(Action<FileSessionTab> update)
    {
        if (!_isSwitchingTab && SelectedTab is not null)
        {
            update(SelectedTab);
        }
    }

    private void ApplyDefaultTexts()
    {
        InputFileName = Loc.Get("DropAreaDefaultTitle");
        AudioInfoText = Loc.Get("DropAreaDefaultInfo");
        StatusMessage = Loc.Get("StatusIdle");
        BassAnalysisSummary = Loc.Get("DspDefaultSummary");
        BassInpaintSummary = Loc.Get("InpaintDefaultSummary");
    }

    private ModelOptionItem? FindModelByFileName(string? fileName) =>
        string.IsNullOrWhiteSpace(fileName)
            ? null
            : AvailableModels.FirstOrDefault(m =>
                !m.IsCategoryHeader &&
                string.Equals(m.FileName, fileName, StringComparison.OrdinalIgnoreCase));

    private ModelOptionItem? FirstSelectableModel() =>
        AvailableModels.FirstOrDefault(m => !m.IsCategoryHeader);

    private IEnumerable<string> GetSelectedAvailableStemKeys() =>
        StemOptions.Where(x => x.IsSelected && x.IsAvailable).Select(x => x.Key);

    private void SaveTabSession(
        FileSessionTab tab,
        string? modelFileName = null,
        IEnumerable<string>? selectedStemKeys = null)
    {
        string resolvedModel = modelFileName
            ?? (SelectedModel is { IsCategoryHeader: false } validModel ? validModel.FileName : null)
            ?? tab.CachedModelFileName
            ?? DefaultModelFileName;

        tab.SaveSessionToFolder(
            resolvedModel,
            UseGpu,
            OverlapRatio,
            Export32BitFloat,
            selectedStemKeys ?? GetSelectedAvailableStemKeys());
    }

    private void UpdateInpaintSummary(FileSessionTab tab, string summary)
    {
        tab.BassInpaintSummary = summary;
        if (ReferenceEquals(SelectedTab, tab))
        {
            BassInpaintSummary = summary;
        }
    }

    private static FolderSessionData? TryReadSessionData(string sessionPath)
    {
        if (!File.Exists(sessionPath)) return null;
        try
        {
            return JsonSerializer.Deserialize<FolderSessionData>(File.ReadAllText(sessionPath));
        }
        catch
        {
            return null;
        }
    }

    private static async Task<(AudioBuffer? Buffer, string SourceLabel)> TryLoadSourceBassAsync(
        FileSessionTab tab,
        CancellationToken ct)
    {
        if (tab.CachedRawStems is not null && tab.CachedRawStems.TryGetValue("bass", out var memBass))
        {
            return (memBass, "Cache");
        }

        string? exportedBass = tab.FindBaseBassFile();
        if (!string.IsNullOrWhiteSpace(exportedBass) && File.Exists(exportedBass))
        {
            var loaded = await AudioIoService.LoadAs44100StereoAsync(exportedBass, ct);
            return (loaded, Path.GetFileName(exportedBass));
        }

        return (null, string.Empty);
    }

    private void ApplyLocalizationToDynamicTexts()
    {
        foreach (var stem in StemOptions) stem.RefreshLocalization();
        foreach (var model in AvailableModels) model.RefreshLocalization();
        foreach (var tab in FileTabs) tab.RefreshLocalizedTexts();

        if (SelectedTab is null)
        {
            ApplyDefaultTexts();
        }
        else
        {
            AudioInfoText = SelectedTab.AudioInfoText;
            StatusMessage = SelectedTab.StatusMessage;
            BassAnalysisSummary = SelectedTab.BassAnalysisSummary;
            BassInpaintSummary = SelectedTab.BassInpaintSummary;
        }
    }

    partial void OnSelectedTabChanged(FileSessionTab? value)
    {
        RunWithoutTabSync(() =>
        {
            if (value is null)
            {
                InputFilePath = string.Empty;
                ProgressValue = 0;
                ApplyDefaultTexts();
                return;
            }

            InputFilePath = value.FilePath;
            InputFileName = value.Title;
            LastDirectory = Directory.Exists(value.FilePath)
                ? value.FilePath
                : Path.GetDirectoryName(value.FilePath);
            AudioInfoText = value.AudioInfoText;
            StatusMessage = value.StatusMessage;
            ProgressValue = value.ProgressValue;
            EnableBassClarityDsp = value.EnableBassClarityDsp;
            EnableBassInpainting = value.EnableBassInpainting;
            BassInpaintStrength = value.BassInpaintStrength;
            BassInpaintSummary = value.BassInpaintSummary;
            BassLowEndDb = value.BassLowEndDb;
            BassHighPosDb = value.BassHighPosDb;
            BassAttackDb = value.BassAttackDb;
            BassDenseBoostDb = value.BassDenseBoostDb;
            BassAnalysisSummary = value.BassAnalysisSummary;

            if (!string.IsNullOrWhiteSpace(value.CachedModelFileName))
            {
                var matchedModel = FindModelByFileName(value.CachedModelFileName);
                if (matchedModel is not null) SelectedModel = matchedModel;
                UseGpu = value.CachedUseGpu;
                OverlapRatio = Math.Clamp(value.CachedOverlapRatio, MinOverlapRatio, MaxOverlapRatio);
                Export32BitFloat = value.CachedExport32BitFloat;
            }

            if (value.CachedSelectedStemKeys.Count > 0)
            {
                var keySet = value.CachedSelectedStemKeys.ToHashSet(StringComparer.OrdinalIgnoreCase);
                foreach (var stem in StemOptions) stem.IsSelected = keySet.Contains(stem.Key);
            }
        });

        NotifyActionStates();
    }

    private void NotifyActionStates()
    {
        OnPropertyChanged(nameof(CanStartSeparation));
        OnPropertyChanged(nameof(CanSelectFile));
        OnPropertyChanged(nameof(HasCachedBassStem));
        StartSeparationCommand.NotifyCanExecuteChanged();
        ReprocessBassOnlyCommand.NotifyCanExecuteChanged();
        ResetAutoAnalysisCommand.NotifyCanExecuteChanged();
    }

    private void UpdateUiProgress(FileSessionTab? targetTab, double pct, string message)
    {
        void Apply()
        {
            if (targetTab is not null)
            {
                targetTab.ProgressValue = pct;
                targetTab.StatusMessage = message;
            }
            if (ReferenceEquals(SelectedTab, targetTab))
            {
                ProgressValue = pct;
                StatusMessage = message;
            }
        }

        if (_dispatcherQueue is null || _dispatcherQueue.HasThreadAccess) Apply();
        else _dispatcherQueue.TryEnqueue(Apply);
    }

    private sealed class ActionProgress<T>(Action<T> handler) : IProgress<T>
    {
        public void Report(T value) => handler(value);
    }

    public void RefreshAvailableModels(string? preferredFileName = null)
    {
        string? previousSelectedFileName = preferredFileName
            ?? (SelectedModel is { IsCategoryHeader: false } currentValid ? currentValid.FileName : _lastValidSelectedModel?.FileName);
        string modelsDir = Path.Combine(AppContext.BaseDirectory, "Models");
        AvailableModels.Clear();

        var detectedModels = new List<ModelOptionItem>();

        if (Directory.Exists(modelsDir))
        {
            var catalogEntries = ModelCatalog.GetAll(modelsDir);
            var onnxFiles = Directory.GetFiles(modelsDir, "*.onnx")
                                     .Select(Path.GetFileName)
                                     .Where(f => !string.IsNullOrEmpty(f))
                                     .Select(f => f!)
                                     .OrderBy(f => f.Contains("ft", StringComparison.OrdinalIgnoreCase) ? 0 : 1)
                                     .ThenBy(f => f, StringComparer.OrdinalIgnoreCase);

            foreach (string fileName in onnxFiles)
            {
                string fullPath = Path.Combine(modelsDir, fileName);
                var catalogEntry = catalogEntries.FirstOrDefault(c =>
                    string.Equals(c.FileName, fileName, StringComparison.OrdinalIgnoreCase));

                // 1. サイドカー .model.json を最優先で読み込み
                if (ModelMetadata.TryLoadForModel(fullPath, out var metadata) && metadata is not null)
                {
                    string displayBase = !string.IsNullOrWhiteSpace(metadata.DisplayName)
                        ? metadata.DisplayName
                        : (catalogEntry?.DisplayName ?? Path.GetFileNameWithoutExtension(fileName));

                    var effectiveStems = metadata.GetEffectiveStems();
                    IReadOnlyList<string> supportedStems = effectiveStems.Count > 0
                        ? effectiveStems
                        : (catalogEntry?.GetSupportedStems() ?? ModelCatalog.GetDefaultStems(metadata.Architecture));

                    detectedModels.Add(new ModelOptionItem(
                        fileName: fileName,
                        displayName: $"{displayBase} ({fileName})",
                        architecture: metadata.Architecture,
                        supportedStems: supportedStems,
                        descriptionKey: catalogEntry?.DescriptionKey ?? string.Empty,
                        fallbackDescription: catalogEntry?.FallbackDescription,
                        metadata: metadata,
                        catalogEntry: catalogEntry,
                        category: ModelOptionItem.DetectCategory(displayBase)));
                    continue;
                }

                // 2. カタログ定義（組み込み + custom_catalog.json）を参照
                if (catalogEntry is not null)
                {
                    detectedModels.Add(new ModelOptionItem(
                        fileName: fileName,
                        displayName: $"{catalogEntry.DisplayName} ({fileName})",
                        architecture: catalogEntry.Architecture,
                        supportedStems: catalogEntry.GetSupportedStems(),
                        descriptionKey: catalogEntry.DescriptionKey,
                        fallbackDescription: catalogEntry.FallbackDescription,
                        catalogEntry: catalogEntry,
                        category: ModelOptionItem.DetectCategory(catalogEntry.DisplayName)));
                    continue;
                }

                // 3. カタログ外・メタデータなしの独自 .onnx ファイル向けフォールバック
                ModelArchitecture fallbackArch = SeparationEngineFactory.ResolveArchitecture(fullPath);
                IReadOnlyList<string> fallbackStems = ModelCatalog.GetDefaultStems(fallbackArch);
                string descKey = fallbackArch == ModelArchitecture.HtDemucs6 ? "ModelDescGeneric6" : "ModelDescGeneric4";
                detectedModels.Add(new ModelOptionItem(
                    fileName: fileName,
                    displayName: fileName,
                    architecture: fallbackArch,
                    supportedStems: fallbackStems,
                    descriptionKey: descKey,
                    category: ModelOptionItem.DetectCategory(fileName)));
            }
        }

        if (detectedModels.Count == 0)
        {
            detectedModels.Add(new ModelOptionItem(
                fileName: DefaultModelFileName,
                displayName: $"HTDemucs 6s ({DefaultModelFileName})",
                architecture: ModelArchitecture.HtDemucs6,
                supportedStems: SixStemOrder,
                descriptionKey: "ModelDescMissing",
                category: ModelCategory.Other));
        }

        // カテゴリ定義順（ボーカル / ギター / ベース / ドラム / ピアノ / その他）で見出し付きグループを構築
        foreach (ModelCategory category in Enum.GetValues<ModelCategory>())
        {
            var group = detectedModels
                .Where(m => m.Category == category)
                .OrderBy(m => m.DisplayName, StringComparer.OrdinalIgnoreCase)
                .ToList();

            if (group.Count == 0)
            {
                continue;
            }

            AvailableModels.Add(ModelOptionItem.CreateCategoryHeader(category));
            foreach (var model in group)
            {
                AvailableModels.Add(model);
            }
        }

        // ダウンロード・インポート直後のモデル、または元の選択状態を復元（見出しは絶対に選択しない）
        var target = FindModelByFileName(previousSelectedFileName)
            ?? FirstSelectableModel();

        if (target is not null)
        {
            _lastValidSelectedModel = target;
            SelectedModel = target;
        }

        UpdateStemAvailability();
    }

    private void LoadUserSettings()
    {
        _isInitializingSettings = true;
        try
        {
            var settings = AppSettingsService.Load();

            Loc.CurrentLanguageCode = settings.LanguageCode;
            SelectedLanguage = SupportedLanguages.FirstOrDefault(l =>
                string.Equals(l.Code, Loc.CurrentLanguageCode, StringComparison.OrdinalIgnoreCase))
                ?? SupportedLanguages[0];

            UseGpu = settings.UseGpu;
            OverlapRatio = Math.Clamp(settings.OverlapRatio, MinOverlapRatio, MaxOverlapRatio);
            Export32BitFloat = settings.Export32BitFloat;
            EnableBassClarityDsp = settings.EnableBassClarityDsp;
            LastDirectory = settings.LastDirectory;

            SelectedModel = FindModelByFileName(settings.SelectedModelFileName)
                ?? FirstSelectableModel();

            foreach (var item in StemOptions)
            {
                if (settings.SelectedStems.TryGetValue(item.Key, out bool isChecked))
                {
                    item.IsSelected = isChecked;
                }
                item.PropertyChanged += (_, e) =>
                {
                    if (e.PropertyName == nameof(StemOptionItem.IsSelected) && !_isSwitchingTab)
                        SaveUserSettings();
                };
            }

            UpdateStemAvailability();

            if (!string.IsNullOrWhiteSpace(settings.LastInputFilePath) &&
                (File.Exists(settings.LastInputFilePath) || Directory.Exists(settings.LastInputFilePath)))
            {
                OpenOrSelectFileTab(settings.LastInputFilePath, saveSettings: false);
            }
        }
        finally
        {
            _isInitializingSettings = false;
        }
    }

    public void SaveUserSettings()
    {
        if (_isInitializingSettings || _isSwitchingTab) return;

        var current = AppSettingsService.Load();
        current.LanguageCode = Loc.CurrentLanguageCode;
        current.UseGpu = UseGpu;
        current.OverlapRatio = OverlapRatio;
        current.Export32BitFloat = Export32BitFloat;
        current.EnableBassClarityDsp = EnableBassClarityDsp;
        if (SelectedModel is { IsCategoryHeader: false } validSelectedModel)
            current.SelectedModelFileName = validSelectedModel.FileName;
        current.LastInputFilePath = string.IsNullOrWhiteSpace(InputFilePath) ? null : InputFilePath;
        current.LastDirectory = LastDirectory;

        foreach (var item in StemOptions)
        {
            current.SelectedStems[item.Key] = item.IsSelected;
        }

        AppSettingsService.Save(current);
    }

    partial void OnSelectedModelChanged(ModelOptionItem? value)
    {
        if (value is { IsCategoryHeader: true })
        {
            var fallback = (_lastValidSelectedModel is { IsCategoryHeader: false } && AvailableModels.Contains(_lastValidSelectedModel))
                ? _lastValidSelectedModel
                : FirstSelectableModel();

            if (!ReferenceEquals(value, fallback))
            {
                SelectedModel = fallback;
            }
            return;
        }

        if (value is not null)
        {
            _lastValidSelectedModel = value;
        }

        UpdateStemAvailability();
        SaveUserSettings();
    }

    private void UpdateStemAvailability()
    {
        var currentModel = SelectedModel is { IsCategoryHeader: false } ? SelectedModel : _lastValidSelectedModel;
        foreach (var item in StemOptions)
        {
            item.IsAvailable = currentModel?.SupportsStem(item.Key) ?? true;
        }
    }

    partial void OnUseGpuChanged(bool value) => SaveUserSettings();

    partial void OnOverlapRatioChanged(float value)
    {
        OnPropertyChanged(nameof(OverlapRatioSliderValue));
        OnPropertyChanged(nameof(OverlapRatioDisplayText));
        SaveUserSettings();
    }

    partial void OnExport32BitFloatChanged(bool value) => SaveUserSettings();

    partial void OnEnableBassClarityDspChanged(bool value)
    {
        SyncToSelectedTab(tab => tab.EnableBassClarityDsp = value);
        SaveUserSettings();
    }

    partial void OnEnableBassInpaintingChanged(bool value) =>
        SyncToSelectedTab(tab => tab.EnableBassInpainting = value);

    public double OverlapRatioSliderValue
    {
        get => Math.Round(OverlapRatio, 2);
        set
        {
            float clamped = Math.Clamp((float)Math.Round(value, 2), MinOverlapRatio, MaxOverlapRatio);
            if (Math.Abs(OverlapRatio - clamped) > 0.001f) OverlapRatio = clamped;
        }
    }

    public string OverlapRatioDisplayText => $"{OverlapRatio:F2}";

    public bool CanStartSeparation => !IsProcessing && SelectedTab is not null && File.Exists(SelectedTab.FilePath);
    public bool CanSelectFile => !IsProcessing;

    partial void OnIsProcessingChanged(bool value) => NotifyActionStates();

    public void OpenOrSelectFileTab(string path, bool saveSettings = true)
    {
        if (string.IsNullOrWhiteSpace(path)) return;

        string targetPath = path;
        string? directBassOverride = null;

        if (Directory.Exists(path))
        {
            var data = TryReadSessionData(Path.Combine(path, FileSessionTab.SessionFileName));
            if (!string.IsNullOrWhiteSpace(data?.SourceFilePath) && File.Exists(data.SourceFilePath))
                targetPath = data.SourceFilePath;
        }
        else if (File.Exists(path))
        {
            string parentDir = Path.GetDirectoryName(path) ?? string.Empty;
            string sessionPath = Path.Combine(parentDir, FileSessionTab.SessionFileName);
            bool isBassFile = Path.GetFileNameWithoutExtension(path)
                .Contains("_bass", StringComparison.OrdinalIgnoreCase);

            if (isBassFile)
                directBassOverride = path;

            var data = TryReadSessionData(sessionPath);
            if (data is not null)
            {
                if (!string.IsNullOrWhiteSpace(data.SourceFilePath) && File.Exists(data.SourceFilePath))
                    targetPath = data.SourceFilePath;
                else if (Directory.Exists(parentDir))
                    targetPath = parentDir;
            }
        }
        else
        {
            return;
        }

        var existing = FileTabs.FirstOrDefault(t =>
            string.Equals(t.FilePath, targetPath, StringComparison.OrdinalIgnoreCase));

        if (existing is not null)
        {
            if (directBassOverride is not null) existing.DirectBassStemOverridePath = directBassOverride;
            existing.TryLoadSessionFromFolder();
            SelectedTab = existing;
        }
        else
        {
            var newTab = new FileSessionTab(targetPath, directBassOverride);
            FileTabs.Add(newTab);
            SelectedTab = newTab;
        }

        if (saveSettings) SaveUserSettings();
    }

    public void CloseFileTab(FileSessionTab? tab)
    {
        if (tab is null || IsProcessing) return;
        int idx = FileTabs.IndexOf(tab);
        if (idx < 0) return;

        FileTabs.RemoveAt(idx);
        if (ReferenceEquals(SelectedTab, tab))
        {
            SelectedTab = FileTabs.Count > 0
                ? FileTabs[Math.Clamp(idx - 1, 0, FileTabs.Count - 1)]
                : null;
            SaveUserSettings();
        }
    }

    public void SetInputFile(string path) => OpenOrSelectFileTab(path, saveSettings: true);

    private string FormatInpaintReport(InpaintingReport report)
    {
        if (report.CleanDonorNoteCount > 0)
        {
            return Loc.Format("InpaintReportSummary",
                report.DetectedKey,
                report.CleanDonorNoteCount,
                report.RepairedFrameCount,
                report.RepairedRatioPercent);
        }
        return report.SummaryText;
    }

    private void ApplyAutoAnalysisToTab(FileSessionTab tab, AudioBuffer rawBass)
    {
        var analyzed = BassClarityProcessor.Analyze(rawBass);
        tab.BassLowEndDb = analyzed.LowEndDb;
        tab.BassHighPosDb = analyzed.HighPosDb;
        tab.BassAttackDb = analyzed.AttackDb;
        tab.BassDenseBoostDb = analyzed.DenseBoostDb;
        tab.CachedReverbReduceRatio = analyzed.ReverbReduceRatio;
        tab.BassAnalysisSummary = analyzed.AnalysisSummary;

        if (ReferenceEquals(SelectedTab, tab))
        {
            RunWithoutTabSync(() =>
            {
                BassLowEndDb = tab.BassLowEndDb;
                BassHighPosDb = tab.BassHighPosDb;
                BassAttackDb = tab.BassAttackDb;
                BassDenseBoostDb = tab.BassDenseBoostDb;
                BassAnalysisSummary = tab.BassAnalysisSummary;
            });
        }
    }

    private static BassDspParameters BuildDspParametersForTab(FileSessionTab tab) => new()
    {
        LowEndDb = tab.BassLowEndDb,
        HighPosDb = tab.BassHighPosDb,
        AttackDb = tab.BassAttackDb,
        DenseBoostDb = tab.BassDenseBoostDb,
        ReverbReduceRatio = tab.CachedReverbReduceRatio
    };

    private static async Task RunWithRealtimeTickerAsync(
        Func<CancellationToken, Task> workAsync,
        Action<double> onTickElapsedSeconds,
        CancellationToken outerCt)
    {
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(outerCt);
        var sw = Stopwatch.StartNew();

        var tickerTask = Task.Run(async () =>
        {
            using var timer = new PeriodicTimer(TimeSpan.FromMilliseconds(50));
            try
            {
                while (await timer.WaitForNextTickAsync(linkedCts.Token))
                {
                    onTickElapsedSeconds(sw.Elapsed.TotalSeconds);
                }
            }
            catch (OperationCanceledException) { }
        }, CancellationToken.None);

        try
        {
            await workAsync(outerCt);
        }
        finally
        {
            await linkedCts.CancelAsync();
            await tickerTask;
        }
    }

    private static string GetUniqueOutputPath(string directory, string baseFileNameWithoutExt, string extension)
    {
        string candidate = Path.Combine(directory, $"{baseFileNameWithoutExt}{extension}");
        if (!File.Exists(candidate)) return candidate;

        int index = 1;
        while (true)
        {
            candidate = Path.Combine(directory, $"{baseFileNameWithoutExt}_{index:D2}{extension}");
            if (!File.Exists(candidate)) return candidate;
            index++;
        }
    }

    [RelayCommand(CanExecute = nameof(HasCachedBassStem))]
    private async Task ResetAutoAnalysisAsync(CancellationToken ct)
    {
        var tab = SelectedTab;
        if (tab is null) return;

        var (sourceBass, _) = await TryLoadSourceBassAsync(tab, ct);
        if (sourceBass is not null)
        {
            ApplyAutoAnalysisToTab(tab, sourceBass);
            SaveTabSession(tab);
            UpdateUiProgress(tab, tab.ProgressValue, Loc.Get("StatusResetDone"));
        }
    }

    [RelayCommand(CanExecute = nameof(HasCachedBassStem))]
    private async Task ReprocessBassOnlyAsync(CancellationToken ct)
    {
        var tab = SelectedTab;
        if (tab is null) return;

        IsProcessing = true;
        UpdateUiProgress(tab, 0, Loc.Get("StatusReprocessStep1Init"));
        var totalSw = Stopwatch.StartNew();

        try
        {
            var (loadedBass, sourceLabel) = await TryLoadSourceBassAsync(tab, ct);
            if (loadedBass is null)
            {
                UpdateUiProgress(tab, 0.0, Loc.Get("StatusReprocessNoBass"));
                return;
            }
            AudioBuffer rawBass = loadedBass;

            var stemsRef = tab.CachedRawStems;
            bool useInpaint = tab.EnableBassInpainting;
            double strength = tab.BassInpaintStrength;
            bool useDsp = tab.EnableBassClarityDsp;
            var dspParams = BuildDspParametersForTab(tab);

            AudioBuffer workingBuffer = rawBass;
            string inpaintSummary;

            if (useInpaint)
            {
                var step1Sw = Stopwatch.StartNew();
                var inpaintProgress = new ActionProgress<double>(p =>
                {
                    double pct = Math.Clamp(p * 100.0, 0.0, 100.0);
                    UpdateUiProgress(tab, pct, Loc.Format("StatusReprocessStep1Run", pct, step1Sw.Elapsed.TotalSeconds));
                });

                var (inpainted, report) = await Task.Run(() =>
                    BassInpaintingEngine.Process(rawBass, stemsRef, strength, inpaintProgress), ct);

                workingBuffer = inpainted;
                inpaintSummary = FormatInpaintReport(report);
            }
            else
            {
                inpaintSummary = Loc.Get("InpaintDisabledSummary");
            }

            UpdateInpaintSummary(tab, inpaintSummary);

            UpdateUiProgress(tab, 0.0, Loc.Get("StatusReprocessStep2Init"));
            double audioSec = Math.Max(1.0, rawBass.SampleCount / (double)rawBass.SampleRate);
            double estDspSec = useDsp ? Math.Max(0.25, audioSec * 0.004) : 0.05;
            double estWriteSec = Math.Max(0.15, audioSec * 0.002);
            double estTotalStep2Sec = estDspSec + estWriteSec;

            string baseTitle = Directory.Exists(tab.FilePath)
                ? new DirectoryInfo(tab.FilePath).Name.Replace("_stems", "", StringComparison.OrdinalIgnoreCase)
                : Path.GetFileNameWithoutExtension(tab.FilePath);
            string outputDir = tab.OutputDirectoryPath;
            Directory.CreateDirectory(outputDir);
            string outFile = GetUniqueOutputPath(outputDir, $"{baseTitle}_bass", ".wav");

            await RunWithRealtimeTickerAsync(
                async token =>
                {
                    AudioBuffer finalBuffer = useDsp
                        ? await Task.Run(() => BassClarityProcessor.Process(workingBuffer, dspParams), token)
                        : workingBuffer;

                    await AudioIoService.SaveAsWavAsync(outFile, finalBuffer, Export32BitFloat, token);
                },
                elapsedSec =>
                {
                    double pct = Math.Min(98.0, (elapsedSec / estTotalStep2Sec) * 100.0);
                    string subLabel = pct < 70.0
                        ? Loc.Get("StatusReprocessStep2Dsp")
                        : Loc.Get("StatusReprocessStep2Write");
                    UpdateUiProgress(tab, pct, Loc.Format("StatusReprocessStep2Progress", subLabel, pct, elapsedSec));
                },
                ct);

            tab.ExportedStems.Add(new ExportedStemRecord
            {
                StemKey = "bass",
                FileName = Path.GetFileName(outFile),
                IsReprocessed = true,
                Export32BitFloat = Export32BitFloat,
                ExportedAt = DateTimeOffset.Now
            });

            SaveTabSession(tab);

            totalSw.Stop();
            string tag = (useInpaint, useDsp) switch
            {
                (true, true) => Loc.Get("TagInpaintAndDsp"),
                (true, false) => Loc.Get("TagInpaintOnly"),
                (false, true) => Loc.Get("TagDspOnly"),
                _ => Loc.Get("TagRawOutput")
            };
            UpdateUiProgress(tab, 100.0,
                Loc.Format("StatusReprocessDone", totalSw.Elapsed.TotalSeconds, sourceLabel, tag, Path.GetFileName(outFile)));
        }
        catch (Exception ex)
        {
            UpdateUiProgress(tab, 0.0, Loc.Format("StatusError", ex.Message));
        }
        finally
        {
            IsProcessing = false;
        }
    }

    [RelayCommand(CanExecute = nameof(CanStartSeparation))]
    private async Task StartSeparationAsync(CancellationToken ct)
    {
        var tab = SelectedTab;
        if (tab is null || !File.Exists(tab.FilePath)) return;

        string modelFileName = SelectedModel is { IsCategoryHeader: false } selectedValid
            ? selectedValid.FileName
            : (_lastValidSelectedModel?.FileName ?? DefaultModelFileName);
        string modelPath = Path.Combine(AppContext.BaseDirectory, "Models", modelFileName);
        if (!File.Exists(modelPath))
        {
            UpdateUiProgress(tab, 0.0, Loc.Format("StatusNoModel", modelPath));
            return;
        }

        var selectedKeys = GetSelectedAvailableStemKeys().ToHashSet();

        if (selectedKeys.Count == 0)
        {
            UpdateUiProgress(tab, 0.0, Loc.Get("StatusNoStemsSelected"));
            return;
        }

        IsProcessing = true;
        UpdateUiProgress(tab, 0.0, Loc.Get("StatusPreparing"));
        var totalSw = Stopwatch.StartNew();

        try
        {
            Dictionary<string, AudioBuffer> stems = null!;
            bool usedCache = false;

            if (tab.CachedRawStems is not null &&
                string.Equals(tab.CachedModelFileName, modelFileName, StringComparison.OrdinalIgnoreCase) &&
                Math.Abs(tab.CachedOverlapRatio - OverlapRatio) < 0.001f)
            {
                stems = tab.CachedRawStems;
                usedCache = true;
            }
            else
            {
                UpdateUiProgress(tab, 0.0, Loc.Format("StatusStep1Decode", 0.0, 0.0));
                var fileInfo = new FileInfo(tab.FilePath);
                double sizeMb = Math.Max(0.5, fileInfo.Length / (1024.0 * 1024.0));
                bool isWav = string.Equals(fileInfo.Extension, ".wav", StringComparison.OrdinalIgnoreCase);
                double estDecodeSec = Math.Max(0.35, sizeMb / (isWav ? 120.0 : 25.0));

                AudioBuffer inputBuffer = null!;
                await RunWithRealtimeTickerAsync(
                    async token =>
                    {
                        inputBuffer = await AudioIoService.LoadAs44100StereoAsync(tab.FilePath, token);
                    },
                    elapsedSec =>
                    {
                        double rawRatio = elapsedSec / estDecodeSec;
                        double pct = rawRatio <= 0.90
                            ? rawRatio * 100.0
                            : 90.0 + 8.0 * (1.0 - Math.Exp(-(rawRatio - 0.90) * 2.0));
                        pct = Math.Clamp(pct, 0.0, 98.0);
                        UpdateUiProgress(tab, pct, Loc.Format("StatusStep1Decode", pct, elapsedSec));
                    },
                    ct);

                UpdateUiProgress(tab, 100.0, Loc.Get("StatusStep1Done"));

                UpdateUiProgress(tab, 0.0, Loc.Format("StatusStep2Ai", modelFileName, 0.0, 0.0));
                double lastReportedAiRatio = 0.0;
                double lastReportedAiTime = totalSw.Elapsed.TotalSeconds;
                double estimatedTotalAiSec = Math.Max(2.0, (inputBuffer.SampleCount / 44100.0) * (UseGpu ? 0.18 : 1.5));

                var separationProgress = new ActionProgress<SeparationProgress>(p =>
                {
                    double ratio = Math.Clamp(p.Percentage / 100.0, 0.0, 1.0);
                    Volatile.Write(ref lastReportedAiRatio, ratio);
                    double nowSec = totalSw.Elapsed.TotalSeconds;
                    if (ratio > 0.02)
                    {
                        Volatile.Write(ref estimatedTotalAiSec, Math.Max(0.5, (nowSec - lastReportedAiTime) / ratio));
                    }
                });

                var separationOptions = new SeparationOptions(
                    UseGpu: UseGpu,
                    OverlapRatio: OverlapRatio,
                    RequestedStems: selectedKeys);

                await RunWithRealtimeTickerAsync(
                    async token =>
                    {
                        stems = await Task.Run(async () =>
                        {
                            using ISeparationEngine engine = SeparationEngineFactory.Create(
                                modelPath,
                                useGpu: UseGpu,
                                gpuDeviceId: 0);

                            return await engine.SeparateAsync(
                                inputBuffer,
                                separationOptions,
                                separationProgress,
                                token);
                        }, token);
                    },
                    elapsedSec =>
                    {
                        double reported = Volatile.Read(ref lastReportedAiRatio);
                        double estTotal = Volatile.Read(ref estimatedTotalAiSec);
                        double timeBasedRatio = Math.Min(0.99, elapsedSec / estTotal);
                        double blendedRatio = Math.Max(reported, Math.Min(reported + 0.08, timeBasedRatio));
                        double pct = Math.Clamp(blendedRatio * 100.0, 0.0, 99.0);
                        UpdateUiProgress(tab, pct, Loc.Format("StatusStep2Ai", modelFileName, pct, elapsedSec));
                    },
                    ct);

                UpdateUiProgress(tab, 100.0, Loc.Get("StatusStep2Done"));

                tab.CachedRawStems = stems;
                tab.CachedModelFileName = modelFileName;
                tab.CachedOverlapRatio = OverlapRatio;

                if (stems.TryGetValue("bass", out var rawBass))
                {
                    ApplyAutoAnalysisToTab(tab, rawBass);
                }
            }

            UpdateUiProgress(tab, 0.0, Loc.Get("StatusStep3Init"));
            string songName = Path.GetFileNameWithoutExtension(tab.FilePath);
            string outputDir = tab.OutputDirectoryPath;
            Directory.CreateDirectory(outputDir);

            string? lastWrittenFileName = null;
            bool useInpaint = tab.EnableBassInpainting;
            double strength = tab.BassInpaintStrength;
            bool useDsp = tab.EnableBassClarityDsp;
            var dspParams = BuildDspParametersForTab(tab);

            int totalTargets = selectedKeys.Count;
            int completedTargets = 0;

            foreach (var key in selectedKeys)
            {
                if (stems.TryGetValue(key, out var stemBuffer))
                {
                    double stemStartPct = 100.0 * completedTargets / totalTargets;
                    double stemSpanPct = 100.0 / totalTargets;
                    double audioSec = Math.Max(1.0, stemBuffer.SampleCount / (double)stemBuffer.SampleRate);

                    AudioBuffer finalBuffer = stemBuffer;

                    if (key == "bass")
                    {
                        if (useInpaint)
                        {
                            var inpaintSw = Stopwatch.StartNew();
                            var inpaintProgress = new ActionProgress<double>(p =>
                            {
                                double pct = stemStartPct + stemSpanPct * (Math.Clamp(p, 0.0, 1.0) * 0.55);
                                UpdateUiProgress(tab, pct, Loc.Format("StatusStep3Inpaint", pct, inpaintSw.Elapsed.TotalSeconds));
                            });

                            var (inpainted, report) = await Task.Run(() =>
                                BassInpaintingEngine.Process(stemBuffer, stems, strength, inpaintProgress), ct);

                            finalBuffer = inpainted;
                            UpdateInpaintSummary(tab, FormatInpaintReport(report));
                        }

                        if (useDsp)
                        {
                            double dspStartPct = stemStartPct + stemSpanPct * 0.55;
                            double dspSpanPct = stemSpanPct * 0.30;
                            double estDspSec = Math.Max(0.20, audioSec * 0.004);

                            await RunWithRealtimeTickerAsync(
                                async token =>
                                {
                                    finalBuffer = await Task.Run(() => BassClarityProcessor.Process(finalBuffer, dspParams), token);
                                },
                                elapsedSec =>
                                {
                                    double ratio = Math.Min(0.98, elapsedSec / estDspSec);
                                    double pct = dspStartPct + dspSpanPct * ratio;
                                    UpdateUiProgress(tab, pct, Loc.Format("StatusStep3Dsp", pct, elapsedSec));
                                },
                                ct);
                        }
                    }

                    double writeStartPct = key == "bass" ? (stemStartPct + stemSpanPct * 0.85) : stemStartPct;
                    double writeSpanPct = (stemStartPct + stemSpanPct) - writeStartPct;
                    double estWriteSec = Math.Max(0.15, audioSec * 0.002);
                    string outFile = GetUniqueOutputPath(outputDir, $"{songName}_{key}", ".wav");

                    await RunWithRealtimeTickerAsync(
                        async token =>
                        {
                            await AudioIoService.SaveAsWavAsync(outFile, finalBuffer, Export32BitFloat, token);
                        },
                        elapsedSec =>
                        {
                            double ratio = Math.Min(0.98, elapsedSec / estWriteSec);
                            double pct = writeStartPct + writeSpanPct * ratio;
                            UpdateUiProgress(tab, pct, Loc.Format("StatusStep3Write", key, pct, elapsedSec));
                        },
                        ct);

                    lastWrittenFileName = Path.GetFileName(outFile);

                    if (key == "bass" && string.IsNullOrWhiteSpace(tab.BaseBassFileName))
                    {
                        tab.BaseBassFileName = lastWrittenFileName;
                    }

                    tab.ExportedStems.Add(new ExportedStemRecord
                    {
                        StemKey = key,
                        FileName = lastWrittenFileName,
                        IsReprocessed = false,
                        Export32BitFloat = Export32BitFloat,
                        ExportedAt = DateTimeOffset.Now
                    });
                }

                completedTargets++;
                double step3Pct = Math.Clamp(100.0 * completedTargets / totalTargets, 0.0, 100.0);
                UpdateUiProgress(tab, step3Pct, Loc.Format("StatusStep3Progress", step3Pct));
            }

            SaveTabSession(tab, modelFileName, selectedKeys);

            totalSw.Stop();
            string cacheTag = usedCache ? Loc.Get("TagCacheUsed") : "";
            string dspTag = selectedKeys.Contains("bass") && (useInpaint || useDsp)
                ? Loc.Get("TagPlusInpaintDsp")
                : "";
            string savedInfo = lastWrittenFileName is not null ? $" -> {lastWrittenFileName}" : "";
            UpdateUiProgress(tab, 100.0,
                Loc.Format("StatusAllDone", cacheTag, totalSw.Elapsed.TotalSeconds, modelFileName, dspTag, savedInfo));
        }
        catch (OperationCanceledException)
        {
            UpdateUiProgress(tab, 0.0, Loc.Get("StatusCanceled"));
        }
        catch (Exception ex)
        {
            UpdateUiProgress(tab, 0.0, Loc.Format("StatusError", ex.Message));
        }
        finally
        {
            IsProcessing = false;
        }
    }
}