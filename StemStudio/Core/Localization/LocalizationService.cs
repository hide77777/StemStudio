using System.ComponentModel;
using System.Globalization;

namespace StemStudio.Core.Localization;

public sealed class LanguageOption(string code, string displayName)
{
    public string Code { get; } = code;
    public string DisplayName { get; } = displayName;
    public override string ToString() => DisplayName;
}

public sealed class LocalizationService : INotifyPropertyChanged
{
    public static LocalizationService Instance { get; } = new();

    private string _currentLanguageCode = "en";

    public event PropertyChangedEventHandler? PropertyChanged;

    public IReadOnlyList<LanguageOption> SupportedLanguages { get; } = (LanguageOption[])
    [
        new("en", "English"),
        new("ja", "日本語"),
        new("zh", "简体中文")
    ];

    public string CurrentLanguageCode
    {
        get => _currentLanguageCode;
        set
        {
            string normalized = NormalizeCode(value);
            if (!string.Equals(_currentLanguageCode, normalized, StringComparison.OrdinalIgnoreCase))
            {
                _currentLanguageCode = normalized;
                // 空文字を通知することで、x:Bind された全 UI プロパティを一括更新する
                PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(string.Empty));
            }
        }
    }

    private LocalizationService() { }

    private static string NormalizeCode(string? code)
    {
        if (string.IsNullOrWhiteSpace(code)) return "en";
        if (code.StartsWith("ja", StringComparison.OrdinalIgnoreCase)) return "ja";
        if (code.StartsWith("zh", StringComparison.OrdinalIgnoreCase)) return "zh";
        return "en";
    }

    public string Get(string key)
    {
        if (!Lookup.TryGetValue(key, out var entry))
        {
            return key;
        }

        string text = _currentLanguageCode switch
        {
            "ja" => entry.Ja,
            "zh" => entry.Zh,
            _ => entry.En
        };

        return string.IsNullOrEmpty(text) ? entry.En : text;
    }

    public string Format(string key, params object[] args)
    {
        string template = Get(key);
        try
        {
            return string.Format(CultureInfo.CurrentCulture, template, args);
        }
        catch
        {
            return template;
        }
    }

    // --- XAML {x:Bind} 用プロパティ（28項目） ---
    public string AppSubtitle => Get(nameof(AppSubtitle));
    public string BrowseButton => Get(nameof(BrowseButton));
    public string SectionStemsTitle => Get(nameof(SectionStemsTitle));
    public string SectionSettingsTitle => Get(nameof(SectionSettingsTitle));
    public string LabelAiModel => Get(nameof(LabelAiModel));
    public string TooltipManageModels => Get(nameof(TooltipManageModels));
    public string LabelGpuAccel => Get(nameof(LabelGpuAccel));
    public string ToggleGpuOn => Get(nameof(ToggleGpuOn));
    public string ToggleGpuOff => Get(nameof(ToggleGpuOff));
    public string LabelOverlapRatio => Get(nameof(LabelOverlapRatio));
    public string HintOverlapRatio => Get(nameof(HintOverlapRatio));
    public string LabelBitDepth => Get(nameof(LabelBitDepth));
    public string ToggleBit32 => Get(nameof(ToggleBit32));
    public string ToggleBit24 => Get(nameof(ToggleBit24));
    public string LabelInpainting => Get(nameof(LabelInpainting));
    public string ToggleInpaintOn => Get(nameof(ToggleInpaintOn));
    public string ToggleInpaintOff => Get(nameof(ToggleInpaintOff));
    public string LabelDonorBlend => Get(nameof(LabelDonorBlend));
    public string LabelBassDsp => Get(nameof(LabelBassDsp));
    public string ToggleDspOn => Get(nameof(ToggleDspOn));
    public string ToggleDspOff => Get(nameof(ToggleDspOff));
    public string LabelLowEnd => Get(nameof(LabelLowEnd));
    public string LabelHighPos => Get(nameof(LabelHighPos));
    public string LabelAttack => Get(nameof(LabelAttack));
    public string LabelDenseBoost => Get(nameof(LabelDenseBoost));
    public string ButtonResetAnalysis => Get(nameof(ButtonResetAnalysis));
    public string ButtonReprocess => Get(nameof(ButtonReprocess));
    public string ButtonSeparate => Get(nameof(ButtonSeparate));

    // =========================================================================
    // 機能順・全言語統合テーブル (Key, 日本語, English, 简体中文)
    // =========================================================================
    private static readonly (string Key, string Ja, string En, string Zh)[] Entries =
    [
        // --- 1. ヘッダー・ファイル選択エリア ---
        ("AppSubtitle",
            "AI ネイティブ音源分離 & クラリティ抽出エンジン (CUDA)",
            "AI Native Stem Separation & Clarity Engine (CUDA)",
            "AI 原生音轨分离与清晰度增强引擎 (CUDA)"),
        ("DropAreaDefaultTitle",
            "オーディオファイルまたはフォルダをドラッグ＆ドロップ",
            "Drag & drop audio files or output folders here",
            "拖动音频文件或文件夹"),
        ("DropAreaDefaultInfo",
            "対応形式: WAV, MP3, FLAC, M4A, OGG / 書き出し済みフォルダ・ステムWAV",
            "Supported: WAV, MP3, FLAC, M4A, OGG / Exported stem folders & WAVs",
            "支持格式: WAV, MP3, FLAC, M4A, OGG / 已导出的分轨文件夹及 WAV"),
        ("FolderInfoFormat",
            "エクスポート済みフォルダ | 出力先: {0}",
            "Exported Folder | Output: {0}",
            "已导出文件夹 | 输出目录: {0}"),
        ("FileInfoFormat",
            "フォーマット: {0} | サイズ: {1:F1} MB | 音声仕様: 44.1kHz Stereo Float",
            "Format: {0} | Size: {1:F1} MB | Audio Format: 44.1kHz Stereo Float",
            "格式: {0} | 大小: {1:F1} MB | 音频规格: 44.1kHz Stereo Float"),
        ("BrowseButton",
            "ファイルを選択...",
            "Browse...",
            "选择文件..."),

        // --- 2. 抽出・書き出しパート選択 ---
        ("SectionStemsTitle",
            "パート選択",
            "Select Stems to Export",
            "选择要提取导出的音轨"),
        ("StemVocalsName",
            "ボーカル",
            "Vocals",
            "主唱"),
        ("StemVocalsDesc",
            "メインボーカル・コーラス・空間エフェクト",
            "Lead vocals, backing vocals & spatial effects",
            "主唱、和声及空间混响效果"),
        ("StemGuitarName",
            "ギター",
            "Guitar",
            "吉他"),
        ("StemGuitarDesc",
            "エレキ・アコースティックギター（6パートモデルのみ）",
            "Electric & acoustic guitars (6-stem model only)",
            "电吉他与木吉他（仅限 6轨模型）"),
        ("StemBassName",
            "ベース",
            "Bass",
            "贝斯"),
        ("StemBassDesc",
            "エレキ・アコースティック・スラップ",
            "Electric, acoustic & slap bass",
            "电贝斯、原声贝斯及 Slap 贝斯"),
        ("StemDrumsName",
            "ドラム",
            "Drums",
            "鼓组"),
        ("StemDrumsDesc",
            "キック・スネア・タム・シンバル類",
            "Kick, snare, toms & cymbals",
            "底鼓、军鼓、桶鼓及镲片"),
        ("StemPianoName",
            "キーボード / ピアノ",
            "Keyboard / Piano",
            "键盘 / 钢琴"),
        ("StemPianoDesc",
            "ピアノ・エレピ・シンセ・鍵盤類（6パートモデルのみ）",
            "Piano, electric piano, synths & keys (6-stem model only)",
            "钢琴、电钢、合成器及键盘乐器（仅限 6轨模型）"),
        ("StemOtherName",
            "その他",
            "Other",
            "其他 "),
        ("StemOtherDesc",
            "ストリングス・ブラス・SE・その他楽器（4パートモデルではギター・鍵盤含む）",
            "Strings, brass, FX & other instruments (includes guitar/keys in 4-part model)",
            "弦乐、管乐、音效及其他乐器（4-part 模型下包含吉他与键盘）"),

        // --- 3. 推論 & 出力設定 ---
        ("SectionSettingsTitle",
            "推論 & 出力設定",
            "Inference & Output Settings",
            "推理与输出设置"),
        ("LabelAiModel",
            "AI 分離モデル",
            "AI Separation Model",
            "AI 分离模型"),
        ("ModelDesc4StemBass",
            "4パート高精度ファインチューニング（ベース抽出・低ノイズ最優先）",
            "4-stem fine-tuned model (prioritizes clean bass extraction & low bleed)",
            "4 轨高精度微调模型（优先保证贝斯纯净度与低串音）"),
        ("ModelDesc4StemFt",
            "4パート高精度ファインチューニング（drums / bass / other / vocals）",
            "4-stem fine-tuned high-precision model (drums / bass / other / vocals)",
            "4 轨高精度微调模型（drums / bass / other / vocals）"),
        ("ModelDesc6Stem",
            "6パート分離（guitar / piano 含む）",
            "6-stem separation model (includes guitar / piano)",
            "6 轨分离模型（包含 guitar / piano）"),
        ("ModelDescGeneric4",
            "4パート ONNX モデル",
            "4-stem ONNX model",
            "4 轨 ONNX 模型"),
        ("ModelDescGeneric6",
            "6パート ONNX モデル",
            "6-stem ONNX model",
            "6 轨 ONNX 模型"),
        ("ModelDescMissing",
            "Models フォルダに .onnx ファイルを配置してください",
            "Place .onnx model files inside the Models folder",
            "请将 .onnx 模型文件放入 Models 文件夹"),
        ("LabelGpuAccel",
            "GPU アクセラレーション (CUDA)",
            "GPU Acceleration (CUDA)",
            "GPU 硬件加速 (CUDA)"),
        ("ToggleGpuOn",
            "有効 (高速)",
            "Enabled (Fast)",
            "开启 (高速)"),
        ("ToggleGpuOff",
            "無効 (CPU)",
            "Disabled (CPU)",
            "关闭 (CPU)"),
        ("LabelOverlapRatio",
            "Overlap-Add 重なり率（アタック解像度）",
            "Overlap-Add Ratio (Transient Resolution)",
            "Overlap-Add 重叠率（瞬态解析度）"),
        ("HintOverlapRatio",
            "標準: 0.50 / 細かいフレーズ・ベース重視: 0.75",
            "Standard: 0.50 / Intricate phrases & bass focus: 0.75",
            "标准: 0.50 / 复杂乐句与贝斯细节优先: 0.75"),
        ("LabelBitDepth",
            "WAV 出力ビット深度",
            "WAV Output Bit Depth",
            "WAV 输出位深度"),
        ("ToggleBit32",
            "32-bit Float",
            "32-bit Float",
            "32-bit Float"),
        ("ToggleBit24",
            "24-bit PCM",
            "24-bit PCM",
            "24-bit PCM"),

        // --- 4. AI 生成補完 & ベース明瞭化 DSP ---
        ("LabelInpainting",
            "AI 生成補完（調・スケール解析 ＆ 欠損波形修復）",
            "AI Harmonic Inpainting (Key/Scale Analysis & Repair)",
            "AI 谐波补全（调性分析与缺损波形修复）"),
        ("ToggleInpaintOn",
            "有効（同曲クリーン波形から修復）",
            "Enabled (Repair from clean song harmonics)",
            "开启（基于同曲纯净谐波修复）"),
        ("ToggleInpaintOff",
            "無効",
            "Disabled",
            "关闭"),
        ("InpaintDefaultSummary",
            "AI分離を実行すると曲の調・スケール解析と欠損修復を行います",
            "Run AI separation to analyze key/scale and repair masked sections",
            "执行 AI 分离后将自动分析乐曲调性并修复掩蔽区段"),
        ("InpaintDisabledSummary",
            "AI生成補完：無効",
            "AI Harmonic Inpainting: Disabled",
            "AI 谐波补全：已关闭"),
        ("InpaintReportSummary",
            "推定調: {0} | 倍音学習音数: {1}音 | 密集・欠損補完: {2}区間 ({3:F1}%)",
            "Key: {0} | Learned Notes: {1} | Repaired: {2} frames ({3:F1}%)",
            "推测调性: {0} | 学习音阶数: {1}音 | 密集/缺损修复: {2}区段 ({3:F1}%)"),
        ("LabelDonorBlend",
            "ドナー波形ブレンド強度",
            "Donor Waveform Blend Strength",
            "参考波形混合强度"),
        ("LabelBassDsp",
            "ベース自動解析 & 明瞭化 DSP",
            "Bass Auto-Analysis & Clarity DSP",
            "贝斯自动分析与清晰度 DSP"),
        ("ToggleDspOn",
            "有効（曲別自動解析＋微調整）",
            "Enabled (Per-song auto-analysis + fine-tuning)",
            "开启（按曲目自动分析 + 微调）"),
        ("ToggleDspOff",
            "無効（AI生出力）",
            "Disabled (Raw AI output)",
            "关闭（AI 原始输出）"),
        ("DspDefaultSummary",
            "AI分離を実行すると曲のベース特性を自動解析します",
            "Run AI separation to auto-analyze bass characteristics",
            "执行 AI 分离后将自动分析该曲目的贝斯频响特征"),
        ("LabelLowEnd",
            "ローエンド (4弦開放の太さ)",
            "Low End (Open 4th-string weight)",
            "低频下潜 (四弦空弦厚度)"),
        ("LabelHighPos",
            "ハイポジション (12F以上の音程)",
            "High Position (12th-fret+ note clarity)",
            "高把位清晰度 (12品以上音高)"),
        ("LabelAttack",
            "ピッキングアタック (粒立ち・輪郭)",
            "Picking Attack (Definition & contour)",
            "拨弦瞬态 (颗粒感与轮廓)"),
        ("LabelDenseBoost",
            "密集パート補償 (2:48等の埋もれ救済)",
            "Dense Section Boost (2:48+ masking rescue)",
            "密集段落补偿 (2:48等混音掩蔽救援)"),
        ("ButtonResetAnalysis",
            "自動解析値にリセット",
            "Reset to Auto-Analyzed",
            "重置为自动分析值"),

        // --- 5. フッター・ボタン・ステータスメッセージ ---
        ("ButtonReprocess",
            "DSP再適用",
            "Reapply DSP",
            "重新应用 DSP"),
        ("ButtonSeparate",
            "分離&書き出し",
            "Separate & Export",
            "分离并导出"),
        ("StatusIdle",
            "待機中（CUDA GPU 推論対応）",
            "Ready (CUDA GPU Inference Supported)",
            "就绪（支持 CUDA GPU 推理）"),
        ("StatusFileReady",
            "準備完了。「分離&書き出し」を押してください。",
            "Ready. Click \"Separate & Export\".",
            "准备就绪，请点击“分离并导出”。"),
        ("StatusSessionLoaded",
            "セッション復元済 ({0}件記録{1})。「DSP再適用」が可能です。",
            "Session restored ({0} exported{1}). \"Reapply DSP\" is available.",
            "已恢复会话（{0}条导出记录{1}），可直接点击“重新应用 DSP”。"),
        ("StatusResetDone",
            "自動解析の推奨パラメータに戻しました。「DSP再適用」で即書き出しできます。",
            "Reset to auto-analyzed values. Click \"Reapply DSP\" to export.",
            "已恢复为自动分析推荐参数，点击“重新应用 DSP”即可导出。"),
        ("StatusPreparing",
            "準備中...",
            "Preparing...",
            "准备中..."),
        ("StatusNoModel",
            "エラー: モデルが見つかりません ({0})",
            "Error: Model not found ({0})",
            "错误：找不到模型文件 ({0})"),
        ("StatusNoStemsSelected",
            "有効な書き出しパートを1つ以上選択してください。",
            "Select at least one valid stem to export.",
            "请至少选择一个有效的导出音轨。"),
        ("StatusStep1Decode",
            "1/3 音声ファイルをデコード・44.1kHz正規化中... {0:F1}% ({1:F1}秒)",
            "1/3 Decoding & normalizing to 44.1kHz... {0:F1}% ({1:F1}s)",
            "1/3 正在解码并归一化至 44.1kHz... {0:F1}% ({1:F1}秒)"),
        ("StatusStep1Done",
            "1/3 音声デコード・44.1kHz正規化 完了 (100%)",
            "1/3 Audio decode & 44.1kHz normalization complete (100%)",
            "1/3 音频解码与 44.1kHz 归一化完成 (100%)"),
        ("StatusStep2Ai",
            "2/3 AIモデル ({0}) で音源分離中... {1:F1}% ({2:F1}秒)",
            "2/3 Separating stems with {0}... {1:F1}% ({2:F1}s)",
            "2/3 正在使用 {0} 进行音轨分离... {1:F1}% ({2:F1}秒)"),
        ("StatusStep2Done",
            "2/3 AIモデル音源分離 完了 (100%)",
            "2/3 AI stem separation complete (100%)",
            "2/3 AI 音轨分离完成 (100%)"),
        ("StatusStep3Init",
            "3/3 スケール解析・生成補完・DSP処理＆書き出し中... 0.0%",
            "3/3 Analyzing scale, inpainting, DSP & exporting... 0.0%",
            "3/3 正在分析调性、谐波补全、DSP 处理并导出... 0.0%"),
        ("StatusStep3Inpaint",
            "3/3 ベースのスケール解析・生成補完中... {0:F1}% ({1:F1}秒)",
            "3/3 Analyzing bass scale & harmonic inpainting... {0:F1}% ({1:F1}s)",
            "3/3 正在分析贝斯音阶与谐波补全... {0:F1}% ({1:F1}秒)"),
        ("StatusStep3Dsp",
            "3/3 ベース明瞭化DSP適用中... {0:F1}% ({1:F1}秒)",
            "3/3 Applying bass clarity DSP... {0:F1}% ({1:F1}s)",
            "3/3 正在应用贝斯清晰度 DSP... {0:F1}% ({1:F1}秒)"),
        ("StatusStep3Write",
            "3/3 WAV書き出し中 ({0})... {1:F1}% ({2:F1}秒)",
            "3/3 Exporting WAV ({0})... {1:F1}% ({2:F1}s)",
            "3/3 正在导出 WAV ({0})... {1:F1}% ({2:F1}秒)"),
        ("StatusStep3Progress",
            "3/3 処理中... {0:F1}%",
            "3/3 Processing... {0:F1}%",
            "3/3 处理中... {0:F1}%"),
        ("StatusReprocessStep1Init",
            "1/2 基準ベース読込・スケール解析・生成補完を実行中... 0.0%",
            "1/2 Loading reference bass & running inpainting... 0.0%",
            "1/2 正在读取基准贝斯并执行调性分析与补全... 0.0%"),
        ("StatusReprocessStep1Run",
            "1/2 スケール解析・生成補完を実行中... {0:F1}% ({1:F1}秒)",
            "1/2 Analyzing scale & harmonic inpainting... {0:F1}% ({1:F1}s)",
            "1/2 正在分析音阶与谐波补全... {0:F1}% ({1:F1}秒)"),
        ("StatusReprocessStep2Init",
            "2/2 明瞭化DSP適用中... 0.0%",
            "2/2 Applying clarity DSP... 0.0%",
            "2/2 正在应用清晰度 DSP... 0.0%"),
        ("StatusReprocessStep2Dsp",
            "明瞭化DSP適用中",
            "Applying clarity DSP",
            "正在应用清晰度 DSP"),
        ("StatusReprocessStep2Write",
            "WAVファイル書き出し中",
            "Writing WAV file",
            "正在写入 WAV 文件"),
        ("StatusReprocessStep2Progress",
            "2/2 {0}... {1:F1}% ({2:F1}秒)",
            "2/2 {0}... {1:F1}% ({2:F1}s)",
            "2/2 {0}... {1:F1}% ({2:F1}秒)"),
        ("StatusReprocessNoBass",
            "エラー: 再適用できる基準ベースWAVが見つかりません。先に分離を実行してください。",
            "Error: No reference bass WAV found. Run separation first.",
            "错误：未找到基准贝斯 WAV 文件，请先执行一次分离。"),
        ("StatusReprocessDone",
            "再書き出し完了！ ({0:F2}秒 / 元:{1}) [{2}] -> {3}",
            "Re-export complete! ({0:F2}s / src: {1}) [{2}] -> {3}",
            "重新导出完成！({0:F2}秒 / 源:{1}) [{2}] -> {3}"),
        ("StatusAllDone",
            "完了！ ({0}合計 {1:F1}秒) [{2}{3}]{4}",
            "Complete! ({0}total {1:F1}s) [{2}{3}]{4}",
            "完成！({0}总计 {1:F1}秒) [{2}{3}]{4}"),
        ("StatusCanceled",
            "処理をキャンセルしました。",
            "Processing canceled.",
            "已取消处理。"),
        ("StatusError",
            "エラーが発生しました: {0}",
            "Error: {0}",
            "发生错误: {0}"),
        ("TagCacheUsed",
            "キャッシュ利用・",
            "Cached / ",
            "使用缓存 · "),
        ("TagInpaintAndDsp",
            "生成補完 + Bass DSP",
            "Inpainting + Bass DSP",
            "谐波补全 + Bass DSP"),
        ("TagInpaintOnly",
            "生成補完のみ",
            "Inpainting Only",
            "仅谐波补全"),
        ("TagDspOnly",
            "Bass DSPのみ",
            "Bass DSP Only",
            "仅 Bass DSP"),
        ("TagRawOutput",
            "AI生出力",
            "Raw AI Output",
            "AI 原始输出"),
        ("TagPlusInpaintDsp",
            " + 生成補完/DSP",
            " + Inpainting/DSP",
            " + 谐波补全/DSP"),

        // --- 6. モデル管理ダイアログ・カタログ・Phase 2 推論エンジン ---
        ("TooltipManageModels",
            "AI 分離モデルのダウンロード・管理",
            "Download & Manage AI Separation Models",
            "下载与管理 AI 分离模型"),
        ("ModelMgrTitle",
            "AI 分離モデル管理 (Hugging Face)",
            "AI Separation Model Manager (Hugging Face)",
            "AI 分离模型管理 (Hugging Face)"),
        ("ModelMgrSaveDir",
            "保存先: {0}",
            "Save directory: {0}",
            "保存路径: {0}"),
        ("ModelMgrClose",
            "閉じる",
            "Close",
            "关闭"),
        ("ModelMgrImportLocal",
            "ローカルから追加 (.onnx / .model.json)",
            "Import from Local (.onnx / .model.json)",
            "从本地导入 (.onnx / .model.json)"),
        ("ModelMgrImportSuccess",
            "モデル「{0}」をインポートしました",
            "Imported model \"{0}\"",
            "已导入模型 \"{0}\""),
        ("ModelMgrImportInvalid",
            "有効な .onnx モデルファイルを選択してください",
            "Please select a valid .onnx model file",
            "请选择有效的 .onnx 模型文件"),
        ("ModelMgrMetaFormat",
            "{0}  •  約 {1:F0} MB  •  {2}",
            "{0}  •  ~{1:F0} MB  •  {2}",
            "{0}  •  约 {1:F0} MB  •  {2}"),
        ("ModelMgrBtnDownload",
            "ダウンロード",
            "Download",
            "下载"),
        ("ModelMgrBtnCancel",
            "キャンセル",
            "Cancel",
            "取消"),
        ("ModelMgrBtnDelete",
            "削除",
            "Delete",
            "删除"),
        ("ModelMgrStatusInstalled",
            "導入済み",
            "Installed",
            "已安装"),
        ("ModelMgrStatusNotInstalled",
            "未導入",
            "Not Installed",
            "未安装"),
        ("ModelMgrStatusConnecting",
            "接続中...",
            "Connecting...",
            "连接中..."),
        ("ModelMgrStatusProgress",
            "{0:F1}% ({1:F1} / {2:F1} MB)  {3:F1} MB/s",
            "{0:F1}% ({1:F1} / {2:F1} MB)  {3:F1} MB/s",
            "{0:F1}% ({1:F1} / {2:F1} MB)  {3:F1} MB/s"),
        ("ModelMgrStatusDone",
            "導入済み（ダウンロード完了）",
            "Installed (Download complete)",
            "已安装（下载完成）"),
        ("ModelMgrStatusCanceled",
            "キャンセルしました",
            "Canceled",
            "已取消"),
        ("ModelMgrStatusDeleted",
            "削除しました",
            "Deleted",
            "已删除"),
        ("ModelMgrStatusDownloadFail",
            "失敗: {0}",
            "Failed: {0}",
            "失败: {0}"),
        ("ModelMgrStatusDeleteFail",
            "削除失敗: {0}",
            "Delete failed: {0}",
            "删除失败: {0}"),
        ("CatalogDescHtDemucsFtVocals",
            "ボーカル抽出に特化したファインチューニング済み 4 パートモデル",
            "Fine-tuned 4-stem model specialized for vocal extraction",
            "专为人声提取微调的 4 轨模型"),
        ("CatalogDescHtDemucsFtDrums",
            "ドラム抽出に特化したファインチューニング済み 4 パートモデル",
            "Fine-tuned 4-stem model specialized for drum extraction",
            "专为鼓组提取微调的 4 轨模型"),
        ("CatalogDescHtDemucsFtBass",
            "ベース抽出に特化したファインチューニング済み 4 パートモデル",
            "Fine-tuned 4-stem model specialized for bass extraction",
            "专为贝斯提取微调的 4 轨模型"),
        ("CatalogDescHtDemucsFtOther",
            "ギター・シンセ等のその他パートに特化した 4 パートモデル",
            "Fine-tuned 4-stem model specialized for other instruments (guitar, synth, etc.)",
            "专为吉他、合成器等其他乐器微调的 4 轨模型"),
        ("CatalogDescHtDemucs4s",
            "バランス重視の標準 4 パートモデル（単一モデルで全パート同時分離）",
            "Balanced standard 4-stem model (separates all 4 stems simultaneously)",
            "均衡型标准 4 轨模型（单模型同时分离全部 4 轨）"),
        ("CatalogDescHtDemucs6s",
            "ギターとピアノを独立分離できる 6 パートモデル",
            "6-stem model capable of separating guitar and piano independently",
            "可独立分离吉他与钢琴的 6 轨模型"),
        ("CatalogDescBsRoFormerVocals",
            "最高峰のボーカル分離精度を持つ BS-RoFormer 特化モデル",
            "State-of-the-art BS-RoFormer model specialized for vocal separation",
            "具备顶尖人声分离精度的 BS-RoFormer 专用模型"),
        ("CatalogDescMelRoFormerGuitar",
            "歪みギターやアコギの分離に特化した Mel-Band RoFormer モデル",
            "Mel-Band RoFormer model specialized for electric and acoustic guitar separation",
            "专为电吉他与木吉他分离优化的 Mel-Band RoFormer 模型"),
        ("CatalogDescMelRoFormerPiano",
            "ピアノの倍音と減衰を忠実に抽出する Mel-Band RoFormer モデル",
            "Mel-Band RoFormer model specialized for faithful piano separation",
            "忠实提取钢琴泛音与延音的 Mel-Band RoFormer 模型"),
        ("CatalogDescScNetXl",
            "低域位相とアタック再現に優れた高精度 4 パート分離モデル (SCNet XL)",
            "High-precision 4-stem model with superior low-end phase and transient fidelity (SCNet XL)",
            "低频相位与瞬态还原出色的 4 轨高精度分离模型 (SCNet XL)"),
        ("StatusEngineInitError",
            "推論エンジンの初期化に失敗しました: {0}",
            "Failed to initialize inference engine: {0}",
            "推理引擎初始化失败: {0}"),
        ("StatusMetadataInvalid",
            "モデルメタデータ (.model.json) の読み込みに失敗しました: {0}",
            "Failed to load model metadata (.model.json): {0}",
            "加载模型元数据 (.model.json) 失败: {0}"),

        // --- 7. AI 分離モデル ドロップダウン カテゴリ見出し ---
        ("ModelCategoryVocals",
            "ボーカル",
            "Vocals",
            "主唱"),
        ("ModelCategoryGuitar",
            "ギター",
            "Guitar",
            "吉他"),
        ("ModelCategoryBass",
            "ベース",
            "Bass",
            "贝斯"),
        ("ModelCategoryDrums",
            "ドラム",
            "Drums",
            "鼓组"),
        ("ModelCategoryPiano",
            "ピアノ（キーボード）",
            "Piano (Keyboard)",
            "钢琴（键盘）"),
        ("ModelCategoryOther",
            "その他",
            "Other",
            "其他")
    ];

    // Entries の初期化完了後に Lookup を構築するため、必ず Entries より後ろに宣言する
    private static readonly Dictionary<string, (string Ja, string En, string Zh)> Lookup = BuildLookup();

    private static Dictionary<string, (string Ja, string En, string Zh)> BuildLookup()
    {
        var lookup = new Dictionary<string, (string Ja, string En, string Zh)>(Entries.Length, StringComparer.Ordinal);
        foreach (var entry in Entries)
        {
            lookup[entry.Key] = (entry.Ja, entry.En, entry.Zh);
        }
        return lookup;
    }
}