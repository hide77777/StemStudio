using System.Text.Json;
using System.Text.Json.Serialization;
using StemStudio.Core.Localization;

namespace StemStudio.Core.AI;

/// <summary>
/// 複素 STFT / iSTFT パラメータ定義（.model.json の stft セクション）
/// </summary>
public sealed class StftMetadata
{
    [JsonPropertyName("n_fft")]
    public int NFft { get; init; } = 2048;

    [JsonPropertyName("hop_length")]
    public int HopLength { get; init; } = 441;

    [JsonPropertyName("win_length")]
    public int WinLength { get; init; } = 2048;

    [JsonPropertyName("window")]
    public string Window { get; init; } = "hann";

    [JsonPropertyName("center")]
    public bool Center { get; init; } = true;

    [JsonPropertyName("pad_mode")]
    public string PadMode { get; init; } = "reflect";

    [JsonPropertyName("normalized")]
    public bool Normalized { get; init; } = false;
}

/// <summary>
/// 入力正規化パラメータ定義（.model.json の normalization セクション）
/// </summary>
public sealed class NormalizationMetadata
{
    [JsonPropertyName("enabled")]
    public bool Enabled { get; init; } = false;

    [JsonPropertyName("epsilon")]
    public float Epsilon { get; init; } = 1e-8f;
}

/// <summary>
/// サイドカーメタデータ（&lt;model_id&gt;.model.json）のデシリアライズ型
/// </summary>
public sealed class ModelMetadata
{
    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
        Converters = { new JsonStringEnumConverter(allowIntegerValues: false) }
    };

    [JsonPropertyName("schema_version")]
    public int SchemaVersion { get; init; } = 1;

    [JsonPropertyName("id")]
    public string Id { get; init; } = string.Empty;

    [JsonPropertyName("display_name")]
    public string DisplayName { get; init; } = string.Empty;

    [JsonPropertyName("architecture")]
    public ModelArchitecture Architecture { get; init; } = ModelArchitecture.HtDemucs4;

    [JsonPropertyName("target_instrument")]
    public string TargetInstrument { get; init; } = string.Empty;

    [JsonPropertyName("description")]
    public string Description { get; init; } = string.Empty;

    [JsonPropertyName("descriptions")]
    public Dictionary<string, string>? Descriptions { get; init; }

    [JsonPropertyName("io_mode")]
    public string IoMode { get; init; } = "waveform";

    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; init; } = 44100;

    [JsonPropertyName("channels")]
    public int Channels { get; init; } = 2;

    [JsonPropertyName("chunk_size")]
    public int ChunkSize { get; init; } = 352800;

    [JsonPropertyName("default_overlap_ratio")]
    public float DefaultOverlapRatio { get; init; } = 0.5f;

    [JsonPropertyName("window_type")]
    public string WindowType { get; init; } = "fade_linear";

    [JsonPropertyName("input_tensor_name")]
    public string InputTensorName { get; init; } = "input";

    [JsonPropertyName("output_tensor_name")]
    public string OutputTensorName { get; init; } = "output";

    [JsonPropertyName("output_layout")]
    public string OutputLayout { get; init; } = "B_S_C_T";

    [JsonPropertyName("stems")]
    public List<string> Stems { get; init; } = [];

    [JsonPropertyName("derive_residual_stem")]
    public bool DeriveResidualStem { get; init; } = false;

    [JsonPropertyName("residual_stem_name")]
    public string ResidualStemName { get; init; } = "other";

    [JsonPropertyName("stft")]
    public StftMetadata? Stft { get; init; }

    [JsonPropertyName("normalization")]
    public NormalizationMetadata? Normalization { get; init; }

    /// <summary>
    /// 現在の UI 言語に応じた説明文を取得する（descriptions マップ優先、無ければ description へフォールバック）
    /// </summary>
    public string GetLocalizedDescription()
    {
        if (Descriptions is { Count: > 0 })
        {
            string lang = LocalizationService.Instance.CurrentLanguageCode;
            foreach (var kv in Descriptions)
            {
                if (string.Equals(kv.Key, lang, StringComparison.OrdinalIgnoreCase) &&
                    !string.IsNullOrWhiteSpace(kv.Value))
                {
                    return kv.Value;
                }
            }

            // 英語エントリへのフォールバック
            foreach (var kv in Descriptions)
            {
                if (string.Equals(kv.Key, "en", StringComparison.OrdinalIgnoreCase) &&
                    !string.IsNullOrWhiteSpace(kv.Value))
                {
                    return kv.Value;
                }
            }
        }

        return Description ?? string.Empty;
    }

    /// <summary>
    /// 残差ステム（derive_residual_stem）を含めた出力可能な全ステムキー一覧を返す
    /// </summary>
    public IReadOnlyList<string> GetEffectiveStems()
    {
        var result = new List<string>(Stems.Count + 1);
        foreach (string stem in Stems)
        {
            if (!string.IsNullOrWhiteSpace(stem) &&
                !result.Contains(stem, StringComparer.OrdinalIgnoreCase))
            {
                result.Add(stem);
            }
        }

        if (DeriveResidualStem &&
            !string.IsNullOrWhiteSpace(ResidualStemName) &&
            !result.Contains(ResidualStemName, StringComparer.OrdinalIgnoreCase))
        {
            result.Add(ResidualStemName);
        }

        return result;
    }

    /// <summary>
    /// 指定された .onnx パスに対応するサイドカー .model.json のパスを返す
    /// </summary>
    public static string GetSidecarPath(string onnxModelPath)
    {
        string dir = Path.GetDirectoryName(onnxModelPath) ?? string.Empty;
        string stem = Path.GetFileNameWithoutExtension(onnxModelPath);
        return Path.Combine(dir, $"{stem}.model.json");
    }

    /// <summary>
    /// .model.json ファイルを読み込んでデシリアライズする
    /// </summary>
    public static ModelMetadata LoadFromFile(string jsonPath)
    {
        string json = File.ReadAllText(jsonPath);
        return JsonSerializer.Deserialize<ModelMetadata>(json, SerializerOptions)
            ?? throw new InvalidDataException($"メタデータ JSON の内容が空です: {jsonPath}");
    }

    /// <summary>
    /// 指定された .onnx モデルに対応するサイドカー .model.json が存在する場合のみ読み込む
    /// </summary>
    public static bool TryLoadForModel(string onnxModelPath, out ModelMetadata? metadata)
    {
        metadata = null;
        string sidecarPath = GetSidecarPath(onnxModelPath);
        if (!File.Exists(sidecarPath))
        {
            return false;
        }

        try
        {
            metadata = LoadFromFile(sidecarPath);
            return true;
        }
        catch
        {
            return false;
        }
    }
}

