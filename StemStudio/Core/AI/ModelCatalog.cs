using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using StemStudio.Core.Localization;

namespace StemStudio.Core.AI;

public enum ModelArchitecture
{
    HtDemucs4,
    HtDemucs6,
    BsRoFormer,
    MelBandRoFormer,
    ScNet
}

/// <summary>
/// 1 モデルを構成する個別ダウンロードファイル定義
/// </summary>
public sealed record ModelDownloadFile(
    string FileName,
    string DownloadUrl,
    long ApproximateSizeBytes = 0,
    string? Sha256 = null,
    bool IsPrimaryWeight = false);

public sealed record ModelCatalogEntry(
    string Id,
    string FileName,
    string DisplayName,
    string TargetInstrument,
    string DescriptionKey,
    ModelArchitecture Architecture,
    long ApproximateSizeBytes,
    string DownloadUrl,
    bool IsSupportedByCurrentEngine = true,
    string? FallbackDescription = null,
    string? Sha256 = null,
    string? MetadataFileName = null,
    string? MetadataDownloadUrl = null,
    string? MetadataSha256 = null,
    string? ExternalDataFileName = null,
    string? ExternalDataDownloadUrl = null,
    string? ExternalDataSha256 = null,
    IReadOnlyList<string>? SupportedStems = null,
    IReadOnlyDictionary<string, string>? LocalizedDescriptions = null)
{
    public string GetLocalizedDescription()
    {
        if (!string.IsNullOrEmpty(DescriptionKey))
        {
            string localized = LocalizationService.Instance.Get(DescriptionKey);
            if (!string.Equals(localized, DescriptionKey, StringComparison.Ordinal))
            {
                return localized;
            }
        }

        if (LocalizedDescriptions is { Count: > 0 })
        {
            string lang = LocalizationService.Instance.CurrentLanguageCode;
            foreach (var kv in LocalizedDescriptions)
            {
                if (string.Equals(kv.Key, lang, StringComparison.OrdinalIgnoreCase) &&
                    !string.IsNullOrWhiteSpace(kv.Value))
                {
                    return kv.Value;
                }
            }

            foreach (var kv in LocalizedDescriptions)
            {
                if (string.Equals(kv.Key, "en", StringComparison.OrdinalIgnoreCase) &&
                    !string.IsNullOrWhiteSpace(kv.Value))
                {
                    return kv.Value;
                }
            }
        }

        return FallbackDescription ?? string.Empty;
    }

    public IReadOnlyList<string> GetSupportedStems() =>
        SupportedStems is { Count: > 0 }
            ? SupportedStems
            : ModelCatalog.GetDefaultStems(Architecture);

    public string GetArchitectureDisplayName() =>
        ModelCatalog.GetArchitectureDisplayName(Architecture);

    /// <summary>
    /// このモデルに必要なダウンロードファイル一覧（.onnx + 任意 .model.json + 任意 .onnx.data）を返す
    /// </summary>
    public IReadOnlyList<ModelDownloadFile> GetDownloadFiles()
    {
        var files = new List<ModelDownloadFile>(3);

        if (!string.IsNullOrWhiteSpace(FileName) && !string.IsNullOrWhiteSpace(DownloadUrl))
        {
            files.Add(new ModelDownloadFile(
                FileName: FileName,
                DownloadUrl: DownloadUrl,
                ApproximateSizeBytes: string.IsNullOrWhiteSpace(ExternalDataFileName) ? ApproximateSizeBytes : 0,
                Sha256: Sha256,
                IsPrimaryWeight: string.IsNullOrWhiteSpace(ExternalDataFileName)));
        }

        if (!string.IsNullOrWhiteSpace(MetadataFileName) && !string.IsNullOrWhiteSpace(MetadataDownloadUrl))
        {
            files.Add(new ModelDownloadFile(
                FileName: MetadataFileName,
                DownloadUrl: MetadataDownloadUrl,
                ApproximateSizeBytes: 2048,
                Sha256: MetadataSha256,
                IsPrimaryWeight: false));
        }

        if (!string.IsNullOrWhiteSpace(ExternalDataFileName) && !string.IsNullOrWhiteSpace(ExternalDataDownloadUrl))
        {
            files.Add(new ModelDownloadFile(
                FileName: ExternalDataFileName,
                DownloadUrl: ExternalDataDownloadUrl,
                ApproximateSizeBytes: ApproximateSizeBytes,
                Sha256: ExternalDataSha256,
                IsPrimaryWeight: true));
        }

        return files;
    }
}

public static class ModelCatalog
{
    public const string CustomCatalogFileName = "custom_catalog.json";

    private static readonly string[] FourStemKeys = ["drums", "bass", "other", "vocals"];
    private static readonly string[] SixStemKeys = ["drums", "bass", "other", "vocals", "guitar", "piano"];

    private static readonly JsonSerializerOptions CustomCatalogJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
        Converters = { new JsonStringEnumConverter(allowIntegerValues: false) }
    };

    public static IReadOnlyList<ModelCatalogEntry> BuiltIn { get; } = (ModelCatalogEntry[])
    [
        new(
            Id: "htdemucs_ft_vocals",
            FileName: "htdemucs_ft_vocals.onnx",
            DisplayName: "HTDemucs FT - Vocals",
            TargetInstrument: "Vocals",
            DescriptionKey: "CatalogDescHtDemucsFtVocals",
            Architecture: ModelArchitecture.HtDemucs4,
            ApproximateSizeBytes: 316L * 1024 * 1024,
            DownloadUrl: "https://huggingface.co/StemSplitio/htdemucs-ft-vocals-onnx/resolve/main/htdemucs_ft_vocals.onnx",
            SupportedStems: FourStemKeys),
        new(
            Id: "htdemucs_ft_drums",
            FileName: "htdemucs_ft_drums.onnx",
            DisplayName: "HTDemucs FT - Drums",
            TargetInstrument: "Drums",
            DescriptionKey: "CatalogDescHtDemucsFtDrums",
            Architecture: ModelArchitecture.HtDemucs4,
            ApproximateSizeBytes: 316L * 1024 * 1024,
            DownloadUrl: "https://huggingface.co/StemSplitio/htdemucs-ft-drums-onnx/resolve/main/htdemucs_ft_drums.onnx",
            SupportedStems: FourStemKeys),
        new(
            Id: "htdemucs_ft_bass",
            FileName: "htdemucs_ft_bass.onnx",
            DisplayName: "HTDemucs FT - Bass",
            TargetInstrument: "Bass",
            DescriptionKey: "CatalogDescHtDemucsFtBass",
            Architecture: ModelArchitecture.HtDemucs4,
            ApproximateSizeBytes: 316L * 1024 * 1024,
            DownloadUrl: "https://huggingface.co/StemSplitio/htdemucs-ft-bass-onnx/resolve/main/htdemucs_ft_bass.onnx",
            SupportedStems: FourStemKeys),
        new(
            Id: "htdemucs_ft_other",
            FileName: "htdemucs_ft_other.onnx",
            DisplayName: "HTDemucs FT - Other",
            TargetInstrument: "Other",
            DescriptionKey: "CatalogDescHtDemucsFtOther",
            Architecture: ModelArchitecture.HtDemucs4,
            ApproximateSizeBytes: 316L * 1024 * 1024,
            DownloadUrl: "https://huggingface.co/StemSplitio/htdemucs-ft-other-onnx/resolve/main/htdemucs_ft_other.onnx",
            SupportedStems: FourStemKeys),
        new(
            Id: "htdemucs",
            FileName: "htdemucs.onnx",
            DisplayName: "HTDemucs (Standard 4s)",
            TargetInstrument: "All (4 Stems)",
            DescriptionKey: "CatalogDescHtDemucs4s",
            Architecture: ModelArchitecture.HtDemucs4,
            ApproximateSizeBytes: 316L * 1024 * 1024,
            DownloadUrl: "https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/main/htdemucs.onnx",
            SupportedStems: FourStemKeys),
        new(
            Id: "htdemucs_6s",
            FileName: "htdemucs_6s.onnx",
            DisplayName: "HTDemucs 6s",
            TargetInstrument: "All (6 Stems: +Guitar/Piano)",
            DescriptionKey: "CatalogDescHtDemucs6s",
            Architecture: ModelArchitecture.HtDemucs6,
            ApproximateSizeBytes: 258L * 1024 * 1024,
            DownloadUrl: "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s.onnx",
            SupportedStems: SixStemKeys)
    ];

    /// <summary>
    /// 組み込みカタログと既定 Models フォルダの custom_catalog.json をマージした一覧を返す
    /// </summary>
    public static IReadOnlyList<ModelCatalogEntry> All => GetAll();

    /// <summary>
    /// 指定された Models ディレクトリ内の custom_catalog.json を組み込みカタログへマージして返す
    /// </summary>
    public static IReadOnlyList<ModelCatalogEntry> GetAll(string? modelsDirectory = null)
    {
        var merged = new List<ModelCatalogEntry>(BuiltIn);
        string dir = modelsDirectory ?? Path.Combine(AppContext.BaseDirectory, "Models");
        string customPath = Path.Combine(dir, CustomCatalogFileName);

        if (!File.Exists(customPath))
        {
            return merged;
        }

        foreach (var customEntry in LoadCustomEntries(customPath))
        {
            int existingIdx = merged.FindIndex(e =>
                string.Equals(e.Id, customEntry.Id, StringComparison.OrdinalIgnoreCase));

            if (existingIdx >= 0)
            {
                merged[existingIdx] = customEntry;
            }
            else
            {
                merged.Add(customEntry);
            }
        }

        return merged;
    }

    public static bool IsArchitectureSupported(ModelArchitecture architecture) =>
        architecture is ModelArchitecture.HtDemucs4
            or ModelArchitecture.HtDemucs6
            or ModelArchitecture.BsRoFormer
            or ModelArchitecture.MelBandRoFormer
            or ModelArchitecture.ScNet;

    public static string GetArchitectureDisplayName(ModelArchitecture architecture) =>
        architecture switch
        {
            ModelArchitecture.HtDemucs4 or ModelArchitecture.HtDemucs6 => "HTDemucs",
            ModelArchitecture.BsRoFormer => "BS-RoFormer",
            ModelArchitecture.MelBandRoFormer => "Mel-Band RoFormer",
            ModelArchitecture.ScNet => "SCNet",
            _ => architecture.ToString()
        };

    public static IReadOnlyList<string> GetDefaultStems(ModelArchitecture architecture) =>
        architecture switch
        {
            ModelArchitecture.HtDemucs6 => SixStemKeys,
            ModelArchitecture.HtDemucs4 or ModelArchitecture.ScNet => FourStemKeys,
            ModelArchitecture.BsRoFormer or ModelArchitecture.MelBandRoFormer => ["vocals", "other"],
            _ => FourStemKeys
        };

    private static List<ModelCatalogEntry> LoadCustomEntries(string customCatalogPath)
    {
        try
        {
            string json = File.ReadAllText(customCatalogPath);
            using var doc = JsonDocument.Parse(json, new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip,
                AllowTrailingCommas = true
            });

            JsonElement arrayElement;
            if (doc.RootElement.ValueKind == JsonValueKind.Array)
            {
                arrayElement = doc.RootElement;
            }
            else if (doc.RootElement.ValueKind == JsonValueKind.Object &&
                     TryGetPropertyIgnoreCase(doc.RootElement, "models", out var modelsProp) &&
                     modelsProp.ValueKind == JsonValueKind.Array)
            {
                arrayElement = modelsProp;
            }
            else
            {
                return [];
            }

            var items = JsonSerializer.Deserialize<List<CustomCatalogEntryDto>>(
                arrayElement.GetRawText(),
                CustomCatalogJsonOptions);

            if (items is null || items.Count == 0)
            {
                return [];
            }

            var result = new List<ModelCatalogEntry>(items.Count);
            foreach (var dto in items)
            {
                var entry = dto.ToEntry();
                if (entry is not null)
                {
                    result.Add(entry);
                }
            }

            return result;
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"[ModelCatalog] custom_catalog.json の読み込みに失敗しました: {ex.Message}");
            return [];
        }
    }

    private static bool TryGetPropertyIgnoreCase(JsonElement obj, string name, out JsonElement value)
    {
        foreach (var prop in obj.EnumerateObject())
        {
            if (string.Equals(prop.Name, name, StringComparison.OrdinalIgnoreCase))
            {
                value = prop.Value;
                return true;
            }
        }

        value = default;
        return false;
    }

    private sealed class CustomCatalogEntryDto
    {
        [JsonPropertyName("id")]
        public string? Id { get; init; }

        [JsonPropertyName("file_name")]
        public string? FileNameSnake { get; init; }
        public string? FileName { get; init; }

        [JsonPropertyName("display_name")]
        public string? DisplayNameSnake { get; init; }
        public string? DisplayName { get; init; }

        [JsonPropertyName("target_instrument")]
        public string? TargetInstrumentSnake { get; init; }
        public string? TargetInstrument { get; init; }

        [JsonPropertyName("description_key")]
        public string? DescriptionKeySnake { get; init; }
        public string? DescriptionKey { get; init; }

        [JsonPropertyName("description")]
        public string? Description { get; init; }

        [JsonPropertyName("fallback_description")]
        public string? FallbackDescriptionSnake { get; init; }
        public string? FallbackDescription { get; init; }

        [JsonPropertyName("descriptions")]
        public Dictionary<string, string>? Descriptions { get; init; }

        [JsonPropertyName("architecture")]
        public ModelArchitecture Architecture { get; init; } = ModelArchitecture.BsRoFormer;

        [JsonPropertyName("approximate_size_bytes")]
        public long? ApproximateSizeBytesSnake { get; init; }
        public long? ApproximateSizeBytes { get; init; }

        [JsonPropertyName("download_url")]
        public string? DownloadUrlSnake { get; init; }
        public string? DownloadUrl { get; init; }

        [JsonPropertyName("sha256")]
        public string? Sha256 { get; init; }

        [JsonPropertyName("metadata_file_name")]
        public string? MetadataFileNameSnake { get; init; }
        public string? MetadataFileName { get; init; }

        [JsonPropertyName("metadata_download_url")]
        public string? MetadataDownloadUrlSnake { get; init; }
        public string? MetadataDownloadUrl { get; init; }

        [JsonPropertyName("metadata_sha256")]
        public string? MetadataSha256Snake { get; init; }
        public string? MetadataSha256 { get; init; }

        [JsonPropertyName("external_data_file_name")]
        public string? ExternalDataFileNameSnake { get; init; }
        public string? ExternalDataFileName { get; init; }

        [JsonPropertyName("external_data_download_url")]
        public string? ExternalDataDownloadUrlSnake { get; init; }
        public string? ExternalDataDownloadUrl { get; init; }

        [JsonPropertyName("external_data_sha256")]
        public string? ExternalDataSha256Snake { get; init; }
        public string? ExternalDataSha256 { get; init; }

        [JsonPropertyName("supported_stems")]
        public List<string>? SupportedStemsSnake { get; init; }
        public List<string>? SupportedStems { get; init; }

        [JsonPropertyName("is_supported_by_current_engine")]
        public bool? IsSupportedSnake { get; init; }
        public bool? IsSupportedByCurrentEngine { get; init; }

        public ModelCatalogEntry? ToEntry()
        {
            string? fileName = FileNameSnake ?? FileName;
            string? downloadUrl = DownloadUrlSnake ?? DownloadUrl;
            if (string.IsNullOrWhiteSpace(fileName) || string.IsNullOrWhiteSpace(downloadUrl))
            {
                return null;
            }

            string id = !string.IsNullOrWhiteSpace(Id)
                ? Id
                : Path.GetFileNameWithoutExtension(fileName);

            string displayName = DisplayNameSnake ?? DisplayName ?? id;
            string targetInstrument = TargetInstrumentSnake ?? TargetInstrument ?? "Custom";
            string descriptionKey = DescriptionKeySnake ?? DescriptionKey ?? string.Empty;
            string? fallbackDesc = FallbackDescriptionSnake ?? FallbackDescription ?? Description;
            long approxSize = ApproximateSizeBytesSnake ?? ApproximateSizeBytes ?? 0L;

            string? metadataUrl = MetadataDownloadUrlSnake ?? MetadataDownloadUrl;
            string? metadataFile = MetadataFileNameSnake ?? MetadataFileName;
            if (string.IsNullOrWhiteSpace(metadataFile) && !string.IsNullOrWhiteSpace(metadataUrl))
            {
                metadataFile = $"{Path.GetFileNameWithoutExtension(fileName)}.model.json";
            }

            string? externalUrl = ExternalDataDownloadUrlSnake ?? ExternalDataDownloadUrl;
            string? externalFile = ExternalDataFileNameSnake ?? ExternalDataFileName;
            if (string.IsNullOrWhiteSpace(externalFile) && !string.IsNullOrWhiteSpace(externalUrl))
            {
                externalFile = $"{fileName}.data";
            }

            List<string>? stems = SupportedStemsSnake ?? SupportedStems;
            bool isSupported = IsSupportedSnake
                ?? IsSupportedByCurrentEngine
                ?? ModelCatalog.IsArchitectureSupported(Architecture);

            return new ModelCatalogEntry(
                Id: id,
                FileName: fileName,
                DisplayName: displayName,
                TargetInstrument: targetInstrument,
                DescriptionKey: descriptionKey,
                Architecture: Architecture,
                ApproximateSizeBytes: approxSize,
                DownloadUrl: downloadUrl,
                IsSupportedByCurrentEngine: isSupported,
                FallbackDescription: fallbackDesc,
                Sha256: Sha256,
                MetadataFileName: metadataFile,
                MetadataDownloadUrl: metadataUrl,
                MetadataSha256: MetadataSha256Snake ?? MetadataSha256,
                ExternalDataFileName: externalFile,
                ExternalDataDownloadUrl: externalUrl,
                ExternalDataSha256: ExternalDataSha256Snake ?? ExternalDataSha256,
                SupportedStems: stems,
                LocalizedDescriptions: Descriptions);
        }
    }
}