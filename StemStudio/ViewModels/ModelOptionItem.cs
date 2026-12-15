using CommunityToolkit.Mvvm.ComponentModel;
using StemStudio.Core.AI;
using StemStudio.Core.Localization;

namespace StemStudio.ViewModels;

public enum ModelCategory
{
    Vocals = 0,
    Guitar = 1,
    Bass = 2,
    Drums = 3,
    Piano = 4,
    Other = 5
}

public sealed partial class ModelOptionItem : ObservableObject
{
    private static readonly (ModelCategory Category, string[] Keywords)[] CategoryKeywordRules =
    [
        (ModelCategory.Vocals, ["vocal", "ボーカル"]),
        (ModelCategory.Guitar, ["guitar", "ギター"]),
        (ModelCategory.Bass, ["bass", "ベース"]),
        (ModelCategory.Drums, ["drum", "ドラム"]),
        (ModelCategory.Piano, ["piano", "keyboard", "ピアノ", "キーボード"])
    ];

    public string FileName { get; }
    public ModelArchitecture Architecture { get; }
    public IReadOnlyList<string> SupportedStems { get; }
    public string DescriptionKey { get; }
    public string? FallbackDescription { get; }
    public ModelMetadata? Metadata { get; }
    public ModelCatalogEntry? CatalogEntry { get; }
    public ModelCategory Category { get; }
    public bool IsCategoryHeader { get; }
    public bool IsSelectable => !IsCategoryHeader;

    private readonly string? _headerLocalizationKey;

    [ObservableProperty]
    public partial string DisplayName { get; set; }

    [ObservableProperty]
    public partial string Description { get; set; }

    public ModelOptionItem(
        string fileName,
        string displayName,
        ModelArchitecture architecture,
        IReadOnlyList<string> supportedStems,
        string descriptionKey = "",
        string? fallbackDescription = null,
        ModelMetadata? metadata = null,
        ModelCatalogEntry? catalogEntry = null,
        ModelCategory? category = null)
    {
        FileName = fileName;
        DisplayName = displayName;
        Architecture = architecture;
        SupportedStems = supportedStems.Count > 0
            ? supportedStems
            : ModelCatalog.GetDefaultStems(architecture);
        DescriptionKey = descriptionKey;
        FallbackDescription = fallbackDescription;
        Metadata = metadata;
        CatalogEntry = catalogEntry;
        Category = category ?? DetectCategory(displayName);
        IsCategoryHeader = false;
        Description = ResolveDescription();
    }

    private ModelOptionItem(ModelCategory category, string headerLocalizationKey)
    {
        FileName = string.Empty;
        Architecture = ModelArchitecture.HtDemucs4;
        SupportedStems = [];
        DescriptionKey = string.Empty;
        Category = category;
        IsCategoryHeader = true;
        _headerLocalizationKey = headerLocalizationKey;
        DisplayName = LocalizationService.Instance.Get(headerLocalizationKey);
        Description = string.Empty;
    }

    public static ModelOptionItem CreateCategoryHeader(ModelCategory category) =>
        new(category, GetCategoryLocalizationKey(category));

    public static string GetCategoryLocalizationKey(ModelCategory category) =>
        category switch
        {
            ModelCategory.Vocals => "ModelCategoryVocals",
            ModelCategory.Guitar => "ModelCategoryGuitar",
            ModelCategory.Bass => "ModelCategoryBass",
            ModelCategory.Drums => "ModelCategoryDrums",
            ModelCategory.Piano => "ModelCategoryPiano",
            _ => "ModelCategoryOther"
        };

    /// <summary>
    /// display_name に含まれるキーワードから特化パートのカテゴリを判定する。
    /// 複数キーワードが含まれる場合は display_name 内で先に出現するパートを優先する。
    /// </summary>
    public static ModelCategory DetectCategory(string? displayName)
    {
        if (string.IsNullOrWhiteSpace(displayName))
        {
            return ModelCategory.Other;
        }

        int earliestIndex = int.MaxValue;
        ModelCategory matchedCategory = ModelCategory.Other;

        foreach (var (category, keywords) in CategoryKeywordRules)
        {
            foreach (string keyword in keywords)
            {
                int idx = displayName.IndexOf(keyword, StringComparison.OrdinalIgnoreCase);
                if (idx >= 0 && idx < earliestIndex)
                {
                    earliestIndex = idx;
                    matchedCategory = category;
                }
            }
        }

        return matchedCategory;
    }

    public bool SupportsStem(string stemKey) =>
        !IsCategoryHeader && SupportedStems.Contains(stemKey, StringComparer.OrdinalIgnoreCase);

    public void RefreshLocalization()
    {
        if (IsCategoryHeader && !string.IsNullOrEmpty(_headerLocalizationKey))
        {
            DisplayName = LocalizationService.Instance.Get(_headerLocalizationKey);
            return;
        }

        Description = ResolveDescription();
    }

    private string ResolveDescription()
    {
        if (IsCategoryHeader)
        {
            return string.Empty;
        }

        if (Metadata is not null)
        {
            string metaDesc = Metadata.GetLocalizedDescription();
            if (!string.IsNullOrWhiteSpace(metaDesc))
            {
                return metaDesc;
            }
        }

        if (CatalogEntry is not null)
        {
            string catalogDesc = CatalogEntry.GetLocalizedDescription();
            if (!string.IsNullOrWhiteSpace(catalogDesc))
            {
                return catalogDesc;
            }
        }

        if (!string.IsNullOrEmpty(DescriptionKey))
        {
            string localized = LocalizationService.Instance.Get(DescriptionKey);
            if (!string.Equals(localized, DescriptionKey, StringComparison.Ordinal))
            {
                return localized;
            }
        }

        return FallbackDescription ?? string.Empty;
    }

    public override string ToString() => DisplayName;
}
