using CommunityToolkit.Mvvm.ComponentModel;
using StemStudio.Core.Localization;

namespace StemStudio.ViewModels;

public partial class StemOptionItem : ObservableObject
{
    public string Key { get; }
    public string NameKey { get; }
    public string DescKey { get; }

    [ObservableProperty]
    public partial string DisplayName { get; set; }

    [ObservableProperty]
    public partial string Description { get; set; }

    [ObservableProperty]
    public partial bool IsSelected { get; set; }

    [ObservableProperty]
    public partial bool IsAvailable { get; set; }

    public StemOptionItem(string key, string nameKey, string descKey, bool isSelected = true)
    {
        Key = key;
        NameKey = nameKey;
        DescKey = descKey;
        DisplayName = LocalizationService.Instance.Get(nameKey);
        Description = LocalizationService.Instance.Get(descKey);
        IsSelected = isSelected;
        IsAvailable = true;
    }

    public void RefreshLocalization()
    {
        DisplayName = LocalizationService.Instance.Get(NameKey);
        Description = LocalizationService.Instance.Get(DescKey);
    }
}

