using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using StemStudio.ViewModels;

namespace StemStudio.Views;

/// <summary>
/// カテゴリ見出し項目を選択不可（IsEnabled = false）にし、
/// ドロップダウン内で見出しとモデル項目の視覚的階層を整える ComboBox。
/// </summary>
public sealed partial class GroupedModelComboBox : ComboBox
{
    protected override void PrepareContainerForItemOverride(DependencyObject element, object item)
    {
        base.PrepareContainerForItemOverride(element, item);

        if (element is ComboBoxItem container && item is ModelOptionItem option)
        {
            if (option.IsCategoryHeader)
            {
                container.IsEnabled = false;
                container.IsHitTestVisible = false;
                container.Padding = new Thickness(10, 6, 10, 2);
                container.MinHeight = 24;
            }
            else
            {
                container.IsEnabled = true;
                container.IsHitTestVisible = true;
                container.Padding = new Thickness(20, 6, 12, 6);
                container.ClearValue(MinHeightProperty);
            }
        }
    }
}

/// <summary>
/// カテゴリ見出しと選択可能なモデル項目で DataTemplate を切り替えるセレクタ。
/// </summary>
public sealed partial class ModelComboItemTemplateSelector : DataTemplateSelector
{
    public DataTemplate? HeaderTemplate { get; set; }
    public DataTemplate? ModelTemplate { get; set; }

    protected override DataTemplate? SelectTemplateCore(object item) =>
        item is ModelOptionItem { IsCategoryHeader: true } ? HeaderTemplate : ModelTemplate;

    protected override DataTemplate? SelectTemplateCore(object item, DependencyObject container) =>
        SelectTemplateCore(item);
}

