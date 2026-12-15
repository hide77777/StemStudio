using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using StemStudio.Core.AI;
using StemStudio.Core.Localization;
using Windows.Storage;
using Windows.Storage.Pickers;
using WinRT.Interop;

namespace StemStudio.Views;

public static class ModelManagerDialog
{
    public static async Task ShowAsync(
        XamlRoot xamlRoot,
        nint ownerHwnd,
        ModelDownloadService downloadService,
        Action<string?> onModelsChanged)
    {
        var loc = LocalizationService.Instance;
        var activeDownloads = new Dictionary<string, CancellationTokenSource>();
        var cardRefreshActions = new List<Action>();

        var listPanel = new StackPanel
        {
            Spacing = 10,
            Padding = new Thickness(0, 4, 12, 4)
        };

        foreach (var entry in ModelCatalog.GetAll(downloadService.ModelsDirectory))
        {
            if (!entry.IsSupportedByCurrentEngine)
                continue;

            var (card, refreshState) = BuildModelCard(entry, downloadService, activeDownloads, onModelsChanged);
            listPanel.Children.Add(card);
            cardRefreshActions.Add(refreshState);
        }

        var scrollViewer = new ScrollViewer
        {
            Content = listPanel,
            MaxHeight = 420,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto
        };

        var importStatusBlock = new TextBlock
        {
            FontSize = 12,
            TextWrapping = TextWrapping.Wrap,
            Visibility = Visibility.Collapsed
        };

        var importButton = new Button
        {
            Content = loc.Get("ModelMgrImportLocal"),
            HorizontalAlignment = HorizontalAlignment.Stretch
        };

        importButton.Click += async (_, _) =>
        {
            importButton.IsEnabled = false;
            try
            {
                var picker = new FileOpenPicker
                {
                    ViewMode = PickerViewMode.List,
                    SuggestedStartLocation = PickerLocationId.DocumentsLibrary
                };
                picker.FileTypeFilter.Add(".onnx");
                picker.FileTypeFilter.Add(".json");

                if (ownerHwnd != 0)
                {
                    InitializeWithWindow.Initialize(picker, ownerHwnd);
                }

                StorageFile? file = await picker.PickSingleFileAsync();
                if (file is null || string.IsNullOrWhiteSpace(file.Path))
                {
                    return;
                }

                bool isValidExt =
                    file.Path.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) ||
                    file.Path.EndsWith(".model.json", StringComparison.OrdinalIgnoreCase);

                if (!isValidExt)
                {
                    ShowImportStatus(importStatusBlock, loc.Get("ModelMgrImportInvalid"), isError: true);
                    return;
                }

                string importedFileName = await downloadService.ImportLocalModelAsync(file.Path);
                ShowImportStatus(
                    importStatusBlock,
                    loc.Format("ModelMgrImportSuccess", importedFileName),
                    isError: false);

                foreach (var refresh in cardRefreshActions)
                {
                    refresh();
                }

                onModelsChanged(importedFileName);
            }
            catch (InvalidDataException)
            {
                ShowImportStatus(importStatusBlock, loc.Get("ModelMgrImportInvalid"), isError: true);
            }
            catch (Exception ex)
            {
                ShowImportStatus(
                    importStatusBlock,
                    loc.Format("StatusError", ex.Message),
                    isError: true);
            }
            finally
            {
                importButton.IsEnabled = true;
            }
        };

        var rootPanel = new StackPanel { Spacing = 8 };
        rootPanel.Children.Add(new TextBlock
        {
            Text = loc.Format("ModelMgrSaveDir", downloadService.ModelsDirectory),
            FontSize = 11,
            TextWrapping = TextWrapping.Wrap,
            Foreground = GetThemeBrush("TextFillColorTertiaryBrush")
        });
        rootPanel.Children.Add(scrollViewer);
        rootPanel.Children.Add(importButton);
        rootPanel.Children.Add(importStatusBlock);

        var dialog = new ContentDialog
        {
            Title = loc.Get("ModelMgrTitle"),
            Content = rootPanel,
            CloseButtonText = loc.Get("ModelMgrClose"),
            DefaultButton = ContentDialogButton.Close,
            XamlRoot = xamlRoot
        };

        // ダイアログが閉じられたら進行中のダウンロードを安全にキャンセル
        dialog.Closed += (_, _) =>
        {
            foreach (var cts in activeDownloads.Values.ToList())
            {
                try { cts.Cancel(); } catch { /* ignore */ }
            }
            activeDownloads.Clear();
        };

        await dialog.ShowAsync();
    }

    private static void ShowImportStatus(TextBlock statusBlock, string message, bool isError)
    {
        statusBlock.Text = message;
        statusBlock.Foreground = isError
            ? (GetThemeBrush("SystemFillColorCriticalBrush") ?? GetThemeBrush("TextFillColorPrimaryBrush"))
            : (GetThemeBrush("SystemFillColorSuccessBrush") ?? GetThemeBrush("TextFillColorPrimaryBrush"));
        statusBlock.Visibility = Visibility.Visible;
    }

    private static (Border Card, Action RefreshState) BuildModelCard(
        ModelCatalogEntry entry,
        ModelDownloadService downloadService,
        Dictionary<string, CancellationTokenSource> activeDownloads,
        Action<string?> onModelsChanged)
    {
        var loc = LocalizationService.Instance;

        var titleBlock = new TextBlock
        {
            Text = entry.DisplayName,
            FontWeight = FontWeights.SemiBold,
            FontSize = 14,
            VerticalAlignment = VerticalAlignment.Center
        };

        var archBadge = new Border
        {
            CornerRadius = new CornerRadius(4),
            Padding = new Thickness(6, 2, 6, 2),
            VerticalAlignment = VerticalAlignment.Center,
            Background = GetThemeBrush("SubtleFillColorSecondaryBrush"),
            BorderBrush = GetThemeBrush("CardStrokeColorDefaultBrush"),
            BorderThickness = new Thickness(1),
            Child = new TextBlock
            {
                Text = entry.GetArchitectureDisplayName(),
                FontSize = 10,
                FontWeight = FontWeights.SemiBold,
                Foreground = GetThemeBrush("AccentTextFillColorPrimaryBrush")
                    ?? GetThemeBrush("TextFillColorSecondaryBrush")
            }
        };

        var headerGrid = new Grid { ColumnSpacing = 8 };
        headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        headerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(titleBlock, 0);
        Grid.SetColumn(archBadge, 1);
        headerGrid.Children.Add(titleBlock);
        headerGrid.Children.Add(archBadge);

        var metaBlock = new TextBlock
        {
            Text = loc.Format("ModelMgrMetaFormat", entry.TargetInstrument, entry.ApproximateSizeBytes / (1024.0 * 1024.0), entry.FileName),
            FontSize = 11,
            Foreground = GetThemeBrush("TextFillColorTertiaryBrush")
        };

        var descBlock = new TextBlock
        {
            Text = entry.GetLocalizedDescription(),
            FontSize = 12,
            TextWrapping = TextWrapping.Wrap,
            Foreground = GetThemeBrush("TextFillColorSecondaryBrush")
        };

        var statusBlock = new TextBlock
        {
            FontSize = 12,
            VerticalAlignment = VerticalAlignment.Center
        };

        var progressBar = new ProgressBar
        {
            Minimum = 0,
            Maximum = 100,
            Value = 0,
            Visibility = Visibility.Collapsed
        };

        var actionButton = new Button
        {
            MinWidth = 110,
            HorizontalAlignment = HorizontalAlignment.Right
        };

        void UpdateCardState(bool isDownloading = false, string? customStatus = null)
        {
            bool installed = downloadService.IsInstalled(entry);

            if (isDownloading)
            {
                actionButton.Content = loc.Get("ModelMgrBtnCancel");
                progressBar.Visibility = Visibility.Visible;
                statusBlock.Text = customStatus ?? loc.Get("ModelMgrStatusConnecting");
                statusBlock.Foreground = GetThemeBrush("TextFillColorSecondaryBrush");
            }
            else if (installed)
            {
                actionButton.Content = loc.Get("ModelMgrBtnDelete");
                progressBar.Visibility = Visibility.Collapsed;
                progressBar.Value = 0;
                statusBlock.Text = customStatus ?? loc.Get("ModelMgrStatusInstalled");
                statusBlock.Foreground = GetThemeBrush("SystemFillColorSuccessBrush")
                    ?? GetThemeBrush("TextFillColorPrimaryBrush");
            }
            else
            {
                actionButton.Content = loc.Get("ModelMgrBtnDownload");
                progressBar.Visibility = Visibility.Collapsed;
                progressBar.Value = 0;
                statusBlock.Text = customStatus ?? loc.Get("ModelMgrStatusNotInstalled");
                statusBlock.Foreground = GetThemeBrush("TextFillColorTertiaryBrush");
            }
        }

        actionButton.Click += async (_, _) =>
        {
            // ダウンロード中ならキャンセル
            if (activeDownloads.TryGetValue(entry.Id, out var existingCts))
            {
                existingCts.Cancel();
                return;
            }

            // 導入済みなら削除
            if (downloadService.IsInstalled(entry))
            {
                try
                {
                    downloadService.DeleteModel(entry);
                    UpdateCardState(isDownloading: false, customStatus: loc.Get("ModelMgrStatusDeleted"));
                    onModelsChanged(null);
                }
                catch (Exception ex)
                {
                    UpdateCardState(isDownloading: false, customStatus: loc.Format("ModelMgrStatusDeleteFail", ex.Message));
                }
                return;
            }

            // 新規ダウンロード開始
            var cts = new CancellationTokenSource();
            activeDownloads[entry.Id] = cts;
            UpdateCardState(isDownloading: true);

            var progress = new Progress<ModelDownloadProgress>(p =>
            {
                progressBar.Value = p.Percentage;
                double receivedMb = p.BytesReceived / (1024.0 * 1024.0);
                double totalMb = p.TotalBytes / (1024.0 * 1024.0);
                double speedMb = p.BytesPerSecond / (1024.0 * 1024.0);
                statusBlock.Text = loc.Format("ModelMgrStatusProgress", p.Percentage, receivedMb, totalMb, speedMb);
            });

            try
            {
                await downloadService.DownloadAsync(entry, progress, cts.Token);
                activeDownloads.Remove(entry.Id);
                cts.Dispose();

                UpdateCardState(isDownloading: false, customStatus: loc.Get("ModelMgrStatusDone"));
                onModelsChanged(entry.FileName);
            }
            catch (OperationCanceledException)
            {
                activeDownloads.Remove(entry.Id);
                cts.Dispose();
                UpdateCardState(isDownloading: false, customStatus: loc.Get("ModelMgrStatusCanceled"));
            }
            catch (Exception ex)
            {
                activeDownloads.Remove(entry.Id);
                cts.Dispose();
                UpdateCardState(isDownloading: false, customStatus: loc.Format("ModelMgrStatusDownloadFail", ex.Message));
            }
        };

        UpdateCardState();

        var footerGrid = new Grid { ColumnSpacing = 12 };
        footerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        footerGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Grid.SetColumn(statusBlock, 0);
        Grid.SetColumn(actionButton, 1);
        footerGrid.Children.Add(statusBlock);
        footerGrid.Children.Add(actionButton);

        var cardContent = new StackPanel { Spacing = 4 };
        cardContent.Children.Add(headerGrid);
        cardContent.Children.Add(metaBlock);
        cardContent.Children.Add(descBlock);
        cardContent.Children.Add(progressBar);
        cardContent.Children.Add(footerGrid);

        var border = new Border
        {
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(12, 10, 12, 10),
            BorderThickness = new Thickness(1),
            Background = GetThemeBrush("CardBackgroundFillColorDefaultBrush"),
            BorderBrush = GetThemeBrush("CardStrokeColorDefaultBrush"),
            Child = cardContent
        };

        return (border, () =>
        {
            if (!activeDownloads.ContainsKey(entry.Id))
            {
                UpdateCardState();
            }
        });
    }

    private static Brush? GetThemeBrush(string key) =>
        Application.Current.Resources.TryGetValue(key, out var value) ? value as Brush : null;
}