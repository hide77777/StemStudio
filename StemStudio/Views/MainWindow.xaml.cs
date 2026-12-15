using Microsoft.UI;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using StemStudio.Core.AI;
using StemStudio.ViewModels;
using System.Runtime.InteropServices;
using Windows.ApplicationModel.DataTransfer;
using Windows.Graphics;
using Windows.Storage;
using Windows.Storage.Pickers;
using Windows.UI;
using WinRT.Interop;

namespace StemStudio.Views;

public sealed partial class MainWindow : Window
{
    private readonly ModelDownloadService _modelDownloadService = new();

    private async void OpenModelManagerButton_Click(object sender, RoutedEventArgs e)
    {
        if (Content?.XamlRoot is null)
            return;

        await ModelManagerDialog.ShowAsync(
            Content.XamlRoot,
            WindowNative.GetWindowHandle(this),
            _modelDownloadService,
            downloadedFileName => ViewModel.RefreshAvailableModels(downloadedFileName));
    }
    private const int DWMWA_USE_IMMERSIVE_DARK_MODE = 20;

    [DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(nint hwnd);

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(nint hwnd, int attr, ref int attrValue, int attrSize);

    public MainViewModel ViewModel { get; } = new();

    public MainWindow()
    {
        InitializeComponent();
        ApplyDarkThemeAndTitleBar();
        ConfigureInitialWindowBounds();
    }

    /// <summary>
    /// ウィンドウ全体およびタイトルバー（ドラッグ領域・右上ボタン）にダークモードを適用する
    /// </summary>
    private void ApplyDarkThemeAndTitleBar()
    {
        if (Content is FrameworkElement rootElement)
        {
            rootElement.RequestedTheme = ElementTheme.Dark;
        }

        nint hwnd = WindowNative.GetWindowHandle(this);
        int useDarkMode = 1;
        _ = DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ref useDarkMode, sizeof(int));

        if (AppWindowTitleBar.IsCustomizationSupported())
        {
            var titleBar = AppWindow.TitleBar;
            Color darkBg = Color.FromArgb(255, 32, 32, 32);
            Color hoverBg = Color.FromArgb(255, 55, 55, 55);
            Color pressedBg = Color.FromArgb(255, 75, 75, 75);
            Color inactiveFg = Color.FromArgb(255, 160, 160, 160);

            titleBar.BackgroundColor = darkBg;
            titleBar.ForegroundColor = Colors.White;
            titleBar.InactiveBackgroundColor = darkBg;
            titleBar.InactiveForegroundColor = inactiveFg;

            titleBar.ButtonBackgroundColor = darkBg;
            titleBar.ButtonForegroundColor = Colors.White;
            titleBar.ButtonHoverBackgroundColor = hoverBg;
            titleBar.ButtonHoverForegroundColor = Colors.White;
            titleBar.ButtonPressedBackgroundColor = pressedBg;
            titleBar.ButtonPressedForegroundColor = Colors.White;
            titleBar.ButtonInactiveBackgroundColor = darkBg;
            titleBar.ButtonInactiveForegroundColor = inactiveFg;
        }
    }

    /// <summary>
    /// ウルトラワイドモニターでも横に間延びしないよう、DPI考慮の標準サイズで画面中央に配置する
    /// </summary>
    private void ConfigureInitialWindowBounds()
    {
        nint hwnd = WindowNative.GetWindowHandle(this);
        uint dpi = GetDpiForWindow(hwnd);
        double scale = dpi > 0 ? dpi / 96.0 : 1.0;

        int desiredWidth = (int)Math.Round(1240 * scale);
        int desiredHeight = (int)Math.Round(900 * scale);

        DisplayArea displayArea = DisplayArea.GetFromWindowId(AppWindow.Id, DisplayAreaFallback.Primary);
        RectInt32 workArea = displayArea.WorkArea;

        int margin = (int)Math.Round(48 * scale);
        int width = Math.Min(desiredWidth, Math.Max(800, workArea.Width - margin));
        int height = Math.Min(desiredHeight, Math.Max(640, workArea.Height - margin));

        AppWindow.Resize(new SizeInt32(width, height));

        int centerX = workArea.X + (workArea.Width - width) / 2;
        int centerY = workArea.Y + (workArea.Height - height) / 2;
        AppWindow.Move(new PointInt32(centerX, centerY));
    }

    private void FileTabView_TabCloseRequested(TabView sender, TabViewTabCloseRequestedEventArgs args)
    {
        if (args.Item is FileSessionTab tab)
        {
            ViewModel.CloseFileTab(tab);
        }
    }

    private async void BrowseFileButton_Click(object sender, RoutedEventArgs e)
    {
        var picker = new FileOpenPicker
        {
            ViewMode = PickerViewMode.List,
            SuggestedStartLocation = PickerLocationId.MusicLibrary
        };

        foreach (string ext in new[] { ".wav", ".mp3", ".flac", ".m4a", ".ogg", ".json" })
        {
            picker.FileTypeFilter.Add(ext);
        }

        nint hwnd = WindowNative.GetWindowHandle(this);
        InitializeWithWindow.Initialize(picker, hwnd);

        StorageFile? file = await picker.PickSingleFileAsync();
        if (file is not null && !string.IsNullOrWhiteSpace(file.Path))
        {
            ViewModel.SetInputFile(file.Path);
        }
    }

    private void DropArea_DragOver(object sender, DragEventArgs e)
    {
        if (ViewModel.CanSelectFile && e.DataView.Contains(StandardDataFormats.StorageItems))
        {
            e.AcceptedOperation = DataPackageOperation.Copy;
        }
        else
        {
            e.AcceptedOperation = DataPackageOperation.None;
        }
    }

    private async void DropArea_Drop(object sender, DragEventArgs e)
    {
        if (!ViewModel.CanSelectFile || !e.DataView.Contains(StandardDataFormats.StorageItems))
        {
            return;
        }

        var items = await e.DataView.GetStorageItemsAsync();
        foreach (IStorageItem item in items)
        {
            if (item is StorageFile file && !string.IsNullOrWhiteSpace(file.Path))
            {
                ViewModel.SetInputFile(file.Path);
            }
            else if (item is StorageFolder folder && !string.IsNullOrWhiteSpace(folder.Path))
            {
                ViewModel.SetInputFile(folder.Path);
            }
        }
    }
}