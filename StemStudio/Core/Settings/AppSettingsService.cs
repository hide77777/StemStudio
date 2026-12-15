using System.Text.Json;

namespace StemStudio.Core.Settings;

public sealed class AppSettings
{
    public string LanguageCode { get; set; } = "en";
    public string SelectedModelFileName { get; set; } = "htdemucs_ft_bass.onnx";
    public bool UseGpu { get; set; } = true;
    public float OverlapRatio { get; set; } = 0.75f;
    public bool Export32BitFloat { get; set; }
    public bool EnableBassClarityDsp { get; set; } = true;
    public string? LastInputFilePath { get; set; }
    public string? LastDirectory { get; set; }

    public Dictionary<string, bool> SelectedStems { get; set; } = new()
    {
        ["vocals"] = false,
        ["guitar"] = false,
        ["bass"] = true,
        ["drums"] = false,
        ["piano"] = false,
        ["other"] = false
    };
}

public static class AppSettingsService
{
    private static readonly JsonSerializerOptions IndentedJsonOptions = new() { WriteIndented = true };

    private static readonly string SettingsDir = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "StemForgeStudio");

    private static readonly string SettingsFilePath = Path.Combine(SettingsDir, "settings.json");

    public static AppSettings Load()
    {
        try
        {
            if (File.Exists(SettingsFilePath))
            {
                string json = File.ReadAllText(SettingsFilePath);
                var loaded = JsonSerializer.Deserialize<AppSettings>(json);
                if (loaded is not null)
                {
                    return loaded;
                }
            }
        }
        catch
        {
            // 破損時はデフォルト設定を返す
        }
        return new AppSettings();
    }

    public static void Save(AppSettings settings)
    {
        try
        {
            Directory.CreateDirectory(SettingsDir);
            string json = JsonSerializer.Serialize(settings, IndentedJsonOptions);
            File.WriteAllText(SettingsFilePath, json);
        }
        catch
        {
            // 保存失敗時は無視
        }
    }
}