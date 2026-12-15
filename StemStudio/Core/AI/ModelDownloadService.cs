using System.Diagnostics;
using System.Net.Http;
using System.Security.Cryptography;

namespace StemStudio.Core.AI;

public readonly record struct ModelDownloadProgress(
    long BytesReceived,
    long TotalBytes,
    double BytesPerSecond)
{
    public double Percentage => TotalBytes > 0 ? Math.Clamp((double)BytesReceived / TotalBytes * 100.0, 0.0, 100.0) : 0.0;
}

public sealed class ModelDownloadService
{
    private const long MinWeightFileSizeBytes = 1024L * 1024;
    private static readonly HttpClient SharedHttpClient = CreateHttpClient();

    public string ModelsDirectory { get; }

    public ModelDownloadService(string? modelsDirectory = null)
    {
        ModelsDirectory = modelsDirectory ?? Path.Combine(AppContext.BaseDirectory, "Models");
    }

    public string GetModelPath(ModelCatalogEntry entry) =>
        Path.Combine(ModelsDirectory, entry.FileName);

    public string GetFilePath(string fileName) =>
        Path.Combine(ModelsDirectory, fileName);

    public bool IsInstalled(ModelCatalogEntry entry)
    {
        string mainPath = GetModelPath(entry);
        if (!File.Exists(mainPath))
        {
            return false;
        }

        bool hasExternalData = !string.IsNullOrWhiteSpace(entry.ExternalDataFileName);
        long mainLength = new FileInfo(mainPath).Length;
        if (!hasExternalData && mainLength <= MinWeightFileSizeBytes)
        {
            return false;
        }
        if (hasExternalData && mainLength <= 0)
        {
            return false;
        }

        if (!string.IsNullOrWhiteSpace(entry.MetadataFileName))
        {
            string metaPath = GetFilePath(entry.MetadataFileName);
            if (!File.Exists(metaPath) || new FileInfo(metaPath).Length <= 0)
            {
                return false;
            }
        }

        if (hasExternalData)
        {
            string dataPath = GetFilePath(entry.ExternalDataFileName!);
            if (!File.Exists(dataPath) || new FileInfo(dataPath).Length <= MinWeightFileSizeBytes)
            {
                return false;
            }
        }

        return true;
    }

    public void DeleteModel(ModelCatalogEntry entry)
    {
        var pathsToDelete = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            GetModelPath(entry)
        };

        if (!string.IsNullOrWhiteSpace(entry.MetadataFileName))
        {
            pathsToDelete.Add(GetFilePath(entry.MetadataFileName));
        }
        else
        {
            pathsToDelete.Add(ModelMetadata.GetSidecarPath(GetModelPath(entry)));
        }

        if (!string.IsNullOrWhiteSpace(entry.ExternalDataFileName))
        {
            pathsToDelete.Add(GetFilePath(entry.ExternalDataFileName));
        }
        else
        {
            pathsToDelete.Add(GetModelPath(entry) + ".data");
        }

        foreach (string path in pathsToDelete)
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    public async Task DownloadAsync(
        ModelCatalogEntry entry,
        IProgress<ModelDownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        Directory.CreateDirectory(ModelsDirectory);

        var files = entry.GetDownloadFiles();
        if (files.Count == 0)
        {
            throw new InvalidOperationException($"ダウンロード対象のファイル定義が空です: {entry.Id}");
        }

        var stagedFiles = new List<(string TempPath, string FinalPath)>(files.Count);
        var estimatedFileSizes = files.Select(f => Math.Max(0L, f.ApproximateSizeBytes)).ToArray();
        long totalEstimatedBytes = estimatedFileSizes.Sum();
        if (totalEstimatedBytes <= 0)
        {
            totalEstimatedBytes = Math.Max(0L, entry.ApproximateSizeBytes);
        }

        long cumulativeReceived = 0;
        var stopwatch = Stopwatch.StartNew();
        long lastReportMs = 0;

        try
        {
            for (int i = 0; i < files.Count; i++)
            {
                var file = files[i];
                string finalPath = GetFilePath(file.FileName);
                string tempPath = finalPath + ".part";
                stagedFiles.Add((tempPath, finalPath));

                using var response = await SharedHttpClient.GetAsync(
                    new Uri(file.DownloadUrl),
                    HttpCompletionOption.ResponseHeadersRead,
                    cancellationToken).ConfigureAwait(false);

                response.EnsureSuccessStatusCode();

                long? contentLength = response.Content.Headers.ContentLength;
                if (contentLength.HasValue && contentLength.Value > 0)
                {
                    long delta = contentLength.Value - estimatedFileSizes[i];
                    estimatedFileSizes[i] = contentLength.Value;
                    totalEstimatedBytes = Math.Max(cumulativeReceived + contentLength.Value, totalEstimatedBytes + delta);
                }

                bool verifySha256 = !string.IsNullOrWhiteSpace(file.Sha256);
                using var hasher = verifySha256 ? IncrementalHash.CreateHash(HashAlgorithmName.SHA256) : null;

                await using (var remoteStream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false))
                await using (var fileStream = new FileStream(
                    tempPath,
                    FileMode.Create,
                    FileAccess.Write,
                    FileShare.None,
                    bufferSize: 81920,
                    useAsync: true))
                {
                    var buffer = new byte[81920];
                    int bytesRead;
                    while ((bytesRead = await remoteStream.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
                    {
                        await fileStream.WriteAsync(buffer.AsMemory(0, bytesRead), cancellationToken).ConfigureAwait(false);
                        hasher?.AppendData(buffer, 0, bytesRead);
                        cumulativeReceived += bytesRead;

                        long elapsedMs = stopwatch.ElapsedMilliseconds;
                        long reportedTotal = Math.Max(totalEstimatedBytes, cumulativeReceived);
                        if (elapsedMs - lastReportMs >= 100 || cumulativeReceived == reportedTotal)
                        {
                            double speed = elapsedMs > 0 ? cumulativeReceived / (elapsedMs / 1000.0) : 0.0;
                            progress?.Report(new ModelDownloadProgress(cumulativeReceived, reportedTotal, speed));
                            lastReportMs = elapsedMs;
                        }
                    }
                }

                if (hasher is not null)
                {
                    string actualHash = Convert.ToHexString(hasher.GetHashAndReset());
                    string expectedHash = file.Sha256!.Trim();
                    if (!string.Equals(actualHash, expectedHash, StringComparison.OrdinalIgnoreCase))
                    {
                        throw new InvalidDataException(
                            $"SHA-256 mismatch for {file.FileName} (expected {expectedHash}, actual {actualHash})");
                    }
                }
            }

            // 全ファイルのダウンロード・検証完了後に確定ファイル名へ一括リネーム
            foreach (var (tempPath, finalPath) in stagedFiles)
            {
                File.Move(tempPath, finalPath, overwrite: true);
            }

            long finalElapsedMs = stopwatch.ElapsedMilliseconds;
            double finalSpeed = finalElapsedMs > 0 ? cumulativeReceived / (finalElapsedMs / 1000.0) : 0.0;
            progress?.Report(new ModelDownloadProgress(cumulativeReceived, Math.Max(totalEstimatedBytes, cumulativeReceived), finalSpeed));
        }
        catch
        {
            foreach (var (tempPath, _) in stagedFiles)
            {
                if (File.Exists(tempPath))
                {
                    try { File.Delete(tempPath); } catch { /* ignore cleanup errors */ }
                }
            }
            throw;
        }
    }

    /// <summary>
    /// ローカルの .onnx ファイル（または同名の .model.json）を関連ファイルごと Models フォルダへインポートする
    /// </summary>
    public async Task<string> ImportLocalModelAsync(
        string selectedFilePath,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(selectedFilePath) || !File.Exists(selectedFilePath))
        {
            throw new FileNotFoundException("Model file not found.", selectedFilePath);
        }

        string sourceOnnxPath = ResolveSourceOnnxPath(selectedFilePath);
        if (!File.Exists(sourceOnnxPath) ||
            !string.Equals(Path.GetExtension(sourceOnnxPath), ".onnx", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException("A valid .onnx model file is required.");
        }

        Directory.CreateDirectory(ModelsDirectory);

        string onnxFileName = Path.GetFileName(sourceOnnxPath);
        string destOnnxPath = Path.Combine(ModelsDirectory, onnxFileName);
        await CopyIfDifferentAsync(sourceOnnxPath, destOnnxPath, cancellationToken).ConfigureAwait(false);

        // 同階層のサイドカー .model.json があれば検証しつつコピー
        string sourceMetaPath = ModelMetadata.GetSidecarPath(sourceOnnxPath);
        if (File.Exists(sourceMetaPath))
        {
            // 不正な JSON の場合は早期に例外を投げて通知する
            _ = ModelMetadata.LoadFromFile(sourceMetaPath);
            string destMetaPath = ModelMetadata.GetSidecarPath(destOnnxPath);
            await CopyIfDifferentAsync(sourceMetaPath, destMetaPath, cancellationToken).ConfigureAwait(false);
        }

        // 同階層の外部ウェイト .onnx.data があればコピー
        string sourceDataPath = sourceOnnxPath + ".data";
        if (File.Exists(sourceDataPath))
        {
            string destDataPath = destOnnxPath + ".data";
            await CopyIfDifferentAsync(sourceDataPath, destDataPath, cancellationToken).ConfigureAwait(false);
        }

        return onnxFileName;
    }

    private static string ResolveSourceOnnxPath(string selectedFilePath)
    {
        if (selectedFilePath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase))
        {
            return selectedFilePath;
        }

        if (selectedFilePath.EndsWith(".model.json", StringComparison.OrdinalIgnoreCase))
        {
            string basePath = selectedFilePath[..^".model.json".Length];
            return basePath + ".onnx";
        }

        return selectedFilePath;
    }

    private static async Task CopyIfDifferentAsync(
        string sourcePath,
        string destinationPath,
        CancellationToken cancellationToken)
    {
        string fullSource = Path.GetFullPath(sourcePath);
        string fullDest = Path.GetFullPath(destinationPath);
        if (string.Equals(fullSource, fullDest, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        string tempDest = fullDest + ".part";
        try
        {
            await using (var src = new FileStream(fullSource, FileMode.Open, FileAccess.Read, FileShare.Read, 81920, useAsync: true))
            await using (var dst = new FileStream(tempDest, FileMode.Create, FileAccess.Write, FileShare.None, 81920, useAsync: true))
            {
                await src.CopyToAsync(dst, 81920, cancellationToken).ConfigureAwait(false);
            }

            File.Move(tempDest, fullDest, overwrite: true);
        }
        catch
        {
            if (File.Exists(tempDest))
            {
                try { File.Delete(tempDest); } catch { /* ignore cleanup errors */ }
            }
            throw;
        }
    }

    private static HttpClient CreateHttpClient()
    {
        var client = new HttpClient
        {
            Timeout = Timeout.InfiniteTimeSpan
        };
        client.DefaultRequestHeaders.UserAgent.ParseAdd("StemStudio/1.0");
        return client;
    }
}