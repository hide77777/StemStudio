using StemStudio.Core.Localization;

namespace StemStudio.Core.AI;

/// <summary>
/// サイドカーメタデータ（.model.json）・カタログ・ファイル名に基づき適切な推論エンジンを生成するファクトリ
/// </summary>
public static class SeparationEngineFactory
{
    public static ISeparationEngine Create(
        string onnxModelPath,
        bool useGpu = true,
        int gpuDeviceId = 0)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(onnxModelPath);

        if (!File.Exists(onnxModelPath))
        {
            throw new FileNotFoundException(
                LocalizationService.Instance.Format("StatusNoModel", onnxModelPath),
                onnxModelPath);
        }

        ModelMetadata? metadata = null;
        string sidecarPath = ModelMetadata.GetSidecarPath(onnxModelPath);
        if (File.Exists(sidecarPath))
        {
            try
            {
                metadata = ModelMetadata.LoadFromFile(sidecarPath);
            }
            catch (Exception ex)
            {
                throw new InvalidDataException(
                    LocalizationService.Instance.Format("StatusMetadataInvalid", ex.Message),
                    ex);
            }
        }

        ModelArchitecture architecture = ResolveArchitecture(onnxModelPath, metadata);

        try
        {
            return architecture switch
            {
                ModelArchitecture.HtDemucs4 or ModelArchitecture.HtDemucs6 =>
                    new OnnxSeparationEngine(onnxModelPath, gpuDeviceId, useGpu, metadata),

                ModelArchitecture.BsRoFormer or ModelArchitecture.MelBandRoFormer =>
                    new RoFormerSeparationEngine(onnxModelPath, gpuDeviceId, useGpu, metadata, architecture),

                ModelArchitecture.ScNet =>
                    new ScNetSeparationEngine(onnxModelPath, gpuDeviceId, useGpu, metadata),

                _ => throw new NotSupportedException($"Unsupported model architecture: {architecture}")
            };
        }
        catch (NotSupportedException)
        {
            throw;
        }
        catch (InvalidDataException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                LocalizationService.Instance.Format("StatusEngineInitError", ex.Message),
                ex);
        }
    }

    public static ModelArchitecture ResolveArchitecture(string onnxModelPath, ModelMetadata? metadata = null)
    {
        if (metadata is not null)
        {
            return metadata.Architecture;
        }

        string fileName = Path.GetFileName(onnxModelPath);
        var catalogEntry = ModelCatalog.All.FirstOrDefault(c =>
            string.Equals(c.FileName, fileName, StringComparison.OrdinalIgnoreCase));

        if (catalogEntry is not null)
        {
            return catalogEntry.Architecture;
        }

        if (fileName.Contains("mel", StringComparison.OrdinalIgnoreCase) &&
            fileName.Contains("roformer", StringComparison.OrdinalIgnoreCase))
        {
            return ModelArchitecture.MelBandRoFormer;
        }

        if (fileName.Contains("roformer", StringComparison.OrdinalIgnoreCase))
        {
            return ModelArchitecture.BsRoFormer;
        }

        if (fileName.Contains("scnet", StringComparison.OrdinalIgnoreCase))
        {
            return ModelArchitecture.ScNet;
        }

        return fileName.Contains("6s", StringComparison.OrdinalIgnoreCase)
            ? ModelArchitecture.HtDemucs6
            : ModelArchitecture.HtDemucs4;
    }
}

