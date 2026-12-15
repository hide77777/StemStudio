# StemStudio Phase 2 ONNX 変換・検証ツール (`Tools/convert_to_onnx`)

BS-RoFormer / Mel-Band RoFormer / SCNet 系の PyTorch チェックポイント（`.ckpt` / `.pth` + `.yaml`）を、StemStudio の ONNX Runtime 推論エンジンでそのまま読み込める **`.onnx` + `.model.json`（サイドカーメタデータ）** へ変換・検証するための CLI ツール群です。

---

## 1. 環境構築

Python 3.10 以上（仮想環境推奨）で以下を実行します。

```powershell
cd Tools\convert_to_onnx
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch（CUDA 環境に合わせて公式サイト推奨コマンドで先に導入することを推奨）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 依存パッケージのインストール
pip install -r requirements.txt
```

モデル定義コード（`BSRoformer` / `MelBandRoformer` / `SCNet`）は [Music-Source-Separation-Training (MSST)](https://github.com/ZFTurbo/Music-Source-Separation-Training) リポジトリのものを使用します。任意のフォルダへクローンし、実行時に `--msst-repo` で指定してください。

```powershell
git clone https://github.com/ZFTurbo/Music-Source-Separation-Training.git C:\work\msst
```

---

## 2. ONNX 変換コマンド

### 2.1 BS-RoFormer / Mel-Band RoFormer (`export_roformer.py`)

```powershell
python export_roformer.py `
  --model-type bs_roformer `
  --config C:\work\models\config_bs_roformer_vocals.yaml `
  --checkpoint C:\work\models\model_bs_roformer_ep_317_sdr_12.9755.ckpt `
  --output-dir .\exported `
  --model-id bs_roformer_vocals_1297 `
  --display-name "BS-RoFormer - Vocals" `
  --io-mode waveform `
  --fp16 false `
  --opset 17 `
  --msst-repo C:\work\msst
```

Mel-Band RoFormer の場合は `--model-type mel_band_roformer` を指定します。

- `--io-mode waveform`（既定・推奨）: `torch.stft` / `torch.istft` を ONNX 互換の `Conv1d` / `ConvTranspose1d` へ自動置換し、波形 `[1, 2, chunk_size]` 入出力の単一 ONNX グラフを出力します。
- `--io-mode stft_complex`（フォールバック）: 複素スペクトログラム `[1, 2, F, T, 2]` 入出力の ONNX を生成し、C# 側の `StftProcessor` と連携させます。
- 2 GB を超えるモデルは自動的に外部ウェイトファイル `<model-id>.onnx.data` が同フォルダへ生成されます。

### 2.2 SCNet / SCNet-XL (`export_scnet.py`)

```powershell
python export_scnet.py `
  --config C:\work\models\config_musdb18_scnet_xl.yaml `
  --checkpoint C:\work\models\model_scnet_xl.ckpt `
  --output-dir .\exported `
  --model-id scnet_xl_4s `
  --display-name "SCNet XL (4 Stems)" `
  --io-mode waveform `
  --fp16 false `
  --opset 17 `
  --msst-repo C:\work\msst
```

---

## 3. 数値精度・推論速度の検証 (`verify_onnx.py`)

変換した `.onnx` と元の PyTorch モデルの出力差分を計測し、FP32 時の合格基準（**SNR ≥ 60.0 dB**・**最大絶対誤差 < 1e-3**）を満たすか確認します。

```powershell
python verify_onnx.py `
  --pytorch-type bs_roformer `
  --config C:\work\models\config_bs_roformer_vocals.yaml `
  --checkpoint C:\work\models\model_bs_roformer_ep_317_sdr_12.9755.ckpt `
  --onnx .\exported\bs_roformer_vocals_1297.onnx `
  --metadata .\exported\bs_roformer_vocals_1297.model.json `
  --test-audio C:\work\sample_10s.wav `
  --msst-repo C:\work\msst
```

※ `--test-audio` を省略した場合は合成テスト信号で自動検証します。

---

## 4. `StemStudio\Models\` への配置と利用手順

変換・検証が完了すると `.\exported\` に以下のファイルが生成されます。

- `<model-id>.onnx`（必須）
- `<model-id>.model.json`（必須：チャンク長・ステム構成・多言語説明文を保持）
- `<model-id>.onnx.data`（2 GB 超モデルの場合のみ生成）

### 方法 A: アプリ内の「モデル管理」からインポート（推奨）
1. StemStudio を起動し、AI 分離モデル欄の横にあるダウンロード管理ボタンを開きます。
2. ダイアログ下部の **「ローカルから追加 (.onnx / .model.json)」** ボタンをクリックし、生成された `.onnx`（または `.model.json`）を選択します。
3. 同階層の `.model.json` / `.onnx.data` も自動で `Models\` フォルダへコピーされ、即座にモデル選択リストへ反映されます。

### 方法 B: 手動配置
開発ビルド出力先（例: `StemStudio\bin\x64\Debug\net10.0-windows10.0.26100.0\win-x64\Models\`）またはリポジトリ内の `StemStudio\Models\` フォルダへ生成ファイルをまとめてコピーします。

### （任意）外部カタログ配信 (`Models\custom_catalog.json`)
Hugging Face や GitHub Releases にアップロードした変換済みモデルをアプリ内モデル管理ダイアログから直接ダウンロードしたい場合は、`Models\custom_catalog.json` を作成して以下のように記述します。

```json
{
  "models": [
    {
      "id": "bs_roformer_vocals_1297",
      "file_name": "bs_roformer_vocals_1297.onnx",
      "display_name": "BS-RoFormer - Vocals",
      "target_instrument": "Vocals",
      "architecture": "BsRoFormer",
      "approximate_size_bytes": 370000000,
      "download_url": "https://example.com/models/bs_roformer_vocals_1297.onnx",
      "sha256": "<onnx-sha256>",
      "metadata_file_name": "bs_roformer_vocals_1297.model.json",
      "metadata_download_url": "https://example.com/models/bs_roformer_vocals_1297.model.json",
      "supported_stems": ["vocals", "other"],
      "descriptions": {
        "ja": "最高峰のボーカル分離精度を持つ BS-RoFormer 特化モデル",
        "en": "State-of-the-art BS-RoFormer model specialized for vocal separation",
        "zh": "具备顶尖人声分离精度的 BS-RoFormer 专用模型"
      }
    }
  ]
}
```

