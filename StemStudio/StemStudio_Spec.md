# StemStudio 設計・実装仕様書（v2.1 / Phase 1・Phase 2・多言語対応版）

## 1. プロジェクト概要

**StemStudio** は、Windows 11（x64）上で動作する軽量・高速な AI 音源分離およびベース強調（DSP / 波形補完）デスクトップアプリケーションである。
C# / .NET 10 / WinUI 3（Unpackaged 構成）と ONNX Runtime GPU（CUDA）を採用し、ローカル環境での高品質な楽器分離・ステム再処理・モデル管理を一貫して行うことを目的とする。

### 1.1 対象フェーズと本仕様書のスコープ

* **基盤・既存機能（実装済み）:**
  * マルチタブによる楽曲セッション管理、44.1kHz ステレオオーディオ入出力（WAV 32-bit float / 16-bit PCM）。
  * HTDemucs 系（4-stem / 6-stem）による ONNX Runtime（CUDA / CPU）音源分離。
  * キャッシュ済みベースステムに対する再処理パイプライン（`BassInpaintingEngine` によるドナー波形補完・スケール解析、`BassClarityProcessor` による明瞭化 EQ/DSP）。
  * 3 言語 UI（`LocalizationService`: 英語 `en` / 日本語 `ja` / 簡体字中国語 `zh`）、ユーザー設定永続化（`AppSettingsService`）、ダークモード標準対応。
* **Phase 1（実装済み・多言語対応整備対象）:**
  * モデルカタログ（`ModelCatalog`）、ストリーミングダウンローダー（`ModelDownloadService`）、モデル管理ダイアログ（`ModelManagerDialog`）による **HTDemucs 特化モデル群（`StemSplitio` 公式 ONNX 6 種）** のアプリ内ダウンロード・削除・即時反映機能。
  * 上記モデル管理 UI およびカタログ説明文の `LocalizationService`（`en` / `ja` / `zh`）への完全統合。
* **Phase 2（本仕様書での新規実装対象）:**
  * **BS-RoFormer / Mel-Band RoFormer / SCNet 系** の次世代最高品質モデルに対応するための推論エンジン抽象化・新規推論クラス実装。
  * PyTorch 形式（`.ckpt` / `.pth` + `.yaml`）を ONNX 形式（`.onnx` + サイドカー設定 `.model.json`）へ変換・検証するための Python 変換ツール群（`Tools/convert_to_onnx/`）の構築。
  * 変換済みモデルの配信（Hugging Face / GitHub Releases 等）およびローカルインポートに対応したモデル管理・ダウンロード機能の拡張（全 UI 文言の 3 言語対応を含む）。

---

## 2. 技術スタックおよびビルド制約（重要）

### 2.1 環境・主要パッケージ

| 項目 | 仕様 / バージョン |
| :--- | :--- |
| ターゲットフレームワーク | `net10.0-windows10.0.26100.0`（`TargetPlatformMinVersion`: `10.0.17763.0`） |
| UI フレームワーク | WinUI 3（`UseWinUI=true`, `WindowsPackageType=None` Unpackaged 構成） |
| アーキテクチャ / RID | `x64`（`win-x64`） |
| MVVM | `CommunityToolkit.Mvvm` `8.4.0` |
| AI 推論 | `Microsoft.ML.OnnxRuntime.Gpu` `1.32.0`（CUDA EP 優先 + CPU フォールバック） |
| オーディオ / DSP | `NAudio` `2.2.1` / `NWaves` `0.9.6` |
| Windows App SDK | `Microsoft.WindowsAppSDK` / `Microsoft.Windows.SDK.BuildTools` / `Microsoft.Windows.SDK.BuildTools.WinApp` |

### 2.2 プロジェクト設定（`StemStudio.csproj`）の厳守事項

Antigravity によるコード生成・改修時、以下のビルド制約を絶対に破壊しないこと。

1. **Unpackaged 構成の維持:**
   * `<WindowsPackageType>None</WindowsPackageType>` を維持する。
   * `PublishSingleFile` は WinUI 3 の `resources.pri` / ネイティブ DLL 解決と競合し `0xC000027B` クラッシュを引き起こすため、開発・通常ビルド設定には有効化しない。
2. **ONNX Runtime DLL の競合回避:**
   * `Microsoft.Windows.AI.MachineLearning` 由来の `DirectML.dll` / `onnxruntime.dll` を除外する MSBuild ターゲット `ExcludeWinAppSdkOnnxRuntime` を維持する。
3. **モデルファイルの出力先コピー設定:**
   * 大容量の `.onnx` / `.model.json` 等を `<Content>` に含めると WinUI 3 の PRI 生成と干渉するため、必ず `<None>` として指定する。
   ```xml
   <ItemGroup>
     <None Include="Models\**\*">
       <CopyToOutputDirectory>PreserveNewest</CopyToOutputDirectory>
     </None>
   </ItemGroup>
   ```
4. **AOT / CsWinRT 警告への配慮:**
   * 新規追加する `ObservableObject` のプロパティは、`[ObservableProperty]` の partial property 構文または明示的プロパティを採用し、新規の `MVVMTK0045` / `CsWinRT1032` 警告を増やさない。

---

## 3. ディレクトリ・ファイル構成

```text
StemStudio/
├── StemStudio/
│   ├── App.xaml / App.xaml.cs
│   ├── StemStudio.csproj
│   ├── Models/                                # 実行時に bin\...\win-x64\Models\ へコピー
│   │   ├── htdemucs_ft_bass.onnx
│   │   ├── htdemucs_6s.onnx
│   │   └── (*.onnx, *.onnx.data, *.model.json, custom_catalog.json)
│   ├── Core/
│   │   ├── AI/
│   │   │   ├── ModelCatalog.cs                # [既存・拡張] モデルカタログ定義・多言語キー連携・外部カタログ読込
│   │   │   ├── ModelMetadata.cs               # [新規] .model.json サイドカー定義のデシリアライズ型
│   │   │   ├── ModelDownloadService.cs        # [既存・拡張] 複数ファイル(.onnx/.data/.json)DL・検証・削除
│   │   │   ├── ISeparationEngine.cs           # [新規] 全モデル共通の推論エンジンインターフェース
│   │   │   ├── SeparationEngineFactory.cs     # [新規] モデルメタデータ/カタログに基づくエンジン生成
│   │   │   ├── ChunkedOverlapProcessor.cs     # [新規] 共通チャンク分割・パディング・Overlap-Add 処理
│   │   │   ├── StftProcessor.cs               # [新規] 複素 STFT / iSTFT（Hann窓・reflect padding 準拠）
│   │   │   ├── OnnxSeparationEngine.cs        # [既存・改修] HTDemucs エンジン（ISeparationEngine 実装）
│   │   │   ├── RoFormerSeparationEngine.cs    # [新規] BS-RoFormer / Mel-Band RoFormer 推論エンジン
│   │   │   └── ScNetSeparationEngine.cs       # [新規] SCNet (XL / Large / Standard) 推論エンジン
│   │   ├── Audio/
│   │   │   ├── AudioBuffer.cs
│   │   │   └── AudioIoService.cs
│   │   ├── DSP/
│   │   │   ├── BassClarityProcessor.cs
│   │   │   └── BassInpaintingEngine.cs
│   │   ├── Localization/
│   │   │   └── LocalizationService.cs         # [既存・拡張] Phase 1 & Phase 2 新規UI/モデル説明の3言語辞書追加
│   │   └── Settings/
│   │       └── AppSettingsService.cs
│   ├── ViewModels/
│   │   └── MainViewModel.cs                   # [既存・改修] ISeparationEngine 連携・動的ステム有効化・言語切替連動
│   └── Views/
│       ├── MainWindow.xaml / MainWindow.xaml.cs
│       └── ModelManagerDialog.cs              # [既存・拡張] 3言語対応・アーキテクチャ表示・ローカルインポート対応
└── Tools/
    └── convert_to_onnx/                       # [新規] Phase 2 Python ONNX 変換・検証ツール群
        ├── requirements.txt
        ├── export_roformer.py                 # BS-RoFormer / Mel-Band RoFormer (.ckpt + .yaml -> .onnx + .model.json)
        ├── export_scnet.py                    # SCNet (.ckpt/.pth + .yaml -> .onnx + .model.json)
        ├── verify_onnx.py                     # PyTorch 出力 vs ONNX Runtime 出力の数値誤差・SNR 検証
        └── README.md                          # 変換・配布手順書
```

---

## 4. 多言語化仕様（`Core/Localization/LocalizationService.cs`）

### 4.1 既存ローカライズ機構のルール

* `LocalizationService` はシングルトン（`LocalizationService.Instance`）であり、対応言語は **`en`（English / フォールバック既定）**、**`ja`（日本語）**、**`zh`（简体中文）** の 3 言語である。
* すべての翻訳エントリは `LocalizationService.cs` 内の `Entries` 配列（`(string Key, string Ja, string En, string Zh)`）に集約されており、`Lookup` 辞書から `Get(key)` / `Format(key, args)` で取得する。
* 言語切替時は `CurrentLanguageCode` のセッターが `PropertyChanged(this, new PropertyChangedEventArgs(string.Empty))` を発火し、XAML 上で `Mode=OneWay` バインドされた `Loc.<PropertyName>` プロパティが一括更新される。
* **実装原則:** Phase 1 で暫定的に日本語直書きとなっていた `ModelManagerDialog.cs` / `ModelCatalog.cs` / `MainWindow.xaml` のツールチップおよび Phase 2 で追加する全 UI 文字列・エラーメッセージ・モデル説明文は、ハードコードせず必ず `LocalizationService` を経由すること。

### 4.2 `LocalizationService` に追加するプロパティ・翻訳キー一覧

`LocalizationService.cs` の XAML バインディング用プロパティおよび `Entries` 配列に、以下のキーを追加する。

#### ① XAML バインディング用プロパティ（`MainWindow.xaml` 等から `{x:Bind ViewModel.Loc.<Prop>, Mode=OneWay}` で参照）

* `public string TooltipManageModels => Get("TooltipManageModels");`

#### ② `Entries` 配列に追加する翻訳キー（3 言語定義）

| キー名 | 日本語 (`Ja`) | 英語 (`En`) | 簡体字中国語 (`Zh`) |
| :--- | :--- | :--- | :--- |
| **メイン画面・モデル管理ダイアログ共通** ||||
| `TooltipManageModels` | `AI 分離モデルのダウンロード・管理` | `Download & Manage AI Separation Models` | `下载与管理 AI 分离模型` |
| `ModelMgrTitle` | `AI 分離モデル管理 (Hugging Face)` | `AI Separation Model Manager (Hugging Face)` | `AI 分离模型管理 (Hugging Face)` |
| `ModelMgrSaveDir` | `保存先: {0}` | `Save directory: {0}` | `保存路径: {0}` |
| `ModelMgrClose` | `閉じる` | `Close` | `关闭` |
| `ModelMgrImportLocal` | `ローカルから追加 (.onnx / .model.json)` | `Import from Local (.onnx / .model.json)` | `从本地导入 (.onnx / .model.json)` |
| `ModelMgrImportSuccess` | `モデル「{0}」をインポートしました` | `Imported model "{0}"` | `已导入模型 "{0}"` |
| `ModelMgrImportInvalid` | `有効な .onnx モデルファイルを選択してください` | `Please select a valid .onnx model file` | `请选择有效的 .onnx 模型文件` |
| `ModelMgrMetaFormat` | `{0}  •  約 {1:F0} MB  •  {2}` | `{0}  •  ~{1:F0} MB  •  {2}` | `{0}  •  约 {1:F0} MB  •  {2}` |
| **ステータス・ボタン・進捗** ||||
| `ModelMgrBtnDownload` | `ダウンロード` | `Download` | `下载` |
| `ModelMgrBtnCancel` | `キャンセル` | `Cancel` | `取消` |
| `ModelMgrBtnDelete` | `削除` | `Delete` | `删除` |
| `ModelMgrStatusInstalled` | `導入済み` | `Installed` | `已安装` |
| `ModelMgrStatusNotInstalled` | `未導入` | `Not Installed` | `未安装` |
| `ModelMgrStatusConnecting` | `接続中...` | `Connecting...` | `连接中...` |
| `ModelMgrStatusProgress` | `{0:F1}% ({1:F1} / {2:F1} MB)  {3:F1} MB/s` | `{0:F1}% ({1:F1} / {2:F1} MB)  {3:F1} MB/s` | `{0:F1}% ({1:F1} / {2:F1} MB)  {3:F1} MB/s` |
| `ModelMgrStatusDone` | `導入済み（ダウンロード完了）` | `Installed (Download complete)` | `已安装（下载完成）` |
| `ModelMgrStatusCanceled` | `キャンセルしました` | `Canceled` | `已取消` |
| `ModelMgrStatusDeleted` | `削除しました` | `Deleted` | `已删除` |
| `ModelMgrStatusDownloadFail` | `失敗: {0}` | `Failed: {0}` | `失败: {0}` |
| `ModelMgrStatusDeleteFail` | `削除失敗: {0}` | `Delete failed: {0}` | `删除失败: {0}` |
| **カタログモデル説明文（Phase 1 HTDemucs 系）** ||||
| `CatalogDescHtDemucsFtVocals` | `ボーカル抽出に特化したファインチューニング済み 4 パートモデル` | `Fine-tuned 4-stem model specialized for vocal extraction` | `专为人声提取微调的 4 轨模型` |
| `CatalogDescHtDemucsFtDrums` | `ドラム抽出に特化したファインチューニング済み 4 パートモデル` | `Fine-tuned 4-stem model specialized for drum extraction` | `专为鼓组提取微调的 4 轨模型` |
| `CatalogDescHtDemucsFtBass` | `ベース抽出に特化したファインチューニング済み 4 パートモデル` | `Fine-tuned 4-stem model specialized for bass extraction` | `专为贝斯提取微调的 4 轨模型` |
| `CatalogDescHtDemucsFtOther` | `ギター・シンセ等のその他パートに特化した 4 パートモデル` | `Fine-tuned 4-stem model specialized for other instruments (guitar, synth, etc.)` | `专为吉他、合成器等其他乐器微调的 4 轨模型` |
| `CatalogDescHtDemucs4s` | `バランス重視の標準 4 パートモデル（単一モデルで全パート同時分離）` | `Balanced standard 4-stem model (separates all 4 stems simultaneously)` | `均衡型标准 4 轨模型（单模型同时分离全部 4 轨）` |
| `CatalogDescHtDemucs6s` | `ギターとピアノを独立分離できる 6 パートモデル` | `6-stem model capable of separating guitar and piano independently` | `可独立分离吉他与钢琴的 6 轨模型` |
| **Phase 2 推論エンジン・モデル説明文** ||||
| `CatalogDescBsRoFormerVocals` | `最高峰のボーカル分離精度を持つ BS-RoFormer 特化モデル` | `State-of-the-art BS-RoFormer model specialized for vocal separation` | `具备顶尖人声分离精度的 BS-RoFormer 专用模型` |
| `CatalogDescMelRoFormerGuitar` | `歪みギターやアコギの分離に特化した Mel-Band RoFormer モデル` | `Mel-Band RoFormer model specialized for electric and acoustic guitar separation` | `专为电吉他与木吉他分离优化的 Mel-Band RoFormer 模型` |
| `CatalogDescMelRoFormerPiano` | `ピアノの倍音と減衰を忠実に抽出する Mel-Band RoFormer モデル` | `Mel-Band RoFormer model specialized for faithful piano separation` | `忠实提取钢琴泛音与延音的 Mel-Band RoFormer 模型` |
| `CatalogDescScNetXl` | `低域位相とアタック再現に優れた高精度 4 パート分離モデル (SCNet XL)` | `High-precision 4-stem model with superior low-end phase and transient fidelity (SCNet XL)` | `低频相位与瞬态还原出色的 4 轨高精度分离模型 (SCNet XL)` |
| `StatusEngineInitError` | `推論エンジンの初期化に失敗しました: {0}` | `Failed to initialize inference engine: {0}` | `推理引擎初始化失败: {0}` |
| `StatusMetadataInvalid` | `モデルメタデータ (.model.json) の読み込みに失敗しました: {0}` | `Failed to load model metadata (.model.json): {0}` | `加载模型元数据 (.model.json) 失败: {0}` |

### 4.3 カタログおよびサイドカー `.model.json` での多言語解決ルール

1. `ModelCatalogEntry` は `DescriptionKey`（`LocalizationService` のキー）と `FallbackDescription`（外部カタログ用フォールバック文字列）の両方を保持し、`GetLocalizedDescription()` で `LocalizationService.Instance.Get(DescriptionKey)` を優先して返す。これにより、**ユーザーがアプリ上で言語を切り替えた際、`AvailableModels` の説明文も即座に切り替わる**。
2. `.model.json`（サイドカーメタデータ）には既定の `description` に加え、任意の多言語マップ `"descriptions": { "ja": "...", "en": "...", "zh": "..." }` を記述可能とする。C# 側は `LocalizationService.Instance.CurrentLanguageCode` に一致するエントリがあればそれを優先表示し、無ければ `description` へフォールバックする。

---

## 5. Phase 1 仕様：モデルカタログ & ダウンロード基盤

### 5.1 組み込み済み HTDemucs モデル一覧（StemSplitio 公式 ONNX / Opset 17 / FP32）

既存推論エンジンでそのまま動作するモデル群として、`ModelCatalog.cs` に以下を定義済みとする。

| ID | ファイル名 | 対象パート | 概算サイズ | ダウンロード URL |
| :--- | :--- | :--- | :--- | :--- |
| `htdemucs_ft_vocals` | `htdemucs_ft_vocals.onnx` | Vocals 特化 (4s) | 約 316 MB | `https://huggingface.co/StemSplitio/htdemucs-ft-vocals-onnx/resolve/main/htdemucs_ft_vocals.onnx` |
| `htdemucs_ft_drums` | `htdemucs_ft_drums.onnx` | Drums 特化 (4s) | 約 316 MB | `https://huggingface.co/StemSplitio/htdemucs-ft-drums-onnx/resolve/main/htdemucs_ft_drums.onnx` |
| `htdemucs_ft_bass` | `htdemucs_ft_bass.onnx` | Bass 特化 (4s) | 約 316 MB | `https://huggingface.co/StemSplitio/htdemucs-ft-bass-onnx/resolve/main/htdemucs_ft_bass.onnx` |
| `htdemucs_ft_other` | `htdemucs_ft_other.onnx` | Other 特化 (4s) | 約 316 MB | `https://huggingface.co/StemSplitio/htdemucs-ft-other-onnx/resolve/main/htdemucs_ft_other.onnx` |
| `htdemucs` | `htdemucs.onnx` | 4 パート汎用 | 約 316 MB | `https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/main/htdemucs.onnx` |
| `htdemucs_6s` | `htdemucs_6s.onnx` | 6 パート (+Guitar/Piano) | 約 258 MB | `https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s.onnx` |

### 5.2 ダウンロードサービス要件（`ModelDownloadService`）

* **ストリーミング保存 & 破損防止:**
  * 80KB バッファによる非同期ストリーミング書き込みを行い、通信中は `.part` 拡張子の一時ファイルへ保存する。
  * 完了後（および SHA-256 指定時はハッシュ一致確認後）に `File.Move(..., overwrite: true)` で確定ファイル名へリネームする。
  * キャンセル・例外発生時は `.part` ファイルを確実に削除する。
* **Phase 2 向けマルチファイル対応（拡張仕様）:**
  * 1 つのモデルが複数ファイルで構成されるケースに対応する：
    1. メインモデル: `<id>.onnx`（必須）
    2. サイドカーメタデータ: `<id>.model.json`（Phase 2 モデルでは必須）
    3. 外部ウェイトデータ: `<id>.onnx.data`（2GB 超モデルまたは分割出力時に任意）
  * ダウンロード時は全関連ファイルを順次（合計バイト数ベースの単一進捗として）取得し、削除時は関連ファイルをまとめて削除する。
  * 導入済み判定 `IsInstalled(entry)` は、`.onnx` の存在および最小サイズチェックに加え、メタデータ必須モデルでは `.model.json`（外部データ指定時は `.onnx.data`）の存在も検証する。

---

## 6. Phase 2 仕様：次世代推論エンジン（BS-RoFormer / Mel-Band RoFormer / SCNet）

### 6.1 対象アーキテクチャと楽器別分離戦略

公式・コミュニティで配布されている最高品質クラスのモデルは PyTorch 形式（`.ckpt` / `.pth`）＋ YAML 設定ファイル（`.yaml`）が主流であり、そのままでは C# の ONNX Runtime で読み込めない。
そのため、**「事前 ONNX 変換＋サイドカーメタデータ生成（Python ツール）」** と **「C# 側での専用推論エンジン＋チャンク/STFT 処理」** の二段構えで対応する。

| アーキテクチャ | 主な対象楽器・用途 | 出力ステム構造の例 |
| :--- | :--- | :--- |
| **BS-RoFormer** | ボーカル特化（Viperx 系）、ギター特化、ピアノ特化、4-stem / 6-stem | 2-stem（`target` + 残差 `instrumental`）または 4/6-stem |
| **Mel-Band RoFormer** | ボーカル特化、ギター特化、ピアノ特化、ストリングス特化 | 2-stem（`target` + 残差 `instrumental`）または Multi-stem |
| **SCNet (XL / Large)** | ベース・ドラム・その他を含む高品質 4 パート分離 | 4-stem（`drums`, `bass`, `other`, `vocals`） |

※ 2-stem 特化モデル（例：ギター特化やボーカル特化で 1 ステムのみを出力するモデル）では、推論出力を `targetStem` として取得し、必要に応じて **`原曲波形 - targetStem`（位相反転減算）で `other` / `instrumental` ステムを自動生成** できるオプションをサポートする。

---

### 6.2 サイドカーメタデータ仕様（`<model_id>.model.json`）

RoFormer や SCNet はチェックポイントごとにチャンク長・STFT パラメータ・出力ステム順が異なる。C# 側にモデル固有値をハードコードしないため、各 `.onnx` と同名の `.model.json` を同フォルダに配置して動的に読み込む。

```json
{
  "schema_version": 1,
  "id": "bs_roformer_vocals_1297",
  "display_name": "BS-RoFormer - Vocals",
  "architecture": "BsRoFormer",
  "target_instrument": "vocals",
  "description": "State-of-the-art BS-RoFormer model specialized for vocal separation",
  "descriptions": {
    "ja": "最高峰のボーカル分離精度を持つ BS-RoFormer 特化モデル",
    "en": "State-of-the-art BS-RoFormer model specialized for vocal separation",
    "zh": "具备顶尖人声分离精度的 BS-RoFormer 专用模型"
  },
  "io_mode": "waveform",
  "sample_rate": 44100,
  "channels": 2,
  "chunk_size": 352800,
  "default_overlap_ratio": 0.5,
  "window_type": "fade_linear",
  "input_tensor_name": "input",
  "output_tensor_name": "output",
  "output_layout": "B_C_T",
  "stems": [
    "vocals"
  ],
  "derive_residual_stem": true,
  "residual_stem_name": "other",
  "stft": {
    "n_fft": 2048,
    "hop_length": 441,
    "win_length": 2048,
    "window": "hann",
    "center": true,
    "pad_mode": "reflect",
    "normalized": false
  },
  "normalization": {
    "enabled": false,
    "epsilon": 1e-8
  }
}
```

#### 主要フィールド定義

* `architecture`: `"HtDemucs4"` | `"HtDemucs6"` | `"BsRoFormer"` | `"MelBandRoFormer"` | `"ScNet"`
* `io_mode`:
  * `"waveform"`（推奨）: ONNX モデル内部に STFT/iSTFT 相当の処理を含む、または時間領域エンドツーエンドで波形 `[1, 2, chunk_size]` を入出力するモード。
  * `"stft_complex"`（フォールバック）: ONNX モデルが周波数領域のネットワーク本体のみを持ち、C# 側の `StftProcessor` で STFT / iSTFT を行うモード。
* `output_layout`:
  * `"B_S_C_T"`: `[1, num_stems, 2, chunk_size]`（4-stem / 6-stem / Multi-stem モデル標準）
  * `"B_C_T"`: `[1, 2, chunk_size]`（単一楽器抽出特化の RoFormer モデル）
  * `"B_S_C_F_T_2"` / `"B_C_F_T_2"`: `stft_complex` モード時の複素スペクトログラム出力（実部/虚部チャネル）
* `stems`: 出力インデックス順のステムキー配列（例: `["drums", "bass", "other", "vocals"]` または `["guitar"]`）。
* `derive_residual_stem`: `true` の場合、単一抽出モデルの出力を原曲から差し引いた残差（`residual_stem_name`、既定 `"other"`）を追加ステムとして返す。

---

### 6.3 C# 推論エンジン抽象化仕様

#### ① 共通インターフェース（`Core/AI/ISeparationEngine.cs`）

```csharp
using StemStudio.Core.Audio;

namespace StemStudio.Core.AI;

public sealed record SeparationOptions(
    bool UseGpu,
    float OverlapRatio,
    IReadOnlySet<string> RequestedStems);

public sealed record SeparationProgress(
    double Percentage,
    string StatusText);

public interface ISeparationEngine : IDisposable
{
    ModelArchitecture Architecture { get; }
    IReadOnlyList<string> AvailableStems { get; }

    Task<Dictionary<string, AudioBuffer>> SeparateAsync(
        AudioBuffer inputAudio,
        SeparationOptions options,
        IProgress<SeparationProgress>? progress = null,
        CancellationToken cancellationToken = default);
}
```

#### ② エンジン生成ファクトリ（`Core/AI/SeparationEngineFactory.cs`）

1. 指定された `.onnx` と同階層に `<fileNameWithoutExt>.model.json` が存在する場合、`ModelMetadata` を読み込む。
2. `ModelMetadata` が存在しない場合、`ModelCatalog` の定義またはファイル名ヒューリスティック（`6s` → `HtDemucs6`、それ以外の `htdemucs` → `HtDemucs4`）で既存 HTDemucs 設定へフォールバックする。
3. `Architecture` に応じて以下を生成する：
   * `HtDemucs4` / `HtDemucs6` → `OnnxSeparationEngine`（既存エンジンを `ISeparationEngine` 準拠にラップ/改修）
   * `BsRoFormer` / `MelBandRoFormer` → `RoFormerSeparationEngine`
   * `ScNet` → `ScNetSeparationEngine`

#### ③ 共通チャンク分割・Overlap-Add プロセッサ（`Core/AI/ChunkedOverlapProcessor.cs`）

RoFormer および SCNet の双方で共通利用する高精度チャンク推論エンジン基盤。

1. **リサンプリング・チャネル正規化:**
   * 入力音声がモデルの `sample_rate`（通常 44,100 Hz）またはステレオ（2ch）と異なる場合、推論前に変換し、必要であれば出力時に元サンプルレートへ戻す。
2. **境界パディング（Reflection Padding）:**
   * 曲の開始・終了端での境界アーティファクトを防ぐため、先頭・末尾に `fadeSize` 分のミラー（reflect）パディングを付与する。
   * 楽曲長が `chunk_size` より短い場合は、右端をリフレクトまたはゼロパディングして 1 チャンクで推論後、元の長さで切り出す。
3. **ステップ長とオーバーラップ計算:**
   * `overlapRatio = Math.Clamp(options.OverlapRatio, 0.10f, 0.85f)`
   * `stepSize = Math.Max(1, (int)Math.Round(chunkSize * (1.0 - overlapRatio)))`
4. **窓関数（Windowing）と重み正規化:**
   * `fade_linear`（Music-Source-Separation-Training 標準の台形フェード窓：両端 `fadeSize = chunkSize / 10` を線形フェードイン/アウト、中央部を 1.0）または `hann` 窓を生成する。
   * 各チャンク出力に窓関数を乗算して出力バッファへ加算し、同時に `weightBuffer` へ窓関数を加算する。
   * 全チャンク処理後、各サンプルを `weightBuffer[i]`（`> 1e-8f`）で除算して正規化する。
5. **残差ステム生成（2-stem 特化モデル向け）:**
   * `metadata.DeriveResidualStem == true` かつ `RequestedStems` に `residual_stem_name` が含まれる場合、`residual[i] = input[i] - extracted[i]` で計算する。
6. **進捗通知とキャンセル:**
   * チャンク完了ごとに `cancellationToken.ThrowIfCancellationRequested()` を確認し、`IProgress<SeparationProgress>` へ `(completedChunks / totalChunks) * 100.0` を報告する。

#### ④ 複素 STFT / iSTFT プロセッサ（`Core/AI/StftProcessor.cs`）

`io_mode == "stft_complex"` の ONNX モデル（PyTorch の `torch.stft` / `torch.istft` を ONNX グラフ外へ分離したモデル）をサポートするための数値一致実装。

* **PyTorch 互換仕様:**
  * `window`: 周期 Hann 窓（`torch.hann_window(win_length, periodic=True)` 相当：`0.5 * (1 - cos(2πn / N))`）
  * `center = true`: 両端に `n_fft / 2` サンプルの `reflect` パディング（`pad_mode == "reflect"`）
  * FFT 実装: `NWaves` または高速 Radix-2 / Bluestein FFT（`n_fft = 2048` / `4096` 等、2 の冪乗に対応）
  * 出力形状: `[channels, n_fft / 2 + 1, num_frames, 2]`（Real / Imag）
  * iSTFT: 各フレームの逆 FFT 出力に合成窓を乗算して `hop_length` 間隔で Overlap-Add し、窓二乗和（COLAsum、`> 1e-11`）で除算後、両端 `n_fft / 2` をトリムする。
* **品質要件:**
  * STFT → iSTFT の往復（Round-trip）単体テストで、入力波形との最大誤差 `< 1e-5`（SNR > 100 dB）を満たすこと。

#### ⑤ ONNX Runtime セッション設定（GPU / CPU 共通）

* `SessionOptions`:
  * `UseGpu == true` 時、`AppendExecutionProvider_CUDA(0)` を試行。CUDA 初期化に失敗した場合は警告ログを残しつつ CPU EP へ自動フォールバックする。
  * `GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL`
  * バッチサイズは常に `1` とし、推論ループ外で入力配列を再利用して GC 圧迫と VRAM 断片化を抑える。
  * モデル切替時または不要時に前回の `InferenceSession` を確実に `Dispose()` して VRAM を解放する。

---

### 6.4 ViewModel / UI 連携仕様（Phase 2 & 多言語対応）

#### ① `MainViewModel.cs` の動的ステム制御 & 言語切替連動

現在の `ModelOptionItem.IsFourStem`（bool）による固定分岐を廃止し、**モデルごとの出力可能ステムリスト `IReadOnlyList<string> SupportedStems`** に基づく動的制御へ改修する。

* **モデル検出（`RefreshAvailableModels`）:**
  * `Models/` 内の `*.onnx` を走査し、以下を優先順に参照して `ModelOptionItem` を構築する：
    1. 同名の `<name>.model.json`（存在すれば `DisplayName`, `Descriptions` / `Description`, `Architecture`, `Stems`, `DeriveResidualStem` を採用）
    2. `ModelCatalog.All` のエントリ（`DescriptionKey` 経由で `LocalizationService` から多言語取得）
    3. ファイル名ベースのフォールバック（従来互換の `ModelDescGeneric4` / `ModelDescGeneric6` キー）
  * 言語切替時（`ApplyLocalizationToDynamicTexts()`）に全 `AvailableModels` の `RefreshLocalization()` を呼び出し、`ModelCatalog` 由来・`.model.json` の `descriptions` 由来双方の説明文を現在の `CurrentLanguageCode`（`en` / `ja` / `zh`）に合わせて更新する。
* **ステムチェックボックスの有効/無効制御（`UpdateStemAvailability`）:**
  * `StemOptions` の各項目（`vocals`, `guitar`, `bass`, `drums`, `piano`, `other`）について、`SelectedModel.SupportedStems.Contains(item.Key)` で `item.IsAvailable` を設定する。
  * 例：
    * `BS-RoFormer - Vocals`（`stems: ["vocals"]`, `derive_residual_stem: true`）選択時 → `vocals` と `other` のみ有効、他は無効。
    * `Mel-Band RoFormer - Guitar`（`stems: ["guitar"]`, `derive_residual_stem: true`）選択時 → `guitar` と `other` のみ有効。
    * `SCNet XL`（4-stem）選択時 → `drums`, `bass`, `other`, `vocals` が有効、`guitar`, `piano` は無効。
* **ベース後処理との連携:**
  * 選択モデルが `"bass"` ステムを出力する場合（HTDemucs / SCNet / BS-RoFormer Bass 等）、既存のキャッシュ保存・`BassInpaintingEngine`・`BassClarityProcessor`・`ReprocessBassOnlyAsync` がそのまま動作すること。

#### ② `ModelManagerDialog.cs` & `MainWindow.xaml` の多言語化と拡張

1. **ハードコード文字列の撤廃:**
   * `ModelManagerDialog.cs` 内の全 UI 文字列および `MainWindow.xaml` のダウンロードボタン `ToolTipService.ToolTip` を、4.2 節で定義した `LocalizationService` キー（`ModelMgrTitle`, `ModelMgrBtnDownload`, `TooltipManageModels` 等）へ置き換える。
2. **アーキテクチャバッジ表示:**
   * モデルカードにアーキテクチャ表示（`HTDemucs` / `BS-RoFormer` / `Mel-Band RoFormer` / `SCNet`）と対象楽器を表示する。
3. **カスタムカタログ / 配布 URL 対応:**
   * ユーザーが自身の Hugging Face リポジトリや GitHub Releases に配置した Phase 2 変換済みモデルのカタログ JSON（`Models/custom_catalog.json`）を読み込み、`ModelCatalog` にマージ表示できる仕組みを用意する。
4. **ローカルモデルインポートボタン:**
   * ダイアログ下部に `ModelMgrImportLocal` ボタンを配置し、Python 変換ツールで生成した直後のローカルファイル（`.onnx` および同階層の `.model.json` / `.onnx.data`）を `Models/` フォルダへコピーして即座にアプリから試用・聴き比べできるようにする。

---

## 7. Python ONNX 変換・検証ツール仕様（`Tools/convert_to_onnx/`）

Phase 2 モデル（BS-RoFormer / Mel-Band RoFormer / SCNet）は配布元が PyTorch 形式（`.ckpt` / `.pth` + `.yaml`）であるため、変換・検証・メタデータ自動生成を行う独立した Python CLI ツール群をリポジトリ内の `Tools/convert_to_onnx/` に実装する。

### 7.1 設計方針（STFT/iSTFT 変換の互換性対策）

PyTorch の `torch.stft` / `torch.istft` は `torch.onnx.export` 時に複素テンソルや Opset の制約でエラーになりやすい。変換スクリプトでは以下の 2 モードをサポートする。

1. **`--io-mode waveform`（既定・推奨）:**
   * モデル内の `torch.stft` / `torch.istft` を、実数テンソルのみで計算する ONNX 互換の `Conv1d` / `ConvTranspose1d` ベースの DFT/IDFT ラッパーへ差し替えてエクスポートする。
   * これにより、ONNX グラフ単体で `[1, 2, chunk_size]` → `[1, S, 2, chunk_size]`（または `[1, 2, chunk_size]`）の波形入出力が完結し、C# 側の STFT 差異による音質劣化を防げる。
2. **`--io-mode stft_complex`（フォールバック）:**
   * `Conv1d` 差し替えが困難な特殊構造モデル向けに、STFT 後〜iSTFT 前の実数/複素特徴ネットワーク部のみを ONNX 化し、付随する `.model.json` に `"io_mode": "stft_complex"` と YAML から抽出した正確な STFT パラメータ（`n_fft`, `hop_length`, `win_length`, `window`, `center`, `pad_mode`）を自動出力する。

### 7.2 CLI インターフェース仕様

#### ① `export_roformer.py`（BS-RoFormer / Mel-Band RoFormer 共通）

```bash
python export_roformer.py \
  --model-type bs_roformer \            # bs_roformer | mel_band_roformer
  --config path/to/config.yaml \
  --checkpoint path/to/model.ckpt \
  --output-dir ./exported \
  --model-id bs_roformer_vocals \
  --display-name "BS-RoFormer - Vocals" \
  --io-mode waveform \                  # waveform | stft_complex
  --fp16 false \                        # 既定 FP32（必要時のみ FP16 変換オプション）
  --opset 17
```

* **処理内容:**
  1. `config.yaml` を解析し、モデルハイパーパラメータ（`dim`, `depth`, `freqs_per_bands` / `num_bands`, `stft_n_fft`, `stft_hop_length`, `chunk_size`, `target_instrument` / `instruments`）を取得。
  2. モデルを構築して `.ckpt`（`state_dict` / `model_state_dict` 等のラップキーを自動解決）をロードし `eval()` に設定。
  3. ダミー入力（`[1, 2, chunk_size]` 等）で `torch.onnx.export` を実行（Opset 17、定数畳み込み有効、2GB 超の場合は自動的に外部データ `.onnx.data` を生成）。
  4. `onnx.checker.check_model` で整合性を確認し、`<model-id>.model.json`（多言語 `descriptions` テンプレートおよび SHA-256 含む）を自動生成する。

#### ② `export_scnet.py`（SCNet / SCNet-XL / SCNet-Large）

```bash
python export_scnet.py \
  --config path/to/config_scnet.yaml \
  --checkpoint path/to/scnet_xl.ckpt \
  --output-dir ./exported \
  --model-id scnet_xl_4s \
  --display-name "SCNet XL (4 Stems)" \
  --io-mode waveform \
  --opset 17
```

* **処理内容:**
  1. YAML から SCNet の構成（`dims`, `bandsplit_ratios`, `nfft`, `hop_size`, `sources`, `chunk_size`）を読み込む。
  2. `export_roformer.py` と同様に ONNX エクスポートおよび `<model-id>.model.json` を出力する。

#### ③ `verify_onnx.py`（数値精度・速度検証）

```bash
python verify_onnx.py \
  --pytorch-type bs_roformer \
  --config path/to/config.yaml \
  --checkpoint path/to/model.ckpt \
  --onnx ./exported/bs_roformer_vocals.onnx \
  --metadata ./exported/bs_roformer_vocals.model.json \
  --test-audio sample_10s.wav
```

* **合格基準:**
  * PyTorch 出力と ONNX Runtime（CUDA / CPU）出力の差分を計測し、**SNR ≥ 60 dB（FP32 時）** および **最大絶対誤差 < 1e-3** を確認してレポートを出力する。
  * 1 チャンクあたりの推論時間とピーク VRAM 使用量を表示する。

---

## 8. Antigravity 実装ロードマップ（実行タスク手順）

Antigravity は以下のステップ順に実装・ビルド検証を行うこと。各ステップ完了ごとに `dotnet build .\StemStudio\StemStudio.csproj -c Debug -p:Platform=x64` がエラー 0 で通ることを確認してから次へ進むこと。

### Step 1: 多言語辞書（`LocalizationService`）とメタデータ・エンジン抽象化の導入
* **作成・変更ファイル:**
  * `Core/Localization/LocalizationService.cs`（4.2 節の全翻訳キー `Ja` / `En` / `Zh` および `TooltipManageModels` プロパティの追加）
  * `Core/AI/ModelCatalog.cs`（`DescriptionKey` 連携による多言語説明取得に対応）
  * `Views/MainWindow.xaml` & `Views/ModelManagerDialog.cs`（ハードコード文字列を `LocalizationService` 呼び出しに置換）
  * `Core/AI/ModelMetadata.cs`（新規、`descriptions` 多言語マップ対応含む）
  * `Core/AI/ISeparationEngine.cs`（新規）
  * `Core/AI/OnnxSeparationEngine.cs`（`ISeparationEngine` 実装化、既存の HTDemucs 4s/6s 推論ロジックの挙動は変えない）
  * `Core/AI/SeparationEngineFactory.cs`（新規）
* **完了条件:**
  * 英語・日本語・簡体字中国語の言語切替で、モデル説明文・モデル管理ダイアログ・ツールチップがすべて切り替わること。
  * 既存の `htdemucs_ft_bass.onnx` および `htdemucs_6s.onnx` による分離処理が従来通り動作すること。

### Step 2: 共通チャンク処理と STFT/iSTFT プロセッサの実装
* **作成ファイル:**
  * `Core/AI/ChunkedOverlapProcessor.cs`（リフレクトパディング、フェード/Hann 窓、Overlap-Add、残差ステム計算）
  * `Core/AI/StftProcessor.cs`（PyTorch 互換 Hann 窓、`center=true`, `reflect` パディング、STFT/iSTFT）
* **完了条件:** ビルド成功、および STFT→iSTFT 往復誤差の簡易検証ロジックで `MaxAbsError < 1e-5` を満たすこと。

### Step 3: RoFormer / SCNet 推論エンジンの実装
* **作成・変更ファイル:**
  * `Core/AI/RoFormerSeparationEngine.cs`（`waveform` / `stft_complex` 両モード、`B_C_T` / `B_S_C_T` 両レイアウト対応）
  * `Core/AI/ScNetSeparationEngine.cs`（`waveform` / `stft_complex` 両モード、4-stem 出力対応）
  * `Core/AI/SeparationEngineFactory.cs`（上記 2 エンジンのルーティング有効化）
* **完了条件:** メタデータ JSON を伴うダミーまたは実変換 ONNX モデルで、CUDA / CPU 双方の推論セッション生成・出力形状マッピングが例外なく完結すること。

### Step 4: `MainViewModel`・`ModelCatalog`・`ModelDownloadService`・`ModelManagerDialog` の Phase 2 拡張
* **変更ファイル:**
  * `Core/AI/ModelCatalog.cs`（マルチファイル定義、`Models/custom_catalog.json` 読み込みマージ、`IsSupportedByCurrentEngine` を Phase 2 アーキテクチャでも有効化）
  * `Core/AI/ModelDownloadService.cs`（`.onnx` + `.model.json` + 任意 `.onnx.data` の一括ダウンロード・削除・SHA-256 任意検証）
  * `ViewModels/MainViewModel.cs`（`IsFourStem` から `SupportedStems` ベースの動的 UI 制御へ移行、`SeparationEngineFactory` を経由して分離実行、言語切替時のモデル説明更新）
  * `Views/ModelManagerDialog.cs`（アーキテクチャ表示、ローカル `.onnx` / `.model.json` インポートボタン追加、すべて `LocalizationService` キーを使用）
* **完了条件:**
  * 既存 HTDemucs モデルのダウンロード・選択・分離・ベース DSP/Inpainting 再処理にデグレードがないこと。
  * 2-stem（例：Vocals / Guitar 特化）の `.model.json` を配置した場合、対応するチェックボックスのみが有効化されること。

### Step 5: Python ONNX 変換・検証ツール群の作成
* **作成ファイル:**
  * `Tools/convert_to_onnx/requirements.txt`
  * `Tools/convert_to_onnx/export_roformer.py`
  * `Tools/convert_to_onnx/export_scnet.py`
  * `Tools/convert_to_onnx/verify_onnx.py`
  * `Tools/convert_to_onnx/README.md`
* **完了条件:** Python スクリプトの構文チェック通過、および `.ckpt`/`.pth` + `.yaml` から `.onnx` と `.model.json` を生成して `StemStudio\Models\` へ配置する手順が `README.md` に完結して記載されていること。