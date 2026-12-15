#!/usr/bin/env python3
"""SCNet / SCNet-XL / SCNet-Large (.ckpt/.pth + .yaml) -> ONNX (.onnx + .model.json) 変換ツール。

StemStudio Phase 2 推論エンジン（ScNetSeparationEngine）向けに、
PyTorch チェックポイントを ONNX Runtime 互換形式へエクスポートし、
サイドカーメタデータ (.model.json) を自動生成します。
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
from typing import Any

import onnx
import torch
import torch.nn as nn

from export_roformer import (
    RoFormerStftComplexWrapper,
    RoFormerWaveformWrapper,
    add_msst_to_syspath,
    compute_sha256,
    convert_to_fp16_if_requested,
    detect_output_layout,
    load_yaml_config,
    normalize_state_dict,
    patch_torch_stft_for_onnx,
    str2bool,
)


def import_scnet_class() -> type[nn.Module]:
    """SCNet クラスを既知のモジュール候補から探索してインポートする。"""
    candidates = [
        ("models.scnet.scnet", "SCNet"),
        ("models.scnet", "SCNet"),
        ("models.scnet_unofficial.scnet", "SCNet"),
        ("scnet", "SCNet"),
    ]

    errors: list[str] = []
    for module_name, class_name in candidates:
        try:
            mod = importlib.import_module(module_name)
            cls = getattr(mod, class_name)
            if isinstance(cls, type) and issubclass(cls, nn.Module):
                return cls
        except Exception as exc:  # pragma: no cover - 環境依存インポート探索
            errors.append(f"{module_name}.{class_name}: {exc}")

    joined = "\n  - ".join(errors)
    raise ImportError(
        "SCNet のモデルクラスをインポートできませんでした。\n"
        "Music-Source-Separation-Training リポジトリのパスを --msst-repo で指定してください。\n"
        f"試行した候補:\n  - {joined}"
    )


def build_scnet_model(config: dict[str, Any]) -> nn.Module:
    cls = import_scnet_class()
    model_cfg = dict(config.get("model", config))

    sig = inspect.signature(cls.__init__)
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_kwargs:
        filtered_cfg = model_cfg
    else:
        valid_params = set(sig.parameters.keys()) - {"self"}
        filtered_cfg = {k: v for k, v in model_cfg.items() if k in valid_params}

    return cls(**filtered_cfg)


def extract_scnet_params(config: dict[str, Any]) -> dict[str, Any]:
    audio_cfg = config.get("audio", {})
    model_cfg = config.get("model", {})
    training_cfg = config.get("training", {})

    sample_rate = int(audio_cfg.get("sample_rate", 44100))
    chunk_size = int(audio_cfg.get("chunk_size", 485100))
    channels = int(model_cfg.get("audio_channels", 2))

    n_fft = int(model_cfg.get("nfft", audio_cfg.get("n_fft", 4096)))
    hop_length = int(model_cfg.get("hop_size", audio_cfg.get("hop_length", 1024)))
    win_length = int(model_cfg.get("win_size", n_fft))
    normalized = bool(model_cfg.get("normalized", False))

    sources = model_cfg.get("sources") or training_cfg.get("instruments") or ["drums", "bass", "other", "vocals"]
    stems = [str(s).lower() for s in sources]

    return {
        "sample_rate": sample_rate,
        "chunk_size": chunk_size,
        "channels": channels,
        "stems": stems,
        "target_instrument": "all" if len(stems) > 1 else stems[0],
        "derive_residual_stem": len(stems) == 1,
        "residual_stem_name": "other" if "other" not in stems else "instrumental",
        "stft": {
            "n_fft": n_fft,
            "hop_length": hop_length,
            "win_length": win_length,
            "window": "hann",
            "center": True,
            "pad_mode": "reflect",
            "normalized": normalized,
        },
    }


def build_multilingual_descriptions(display_name: str, stems: list[str]) -> tuple[str, dict[str, str]]:
    stems_label = ", ".join(stems)
    en = f"{display_name} (SCNet ONNX model for {stems_label})"
    ja = f"{display_name}（SCNet ONNX モデル / 対象: {stems_label}）"
    zh = f"{display_name}（SCNet ONNX 模型 / 目标音轨: {stems_label}）"
    return en, {"ja": ja, "en": en, "zh": zh}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SCNet / SCNet-XL チェックポイントを StemStudio 用 ONNX + .model.json へ変換します。"
    )
    parser.add_argument("--config", required=True, type=Path, help="モデル設定 YAML ファイル (.yaml)")
    parser.add_argument("--checkpoint", required=True, type=Path, help="PyTorch チェックポイント (.ckpt / .pth)")
    parser.add_argument("--output-dir", required=True, type=Path, help="出力先ディレクトリ")
    parser.add_argument("--model-id", required=True, help="出力ファイル名のベース ID（例: scnet_xl_4s）")
    parser.add_argument("--display-name", required=True, help="StemStudio UI 上での表示名")
    parser.add_argument("--io-mode", default="waveform", choices=["waveform", "stft_complex"])
    parser.add_argument("--fp16", default=False, type=str2bool, help="FP16 変換を行うか (true/false、既定: false)")
    parser.add_argument("--opset", default=17, type=int, help="ONNX Opset バージョン（既定: 17）")
    parser.add_argument(
        "--msst-repo",
        default=None,
        type=Path,
        help="Music-Source-Separation-Training リポジトリのローカルパス（モデル定義インポート用）",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    add_msst_to_syspath(args.msst_repo)

    config = load_yaml_config(args.config)
    params = extract_scnet_params(config)
    model = build_scnet_model(config)

    checkpoint = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    state_dict = normalize_state_dict(checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[WARN] 未ロードのキーが {len(missing)} 件あります（先頭5件: {missing[:5]}）")
    if unexpected:
        print(f"[WARN] 余剰のキーが {len(unexpected)} 件あります（先頭5件: {unexpected[:5]}）")

    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output_dir / f"{args.model_id}.onnx"
    meta_path = args.output_dir / f"{args.model_id}.model.json"

    chunk_size = params["chunk_size"]
    channels = params["channels"]
    stft_cfg = params["stft"]

    with torch.no_grad(), patch_torch_stft_for_onnx(enabled=True):
        if args.io_mode == "waveform":
            export_module: nn.Module = RoFormerWaveformWrapper(model)
            dummy_input = torch.zeros((1, channels, chunk_size), dtype=torch.float32)
        else:
            export_module = RoFormerStftComplexWrapper(model, stft_cfg, chunk_size)
            n_fft = stft_cfg["n_fft"]
            hop = stft_cfg["hop_length"]
            n_freqs = n_fft // 2 + 1
            num_frames = (chunk_size // hop) + 1 if stft_cfg["center"] else ((chunk_size - n_fft) // hop) + 1
            dummy_input = torch.zeros((1, channels, n_freqs, num_frames, 2), dtype=torch.float32)

        sample_out = export_module(dummy_input)
        output_layout = detect_output_layout(sample_out, args.io_mode)

        print(f"[INFO] Exporting SCNet -> {onnx_path} (io_mode={args.io_mode}, opset={args.opset})")
        torch.onnx.export(
            export_module,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
        )

    convert_to_fp16_if_requested(onnx_path, args.fp16)

    print(f"[INFO] Validating ONNX model: {onnx_path}")
    onnx.checker.check_model(str(onnx_path))

    desc_en, descriptions = build_multilingual_descriptions(args.display_name, params["stems"])

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "id": args.model_id,
        "display_name": args.display_name,
        "architecture": "ScNet",
        "target_instrument": params["target_instrument"],
        "description": desc_en,
        "descriptions": descriptions,
        "io_mode": args.io_mode,
        "sample_rate": params["sample_rate"],
        "channels": channels,
        "chunk_size": chunk_size,
        "default_overlap_ratio": 0.5,
        "window_type": "fade_linear",
        "input_tensor_name": "input",
        "output_tensor_name": "output",
        "output_layout": output_layout,
        "stems": params["stems"],
        "derive_residual_stem": params["derive_residual_stem"],
        "residual_stem_name": params["residual_stem_name"],
        "stft": stft_cfg,
        "normalization": {
            "enabled": False,
            "epsilon": 1e-8,
        },
        "sha256": compute_sha256(onnx_path),
    }

    external_data_path = onnx_path.with_name(f"{onnx_path.name}.data")
    if external_data_path.exists():
        metadata["external_data_file"] = external_data_path.name
        metadata["external_data_sha256"] = compute_sha256(external_data_path)

    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[OK] ONNX:     {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.1f} MB)")
    print(f"[OK] Metadata: {meta_path}")
    print(f"[OK] Layout:   {output_layout} | Stems: {params['stems']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

