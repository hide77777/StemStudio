#!/usr/bin/env python3
"""BS-RoFormer / Mel-Band RoFormer (.ckpt + .yaml) -> ONNX (.onnx + .model.json) 変換ツール。

StemStudio Phase 2 推論エンジン（RoFormerSeparationEngine）向けに、
PyTorch チェックポイントを ONNX Runtime 互換形式へエクスポートし、
サイドカーメタデータ (.model.json) を自動生成します。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


def str2bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "y", "on"}:
        return True
    if lowered in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"真偽値として解釈できません: {value}")


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """YAML 設定ファイルを読み込む（Python 固有タグを含む MSST YAML にも対応）。"""
    text = config_path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        data = yaml.load(text, Loader=yaml.FullLoader)
    if not isinstance(data, dict):
        raise ValueError(f"YAML ルートが辞書形式ではありません: {config_path}")
    return data


def normalize_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """各種チェックポイントのラップ構造および DDP プレフィックスを自動解決する。"""
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model", "state"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break

    if not isinstance(checkpoint, dict):
        raise ValueError("チェックポイントから state_dict を抽出できませんでした。")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in checkpoint.items():
        if not isinstance(v, torch.Tensor):
            continue
        name = k[7:] if k.startswith("module.") else k
        cleaned[name] = v
    return cleaned


def add_msst_to_syspath(msst_repo: Path | None) -> None:
    if msst_repo is None:
        return
    resolved = msst_repo.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"--msst-repo で指定されたディレクトリが見つかりません: {resolved}")
    path_str = str(resolved)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def import_roformer_class(model_type: str) -> type[nn.Module]:
    """BSRoformer / MelBandRoformer クラスを既知のモジュール候補から探索してインポートする。"""
    candidates = (
        [
            ("models.bs_roformer.bs_roformer", "BSRoformer"),
            ("models.bs_roformer", "BSRoformer"),
            ("bs_roformer", "BSRoformer"),
        ]
        if model_type == "bs_roformer"
        else [
            ("models.bs_roformer.mel_band_roformer", "MelBandRoformer"),
            ("models.bs_roformer", "MelBandRoformer"),
            ("mel_band_roformer", "MelBandRoformer"),
        ]
    )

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
        f"{model_type} のモデルクラスをインポートできませんでした。\n"
        f"Music-Source-Separation-Training リポジトリのパスを --msst-repo で指定してください。\n"
        f"試行した候補:\n  - {joined}"
    )


def build_roformer_model(model_type: str, config: dict[str, Any]) -> nn.Module:
    cls = import_roformer_class(model_type)
    model_cfg = dict(config.get("model", config))

    # コンストラクタが受け取れる引数のみをフィルタリングして渡す
    sig = inspect.signature(cls.__init__)
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_kwargs:
        filtered_cfg = model_cfg
    else:
        valid_params = set(sig.parameters.keys()) - {"self"}
        filtered_cfg = {k: v for k, v in model_cfg.items() if k in valid_params}

    return cls(**filtered_cfg)


def _onnx_compatible_stft(
    input_tensor: torch.Tensor,
    n_fft: int,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: torch.Tensor | None = None,
    center: bool = True,
    pad_mode: str = "reflect",
    normalized: bool = False,
    onesided: bool | None = True,
    return_complex: bool | None = None,
) -> torch.Tensor:
    """torch.stft を ONNX 互換の Conv1d 実数演算へ置き換える実装。"""
    hop = hop_length or (n_fft // 4)
    win_len = win_length or n_fft
    use_onesided = True if onesided is None else onesided

    original_shape = input_tensor.shape
    if input_tensor.dim() == 1:
        x = input_tensor.unsqueeze(0).unsqueeze(0)
    elif input_tensor.dim() == 2:
        x = input_tensor.unsqueeze(1)
    else:
        x = input_tensor.reshape(-1, 1, original_shape[-1])

    if center:
        pad = n_fft // 2
        x = F.pad(x, (pad, pad), mode=pad_mode)

    if window is None:
        win = torch.ones(win_len, dtype=x.dtype, device=x.device)
    else:
        win = window.to(dtype=x.dtype, device=x.device)

    if win_len < n_fft:
        left = (n_fft - win_len) // 2
        right = n_fft - win_len - left
        win = F.pad(win, (left, right))

    n_freqs = (n_fft // 2 + 1) if use_onesided else n_fft
    n_idx = torch.arange(n_fft, dtype=x.dtype, device=x.device).unsqueeze(0)
    k_idx = torch.arange(n_freqs, dtype=x.dtype, device=x.device).unsqueeze(1)
    angle = (2.0 * math.pi / n_fft) * (k_idx * n_idx)

    cos_basis = torch.cos(angle) * win.unsqueeze(0)
    sin_basis = -torch.sin(angle) * win.unsqueeze(0)
    if normalized:
        scale = 1.0 / math.sqrt(n_fft)
        cos_basis = cos_basis * scale
        sin_basis = sin_basis * scale

    kernel = torch.cat([cos_basis, sin_basis], dim=0).unsqueeze(1)  # [2*F, 1, n_fft]
    spec = F.conv1d(x, kernel, stride=hop)  # [B, 2*F, T]
    real = spec[:, :n_freqs, :]
    imag = spec[:, n_freqs:, :]
    out = torch.stack([real, imag], dim=-1)  # [B, F, T, 2]

    if input_tensor.dim() == 1:
        out = out.squeeze(0)
    elif input_tensor.dim() > 2:
        out = out.reshape(*original_shape[:-1], n_freqs, out.shape[-2], 2)

    if return_complex:
        return torch.complex(out[..., 0], out[..., 1])
    return out


def _onnx_compatible_istft(
    input_tensor: torch.Tensor,
    n_fft: int,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: torch.Tensor | None = None,
    center: bool = True,
    normalized: bool = False,
    onesided: bool | None = True,
    length: int | None = None,
    return_complex: bool = False,
) -> torch.Tensor:
    """torch.istft を ONNX 互換の ConvTranspose1d 実数演算へ置き換える実装。"""
    if return_complex:
        raise NotImplementedError("ONNX 互換 iSTFT は return_complex=True に対応していません。")

    hop = hop_length or (n_fft // 4)
    win_len = win_length or n_fft
    use_onesided = True if onesided is None else onesided

    if torch.is_complex(input_tensor):
        ri = torch.view_as_real(input_tensor)
    else:
        ri = input_tensor

    orig_shape = ri.shape  # [..., F, T, 2]
    n_freqs = orig_shape[-3]
    num_frames = orig_shape[-2]
    batch = int(math.prod(orig_shape[:-3])) if len(orig_shape) > 3 else 1
    ri_flat = ri.reshape(batch, n_freqs, num_frames, 2)

    dtype = ri_flat.dtype
    device = ri_flat.device
    if window is None:
        win = torch.ones(win_len, dtype=dtype, device=device)
    else:
        win = window.to(dtype=dtype, device=device)

    if win_len < n_fft:
        left = (n_fft - win_len) // 2
        right = n_fft - win_len - left
        win = F.pad(win, (left, right))

    n_idx = torch.arange(n_fft, dtype=dtype, device=device).unsqueeze(0)
    k_idx = torch.arange(n_freqs, dtype=dtype, device=device).unsqueeze(1)
    angle = (2.0 * math.pi / n_fft) * (k_idx * n_idx)

    # onesided 複素対称の重み付け（DC と Nyquist 以外を 2 倍）
    freq_weight = torch.ones((n_freqs, 1), dtype=dtype, device=device)
    if use_onesided and n_freqs > 2:
        freq_weight[1:-1, :] = 2.0
    scale = (1.0 / math.sqrt(n_fft)) if normalized else (1.0 / n_fft)

    cos_basis = torch.cos(angle) * freq_weight * scale * win.unsqueeze(0)
    sin_basis = -torch.sin(angle) * freq_weight * scale * win.unsqueeze(0)
    inv_kernel = torch.cat([cos_basis, sin_basis], dim=0).unsqueeze(1)  # [2*F, 1, n_fft]

    real_imag = torch.cat([ri_flat[..., 0], ri_flat[..., 1]], dim=1)  # [B, 2*F, T]
    wave = F.conv_transpose1d(real_imag, inv_kernel, stride=hop)  # [B, 1, L_pad]

    # COLA 窓二乗和による正規化
    win_sq = (win * win).reshape(1, 1, n_fft)
    ones_frames = torch.ones((1, 1, num_frames), dtype=dtype, device=device)
    envelope = F.conv_transpose1d(ones_frames, win_sq, stride=hop)
    wave = wave / torch.clamp(envelope, min=1e-11)

    wave = wave.squeeze(1)
    if center:
        pad = n_fft // 2
        if length is not None:
            wave = wave[:, pad : pad + length]
        else:
            wave = wave[:, pad:-pad]
    elif length is not None:
        wave = wave[:, :length]

    if len(orig_shape) > 3:
        wave = wave.reshape(*orig_shape[:-3], wave.shape[-1])
    else:
        wave = wave.squeeze(0)
    return wave


class _FakeComplexTensor:
    """ONNX エクスポート時に aten::complex を使わずに複素数演算を実数 [..., 2] でエミュレートするラッパー。"""

    def __init__(self, ri: torch.Tensor) -> None:
        self.ri = ri

    @property
    def shape(self):
        return self.ri.shape[:-1]

    @property
    def dtype(self):
        return self.ri.dtype

    @property
    def device(self):
        return self.ri.device

    def dim(self) -> int:
        return self.ri.dim() - 1

    def type(self, dtype):
        if isinstance(dtype, torch.dtype) and dtype.is_complex:
            return self
        return _FakeComplexTensor(self.ri.type(dtype))

    def to(self, *args, **kwargs):
        return _FakeComplexTensor(self.ri.to(*args, **kwargs))

    def cpu(self):
        return _FakeComplexTensor(self.ri.cpu())

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeComplexTensor(self.ri.reshape(*shape, 2))

    def __getitem__(self, item):
        if isinstance(item, tuple):
            return _FakeComplexTensor(self.ri[(*item, slice(None))])
        return _FakeComplexTensor(self.ri[item])

    def __setitem__(self, item, value):
        val_ri = value.ri if isinstance(value, _FakeComplexTensor) else value
        if isinstance(item, tuple):
            self.ri[(*item, slice(None))] = val_ri
        else:
            self.ri[item] = val_ri

    def __mul__(self, other):
        if isinstance(other, _FakeComplexTensor):
            a, b = self.ri[..., 0], self.ri[..., 1]
            c, d = other.ri[..., 0], other.ri[..., 1]
            real = a * c - b * d
            imag = a * d + b * c
            return _FakeComplexTensor(torch.stack([real, imag], dim=-1))
        return _FakeComplexTensor(self.ri * other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, _FakeComplexTensor):
            raise NotImplementedError
        return _FakeComplexTensor(self.ri / other)

    def scatter_add_(self, dim: int, index: torch.Tensor, src):
        src_ri = src.ri if isinstance(src, _FakeComplexTensor) else src
        idx_ri = index.unsqueeze(-1).expand_as(src_ri)
        self.ri.scatter_add_(dim, idx_ri, src_ri)
        return self


@contextmanager
def patch_torch_stft_for_onnx(enabled: bool):
    """waveform モードでのエクスポート時に torch.stft / torch.istft を ONNX 互換実装へ差し替える。"""
    if not enabled:
        yield
        return

    orig_stft = torch.stft
    orig_istft = torch.istft
    torch.stft = _onnx_compatible_stft  # type: ignore[assignment]
    torch.istft = _onnx_compatible_istft  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.stft = orig_stft  # type: ignore[assignment]
        torch.istft = orig_istft  # type: ignore[assignment]


class RoFormerWaveformWrapper(nn.Module):
    """[1, 2, chunk_size] 波形入力をそのまま推論するラッパー。"""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out


class RoFormerStftComplexWrapper(nn.Module):
    """stft_complex フォールバックモード用ラッパー（[1, 2, F, T, 2] 複素スペクトログラム入出力）。"""

    def __init__(self, model: nn.Module, stft_cfg: dict[str, Any], chunk_size: int) -> None:
        super().__init__()
        self.model = model
        self.n_fft = int(stft_cfg["n_fft"])
        self.hop_length = int(stft_cfg["hop_length"])
        self.win_length = int(stft_cfg["win_length"])
        self.center = bool(stft_cfg["center"])
        self.normalized = bool(stft_cfg["normalized"])
        self.chunk_size = chunk_size
        self.register_buffer("window", torch.hann_window(self.win_length, periodic=True))

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # 入力: [B, C, F, T, 2] -> iSTFT で波形へ復元し推論後、再度 STFT で複素表現へ戻す
        b, c, f, t, _ = spec.shape
        wave = _onnx_compatible_istft(
            spec.reshape(b * c, f, t, 2),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            normalized=self.normalized,
            length=self.chunk_size,
        ).reshape(b, c, self.chunk_size)

        out_wave = self.model(wave)
        if isinstance(out_wave, (tuple, list)):
            out_wave = out_wave[0]

        if out_wave.dim() == 4:
            # [B, S, C, L] -> [B, S, C, F, T, 2]
            bs, s, oc, length = out_wave.shape
            out_spec = _onnx_compatible_stft(
                out_wave.reshape(bs * s * oc, length),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=self.center,
                normalized=self.normalized,
                return_complex=False,
            )
            return out_spec.reshape(bs, s, oc, out_spec.shape[-3], out_spec.shape[-2], 2)

        # [B, C, L] -> [B, C, F, T, 2]
        bs, oc, length = out_wave.shape
        out_spec = _onnx_compatible_stft(
            out_wave.reshape(bs * oc, length),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            normalized=self.normalized,
            return_complex=False,
        )
        return out_spec.reshape(bs, oc, out_spec.shape[-3], out_spec.shape[-2], 2)


def extract_roformer_params(config: dict[str, Any]) -> dict[str, Any]:
    audio_cfg = config.get("audio", {})
    model_cfg = config.get("model", {})
    training_cfg = config.get("training", {})

    sample_rate = int(audio_cfg.get("sample_rate", 44100))
    chunk_size = int(audio_cfg.get("chunk_size", 352800))
    channels = 2 if model_cfg.get("stereo", True) else 1

    n_fft = int(model_cfg.get("stft_n_fft", audio_cfg.get("n_fft", 2048)))
    hop_length = int(model_cfg.get("stft_hop_length", audio_cfg.get("hop_length", 441)))
    win_length = int(model_cfg.get("stft_win_length", n_fft))
    normalized = bool(model_cfg.get("stft_normalized", False))

    target_instrument = training_cfg.get("target_instrument")
    instruments = training_cfg.get("instruments") or []
    num_stems = int(model_cfg.get("num_stems", 1))

    if target_instrument:
        stems = [str(target_instrument).lower()]
        derive_residual = True
    elif instruments and len(instruments) == num_stems:
        stems = [str(s).lower() for s in instruments]
        derive_residual = len(stems) == 1
    elif instruments:
        stems = [str(s).lower() for s in instruments[:num_stems]]
        derive_residual = len(stems) == 1
    else:
        stems = ["vocals"] if num_stems == 1 else ["drums", "bass", "other", "vocals"][:num_stems]
        derive_residual = len(stems) == 1

    residual_name = "other" if "other" not in stems else "instrumental"

    return {
        "sample_rate": sample_rate,
        "chunk_size": chunk_size,
        "channels": channels,
        "stems": stems,
        "target_instrument": str(target_instrument or (stems[0] if len(stems) == 1 else "all")),
        "derive_residual_stem": derive_residual,
        "residual_stem_name": residual_name,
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


def detect_output_layout(sample_output: torch.Tensor, io_mode: str) -> str:
    ndim = sample_output.dim()
    if io_mode == "stft_complex":
        if ndim == 6:
            return "B_S_C_F_T_2"
        if ndim == 5:
            return "B_C_F_T_2"
        raise ValueError(f"想定外の stft_complex 出力次元数です: shape={tuple(sample_output.shape)}")
    if ndim == 4:
        return "B_S_C_T"
    if ndim == 3:
        return "B_C_T"
    raise ValueError(f"想定外の waveform 出力次元数です: shape={tuple(sample_output.shape)}")


def convert_to_fp16_if_requested(onnx_path: Path, fp16: bool) -> None:
    if not fp16:
        return
    try:
        from onnxconverter_common import float16
    except ImportError as exc:
        raise ImportError(
            "--fp16 true を使うには onnxconverter-common が必要です (pip install onnxconverter-common)。"
        ) from exc

    model = onnx.load(str(onnx_path), load_external_data=True)
    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
    save_as_external = model_fp16.ByteSize() >= (2 * 1024 * 1024 * 1024 - 64 * 1024 * 1024)
    onnx.save_model(
        model_fp16,
        str(onnx_path),
        save_as_external_data=save_as_external,
        all_tensors_to_one_file=True,
        location=f"{onnx_path.name}.data",
    )


def build_multilingual_descriptions(model_type: str, display_name: str, stems: list[str]) -> tuple[str, dict[str, str]]:
    arch_label = "BS-RoFormer" if model_type == "bs_roformer" else "Mel-Band RoFormer"
    stems_label = ", ".join(stems)
    en = f"{display_name} ({arch_label} ONNX model for {stems_label})"
    ja = f"{display_name}（{arch_label} ONNX モデル / 対象: {stems_label}）"
    zh = f"{display_name}（{arch_label} ONNX 模型 / 目标音轨: {stems_label}）"
    return en, {"ja": ja, "en": en, "zh": zh}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BS-RoFormer / Mel-Band RoFormer チェックポイントを StemStudio 用 ONNX + .model.json へ変換します。"
    )
    parser.add_argument("--model-type", required=True, choices=["bs_roformer", "mel_band_roformer"])
    parser.add_argument("--config", required=True, type=Path, help="モデル設定 YAML ファイル (.yaml)")
    parser.add_argument("--checkpoint", required=True, type=Path, help="PyTorch チェックポイント (.ckpt / .pth)")
    parser.add_argument("--output-dir", required=True, type=Path, help="出力先ディレクトリ")
    parser.add_argument("--model-id", required=True, help="出力ファイル名のベース ID（例: bs_roformer_vocals）")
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
    params = extract_roformer_params(config)
    model = build_roformer_model(args.model_type, config)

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

        print(f"[INFO] Exporting {args.model_type} -> {onnx_path} (io_mode={args.io_mode}, opset={args.opset})")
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

    architecture = "BsRoFormer" if args.model_type == "bs_roformer" else "MelBandRoFormer"
    desc_en, descriptions = build_multilingual_descriptions(args.model_type, args.display_name, params["stems"])

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "id": args.model_id,
        "display_name": args.display_name,
        "architecture": architecture,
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
    print(f"[OK] Layout:   {output_layout} | Stems: {params['stems']} | Residual: {params['derive_residual_stem']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

