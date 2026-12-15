#!/usr/bin/env python3
"""PyTorch 出力 vs ONNX Runtime 出力の数値誤差（SNR / 最大絶対誤差）および速度・VRAM 検証ツール。

合格基準（FP32 既定）:
  - SNR >= 60.0 dB
  - 最大絶対誤差 (Max Abs Error) < 1e-3
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from export_roformer import (
    _onnx_compatible_stft,
    add_msst_to_syspath,
    build_roformer_model,
    load_yaml_config,
    normalize_state_dict,
)
from export_scnet import build_scnet_model


def load_test_chunk(test_audio: Path | None, sample_rate: int, channels: int, chunk_size: int) -> np.ndarray:
    """検証用チャンク [1, C, chunk_size] (float32) を読み込むか、テスト信号を生成する。"""
    if test_audio is None:
        rng = np.random.default_rng(42)
        t = np.arange(chunk_size, dtype=np.float32) / float(sample_rate)
        left = 0.25 * np.sin(2.0 * math.pi * 440.0 * t) + 0.10 * rng.standard_normal(chunk_size).astype(np.float32)
        right = 0.25 * np.sin(2.0 * math.pi * 554.37 * t) + 0.10 * rng.standard_normal(chunk_size).astype(np.float32)
        wave = np.stack([left, right], axis=0) if channels == 2 else left[None, :]
        return np.clip(wave, -1.0, 1.0)[None, :, :].astype(np.float32)

    audio, sr = sf.read(str(test_audio), dtype="float32", always_2d=True)  # [L, C]
    if sr != sample_rate:
        try:
            import librosa

            audio = np.stack(
                [librosa.resample(audio[:, ch], orig_sr=sr, target_sr=sample_rate) for ch in range(audio.shape[1])],
                axis=1,
            )
        except ImportError as exc:
            raise ImportError(
                f"テスト音声のサンプルレート ({sr}Hz) がモデル ({sample_rate}Hz) と異なります。"
                "librosa をインストールするか 44.1kHz WAV を指定してください。"
            ) from exc

    # チャネル数を調整
    if audio.shape[1] == 1 and channels == 2:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > channels:
        audio = audio[:, :channels]

    # chunk_size にトリムまたはゼロパディング
    if audio.shape[0] >= chunk_size:
        audio = audio[:chunk_size, :]
    else:
        pad = np.zeros((chunk_size - audio.shape[0], channels), dtype=np.float32)
        audio = np.concatenate([audio, pad], axis=0)

    return audio.T[None, :, :].astype(np.float32)  # [1, C, chunk_size]


def compute_snr_and_max_error(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    diff = reference.astype(np.float64) - candidate.astype(np.float64)
    max_abs_err = float(np.max(np.abs(diff)))
    signal_power = float(np.sum(reference.astype(np.float64) ** 2))
    noise_power = float(np.sum(diff ** 2))
    if noise_power <= 1e-30:
        snr_db = float("inf")
    else:
        snr_db = 10.0 * math.log10(max(signal_power, 1e-30) / noise_power)
    return snr_db, max_abs_err


def select_ort_providers(device_mode: str) -> list[str]:
    available = ort.get_available_providers()
    if device_mode == "cpu":
        return ["CPUExecutionProvider"]
    if device_mode == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(f"CUDAExecutionProvider が利用できません (利用可能: {available})")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PyTorch モデル出力と ONNX Runtime 出力の数値一致（SNR / 最大絶対誤差）を検証します。"
    )
    parser.add_argument(
        "--pytorch-type",
        required=True,
        choices=["bs_roformer", "mel_band_roformer", "scnet"],
    )
    parser.add_argument("--config", required=True, type=Path, help="モデル設定 YAML (.yaml)")
    parser.add_argument("--checkpoint", required=True, type=Path, help="PyTorch チェックポイント (.ckpt / .pth)")
    parser.add_argument("--onnx", required=True, type=Path, help="変換済み ONNX モデル (.onnx)")
    parser.add_argument("--metadata", required=True, type=Path, help="サイドカーメタデータ (.model.json)")
    parser.add_argument(
        "--test-audio",
        default=None,
        type=Path,
        help="検証用オーディオファイル（省略時は合成信号を使用）",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--min-snr-db", default=60.0, type=float, help="合格基準 SNR (dB)（既定: 60.0）")
    parser.add_argument("--max-abs-error", default=1e-3, type=float, help="合格基準 最大絶対誤差（既定: 1e-3）")
    parser.add_argument(
        "--msst-repo",
        default=None,
        type=Path,
        help="Music-Source-Separation-Training リポジトリのローカルパス",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    add_msst_to_syspath(args.msst_repo)

    metadata: dict[str, Any] = json.loads(args.metadata.read_text(encoding="utf-8"))
    config = load_yaml_config(args.config)

    if args.pytorch_type == "scnet":
        model = build_scnet_model(config)
    else:
        model = build_roformer_model(args.pytorch_type, config)

    checkpoint = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    model.load_state_dict(normalize_state_dict(checkpoint), strict=False)
    model.eval()

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    torch_device = torch.device("cuda" if use_cuda else "cpu")
    model.to(torch_device)

    sample_rate = int(metadata.get("sample_rate", 44100))
    channels = int(metadata.get("channels", 2))
    chunk_size = int(metadata.get("chunk_size", 352800))
    io_mode = str(metadata.get("io_mode", "waveform")).lower()
    input_name = str(metadata.get("input_tensor_name", "input"))
    output_name = str(metadata.get("output_tensor_name", "output"))

    wave_np = load_test_chunk(args.test_audio, sample_rate, channels, chunk_size)

    # 1. PyTorch リファレンス推論
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(torch_device)

    with torch.no_grad():
        wave_pt = torch.from_numpy(wave_np).to(torch_device)
        t0 = time.perf_counter()
        pt_out = model(wave_pt)
        if isinstance(pt_out, (tuple, list)):
            pt_out = pt_out[0]
        if use_cuda:
            torch.cuda.synchronize(torch_device)
        pt_ms = (time.perf_counter() - t0) * 1000.0
        pt_peak_vram_mb = (
            torch.cuda.max_memory_allocated(torch_device) / (1024 * 1024) if use_cuda else 0.0
        )

        if io_mode == "stft_complex":
            stft_cfg = metadata.get("stft", {})
            n_fft = int(stft_cfg.get("n_fft", 2048))
            hop = int(stft_cfg.get("hop_length", 441))
            win_len = int(stft_cfg.get("win_length", n_fft))
            center = bool(stft_cfg.get("center", True))
            normalized = bool(stft_cfg.get("normalized", False))
            window = torch.hann_window(win_len, periodic=True)

            # ONNX 入力用スペクトログラムと PyTorch 出力のスペクトログラム表現を揃えて比較
            ort_input_np = (
                _onnx_compatible_stft(
                    torch.from_numpy(wave_np).reshape(channels, chunk_size),
                    n_fft=n_fft,
                    hop_length=hop,
                    win_length=win_len,
                    window=window,
                    center=center,
                    normalized=normalized,
                    return_complex=False,
                )
                .unsqueeze(0)
                .numpy()
                .astype(np.float32)
            )

            pt_out_cpu = pt_out.detach().cpu()
            flat_shape = (-1, pt_out_cpu.shape[-1])
            pt_spec = _onnx_compatible_stft(
                pt_out_cpu.reshape(flat_shape),
                n_fft=n_fft,
                hop_length=hop,
                win_length=win_len,
                window=window,
                center=center,
                normalized=normalized,
                return_complex=False,
            )
            pt_ref_np = pt_spec.reshape(*pt_out_cpu.shape[:-1], pt_spec.shape[-3], pt_spec.shape[-2], 2).numpy()
        else:
            ort_input_np = wave_np
            pt_ref_np = pt_out.detach().cpu().numpy()

    # PyTorch モデルの VRAM を解放してから ORT を計測
    del model
    if use_cuda:
        torch.cuda.empty_cache()

    # 2. ONNX Runtime 推論
    providers = select_ort_providers(args.device)
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(args.onnx), sess_options=sess_opts, providers=providers)

    active_input = input_name if any(i.name == input_name for i in session.get_inputs()) else session.get_inputs()[0].name
    active_output = output_name if any(o.name == output_name for o in session.get_outputs()) else session.get_outputs()[0].name

    # ウォームアップ 1 回 + 本計測
    _ = session.run([active_output], {active_input: ort_input_np})
    t1 = time.perf_counter()
    ort_out_np = session.run([active_output], {active_input: ort_input_np})[0]
    ort_ms = (time.perf_counter() - t1) * 1000.0

    if pt_ref_np.shape != ort_out_np.shape:
        print(f"[FAIL] 出力シェイプが一致しません: PyTorch={pt_ref_np.shape}, ORT={ort_out_np.shape}")
        return 1

    snr_db, max_abs_err = compute_snr_and_max_error(pt_ref_np, ort_out_np)
    passed = (snr_db >= args.min_snr_db) and (max_abs_err < args.max_abs_error)

    print("=== ONNX Verification Report ===")
    print(f"Model:           {args.onnx.name} ({args.pytorch_type}, io_mode={io_mode})")
    print(f"ORT Providers:   {session.get_providers()}")
    print(f"Output Shape:    {ort_out_np.shape}")
    print(f"PyTorch Time:    {pt_ms:.1f} ms / chunk (Peak VRAM: {pt_peak_vram_mb:.1f} MB)")
    print(f"ORT Time:        {ort_ms:.1f} ms / chunk")
    print(f"SNR:             {snr_db:.2f} dB (threshold >= {args.min_snr_db:.1f} dB)")
    print(f"Max Abs Error:   {max_abs_err:.6e} (threshold < {args.max_abs_error:.1e})")
    print(f"Result:          {'PASS' if passed else 'FAIL'}")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

