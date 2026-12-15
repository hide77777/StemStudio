# StemStudio

Windows desktop audio source separation application built with WinUI 3, .NET, and ONNX Runtime (CUDA GPU accelerated).

## Pre-trained Models

Pre-converted ONNX models are hosted on Hugging Face: [hide77777/StemStudio](https://huggingface.co/hide77777/StemStudio)

### Supported Models & Credits

* **`bs_roformer_vocal_1297.onnx`** — Vocal separation model originally trained by **Viperx**.
* **`mel_roformer_guitar.onnx`** — Guitar separation model originally trained by **becruily**.
* **`bs_roformer_sw_6s.onnx`** — 6-stem separation model originally trained by **jarredou**.
* **`bs_roformer_4s_musdb.onnx`** — 4-stem MUSDB18HQ model based on **BS-RoFormer**.
* **`htdemucs_ft_bass.onnx` / `htdemucs_6s.onnx`** — Based on **Demucs v4** by Meta Research.

## Acknowledgments

* RoFormer checkpoints were converted from PyTorch to ONNX using [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training).
* All credit for model training and weights belongs to their respective original authors (**Viperx**, **becruily**, **jarredou**, **ZFTurbo**, and **Meta Research**).
