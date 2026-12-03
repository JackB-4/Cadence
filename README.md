# QuaverAR v8 — 4K Rhythm Map & Mapset Generator

**QuaverAR v8** is a `70.07M`-parameter Encoder–Decoder Autoregressive Event Transformer that generates complete 4-Key rhythm game beatmaps for **Quaver (`.qp` / `.qua`)** and **osu!mania 4K (`.osz` / `.osu`)** from raw audio and a scalar target difficulty (`1★–30★`), supporting both single charts and full 4-difficulty mapsets.

> **Pretrained Weights (HuggingFace):** [`JackertheHacker/QuaverAR-v8-70M`](https://huggingface.co/JackertheHacker/QuaverAR-v8-70M) (`140.2 MB` `bfloat16` EMA checkpoint — downloaded automatically during install/startup).

---

## Quick Start — QuaverAR Studio (Windows)

Paste this single command into PowerShell (no git or manual downloads required):

```powershell
irm https://raw.githubusercontent.com/JackB-4/QuaverAR/main/studio/install.ps1 | iex
```

Everything installs self-contained inside `%LOCALAPPDATA%\QuaverARStudio` (isolated Python venv, local HuggingFace model cache, portable `ffmpeg` if needed, Desktop & Start Menu shortcuts) with automatic hardware detection for **NVIDIA CUDA**, **AMD DirectML / ROCm**, and **Optimized CPU**.

### One-Click Uninstall (Zero Trace)

Click **Uninstall Completely** inside the QuaverAR Studio launcher, or run:

```powershell
& "$env:LOCALAPPDATA\QuaverARStudio\uninstall.ps1"
```

### Studio Features
- **Drag-and-Drop Audio:** Supports MP3, WAV, OGG, FLAC, OPUS, and M4A with instant preview.
- **Single Map or Full 4-Difficulty Mapset:** Generate a single target difficulty (`1★–30★`) or a complete 4-tier spread (`Easy / Normal / Hard / Insane`) sharing one audio-encoding pass.
- **Quaver & osu!mania Support:** Export playable `.qp` / `.qua` (Quaver) and `.osz` / `.osu` (osu!mania 4K) packages with shared MP3 audio, plus one-click **Import to Quaver** and **Import to osu!** (auto-detects Quaver, osu!lazer, and osu!stable).
- **4K Piano-Roll Previewer:** Scrub and play audio synced with the generated lanes across any difficulty tier.

---

## 1. End-to-End Pipeline

![End-to-End Pipeline](docs/01_end_to_end_pipeline.png)

1. **Beat Tracking & Beat Grid (`generate.py`):** `Beat This!` detects beats and downbeats. A linear regression grid fitter produces a steady `±0.005 BPM` grid or clean piecewise-constant segments on tempo changes, subdivided into **24 slots per beat** (covering 1/4, 1/6, 1/8, 1/12, 1/16, and 1/24 rhythms).
2. **Audio Representation (`tools/audio_features.py`):** Extracts `768`-dim frozen `muscriptor-small` embeddings (`100 Hz`, 5.0s windows, 2.5s stride) concatenated with `16`-dim 48 kHz 8-band log-energy and positive spectral-flux onsets plus `6` multi-scale macro energy features (`790` dims total), interpolated onto the 24-slot grid once per song.
3. **Autoregressive Event Decoding (`model/quaver_ar.py`):** Generates alternating `(TIME_Δ, 4K_ACTION)` event tokens under exact 4-lane hold-state grammar constraints, Audio-CFG (`w = 1.5`), and a replayable sliding-window ring-KV CUDA Graph (`2.7 ms/step` on RTX 3070).
4. **Candidate Ranking & Export (`tools/qua_export.py`, `tools/osu_export.py`):** Rolls out parallel candidates in one batched pass and selects the chart optimizing Quaver.API difficulty accuracy, pattern variety, song coverage, and onset energy alignment.

---

## 2. Model Architecture (`70.07M` Params)

![QuaverAR v8 Architecture Specification](docs/quaver_ar_v8_architecture_paper.png)

| Component | Specification |
|---|---|
| **Fine Audio Stem** | `Linear(790→256)` + `SubBeat(24)` + `BarBeat(4)` + `Linear(log BPM)` → `2 × PureConvNeXt1D(d=256, k=7)` → `H_fine ∈ R^(B×L×256)` |
| **Audio Encoder** | `Conv1d(256→512, k=8, s=6)` (`4` patches/beat) → `6 × AREncoderBlock(D=512, H=8, d_h=64, d_ff=1536)` with QK-RMSNorm, Half-Split RoPE, SwiGLU |
| **Conditioning (`ARCondNet`)** | Difficulty-only (`diff_only=True`): 64-dim sinusoidal + 3 monotonic features (`67 → 512 → 512`) projecting to `c_in`, `c_mid`, `c_mod` (shared AdaLN/FiLM), and `out_film` |
| **Decoder Input Fusion** | `TokEmb(357)` + `HoldEmb(16)` + `StepType(2)` + `SubBeat(24)` + `BarBeat(4)` + `PosProj(65→512)` + `c_in` + 5-point future fine-audio lookahead (`s + {0, 6, 12, 24, 48}`) |
| **Event Decoder** | `10 × ARDecoderCrossBlock(D=512, H=8, d_ff=1536, cross_every=1)` with U-Net skips (`L0..4 → L5..9`), Layer-0 Value Residuals (`v₀`), and Per-Layer Shared AdaLN/FiLM |
| **Attention Windows** | Sliding-window causal self-attention `W_self = 128` tokens (`O(128)` ring-KV); local audio-time cross-attention `W_cross = ±96` patches (±24 beats) with Cross-RoPE |
| **Guidance & Vocab** | Shared-encoder Audio-CFG (`audio_drop_prob = 0.12`, inference `w = 1.5`); `V = 357` (`BOS`, `EOS`, `PAD`, `TIME_Δ ∈ [0..96]`, `SKIP₉₆`, `NOOP`, `256` 4K actions) |

---

## 3. Training Methodology

![QuaverAR v8 Training Methodology](docs/03_training_methodology.png)

- **Multi-Game 4K Corpus:** Trained on ranked 4-Key Quaver and osu!mania charts represented as lossless `(TIME_Δ, 4K_ACTION)` sequences with strict song-level train/validation splits, 50% horizontal lane mirror augmentation, and ±4 ms beat-grid timing jitter.
- **1D Packed FlexAttention + Shared Song Encoding (`model/ar_dataset.py`):** Charts sharing a song beat-grid share a single encoder pass inside static-shape packs (`4,608` encoder patches / `10,752` decoder tokens), using sparse Triton `BlockMask` kernels for document isolation and windowed self/cross attention.
- **Optimization (`train_ar.py`, `model/fast_muon.py`):** Fast Muon on 2D Transformer weight matrices + AdamW on embeddings/norms/heads, Fused Triton pre-head FiLM + CrossEntropy loss, and regional `torch.compile` (`~39.4k dec tok/s` at `6.3 GB` VRAM on a single RTX 3070).
- **Two-Stage Curriculum:**
  1. **Stage 1 Pretraining (`20,000` steps, ~200M tokens):** Full multi-game corpus with cosine LR decay, 0.999 EMA, audio dropout (`p = 0.12`), prefix action perturbation (`p = 0.12`), and decoder token-embedding dropout (`U(0, 0.25)`).
  2. **Stage 2 Supervised Fine-Tuning (`1,000` steps):** High-craft Quaver charts (`3,538` diversity-filtered charts) at reduced learning rate to sharpen phrasing, difficulty accuracy, and long-note placement.

---

## Repository Layout

```
├── studio/                   # Standalone self-contained Windows Map Studio
│   ├── install.ps1           # One-command installer (NVIDIA CUDA / AMD GPU / CPU)
│   ├── uninstall.ps1         # One-click zero-trace uninstaller
│   ├── QuaverAR-Studio.ps1   # Native dark PowerShell WPF launcher GUI
│   ├── backend.py            # Lightweight inference server + HF model auto-downloader
│   ├── ui.html               # Drag-and-drop single-map & 4-diff mapset UI
│   └── requirements.txt      # Minimal PyPI inference dependencies
├── model/                    # QuaverAR v8 architecture, packed dataset, tokenizer, Muon
├── tools/                    # Quaver (.qua/.qp) & osu!mania (.osu/.osz) exporters, game import, audio features
├── docs/                     # Pipeline, paper-grade architecture, and training methodology diagrams
├── generate.py               # Single-map & 4-difficulty mapset inference engine
├── train_ar.py               # Two-stage packed FlexAttention Pretrain + SFT trainer
├── dashboard.py              # Training monitor + validation testing dashboard
└── dashboard_ui.html         # Training dashboard frontend
```
