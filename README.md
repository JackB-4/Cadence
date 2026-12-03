# QuaverAR v8 — Full-Song AI 4K Rhythm Map & Mapset Generator

**QuaverAR v8 (`70.07M` params)** generates complete, musical, human-feeling 4-Key rhythm game beatmaps for **Quaver (`.qp` / `.qua`)** and **osu!mania 4K (`.osz` / `.osu`)** from raw audio + a single **Target Difficulty (`1★–30★`)** input — either a single chart or a complete **4-difficulty mapset (`Easy / Normal / Hard / Insane`)** in ~7–31 seconds on a single RTX 3070.

> **Pretrained Weights (HuggingFace):** [`JackertheHacker/QuaverAR-v8-70M`](https://huggingface.co/JackertheHacker/QuaverAR-v8-70M) (`140.2 MB` slim `bfloat16` EMA checkpoint — downloaded automatically by QuaverAR Studio on install/startup).

---

## Quick Start — QuaverAR Studio (Standalone Windows App)

**QuaverAR Studio** is a self-contained, zero-clutter map generation suite with a clean native PowerShell WPF launcher, drag-and-drop web UI, automatic hardware acceleration (**NVIDIA CUDA**, **AMD DirectML / ROCm**, or **Optimized CPU**), and one-click direct import into **Quaver** and **osu! (lazer & stable)**.

### One-Command Install (Self-Contained)
Everything installs strictly inside `%LOCALAPPDATA%\QuaverARStudio` (isolated Python venv, local HuggingFace model cache, portable `ffmpeg` if needed, Desktop & Start Menu shortcuts) — **zero** global Python packages, **zero** registry keys, and **zero** system PATH changes:

```powershell
# From a cloned checkout:
powershell -ExecutionPolicy Bypass -File .\studio\install.ps1
```

### One-Click Complete Uninstall (Zero Trace)
Click **🗑 Uninstall Completely** inside the QuaverAR Studio launcher window, or run:

```powershell
powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\QuaverARStudio\uninstall.ps1"
```

This stops any background engine, removes shortcuts, and deletes the entire `%LOCALAPPDATA%\QuaverARStudio` folder leaving zero trace behind.

### Studio Features
- **Drop Any Song:** MP3, WAV, OGG, FLAC, OPUS, M4A with instant audio preview.
- **Single Map OR Full 4-Difficulty Mapset:** Generate 1 chart at any star rating (`1★–30★`), or a complete 4-tier mapset (`Easy / Normal / Hard / Insane` with customizable star spreads) sharing a single audio-encoding pass.
- **Dual-Game Export + Direct Import:**
  - **Quaver:** `.qp` mapset package + `.qua` chart + **1-Click Import to Quaver** (auto-detects Steam library folders, queues in `Data\Downloads`, and sends live IPC if Quaver is open).
  - **osu!mania 4K:** Spec-compliant v14 `.osz` mapset package + `.osu` chart + **1-Click Import to osu!lazer / osu!stable**.
- **Built-In 4K Piano-Roll Previewer:** Scrub and play audio synced with the generated 4K lanes (and switch seamlessly across all 4 tiers of a mapset).
- **Multi-Hardware Support:**
  - **NVIDIA GPUs (RTX / GTX):** CUDA `bf16`/`fp16` + sliding-window **CUDA Graph** fast path (~7s per song).
  - **AMD GPUs (Windows):** DirectML (`torch-directml`) / ROCm acceleration with automatic STFT CPU offload.
  - **CPU Fallback:** Multi-threaded CPU execution with fast Best-of-2 candidate selection.

---

## 1. End-to-End Pipeline

![End-to-End Pipeline](docs/01_end_to_end_pipeline.png)

1. **Beat Tracking & Integer-Snap Grid (`generate.py`):** `Beat This!` detects beats and downbeats. A linear regression grid fitter removes 50 fps jitter and locks steady-tempo songs within `±0.005 BPM` (`<7 ms` drift over 3 minutes), or emits clean piecewise-constant segments on genuine tempo changes. Every beat is subdivided into **24 exact slots** (losslessly covering 1/4, 1/6, 1/8, 1/12, 1/16, and 1/24 rhythms).
2. **Dual Audio Representation (`tools/audio_features.py`):**
   - **Frozen `muscriptor-small` (`768` dims @ 100 Hz):** Captures melody, harmony, vocals, and musical phrasing over overlapping 5.0s windows (2.5s stride).
   - **48 kHz Multi-Band Onsets (`16` dims @ 100 Hz):** 8 log-frequency band energies (30 Hz–20 kHz) + 8 positive spectral-flux transient detectors.
   - **Macro Structure (`+6` dims):** Rolling 1-beat / 4-beat / 16-beat energy and local contrast (`790` dims total), interpolated onto the 24-slot beat grid **once per song**.
3. **Autoregressive 4K Event Decoding (`model/quaver_ar.py`):** Emits alternating `(TIME_Δ, 4K_ACTION)` tokens with exact 4-lane hold-state grammar masking, Audio-CFG (`w=1.5`), and a replayable sliding-window ring-KV CUDA Graph (`2.7 ms/step`).
4. **Composite Candidate Ranking & Export (`tools/qua_export.py`, `tools/osu_export.py`):** Rolls out 4 parallel candidates (`[-1, 0, +1, +2.5★]`) in a single shared-encoder pass and picks the chart minimizing difficulty error while maximizing Q1–Q4 pattern diversity, song coverage, and positive onset-flux energy correlation.

---

## 2. `QuaverAR v8` Model Architecture (`70.07M` Params)

![QuaverAR v8 Paper Architecture Specification](docs/quaver_ar_v8_architecture_paper.png)

<details>
<summary>High-Level Visual Summary</summary>

![QuaverAR v8 Architecture](docs/02_quaver_ar_v8_architecture.png)

</details>

Earlier autoregressive models (`v7.1`) started songs strongly in Q1 but frequently degraded in Q2–Q4 — locking into repeating patterns (e.g. `1-2-3-4` or `12-34`), drifting off-beat on longer tracks, or dropping notes mid-song. **`QuaverAR v8`** solves all three structurally:

| Component | Design Choice | Why It Matters |
|---|---|---|
| **Difficulty-Only `ARCondNet`** | `diff_only=True` (64-dim sinusoidal + 3 monotonic features = 67-dim → `c_in, c_mid, c_out, c_mod`) | Eliminates noisy quality/style/era dials from model weights; clean single-dial difficulty control. |
| **Pure-Audio Encoder (`6L`)** | 2× ConvNeXt1D fine stem (`h_fine`) + `P=6` downsample + 6 bidirectional Transformer blocks | Runs **once per song** regardless of Audio-CFG or Best-of-4 batch size; full-song musical awareness. |
| **Sliding-Window Self-Attention** | `self_window=128` tokens (last 64 events) + $O(W)$ circular ring-KV cache (`~12 MB`) | Prevents long-range self-attention loop lock-in & eliminates positional extrapolation drift on 5+ min tracks. |
| **Every-Layer Local Cross-Attention** | `cross_every=1`, `cross_window=96` patches (±24 beats) + Audio-Time Cross-RoPE | Grounds every single decoder layer tightly to local beats, builds, and drops. |
| **5-Point Future Audio Lookahead** | `h_fine` at `s + {0, 6, 12, 24, 48}` slots (up to +2 beats ahead) | Lets the mapper anticipate drops, phrasing transitions, and LN releases like a human charter. |
| **Shared-Encoder Audio-CFG** | Learned `null_audio_emb` + per-layer `null_cross_out` (`audio_drop_prob=0.12`), inference `w=1.5` | `L_uncond + 1.5 * (L_audio - L_uncond)` cancels blind pattern-continuation loops while keeping target difficulty exact. |
| **Exposure-Bias Immunity** | `action_corrupt_prob=0.12` + `dec_tok_drop_max=0.25` during training | Teaches the decoder to recover smoothly from imperfect prefixes instead of collapsing into loops. |
| **Deep Gradient Highways** | U-Net residual skips (`L0..4 → L5..9`) + Layer-0 Value Residuals + Per-Layer Shared AdaLN/FiLM | Maximizes representational capacity per parameter at `70.07M`. |

---

## 3. Training Methodology & Benchmarks

![Training Methodology and Benchmarks](docs/03_training_and_benchmarks.png)

### Systems & Training Recipe (Single 8 GB RTX 3070, NVMe-Only)
- **Strict Zero-Leakage Validation:** Deep fuzzy metadata + audio-fingerprint audit purged 11 overlapping/duplicate songs (34 charts) from validation (`181` strictly unseen held-out Quaver validation charts).
- **1D Packed FlexAttention + Song-Grouped Shared Encoding (`model/ar_dataset.py`):** Multiple charts of the same song share one encoder pass inside static-shape 1D packs (`4,608` enc / `10,752` dec tokens, zero padding waste).
- **Optimizer & Kernels (`train_ar.py`, `model/fast_muon.py`):** Fast Muon for 2D hidden weights + AdamW for embeddings/norms, Fused Triton pre-head FiLM+CrossEntropy loss, and `torch.compile` → **`39.4k tok/s`**, **`100%` GPU utilization**, **`6.3 GB` VRAM** (zero WDDM paging).
- **Stage 1 Pretrain (`20,000` steps, ~200M event tokens):** Monotonic `val_loss` improvement across 10/10 evaluations (`0.6913 → 0.5770`, `t_acc=92.1%`, `a_acc=66.3%`).
- **Stage 2 Diverse Top-Craft SFT (`1,000` steps):** Fine-tuned on `3,538` high-craft charts filtered with `--filter-sft-repetitive` to remove loop-heavy charts.

### Apples-to-Apples Results (8 Clean Unseen Val Charts, `0.37★–29.86★`, up to 851 Beats)

| Metric | Human GT | `v7.1-51M` (Old) | **`v8-70M` (`champion.pt`)** |
|---|---:|---:|---:|
| **Difficulty MAE** | `0.00★` | `2.39★` | **`0.39★` (6.1× better)** |
| **Q4 End-of-Song Diversity (`u4`)** | `0.66` | `0.47` | **`0.67` (matches Human GT)** |
| **Worst-Song Q4 Floor (`min u4`)** | `0.44` | `0.26` | **`0.51` (zero collapses)** |
| **Worst-Quarter Loop Share (`p4`)** | `0.06` | `0.07` | **`0.05`** |
| **Audio Onset Energy Sync (`ecorr`)** | `+0.60` | `+0.55` | **`+0.62`** |
| **Hand Balance Bias** | — | `0.53%` | **`0.29%`** |
| **Inference Time (Best-of-4 / Song)** | — | `28.9s` | **`7.3s` (CUDA Graph)** |

---

## Repository Layout

```
├── studio/                   # Standalone self-contained Map Generation Suite
│   ├── install.ps1           # One-command Windows installer (NVIDIA / AMD / CPU)
│   ├── uninstall.ps1         # One-click zero-trace uninstaller
│   ├── QuaverAR-Studio.ps1   # Clean dark native PowerShell WPF launcher GUI
│   ├── backend.py            # Lightweight inference server + HF auto-downloader
│   ├── ui.html               # Minimal drag-and-drop single-map & 4-diff mapset UI
│   └── requirements.txt      # Minimal inference-only dependencies
├── model/                    # QuaverAR v8 architecture, packed dataset, tokenizer, Muon
├── tools/                    # Quaver (.qua/.qp) & osu!mania (.osu/.osz) exporters, game auto-import, audio features
├── docs/                     # High-resolution architecture & training methodology graphics
├── generate.py               # CLI & library inference engine (single map + 4-diff mapset)
├── train_ar.py               # 2-stage packed FlexAttention Pretrain + SFT trainer
├── dashboard.py              # Full training + validation testing web dashboard
└── dashboard_ui.html         # Training dashboard frontend
```
