<p align="center">
  <img src="assets/cadence_icon_rounded.png" alt="Cadence Logo" width="82"/>
</p>

<h1 align="center">Cadence</h1>

<p align="center">
  <a href="https://huggingface.co/JackertheHacker/Cadence"><img src="https://img.shields.io/badge/HuggingFace-JackertheHacker%2FCadence-FFD21E?logo=huggingface&logoColor=000" alt="HuggingFace Model"/></a>
  <a href="https://github.com/JackB-4/Cadence"><img src="https://img.shields.io/badge/Windows-Native%20App-0078D6?logo=windows" alt="Platform"/></a>
  <a href="https://github.com/JackB-4/Cadence"><img src="https://img.shields.io/badge/4K-Quaver%20%26%20osu!mania-F28FB1" alt="Games"/></a>
</p>

**Turn any song into a playable 4K rhythm game beatmap — locally on your PC.**

Drop an audio file (or an existing `.qp` / `.osz`), pick a star difficulty or generate a full 4-difficulty mapset, and import it straight into **Quaver** or **osu!mania** in seconds.

<p align="center">
  <img src="docs/cadence_ui.png" alt="Cadence Native Dark-Mode Desktop App" width="840"/>
</p>

---

## Features

- **Native Dark-Mode Desktop App** — Lightweight Windows app with zero web browser and zero background terminal windows.
- **Single Map or Full 4-Diff Mapset** — Generate one target difficulty (`1★–30★`) or a complete `Easy / Normal / Hard / Insane` set in one click.
- **Quaver & osu!mania 4K Ready** — Exports standard `.qp` and `.osz` packages with synced audio, or imports directly into installed **Quaver**, **osu!lazer**, and **osu!stable**.
- **Fast & Local** — Auto-detects **NVIDIA CUDA**, **AMD GPU (DirectML)**, or **CPU**. Generates a full song in **~7 seconds** on an RTX 3070.
- **100% Self-Contained** — Everything lives inside `%LOCALAPPDATA%\Cadence` (isolated environment + portable tools + cached model) and removes with zero trace.

---

## Install (Windows)

Open **PowerShell** and run:

```powershell
irm https://raw.githubusercontent.com/JackB-4/Cadence/main/studio/install.ps1 | iex
```

That sets up an isolated Python environment (using `uv` for fast parallel installs), installs PyTorch for your GPU/CPU, downloads the **Cadence (70M)** weights from [HuggingFace](https://huggingface.co/JackertheHacker/Cadence), creates Desktop & Start Menu shortcuts, and launches Cadence.

> **First-time audio setup:** Cadence uses HuggingFace’s free [Muscriptor](https://huggingface.co/MuScriptor/muscriptor-small) audio encoder. If you’re already logged into HuggingFace on your PC it works automatically; otherwise Cadence guides you through a 20-second in-app click-and-paste setup (no terminal commands needed).

### Uninstall

Click **Uninstall** in the bottom-right corner of the app, or run:

```powershell
& "$env:LOCALAPPDATA\Cadence\uninstall.ps1"
```

---

## Command-Line Usage (Optional)

If you clone the repo directly and want to generate maps from Python:

```bash
# Single 4K chart
python generate.py --audio "path/to/song.mp3" --diff 15.0 --format both

# Full 4-difficulty mapset (Easy / Normal / Hard / Insane)
python generate.py --audio "path/to/song.mp3" --mapset --format both
```

---

## How Cadence Works, Architecture & Training

Cadence is a **70M-parameter encoder–decoder Transformer** trained specifically for 4-key rhythm game charting.

### Step-by-Step Pipeline

1. **Find the Beat Grid** — A beat tracker (*Beat This!*) detects every beat, bar, and tempo change in the song and divides each beat into **24 musical subdivisions** (covering 1/4, 1/6, 1/8, 1/12, and 1/24 snaps cleanly).
2. **Understand the Music Once** — Cadence combines pretrained music embeddings (*Muscriptor*) with 8-band loudness and onset-flux features, then runs a **6-layer bidirectional audio encoder** over the whole track so it understands verses, builds, and drops. This runs once per song and is reused across all generated difficulties.
3. **Write Notes Step-by-Step** — A **10-layer autoregressive decoder** walks forward through the song, predicting alternating `[Time Jump, 4K Note/Hold Action]` events conditioned on the target star rating.
4. **Pick the Best Chart** — Cadence generates a small batch of candidates in parallel and selects the chart that best matches the target difficulty and audio energy.

### Model Architecture

<p align="center">
  <img src="docs/cadence_architecture_paper.png" alt="Cadence 70M Architecture Overview" width="920"/>
</p>

### Key Design Decisions

- **Beat-Aligned Grid Instead of Raw Milliseconds** — Placing notes on a 24-slot-per-beat grid guarantees clean snapping to real musical subdivisions and makes BPM changes effortless.
- **Sliding-Window Self-Attention (128 Tokens)** — Looking only at the last 128 chart events keeps hand flow natural while preventing the repetitive loops that happen when long-context Transformers over-attend to earlier bars. It also gives constant `O(1)` memory per step.
- **Local Audio Cross-Attention (±24 Beats) + Fine Lookahead** — Each decoder layer reads nearby audio around the current beat, while a 5-point fine audio lookahead previews upcoming drum hits up to 2 beats ahead — just like a human mapper preparing a transition.
- **Audio Classifier-Free Guidance (Audio-CFG, 1.5×)** — During training, audio is randomly dropped 12% of the time. At inference, boosting the difference between audio-conditioned and unconditional predictions makes note placement snap tighter to the music.
- **Difficulty-Only Conditioning** — You only give Cadence a single star number (`1★–30★`). Instead of forcing manual style sliders, musical patterns and hold-note phrasing emerge naturally from the song itself.
- **Built-In 4K Grammar Mask** — A lightweight state mask enforces legal hold-note transitions at every decoding step, making impossible overlaps or broken long notes mathematically impossible.

### Training Overview

Cadence was trained in **two simple stages** on 4K Quaver beatmaps (with random lane mirroring / permutation augmentation for balanced left- and right-hand patterns):

1. **Stage 1 — Broad Pretraining (~14,000 charts):** Learns general rhythm alignment, note density scaling across `1★–30★`, and full-song structure on full-length songs.
2. **Stage 2 — Quality Fine-Tuning (Ranked charts only):** Fine-tuned on high-quality ranked 4K maps with a gentle learning rate and EMA weight averaging to sharpen musical phrasing, hand balance, and playability.

### Headline Results (Held-Out Unseen Songs)

| Metric | Cadence (70M) | Human Reference |
| :--- | :---: | :---: |
| **Audio Onset F1 (±30 ms)** | **80.1% – 89.7%** | — |
| **Difficulty Accuracy (MAE, `1★–30★`)** | **0.39★** | — |
| **Late-Song Pattern Variety (Q4 Diversity)** | **0.67** | 0.66 |
| **Audio Energy Sync (Density–Loudness)** | **+0.62** | +0.60 |
| **Left / Right Hand Bias** | **0.29%** | ~0% |
| **Full-Song Speed (RTX 3070)** | **~7.3s** | — |

Full model weights and cross-model benchmarks are hosted on HuggingFace: **[JackertheHacker/Cadence](https://huggingface.co/JackertheHacker/Cadence)**.

---

## License

MIT License.
