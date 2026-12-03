# Quaver 4K Map Generator — Architecture & Training Plan

> **Goal:** Generate fun, crisp, difficulty-accurate **4K Quaver** (`.qua`) charts directly from raw song audio + target difficulty (plus optional style/LN controls), designed to be **modern, simple, elegant, and trainable on a single 8 GB VRAM GPU**.

---

## 1. High-Level Design Summary

* **Scope (v1):** **4K only (`Mode: Key4`), Ranked only** (extensible later to Unranked/CFG quality conditioning, osu!mania 4K co-training, and optional 7K).
* **Timing:** External beat tracking (**`Beat This!`** at inference; ground-truth `.qua` `TimingPoints` at training) $\rightarrow$ **24 slots per beat** ($\text{LCM}(1,2,3,4,6,8,12) = 24$, covering 99.5% of Quaver snap colors with zero rounding error).
* **Frozen Audio Encoder:** **`muscriptor-small`** (Kyutai/Mirelo, ~103M, **100 Hz / 10 ms** multi-instrument AMT encoder) + **44.1 kHz 16-dim multi-band onset/spectral-flux features** (0 trainable params). Pre-extracted and cached offline per song.
* **Core Generator:** **~47M Patched Full-Song Hourglass DiT (Option 4)** — packs 6 micro-slots (`1/4` beat) into 1 token with overlapping local ConvNeXt layers + a full-resolution **skip connection**, runs a 12-layer full-song DiT over `4 tokens/beat` (`~1,200–2,048` tokens for an entire song!), then unpacks back to exact `24 slots/beat` logits.
* **Generative Objective:** **MDLM** (Masked Discrete Diffusion Language Modeling) during training + **ReMDM** (Remasking Discrete Diffusion) sampler at inference with Classifier-Free Guidance (CFG).
* **Optimizer:** Hybrid **Muon** (2D hidden weights, ~90% of params) + **AdamW** (embeddings, head, AdaLN, 1D params, ~10% of params).
* **Difficulty Control:** Single global `global_diff` target (since the DiT sees the whole song at once and naturally paces verses/drops) + fast `<1s` closed-loop verification & proportional nudge using **`Quaver.API`**.

---

## 2. Data Representation

### 2.1 Beat Grid & Sequence Length
* Every beat interval $[t_b, t_{b+1})$ is subdivided linearly into **24 micro-slots** (`S = 24`).
* **Training length cap:** `B_max = 512` beats $\Rightarrow$ `L_max = 12,288` fine slots $\Rightarrow$ `N_max = 2,048` DiT tokens (`stride = 6`).
  * Covers ~95%+ of Quaver songs (~2.8–3.5+ minutes) in a single full-song pass.
  * For rare marathon songs $>512$ beats: crop during training; run simple 2-chunk overlap outpainting at inference.

### 2.2 4K Chart Vocabulary (`V = 257`)
Each of the 4 lanes at a beat slot takes one of 4 states:
* `0` = Empty
* `1` = Tap note
* `2` = Long Note head (`LN_head`)
* `3` = Long Note active body (`LN_body`; LN automatically ends when state leaves `3`)

All 4 lanes pack into a single joint chord token:
$$\text{token} = s_1 + 4 s_2 + 16 s_3 + 64 s_4 \in \{0, \dots, 255\}$$
Plus token `256 = [MASK]`.

**Deterministic LN cleanup at inference (guarantees 100% valid `.qua`):**
1. Any `3` (`LN_body`) not preceded by `2` or `3` in the same lane is promoted to `2` (`LN_head`).
2. Any isolated `2` (`LN_head`) not followed by at least one `3` becomes `1` (`tap`).

### 2.3 Audio & Musical Grid Features
* **Frozen Audio Embeddings (`D_audio = 784`):**
  * `muscriptor-small` (768-dim at 100 Hz), extracted using 5-second windows with 2.5-second stride (keeping the clean center 2.5s to eliminate edge artifacts).
  * Concatenated with 16-dim 44.1 kHz multi-band spectral flux / onset strength (8 sub-band onset strengths + 8 sub-band log-energies at 100 Hz via `torchaudio`) to keep >8 kHz percussion/hi-hat transients razor-sharp.
  * Linearly interpolated onto each beat-slot timestamp $t_i$.
* **Per-Slot Grid Context:**
  * `sub_beat_idx = i % 24` (explicit musical snap phase: `1/1`, `1/2`, `1/3`, `1/4`, `1/6`, `1/8`, `1/12`).
  * `bar_beat_idx = beat % 4` (downbeat vs. upbeat phase from `TimingPoints` or `Beat This!`).
  * `log_local_bpm_i = log(60 / (t_{b+1} - t_b))` (handles mid-song BPM changes natively).

---

## 3. Model Architecture (~47.4M Trainable Parameters)

```text
[Fine Grid: L = 24*B slots] ────────────────── h_skip [B, L, 256] ──────────────────┐
   (Audio 784 + Masked Chart + SubBeat + BarBeat + logBPM)                          │
        │                                                                           │
   Fine Stem ──► [B, L, 256]                                                        │
        │                                                                           │
   Packer: 2× ConvNeXt1D (d=256, k=7, AdaLN) ──► save h_skip                        │
        │  ──► Conv1d(256 → 512, k=8, stride=6, pad=1)                              │
        ▼                                                                           │
[Packed Tokens: N = 4*B tokens]                                                     │
        │                                                                           │
   12× Global DiT Blocks (d=512, 8 heads, RoPE, QK-Norm, SwiGLU 1536,               │
                          Flash SDPA, Shared AdaLN-Single + per-layer offsets)      │
        │                                                                           │
   Unpacker: Linear(512 → 6*256) + reshape ──► [B, L, 256]                          │
        │  ──► Concat with h_skip ◄─────────────────────────────────────────────────┘
        │  ──► Linear(512 → 256) ──► 2× ConvNeXt1D (d=256, k=7, AdaLN)
        │  ──► RMSNorm ──► Linear(256 → 257)
        ▼
[Logits: B × L × 257]
```

### Module Specifications & Parameter Budget

| Module | Dimensions / Config | Purpose | Params |
| :--- | :--- | :--- | :---: |
| **CondNet + Shared AdaLN** | Input scalars $\rightarrow$ SiLU MLP (`512`) $\rightarrow$ shared `Linear(512 → 6×512)` | Injects diffusion step `t`, `global_diff`, `ln_ratio`, optional computed `style_vec` (chord/jack/MinaCalc), `era`, optional `mapper_id`. PixArt-style Shared AdaLN saves ~17M AdamW params. | ~2.4M |
| **Fine Stem** | `Linear(784→256)`, `Emb(257,256)`, `Emb(24,256)`, `Emb(4,256)`, `Linear(1→256)`, `RMSNorm` | Fuses audio, current masked chart, snap phase, downbeat phase, and local BPM per slot. | ~0.4M |
| **Packer (Zip)** | 2× ConvNeXt1D (`d=256`, depthwise `k=7`, `2×` MLP, AdaLN) + `Conv1d(256→512, k=8, s=6, p=1)` | Local cross-boundary mixing (critical for triplets crossing 6-slot boundaries) + 6× sequence compression. | ~1.6M |
| **Global DiT Backbone** | 12 layers, `d=512`, `heads=8` (`head_dim=64`), SwiGLU `d_ff=1536`, 1D RoPE, QK-Norm, Flash SDPA, per-layer AdaLN offsets (`6×512`) | Full-song bidirectional attention (`N ≈ 800–2,048` tokens): paces global difficulty, builds drops, and repeats motifs across choruses. | ~41.0M |
| **Unpacker (Unzip) + Head** | `Linear(512→1536)` + reshape, skip fusion `Linear(512→256)`, 2× ConvNeXt1D (`d=256, k=7`, AdaLN), `RMSNorm`, `Linear(256→257)` | Linear unpatch avoids ConvTranspose checkerboard artifacts; skip connection + local ConvNeXt restore crisp 1/24-beat timing and finger ergonomics. | ~2.0M |
| **Total** | **~43.0M Muon + ~4.4M AdamW** | | **~47.4M** |

---

## 4. Training Plan

### 4.1 Loss & Masking (MDLM)
1. **Stratified time sampling:** Sample continuous mask ratio $t \sim \text{Uniform}(0.02, 1.0)$ stratified across each batch.
2. **Absorbing forward process:** Independently mask each valid slot with probability $t$ (replace with token `256`).
3. **Independent Conditioning Dropout:**
   * Drop **all** conditioning (except `t`) **10%** of the time (for Classifier-Free Guidance).
   * Independently drop `style_vec` (**30%**) and `mapper_id` (**50%**) so inference works cleanly when only `global_diff` is provided.
4. **Rao-Blackwellized MDLM ELBO Loss:**
   $$\mathcal{L} = \frac{1}{t \cdot L_{\text{valid}}} \sum_{i \in \text{masked}} \text{CrossEntropy}\!\left(\text{logits}_i, y_i\right)$$
   *(Dividing by total valid length $L_{\text{valid}}$ rather than $|\text{masked}|$ preserves exact calibrated note density.)*

### 4.2 Augmentations
* **Lane Mirroring (50%):** Swap `(L1↔L4, L2↔L3)` — exact symmetry, zero difficulty drift (2× data).
* **Rate Scaling (Optional / Pre-Cached):** `0.85×`, `1.0×`, `1.15×` audio speed + recomputed `Quaver.API` difficulty & BPM (3× data).
* **Full-Song / Sub-Crop Mix:**
  * **65% Full song** (up to 512 beats) for global difficulty pacing & chorus repetition.
  * **35% Random contiguous sub-crop** (64–256 beats, using the crop's exact `Quaver.API` difficulty & `ln_ratio`) to regularize against small-dataset memorization.
* **Beat-Timing Jitter:** Small Gaussian timestamp jitter ($\sigma \approx 4\text{ ms}$, clipped ±8 ms) when sampling audio features during training for robustness to `Beat This!` timing offsets.

### 4.3 Optimizer, Schedule & 8 GB VRAM Budget
* **Hybrid Optimizer:**
  * **Muon (~43.0M params):** All 2D hidden linear/conv weights in DiT blocks (`Q,K,V,O`, `gate/up/down`) and Packer/Unpacker projections. `lr = 0.02`, `momentum = 0.95`, `weight_decay = 0.01`, `ns_steps = 5`.
  * **AdamW (~4.4M params):** Embeddings, CondNet, Shared AdaLN, RMSNorms, 1D parameters/biases, and final `256→257` output head. `lr = 3e-4`, `betas = (0.9, 0.95)`, `weight_decay = 0.01`.
* **LR Schedule (WSD — Warmup-Stable-Decay):**
  * 1,000-step linear warmup $\rightarrow$ constant peak LR while validation loss improves $\rightarrow$ cosine cooldown to 10% LR over final ~15–20% of steps.
* **EMA:** Maintain EMA weights (`decay = 0.999`) for sampling.
* **Batching & Memory:**
  * **Length-bucketed dynamic batching** targeting **~8,192 DiT tokens / micro-batch** (~4 full 3-min songs or ~8 short songs, <10% padding waste).
  * **Gradient accumulation × 4** $\Rightarrow$ **~32k DiT tokens (~16–32 songs) per optimizer step**.
  * **`bf16` mixed precision** (`fp16` + `GradScaler` on older GPUs without native `bf16`), PyTorch native **Flash SDPA**, and **activation checkpointing** on the 12 DiT blocks.
* **Estimated 8 GB VRAM Usage:**
  * Weights (`bf16` + `fp32` master) + Muon/AdamW states + grads + EMA: **~620 MB**
  * Activations (~8k DiT tokens/micro-batch w/ checkpointing): **~2.2–2.8 GB**
  * PyTorch / CUDA overhead: **~1.0 GB**
  * **Total: ~3.8–4.4 GB VRAM**

---

## 5. Inference & Post-Processing Pipeline (~3–4s / Song)

1. **Beat Tracking (~1s):** Run `Beat This!` on input audio $\rightarrow$ per-beat & downbeat timestamps $\rightarrow$ 24-slot grid + `.qua` `TimingPoints`.
2. **Audio Encoding (~1–2s):** Extract frozen `muscriptor-small` (5s overlapping) + 44.1 kHz 16-dim onset flux $\rightarrow$ linearly interpolate onto beat slots.
3. **ReMDM Sampling (<0.8s):**
   * Run **24–32 ReMDM steps** with EMA weights and CFG (`w ≈ 1.8–2.2`), enabling stochastic/low-confidence **remasking** in middle/late steps to polish finger transitions and LN releases.
   * Apply a lightweight **same-step collision guard** preventing two adjacent 1/24th slots (<25 ms apart) from unmasking simultaneously in the same step.
4. **LN Cleanup & Serialization:** Apply deterministic LN validity cleanup $\rightarrow$ export `.qua`.
5. **Closed-Loop Difficulty Calibration (<0.8s):** Run `Quaver.API` on the generated `.qua` (<50 ms). If `|actual - target| > 0.5`, nudge conditioned `global_diff` proportionally (`target + (target - actual)`) and resample once.

---

## 6. Staged Development Milestones

* **Stage 0 — 1-Song Overfit Sanity Check (10 min):** Overfit the complete model on 1 Quaver ranked map until loss $\approx 0$, serialize to `.qua`, and verify exact playback in Quaver.
* **Stage 1 — Base MDLM Pretraining:** Train on full 4K Ranked dataset; track validation loss, onset alignment F1, difficulty MAE (`Quaver.API`), hand balance, LN validity, and playtest generated `.qua` maps every ~10k steps.
* **Stage 2 — ReMDM Inference Tuning:** Tune ReMDM steps, remasking rate, sampling temperature, and CFG weight `w` with zero retraining.
* **Stage 3 — Optional RL Post-Training (`MaskGRPO`):** Fine-tune with verifiable rewards (`Quaver.API` difficulty error, style match, ergonomic rules, audio onset alignment, and an optional Ranked-vs-AI discriminator).
