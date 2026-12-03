# Quaver 4K Ranked — Data Acquisition & Preprocessing Plan

> **Target Constraints:** Quaver-only **4K Ranked**, fresh download, **1× speed** (all difficulties `≤ 30.0`), songs **`≤ 4:00`**, **no SV gimmick maps**, official **`Quaver.API`** difficulty calculator, **< 50 GB total project footprint**, tailored for **RTX 3070 (8 GB, native `bf16`, PyTorch 2.10 w/ `torch.optim.Muon`, `ffmpeg 8.0`)**.

---

## 1. Live Dataset Sizing (Verified Against Quaver API v2)

Queried `https://api.quavergame.com/v2/mapset/ranked` and `/v2/mapset/search?mode=1&status=2`:
* **All Ranked Mapsets (4K + 7K):** `4,227`
* **4K Ranked Mapsets:** `3,490` (~2.26 4K ranked charts/set $\approx$ **~7,900 charts**)
* **After `length ≤ 4:00` & `difficulty ≤ 30.0`:** ~1.70 charts/set $\approx$ **~5,900 charts** across **~2,800–3,000 unique songs**
* **After SV gimmick filtering (est. ~5–10% dropped):** **~5,200–5,600 clean 4K Ranked charts** across **~2,700–2,900 unique songs**

> **Model-Sizing Note:** With ~5,400 charts at `1×` speed ($\times 2$ via lane mirroring), starting v1 with a **~25M–30M DiT** (`d=384, 12L` or `d=512, 8L`, dropout `0.1`) avoids overfitting while staying drop-in compatible with scaling back up to 47M if we later add 3× rate scaling or osu!mania 4K Ranked.

---

## 2. Storage Budget (< 50 GB Total Project Cap)

Assuming **~2,900 unique songs** (avg ~2.3 min = 138 s) and **~5,500 filtered `.qua` charts**:

| Component | Format & Compression | Estimated Size |
| :--- | :--- | :---: |
| **Compressed Audio** | `96 kbps` stereo **Opus** (`.opus` via `ffmpeg 8.0`) — transparent for 16 kHz `muscriptor-small` + 44.1 kHz onset flux; backgrounds/videos/hitsounds stripped immediately | **~4.8 GB** |
| **Cached Audio Embeddings** | Per-song **100 Hz** `muscriptor-small` (768-dim, per-song quantized **`int8`** + `fp16` scale) + 16-dim 44.1 kHz spectral flux (`fp16`), cropped to active song span (`first_note - 2s` to `last_note + 2s`) | **~29–32 GB** |
| **Raw `.qua` Charts + Metadata** | Filtered `.qua` YAML files + `catalog.sqlite` | **~0.4 GB** |
| **Processed Beat-Grid Dataset** | Pre-tokenized 24-slot chart grids (`uint8`/`int16`), timing points, train/val split indices | **~0.2 GB** |
| **Code, HF Cache, Checkpoints** | `muscriptor-small` weights (~250 MB), `Beat This!`, `Quaver.API` tool, ~4–6 training checkpoints | **~2.5 GB** |
| **TOTAL PROJECT FOOTPRINT** | *(Streaming `.qp` extraction deletes raw archives as each batch finishes)* | **~37–40 GB** |

*(Optional tighter mode: snapping embeddings directly to the 24-slot beat grid in `int8` cuts the embedding cache to ~18 GB $\Rightarrow$ **~26 GB total**, at the cost of losing continuous ±8 ms timestamp-jitter augmentation.)*

---

## 3. Project Directory Layout

```text
C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen\
├── ARCHITECTURE_AND_TRAINING_PLAN.md
├── DATA_ACQUISITION_PLAN.md
├── tools/
│   └── quaver_diff_cli/         # Tiny C# (.NET 8) CLI wrapping official Quaver.API
├── scripts/
│   ├── 01_index_api.py          # Paginate Quaver API v2 (mode=1, status=2) -> catalog.sqlite
│   ├── 02_ingest_qp.py          # Stream-ingest .qp archives -> charts_qua/ + audio_opus/
│   ├── 03_filter_and_calc.py    # Filter SV gimmicks/length/diff + run Quaver.API + style metrics
│   ├── 04_extract_audio.py      # Batched muscriptor-small (INT8) + 44.1kHz onset flux on RTX 3070
│   └── 05_build_dataset.py      # Quantize charts to 24-slot beat grids + leak-free train/val split
└── data/
    ├── catalog.sqlite           # Master table of mapsets, maps, filter reasons, style/diff labels
    ├── audio_opus/              # {mapset_id}.opus (96 kbps stereo Opus)
    ├── charts_qua/              # {mapset_id}/{map_id}.qua
    ├── embeddings/              # {mapset_id}.npz or memmap shards (100Hz int8 + fp16 onset)
    └── processed/               # Tokenized 24-slot beat grids + train/val splits
```

---

## 4. Five-Step Acquisition & Preprocessing Pipeline

### Step 1 — Index Official Metadata (`01_index_api.py`, ~1 min)
* Paginate `GET https://api.quavergame.com/v2/mapset/search?mode=1&status=2&limit=50` (~70 pages, throttled politely to ≤1 req/sec well below Quaver's 100 req/min limit).
* Store all 3,490 mapsets and ~7,900 4K ranked map records into `data/catalog.sqlite` (`mapset_id`, `map_id`, `md5`, `package_md5`, `artist`, `title`, `creator_id`, `tags`, `date_submitted`, `length`, `bpm`, `difficulty_rating`, `long_note_percentage`, `play_count`, `fail_count`).
* Pre-flag candidate mapsets that have **at least one** 4K Ranked map matching `30s ≤ length ≤ 240s` and `difficulty_rating ≤ 30.0` (avoids downloading audio for marathon-only or >30-only mapsets!).

### Step 2 — Acquire & Stream-Ingest `.qp` Archives (`02a_ingest_drive.py` + `02b_topup_quaver.py`)
* **Hybrid Acquisition (Locked In):**
  1. **Bulk Drive Ingest (`02a_ingest_drive.py`):** Download the 4-part **"All Ranked 4K"** Google Drive archive (`4 × 4.5 GB`, covering up to July 31, 2025 / mapset ID ~41,114) **one zip at a time**. Match `.qp` contents against `catalog.sqlite` via `.qua` `MapId`/`MapSetId`/`MD5`, extract candidate 4K Ranked `.qua` files, transcode audio via multi-threaded `ffmpeg` to **`96 kbps` stereo `.opus`** (`-c:a libopus -b:a 96k -vbr on`), strip images/videos/hitsounds, and **delete each 4.5 GB zip immediately after processing** so peak disk never exceeds 50 GB.
  2. **Logged-In Top-Up (`02b_topup_quaver.py`):** Diff `catalog.sqlite` for candidate 4K Ranked mapsets missing after the Drive ingest (~500–700 newer sets from Aug 2025–Nov 2026) and download them headlessly & politely via your authenticated Quaver session, streaming straight into `.opus` + `.qua`.

### Step 3 — Gimmick Filtering, Pure-Python `Quaver.API` Calc & Style Tagging (`03_filter_and_calc.py`, ~1–2 min)
* **Zero `.NET` Dependency:** Pure-Python port (`tools/quaver_diff.py`) of Quaver's official `DifficultyProcessorKeys` (~45 KB of deterministic math from `Quaver/Quaver.API`), **verified to `< 1e-4` exact numerical agreement** against the official `difficulty_rating` values in `catalog.sqlite` across all ~5,500 ranked maps! Supports both full-map difficulty and arbitrary `[start_ms, end_ms]` sub-crop difficulty.
* **Strict Quality & Gimmick Filters:**
  * `Mode == Key4`, valid `TimingPoints` (`40 ≤ BPM ≤ 400`, no NaN/zero beats), `≥ 50` hit objects.
  * `30,000 ms ≤ active_length ≤ 240,000 ms` (≤ 4 min) and `1.0 ≤ difficulty_rating ≤ 30.0`.
  * **SV Gimmick Filter:** Drop charts with `len(SliderVelocities) > 30` **OR** `svs_per_minute > 15` **OR** any SV multiplier `<= 0.25` or `>= 3.0` (removes stops, teleports, reverse SVs, and heavy visual gimmick maps while keeping normal subtle BPM-normalized charts). *Before committing the filter, print a summary report of borderline maps so thresholds can be sanity-checked.*
  * **Snap-Alignment Check:** Measure what % of notes snap cleanly within ±12 ms of the `TimingPoints` 24-slot grid; drop severely un-timed/off-grid anomalies (<95% snapped).
* **Computed 4K Style Descriptors (stored in `catalog.sqlite`):**
  * `ln_ratio`, `mean_ln_beats`, `ln_overlap_rate`
  * Chord ratios: `single_ratio`, `jump_ratio`, `hand_ratio`, `quad_ratio`
  * Pattern stats: `minijack_ratio` (same-lane <200 ms), `anchor_ratio`, `hand_balance`, `density_std`
  * Optional: `MinaCalc` 4K skillsets (`Stream, Jumpstream, Handstream, Stamina, Jackspeed, Chordjack, Tech`).

### Step 4 — Offline Frozen Audio Feature Extraction (`04_extract_audio.py`, ~1.5–2.5 hrs on RTX 3070)
* Runs **once per unique `mapset_id`** (~2,900 songs—all difficulties in a mapset share one cache file!).
* **Pipeline per song:**
  1. Decode `.opus` at 44.1 kHz mono/stereo for the 16-dim multi-band onset/spectral-flux track (100 Hz, `fp16`).
  2. Resample to 16 kHz mono and slice into **5-second windows with 2.5s stride** (keeping the clean center 2.5s).
  3. Run batched FP16 forward passes through frozen **`muscriptor-small`** (`103M`, audio-prefix hidden states only—no autoregressive decoding!) on the RTX 3070.
  4. Quantize the `[T, 768]` float embeddings per-song (or per-channel) to **`int8` + `fp16` scale**, crop to `[first_note - 2s, last_note + 2s]`, and save cleanly. Fully resumable if interrupted.

### Step 5 — Beat-Grid Tokenization & Leak-Free Splits (`05_build_dataset.py`, ~1 min)
* Convert every passing `.qua` chart into:
  * Exact beat timestamps & downbeat indices (`TimingPoints`), capped/verified against `B_max = 512` beats.
  * Tokenized `[L]` `uint8` array (`0..255` joint 4K chord/LN states) + sanity round-trip test (decode tokens back to `.qua` and verify timing error `< 2 ms` and `Quaver.API` difficulty matches within `±0.15`).
* **Leak-Free Train / Val Split (95% / 5%):**
  * Group strictly by **`mapset_id` AND normalized `(artist, title)`** so two different mappers' ranked sets of the *exact same song* never split across train and validation!
  * Stratify validation evenly across difficulty buckets (`0–10`, `10–15`, `15–20`, `20–25`, `25–30`) and LN ratio buckets.
