"""Fast PyTorch Dataset, LRU audio cache, mirror/crop/jitter augmentations,
and length-bucketed token-budget BatchSampler for 4K Quaver Hourglass DiT.
"""
from __future__ import annotations

import math
import random
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))

from tools.qua_export import beat_times_s_to_slot_times_ms, decode_tokens_to_hit_objects
from tools.quaver_diff import QuaMap, calculate_difficulty

DATA_DIR = PROJECT_ROOT / "data"
EMBED_DIR = DATA_DIR / "embeddings"
CHARTS_PT = DATA_DIR / "processed" / "charts_4k.pt"
SLOTS_PER_BEAT = 24
PATCH_SIZE = 6
MASK_TOKEN = 256


def _build_mirror_lut() -> torch.Tensor:
    """257-entry lookup table swapping lanes (L1<->L4, L2<->L3)."""
    lut = torch.arange(257, dtype=torch.long)
    for tok in range(256):
        s0 = (tok >> 0) & 0x3
        s1 = (tok >> 2) & 0x3
        s2 = (tok >> 4) & 0x3
        s3 = (tok >> 6) & 0x3
        mirrored = s3 | (s2 << 2) | (s1 << 4) | (s0 << 6)
        lut[tok] = mirrored
    lut[MASK_TOKEN] = MASK_TOKEN
    return lut


MIRROR_LUT = _build_mirror_lut()


def style_dict_to_tensor(style: dict[str, Any]) -> torch.Tensor:
    """Convert computed style dict into normalized 8-float tensor."""
    return torch.tensor(
        [
            min(2.0, float(style.get("mean_ln_beats", 0.0)) / 4.0),
            float(style.get("ln_overlap_rate", 0.0)),
            float(style.get("single_ratio", 0.5)),
            float(style.get("jump_ratio", 0.3)),
            float(style.get("hand_ratio", 0.1)),
            float(style.get("quad_ratio", 0.05)),
            float(style.get("minijack_ratio", 0.1)),
            min(2.0, float(style.get("density_std", 2.0)) / 10.0),
        ],
        dtype=torch.float32,
    )


def compute_crop_cond(
    tokens_u8: np.ndarray,
    beat_times_s: np.ndarray,
    beat_bpms: np.ndarray,
) -> tuple[float, float, torch.Tensor] | None:
    """Fast exact Quaver.API difficulty + ln_ratio + style_vec for a cropped beat slice."""
    slot_ms = beat_times_s_to_slot_times_ms(beat_times_s, SLOTS_PER_BEAT)
    objs = decode_tokens_to_hit_objects(tokens_u8, slot_ms, cleanup_ln_splits=False)
    if len(objs) < 12:
        return None
    # Shift start times relative to crop start so Map.Length reflects crop span
    t0 = float(beat_times_s[0]) * 1000.0
    shifted = [
        type(h)(
            start_time=max(0, int(round(h.start_time - t0))),
            lane=h.lane,
            end_time=max(0, int(round(h.end_time - t0))) if h.end_time > h.start_time else 0,
        )
        for h in objs
    ]
    diff = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=shifted), rate=1.0)
    if diff <= 0.05 or diff > 35.0:
        return None

    n = len(objs)
    lns = [h for h in objs if h.end_time > h.start_time]
    ln_ratio = len(lns) / n
    ref_bpm = float(beat_bpms.mean()) if len(beat_bpms) > 0 else 140.0
    mean_ln_beats = (
        sum((h.end_time - h.start_time) * ref_bpm / 60000.0 for h in lns) / len(lns)
        if lns
        else 0.0
    )

    chords: list[tuple[int, int]] = []
    for h in objs:
        if chords and abs(h.start_time - chords[-1][0]) <= 8:
            chords[-1] = (chords[-1][0], min(4, chords[-1][1] + 1))
        else:
            chords.append((h.start_time, 1))
    nc = max(1, len(chords))
    single_r = sum(1 for _, c in chords if c == 1) / nc
    jump_r = sum(1 for _, c in chords if c == 2) / nc
    hand_r = sum(1 for _, c in chords if c == 3) / nc
    quad_r = sum(1 for _, c in chords if c == 4) / nc

    last_t: dict[int, int] = {}
    mj = 0
    for h in objs:
        p = last_t.get(h.lane)
        if p is not None and 10 <= (h.start_time - p) <= 200:
            mj += 1
        last_t[h.lane] = h.start_time

    active_lns: list[tuple[int, int]] = []
    ov = 0
    for h in objs:
        active_lns = [(et, ln) for (et, ln) in active_lns if et > h.start_time + 20]
        if any(ln != h.lane for _, ln in active_lns):
            ov += 1
        if h.end_time > h.start_time + 20:
            active_lns.append((h.end_time, h.lane))

    dur_s = max(1.0, float(beat_times_s[-1] - beat_times_s[0]))
    n_secs = max(1, int(math.ceil(dur_s)))
    sc = [0] * n_secs
    for h in shifted:
        sc[min(n_secs - 1, h.start_time // 1000)] += 1
    m_nps = sum(sc) / n_secs
    d_std = math.sqrt(sum((x - m_nps) ** 2 for x in sc) / n_secs)

    style_t = style_dict_to_tensor(
        {
            "mean_ln_beats": mean_ln_beats,
            "ln_overlap_rate": ov / n,
            "single_ratio": single_r,
            "jump_ratio": jump_r,
            "hand_ratio": hand_r,
            "quad_ratio": quad_r,
            "minijack_ratio": mj / n,
            "density_std": d_std,
        }
    )
    return float(min(30.0, diff)), float(ln_ratio), style_t


class QuaverChartDataset(Dataset):
    """Loads beat-grid charts + interpolates cached 100 Hz INT8 muscriptor-small + 48kHz onsets."""

    def __init__(
        self,
        charts_blob: dict[str, Any],
        map_ids: list[int],
        *,
        is_train: bool = True,
        max_beats: int = 512,
        crop_prob: float = 0.35,
        mirror_prob: float = 0.50,
        jitter_std_ms: float = 4.0,
        jitter_clip_ms: float = 8.0,
        lru_cache_size: int = 64,
    ):
        self.map_ids = list(map_ids)
        # Keep only the charts belonging to this split so spawned workers (especially val_ds) don't duplicate unused charts!
        all_charts = charts_blob["charts"]
        self.charts = {mid: all_charts[mid] for mid in self.map_ids}
        self.is_train = is_train
        self.max_beats = max_beats
        self.crop_prob = crop_prob if is_train else 0.0
        self.mirror_prob = mirror_prob if is_train else 0.0
        self.jitter_std_ms = jitter_std_ms if is_train else 0.0
        self.jitter_clip_ms = jitter_clip_ms
        self.lru_cache_size = lru_cache_size
        self._audio_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

        # Precompute nominal & raw beat lengths per index (for crop-aware length-bucketed batching)
        self.raw_lengths_beats = [self.charts[mid]["num_beats"] for mid in self.map_ids]
        self.lengths_beats = [min(max_beats, b) for b in self.raw_lengths_beats]

    def __len__(self) -> int:
        return len(self.map_ids)

    def _load_audio_cache(self, audio_key: str, embed_path: str | Path | None = None) -> dict[str, Any]:
        cached = self._audio_cache.get(audio_key)
        if cached is not None:
            self._audio_cache.move_to_end(audio_key)
            return cached
        pt_path = Path(embed_path) if embed_path else (EMBED_DIR / f"{audio_key}.pt")
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        self._audio_cache[audio_key] = d
        if len(self._audio_cache) > self.lru_cache_size:
            self._audio_cache.popitem(last=False)
        return d

    def _interpolate_audio(
        self,
        audio_data: dict[str, Any],
        beat_times_s: torch.Tensor,
        jitter_s: float,
    ) -> torch.Tensor:
        """Linearly interpolate 100 Hz (INT8 muscriptor + FP16 onset) onto 24 slots/beat -> fp16 [L, 784]."""
        starts = beat_times_s[:-1, None]
        ends = beat_times_s[1:, None]
        fracs = torch.arange(SLOTS_PER_BEAT, dtype=torch.float32)[None, :] / SLOTS_PER_BEAT
        slot_times_s = (starts + fracs * (ends - starts)).reshape(-1)  # [L]

        start_frame = int(audio_data["start_frame"])
        emb_i8: torch.Tensor = audio_data["emb_i8"]        # int8 [T, 768]
        emb_scale: torch.Tensor = audio_data["emb_scale"]  # fp16 [768]
        onset: torch.Tensor = audio_data["onset_fp16"]     # fp16 [T, 16]
        T = emb_i8.shape[0]

        f = (slot_times_s + jitter_s) * 100.0 - float(start_frame)
        in_bounds = (f >= -0.5) & (f <= float(T) - 0.5)
        f_c = f.clamp(0.0, max(0.0, float(T - 1) - 1e-4))
        f0 = f_c.long()
        f1 = (f0 + 1).clamp(max=T - 1)
        w = (f_c - f0.float()).to(torch.float16).unsqueeze(-1)  # [L, 1]

        e0 = emb_i8[f0].to(torch.float16) * emb_scale
        e1 = emb_i8[f1].to(torch.float16) * emb_scale
        emb = e0 + w * (e1 - e0)

        o0 = onset[f0]
        o1 = onset[f1]
        ons = o0 + w * (o1 - o0)

        out = torch.cat([emb, ons], dim=-1)  # [L, 784] fp16
        if not in_bounds.all():
            out[~in_bounds] = 0.0
        return out

    def __getitem__(self, item: int | tuple[int, int]) -> dict[str, Any]:
        if isinstance(item, tuple):
            idx, planned_crop_beats = item
        else:
            idx, planned_crop_beats = item, None

        mid = self.map_ids[idx]
        c = self.charts[mid]

        total_beats = c["num_beats"]
        beat_times_s: torch.Tensor = c["beat_times_s"]  # [B+1]
        beat_bar_pos: torch.Tensor = c["beat_bar_pos"]  # [B]
        beat_bpms: torch.Tensor = c["beat_bpms"]        # [B]
        tokens_u8: torch.Tensor = c["tokens"]           # [B*24] uint8

        diff = float(c["diff"])
        ln_ratio = float(c["style"].get("ln_ratio", 0.0))
        style_t = style_dict_to_tensor(c["style"])

        # Decide full song vs. sub-crop (or mandatory cap at max_beats)
        b0, b1 = 0, total_beats
        cropped = False
        if planned_crop_beats is not None and planned_crop_beats > 0 and total_beats > planned_crop_beats:
            # Sampler pre-planned this crop length so it batches tightly with same-length items!
            crop_len = min(planned_crop_beats, total_beats)
            max_start = max(0, total_beats - crop_len)
            for _ in range(4):
                cand_b0 = (random.randint(0, max_start) // 4) * 4
                cand_b1 = min(total_beats, cand_b0 + crop_len)
                sub_toks = tokens_u8[cand_b0 * SLOTS_PER_BEAT : cand_b1 * SLOTS_PER_BEAT].numpy()
                res = compute_crop_cond(
                    sub_toks,
                    beat_times_s[cand_b0 : cand_b1 + 1].numpy(),
                    beat_bpms[cand_b0:cand_b1].numpy(),
                )
                if res is not None:
                    b0, b1 = cand_b0, cand_b1
                    diff, ln_ratio, style_t = res
                    cropped = True
                    break
            if not cropped:
                # Fallback: keep exact planned length from center of song so batch max_L stays tight
                b0 = (max_start // 8) * 4
                b1 = min(total_beats, b0 + crop_len)
                cropped = True
        elif total_beats > self.max_beats:
            if self.is_train:
                b0 = random.randint(0, total_beats - self.max_beats)
            else:
                b0 = 0
            b1 = b0 + self.max_beats
            cropped = True
        elif planned_crop_beats is None and self.crop_prob > 0.0 and total_beats > 96 and random.random() < self.crop_prob:
            crop_len = random.randint(64, min(256, total_beats - 16))
            # Align crop start to bar boundary (multiple of 4 beats) when possible
            max_start = max(0, total_beats - crop_len)
            cand_b0 = (random.randint(0, max_start) // 4) * 4
            cand_b1 = min(total_beats, cand_b0 + crop_len)
            sub_toks = tokens_u8[cand_b0 * SLOTS_PER_BEAT : cand_b1 * SLOTS_PER_BEAT].numpy()
            res = compute_crop_cond(
                sub_toks,
                beat_times_s[cand_b0 : cand_b1 + 1].numpy(),
                beat_bpms[cand_b0:cand_b1].numpy(),
            )
            if res is not None:
                b0, b1 = cand_b0, cand_b1
                diff, ln_ratio, style_t = res
                cropped = True

        # Recompute exact crop difficulty when song was > max_beats (and not already computed above)
        if cropped and total_beats > self.max_beats and (planned_crop_beats is None or planned_crop_beats == 0):
            sub_toks = tokens_u8[b0 * SLOTS_PER_BEAT : b1 * SLOTS_PER_BEAT].numpy()
            res = compute_crop_cond(
                sub_toks,
                beat_times_s[b0 : b1 + 1].numpy(),
                beat_bpms[b0:b1].numpy(),
            )
            if res is not None:
                diff, ln_ratio, style_t = res

        bt_slice = beat_times_s[b0 : b1 + 1]
        bar_slice = beat_bar_pos[b0:b1]
        bpm_slice = beat_bpms[b0:b1]
        tok_slice = tokens_u8[b0 * SLOTS_PER_BEAT : b1 * SLOTS_PER_BEAT].long()

        # Lane mirroring (50% in train)
        if self.mirror_prob > 0.0 and random.random() < self.mirror_prob:
            tok_slice = MIRROR_LUT[tok_slice]

        # Beat-timing jitter (±8 ms in train)
        jitter_s = 0.0
        if self.jitter_std_ms > 0.0:
            j_ms = max(-self.jitter_clip_ms, min(self.jitter_clip_ms, random.gauss(0.0, self.jitter_std_ms)))
            jitter_s = j_ms / 1000.0

        audio_data = self._load_audio_cache(c["audio_key"], c.get("embed_path"))
        audio_fp16 = self._interpolate_audio(audio_data, bt_slice, jitter_s)  # [L, 784]

        B_beats = b1 - b0
        L = B_beats * SLOTS_PER_BEAT
        sub_beat = torch.arange(SLOTS_PER_BEAT, dtype=torch.long).repeat(B_beats)
        bar_beat = bar_slice.long().repeat_interleave(SLOTS_PER_BEAT)
        log_bpm = torch.log(bpm_slice.clamp(40.0, 400.0) / 140.0).repeat_interleave(SLOTS_PER_BEAT)

        year_norm = (float(c["year"]) - 2020.0) / 6.0
        creator_idx = int(c["creator_idx"])
        source_game = int(c.get("source_game", 0))

        return {
            "map_id": mid,
            "audio": audio_fp16,
            "tokens": tok_slice,
            "sub_beat": sub_beat,
            "bar_beat": bar_beat,
            "log_bpm": log_bpm,
            "diff": diff,
            "ln_ratio": ln_ratio,
            "style_vec": style_t,
            "year_norm": year_norm,
            "creator_idx": creator_idx,
            "source_game": source_game,
            "beat_times_s": bt_slice,
            "beat_bpms": bpm_slice,
        }


def collate_quaver_batch(items: list[dict[str, Any]], *, bucket_beats: int = 0, max_beats: int = 512) -> dict[str, Any]:
    """Pad variable-length songs cleanly to max L in micro-batch (optionally snapped to fixed beat buckets)."""
    B = len(items)
    max_L = max(it["tokens"].shape[0] for it in items)
    if bucket_beats > 0:
        bucket_slots = bucket_beats * SLOTS_PER_BEAT
        max_L = min(max_beats * SLOTS_PER_BEAT, ((max_L + bucket_slots - 1) // bucket_slots) * bucket_slots)
    # Ensure divisible by PATCH_SIZE (already divisible by 24)
    if max_L % PATCH_SIZE != 0:
        max_L += PATCH_SIZE - (max_L % PATCH_SIZE)

    audio_dim = items[0]["audio"].shape[-1]
    audio = torch.zeros((B, max_L, audio_dim), dtype=torch.float16)
    tokens = torch.zeros((B, max_L), dtype=torch.long)
    sub_beat = torch.zeros((B, max_L), dtype=torch.long)
    bar_beat = torch.zeros((B, max_L), dtype=torch.long)
    log_bpm = torch.zeros((B, max_L), dtype=torch.float32)
    valid_mask = torch.zeros((B, max_L), dtype=torch.bool)

    for i, it in enumerate(items):
        L = it["tokens"].shape[0]
        audio[i, :L] = it["audio"]
        tokens[i, :L] = it["tokens"]
        sub_beat[i, :L] = it["sub_beat"]
        bar_beat[i, :L] = it["bar_beat"]
        log_bpm[i, :L] = it["log_bpm"]
        valid_mask[i, :L] = True

    return {
        "map_ids": [it["map_id"] for it in items],
        "audio": audio,
        "tokens": tokens,
        "sub_beat": sub_beat,
        "bar_beat": bar_beat,
        "log_bpm": log_bpm,
        "valid_mask": valid_mask,
        "diff": torch.tensor([it["diff"] for it in items], dtype=torch.float32),
        "ln_ratio": torch.tensor([it["ln_ratio"] for it in items], dtype=torch.float32),
        "style_vec": torch.stack([it["style_vec"] for it in items], dim=0),
        "year_norm": torch.tensor([it["year_norm"] for it in items], dtype=torch.float32),
        "creator_idx": torch.tensor([it["creator_idx"] for it in items], dtype=torch.long),
        "source_game": torch.tensor([int(it.get("source_game", 0)) for it in items], dtype=torch.long),
    }


class BucketedCollateFn:
    """Picklable collate callable for Windows multiprocessing DataLoader."""

    def __init__(self, bucket_beats: int = 0, max_beats: int = 512):
        self.bucket_beats = bucket_beats
        self.max_beats = max_beats

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        return collate_quaver_batch(items, bucket_beats=self.bucket_beats, max_beats=self.max_beats)


class TokenBudgetBatchSampler(Sampler[list[tuple[int, int]]]):
    """Crop-aware, length-bucketed dynamic batch sampler capping DiT tokens per micro-batch.

    Plans random sub-crops BEFORE sorting/batching so short crops (64-256 beats) ONLY batch
    with similarly short items instead of wasting ~20% GPU FLOPs on padding inside 512-beat batches.
    """

    def __init__(
        self,
        lengths_beats: list[int],
        max_dit_tokens: int = 6144,
        max_batch_size: int = 8,
        shuffle: bool = True,
        seed: int = 42,
        crop_prob: float = 0.0,
        raw_lengths_beats: list[int] | None = None,
        max_beats: int = 512,
        bucket_beats: int = 0,
    ):
        self.lengths_beats = list(lengths_beats)
        self.raw_lengths_beats = list(raw_lengths_beats) if raw_lengths_beats is not None else list(lengths_beats)
        self.max_dit_tokens = max_dit_tokens
        self.max_batch_size = max_batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.crop_prob = crop_prob if shuffle else 0.0
        self.max_beats = max_beats
        self.bucket_beats = bucket_beats
        self.epoch = 0
        self._batches = self._build_batches(0)

    def _snap_beats(self, b: int) -> int:
        if self.bucket_beats <= 0:
            return b
        return min(self.max_beats, ((b + self.bucket_beats - 1) // self.bucket_beats) * self.bucket_beats)

    def _build_batches(self, epoch: int) -> list[list[tuple[int, int]]]:
        rng = random.Random(self.seed + epoch)
        dit_per_beat = SLOTS_PER_BEAT // PATCH_SIZE  # 4

        # 1. Decide each item's exact planned length (full song vs. pre-planned sub-crop)
        planned: list[tuple[int, int, int, float]] = []  # (idx, crop_beats, padded_dit, sort_key)
        for idx in range(len(self.lengths_beats)):
            raw_b = self.raw_lengths_beats[idx]
            full_b = self.lengths_beats[idx]
            crop_b = 0
            if self.crop_prob > 0.0 and raw_b > 96 and rng.random() < self.crop_prob:
                max_c = min(256, raw_b - 16)
                if self.bucket_beats > 0:
                    # Pick exact bucket-aligned crop lengths (e.g. 64, 128, 192, 256) -> 0% bucket padding waste!
                    cands = [b for b in range(max(64, self.bucket_beats), max_c + 1, self.bucket_beats)]
                    crop_b = rng.choice(cands) if cands else rng.randint(64, max_c)
                else:
                    crop_b = rng.randint(64, max_c)
                eff_b = crop_b
            else:
                eff_b = full_b

            snapped_b = self._snap_beats(eff_b)
            padded_dit = snapped_b * dit_per_beat
            if self.shuffle:
                if self.bucket_beats > 0:
                    # Keep items strictly inside their exact bucket, shuffled randomly within each bucket
                    sort_key = float(snapped_b) + rng.random() * 0.5
                else:
                    # Tight ±16-beat jitter (down from ±40) so batches stay tightly packed yet vary every epoch
                    sort_key = float(eff_b) + rng.uniform(-16.0, 16.0)
            else:
                sort_key = float(eff_b)
            planned.append((idx, crop_b, padded_dit, sort_key))

        planned.sort(key=lambda x: x[3])

        # 2. Pack tightly into token-budget micro-batches
        batches: list[list[tuple[int, int]]] = []
        cur: list[tuple[int, int]] = []
        cur_max = 0
        for idx, crop_b, padded_dit, _ in planned:
            new_max = max(cur_max, padded_dit)
            if cur and (
                new_max * (len(cur) + 1) > self.max_dit_tokens
                or len(cur) >= self.max_batch_size
                or (self.bucket_beats > 0 and cur_max != padded_dit)
            ):
                batches.append(cur)
                cur = [(idx, crop_b)]
                cur_max = padded_dit
            else:
                cur.append((idx, crop_b))
                cur_max = new_max
        if cur:
            batches.append(cur)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._batches = self._build_batches(epoch)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)
