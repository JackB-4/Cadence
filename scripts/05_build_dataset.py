"""Step 5: Convert all kept 4K Ranked .qua charts into 24-slot beat-grid uint8 token arrays,
run full round-trip timing & Quaver.API difficulty verification, and create a leak-free
stratified Train / Val split (grouped by mapset_id + normalized artist/title).

Outputs:
  data/processed/charts_4k.pt   (compact PyTorch dict of tokenized charts + beat grids + metadata)
  data/processed/splits.json    (train/val map_ids + summary stats)
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from common import CATALOG_DB, DATA_DIR, open_db
from tools.quaver_diff import HitObject, QuaMap, calculate_difficulty, parse_qua

PROCESSED_DIR = DATA_DIR / "processed"
SLOTS_PER_BEAT = 24
VAL_FRACTION = 0.05
SEED = 42


def build_beat_grid(qua: QuaMap) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact beat timeline from TimingPoints covering [first_note, last_note].
    Returns:
      beat_times_ms: float64 [B + 1]  (start timestamp of each beat + end of last beat)
      beat_bar_pos:  uint8   [B]      (beat index inside bar: 0..3)
      beat_bpms:     float32 [B]      (local BPM of each beat)
    """
    objs = [h for h in qua.hit_objects if not h.is_mine and 1 <= h.lane <= 4]
    first_ms = float(objs[0].start_time)
    last_ms = float(max(max(h.start_time, h.end_time) for h in objs))

    tps = [tp for tp in qua.timing_points if tp.bpm and tp.bpm > 0]
    tps.sort(key=lambda t: t.start_time)
    # Deduplicate timing points at virtually identical timestamps (keep last)
    dedup_tps = []
    for tp in tps:
        if dedup_tps and abs(tp.start_time - dedup_tps[-1].start_time) < 1.0:
            dedup_tps[-1] = tp
        else:
            dedup_tps.append(tp)
    tps = dedup_tps

    # Find initial TP active at/before first_ms (or tps[0] if first_ms < tps[0].start_time)
    tp_idx = 0
    while tp_idx + 1 < len(tps) and tps[tp_idx + 1].start_time <= first_ms + 1.0:
        tp_idx += 1

    tp0 = tps[tp_idx]
    beat_ms0 = 60000.0 / tp0.bpm
    # Step backward/forward from tp0.start_time in integer beats to land at last beat <= first_ms
    k0 = math.floor((first_ms - tp0.start_time) / beat_ms0)
    cur_t = tp0.start_time + k0 * beat_ms0
    sig0 = max(1, tp0.signature)
    bar_pos = k0 % sig0

    beat_times: list[float] = [cur_t]
    bar_positions: list[int] = []
    bpms: list[float] = []

    target_end = last_ms + 40.0
    max_iters = 5000

    for _ in range(max_iters):
        if cur_t >= target_end:
            break
        cur_tp = tps[tp_idx]
        cur_bpm = cur_tp.bpm
        cur_sig = max(1, cur_tp.signature)
        beat_ms = 60000.0 / cur_bpm
        nxt_t = cur_t + beat_ms

        # Check if next TimingPoint occurs before nxt_t
        if tp_idx + 1 < len(tps):
            next_tp = tps[tp_idx + 1]
            if next_tp.start_time <= nxt_t + 2.0:
                gap = next_tp.start_time - cur_t
                if gap >= 0.20 * beat_ms:
                    # Finish partial/aligned beat at next_tp.start_time
                    eff_bpm = 60000.0 / gap
                    bar_positions.append(bar_pos % 4)
                    bpms.append(float(min(400.0, max(40.0, eff_bpm))))
                    cur_t = next_tp.start_time
                    beat_times.append(cur_t)
                else:
                    # Very tiny sliver before TP change: snap boundary right to next_tp
                    cur_t = next_tp.start_time
                    beat_times[-1] = cur_t
                tp_idx += 1
                bar_pos = 0
                continue

        bar_positions.append(bar_pos % 4)
        bpms.append(float(cur_bpm))
        cur_t = nxt_t
        beat_times.append(cur_t)
        bar_pos = (bar_pos + 1) % cur_sig

    return (
        np.asarray(beat_times, dtype=np.float64),
        np.asarray(bar_positions, dtype=np.uint8),
        np.asarray(bpms, dtype=np.float32),
    )


def beat_times_to_slot_times(beat_times_ms: np.ndarray, slots_per_beat: int = SLOTS_PER_BEAT) -> np.ndarray:
    """Compute exact timestamp (ms) of every micro-slot [B * S]."""
    starts = beat_times_ms[:-1, None]
    ends = beat_times_ms[1:, None]
    fracs = np.arange(slots_per_beat, dtype=np.float64)[None, :] / slots_per_beat
    return (starts + fracs * (ends - starts)).reshape(-1)


def quantize_chart(
    qua: QuaMap,
    beat_times_ms: np.ndarray,
    slots_per_beat: int = SLOTS_PER_BEAT,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Quantize a 4K QuaMap onto the 24-slot beat grid.
    Returns:
      tokens: uint8 [L] in 0..255  (s1 + 4*s2 + 16*s3 + 64*s4)
      slot_times_ms: float64 [L]
    """
    slot_times = beat_times_to_slot_times(beat_times_ms, slots_per_beat)
    L = len(slot_times)
    grid = np.zeros((L, 4), dtype=np.uint8)

    objs = [h for h in qua.hit_objects if not h.is_mine and 1 <= h.lane <= 4]

    # Map each hit object to its nearest slot index
    def nearest_slot(t_ms: float) -> int:
        idx = int(np.searchsorted(slot_times, t_ms))
        if idx <= 0:
            return 0
        if idx >= L:
            return L - 1
        return idx - 1 if abs(slot_times[idx - 1] - t_ms) <= abs(slot_times[idx] - t_ms) else idx

    # Group per lane so we can prevent an LN tail from colliding with the next note on the same lane
    per_lane: list[list[tuple[int, int]]] = [[] for _ in range(4)]
    for h in objs:
        k = h.lane - 1
        s0 = nearest_slot(float(h.start_time))
        s1 = nearest_slot(float(h.end_time)) if h.end_time > h.start_time else s0
        per_lane[k].append((s0, s1))

    for k in range(4):
        lane_notes = sorted(per_lane[k], key=lambda x: x[0])
        for idx, (s0, s1) in enumerate(lane_notes):
            nxt_s0 = lane_notes[idx + 1][0] if idx + 1 < len(lane_notes) else L
            if s1 > s0:
                # Clamp LN end strictly before next note on the same lane
                s1_clamped = min(s1, nxt_s0 - 1)
                if s1_clamped > s0:
                    grid[s0, k] = 2  # LN_head
                    grid[s0 + 1 : s1_clamped + 1, k] = 3  # LN_body
                else:
                    grid[s0, k] = 1  # degenerate tiny LN -> tap
            else:
                if grid[s0, k] == 0:
                    grid[s0, k] = 1  # tap

    tokens = (
        grid[:, 0]
        + (grid[:, 1] << 2)
        + (grid[:, 2] << 4)
        + (grid[:, 3] << 6)
    ).astype(np.uint8)
    return tokens, slot_times


def decode_tokens_to_hit_objects(
    tokens: np.ndarray,
    slot_times_ms: np.ndarray,
) -> list[HitObject]:
    """Decode [L] uint8 tokens (with deterministic LN cleanup) back into Quaver HitObjects."""
    L = len(tokens)
    objs: list[HitObject] = []

    for k in range(4):
        states = (tokens >> (2 * k)) & 0x3
        i = 0
        while i < L:
            st = int(states[i])
            if st == 0:
                i += 1
            elif st == 1:
                objs.append(HitObject(start_time=int(round(slot_times_ms[i])), lane=k + 1, end_time=0))
                i += 1
            else:
                # st == 2 (LN_head) or orphaned 3 (promoted to LN_head)
                s0 = i
                j = i + 1
                while j < L and int(states[j]) == 3:
                    j += 1
                s1 = j - 1
                if s1 > s0:
                    objs.append(
                        HitObject(
                            start_time=int(round(slot_times_ms[s0])),
                            lane=k + 1,
                            end_time=int(round(slot_times_ms[s1])),
                        )
                    )
                else:
                    objs.append(HitObject(start_time=int(round(slot_times_ms[s0])), lane=k + 1, end_time=0))
                i = j

    objs.sort(key=lambda h: (h.start_time, h.lane))
    return objs


_RE_NORM = re.compile(r"[^a-z0-9]+")


def norm_song_key(artist: str | None, title: str | None) -> str:
    a = _RE_NORM.sub("", (artist or "").lower())
    t = _RE_NORM.sub("", (title or "").lower())
    return f"{a}__{t}"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    conn = open_db(CATALOG_DB)

    rows = conn.execute(
        """
        SELECT
            m.map_id, m.mapset_id, m.creator_id, m.difficulty_name,
            m.calc_difficulty_rating, m.api_difficulty_rating,
            m.qua_relpath, m.audio_relpath, m.audio_duration_s,
            m.style_json, m.play_count,
            ms.artist, ms.title, ms.date_submitted
        FROM maps m
        JOIN mapsets ms ON m.mapset_id = ms.mapset_id
        WHERE m.filter_status = 'kept'
        ORDER BY m.map_id ASC
        """
    ).fetchall()
    conn.close()

    print(f"Tokenizing {len(rows)} kept 4K Ranked charts onto 24-slot beat grids...")

    charts: dict[int, dict[str, Any]] = {}
    rt_timing_errs: list[float] = []
    rt_diff_errs: list[float] = []
    rt_note_count_mismatches = 0

    for row in tqdm(rows, desc="Tokenize & Verify", unit="map"):
        mid = int(row["map_id"])
        qpath = DATA_DIR / row["qua_relpath"]
        qua = parse_qua(qpath)

        beat_times_ms, beat_bar_pos, beat_bpms = build_beat_grid(qua)
        tokens, slot_times_ms = quantize_chart(qua, beat_times_ms)

        # Round-trip verification!
        rt_objs = decode_tokens_to_hit_objects(tokens, slot_times_ms)
        orig_objs = [h for h in qua.hit_objects if not h.is_mine and 1 <= h.lane <= 4]
        if len(rt_objs) != len(orig_objs):
            rt_note_count_mismatches += 1
        else:
            # Measure per-note start-time error
            o_sorted = sorted(orig_objs, key=lambda h: (h.start_time, h.lane))
            errs = [abs(a.start_time - b.start_time) for a, b in zip(o_sorted, rt_objs)]
            if errs:
                rt_timing_errs.append(sum(errs) / len(errs))

        rt_qua = QuaMap(mode="Keys4", hit_objects=rt_objs)
        rt_diff = calculate_difficulty(rt_qua, rate=1.0)
        orig_diff = float(row["calc_difficulty_rating"] or row["api_difficulty_rating"] or 0.0)
        rt_diff_errs.append(abs(rt_diff - orig_diff))

        style = json.loads(row["style_json"]) if row["style_json"] else {}
        year = 2023
        if row["date_submitted"] and len(row["date_submitted"]) >= 4 and row["date_submitted"][:4].isdigit():
            year = int(row["date_submitted"][:4])

        charts[mid] = {
            "map_id": mid,
            "mapset_id": int(row["mapset_id"]),
            "audio_relpath": row["audio_relpath"],
            "audio_key": Path(row["audio_relpath"]).stem,  # matches embeddings/{audio_key}.pt / .npz
            "audio_duration_s": float(row["audio_duration_s"] or 0.0),
            "num_beats": int(len(beat_bpms)),
            "beat_times_s": torch.from_numpy((beat_times_ms / 1000.0).astype(np.float32)),
            "beat_bar_pos": torch.from_numpy(beat_bar_pos),
            "beat_bpms": torch.from_numpy(beat_bpms),
            "tokens": torch.from_numpy(tokens),
            "diff": orig_diff,
            "rt_diff": float(rt_diff),
            "creator_id": int(row["creator_id"] or 0),
            "year": year,
            "style": style,
            "song_key": norm_song_key(row["artist"], row["title"]),
        }

    # --- Leak-Free Stratified Train / Val Split (by song_key & mapset_id) ---
    # Union-find mapsets that share the same normalized (artist, title)
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    by_song_key: dict[str, list[int]] = defaultdict(list)
    for c in charts.values():
        msid = c["mapset_id"]
        parent.setdefault(msid, msid)
        if c["song_key"] != "__":
            by_song_key[c["song_key"]].append(msid)
    for msids in by_song_key.values():
        for m in msids[1:]:
            union(msids[0], m)

    # Group charts by connected component (song group)
    groups: dict[int, list[int]] = defaultdict(list)
    for mid, c in charts.items():
        groups[find(c["mapset_id"])].append(mid)

    # Stratify groups by their mean difficulty bucket (0..5)
    rng = random.Random(SEED)
    bucket_groups: dict[int, list[int]] = defaultdict(list)
    for gid, mids in groups.items():
        mean_d = sum(charts[m]["diff"] for m in mids) / len(mids)
        b = min(5, int(mean_d // 5.0))
        bucket_groups[b].append(gid)

    val_gids: set[int] = set()
    for b, gids in bucket_groups.items():
        rng.shuffle(gids)
        n_val = max(1, int(round(len(gids) * VAL_FRACTION)))
        val_gids.update(gids[:n_val])

    train_ids = sorted(mid for gid, mids in groups.items() if gid not in val_gids for mid in mids)
    val_ids = sorted(mid for gid, mids in groups.items() if gid in val_gids for mid in mids)

    # Build top-200 mapper vocab (train only!)
    creator_counts: dict[int, int] = defaultdict(int)
    for mid in train_ids:
        creator_counts[charts[mid]["creator_id"]] += 1
    top_creators = [cid for cid, _ in sorted(creator_counts.items(), key=lambda kv: -kv[1])[:200]]
    creator_to_idx = {cid: idx + 1 for idx, cid in enumerate(top_creators)}  # 0 = <OTHER/NULL>
    for c in charts.values():
        c["creator_idx"] = creator_to_idx.get(c["creator_id"], 0)

    # Save charts & splits
    out_pt = PROCESSED_DIR / "charts_4k.pt"
    torch.save(
        {
            "slots_per_beat": SLOTS_PER_BEAT,
            "charts": charts,
            "train_ids": train_ids,
            "val_ids": val_ids,
            "creator_to_idx": creator_to_idx,
        },
        out_pt,
    )

    splits_summary = {
        "total_charts": len(charts),
        "train_charts": len(train_ids),
        "val_charts": len(val_ids),
        "total_song_groups": len(groups),
        "val_song_groups": len(val_gids),
        "train_ids": train_ids,
        "val_ids": val_ids,
    }
    (PROCESSED_DIR / "splits.json").write_text(json.dumps(splits_summary, indent=2), encoding="utf-8")

    # Report round-trip metrics
    rt_timing_errs.sort()
    rt_diff_errs.sort()
    mean_t_err = sum(rt_timing_errs) / max(1, len(rt_timing_errs))
    p95_t_err = rt_timing_errs[int(0.95 * len(rt_timing_errs))] if rt_timing_errs else 0.0
    med_d_err = rt_diff_errs[len(rt_diff_errs) // 2] if rt_diff_errs else 0.0
    p95_d_err = rt_diff_errs[int(0.95 * len(rt_diff_errs))] if rt_diff_errs else 0.0

    print("\n=== Beat-Grid Tokenization & Round-Trip Verification ===")
    print(f"Saved: {out_pt} ({out_pt.stat().st_size / 1e6:.1f} MB)")
    print(f"Train / Val split: {len(train_ids)} train ({len(groups)-len(val_gids)} song groups) / {len(val_ids)} val ({len(val_gids)} song groups)")
    print(f"Note-count exact match:   {len(charts) - rt_note_count_mismatches}/{len(charts)} ({100*(len(charts)-rt_note_count_mismatches)/len(charts):.2f}%)")
    print(f"Round-trip timing error:  mean={mean_t_err:.2f} ms, p95={p95_t_err:.2f} ms")
    print(f"Round-trip diff error:    median={med_d_err:.4f}, p95={p95_d_err:.4f}")


if __name__ == "__main__":
    main()
