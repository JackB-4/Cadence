r"""Step Osu-3: Merge Quaver 4K Ranked + osu!mania 4K Ranked (all on C: NVMe) into a single unified,
leak-free combined tokenized dataset at data\combined\charts_4k_combined.pt.

Key guarantees:
  - Preserves the EXACT SAME 215 Quaver validation charts (`val_ids`) as v3/v4 for apples-to-apples eval.
  - Excludes any osu!mania chart whose normalized (artist, title) matches any Quaver val song (0% leakage!).
  - Tags every chart with `source_game` (0 = Quaver, 1 = osu!mania) and absolute `embed_path`
    so training streams cleanly from BOTH data\embeddings and data\osu_mania\embeddings on C: NVMe.
  - Runs full round-trip beat-grid quantization verification across all osu!mania charts.
"""
from __future__ import annotations

import json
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

from osu_01_index import OSU_DB, OSU_ROOT, QUAVER_CHARTS_PT, norm_song_key, open_osu_db
from tools.osu_parser import parse_osu_mania_4k
from tools.quaver_diff import QuaMap, calculate_difficulty

import importlib.util

spec5 = importlib.util.spec_from_file_location("step5_grid", PROJECT_ROOT / "scripts" / "05_build_dataset.py")
step5 = importlib.util.module_from_spec(spec5)
spec5.loader.exec_module(step5)

QUAVER_EMBED_DIR = PROJECT_ROOT / "data" / "embeddings"
OSU_EMBED_DIR = OSU_ROOT / "embeddings"
COMBINED_DIR = PROJECT_ROOT / "data" / "combined"
OSU_ID_OFFSET = 100_000_000


def main() -> None:
    COMBINED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading existing Quaver dataset from {QUAVER_CHARTS_PT}...")
    q_blob = torch.load(QUAVER_CHARTS_PT, map_location="cpu", weights_only=False)
    q_charts: dict[int, dict[str, Any]] = q_blob["charts"]
    q_train_ids: list[int] = list(q_blob["train_ids"])
    q_val_ids: list[int] = list(q_blob["val_ids"])

    # Collect held-out Quaver validation song keys
    val_song_keys: set[str] = set()
    for mid in q_val_ids:
        sk = q_charts[mid].get("song_key", "")
        if sk and sk != "__":
            val_song_keys.add(sk)

    # Start combined charts dict with ALL 4,087 Quaver charts (tagged source_game=0)
    combined_charts: dict[int, dict[str, Any]] = {}
    for mid, c in q_charts.items():
        c_copy = dict(c)
        c_copy["source_game"] = 0
        c_copy["embed_path"] = str(QUAVER_EMBED_DIR / f"{c['audio_key']}.pt")
        combined_charts[mid] = c_copy

    # Load all kept & encoded osu!mania 4K charts
    conn = open_osu_db(OSU_DB)
    rows = conn.execute(
        """
        SELECT
            m.beatmap_id, m.set_id, m.user_id, m.version,
            m.osu_relpath, m.audio_key, m.audio_duration_s,
            m.calc_difficulty_rating, m.style_json,
            ms.artist, ms.title, ms.ranked_year, ms.song_key, ms.is_val_overlap
        FROM osu_maps m
        JOIN osu_mapsets ms ON m.set_id = ms.set_id
        WHERE m.filter_status = 'kept' AND m.embed_status = 'ok' AND ms.is_val_overlap = 0
        ORDER BY m.beatmap_id ASC
        """
    ).fetchall()
    conn.close()

    print(f"Tokenizing & verifying {len(rows)} kept osu!mania 4K Ranked charts...")
    osu_train_ids: list[int] = []
    skipped_leak = 0
    skipped_missing_emb = 0
    skipped_err = 0
    rt_timing_errs: list[float] = []
    rt_diff_errs: list[float] = []
    rt_note_mismatches = 0

    for row in tqdm(rows, desc="Tokenize osu! 4K", unit="map"):
        sk = row["song_key"] or norm_song_key(row["artist"], row["title"])
        if sk in val_song_keys:
            skipped_leak += 1
            continue

        emb_path = OSU_EMBED_DIR / f"{row['audio_key']}.pt"
        osu_path = OSU_ROOT / row["osu_relpath"]
        if not emb_path.exists() or emb_path.stat().st_size <= 1024 or not osu_path.exists():
            skipped_missing_emb += 1
            continue

        try:
            qua, _, err = parse_osu_mania_4k(osu_path)
            if qua is None or err is not None:
                skipped_err += 1
                continue
            bt_ms, bar_pos, bpms = step5.build_beat_grid(qua)
            tokens, slot_ms = step5.quantize_chart(qua, bt_ms)
        except Exception:
            skipped_err += 1
            continue

        # Round-trip verification (raw exact decode)
        rt_objs = step5.decode_tokens_to_hit_objects(tokens, slot_ms)
        orig_objs = [h for h in qua.hit_objects if not h.is_mine and 1 <= h.lane <= 4]
        if len(rt_objs) != len(orig_objs):
            rt_note_mismatches += 1
        else:
            o_sorted = sorted(orig_objs, key=lambda h: (h.start_time, h.lane))
            errs = [abs(a.start_time - b.start_time) for a, b in zip(o_sorted, rt_objs)]
            if errs:
                rt_timing_errs.append(sum(errs) / len(errs))

        rt_diff = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=rt_objs), rate=1.0)
        orig_diff = float(row["calc_difficulty_rating"] or rt_diff)
        rt_diff_errs.append(abs(rt_diff - orig_diff))

        style = json.loads(row["style_json"]) if row["style_json"] else {}
        cid = OSU_ID_OFFSET + int(row["beatmap_id"])
        combined_charts[cid] = {
            "map_id": cid,
            "mapset_id": OSU_ID_OFFSET + int(row["set_id"]),
            "source_game": 1,  # 1 = osu!mania
            "audio_relpath": "",
            "audio_key": row["audio_key"],
            "embed_path": str(emb_path),
            "audio_duration_s": float(row["audio_duration_s"] or 0.0),
            "num_beats": int(len(bpms)),
            "beat_times_s": torch.from_numpy((bt_ms / 1000.0).astype(np.float32)),
            "beat_bar_pos": torch.from_numpy(bar_pos),
            "beat_bpms": torch.from_numpy(bpms),
            "tokens": torch.from_numpy(tokens),
            "diff": orig_diff,
            "rt_diff": float(rt_diff),
            "creator_id": int(row["user_id"] or 0),
            "year": int(row["ranked_year"] or 2022),
            "style": style,
            "song_key": sk,
        }
        osu_train_ids.append(cid)

    train_ids = sorted(q_train_ids + osu_train_ids)
    val_ids = sorted(q_val_ids)  # EXACT SAME 215 Quaver validation charts!

    # Rebuild top-200 mapper vocab across combined train set (namespaced by source_game, creator_id)
    creator_counts: dict[tuple[int, int], int] = defaultdict(int)
    for mid in train_ids:
        c = combined_charts[mid]
        creator_counts[(c["source_game"], c["creator_id"])] += 1
    top_creators = [k for k, _ in sorted(creator_counts.items(), key=lambda kv: -kv[1])[:200]]
    creator_to_idx = {k: idx + 1 for idx, k in enumerate(top_creators)}
    for c in combined_charts.values():
        c["creator_idx"] = creator_to_idx.get((c["source_game"], c["creator_id"]), 0)

    out_pt = COMBINED_DIR / "charts_4k_combined.pt"
    torch.save(
        {
            "slots_per_beat": 24,
            "charts": combined_charts,
            "train_ids": train_ids,
            "val_ids": val_ids,
            "creator_to_idx": creator_to_idx,
        },
        out_pt,
    )

    # Stats breakdown
    diff_bins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30.1)]
    tr_diffs = [combined_charts[m]["diff"] for m in train_ids]
    dist = {f"{a}-{int(b)}": sum(a <= d < b for d in tr_diffs) for a, b in diff_bins}
    n_osu_audios = len({combined_charts[m]["audio_key"] for m in osu_train_ids})
    n_q_audios = len({combined_charts[m]["audio_key"] for m in q_train_ids})

    splits_summary = {
        "total_charts": len(combined_charts),
        "train_charts": len(train_ids),
        "quaver_train_charts": len(q_train_ids),
        "osu_train_charts": len(osu_train_ids),
        "val_charts_quaver_exact": len(val_ids),
        "quaver_train_audios": n_q_audios,
        "osu_train_audios": n_osu_audios,
        "train_diff_bins": dist,
        "skipped_val_leak": skipped_leak,
        "skipped_missing_emb": skipped_missing_emb,
        "skipped_err": skipped_err,
    }
    (COMBINED_DIR / "splits_combined.json").write_text(json.dumps(splits_summary, indent=2), encoding="utf-8")

    rt_timing_errs.sort()
    rt_diff_errs.sort()
    print("\n=== Combined Quaver + osu!mania 4K Dataset Built! ===")
    print(f"Saved: {out_pt} ({out_pt.stat().st_size / 1e6:.1f} MB)")
    print(f"Train: {len(train_ids)} charts ({len(q_train_ids)} Quaver [{n_q_audios} songs] + {len(osu_train_ids)} osu! [{n_osu_audios} songs])")
    print(f"Val:   {len(val_ids)} charts (EXACT held-out Quaver val set, 0 overlap; excluded {skipped_leak} overlapping osu! charts)")
    print(f"Train diff distribution: {dist}")
    if rt_timing_errs:
        print(f"osu! round-trip timing err: mean={sum(rt_timing_errs)/len(rt_timing_errs):.2f} ms, p95={rt_timing_errs[int(0.95*len(rt_timing_errs))]:.2f} ms")
    if rt_diff_errs:
        print(f"osu! round-trip diff err:   median={rt_diff_errs[len(rt_diff_errs)//2]:.4f}, note mismatches={rt_note_mismatches}/{len(osu_train_ids)}")


if __name__ == "__main__":
    main()
