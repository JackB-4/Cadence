"""Precompute lossless AR [TIME, ACTION] event sequences for all 18,120 combined charts.

Saves compact int16/uint8 arrays (~257 MB total) to data\combined\ar_events_cache.pt
so training loads exact dec_in/dec_tgt/slot_pos/active_holds/is_action_pos in ~0.2s with 0ms CPU
tokenization overhead and 100% exact sequence-length packing.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))

from model.ar_tokenizer import encode_grid_to_ar_events

COMBINED_PT = PROJECT_ROOT / "data" / "combined" / "charts_4k_combined.pt"
OUT_CACHE_PT = PROJECT_ROOT / "data" / "combined" / "ar_events_cache.pt"
MAX_BEATS = 512
MAX_EVENTS = 2048


def _encode_one(args: tuple[int, np.ndarray, int]) -> tuple[int, dict]:
    mid, toks_u8, num_beats = args
    # Keep exact full sequence if <= MAX_BEATS (for >MAX_BEATS we still cache full sequence up to MAX_EVENTS)
    ev = encode_grid_to_ar_events(toks_u8, max_events=MAX_EVENTS)
    return mid, {
        "dec_in": torch.from_numpy(ev["dec_in"].astype(np.int16)),
        "dec_tgt": torch.from_numpy(ev["dec_tgt"].astype(np.int16)),
        "slot_pos": torch.from_numpy(ev["slot_pos"].astype(np.int16)),
        "active_holds": torch.from_numpy(ev["active_holds"].astype(np.uint8)),
        "is_action_pos": torch.from_numpy(ev["is_action_pos"]),
        "num_events": int(ev["num_events"]),
        "full_beats": int(num_beats),
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading {COMBINED_PT}...")
    blob = torch.load(COMBINED_PT, map_location="cpu", weights_only=False)
    charts = blob["charts"]
    all_ids = list(blob["train_ids"]) + list(blob["val_ids"])
    work = [(mid, charts[mid]["tokens"].numpy(), int(charts[mid]["num_beats"])) for mid in all_ids]

    print(f"Encoding {len(work)} charts to compact lossless AR event sequences...")
    events_by_id: dict[int, dict] = {}
    total_toks = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (mid, rec) in enumerate(ex.map(_encode_one, work, chunksize=64), 1):
            events_by_id[mid] = rec
            total_toks += int(rec["dec_in"].numel())
            if i % 4000 == 0 or i == len(work):
                print(f"  encoded {i}/{len(work)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    torch.save({"events_by_id": events_by_id, "max_events": MAX_EVENTS}, OUT_CACHE_PT)
    sz_mb = OUT_CACHE_PT.stat().st_size / 1e6
    print(
        f"Saved {OUT_CACHE_PT} ({sz_mb:.1f} MB, {total_toks:,} total event tokens, "
        f"avg {total_toks/len(work):.0f} tok/chart) in {time.perf_counter()-t0:.1f}s!"
    )


if __name__ == "__main__":
    main()
