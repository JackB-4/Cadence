r"""Step Osu-4: Fetch osu!mania community stats (favourite_count, play_count, passcount, rating)
from catboy.best / osu.direct into data\osu_mania\osu_catalog.sqlite, then compute
difficulty-stratified Composite Quality Scores (Q0..Q3) and the Top-20% SFT split across all
17,905 training charts (14,033 osu!mania + 3,872 Quaver) with 0% val leakage.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))

QUAVER_DB = PROJECT_ROOT / "data" / "catalog.sqlite"
OSU_DB = PROJECT_ROOT / "data" / "osu_mania" / "osu_catalog.sqlite"
COMBINED_PT = PROJECT_ROOT / "data" / "combined" / "charts_4k_combined.pt"
OUT_QUALITY_PT = PROJECT_ROOT / "data" / "combined" / "quality_tiers.pt"
OUT_SUMMARY_JSON = PROJECT_ROOT / "checkpoints" / "v7_quality_summary.json"


def fetch_json_retry(url: str, retries: int = 5, timeout: int = 15) -> Any:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 QuaverMapGen/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 404:
                return None
            if e.code == 429:
                wait = min(20.0, 2.0 * (attempt + 1))
                print(f"  [429] sleeping {wait:.1f}s on {url[:65]}", flush=True)
                time.sleep(wait)
            elif e.code >= 500:
                time.sleep(1.5 * (attempt + 1))
            else:
                raise
        except Exception as e:
            last_err = e
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def ensure_osu_stat_columns(conn: sqlite3.Connection) -> None:
    set_cols = {r[1] for r in conn.execute("PRAGMA table_info(osu_mapsets)").fetchall()}
    for col, typ in [
        ("favourite_count", "INTEGER"),
        ("play_count", "INTEGER"),
        ("rating", "REAL"),
        ("stats_fetched", "INTEGER DEFAULT 0"),
    ]:
        if col not in set_cols:
            conn.execute(f"ALTER TABLE osu_mapsets ADD COLUMN {col} {typ}")

    map_cols = {r[1] for r in conn.execute("PRAGMA table_info(osu_maps)").fetchall()}
    for col, typ in [
        ("playcount", "INTEGER"),
        ("passcount", "INTEGER"),
    ]:
        if col not in map_cols:
            conn.execute(f"ALTER TABLE osu_maps ADD COLUMN {col} {typ}")
    conn.commit()


def fetch_osu_community_stats(conn: sqlite3.Connection, needed_set_ids: set[int]) -> None:
    ensure_osu_stat_columns(conn)
    already = {
        int(r[0])
        for r in conn.execute("SELECT set_id FROM osu_mapsets WHERE stats_fetched = 1").fetchall()
    }
    remaining = needed_set_ids - already
    print(f"osu!mania kept mapsets: {len(needed_set_ids)} total | {len(already)} cached | {len(remaining)} to fetch", flush=True)
    if not remaining:
        return

    # Pass 1: Fast bulk search pagination on catboy.best (100 sets per request -> ~25s total!)
    offset = 0
    limit = 100
    updated_sets = 0
    updated_maps = 0
    t0 = time.perf_counter()
    print("Pass 1: Bulk paginating catboy.best ranked osu!mania metadata...", flush=True)
    while remaining:
        url = f"https://catboy.best/api/v2/search?mode=3&status=1&limit={limit}&offset={offset}"
        data = fetch_json_retry(url)
        if not data:
            break
        batch_hits = 0
        for s in data:
            sid = int(s.get("id", 0))
            if sid not in remaining:
                continue
            fav = int(s.get("favourite_count") or 0)
            pc = int(s.get("play_count") or 0)
            rat = float(s.get("rating") or 0.0)
            conn.execute(
                "UPDATE osu_mapsets SET favourite_count=?, play_count=?, rating=?, stats_fetched=1 WHERE set_id=?",
                (fav, pc, rat, sid),
            )
            for b in (s.get("beatmaps") or []):
                bid = int(b.get("id", 0))
                bpc = int(b.get("playcount") or 0)
                bpass = int(b.get("passcount") or 0)
                conn.execute(
                    "UPDATE osu_maps SET playcount=?, passcount=? WHERE beatmap_id=?",
                    (bpc, bpass, bid),
                )
                updated_maps += 1
            remaining.discard(sid)
            updated_sets += 1
            batch_hits += 1
        conn.commit()
        offset += len(data)
        if offset % 1000 == 0 or len(data) < limit:
            print(
                f"  scanned offset={offset} ({time.perf_counter()-t0:.1f}s) | "
                f"matched={updated_sets}/{len(needed_set_ids)} | remaining={len(remaining)}",
                flush=True,
            )
        if len(data) < limit or offset >= 12000:
            break
        time.sleep(0.08)

    # Pass 2: Direct lookup for any leftover set_ids via catboy.best / osu.direct
    if remaining:
        print(f"Pass 2: Direct-fetching {len(remaining)} remaining set_ids...", flush=True)
        for idx, sid in enumerate(sorted(remaining), 1):
            s = None
            for base in ("https://catboy.best/api/v2/s/", "https://osu.direct/api/v2/s/"):
                try:
                    s = fetch_json_retry(f"{base}{sid}", retries=3, timeout=10)
                    if s and isinstance(s, dict) and s.get("id"):
                        break
                except Exception:
                    continue
            if s and isinstance(s, dict):
                fav = int(s.get("favourite_count") or 0)
                pc = int(s.get("play_count") or 0)
                rat = float(s.get("rating") or 0.0)
                conn.execute(
                    "UPDATE osu_mapsets SET favourite_count=?, play_count=?, rating=?, stats_fetched=1 WHERE set_id=?",
                    (fav, pc, rat, sid),
                )
                for b in (s.get("beatmaps") or []):
                    bid = int(b.get("id", 0))
                    conn.execute(
                        "UPDATE osu_maps SET playcount=?, passcount=? WHERE beatmap_id=?",
                        (int(b.get("playcount") or 0), int(b.get("passcount") or 0), bid),
                    )
                updated_sets += 1
            if idx % 50 == 0 or idx == len(remaining):
                conn.commit()
                print(f"  direct {idx}/{len(remaining)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            time.sleep(0.06)
    conn.commit()
    print(f"Finished osu! stat fetch in {time.perf_counter()-t0:.1f}s (updated {updated_sets} sets).", flush=True)


def compute_pattern_craft_score(chart: dict[str, Any]) -> dict[str, float]:
    """Compute automated rhythm-game pattern craft metrics directly from chart tokens + metadata."""
    toks = chart["tokens"].numpy()
    L = len(toks)
    num_beats = int(chart["num_beats"])
    diff = float(chart["diff"])
    year = int(chart.get("year", 2021))
    style = chart.get("style", {})

    # Decode per-lane states [L, 4] in {0=empty, 1=tap, 2=ln_head, 3=ln_body}
    s = np.stack([(toks >> (2 * k)) & 3 for k in range(4)], axis=1)
    onsets = (s == 1) | (s == 2)  # [L, 4]
    n_notes = max(1, int(onsets.sum()))

    # 1. Hand balance (L0+L1 vs L2+L3)
    left_n = int(onsets[:, :2].sum())
    left_frac = left_n / n_notes
    hb_score = max(0.0, 1.0 - abs(left_frac - 0.5) * 6.0)  # 1.0 at 50/50, 0.5 at 58/42

    # 2. Structural bar-level motif repetition (comparing 2-bar rhythmic + density fingerprints)
    # Use 48-slot (2-beat) or 96-slot (4-bar = 1 measure) chunks; compare both exact chord-size profile
    # and onset rhythm across measures so structured choruses score high while monotonic vibro spam is capped.
    n_bars = num_beats // 4
    motif_score = 0.5
    if n_bars >= 8:
        bar_onsets = onsets[: n_bars * 96].reshape(n_bars, 96, 4)
        # Rhythmic fingerprint per bar: count of simultaneous notes at each of the 96 slots
        bar_rhythm = bar_onsets.sum(axis=-1).astype(np.float32)  # [n_bars, 96]
        norms = np.linalg.norm(bar_rhythm, axis=1)
        active = norms > 1.5
        if active.sum() >= 6:
            br_norm = bar_rhythm[active] / norms[active, None]
            # Pairwise cosine similarity across non-adjacent bars (offset >= 4 bars apart = phrase repetition!)
            sim = br_norm @ br_norm.T
            m = sim.shape[0]
            best_sims = []
            for i in range(m):
                # Exclude self and immediate neighbors (to avoid rewarding mindless 1-bar spam loops)
                mask = np.abs(np.arange(m) - i) >= 4
                if mask.any():
                    best_sims.append(float(sim[i, mask].max()))
            if best_sims:
                mean_rep = float(np.mean(best_sims))
                # Sweet spot: structured musical charts sit ~0.55..0.88; penalize pure random (<0.35) or robotic 1.0 spam
                if mean_rep <= 0.85:
                    motif_score = min(1.0, max(0.0, (mean_rep - 0.25) / 0.55))
                else:
                    motif_score = max(0.5, 1.0 - (mean_rep - 0.85) * 3.0)

    # 3. Ergonomic cleanliness: penalize excessive unintended rapid single-lane jacks on low/mid diffs
    mj_ratio = float(style.get("minijack_ratio", 0.08))
    # Higher diffs naturally have more minijacks; penalize abnormal excess
    mj_cap = 0.14 + 0.012 * max(0.0, diff - 8.0)
    mj_pen = max(0.0, (mj_ratio - mj_cap) * 3.0)
    ergo_score = max(0.0, 1.0 - mj_pen)

    # 4. Column balance across all 4 lanes (avoid 1-lane-heavy gimmicks)
    lane_fracs = onsets.sum(axis=0) / n_notes
    lane_std = float(np.std(lane_fracs))
    col_score = max(0.0, 1.0 - max(0.0, lane_std - 0.025) * 12.0)

    # 5. Modernity (2021-2026 modern mapping standards)
    mod_score = min(1.0, max(0.0, (year - 2016) / 8.0))

    craft = 0.30 * motif_score + 0.25 * hb_score + 0.20 * ergo_score + 0.10 * col_score + 0.15 * mod_score
    return {
        "craft_score": float(craft),
        "motif_score": float(motif_score),
        "hb_score": float(hb_score),
        "ergo_score": float(ergo_score),
        "mod_score": float(mod_score),
    }


def zscore_rank(vals: list[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return np.zeros_like(arr)
    # Percentile rank in [0, 1] -> robust to extreme viral outliers!
    order = np.argsort(arr)
    ranks = np.empty_like(arr)
    ranks[order] = np.linspace(0.0, 1.0, len(arr))
    return ranks


def diff_band(d: float) -> int:
    if d < 8.0:
        return 0
    if d < 13.0:
        return 1
    if d < 18.0:
        return 2
    if d < 23.0:
        return 3
    return 4


OSU_ID_OFFSET = 100_000_000


def main() -> None:
    print(f"Loading combined dataset {COMBINED_PT}...", flush=True)
    blob = torch.load(COMBINED_PT, map_location="cpu", weights_only=False)
    charts = blob["charts"]
    train_ids: list[int] = list(blob["train_ids"])
    val_ids: list[int] = list(blob["val_ids"])

    # Collect kept osu! set_ids (stripping OSU_ID_OFFSET = 100_000_000)
    osu_train_ids = [mid for mid in train_ids if int(charts[mid].get("source_game", 0)) == 1]
    q_train_ids = [mid for mid in train_ids if int(charts[mid].get("source_game", 0)) == 0]
    needed_osu_sets = {int(charts[mid]["mapset_id"]) - OSU_ID_OFFSET for mid in osu_train_ids}
    print(f"Train split: {len(osu_train_ids)} osu!mania ({len(needed_osu_sets)} sets) + {len(q_train_ids)} Quaver | Val: {len(val_ids)}", flush=True)

    # 1. Fetch osu!mania community stats
    osu_conn = sqlite3.connect(str(OSU_DB))
    osu_conn.row_factory = sqlite3.Row
    fetch_osu_community_stats(osu_conn, needed_osu_sets)

    osu_set_stats: dict[int, dict[str, Any]] = {}
    for r in osu_conn.execute("SELECT set_id, creator, user_id, ranked_year, favourite_count, play_count, rating FROM osu_mapsets"):
        osu_set_stats[int(r["set_id"])] = dict(r)
    osu_map_stats: dict[int, dict[str, Any]] = {}
    for r in osu_conn.execute("SELECT beatmap_id, set_id, creator, user_id, playcount, passcount, snap_rate FROM osu_maps"):
        osu_map_stats[int(r["beatmap_id"])] = dict(r)
    osu_conn.close()

    # Load Quaver community stats
    q_conn = sqlite3.connect(str(QUAVER_DB))
    q_conn.row_factory = sqlite3.Row
    q_map_stats: dict[int, dict[str, Any]] = {}
    for r in q_conn.execute("SELECT map_id, creator_id, creator_username, play_count, fail_count, play_attempts, snap_rate FROM maps"):
        q_map_stats[int(r["map_id"])] = dict(r)
    q_conn.close()

    # 2. Compute community + pattern-craft features for all training charts
    t0 = time.perf_counter()
    print("Computing community + pattern-craft quality scores across 17,905 training charts...", flush=True)
    raw_info: dict[int, dict[str, Any]] = {}
    for idx, mid in enumerate(train_ids):
        c = charts[mid]
        sg = int(c.get("source_game", 0))
        yr = max(2016, min(2026, int(c.get("year", 2021))))
        age_years = max(0.35, 2026.9 - float(yr))
        craft_d = compute_pattern_craft_score(c)

        if sg == 1:
            sid = int(c["mapset_id"]) - OSU_ID_OFFSET
            orig_bid = int(mid) - OSU_ID_OFFSET
            ss = osu_set_stats.get(sid, {})
            ms = osu_map_stats.get(orig_bid, {})
            fav = int(ss.get("favourite_count") or 0)
            set_plays = int(ss.get("play_count") or 0)
            bm_plays = int(ms.get("playcount") or 0)
            bm_pass = int(ms.get("passcount") or 0)
            fav_rate = fav / max(100.0, float(set_plays))
            fav_per_yr = fav / age_years
            plays_per_yr = (bm_plays if bm_plays > 0 else set_plays / 4.0) / age_years
            pass_rate = (bm_pass / bm_plays) if bm_plays >= 20 else 0.25
            creator_key = f"osu_{ss.get('user_id') or ms.get('user_id') or c.get('creator_id', 0)}"
            raw_info[mid] = {
                "source_game": 1,
                "diff": float(c["diff"]),
                "year": yr,
                "creator_key": creator_key,
                "fav_count": fav,
                "play_count": bm_plays if bm_plays > 0 else set_plays,
                "log_fav_yr": math.log1p(fav_per_yr),
                "fav_rate": min(0.05, fav_rate),
                "log_play_yr": math.log1p(plays_per_yr),
                "pass_rate": min(0.85, max(0.05, pass_rate)),
                **craft_d,
            }
        else:
            ms = q_map_stats.get(mid, {})
            pc = int(ms.get("play_count") or 0)
            att = int(ms.get("play_attempts") or pc)
            fails = int(ms.get("fail_count") or 0)
            plays_per_yr = pc / age_years
            comp_rate = 1.0 - (fails / max(10.0, float(att)))
            creator_key = f"q_{ms.get('creator_id') or c.get('creator_id', 0)}"
            raw_info[mid] = {
                "source_game": 0,
                "diff": float(c["diff"]),
                "year": yr,
                "creator_key": creator_key,
                "fav_count": 0,
                "play_count": pc,
                "log_fav_yr": 0.0,
                "fav_rate": 0.0,
                "log_play_yr": math.log1p(plays_per_yr),
                "pass_rate": min(0.95, max(0.05, comp_rate)),
                **craft_d,
            }
        if (idx + 1) % 4000 == 0:
            print(f"  scored {idx+1}/{len(train_ids)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Compute per-game community score (with Bayesian-smoothed mapper prestige) & stratified Q0..Q3 tiers
    quality_out: dict[int, dict[str, Any]] = {}
    summary: dict[str, Any] = {"by_game": {}, "sft_total": 0}

    for sg, ids, gname in [(1, osu_train_ids, "osu_mania"), (0, q_train_ids, "quaver")]:
        if sg == 1:
            r_fav = zscore_rank([raw_info[i]["log_fav_yr"] for i in ids])
            r_fr = zscore_rank([raw_info[i]["fav_rate"] for i in ids])
            r_play = zscore_rank([raw_info[i]["log_play_yr"] for i in ids])
            r_pass = zscore_rank([raw_info[i]["pass_rate"] for i in ids])
            base_comm = 0.45 * r_fav + 0.25 * r_fr + 0.20 * r_play + 0.10 * r_pass
        else:
            r_play = zscore_rank([raw_info[i]["log_play_yr"] for i in ids])
            r_pass = zscore_rank([raw_info[i]["pass_rate"] for i in ids])
            base_comm = 0.72 * r_play + 0.28 * r_pass

        # Bayesian-smoothed mapper prestige (m=5 prior weight toward 0.50 mean)
        cre_scores: dict[str, list[float]] = defaultdict(list)
        for i, sc in zip(ids, base_comm):
            cre_scores[raw_info[i]["creator_key"]].append(float(sc))
        cre_prestige = {
            ck: (sum(vs) + 5.0 * 0.5) / (len(vs) + 5.0)
            for ck, vs in cre_scores.items()
        }
        r_prestige = zscore_rank([cre_prestige[raw_info[i]["creator_key"]] for i in ids])
        comm_score = 0.80 * base_comm + 0.20 * r_prestige

        craft_rank = zscore_rank([raw_info[i]["craft_score"] for i in ids])
        composite = 0.60 * comm_score + 0.40 * craft_rank

        # Stratify Q0..Q3 within coarse difficulty bands so SFT covers 1*..30* evenly!
        band_indices: dict[int, list[int]] = defaultdict(list)
        for k, mid in enumerate(ids):
            band_indices[diff_band(raw_info[mid]["diff"])].append(k)

        tiers = np.zeros(len(ids), dtype=np.int64)
        for b_id, k_list in band_indices.items():
            b_scores = composite[k_list]
            q25, q55, q80 = np.quantile(b_scores, [0.25, 0.55, 0.80])
            for k in k_list:
                sc = composite[k]
                if sc >= q80:
                    tiers[k] = 3
                elif sc >= q55:
                    tiers[k] = 2
                elif sc >= q25:
                    tiers[k] = 1
                else:
                    tiers[k] = 0

        tier_counts = {int(t): int((tiers == t).sum()) for t in range(4)}
        sft_cnt = tier_counts[3]
        summary["sft_total"] += sft_cnt
        for k, mid in enumerate(ids):
            t_val = int(tiers[k])
            quality_out[mid] = {
                "quality_tier": t_val,
                "is_sft": bool(t_val == 3),
                "quality_score": round(float(composite[k]), 4),
                "community_score": round(float(comm_score[k]), 4),
                "craft_score": round(float(craft_rank[k]), 4),
                "fav_count": int(raw_info[mid]["fav_count"]),
                "play_count": int(raw_info[mid]["play_count"]),
            }

        # Top 10 showcase examples for inspection
        top_k = np.argsort(-composite)[:10]
        top_examples = []
        for k in top_k:
            mid = ids[int(k)]
            c = charts[mid]
            top_examples.append({
                "map_id": mid,
                "song_key": c.get("song_key", ""),
                "diff": round(float(c["diff"]), 2),
                "year": int(c.get("year", 0)),
                "fav_count": int(raw_info[mid]["fav_count"]),
                "play_count": int(raw_info[mid]["play_count"]),
                "quality_score": round(float(composite[k]), 4),
                "motif": round(float(raw_info[mid]["motif_score"]), 3),
            })

        summary["by_game"][gname] = {
            "total": len(ids),
            "tier_counts": tier_counts,
            "sft_pct": round(sft_cnt / max(1, len(ids)) * 100.0, 2),
            "top_10": top_examples,
        }
        print(f"  [{gname}] total={len(ids)} | tiers={tier_counts} | SFT(Q3)={sft_cnt} ({sft_cnt/len(ids)*100:.1f}%)", flush=True)

    # Held-out validation charts get neutral Q3 evaluation tag (not part of train ranking)
    for mid in val_ids:
        quality_out[mid] = {
            "quality_tier": 3,
            "is_sft": False,
            "quality_score": 0.0,
            "community_score": 0.0,
            "craft_score": 0.0,
            "fav_count": 0,
            "play_count": 0,
        }

    sft_ids = [mid for mid in train_ids if quality_out[mid]["is_sft"]]
    payload = {
        "quality_by_id": quality_out,
        "sft_train_ids": sft_ids,
        "summary": summary,
    }
    torch.save(payload, OUT_QUALITY_PT)
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_QUALITY_PT} ({len(sft_ids)} SFT charts) and {OUT_SUMMARY_JSON} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
