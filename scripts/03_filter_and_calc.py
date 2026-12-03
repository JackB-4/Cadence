"""Step 3: Verify pure-Python Quaver.API difficulty port across all ingested maps,
filter SV gimmicks / snap anomalies / length / difficulty, compute 4K style descriptors,
and prune orphaned audio files whose maps were all filtered out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from common import AUDIO_DIR, CATALOG_DB, CHARTS_DIR, DATA_DIR, MAX_DIFF, MAX_LENGTH_MS, MIN_DIFF, MIN_LENGTH_MS, open_db
from tools.quaver_diff import calculate_difficulty, compute_chart_metrics, parse_qua

# SV gimmick & timing hygiene thresholds
MAX_SVS = 30
MAX_SVS_PER_MIN = 15.0
MIN_SV_MULT = 0.25
MAX_SV_MULT = 3.0
MIN_SNAP_RATE = 0.92
MIN_BPM = 40.0
MAX_BPM = 400.0
MAX_BEATS = 512


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prune-filtered", action="store_true", help="Delete .qua/.opus files for filtered-out maps")
    args = parser.parse_args()

    conn = open_db(CATALOG_DB)
    rows = conn.execute(
        """
        SELECT map_id, mapset_id, difficulty_name, api_difficulty_rating, qua_relpath, audio_relpath, audio_duration_s
        FROM maps
        WHERE is_candidate = 1 AND qua_status = 'ok'
        ORDER BY map_id ASC
        """
    ).fetchall()

    print(f"Analyzing & verifying {len(rows)} ingested candidate maps...")

    diff_errors: list[tuple[float, int, float, float, str]] = []
    reason_counts: dict[str, int] = {}
    kept_count = 0

    for row in tqdm(rows, desc="Filter & DiffCalc", unit="map"):
        mid = row["map_id"]
        qpath = DATA_DIR / row["qua_relpath"]
        apath = DATA_DIR / row["audio_relpath"] if row["audio_relpath"] else None

        if not qpath.exists() or apath is None or not apath.exists():
            reason = "missing_files"
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            conn.execute(
                "UPDATE maps SET filter_status='filtered', filter_reason=? WHERE map_id=?",
                (reason, mid),
            )
            continue

        try:
            qua = parse_qua(qpath)
            calc_diff = calculate_difficulty(qua, rate=1.0)
            metrics = compute_chart_metrics(qua)
        except Exception as exc:
            reason = f"parse_err"
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            conn.execute(
                "UPDATE maps SET filter_status='filtered', filter_reason=? WHERE map_id=?",
                (f"{reason}:{str(exc)[:60]}", mid),
            )
            continue

        api_diff = float(row["api_difficulty_rating"] or 0.0)
        d_err = abs(calc_diff - api_diff)
        diff_errors.append((d_err, mid, calc_diff, api_diff, row["difficulty_name"] or ""))

        reason = None
        if not metrics.get("valid"):
            reason = metrics.get("reason", "invalid")
        elif qua.key_count != 4:
            reason = f"mode_{qua.mode}"
        elif calc_diff < MIN_DIFF or calc_diff > MAX_DIFF:
            reason = "diff_out_of_range"
        elif metrics["active_length_ms"] < MIN_LENGTH_MS or metrics["active_length_ms"] > MAX_LENGTH_MS:
            reason = "active_length_out_of_range"
        elif (row["audio_duration_s"] or 0.0) > 255.0:
            reason = "audio_over_4m15s"
        elif metrics["min_bpm"] < MIN_BPM or metrics["max_bpm"] > MAX_BPM:
            reason = "extreme_bpm"
        elif metrics["num_svs"] > MAX_SVS:
            reason = "sv_gimmick_count"
        elif metrics["svs_per_min"] > MAX_SVS_PER_MIN:
            reason = "sv_gimmick_density"
        elif metrics["min_sv"] <= MIN_SV_MULT or metrics["max_sv"] >= MAX_SV_MULT:
            reason = "sv_gimmick_extreme_mult"
        elif metrics["snap_rate"] < MIN_SNAP_RATE:
            reason = "off_grid_low_snap"

        if reason is not None:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            f_status = "filtered"
        else:
            kept_count += 1
            f_status = "kept"

        conn.execute(
            """
            UPDATE maps
            SET filter_status = ?,
                filter_reason = ?,
                calc_difficulty_rating = ?,
                diff_error = ?,
                num_svs = ?,
                svs_per_min = ?,
                min_sv = ?,
                max_sv = ?,
                snap_rate = ?,
                active_length_ms = ?,
                num_beats = ?,
                style_json = ?
            WHERE map_id = ?
            """,
            (
                f_status,
                reason,
                calc_diff,
                d_err,
                metrics.get("num_svs"),
                metrics.get("svs_per_min"),
                metrics.get("min_sv"),
                metrics.get("max_sv"),
                metrics.get("snap_rate"),
                metrics.get("active_length_ms"),
                metrics.get("num_beats"),
                json.dumps(metrics["style"]) if "style" in metrics else None,
                mid,
            ),
        )

    conn.commit()

    # Optional pruning of orphaned .qua and .opus files
    pruned_qua = 0
    pruned_audio = 0
    if args.prune_filtered:
        kept_audios = {
            r["audio_relpath"]
            for r in conn.execute("SELECT DISTINCT audio_relpath FROM maps WHERE filter_status='kept' AND audio_relpath IS NOT NULL")
        }
        kept_quas = {
            r["qua_relpath"]
            for r in conn.execute("SELECT qua_relpath FROM maps WHERE filter_status='kept' AND qua_relpath IS NOT NULL")
        }
        for p in list(CHARTS_DIR.rglob("*.qua")):
            rel = p.relative_to(DATA_DIR).as_posix()
            if rel not in kept_quas:
                p.unlink(missing_ok=True)
                pruned_qua += 1
        for d in list(CHARTS_DIR.iterdir()):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        for p in list(AUDIO_DIR.glob("*.opus")):
            rel = p.relative_to(DATA_DIR).as_posix()
            if rel not in kept_audios:
                p.unlink(missing_ok=True)
                pruned_audio += 1

    kept_sets = conn.execute(
        "SELECT COUNT(DISTINCT mapset_id) FROM maps WHERE filter_status='kept'"
    ).fetchone()[0]
    kept_audios_n = conn.execute(
        "SELECT COUNT(DISTINCT audio_relpath) FROM maps WHERE filter_status='kept'"
    ).fetchone()[0]
    conn.close()

    # Print verification report
    diff_errors.sort(reverse=True)
    exact_1e3 = sum(1 for e in diff_errors if e[0] < 1e-3)
    exact_1e2 = sum(1 for e in diff_errors if e[0] < 1e-2)
    med_err = diff_errors[len(diff_errors) // 2][0] if diff_errors else 0.0
    max_err = diff_errors[0][0] if diff_errors else 0.0

    print("\n=== Pure-Python Quaver.API DiffCalc Verification ===")
    print(f"Maps verified:      {len(diff_errors)}")
    print(f"Within < 0.001:     {exact_1e3}/{len(diff_errors)} ({100*exact_1e3/max(1,len(diff_errors)):.2f}%)")
    print(f"Within < 0.01:      {exact_1e2}/{len(diff_errors)} ({100*exact_1e2/max(1,len(diff_errors)):.2f}%)")
    print(f"Median abs error:   {med_err:.6f}")
    print(f"Max abs error:      {max_err:.6f}")
    if diff_errors and diff_errors[0][0] >= 0.01:
        print("Top 5 largest discrepancies:")
        for e, mid, cd, ad, dn in diff_errors[:5]:
            print(f"  map_id={mid} calc={cd:.5f} api={ad:.5f} err={e:.5f} ({dn})")

    print("\n=== Filtering Summary ===")
    print(f"Kept clean 4K Ranked charts: {kept_count} across {kept_sets} mapsets ({kept_audios_n} unique Opus files)")
    print("Filtered out breakdown:")
    for k, v in sorted(reason_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s}: {v}")
    if args.prune_filtered:
        print(f"Pruned orphaned files: {pruned_qua} .qua, {pruned_audio} .opus")

    audio_gb = dir_size_bytes(AUDIO_DIR) / 1e9
    qua_gb = dir_size_bytes(CHARTS_DIR) / 1e9
    total_gb = dir_size_bytes(PROJECT_ROOT) / 1e9
    print("\n=== Current Disk Footprint ===")
    print(f"audio_opus/:   {audio_gb:.2f} GB")
    print(f"charts_qua/:   {qua_gb:.2f} GB")
    print(f"Total folder:  {total_gb:.2f} GB")


if __name__ == "__main__":
    main()
