"""Step 2B (Download Watcher): Watches the T3 Preview browser download folder,
ingests every completed .qp archive into data/charts_qua + data/audio_opus (96 kbps Opus)
using parallel ffmpeg workers, deletes each temp file immediately, and exits when the
sentinel file ('DONE') appears or all pending candidate mapsets are ingested.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
import zipfile
from pathlib import Path

from common import (
    CATALOG_DB,
    commit_ingest_results,
    extract_candidates_from_qp_bytes,
    load_candidate_lookup,
    open_db,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    parser.add_argument("--idle-timeout", type=float, default=180.0)
    args = parser.parse_args()

    conn = open_db(CATALOG_DB)
    lookup = load_candidate_lookup(conn)
    pending_sets = {
        r["mapset_id"]
        for r in conn.execute(
            "SELECT DISTINCT mapset_id FROM maps WHERE is_candidate=1 AND qua_status!='ok'"
        ).fetchall()
    }
    print(f"WATCHER_READY dir={args.watch_dir} pending_sets={len(pending_sets)}", flush=True)

    seen_files: set[str] = set()
    saved_total = 0
    err_total = 0
    processed_qps = 0
    sentinel_seen = False
    last_activity = time.monotonic()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        in_flight: dict[concurrent.futures.Future, Path] = {}

        def drain(wait_all: bool = False) -> None:
            nonlocal saved_total, err_total, processed_qps
            done = [f for f in list(in_flight) if wait_all or f.done()]
            if not done:
                return
            batch = []
            for f in done:
                fpath = in_flight.pop(f)
                try:
                    res = f.result()
                    batch.append(res)
                    processed_qps += 1
                    if res["errors"]:
                        for msg in res["errors"][:3]:
                            print(f"  [warn {fpath.name}] {msg}", flush=True)
                except Exception as exc:
                    err_total += 1
                    print(f"  [worker-err {fpath.name}] {exc}", flush=True)
                finally:
                    fpath.unlink(missing_ok=True)
            if batch:
                s, e = commit_ingest_results(conn, batch)
                for res in batch:
                    for m in res["saved_maps"]:
                        info = lookup["by_map_id"].get(m["map_id"])
                        if info is not None:
                            info["qua_status"] = "ok"
                        pending_sets.discard(m["mapset_id"])
                saved_total += s
                err_total += e
                if processed_qps == 1 or processed_qps % 15 == 0:
                    print(
                        f"[watch] processed={processed_qps} qps, saved_maps={saved_total}, "
                        f"remaining_sets={len(pending_sets)}, errs={err_total}",
                        flush=True,
                    )

        while True:
            drain(wait_all=False)
            if args.watch_dir.exists():
                for p in list(args.watch_dir.iterdir()):
                    if not p.is_file():
                        continue
                    key = str(p)
                    if key in seen_files:
                        continue
                    if p.name.endswith(".crdownload") or p.name.endswith(".tmp"):
                        continue

                    try:
                        size = p.stat().st_size
                    except OSError:
                        continue
                    if size == 0:
                        continue

                    # Check sentinel ("DONE" blob downloaded when browser finishes loop)
                    if size <= 32:
                        try:
                            raw = p.read_bytes()
                            if raw.strip().startswith(b"QUAVER_TOPUP_DONE"):
                                print(f"[watch] Sentinel received: {raw.decode('utf-8', errors='ignore').strip()}", flush=True)
                                p.unlink(missing_ok=True)
                                seen_files.add(key)
                                sentinel_seen = True
                                continue
                        except OSError:
                            continue

                    # Verify complete ZIP before submitting (ensures browser finished writing)
                    try:
                        with open(p, "rb") as fh:
                            magic = fh.read(2)
                        if magic != b"PK":
                            continue
                        with zipfile.ZipFile(p, "r") as ztest:
                            _ = ztest.namelist()
                        qp_bytes = p.read_bytes()
                    except (OSError, zipfile.BadZipFile):
                        # Might still be flushing; retry next poll
                        continue

                    seen_files.add(key)
                    last_activity = time.monotonic()
                    fut = pool.submit(extract_candidates_from_qp_bytes, qp_bytes, lookup, "quaver_web")
                    in_flight[fut] = p

            if sentinel_seen and not in_flight:
                break
            if len(pending_sets) == 0 and not in_flight:
                break
            if time.monotonic() - last_activity > args.idle_timeout and not in_flight:
                print(f"[watch] Idle timeout ({args.idle_timeout}s) reached, finalizing.", flush=True)
                break
            time.sleep(0.25)

        drain(wait_all=True)

    conn.execute(
        "INSERT OR REPLACE INTO ingest_state(key, value) VALUES ('done_topup_quaver', datetime('now'))"
    )
    conn.commit()
    r_m = conn.execute(
        """
        SELECT COUNT(*) AS total_c,
               SUM(CASE WHEN qua_status = 'ok' THEN 1 ELSE 0 END) AS ok_c,
               SUM(CASE WHEN qua_status = 'ok' AND qua_md5_exact = 1 THEN 1 ELSE 0 END) AS exact_c
        FROM maps WHERE is_candidate = 1
        """
    ).fetchone()
    conn.close()

    print("\n=== Browser Top-Up Complete ===", flush=True)
    print(f"Processed .qp files: {processed_qps}, saved maps: {saved_total}, errs: {err_total}", flush=True)
    print(f"Candidate maps ingested: {r_m['ok_c']} / {r_m['total_c']} (exact MD5: {r_m['exact_c']})", flush=True)


if __name__ == "__main__":
    main()
