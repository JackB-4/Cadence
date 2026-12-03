"""Step 2A: Stream-download the 4 Google Drive 'All Ranked 4K' zips one at a time,
unpack matching candidate 4K Ranked maps -> 96 kbps Opus + .qua, and delete each zip immediately.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from common import (
    CATALOG_DB,
    TMP_DIR,
    commit_ingest_results,
    ensure_dirs,
    extract_candidates_from_qp_bytes,
    load_candidate_lookup,
    open_db,
)

DRIVE_PARTS = [
    ("drive_part1", "1nY_-ClGyb9s26zAEHsepnS34MdD8_E6f", "4K_Ranked_Part_1.zip"),
    ("drive_part2", "1-Lp7D-YIehW5ShyYzPhi2hBGBzUDWUWz", "4K_Ranked_Part_2.zip"),
    ("drive_part3", "1sysv_vAhw2CMdQaAC54NePz74LkyJWv8", "4K_Ranked_Part_3.zip"),
    ("drive_part4", "1tCdqBYUL0o1efZktCvK7zWehp5C_Ya9K", "4K_Ranked_Part_4.zip"),
]

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"


def resolve_drive_download_url(session: requests.Session, file_id: str) -> tuple[str, dict[str, str]]:
    base = "https://drive.usercontent.google.com/download"
    r = session.get(base, params={"id": file_id, "export": "download"}, timeout=30)
    r.raise_for_status()
    params = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]+)"', r.text))
    if not params:
        params = {"id": file_id, "export": "download", "confirm": "t"}
    return base, params


def download_drive_zip(file_id: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": BROWSER_UA})

    for attempt in range(5):
        existing = dest.stat().st_size if dest.exists() else 0
        url, params = resolve_drive_download_url(session, file_id)
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with session.get(url, params=params, headers=headers, stream=True, timeout=(20, 60)) as r:
                if r.status_code == 416:
                    # Already fully downloaded
                    print(f"[{label}] Already complete ({existing / 1e9:.2f} GB).")
                    return
                r.raise_for_status()
                ct = (r.headers.get("Content-Type") or "").lower()
                if "text/html" in ct:
                    raise RuntimeError(f"Google Drive returned HTML instead of zip (quota/confirm issue): {r.text[:250]}")

                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    total = int(cr.split("/")[-1]) if "/" in cr else existing + int(r.headers.get("Content-Length", 0))
                    mode = "ab"
                else:
                    existing = 0
                    total = int(r.headers.get("Content-Length", 0))
                    mode = "wb"

                with open(dest, mode) as f, tqdm(
                    total=total or None,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"DL {label}",
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            final_size = dest.stat().st_size
            if total and final_size < total:
                print(f"[{label}] Partial download ({final_size}/{total}), retrying...")
                continue
            return
        except Exception as exc:
            print(f"[{label}] Attempt {attempt + 1}/5 failed: {exc}")
            time.sleep(5 * (attempt + 1))

    raise RuntimeError(f"Failed to download {label} after 5 attempts.")


def process_drive_zip(zip_path: Path, part_tag: str, workers: int) -> tuple[int, int]:
    conn = open_db(CATALOG_DB)
    lookup = load_candidate_lookup(conn)
    saved_total = 0
    err_total = 0

    with zipfile.ZipFile(zip_path, "r") as outer:
        qp_entries = [n for n in outer.namelist() if n.lower().endswith(".qp")]
        print(f"[{part_tag}] Found {len(qp_entries)} .qp files inside {zip_path.name}.")

        # Stream in batches so RAM stays modest while ffmpeg runs in parallel across workers
        batch_size = max(workers * 3, 16)
        pending_commits: list[dict] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            pbar = tqdm(total=len(qp_entries), desc=f"Ingest {part_tag}", unit="qp")
            idx = 0
            while idx < len(qp_entries):
                chunk_names = qp_entries[idx : idx + batch_size]
                idx += batch_size

                # Read .qp bytes sequentially from the outer zip (zipfile.ZipFile is not thread-safe)
                futures = []
                for qname in chunk_names:
                    try:
                        qbytes = outer.read(qname)
                    except Exception as exc:
                        err_total += 1
                        pbar.update(1)
                        continue
                    futures.append(
                        pool.submit(
                            extract_candidates_from_qp_bytes,
                            qbytes,
                            lookup,
                            part_tag,
                        )
                    )

                for fut in concurrent.futures.as_completed(futures):
                    res = fut.result()
                    pending_commits.append(res)
                    pbar.update(1)

                # Commit batch to SQLite & refresh in-memory status
                s, e = commit_ingest_results(conn, pending_commits)
                for res in pending_commits:
                    for m in res["saved_maps"]:
                        info = lookup["by_map_id"].get(m["map_id"])
                        if info is not None:
                            info["qua_status"] = "ok"
                    if res["errors"]:
                        for msg in res["errors"][:3]:
                            tqdm.write(f"  [warn] {msg}")
                pending_commits.clear()
                saved_total += s
                err_total += e
                pbar.set_postfix(maps=saved_total, errs=err_total)

            pbar.close()

    conn.execute(
        "INSERT OR REPLACE INTO ingest_state(key, value) VALUES (?, datetime('now'))",
        (f"done_{part_tag}",),
    )
    conn.commit()
    conn.close()
    return saved_total, err_total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--keep-zips", action="store_true", help="Do not delete downloaded 4.5GB zips")
    parser.add_argument("--parts", nargs="*", help="Optional subset e.g. drive_part1 drive_part2")
    args = parser.parse_args()

    ensure_dirs()
    conn = open_db(CATALOG_DB)
    done_keys = {
        r["key"] for r in conn.execute("SELECT key FROM ingest_state WHERE key LIKE 'done_drive_part%'")
    }
    conn.close()

    selected = [p for p in DRIVE_PARTS if not args.parts or p[0] in args.parts]

    for part_tag, file_id, fname in selected:
        if f"done_{part_tag}" in done_keys:
            print(f"[{part_tag}] Already completed, skipping.")
            continue

        zpath = TMP_DIR / fname
        print(f"\n=== Starting {part_tag} ({fname}) ===")
        download_drive_zip(file_id, zpath, part_tag)
        saved, errs = process_drive_zip(zpath, part_tag, workers=args.workers)
        print(f"[{part_tag}] Finished: saved {saved} candidate maps ({errs} warnings/errors).")

        if not args.keep_zips and zpath.exists():
            zpath.unlink()
            print(f"[{part_tag}] Deleted temporary zip {zpath.name} to keep disk low.")

    # Print overall post-Drive status
    conn = open_db(CATALOG_DB)
    r_m = conn.execute(
        """
        SELECT
            COUNT(*) AS total_cand,
            SUM(CASE WHEN qua_status = 'ok' THEN 1 ELSE 0 END) AS done_cand,
            SUM(CASE WHEN qua_status = 'ok' AND qua_md5_exact = 1 THEN 1 ELSE 0 END) AS exact_md5
        FROM maps WHERE is_candidate = 1
        """
    ).fetchone()
    r_ms = conn.execute(
        """
        SELECT
            COUNT(*) AS total_ms,
            SUM(CASE WHEN ingest_status = 'ok' THEN 1 ELSE 0 END) AS done_ms,
            SUM(CASE WHEN ingest_status = 'partial' THEN 1 ELSE 0 END) AS partial_ms,
            SUM(CASE WHEN ingest_status = 'pending' THEN 1 ELSE 0 END) AS pending_ms
        FROM mapsets WHERE is_candidate = 1
        """
    ).fetchone()
    conn.close()

    print("\n=== Post-Drive Ingest Summary ===")
    print(f"Candidate maps ingested:    {r_m['done_cand']} / {r_m['total_cand']} (exact md5: {r_m['exact_md5']})")
    print(f"Candidate mapsets:          ok={r_ms['done_ms']}, partial={r_ms['partial_ms']}, pending={r_ms['pending_ms']} (total {r_ms['total_ms']})")


if __name__ == "__main__":
    main()
