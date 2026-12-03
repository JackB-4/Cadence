"""Step 2B: Headless, fast, polite logged-in top-up for candidate 4K Ranked mapsets
missing after the Google Drive bulk ingest.

Usage:
  python scripts/02b_topup_quaver.py --cookie-file <path_to_cookie_file>

Also fetches exact latest .qua files from the public api.quavergame.com/d/web/map/:id
for any maps that had non-exact MD5 matches from the older Drive pack.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import time
from pathlib import Path

import requests
from tqdm import tqdm

from common import (
    CATALOG_DB,
    DATA_DIR,
    USER_AGENT,
    commit_ingest_results,
    extract_candidates_from_qp_bytes,
    load_candidate_lookup,
    open_db,
)

WEB_DOWNLOAD_URL = "https://quavergame.com/download/mapset/{mapset_id}"
PUBLIC_QUA_URL = "https://api.quavergame.com/d/web/map/{map_id}"


def load_cookie_header(cookie_file: Path) -> str:
    raw = cookie_file.read_text(encoding="utf-8", errors="ignore").strip()
    if raw.lower().startswith("cookie:"):
        raw = raw.split(":", 1)[1].strip()
    raw = raw.replace("\r", "").replace("\n", "").strip()
    if raw and "=" not in raw:
        raw = f"qweb-session={raw}"
    return raw


def build_session(cookie_header: str) -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
            "Referer": "https://quavergame.com/maps",
            "Cookie": cookie_header,
        }
    )
    return s


def download_qp(session: requests.Session, mapset_id: int) -> tuple[bytes | None, str]:
    url = WEB_DOWNLOAD_URL.format(mapset_id=mapset_id)
    for attempt in range(4):
        try:
            r = session.get(url, timeout=(15, 60), allow_redirects=True)
            if "/login" in r.url:
                return None, "AUTH_FAILED_LOGIN_REDIRECT"
            if r.status_code == 429:
                wait = 15 * (attempt + 1)
                tqdm.write(f"[429] rate-limited on mapset {mapset_id}, sleeping {wait}s...")
                time.sleep(wait)
                continue
            if r.status_code == 404:
                return None, "404_NOT_FOUND"
            r.raise_for_status()
            data = r.content
            if len(data) < 256 or not data[:2] == b"PK":
                ct = r.headers.get("Content-Type", "")
                return None, f"NOT_A_ZIP (ct={ct}, len={len(data)})"
            return data, ""
        except Exception as exc:
            time.sleep(3 * (attempt + 1))
            if attempt == 3:
                return None, str(exc)[:180]
    return None, "MAX_RETRIES"


def refresh_non_exact_quas(conn) -> int:
    """Update any .qua whose MD5 didn't match the live API using the public /d/web/map/:id endpoint."""
    rows = conn.execute(
        """
        SELECT map_id, mapset_id, md5, qua_relpath
        FROM maps
        WHERE is_candidate = 1 AND qua_status = 'ok' AND qua_md5_exact = 0
        """
    ).fetchall()
    if not rows:
        return 0
    print(f"Refreshing {len(rows)} .qua files with non-exact MD5 via public API...")
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    updated = 0
    for row in tqdm(rows, desc="Refresh .qua", unit="map"):
        mid = row["map_id"]
        try:
            r = sess.get(PUBLIC_QUA_URL.format(map_id=mid), timeout=20)
            if r.status_code == 200 and len(r.content) > 100:
                new_md5 = hashlib.md5(r.content).hexdigest().lower()
                qpath = DATA_DIR / row["qua_relpath"]
                qpath.write_bytes(r.content)
                exact = 1 if (row["md5"] and new_md5 == row["md5"].lower()) else 0
                conn.execute(
                    "UPDATE maps SET qua_md5_exact = ? WHERE map_id = ?",
                    (exact, mid),
                )
                updated += 1
        except Exception:
            pass
        time.sleep(0.35)
    conn.commit()
    return updated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cookie-file", type=Path, required=True)
    parser.add_argument("--delay", type=float, default=0.75, help="Seconds between mapset downloads")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for testing")
    args = parser.parse_args()

    cookie_header = load_cookie_header(args.cookie_file)
    if not cookie_header:
        raise SystemExit("Cookie file is empty.")

    conn = open_db(CATALOG_DB)
    missing_rows = conn.execute(
        """
        SELECT DISTINCT m.mapset_id
        FROM maps m
        WHERE m.is_candidate = 1 AND m.qua_status != 'ok'
        ORDER BY m.mapset_id ASC
        """
    ).fetchall()
    missing_ids = [r["mapset_id"] for r in missing_rows]
    if args.limit > 0:
        missing_ids = missing_ids[: args.limit]

    print(f"Found {len(missing_ids)} candidate mapsets needing logged-in top-up.")
    if not missing_ids:
        refresh_non_exact_quas(conn)
        conn.close()
        return

    session = build_session(cookie_header)
    lookup = load_candidate_lookup(conn)

    # Probe first mapset synchronously to verify cookie works before launching pool
    first_id = missing_ids[0]
    first_bytes, err = download_qp(session, first_id)
    if err == "AUTH_FAILED_LOGIN_REDIRECT":
        raise SystemExit("ERROR: Quaver redirected to /login — session cookie is invalid or expired.")
    if first_bytes is None:
        print(f"[warn] First mapset {first_id} returned: {err}; continuing...")

    saved_total = 0
    err_total = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pbar = tqdm(total=len(missing_ids), desc="Top-up Quaver", unit="set")
        futures: dict[concurrent.futures.Future, int] = {}

        def drain_done(wait_all: bool = False) -> None:
            nonlocal saved_total, err_total
            done = [f for f in list(futures) if wait_all or f.done()]
            if not done:
                return
            batch = []
            for f in done:
                msid = futures.pop(f)
                res = f.result()
                batch.append(res)
                if res["errors"]:
                    for msg in res["errors"][:2]:
                        tqdm.write(f"  [warn set {msid}] {msg}")
            s, e = commit_ingest_results(conn, batch)
            saved_total += s
            err_total += e
            pbar.set_postfix(maps=saved_total, errs=err_total)

        for idx, msid in enumerate(missing_ids):
            t0 = time.monotonic()
            if idx == 0:
                qp_bytes, dl_err = first_bytes, err
            else:
                qp_bytes, dl_err = download_qp(session, msid)

            if dl_err == "AUTH_FAILED_LOGIN_REDIRECT":
                tqdm.write("ERROR: Session expired mid-run! Stopping cleanly (all progress saved).")
                break

            if qp_bytes is None:
                err_total += 1
                conn.execute(
                    "UPDATE mapsets SET ingest_status = 'error', ingest_note = ? WHERE mapset_id = ?",
                    (dl_err, msid),
                )
                conn.commit()
                tqdm.write(f"  [dl-err set {msid}] {dl_err}")
            else:
                fut = pool.submit(
                    extract_candidates_from_qp_bytes,
                    qp_bytes,
                    lookup,
                    "quaver_web",
                    msid,
                )
                futures[fut] = msid

            pbar.update(1)
            drain_done(wait_all=False)
            while len(futures) >= args.workers * 2:
                time.sleep(0.1)
                drain_done(wait_all=False)

            elapsed = time.monotonic() - t0
            if idx > 0 and elapsed < args.delay:
                time.sleep(args.delay - elapsed)

        drain_done(wait_all=True)
        pbar.close()

    refreshed = refresh_non_exact_quas(conn)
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

    print("\n=== Post-Top-Up Summary ===")
    print(f"Candidate maps ingested: {r_m['ok_c']} / {r_m['total_c']} (exact MD5: {r_m['exact_c']})")
    print(f"Non-exact .qua refreshed via public API: {refreshed}")
    print(f"This run: saved {saved_total} maps, {err_total} errors.")


if __name__ == "__main__":
    main()
