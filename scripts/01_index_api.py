"""Step 1: Index all 4K Ranked mapsets from Quaver API v2 into data/catalog.sqlite."""
from __future__ import annotations

import time
import requests
from tqdm import tqdm

from common import (
    CATALOG_DB,
    MAX_DIFF,
    MAX_LENGTH_MS,
    MIN_DIFF,
    MIN_LENGTH_MS,
    USER_AGENT,
    is_candidate_map,
    open_db,
)

SEARCH_URL = "https://api.quavergame.com/v2/mapset/search"
PAGE_LIMIT = 50
MIN_INTERVAL_S = 0.72  # ~83 req/min (safely under Quaver's 100 req/min limit)


def fetch_page(session: requests.Session, page: int) -> dict:
    for attempt in range(5):
        resp = session.get(
            SEARCH_URL,
            params={"mode": 1, "status": 2, "limit": PAGE_LIMIT, "page": page},
            timeout=20,
        )
        if resp.status_code == 429:
            wait = 10 * (attempt + 1)
            print(f"[429 rate-limit] sleeping {wait}s on page {page}...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Failed to fetch page {page} after retries")


def main() -> None:
    conn = open_db(CATALOG_DB)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    first = fetch_page(session, 0)
    total = int(first.get("total", 0))
    total_pages = (total + PAGE_LIMIT - 1) // PAGE_LIMIT
    print(f"Quaver API v2 reports {total} 4K Ranked mapsets across {total_pages} pages.")

    seen_mapsets = 0
    seen_maps = 0
    cand_mapsets = 0
    cand_maps = 0

    def upsert_mapsets(mapsets: list[dict]) -> None:
        nonlocal seen_mapsets, seen_maps, cand_mapsets, cand_maps
        for ms in mapsets:
            msid = int(ms["id"])
            maps_list = ms.get("maps") or []
            ms_has_cand = any(is_candidate_map(m) for m in maps_list)

            seen_mapsets += 1
            if ms_has_cand:
                cand_mapsets += 1

            conn.execute(
                """
                INSERT INTO mapsets (
                    mapset_id, package_md5, creator_id, creator_username,
                    artist, title, source, tags, date_submitted, date_last_updated,
                    is_candidate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mapset_id) DO UPDATE SET
                    package_md5 = excluded.package_md5,
                    creator_id = excluded.creator_id,
                    creator_username = excluded.creator_username,
                    artist = excluded.artist,
                    title = excluded.title,
                    source = excluded.source,
                    tags = excluded.tags,
                    date_submitted = excluded.date_submitted,
                    date_last_updated = excluded.date_last_updated,
                    is_candidate = excluded.is_candidate
                """,
                (
                    msid,
                    ms.get("package_md5"),
                    ms.get("creator_id"),
                    ms.get("creator_username"),
                    ms.get("artist"),
                    ms.get("title"),
                    ms.get("source"),
                    ms.get("tags"),
                    ms.get("date_submitted"),
                    ms.get("date_last_updated"),
                    1 if ms_has_cand else 0,
                ),
            )

            for m in maps_list:
                if m.get("game_mode") != 1 or m.get("ranked_status") != 2:
                    continue
                mid = int(m["id"])
                is_cand = 1 if is_candidate_map(m) else 0
                seen_maps += 1
                cand_maps += is_cand

                conn.execute(
                    """
                    INSERT INTO maps (
                        map_id, mapset_id, md5, alternative_md5,
                        creator_id, creator_username, game_mode, ranked_status,
                        difficulty_name, length_ms, bpm, api_difficulty_rating,
                        count_normal, count_long, ln_pct,
                        play_count, fail_count, play_attempts, is_candidate
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(map_id) DO UPDATE SET
                        md5 = excluded.md5,
                        alternative_md5 = excluded.alternative_md5,
                        difficulty_name = excluded.difficulty_name,
                        length_ms = excluded.length_ms,
                        bpm = excluded.bpm,
                        api_difficulty_rating = excluded.api_difficulty_rating,
                        count_normal = excluded.count_normal,
                        count_long = excluded.count_long,
                        ln_pct = excluded.ln_pct,
                        play_count = excluded.play_count,
                        fail_count = excluded.fail_count,
                        play_attempts = excluded.play_attempts,
                        is_candidate = excluded.is_candidate
                    """,
                    (
                        mid,
                        msid,
                        m.get("md5"),
                        m.get("alternative_md5"),
                        m.get("creator_id"),
                        m.get("creator_username"),
                        m.get("game_mode"),
                        m.get("ranked_status"),
                        m.get("difficulty_name"),
                        m.get("length"),
                        m.get("bpm"),
                        m.get("difficulty_rating"),
                        m.get("count_hitobject_normal"),
                        m.get("count_hitobject_long"),
                        m.get("long_note_percentage"),
                        m.get("play_count"),
                        m.get("fail_count"),
                        m.get("play_attempts"),
                        is_cand,
                    ),
                )

    upsert_mapsets(first.get("mapsets") or [])
    conn.commit()

    pbar = tqdm(range(1, total_pages), desc="Indexing API v2", unit="page")
    for page in pbar:
        t0 = time.monotonic()
        data = fetch_page(session, page)
        batch = data.get("mapsets") or []
        if not batch:
            break
        upsert_mapsets(batch)
        conn.commit()
        pbar.set_postfix(sets=cand_mapsets, maps=cand_maps)
        elapsed = time.monotonic() - t0
        if elapsed < MIN_INTERVAL_S:
            time.sleep(MIN_INTERVAL_S - elapsed)

    # Final exact DB summary
    row_ms = conn.execute(
        "SELECT COUNT(*) AS all_ms, SUM(is_candidate) AS cand_ms FROM mapsets"
    ).fetchone()
    row_m = conn.execute(
        "SELECT COUNT(*) AS all_m, SUM(is_candidate) AS cand_m FROM maps"
    ).fetchone()
    conn.execute(
        "INSERT OR REPLACE INTO ingest_state(key, value) VALUES ('api_indexed_at', datetime('now'))"
    )
    conn.commit()
    conn.close()

    print("\n=== API Index Summary ===")
    print(f"Total 4K Ranked mapsets indexed:     {row_ms['all_ms']}")
    print(f"Candidate mapsets (30s..4m, <=30d):  {row_ms['cand_ms']}")
    print(f"Total 4K Ranked charts indexed:      {row_m['all_m']}")
    print(f"Candidate 4K Ranked charts:          {row_m['cand_m']}")
    print(f"Filters: {MIN_LENGTH_MS/1000:.0f}s <= len <= {MAX_LENGTH_MS/1000:.0f}s, {MIN_DIFF} <= diff <= {MAX_DIFF}")


if __name__ == "__main__":
    main()
