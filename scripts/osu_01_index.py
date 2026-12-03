"""Step Osu-1: Index all osu!mania 4K Ranked beatmapsets (2016-2026) via catboy.best / osu.direct API
into data\osu_mania\osu_catalog.sqlite, flagging any normalized (artist, title)
overlap with our held-out 215 Quaver validation songs to guarantee 0% train/val leakage.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))

OSU_ROOT = PROJECT_ROOT / "data" / "osu_mania"
OSU_DB = OSU_ROOT / "osu_catalog.sqlite"
QUAVER_CHARTS_PT = PROJECT_ROOT / "data" / "processed" / "charts_4k.pt"

_RE_NORM = re.compile(r"[^a-z0-9]+")


def norm_song_key(artist: str | None, title: str | None) -> str:
    a = _RE_NORM.sub("", (artist or "").lower())
    t = _RE_NORM.sub("", (title or "").lower())
    return f"{a}__{t}"


def open_osu_db(db_path: Path = OSU_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS osu_mapsets (
            set_id INTEGER PRIMARY KEY,
            artist TEXT,
            title TEXT,
            creator TEXT,
            user_id INTEGER,
            ranked_date TEXT,
            ranked_year INTEGER,
            bpm REAL,
            num_4k_candidates INTEGER,
            song_key TEXT,
            is_val_overlap INTEGER DEFAULT 0,
            download_status TEXT DEFAULT 'pending',
            download_source TEXT,
            download_note TEXT
        );

        CREATE TABLE IF NOT EXISTS osu_maps (
            beatmap_id INTEGER PRIMARY KEY,
            set_id INTEGER NOT NULL,
            version TEXT,
            creator TEXT,
            user_id INTEGER,
            total_length_s REAL,
            hit_length_s REAL,
            bpm REAL,
            osu_star_rating REAL,
            checksum TEXT,
            osu_relpath TEXT,
            audio_key TEXT,
            audio_ext TEXT,
            audio_duration_s REAL,
            embed_status TEXT DEFAULT 'pending',
            filter_status TEXT DEFAULT 'pending',
            filter_reason TEXT,
            calc_difficulty_rating REAL,
            num_svs INTEGER,
            svs_per_min REAL,
            min_sv REAL,
            max_sv REAL,
            snap_rate REAL,
            active_length_ms INTEGER,
            num_beats INTEGER,
            style_json TEXT,
            FOREIGN KEY (set_id) REFERENCES osu_mapsets(set_id)
        );
        CREATE INDEX IF NOT EXISTS idx_osu_sets_status ON osu_mapsets(download_status, is_val_overlap);
        CREATE INDEX IF NOT EXISTS idx_osu_maps_filter ON osu_maps(filter_status, embed_status);
        CREATE INDEX IF NOT EXISTS idx_osu_maps_set ON osu_maps(set_id);
        """
    )
    return conn


def load_quaver_val_song_keys() -> set[str]:
    blob = torch.load(QUAVER_CHARTS_PT, map_location="cpu", weights_only=False)
    val_keys: set[str] = set()
    for mid in blob["val_ids"]:
        sk = blob["charts"][mid].get("song_key", "")
        if sk and sk != "__":
            val_keys.add(sk)
    return val_keys


def fetch_json_retry(url: str, retries: int = 5) -> tuple[Any, dict[str, str]]:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 QuaverMapGen/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8")), dict(r.headers)
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429:
                wait = min(30.0, 2.5 * (attempt + 1))
                print(f"  [429] rate-limited on {url[:60]}... sleeping {wait:.1f}s", flush=True)
                time.sleep(wait)
            elif e.code >= 500:
                time.sleep(2.0 * (attempt + 1))
            else:
                raise
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def parse_year(s: str | None) -> int:
    if not s:
        return 0
    if isinstance(s, (int, float)):
        # Unix timestamp (catboy.best sometimes returns epoch seconds!)
        if s > 1_000_000_000:
            return time.gmtime(float(s)).tm_year
        return int(s)
    m = re.search(r"(20\d{2})", str(s))
    return int(m.group(1)) if m else 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--min-year", type=int, default=2016)
    p.add_argument("--max-year", type=int, default=2026)
    p.add_argument("--min-len", type=int, default=25)
    p.add_argument("--max-len", type=int, default=260)
    args = p.parse_args()

    val_keys = load_quaver_val_song_keys()
    print(f"Loaded {len(val_keys)} held-out Quaver validation song keys for leak-free dedup.", flush=True)

    conn = open_osu_db()

    # Paginate catboy.best v2 search (mode=3 mania, status=1 ranked, limit=100)
    offset = 0
    limit = 100
    total_scanned = 0
    kept_sets = 0
    kept_maps = 0
    skipped_old = 0
    skipped_no4k = 0
    val_overlaps = 0
    seen_set_ids: set[int] = set()

    print(f"Indexing osu!mania Ranked 4K mapsets ({args.min_year}-{args.max_year}) via catboy.best...", flush=True)
    while True:
        url = f"https://catboy.best/api/v2/search?mode=3&status=1&limit={limit}&offset={offset}"
        data, _ = fetch_json_retry(url)
        if not data:
            break

        batch_new = 0
        for s in data:
            sid = int(s["id"])
            if sid in seen_set_ids:
                continue
            seen_set_ids.add(sid)
            batch_new += 1
            total_scanned += 1

            rdate = s.get("ranked_date") or s.get("submitted_date") or s.get("last_updated")
            yr = parse_year(rdate)
            if yr < args.min_year or yr > args.max_year:
                skipped_old += 1
                continue

            # Keep strictly osu!mania (mode_int==3), 4K (cs==4), non-convert, 25s..260s, >=50 notes
            bms_4k = []
            for b in (s.get("beatmaps") or []):
                if int(b.get("mode_int", -1)) != 3:
                    continue
                if abs(float(b.get("cs", 0.0)) - 4.0) > 0.01:
                    continue
                if b.get("convert"):
                    continue
                tlen = float(b.get("total_length") or 0.0)
                hlen = float(b.get("hit_length") or tlen)
                n_obj = int(b.get("count_circles") or 0) + int(b.get("count_sliders") or 0)
                if tlen > args.max_len or hlen < args.min_len or n_obj < 50:
                    continue
                bms_4k.append(b)

            if not bms_4k:
                skipped_no4k += 1
                continue

            artist = str(s.get("artist") or "")
            title = str(s.get("title") or "")
            sk = norm_song_key(artist, title)
            is_ov = 1 if (sk in val_keys) else 0
            if is_ov:
                val_overlaps += 1

            conn.execute(
                """
                INSERT INTO osu_mapsets (
                    set_id, artist, title, creator, user_id, ranked_date, ranked_year,
                    bpm, num_4k_candidates, song_key, is_val_overlap
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(set_id) DO UPDATE SET
                    num_4k_candidates=excluded.num_4k_candidates,
                    is_val_overlap=excluded.is_val_overlap
                """,
                (
                    sid, artist, title, str(s.get("creator") or ""), int(s.get("user_id") or 0),
                    str(rdate or ""), yr, float(s.get("bpm") or 0.0), len(bms_4k), sk, is_ov,
                ),
            )
            for b in bms_4k:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO osu_maps (
                        beatmap_id, set_id, version, creator, user_id,
                        total_length_s, hit_length_s, bpm, osu_star_rating, checksum
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(b["id"]), sid, str(b.get("version") or ""),
                        str(s.get("creator") or ""), int(b.get("user_id") or s.get("user_id") or 0),
                        float(b.get("total_length") or 0.0), float(b.get("hit_length") or 0.0),
                        float(b.get("bpm") or s.get("bpm") or 0.0),
                        float(b.get("difficulty_rating") or 0.0),
                        str(b.get("checksum") or ""),
                    ),
                )
            kept_sets += 1
            kept_maps += len(bms_4k)

        conn.commit()
        offset += len(data)
        if offset % 1000 < limit or len(data) < limit:
            print(
                f"  scanned={total_scanned:5d} | kept_4k_sets={kept_sets:5d} ({kept_maps:6d} charts) | "
                f"old={skipped_old} no4k={skipped_no4k} val_overlap={val_overlaps}",
                flush=True,
            )
        if len(data) < limit or batch_new == 0:
            break
        time.sleep(0.08)

    # Print year breakdown
    print("\n=== osu!mania 4K Ranked Index Complete ===")
    print(f"Database: {OSU_DB}")
    print(f"Total scanned Ranked mania sets: {total_scanned}")
    print(f"Kept 4K candidate sets ({args.min_year}-{args.max_year}): {kept_sets} ({kept_maps} charts)")
    print(f"Flagged Quaver-val song overlaps (will skip for 0% leakage): {val_overlaps} sets")
    print("Year breakdown (non-overlapping candidate sets):")
    for row in conn.execute(
        "SELECT ranked_year, COUNT(*) as n_sets, SUM(num_4k_candidates) as n_maps "
        "FROM osu_mapsets WHERE is_val_overlap=0 GROUP BY ranked_year ORDER BY ranked_year"
    ):
        print(f"  {row['ranked_year']}: {row['n_sets']:4d} sets ({row['n_maps']:5d} charts)")
    conn.close()


if __name__ == "__main__":
    main()
