"""Shared utilities, SQLite catalog schema, and .qp -> (.qua + .opus) ingestion helpers."""
from __future__ import annotations

import hashlib
import io
import os
import re
import sqlite3
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
DATA_DIR = PROJECT_ROOT / "data"
CATALOG_DB = DATA_DIR / "catalog.sqlite"
AUDIO_DIR = DATA_DIR / "audio_opus"
CHARTS_DIR = DATA_DIR / "charts_qua"
TMP_DIR = DATA_DIR / "_tmp"

# Candidate filters (locked in for v1)
MIN_LENGTH_MS = 30_000
MAX_LENGTH_MS = 240_000   # 4 minutes
MIN_DIFF = 0.1
MAX_DIFF = 30.0

USER_AGENT = "QuaverMapGen/0.1 (research; polite rate-limited)"


def ensure_dirs() -> None:
    for d in (DATA_DIR, AUDIO_DIR, CHARTS_DIR, TMP_DIR):
        d.mkdir(parents=True, exist_ok=True)


def open_db(path: Path = CATALOG_DB) -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(str(path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS ingest_state (
            key TEXT PRIMARY KEY,
            value TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS mapsets (
            mapset_id INTEGER PRIMARY KEY,
            package_md5 TEXT,
            creator_id INTEGER,
            creator_username TEXT,
            artist TEXT,
            title TEXT,
            source TEXT,
            tags TEXT,
            date_submitted TEXT,
            date_last_updated TEXT,
            is_candidate INTEGER DEFAULT 0,
            ingest_status TEXT DEFAULT 'pending',
            ingest_source TEXT,
            ingest_note TEXT
        );

        CREATE TABLE IF NOT EXISTS maps (
            map_id INTEGER PRIMARY KEY,
            mapset_id INTEGER NOT NULL,
            md5 TEXT,
            alternative_md5 TEXT,
            creator_id INTEGER,
            creator_username TEXT,
            game_mode INTEGER,
            ranked_status INTEGER,
            difficulty_name TEXT,
            length_ms INTEGER,
            bpm REAL,
            api_difficulty_rating REAL,
            count_normal INTEGER,
            count_long INTEGER,
            ln_pct REAL,
            play_count INTEGER,
            fail_count INTEGER,
            play_attempts INTEGER,
            is_candidate INTEGER DEFAULT 0,
            qua_status TEXT DEFAULT 'pending',
            qua_md5_exact INTEGER DEFAULT 0,
            qua_relpath TEXT,
            audio_relpath TEXT,
            audio_duration_s REAL,
            audio_bytes INTEGER,
            filter_status TEXT DEFAULT 'pending',
            filter_reason TEXT,
            calc_difficulty_rating REAL,
            diff_error REAL,
            num_svs INTEGER,
            svs_per_min REAL,
            min_sv REAL,
            max_sv REAL,
            snap_rate REAL,
            active_length_ms INTEGER,
            num_beats INTEGER,
            style_json TEXT,
            FOREIGN KEY (mapset_id) REFERENCES mapsets(mapset_id)
        );

        CREATE INDEX IF NOT EXISTS idx_maps_mapset ON maps(mapset_id);
        CREATE INDEX IF NOT EXISTS idx_maps_md5 ON maps(md5);
        CREATE INDEX IF NOT EXISTS idx_maps_candidate ON maps(is_candidate, qua_status);
        CREATE INDEX IF NOT EXISTS idx_mapsets_candidate ON mapsets(is_candidate, ingest_status);
        """
    )
    conn.commit()


def is_candidate_map(m: dict[str, Any]) -> bool:
    if m.get("game_mode") != 1 or m.get("ranked_status") != 2:
        return False
    length = m.get("length") or 0
    diff = m.get("difficulty_rating") or 0.0
    n_notes = (m.get("count_hitobject_normal") or 0) + (m.get("count_hitobject_long") or 0)
    return (
        MIN_LENGTH_MS <= length <= MAX_LENGTH_MS
        and MIN_DIFF <= diff <= MAX_DIFF
        and n_notes >= 50
    )


_RE_HEADER_KEY = re.compile(
    r"^(AudioFile|MapId|MapSetId|Mode):\s*(.*)$", re.MULTILINE
)


def parse_qua_header_fast(qua_bytes: bytes) -> dict[str, str]:
    """Fast extraction of key metadata lines from the top of a .qua file."""
    head = qua_bytes[:4096].decode("utf-8", errors="replace")
    out: dict[str, str] = {}
    for m in _RE_HEADER_KEY.finditer(head):
        k, v = m.group(1), m.group(2).strip()
        if len(v) >= 2 and ((v[0] == "'" and v[-1] == "'") or (v[0] == '"' and v[-1] == '"')):
            v = v[1:-1]
        out[k] = v
    return out


def transcode_to_opus(audio_bytes: bytes, src_ext: str, out_path: Path) -> tuple[bool, float, int, str]:
    """Transcode raw audio bytes to 96 kbps stereo Opus via ffmpeg and probe duration."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".opus.tmp")
    ext = src_ext if src_ext.startswith(".") and len(src_ext) <= 6 else ".bin"

    tmp_in_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(TMP_DIR), suffix=ext, delete=False
        ) as tf:
            tf.write(audio_bytes)
            tmp_in_path = Path(tf.name)

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(tmp_in_path),
            "-vn",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-c:a",
            "libopus",
            "-b:a",
            "96k",
            "-vbr",
            "on",
            "-compression_level",
            "10",
            "-application",
            "audio",
            "-f",
            "opus",
            str(tmp_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size < 4096:
            err = (res.stderr or "ffmpeg failed").strip()[:200]
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)
            return False, 0.0, 0, err

        # Probe duration
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(tmp_out),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        dur = 0.0
        if probe.returncode == 0 and probe.stdout.strip():
            try:
                dur = float(probe.stdout.strip().splitlines()[0])
            except ValueError:
                dur = 0.0

        size = tmp_out.stat().st_size
        os.replace(tmp_out, out_path)
        return True, dur, size, ""
    except Exception as exc:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False, 0.0, 0, str(exc)[:200]
    finally:
        if tmp_in_path is not None:
            tmp_in_path.unlink(missing_ok=True)


def load_candidate_lookup(conn: sqlite3.Connection) -> dict[str, Any]:
    """Build fast in-memory lookup tables for pending candidate maps."""
    by_md5: dict[str, dict[str, Any]] = {}
    by_map_id: dict[int, dict[str, Any]] = {}
    candidate_mapsets: set[int] = set()

    cur = conn.execute(
        """
        SELECT map_id, mapset_id, md5, alternative_md5, qua_status
        FROM maps
        WHERE is_candidate = 1
        """
    )
    for row in cur:
        info = dict(row)
        candidate_mapsets.add(info["mapset_id"])
        by_map_id[info["map_id"]] = info
        if info["md5"]:
            by_md5[info["md5"].lower()] = info
        if info["alternative_md5"]:
            by_md5[info["alternative_md5"].lower()] = info

    return {
        "by_md5": by_md5,
        "by_map_id": by_map_id,
        "candidate_mapsets": candidate_mapsets,
    }


def extract_candidates_from_qp_bytes(
    qp_bytes: bytes,
    lookup: dict[str, Any],
    source_tag: str,
    hint_mapset_id: int | None = None,
) -> dict[str, Any]:
    """
    Parse one .qp zip in memory, save matching candidate .qua files, and transcode
    their referenced audio file(s) to 96 kbps Opus. Thread-safe (no SQLite calls).
    Returns a summary dict for the main thread to commit into catalog.sqlite.
    """
    by_md5 = lookup["by_md5"]
    by_map_id = lookup["by_map_id"]

    result: dict[str, Any] = {
        "source": source_tag,
        "hint_mapset_id": hint_mapset_id,
        "mapset_ids": set(),
        "saved_maps": [],
        "errors": [],
    }

    try:
        zf = zipfile.ZipFile(io.BytesIO(qp_bytes))
    except Exception as exc:
        result["errors"].append(f"bad_qp_zip: {exc}")
        return result

    with zf:
        names = zf.namelist()
        # Case-insensitive & basename lookup for audio files inside the .qp
        name_by_lower: dict[str, str] = {}
        name_by_base_lower: dict[str, str] = {}
        qua_entries: list[str] = []
        for n in names:
            nl = n.replace("\\", "/").lower()
            name_by_lower[nl] = n
            base = nl.rsplit("/", 1)[-1]
            name_by_base_lower.setdefault(base, n)
            if nl.endswith(".qua"):
                qua_entries.append(n)

        if not qua_entries:
            return result

        # Identify which .qua files match candidate maps we still need
        matched: list[tuple[dict[str, Any], bytes, str, bool]] = []
        for qname in qua_entries:
            try:
                qbytes = zf.read(qname)
            except Exception as exc:
                result["errors"].append(f"read_qua {qname}: {exc}")
                continue
            qmd5 = hashlib.md5(qbytes).hexdigest().lower()
            hdr = parse_qua_header_fast(qbytes)
            if hdr.get("Mode", "").lower() not in ("keys4", "key4", ""):
                continue

            info = by_md5.get(qmd5)
            md5_exact = info is not None
            if info is None:
                mid_str = hdr.get("MapId", "")
                if mid_str.isdigit():
                    cand = by_map_id.get(int(mid_str))
                    if cand is not None:
                        info = cand

            if info is None:
                continue

            # Skip if already ingested cleanly (unless we had non-exact md5 and now have exact!)
            if info["qua_status"] == "ok" and not md5_exact:
                continue

            audio_name = hdr.get("AudioFile", "")
            matched.append((info, qbytes, audio_name, md5_exact))

        if not matched:
            return result

        # Transcode each unique audio file referenced by matched candidate maps
        transcoded_audio: dict[str, tuple[str, float, int]] = {}  # lower_zip_name -> (relpath, dur, bytes)
        for info, qbytes, audio_name, md5_exact in matched:
            msid = info["mapset_id"]
            mid = info["map_id"]
            result["mapset_ids"].add(msid)

            # Resolve audio entry in zip
            zip_audio_name = None
            if audio_name:
                al = audio_name.replace("\\", "/").lower()
                zip_audio_name = name_by_lower.get(al) or name_by_base_lower.get(al.rsplit("/", 1)[-1])
            if zip_audio_name is None:
                # Fallback: pick the largest audio file in the .qp
                audio_exts = (".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus")
                cands = [n for n in names if n.lower().endswith(audio_exts)]
                if cands:
                    zip_audio_name = max(cands, key=lambda n: zf.getinfo(n).file_size)

            if zip_audio_name is None:
                result["errors"].append(f"map {mid} (set {msid}): missing audio '{audio_name}'")
                continue

            audio_key = f"{msid}:{zip_audio_name.lower()}"
            if audio_key not in transcoded_audio:
                ahash = hashlib.md5(zip_audio_name.lower().encode("utf-8")).hexdigest()[:8]
                opus_rel = f"audio_opus/{msid}_{ahash}.opus"
                opus_path = DATA_DIR / opus_rel
                if opus_path.exists() and opus_path.stat().st_size >= 4096:
                    # Already transcoded from an earlier run
                    size = opus_path.stat().st_size
                    # Probe duration quickly
                    probe = subprocess.run(
                        [
                            "ffprobe", "-v", "error",
                            "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(opus_path),
                        ],
                        capture_output=True, text=True, timeout=15,
                    )
                    dur = float(probe.stdout.strip().splitlines()[0]) if probe.returncode == 0 and probe.stdout.strip() else 0.0
                    transcoded_audio[audio_key] = (opus_rel, dur, size)
                else:
                    try:
                        abytes = zf.read(zip_audio_name)
                    except Exception as exc:
                        result["errors"].append(f"read_audio {zip_audio_name}: {exc}")
                        continue
                    ext = Path(zip_audio_name).suffix.lower()
                    ok, dur, size, err = transcode_to_opus(abytes, ext, opus_path)
                    if not ok:
                        result["errors"].append(f"transcode {msid}/{zip_audio_name}: {err}")
                        continue
                    transcoded_audio[audio_key] = (opus_rel, dur, size)

            opus_rel, dur, size = transcoded_audio[audio_key]

            # Save .qua file atomically
            qua_rel = f"charts_qua/{msid}/{mid}.qua"
            qua_path = DATA_DIR / qua_rel
            qua_path.parent.mkdir(parents=True, exist_ok=True)
            qua_path.write_bytes(qbytes)

            result["saved_maps"].append(
                {
                    "map_id": mid,
                    "mapset_id": msid,
                    "qua_md5_exact": 1 if md5_exact else 0,
                    "qua_relpath": qua_rel,
                    "audio_relpath": opus_rel,
                    "audio_duration_s": dur,
                    "audio_bytes": size,
                    "source": source_tag,
                }
            )

    return result


def commit_ingest_results(conn: sqlite3.Connection, results: list[dict[str, Any]]) -> tuple[int, int]:
    """Commit batch of worker ingest summaries to SQLite. Returns (maps_saved, errors)."""
    maps_saved = 0
    errors = 0
    touched_mapsets: dict[int, str] = {}

    for res in results:
        errors += len(res["errors"])
        for m in res["saved_maps"]:
            conn.execute(
                """
                UPDATE maps
                SET qua_status = 'ok',
                    qua_md5_exact = ?,
                    qua_relpath = ?,
                    audio_relpath = ?,
                    audio_duration_s = ?,
                    audio_bytes = ?
                WHERE map_id = ?
                """,
                (
                    m["qua_md5_exact"],
                    m["qua_relpath"],
                    m["audio_relpath"],
                    m["audio_duration_s"],
                    m["audio_bytes"],
                    m["map_id"],
                ),
            )
            touched_mapsets[m["mapset_id"]] = m["source"]
            maps_saved += 1

    for msid, src in touched_mapsets.items():
        # Mark mapset 'ok' if all its candidate maps are 'ok', else 'partial'
        row = conn.execute(
            """
            SELECT
                SUM(CASE WHEN is_candidate = 1 THEN 1 ELSE 0 END) AS total_c,
                SUM(CASE WHEN is_candidate = 1 AND qua_status = 'ok' THEN 1 ELSE 0 END) AS done_c
            FROM maps WHERE mapset_id = ?
            """,
            (msid,),
        ).fetchone()
        status = "ok" if row and row["total_c"] == row["done_c"] else "partial"
        conn.execute(
            """
            UPDATE mapsets
            SET ingest_status = ?, ingest_source = ?
            WHERE mapset_id = ?
            """,
            (status, src, msid),
        )

    conn.commit()
    return maps_saved, errors
