r"""Step Osu-2: Stream-download osu!mania 4K Ranked (2016-2026) .osz sets from osu.direct /
beatconnect.io, parse & apply our exact Quaver.API difficulty + SV + snap filters IN MEMORY,
decode kept audio directly from zip bytes, extract 100 Hz INT8 muscriptor-small + 48 kHz onset
embeddings on GPU, save atomically to data\osu_mania\embeddings\, and keep
ZERO temp audio on disk!

100% resumable via data\osu_mania\osu_catalog.sqlite.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import os
import queue
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from common import MAX_DIFF, MAX_LENGTH_MS, MIN_DIFF, MIN_LENGTH_MS
from osu_01_index import OSU_DB, OSU_ROOT, open_osu_db
from tools.osu_parser import parse_osu_mania_4k_text
from tools.quaver_diff import calculate_difficulty, compute_chart_metrics

# Reuse exact beat-grid & Step-4 feature extractor functions!
import importlib.util

def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

step4 = _load_mod("step4_audio", PROJECT_ROOT / "scripts" / "04_extract_audio.py")
step5 = _load_mod("step5_grid", PROJECT_ROOT / "scripts" / "05_build_dataset.py")

OSU_CHARTS_DIR = OSU_ROOT / "charts_osu"
OSU_EMBED_DIR = OSU_ROOT / "embeddings"

# Identical filtering thresholds to scripts/03_filter_and_calc.py
MAX_SVS = 30
MAX_SVS_PER_MIN = 15.0
MIN_SV_MULT = 0.25
MAX_SV_MULT = 3.0
MIN_SNAP_RATE = 0.92
MIN_BPM = 40.0
MAX_BPM = 400.0
MAX_AUDIO_DURATION_S = 255.0

SR_HI = 48_000
SR_MS = 16_000


class PoliteRateLimiter:
    """Thread-safe spacing limiter + Retry-After cooldown tracker per download mirror."""

    def __init__(self, name: str, min_interval_s: float = 0.45):
        self.name = name
        self.min_interval = min_interval_s
        self._lock = threading.Lock()
        self._next_ok = 0.0
        self._backoff_until = 0.0

    def is_cooling_down(self) -> bool:
        with self._lock:
            return time.monotonic() < self._backoff_until

    def cooldown_remaining(self) -> float:
        with self._lock:
            return max(0.0, self._backoff_until - time.monotonic())

    def wait(self) -> bool:
        """Wait for spacing slot. Returns False immediately if mirror is in 429 cooldown."""
        while True:
            with self._lock:
                now = time.monotonic()
                if now < self._backoff_until:
                    return False
                if now >= self._next_ok:
                    self._next_ok = now + self.min_interval
                    return True
                sleep_s = self._next_ok - now
            time.sleep(min(sleep_s, 1.0))

    def penalize(self, seconds: float, reason: str = "429") -> None:
        with self._lock:
            now = time.monotonic()
            was_cool = now < self._backoff_until
            self._backoff_until = max(self._backoff_until, now + seconds)
            if not was_cool and seconds >= 15.0:
                print(
                    f"\n  [MIRROR] {self.name} hit {reason}; cooling down for {seconds:.0f}s (auto-routing to other mirrors).",
                    flush=True,
                )


MIRROR_LIMITERS = {
    "nekoha": PoliteRateLimiter("nekoha", min_interval_s=0.35),
    "sayobot": PoliteRateLimiter("sayobot", min_interval_s=0.50),
    "osu.direct": PoliteRateLimiter("osu.direct", min_interval_s=0.60),
    "beatconnect": PoliteRateLimiter("beatconnect", min_interval_s=0.60),
}


def download_osz_bytes(set_id: int) -> tuple[bytes | None, str, str]:
    """Download .osz bytes (no video) with polite multi-mirror load balancing & Retry-After cooldowns."""
    # Primary: nekoha (fast ~2 MB/s, no strict IP quota, native ?noVideo=1)
    # Fallbacks: osu.direct (fast once off Retry-After), sayobot (bulk novideo), beatconnect.
    mirrors = [
        ("nekoha", f"https://mirror.nekoha.moe/api4/download/{set_id}?noVideo=1"),
        ("osu.direct", f"https://osu.direct/api/d/{set_id}?noVideo=1"),
        ("sayobot", f"https://dl.sayobot.cn/beatmaps/download/novideo/{set_id}"),
        ("beatconnect", f"https://beatconnect.io/b/{set_id}"),
    ]

    last_err = ""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "*/*",
    }

    for m_name, url in mirrors:
        limiter = MIRROR_LIMITERS[m_name]
        if limiter.is_cooling_down():
            continue
        for attempt in range(2):
            if not limiter.wait():
                break
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=40) as resp:
                    raw = resp.read()
                if len(raw) < 256 or raw[:2] != b"PK":
                    last_err = f"{m_name}:not_zip(len={len(raw)})"
                    break
                return raw, m_name, "ok"
            except urllib.error.HTTPError as e:
                last_err = f"{m_name}:HTTP{e.code}"
                if e.code == 429:
                    ra_hdr = e.headers.get("Retry-After") if e.headers else None
                    try:
                        ra_s = float(ra_hdr) if ra_hdr else 180.0
                    except ValueError:
                        ra_s = 180.0
                    ra_s = max(30.0, min(3700.0, ra_s))
                    limiter.penalize(ra_s, reason="HTTP 429")
                    break
                elif e.code in (404, 410):
                    break
                elif e.code >= 500:
                    if attempt == 0:
                        time.sleep(1.5)
                    else:
                        limiter.penalize(20.0, reason=f"HTTP {e.code}")
                else:
                    time.sleep(1.0)
            except Exception as e:
                last_err = f"{m_name}:{type(e).__name__}"
                time.sleep(1.5)
    return None, "", last_err or "all_mirrors_cooling_down"


def decode_audio_bytes(raw_audio: bytes, ext: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Decode audio bytes (mp3/ogg/wav/opus) -> (wav_48k, wav_16k, duration_s)."""
    mono = None
    sr = 0
    if ext.lower() in (".wav", ".ogg", ".flac", ".opus"):
        try:
            wav, sr = sf.read(io.BytesIO(raw_audio), dtype="float32", always_2d=True)
            mono = wav.mean(axis=1)
        except Exception:
            mono = None

    if mono is None:
        # Reliable ffmpeg stdin pipe decode straight to 48 kHz mono float32 (handles MP3/M4A/corrupt headers)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-vn", "-ac", "1", "-ar", str(SR_HI), "-f", "f32le", "pipe:1",
        ]
        proc = subprocess.run(cmd, input=raw_audio, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
        if proc.returncode != 0 or len(proc.stdout) < 4096:
            raise RuntimeError(f"ffmpeg decode failed ({proc.stderr.decode('utf-8', 'ignore')[:80]})")
        mono = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        sr = SR_HI

    dur_s = len(mono) / float(sr)
    if dur_s <= 1.0:
        raise RuntimeError(f"audio too short ({dur_s:.2f}s)")
    mono_48k = soxr.resample(mono, sr, SR_HI, quality="HQ").astype(np.float32, copy=False) if sr != SR_HI else mono
    mono_16k = soxr.resample(mono_48k, SR_HI, SR_MS, quality="HQ").astype(np.float32, copy=False)
    return mono_48k, mono_16k, dur_s


def process_mapset_cpu(set_id: int) -> dict[str, Any]:
    """Worker: download .osz -> parse/filter 4K .osu charts -> decode kept audio in memory."""
    raw, source, note = download_osz_bytes(set_id)
    if raw is None:
        return {"set_id": set_id, "status": "download_failed", "source": source, "note": note}

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except Exception as e:
        return {"set_id": set_id, "status": "bad_zip", "source": source, "note": str(e)[:80]}

    # Case-insensitive lookup for audio files inside the .osz archive
    zip_lookup: dict[str, zipfile.ZipInfo] = {}
    osu_infos: list[zipfile.ZipInfo] = []
    for zi in zf.infolist():
        if zi.is_dir():
            continue
        low = zi.filename.replace("\\", "/").lower()
        zip_lookup[low] = zi
        zip_lookup[Path(low).name] = zi
        if low.endswith(".osu"):
            osu_infos.append(zi)

    kept_charts: list[dict[str, Any]] = []
    filtered_charts: list[dict[str, Any]] = []
    audio_groups: dict[str, dict[str, Any]] = {}  # audio_norm_name -> {zi, start_s, end_s, audio_key, ext}

    for oi in osu_infos:
        try:
            text = zf.read(oi).decode("utf-8", errors="replace")
            qua, meta, err = parse_osu_mania_4k_text(text)
        except Exception as e:
            continue
        if qua is None or err is not None:
            continue  # not mania 4K (e.g. 7K or standard diff in same set)

        # Resolve beatmap_id (fallback deterministic hash if missing in old header)
        bmid = meta.beatmap_id
        if bmid <= 0:
            bmid = int.from_bytes(hashlib.md5(f"{set_id}:{oi.filename}".encode()).digest()[:4], "little")

        # Score with exact pure-Python Quaver DifficultyProcessorKeys + compute metrics
        try:
            calc_diff = calculate_difficulty(qua, rate=1.0)
            metrics = compute_chart_metrics(qua)
        except Exception as e:
            filtered_charts.append({"beatmap_id": bmid, "reason": f"calc_err:{str(e)[:40]}"})
            continue

        reason = None
        if not metrics.get("valid"):
            reason = metrics.get("reason", "invalid")
        elif calc_diff < MIN_DIFF or calc_diff > MAX_DIFF:
            reason = "diff_out_of_range"
        elif metrics["active_length_ms"] < MIN_LENGTH_MS or metrics["active_length_ms"] > MAX_LENGTH_MS:
            reason = "active_length_out_of_range"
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

        if reason is None:
            try:
                bt_ms, _, bpms = step5.build_beat_grid(qua)
                if len(bpms) < 16:
                    reason = "too_few_beats"
            except Exception as e:
                reason = f"grid_err:{str(e)[:30]}"

        if reason is None:
            aname = meta.audio_filename.replace("\\", "/").strip()
            azi = zip_lookup.get(aname.lower()) or zip_lookup.get(Path(aname.lower()).name)
            if azi is None:
                reason = "missing_audio_in_osz"

        if reason is not None:
            filtered_charts.append({"beatmap_id": bmid, "reason": reason, "calc_diff": calc_diff})
            continue

        # Chart passed every filter!
        aname_key = azi.filename.lower()
        t0_s = max(0.0, float(bt_ms[0]) / 1000.0 - 2.5)
        t1_s = float(bt_ms[-1]) / 1000.0 + 2.5
        if aname_key not in audio_groups:
            h8 = hashlib.md5(aname_key.encode()).hexdigest()[:8]
            akey = f"osu_{set_id}_{h8}"
            audio_groups[aname_key] = {
                "zi": azi,
                "audio_key": akey,
                "ext": Path(azi.filename).suffix.lower() or ".mp3",
                "start_s": t0_s,
                "end_s": t1_s,
            }
        else:
            audio_groups[aname_key]["start_s"] = min(audio_groups[aname_key]["start_s"], t0_s)
            audio_groups[aname_key]["end_s"] = max(audio_groups[aname_key]["end_s"], t1_s)

        kept_charts.append(
            {
                "beatmap_id": bmid,
                "set_id": set_id,
                "version": meta.version,
                "creator": meta.creator,
                "osu_text": text,
                "audio_key": audio_groups[aname_key]["audio_key"],
                "audio_ext": audio_groups[aname_key]["ext"],
                "calc_diff": float(calc_diff),
                "metrics": metrics,
            }
        )

    if not kept_charts:
        zf.close()
        return {
            "set_id": set_id,
            "status": "skipped_filtered",
            "source": source,
            "note": f"0/{len(filtered_charts)} passed",
            "filtered_charts": filtered_charts,
        }

    # Decode each referenced audio track directly from the zip into 48k + 16k numpy arrays!
    decoded_audios: list[dict[str, Any]] = []
    bad_audio_keys: set[str] = set()
    audio_durations: dict[str, float] = {}
    for ag in audio_groups.values():
        akey = ag["audio_key"]
        out_pt = OSU_EMBED_DIR / f"{akey}.pt"
        if out_pt.exists() and out_pt.stat().st_size > 1024:
            # Already encoded from an earlier interrupted run!
            audio_durations[akey] = ag["end_s"]
            continue
        try:
            ab = zf.read(ag["zi"])
            w48, w16, dur_s = decode_audio_bytes(ab, ag["ext"])
            if dur_s > MAX_AUDIO_DURATION_S:
                bad_audio_keys.add(akey)
                continue
            audio_durations[akey] = dur_s
            decoded_audios.append(
                {
                    "audio_key": akey,
                    "out_path": out_pt,
                    "wav_48k": w48,
                    "wav_16k": w16,
                    "start_s": ag["start_s"],
                    "end_s": min(dur_s, ag["end_s"]),
                    "dur_s": dur_s,
                }
            )
        except Exception:
            bad_audio_keys.add(akey)

    zf.close()

    # Filter out charts whose audio failed decode or exceeded 4m15s
    final_kept = []
    for ch in kept_charts:
        if ch["audio_key"] in bad_audio_keys:
            filtered_charts.append({"beatmap_id": ch["beatmap_id"], "reason": "audio_over_4m15s_or_decode_err"})
        else:
            ch["audio_duration_s"] = audio_durations.get(ch["audio_key"], 0.0)
            final_kept.append(ch)

    if not final_kept:
        return {
            "set_id": set_id,
            "status": "skipped_filtered",
            "source": source,
            "note": "audio_filtered",
            "filtered_charts": filtered_charts,
        }

    return {
        "set_id": set_id,
        "status": "ready_to_encode",
        "source": source,
        "note": f"kept {len(final_kept)}",
        "kept_charts": final_kept,
        "filtered_charts": filtered_charts,
        "decoded_audios": decoded_audios,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dl-workers", type=int, default=3, help="Polite parallel download+decode workers")
    p.add_argument("--chunk-batch", type=int, default=48, help="5s audio chunks per GPU forward pass")
    p.add_argument("--queue-size", type=int, default=10, help="Max decoded mapsets buffered in RAM")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on mapsets (for testing)")
    p.add_argument("--retry-failed", action="store_true", help="Retry previously failed downloads")
    args = p.parse_args()

    OSU_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    OSU_EMBED_DIR.mkdir(parents=True, exist_ok=True)

    conn = open_osu_db()
    if args.retry_failed:
        conn.execute("UPDATE osu_mapsets SET download_status='pending' WHERE download_status IN ('download_failed', 'bad_zip')")
        conn.commit()

    rows = conn.execute(
        """
        SELECT set_id FROM osu_mapsets
        WHERE is_val_overlap = 0 AND download_status = 'pending'
        ORDER BY ranked_year DESC, set_id DESC
        """
    ).fetchall()
    set_ids = [int(r["set_id"]) for r in rows]
    if args.limit > 0:
        set_ids = set_ids[: args.limit]

    print(f"Queued {len(set_ids)} pending osu!mania 4K Ranked mapsets (newest first, 0 val overlap).", flush=True)
    if not set_ids:
        print("Nothing pending — all mapsets already processed!")
        conn.close()
        return

    # Load frozen muscriptor-small on RTX 3070 ONCE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"Loading muscriptor-small on {device} ({torch.cuda.get_device_name(0)})...", flush=True)
    from muscriptor.transcription_model import TranscriptionModel

    tm = TranscriptionModel.load_model("small", device=device, dtype=torch.bfloat16)
    lm = tm._model.eval()
    lm.condition_provider.float()
    win_hi = torch.hann_window(step4.N_FFT_HI, device=device)
    band_mat = step4.build_log_band_matrix(device)

    work_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=args.queue_size)

    def producer() -> None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as pool:
            it = iter(set_ids)
            in_flight: set[concurrent.futures.Future] = set()
            max_in_flight = max(args.dl_workers * 2, 4)

            for _ in range(max_in_flight):
                sid = next(it, None)
                if sid is None:
                    break
                in_flight.add(pool.submit(process_mapset_cpu, sid))

            while in_flight:
                done_f, in_flight = concurrent.futures.wait(
                    in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_f:
                    try:
                        res = fut.result()
                    except Exception as e:
                        res = {"set_id": -1, "status": "worker_err", "note": str(e)[:100]}
                    work_q.put(res)
                    nxt = next(it, None)
                    if nxt is not None:
                        in_flight.add(pool.submit(process_mapset_cpu, nxt))
        work_q.put(None)

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    n_done_sets = 0
    n_kept_sets = 0
    n_kept_charts = 0
    n_encoded_songs = 0
    n_skipped = 0
    n_failed = 0
    total_embed_bytes = 0
    t_start = time.perf_counter()

    pbar = tqdm(total=len(set_ids), desc="DL+Filter+Encode", unit="set")
    while True:
        res = work_q.get()
        if res is None:
            break

        sid = res["set_id"]
        status = res["status"]

        if status == "ready_to_encode":
            # 1. GPU-encode every new audio file atomically -> D:\...\embeddings\{audio_key}.pt
            encoded_ok: set[str] = set()
            for ad in res["decoded_audios"]:
                akey = ad["audio_key"]
                out_path: Path = ad["out_path"]
                try:
                    w48_t = torch.from_numpy(ad["wav_48k"]).to(device, non_blocking=True)
                    onset_fp16 = step4.compute_48k_onset_features(w48_t, win_hi, band_mat)
                    del w48_t

                    ms_emb = step4.extract_muscriptor_song(
                        ad["wav_16k"], lm, chunk_batch_size=args.chunk_batch, device=device
                    )
                    T = min(ms_emb.shape[0], onset_fp16.shape[0])
                    f0 = max(0, min(T - 1, int(math.floor(ad["start_s"] * 100.0))))
                    f1 = max(f0 + 1, min(T, int(math.ceil(ad["end_s"] * 100.0))))

                    emb_i8, scale_fp16 = step4.quantize_per_channel_int8(ms_emb[f0:f1])
                    onset_crop = onset_fp16[f0:f1].cpu()

                    payload = {
                        "start_frame": f0,
                        "frame_rate": 100,
                        "emb_i8": emb_i8,
                        "emb_scale": scale_fp16,
                        "onset_fp16": onset_crop,
                    }
                    tmp = out_path.with_suffix(".pt.tmp")
                    torch.save(payload, tmp)
                    os.replace(tmp, out_path)
                    sz = out_path.stat().st_size
                    if sz > 1024:
                        encoded_ok.add(akey)
                        total_embed_bytes += sz
                        n_encoded_songs += 1
                except Exception as e:
                    print(f"  [GPU ERR] set {sid} ({akey}): {e}", flush=True)

            # 2. Save kept .osu files & update SQLite atomically
            set_kept_n = 0
            set_dir = OSU_CHARTS_DIR / str(sid)
            for ch in res["kept_charts"]:
                akey = ch["audio_key"]
                out_pt = OSU_EMBED_DIR / f"{akey}.pt"
                if akey not in encoded_ok and not (out_pt.exists() and out_pt.stat().st_size > 1024):
                    continue
                set_dir.mkdir(parents=True, exist_ok=True)
                osu_file = set_dir / f"{ch['beatmap_id']}.osu"
                osu_file.write_text(ch["osu_text"], encoding="utf-8")
                rel = osu_file.relative_to(OSU_ROOT).as_posix()
                m = ch["metrics"]

                conn.execute(
                    """
                    INSERT INTO osu_maps (
                        beatmap_id, set_id, version, creator, osu_relpath, audio_key, audio_ext,
                        audio_duration_s, embed_status, filter_status, filter_reason,
                        calc_difficulty_rating, num_svs, svs_per_min, min_sv, max_sv,
                        snap_rate, active_length_ms, num_beats, style_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ok', 'kept', NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(beatmap_id) DO UPDATE SET
                        osu_relpath=excluded.osu_relpath,
                        audio_key=excluded.audio_key,
                        audio_ext=excluded.audio_ext,
                        audio_duration_s=excluded.audio_duration_s,
                        embed_status='ok',
                        filter_status='kept',
                        filter_reason=NULL,
                        calc_difficulty_rating=excluded.calc_difficulty_rating,
                        num_svs=excluded.num_svs,
                        svs_per_min=excluded.svs_per_min,
                        min_sv=excluded.min_sv,
                        max_sv=excluded.max_sv,
                        snap_rate=excluded.snap_rate,
                        active_length_ms=excluded.active_length_ms,
                        num_beats=excluded.num_beats,
                        style_json=excluded.style_json
                    """,
                    (
                        ch["beatmap_id"], sid, ch["version"], ch["creator"], rel, akey, ch["audio_ext"],
                        ch["audio_duration_s"], ch["calc_diff"],
                        m.get("num_svs"), m.get("svs_per_min"), m.get("min_sv"), m.get("max_sv"),
                        m.get("snap_rate"), m.get("active_length_ms"), m.get("num_beats"),
                        json.dumps(m["style"]) if "style" in m else None,
                    ),
                )
                set_kept_n += 1

            for fc in res.get("filtered_charts", []):
                conn.execute(
                    "UPDATE osu_maps SET filter_status='filtered', filter_reason=? WHERE beatmap_id=?",
                    (fc.get("reason", "filtered"), fc["beatmap_id"]),
                )

            final_st = "done" if set_kept_n > 0 else "encode_failed"
            conn.execute(
                "UPDATE osu_mapsets SET download_status=?, download_source=?, download_note=? WHERE set_id=?",
                (final_st, res.get("source", ""), f"kept {set_kept_n}", sid),
            )
            if set_kept_n > 0:
                n_kept_sets += 1
                n_kept_charts += set_kept_n
            else:
                n_failed += 1

        elif status == "skipped_filtered":
            for fc in res.get("filtered_charts", []):
                conn.execute(
                    "UPDATE osu_maps SET filter_status='filtered', filter_reason=? WHERE beatmap_id=?",
                    (fc.get("reason", "filtered"), fc["beatmap_id"]),
                )
            conn.execute(
                "UPDATE osu_mapsets SET download_status='skipped_filtered', download_source=?, download_note=? WHERE set_id=?",
                (res.get("source", ""), res.get("note", ""), sid),
            )
            n_skipped += 1
        elif sid > 0:
            conn.execute(
                "UPDATE osu_mapsets SET download_status=?, download_source=?, download_note=? WHERE set_id=?",
                (status, res.get("source", ""), res.get("note", ""), sid),
            )
            n_failed += 1

        n_done_sets += 1
        if n_done_sets % 10 == 0:
            conn.commit()
        if n_done_sets % 50 == 0 or n_done_sets == len(set_ids):
            el = max(1e-3, time.perf_counter() - t_start)
            rate = n_done_sets / el * 60.0
            print(
                f"  [{n_done_sets:5d}/{len(set_ids)}] kept_sets={n_kept_sets} ({n_kept_charts} charts) "
                f"enc={n_encoded_songs} ({total_embed_bytes/1e9:.2f} GB) skip={n_skipped} fail={n_failed} "
                f"rate={rate:.1f} sets/min",
                flush=True,
            )

        pbar.update(1)
        pbar.set_postfix(kept=n_kept_charts, gb=f"{total_embed_bytes/1e9:.1f}", fail=n_failed)

    pbar.close()
    prod_thread.join()
    conn.commit()

    # Final summary from SQLite
    tot_kept_maps = conn.execute("SELECT COUNT(*) FROM osu_maps WHERE filter_status='kept' AND embed_status='ok'").fetchone()[0]
    tot_kept_sets = conn.execute("SELECT COUNT(DISTINCT set_id) FROM osu_maps WHERE filter_status='kept' AND embed_status='ok'").fetchone()[0]
    tot_emb_gb = sum(f.stat().st_size for f in OSU_EMBED_DIR.glob("*.pt")) / 1e9
    conn.close()

    print("\n=== osu!mania Download + Filter + Encode Complete ===")
    print(f"Total clean encoded osu!mania 4K charts: {tot_kept_maps} across {tot_kept_sets} mapsets")
    print(f"Embeddings on D: ({OSU_EMBED_DIR}): {tot_emb_gb:.2f} GB ({len(list(OSU_EMBED_DIR.glob('*.pt')))} files)")
    print(f"Session stats: kept={n_kept_sets} sets ({n_kept_charts} charts), skipped={n_skipped}, failed={n_failed}")


if __name__ == "__main__":
    main()
