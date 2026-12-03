"""QuaverAR Studio — Standalone, Self-Contained 4K Map & Mapset Generator Backend.

Features:
  - Auto-downloads `JackertheHacker/QuaverAR-v8-70M/champion.pt` from HuggingFace on startup
    into a self-contained local `models/` directory (zero system/profile pollution).
  - Auto-detects NVIDIA CUDA (bf16/fp16 + CUDA Graphs), AMD ROCm / DirectML, and Optimized CPU.
  - Generates either a Single 4K Map OR a Full 4-Difficulty Mapset (Easy/Normal/Hard/Insane).
  - Exports both Quaver (.qp / .qua) and osu!mania 4K (.osz / .osu) packages.
  - One-click Direct Import into Quaver and osu! (osu!lazer & osu!stable).
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from aiohttp import web

STUDIO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STUDIO_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Keep all caches inside STUDIO_DATA_DIR when launched from the self-contained installer
STUDIO_DATA_DIR = Path(os.environ.get("QUAVER_STUDIO_HOME") or (PROJECT_ROOT / "outputs" / "studio_data"))
MODELS_DIR = STUDIO_DATA_DIR / "models"
OUTPUTS_DIR = STUDIO_DATA_DIR / "generated"
UPLOADS_DIR = STUDIO_DATA_DIR / "uploads"
CACHE_DIR = STUDIO_DATA_DIR / "cache"
for _d in (MODELS_DIR, OUTPUTS_DIR, UPLOADS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Add portable ffmpeg bin folder to PATH if bundled inside STUDIO_DATA_DIR/bin
_PORTABLE_BIN = STUDIO_DATA_DIR / "bin"
if _PORTABLE_BIN.exists():
    os.environ["PATH"] = str(_PORTABLE_BIN) + os.pathsep + os.environ.get("PATH", "")

from model.ar_dataset import append_macro_audio_features
from model.quaver_ar import QuaverAR, QuaverARConfig
from tools.audio_features import detect_compute_device
from tools.game_import import detect_installed_games, import_to_osu, import_to_quaver
from tools.osu_export import write_osu_file, write_osz_archive
from tools.qua_export import (
    beat_times_s_to_slot_times_ms,
    decode_tokens_to_hit_objects,
    write_qp_archive,
    write_qua_file,
)
from tools.quaver_diff import calculate_difficulty, parse_qua
import generate as gen_mod

HF_REPO_ID = os.environ.get("QUAVER_HF_REPO", "JackertheHacker/QuaverAR-v8-70M")
HF_FILENAME = os.environ.get("QUAVER_HF_FILE", "champion.pt")
HF_DIRECT_URL = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{HF_FILENAME}"
LOCAL_MODEL_PATH = MODELS_DIR / HF_FILENAME
DEV_MODEL_PATH = PROJECT_ROOT / "checkpoints" / "quaver-ar-70m-v8-fullsong" / "champion.pt"
UI_HTML_PATH = STUDIO_DIR / "ui.html"
NATIVE_AUDIO_EXTS = {".mp3", ".ogg"}


def ensure_playable_audio(src: Path) -> Path:
    """Guarantee .mp3/.ogg audio so both Quaver and osu! play it natively."""
    if src.suffix.lower() in NATIVE_AUDIO_EXTS:
        return src
    dst = CACHE_DIR / f"{src.stem}.mp3"
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        return src
    tmp = CACHE_DIR / f"{src.stem}.{uuid.uuid4().hex[:6]}.mp3"
    try:
        subprocess.run(
            [
                ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src), "-vn", "-c:a", "libmp3lame", "-q:a", "2", str(tmp),
            ],
            check=True,
            timeout=90,
        )
        tmp.replace(dst)
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        return src


def build_preview(qua_path: Path) -> dict[str, Any]:
    qm = parse_qua(qua_path)
    objs = [
        {"t": int(h.start_time), "l": int(h.lane), "e": int(h.end_time) if h.end_time > h.start_time else 0}
        for h in qm.hit_objects
    ]
    dur_ms = max((max(o["t"], o["e"]) for o in objs), default=1000) + 1000
    lns = sum(1 for o in objs if o["e"] > o["t"])
    left_n = sum(1 for o in objs if o["l"] <= 2)
    diff = calculate_difficulty(qm, rate=1.0) if qm.hit_objects else 0.0
    return {
        "objects": objs,
        "duration_ms": dur_ms,
        "bpm": round(qm.timing_points[0].bpm, 1) if qm.timing_points else 120.0,
        "notes": len(objs),
        "actual_ln": round(lns / max(1, len(objs)) * 100.0, 1),
        "left_hand_pct": round(left_n / max(1, len(objs)) * 100.0, 1),
        "actual_diff": round(diff, 2),
    }


def parse_mapset_tiers(raw: Any) -> list[tuple[str, float]]:
    default = [("Easy", 6.0), ("Normal", 11.0), ("Hard", 16.0), ("Insane", 22.0)]
    if not raw or not isinstance(raw, list):
        return default
    names = ["Easy", "Normal", "Hard", "Insane"]
    out: list[tuple[str, float]] = []
    for i, item in enumerate(raw[:4]):
        if isinstance(item, dict):
            nm = str(item.get("name") or names[min(i, 3)]).strip() or names[min(i, 3)]
            df = float(np.clip(float(item.get("diff", default[min(i, 3)][1])), 1.0, 30.0))
            out.append((nm, df))
        else:
            out.append((names[min(i, 3)], float(np.clip(float(item), 1.0, 30.0))))
    return out if len(out) == 4 else default


class StudioState:
    def __init__(self, device_pref: str = "auto"):
        self.device, self.hw = detect_compute_device(device_pref)
        self.gen_lock = asyncio.Lock()
        self.model_lock = threading.Lock()
        self.model: QuaverAR | None = None
        self.model_state: dict[str, Any] = {
            "status": "checking",   # checking | downloading | ready | error
            "pct": 0.0,
            "detail": "Checking local model cache…",
            "repo_id": HF_REPO_ID,
            "path": "",
            "error": "",
        }
        self._prog_lock = threading.Lock()
        self.progress: dict[str, Any] = {
            "active": False,
            "stage_idx": 0,
            "stage": "",
            "detail": "",
            "pct": 0.0,
            "started_at": 0.0,
            "elapsed_s": 0.0,
            "steps": [],
            "error": "",
        }
        # Cache last encoded song features (keyed by sha256) so re-rolling difficulty is instant!
        self.song_cache: dict[str, dict[str, Any]] = {}
        self.generated: dict[str, dict[str, Any]] = {}

    def set_progress(
        self,
        *,
        active: bool | None = None,
        stage_idx: int | None = None,
        stage: str | None = None,
        detail: str | None = None,
        pct: float | None = None,
        steps: list[str] | None = None,
        error: str | None = None,
        reset: bool = False,
    ) -> None:
        with self._prog_lock:
            if reset:
                self.progress = {
                    "active": True,
                    "stage_idx": 0,
                    "stage": steps[0] if steps else "Starting…",
                    "detail": "Initializing…",
                    "pct": 2.0,
                    "started_at": time.perf_counter(),
                    "elapsed_s": 0.0,
                    "steps": list(steps or []),
                    "error": "",
                }
                return
            if active is not None:
                self.progress["active"] = active
            if stage_idx is not None:
                self.progress["stage_idx"] = max(int(self.progress["stage_idx"]), int(stage_idx))
            if stage is not None:
                self.progress["stage"] = stage
            if detail is not None:
                self.progress["detail"] = detail
            if pct is not None:
                self.progress["pct"] = round(float(max(self.progress["pct"], min(100.0, pct))), 1)
            if steps is not None:
                self.progress["steps"] = list(steps)
            if error is not None:
                self.progress["error"] = error
            if self.progress["started_at"]:
                self.progress["elapsed_s"] = round(time.perf_counter() - self.progress["started_at"], 2)

    def get_progress(self) -> dict[str, Any]:
        with self._prog_lock:
            out = dict(self.progress)
            if out["active"] and out["started_at"]:
                out["elapsed_s"] = round(time.perf_counter() - out["started_at"], 2)
            return out

    def ensure_model_file(self) -> Path:
        """Return local champion.pt, downloading from HuggingFace with live progress if missing."""
        if LOCAL_MODEL_PATH.exists() and LOCAL_MODEL_PATH.stat().st_size > 50_000_000:
            self.model_state.update(status="ready", pct=100.0, detail="Model ready (cached locally)", path=str(LOCAL_MODEL_PATH), error="")
            return LOCAL_MODEL_PATH
        if DEV_MODEL_PATH.exists() and DEV_MODEL_PATH.stat().st_size > 50_000_000:
            self.model_state.update(status="ready", pct=100.0, detail="Model ready (local workspace)", path=str(DEV_MODEL_PATH), error="")
            return DEV_MODEL_PATH

        with self.model_lock:
            if LOCAL_MODEL_PATH.exists() and LOCAL_MODEL_PATH.stat().st_size > 50_000_000:
                self.model_state.update(status="ready", pct=100.0, detail="Model ready", path=str(LOCAL_MODEL_PATH), error="")
                return LOCAL_MODEL_PATH

            self.model_state.update(
                status="downloading", pct=1.0,
                detail=f"Downloading QuaverAR v8 (140 MB) from {HF_REPO_ID}…", error="",
            )
            tmp = LOCAL_MODEL_PATH.with_suffix(".pt.downloading")
            try:
                req = urllib.request.Request(HF_DIRECT_URL, headers={"User-Agent": "QuaverAR-Studio/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    total = int(resp.headers.get("Content-Length") or 0)
                    done = 0
                    t0 = time.perf_counter()
                    with open(tmp, "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 512)
                            if not chunk:
                                break
                            f.write(chunk)
                            done += len(chunk)
                            pct = (done / total * 100.0) if total > 0 else min(95.0, done / 1.4e6)
                            mb_s = (done / 1e6) / max(0.1, time.perf_counter() - t0)
                            self.model_state.update(
                                status="downloading",
                                pct=round(pct, 1),
                                detail=f"Downloading QuaverAR v8 · {done/1e6:.1f} / {max(140.0, total/1e6):.1f} MB ({mb_s:.1f} MB/s)",
                            )
                tmp.replace(LOCAL_MODEL_PATH)
                self.model_state.update(status="ready", pct=100.0, detail="QuaverAR v8 (70M) ready", path=str(LOCAL_MODEL_PATH), error="")
                return LOCAL_MODEL_PATH
            except Exception as e:
                tmp.unlink(missing_ok=True)
                self.model_state.update(status="error", detail=f"Download failed: {e}", error=str(e))
                raise

    def get_model(self) -> QuaverAR:
        if self.model is not None:
            return self.model
        ckpt_path = self.ensure_model_file()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        valid_f = set(QuaverARConfig.__dataclass_fields__.keys())
        cfg = QuaverARConfig(**{k: v for k, v in ckpt["cfg"].items() if k in valid_f})
        if self.device.type == "cuda":
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dt = torch.float32
        model = QuaverAR(cfg).to(device=self.device, dtype=dt).eval()
        raw_sd = ckpt.get("ema_model") or ckpt["model"]
        sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
        model.load_state_dict(sd)
        # Dynamic INT8 quantization on CPU speeds up Linear layers ~1.7x with minimal quality delta
        if self.device.type == "cpu" and os.environ.get("QUAVER_CPU_INT8", "0") == "1":
            try:
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            except Exception:
                pass
        self.model = model
        return model


def _clean_title_artist(orig_name: str) -> tuple[str, str]:
    stem = Path(orig_name).stem.strip()
    if " - " in stem:
        a, t = stem.split(" - ", 1)
        return a.strip() or "Unknown Artist", t.strip() or stem
    return "Unknown Artist", stem or "Untitled"


def run_studio_generation(
    state: StudioState,
    *,
    audio_path: Path,
    orig_name: str,
    mode: str,
    target_diff: float,
    mapset_tiers: Any,
    artist_override: str = "",
    title_override: str = "",
) -> dict[str, Any]:
    is_mapset = str(mode).lower() == "mapset"
    tiers = parse_mapset_tiers(mapset_tiers) if is_mapset else None
    auto_artist, auto_title = _clean_title_artist(orig_name)
    artist = artist_override.strip() or auto_artist
    title = title_override.strip() or auto_title

    t_start = time.perf_counter()
    steps = (
        ["Beat Tracking", "Audio Encoding", "Generate 4 Diffs", "Export .qp & .osz"]
        if is_mapset
        else ["Beat Tracking", "Audio Encoding", "Generate 4K Map", "Export .qp & .osz"]
    )
    state.set_progress(reset=True, steps=steps)

    try:
        # Step 0: Ensure HF model is present
        state.set_progress(stage_idx=0, stage="Checking AI model…", detail=f"{HF_REPO_ID}", pct=4.0)
        state.ensure_model_file()

        # Check feature cache by file hash (instant repeat generations on the same track!)
        file_hash = hashlib.sha256(audio_path.read_bytes()).hexdigest()[:16]
        cached = state.song_cache.get(file_hash)
        if cached is not None:
            beat_times_s = cached["beat_times_s"]
            beat_bar_pos = cached["beat_bar_pos"]
            beat_bpms = cached["beat_bpms"]
            audio_grid = cached["audio_grid"].to(state.device)
            playable_audio = cached["playable_audio"]
            state.set_progress(
                stage_idx=2, stage="Using cached song analysis…",
                detail=f"{len(beat_bpms)} beats ({float(np.median(beat_bpms)):.1f} BPM)", pct=45.0,
            )
        else:
            state.set_progress(
                stage_idx=0, stage="Detecting beats & BPM…",
                detail=f"Analyzing {orig_name} with Beat This!", pct=10.0,
            )
            beat_times_s, beat_bar_pos, beat_bpms = gen_mod.detect_beats_beat_this(
                audio_path, device=("cuda" if state.device.type == "cuda" else "cpu")
            )

            state.set_progress(
                stage_idx=1, stage="Encoding audio features…",
                detail=f"{len(beat_bpms)} beats · {float(np.median(beat_bpms)):.1f} BPM · muscriptor + 48kHz onsets",
                pct=26.0,
            )
            audio_grid = gen_mod.encode_audio_to_beat_grid(audio_path, beat_times_s, state.device)
            if audio_grid.shape[-1] == 784:
                audio_grid = append_macro_audio_features(audio_grid[0]).unsqueeze(0)
            playable_audio = ensure_playable_audio(audio_path)

            # Keep max 2 songs in RAM cache to stay lightweight
            if len(state.song_cache) >= 2:
                state.song_cache.clear()
            state.song_cache[file_hash] = {
                "beat_times_s": beat_times_s,
                "beat_bar_pos": beat_bar_pos,
                "beat_bpms": beat_bpms,
                "audio_grid": audio_grid.detach().cpu(),
                "playable_audio": playable_audio,
            }
            gc.collect()
            if state.device.type == "cuda":
                torch.cuda.empty_cache()

        state.set_progress(
            stage_idx=2, stage="Loading QuaverAR v8…",
            detail=state.hw["label"], pct=46.0,
        )
        model = state.get_model()
        if state.device.type == "cuda":
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            audio_grid = audio_grid.to(device=state.device, dtype=dt)
        else:
            audio_grid = audio_grid.to(device=state.device, dtype=torch.float32)

        slot_ms = beat_times_s_to_slot_times_ms(beat_times_s)
        e1b_np = np.maximum(0.0, audio_grid[0, :, 768:784].float().cpu().numpy()).mean(axis=-1)
        k_cands = int(state.hw.get("fast_candidates", 4))
        gen_id = uuid.uuid4().hex[:10]
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", title)[:30] or "track"
        audio_fname = playable_audio.name

        if is_mapset:
            assert tiers is not None

            def _ms_prog(frac: float, ti: int, nt: int, tname: str, tdiff: float, ev_n: int) -> None:
                state.set_progress(
                    stage_idx=2,
                    stage=f"Generating {tname} ({ti + 1}/{nt} · {tdiff:.1f}★)…",
                    detail=f"Mapset progress · {int(round(frac * 100))}% ({ev_n} events)",
                    pct=48.0 + 44.0 * frac,
                )

            tier_results = gen_mod.generate_mapset_ar(
                model, audio_grid, beat_times_s, beat_bar_pos, beat_bpms,
                tiers=tiers,
                candidates_per_tier=k_cands,
                audio_cfg_scale=1.5,
                temperature=0.92,
                top_p=0.94,
                max_events=4096,
                anti_loop=True,
                progress_cb=_ms_prog,
            )

            state.set_progress(
                stage_idx=3, stage="Packaging .qp & .osz mapsets…",
                detail="Writing 4 Quaver (.qua) + 4 osu!mania (.osu) charts + shared MP3", pct=94.0,
            )
            qua_paths: list[Path] = []
            osu_paths: list[Path] = []
            chart_entries: list[dict[str, Any]] = []
            for ti, tr in enumerate(tier_results):
                diff_label = f"{tr['tier_name']} ({tr['actual_diff']:.1f}*)"
                q_p = OUTPUTS_DIR / f"{safe_stem}_{ti + 1}_{tr['tier_name']}_diff{tr['actual_diff']:.1f}_{gen_id}.qua"
                o_p = OUTPUTS_DIR / f"{safe_stem}_{ti + 1}_{tr['tier_name']}_diff{tr['actual_diff']:.1f}_{gen_id}.osu"
                write_qua_file(q_p, tr["tokens"], beat_times_s, beat_bpms, audio_file=audio_fname,
                               title=title, artist=artist, difficulty_name=diff_label)
                write_osu_file(o_p, tr["tokens"], beat_times_s, beat_bpms, audio_file=audio_fname,
                               title=title, artist=artist, version=diff_label, quaver_diff=tr["actual_diff"])
                qua_paths.append(q_p)
                osu_paths.append(o_p)
                chart_entries.append({
                    "idx": ti,
                    "tier_name": tr["tier_name"],
                    "diff_label": diff_label,
                    "target_diff": tr["target_diff"],
                    "actual_diff": tr["actual_diff"],
                    "notes": tr["notes"],
                    "actual_ln": tr["ln_pct"],
                    "left_hand_pct": tr["left_pct"],
                    "qua_path": str(q_p),
                    "osu_path": str(o_p),
                    "preview": build_preview(q_p),
                })

            out_qp = OUTPUTS_DIR / f"{safe_stem}_Mapset4_{gen_id}.qp"
            out_osz = OUTPUTS_DIR / f"{safe_stem}_Mapset4_{gen_id}.osz"
            write_qp_archive(out_qp, qua_paths, playable_audio, audio_arcname=audio_fname)
            write_osz_archive(out_osz, osu_paths, playable_audio, audio_arcname=audio_fname)

            lead = chart_entries[min(2, len(chart_entries) - 1)]
            rec = {
                "gen_id": gen_id,
                "mode": "mapset",
                "title": title,
                "artist": artist,
                "display_title": f"{artist} - {title} (4-Diff Mapset)",
                "device": state.hw["label"],
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "bpm": round(float(np.median(beat_bpms)), 1),
                "target_diff": lead["target_diff"],
                "actual_diff": lead["actual_diff"],
                "notes": lead["notes"],
                "actual_ln": lead["actual_ln"],
                "left_hand_pct": lead["left_hand_pct"],
                "qua_path": lead["qua_path"],
                "osu_path": lead["osu_path"],
                "qp_path": str(out_qp),
                "osz_path": str(out_osz),
                "audio_path": str(playable_audio),
                "preview": lead["preview"],
                "charts": chart_entries,
            }
        else:
            offs = (-1.0, 0.0, 1.0, 2.5) if k_cands >= 4 else (-0.5, 1.0)
            cand_diffs = [float(np.clip(target_diff + off, 0.5, 32.0)) for off in offs]

            def _single_prog(frac: float, ev_n: int, _fin: int) -> None:
                state.set_progress(
                    stage_idx=2,
                    stage=f"Generating 4K map ({target_diff:.1f}★)…",
                    detail=f"Decoding full song · {int(round(frac * 100))}% ({ev_n} events)",
                    pct=48.0 + 42.0 * frac,
                )

            if len(beat_bpms) <= 1024 and len(cand_diffs) > 1:
                cand_toks = gen_mod.generate_full_chart_ar_candidates(
                    model, audio_grid, beat_bar_pos, beat_bpms,
                    diffs=cand_diffs, cfg_scale=1.0, audio_cfg_scale=1.5,
                    temperature=0.92, top_p=0.94, max_events=4096, anti_loop=True,
                    progress_cb=_single_prog,
                )
            else:
                cand_toks = [
                    gen_mod.generate_full_chart_ar(
                        model, audio_grid, beat_bar_pos, beat_bpms,
                        target_diff=target_diff, cfg_scale=1.0, audio_cfg_scale=1.5,
                        temperature=0.92, top_p=0.94, max_beats=1024, max_events=4096,
                        anti_loop=True, progress_cb=_single_prog,
                    )
                ]

            best_sc, best_toks, best_objs, best_diff = float("inf"), None, [], 0.0
            for toks in cand_toks:
                objs = decode_tokens_to_hit_objects(toks, slot_ms)
                sc, calc_diff, _ = gen_mod.score_candidate_chart(objs, beat_times_s, target_diff, e1b_np)
                if sc < best_sc:
                    best_sc, best_toks, best_objs, best_diff = sc, toks, objs, calc_diff

            state.set_progress(
                stage_idx=3, stage="Packaging .qp & .osz…",
                detail="Building Quaver (.qp) + osu!mania (.osz) packages", pct=94.0,
            )
            diff_label = f"AI {best_diff:.1f}*"
            out_qua = OUTPUTS_DIR / f"{safe_stem}_diff{best_diff:.1f}_{gen_id}.qua"
            out_osu = OUTPUTS_DIR / f"{safe_stem}_diff{best_diff:.1f}_{gen_id}.osu"
            out_qp = OUTPUTS_DIR / f"{safe_stem}_diff{best_diff:.1f}_{gen_id}.qp"
            out_osz = OUTPUTS_DIR / f"{safe_stem}_diff{best_diff:.1f}_{gen_id}.osz"
            write_qua_file(out_qua, best_toks, beat_times_s, beat_bpms, audio_file=audio_fname,
                           title=title, artist=artist, difficulty_name=diff_label)
            write_osu_file(out_osu, best_toks, beat_times_s, beat_bpms, audio_file=audio_fname,
                           title=title, artist=artist, version=diff_label, quaver_diff=best_diff)
            write_qp_archive(out_qp, [out_qua], playable_audio, audio_arcname=audio_fname)
            write_osz_archive(out_osz, [out_osu], playable_audio, audio_arcname=audio_fname)

            actual_ln = sum(1 for h in best_objs if h.end_time > h.start_time) / max(1, len(best_objs)) * 100.0
            left_pct = sum(1 for h in best_objs if h.lane <= 2) / max(1, len(best_objs)) * 100.0
            rec = {
                "gen_id": gen_id,
                "mode": "single",
                "title": title,
                "artist": artist,
                "display_title": f"{artist} - {title}",
                "device": state.hw["label"],
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "bpm": round(float(np.median(beat_bpms)), 1),
                "target_diff": round(target_diff, 2),
                "actual_diff": round(float(best_diff), 2),
                "notes": len(best_objs),
                "actual_ln": round(actual_ln, 1),
                "left_hand_pct": round(left_pct, 1),
                "qua_path": str(out_qua),
                "osu_path": str(out_osu),
                "qp_path": str(out_qp),
                "osz_path": str(out_osz),
                "audio_path": str(playable_audio),
                "preview": build_preview(out_qua),
            }

        state.generated[gen_id] = rec
        state.set_progress(active=False, pct=100.0, stage="Done!", detail="Ready to play or import")
        return rec
    except Exception as e:
        state.set_progress(active=False, error=f"{type(e).__name__}: {e}")
        raise


def create_app(state: StudioState) -> web.Application:
    app = web.Application(client_max_size=150 * 1024 * 1024)

    async def index(_req: web.Request) -> web.Response:
        return web.Response(text=UI_HTML_PATH.read_text(encoding="utf-8"), content_type="text/html")

    async def api_health(_req: web.Request) -> web.Response:
        return web.json_response({
            "ok": True,
            "hardware": state.hw,
            "model": state.model_state,
            "games": detect_installed_games(),
            "outputs_dir": str(OUTPUTS_DIR),
        })

    async def api_progress(_req: web.Request) -> web.Response:
        return web.json_response(state.get_progress())

    async def api_generate(req: web.Request) -> web.Response:
        reader = await req.multipart()
        orig_name, params, saved_audio = "song.mp3", {}, None
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "params":
                params = json.loads((await part.read()).decode("utf-8"))
            elif part.name == "file":
                orig_name = part.filename or "song.mp3"
                ext = Path(orig_name).suffix.lower() or ".mp3"
                saved_audio = UPLOADS_DIR / f"up_{uuid.uuid4().hex[:8]}{ext}"
                with open(saved_audio, "wb") as f:
                    while True:
                        chunk = await part.read_chunk(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
        if saved_audio is None:
            return web.json_response({"error": "No audio file uploaded."}, status=400)
        async with state.gen_lock:
            try:
                res = await asyncio.to_thread(
                    run_studio_generation,
                    state,
                    audio_path=saved_audio,
                    orig_name=orig_name,
                    mode=str(params.get("mode", "single")),
                    target_diff=float(params.get("diff", 15.0)),
                    mapset_tiers=params.get("mapset_tiers"),
                    artist_override=str(params.get("artist", "")),
                    title_override=str(params.get("title", "")),
                )
                return web.json_response(res)
            except Exception as e:
                traceback.print_exc()
                return web.json_response({"error": f"{type(e).__name__}: {e}"}, status=500)

    async def api_download(req: web.Request) -> web.StreamResponse:
        rec = state.generated.get(req.match_info["gen_id"])
        if not rec:
            return web.Response(status=404)
        kind = req.match_info["kind"]
        idx_q = req.query.get("idx")
        if idx_q is not None and rec.get("charts") and kind in ("qua", "osu"):
            ci = int(idx_q)
            if 0 <= ci < len(rec["charts"]):
                p = Path(rec["charts"][ci][f"{kind}_path"])
                return web.FileResponse(p, headers={"Content-Disposition": f'attachment; filename="{p.name}"'}) if p.exists() else web.Response(status=404)
        kmap = {"qua": "qua_path", "qp": "qp_path", "osu": "osu_path", "osz": "osz_path"}
        k = kmap.get(kind)
        if not k or not rec.get(k):
            return web.Response(status=404)
        p = Path(rec[k])
        return web.FileResponse(p, headers={"Content-Disposition": f'attachment; filename="{p.name}"'}) if p.exists() else web.Response(status=404)

    async def api_audio(req: web.Request) -> web.StreamResponse:
        rec = state.generated.get(req.match_info["gen_id"])
        if not rec or not rec.get("audio_path"):
            return web.Response(status=404)
        p = Path(rec["audio_path"])
        return web.FileResponse(p) if p.exists() else web.Response(status=404)

    async def api_import(req: web.Request) -> web.Response:
        rec = state.generated.get(req.match_info["gen_id"])
        game = req.match_info["game"].lower()
        if not rec:
            return web.json_response({"ok": False, "message": "Generated chart not found."}, status=404)
        try:
            if game == "quaver":
                res = await asyncio.to_thread(import_to_quaver, Path(rec["qp_path"]))
            elif game == "osu":
                res = await asyncio.to_thread(import_to_osu, Path(rec["osz_path"]))
            else:
                return web.json_response({"ok": False, "message": f"Unsupported game: {game}"}, status=400)
            return web.json_response(res)
        except Exception as e:
            return web.json_response({"ok": False, "message": f"{type(e).__name__}: {e}"}, status=500)

    app.add_routes([
        web.get("/", index),
        web.get("/api/health", api_health),
        web.get("/api/progress", api_progress),
        web.post("/api/generate", api_generate),
        web.get("/api/download/{gen_id}/{kind}", api_download),
        web.get("/api/audio/{gen_id}", api_audio),
        web.post("/api/import/{gen_id}/{game}", api_import),
    ])
    return app


def main() -> None:
    p = argparse.ArgumentParser(description="QuaverAR Studio standalone map generator server")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7865)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "rocm", "directml", "cpu"])
    p.add_argument("--prefetch-only", action="store_true", help="Download model from HuggingFace and exit")
    args = p.parse_args()

    state = StudioState(device_pref=args.device)
    if args.prefetch_only:
        path = state.ensure_model_file()
        print(f"Model ready: {path}", flush=True)
        return

    # Warm-download HF checkpoint in background on startup so UI loads instantaneously!
    threading.Thread(target=lambda: _safe_prefetch(state), daemon=True).start()
    app = create_app(state)
    print(f"QuaverAR Studio running at http://{args.host}:{args.port} [{state.hw['label']}]", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


def _safe_prefetch(state: StudioState) -> None:
    try:
        state.ensure_model_file()
    except Exception:
        pass


if __name__ == "__main__":
    main()
