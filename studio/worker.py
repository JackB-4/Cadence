"""Cadence Silent Native Worker (stdin/stdout JSON-lines protocol).

Runs under `pythonw.exe` with zero console window and zero open network ports.
Keeps Cadence (70M) warm in VRAM/RAM between generations, streams live progress
events directly to the native PowerShell WPF UI, and exits cleanly on window close.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

# Ensure project modules are importable
STUDIO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STUDIO_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Self-contained data directories
CADENCE_HOME = Path(os.environ.get("CADENCE_HOME") or (PROJECT_ROOT / "outputs" / "studio_data"))
MODELS_DIR = CADENCE_HOME / "models"
OUTPUTS_DIR = CADENCE_HOME / "generated"
CACHE_DIR = CADENCE_HOME / "cache"
LOGS_DIR = CADENCE_HOME / "logs"
for _d in (MODELS_DIR, OUTPUTS_DIR, CACHE_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "cadence.log"

_PORTABLE_BIN = CADENCE_HOME / "bin"
if _PORTABLE_BIN.exists():
    os.environ["PATH"] = str(_PORTABLE_BIN) + os.pathsep + os.environ.get("PATH", "")

MUSCRIPTOR_REPO = "MuScriptor/muscriptor-small"
CADENCE_HF_TOKEN_FILE = CACHE_DIR / "hf" / "token"


def _bootstrap_hf_token() -> str | None:
    """Load HF token from env, Cadence self-contained cache, or existing user HF CLI login."""
    env_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if env_tok:
        os.environ["HF_TOKEN"] = env_tok
        return env_tok
    for cand in (CADENCE_HF_TOKEN_FILE, Path.home() / ".cache" / "huggingface" / "token"):
        try:
            if cand.exists():
                tok = cand.read_text(encoding="utf-8", errors="ignore").strip()
                if tok:
                    os.environ["HF_TOKEN"] = tok
                    return tok
        except Exception:
            pass
    return None


_bootstrap_hf_token()


def _log_worker_crash(context: str, exc: BaseException) -> None:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] WORKER FATAL ({context}): {exc}\n{tb}\n")
    except Exception:
        pass
    try:
        sys.stdout.write(json.dumps({
            "type": "error",
            "message": f"{context}: {type(exc).__name__}: {exc}",
            "trace": tb[-600:],
        }, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


try:
    import numpy as np
    import torch

    from model.ar_dataset import append_macro_audio_features
    from model.cadence import CadenceConfig, CadenceModel
    from tools.audio_features import detect_compute_device
    from tools.game_import import detect_installed_games, import_to_osu, import_to_quaver
    from tools.osu_export import write_osu_file, write_osz_archive
    from tools.qua_export import (
        beat_times_s_to_slot_times_ms,
        decode_tokens_to_hit_objects,
        write_qp_archive,
        write_qua_file,
    )
    import generate as gen_mod
except BaseException as _imp_err:
    _log_worker_crash("Startup import failed", _imp_err)
    raise SystemExit(1)

HF_REPO_ID = os.environ.get("CADENCE_HF_REPO", "JackertheHacker/Cadence")
HF_FILENAME = os.environ.get("CADENCE_HF_FILE", "champion.pt")
HF_DIRECT_URL = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{HF_FILENAME}"
LOCAL_MODEL_PATH = MODELS_DIR / HF_FILENAME
DEV_MODEL_PATH = PROJECT_ROOT / "checkpoints" / "quaver-ar-70m-v8-fullsong" / "champion.pt"
NATIVE_AUDIO_EXTS = {".mp3", ".ogg"}
ARCHIVE_EXTS = {".osz", ".qp", ".zip"}
AUDIO_EXTS = {".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus"}


def emit(event_type: str, **payload: Any) -> None:
    msg = {"type": event_type, **payload}
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _popen_hidden_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return {"startupinfo": si, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def extract_audio_from_archive(src: Path) -> Path:
    """If user drops an .osz or .qp archive, extract its main audio track cleanly."""
    if src.suffix.lower() not in ARCHIVE_EXTS:
        return src
    with zipfile.ZipFile(src, "r") as zf:
        cands = [
            info for info in zf.infolist()
            if not info.is_dir() and Path(info.filename).suffix.lower() in AUDIO_EXTS
        ]
        if not cands:
            raise ValueError(f"No audio file found inside {src.name}")
        best = max(cands, key=lambda i: i.file_size)
        ext = Path(best.filename).suffix.lower()
        out = CACHE_DIR / f"{src.stem}_{uuid.uuid4().hex[:6]}{ext}"
        with zf.open(best, "r") as r, open(out, "wb") as w:
            shutil.copyfileobj(r, w)
        return out


def ensure_playable_audio(src: Path) -> Path:
    """Guarantee .mp3/.ogg audio so both Quaver and osu! play it natively (zero console flash)."""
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
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **_popen_hidden_kwargs(),
        )
        tmp.replace(dst)
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        return src


def clean_title_artist(orig_path: Path) -> tuple[str, str]:
    stem = orig_path.stem.strip()
    if " - " in stem:
        a, t = stem.split(" - ", 1)
        return a.strip() or "Unknown Artist", t.strip() or stem
    return "Unknown Artist", stem or "Untitled"


class CadenceWorker:
    def __init__(self, device_pref: str = "auto"):
        self.device, self.hw = detect_compute_device(device_pref)
        self.model: CadenceModel | None = None
        self.song_cache: dict[str, dict[str, Any]] = {}
        self.last_result: dict[str, Any] | None = None

    def model_ready_path(self) -> Path | None:
        if LOCAL_MODEL_PATH.exists() and LOCAL_MODEL_PATH.stat().st_size > 50_000_000:
            return LOCAL_MODEL_PATH
        if DEV_MODEL_PATH.exists() and DEV_MODEL_PATH.stat().st_size > 50_000_000:
            return DEV_MODEL_PATH
        return None

    def ensure_model_file(self) -> Path:
        p = self.model_ready_path()
        if p is not None:
            emit("model_status", status="ready", pct=100.0, detail="Cadence 70M ready")
            return p

        emit("model_status", status="downloading", pct=1.0, detail=f"Downloading Cadence (140 MB) from {HF_REPO_ID}...")
        tmp = LOCAL_MODEL_PATH.with_suffix(".pt.downloading")
        try:
            req = urllib.request.Request(HF_DIRECT_URL, headers={"User-Agent": "Cadence/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                t0 = time.perf_counter()
                last_emit = 0.0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 512)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        now = time.perf_counter()
                        if now - last_emit >= 0.2:
                            pct = (done / total * 100.0) if total > 0 else min(95.0, done / 1.4e6)
                            mb_s = (done / 1e6) / max(0.1, now - t0)
                            emit(
                                "model_status",
                                status="downloading",
                                pct=round(pct, 1),
                                detail=f"Downloading model · {done/1e6:.1f} / {max(140.0, total/1e6):.1f} MB ({mb_s:.1f} MB/s)",
                            )
                            last_emit = now
            tmp.replace(LOCAL_MODEL_PATH)
            emit("model_status", status="ready", pct=100.0, detail="Cadence 70M ready")
            return LOCAL_MODEL_PATH
        except Exception as e:
            tmp.unlink(missing_ok=True)
            emit("model_status", status="error", pct=0.0, detail=f"Model download failed: {e}")
            raise

    def get_model(self) -> CadenceModel:
        if self.model is not None:
            return self.model
        ckpt_path = self.ensure_model_file()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        valid_f = set(CadenceConfig.__dataclass_fields__.keys())
        cfg = CadenceConfig(**{k: v for k, v in ckpt["cfg"].items() if k in valid_f})
        if self.device.type == "cuda":
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dt = torch.float32
        model = CadenceModel(cfg).to(device=self.device, dtype=dt).eval()
        raw_sd = ckpt.get("ema_model") or ckpt["model"]
        sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
        model.load_state_dict(sd)
        self.model = model
        return model

    def handle_generate(self, req: dict[str, Any]) -> None:
        raw_path = Path(str(req["audio_path"]))
        if not raw_path.exists():
            raise FileNotFoundError(f"Audio file not found: {raw_path}")

        mode = str(req.get("mode", "single")).lower()
        is_mapset = (mode == "mapset")
        target_diff = float(np.clip(float(req.get("diff", 15.0)), 1.0, 30.0))
        auto_artist, auto_title = clean_title_artist(raw_path)
        title = str(req.get("title") or "").strip() or auto_title
        artist = str(req.get("artist") or "").strip() or auto_artist

        tiers_raw = req.get("mapset_tiers") or [6, 11, 16, 22]
        tier_names = ["Easy", "Normal", "Hard", "Insane"]
        tiers: list[tuple[str, float]] = []
        for i, v in enumerate(tiers_raw[:4]):
            if isinstance(v, dict):
                tiers.append((str(v.get("name") or tier_names[i]), float(np.clip(float(v.get("diff", 12)), 1.0, 30.0))))
            else:
                tiers.append((tier_names[i], float(np.clip(float(v), 1.0, 30.0))))
        if len(tiers) != 4:
            tiers = [("Easy", 6.0), ("Normal", 11.0), ("Hard", 16.0), ("Insane", 22.0)]

        t_start = time.perf_counter()
        emit("progress", pct=3.0, stage="Preparing audio...", detail=raw_path.name)
        audio_path = extract_audio_from_archive(raw_path)
        self.ensure_model_file()

        file_hash = hashlib.sha256(audio_path.read_bytes()).hexdigest()[:16]
        cached = self.song_cache.get(file_hash)
        if cached is not None:
            beat_times_s = cached["beat_times_s"]
            beat_bar_pos = cached["beat_bar_pos"]
            beat_bpms = cached["beat_bpms"]
            audio_grid = cached["audio_grid"].to(self.device)
            playable_audio = cached["playable_audio"]
            emit("progress", pct=44.0, stage="Using cached song analysis", detail=f"{len(beat_bpms)} beats ({float(np.median(beat_bpms)):.1f} BPM)")
        else:
            emit("progress", pct=10.0, stage="Detecting beats & BPM...", detail=f"Running Beat This! on {audio_path.name}")
            beat_times_s, beat_bar_pos, beat_bpms = gen_mod.detect_beats_beat_this(
                audio_path, device=("cuda" if self.device.type == "cuda" else "cpu")
            )
            emit("progress", pct=26.0, stage="Encoding audio features...", detail=f"{len(beat_bpms)} beats · {float(np.median(beat_bpms)):.1f} BPM")
            audio_grid = gen_mod.encode_audio_to_beat_grid(audio_path, beat_times_s, self.device)
            if audio_grid.shape[-1] == 784:
                audio_grid = append_macro_audio_features(audio_grid[0]).unsqueeze(0)
            playable_audio = ensure_playable_audio(audio_path)

            if len(self.song_cache) >= 2:
                self.song_cache.clear()
            self.song_cache[file_hash] = {
                "beat_times_s": beat_times_s,
                "beat_bar_pos": beat_bar_pos,
                "beat_bpms": beat_bpms,
                "audio_grid": audio_grid.detach().cpu(),
                "playable_audio": playable_audio,
            }
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        emit("progress", pct=46.0, stage="Loading Cadence 70M...", detail=self.hw["label"])
        model = self.get_model()
        if self.device.type == "cuda":
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            audio_grid = audio_grid.to(device=self.device, dtype=dt)
        else:
            audio_grid = audio_grid.to(device=self.device, dtype=torch.float32)

        slot_ms = beat_times_s_to_slot_times_ms(beat_times_s)
        e1b_np = np.maximum(0.0, audio_grid[0, :, 768:784].float().cpu().numpy()).mean(axis=-1)
        k_cands = int(self.hw.get("fast_candidates", 4))
        gen_id = uuid.uuid4().hex[:8]
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", title)[:30] or "track"
        audio_fname = playable_audio.name
        bpm_med = round(float(np.median(beat_bpms)), 1)

        if is_mapset:
            def _ms_prog(frac: float, ti: int, nt: int, tname: str, tdiff: float, ev_n: int) -> None:
                emit(
                    "progress",
                    pct=round(48.0 + 44.0 * frac, 1),
                    stage=f"Generating {tname} ({ti + 1}/{nt} · {tdiff:.1f}*)...",
                    detail=f"Mapset progress · {int(round(frac * 100))}% ({ev_n} events)",
                )

            tier_results = gen_mod.generate_mapset_ar(
                model, audio_grid, beat_times_s, beat_bar_pos, beat_bpms,
                tiers=tiers, candidates_per_tier=k_cands, audio_cfg_scale=1.5,
                temperature=0.92, top_p=0.94, max_events=4096, anti_loop=True,
                progress_cb=_ms_prog,
            )
            emit("progress", pct=94.0, stage="Packaging .qp & .osz mapsets...", detail="Writing 4 diffs + playable audio")
            qua_paths: list[Path] = []
            osu_paths: list[Path] = []
            summary_tiers: list[dict[str, Any]] = []
            for ti, tr in enumerate(tier_results):
                diff_label = f"{tr['tier_name']} ({tr['actual_diff']:.1f}*)"
                q_p = OUTPUTS_DIR / f"{safe_stem}_{ti + 1}_{tr['tier_name']}_diff{tr['actual_diff']:.1f}_{gen_id}.qua"
                o_p = OUTPUTS_DIR / f"{safe_stem}_{ti + 1}_{tr['tier_name']}_diff{tr['actual_diff']:.1f}_{gen_id}.osu"
                write_qua_file(q_p, tr["tokens"], beat_times_s, beat_bpms, audio_file=audio_fname,
                               title=title, artist=artist, creator="Cadence", difficulty_name=diff_label)
                write_osu_file(o_p, tr["tokens"], beat_times_s, beat_bpms, audio_file=audio_fname,
                               title=title, artist=artist, creator="Cadence", version=diff_label, quaver_diff=tr["actual_diff"])
                qua_paths.append(q_p)
                osu_paths.append(o_p)
                summary_tiers.append({
                    "name": tr["tier_name"],
                    "target_diff": tr["target_diff"],
                    "actual_diff": tr["actual_diff"],
                    "notes": tr["notes"],
                    "ln_pct": tr["ln_pct"],
                })
            out_qp = OUTPUTS_DIR / f"{safe_stem}_Mapset4_{gen_id}.qp"
            out_osz = OUTPUTS_DIR / f"{safe_stem}_Mapset4_{gen_id}.osz"
            write_qp_archive(out_qp, qua_paths, playable_audio, audio_arcname=audio_fname)
            write_osz_archive(out_osz, osu_paths, playable_audio, audio_arcname=audio_fname)

            res = {
                "mode": "mapset",
                "title": title,
                "artist": artist,
                "bpm": bpm_med,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "qp_path": str(out_qp),
                "osz_path": str(out_osz),
                "tiers": summary_tiers,
            }
        else:
            offs = (-1.0, 0.0, 1.0, 2.5) if k_cands >= 4 else (-0.5, 1.0)
            cand_diffs = [float(np.clip(target_diff + off, 0.5, 32.0)) for off in offs]

            def _single_prog(frac: float, ev_n: int, _fin: int) -> None:
                emit(
                    "progress",
                    pct=round(48.0 + 44.0 * frac, 1),
                    stage=f"Generating 4K map ({target_diff:.1f}*)...",
                    detail=f"Decoding full song · {int(round(frac * 100))}% ({ev_n} events)",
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

            emit("progress", pct=94.0, stage="Packaging .qp & .osz...", detail="Writing Quaver + osu!mania files")
            diff_label = f"Cadence {best_diff:.1f}*"
            out_qua = OUTPUTS_DIR / f"{safe_stem}_diff{best_diff:.1f}_{gen_id}.qua"
            out_osu = OUTPUTS_DIR / f"{safe_stem}_diff{best_diff:.1f}_{gen_id}.osu"
            out_qp = OUTPUTS_DIR / f"{safe_stem}_diff{best_diff:.1f}_{gen_id}.qp"
            out_osz = OUTPUTS_DIR / f"{safe_stem}_diff{best_diff:.1f}_{gen_id}.osz"
            write_qua_file(out_qua, best_toks, beat_times_s, beat_bpms, audio_file=audio_fname,
                           title=title, artist=artist, creator="Cadence", difficulty_name=diff_label)
            write_osu_file(out_osu, best_toks, beat_times_s, beat_bpms, audio_file=audio_fname,
                           title=title, artist=artist, creator="Cadence", version=diff_label, quaver_diff=best_diff)
            write_qp_archive(out_qp, [out_qua], playable_audio, audio_arcname=audio_fname)
            write_osz_archive(out_osz, [out_osu], playable_audio, audio_arcname=audio_fname)

            actual_ln = round(sum(1 for h in best_objs if h.end_time > h.start_time) / max(1, len(best_objs)) * 100.0, 1)
            res = {
                "mode": "single",
                "title": title,
                "artist": artist,
                "bpm": bpm_med,
                "target_diff": round(target_diff, 2),
                "actual_diff": round(float(best_diff), 2),
                "notes": len(best_objs),
                "ln_pct": actual_ln,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "qp_path": str(out_qp),
                "osz_path": str(out_osz),
            }

        self.last_result = res
        emit("progress", pct=100.0, stage="Done!", detail=f"Finished in {res['elapsed_s']}s")
        emit("result", data=res)

    def handle_import(self, game: str, path_str: str | None = None) -> None:
        g = game.lower()
        if g == "quaver":
            p = Path(path_str) if path_str else Path((self.last_result or {}).get("qp_path", ""))
            res = import_to_quaver(p)
        elif g == "osu":
            p = Path(path_str) if path_str else Path((self.last_result or {}).get("osz_path", ""))
            res = import_to_osu(p)
        else:
            res = {"ok": False, "message": f"Unknown game: {game}"}
        emit("import_result", game=g, **res)

    def check_muscriptor_access(self, token: str | None = None) -> dict[str, Any]:
        """Check whether MuScriptor/muscriptor-small is cached or accessible with the active HF token."""
        from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

        tok = (token if token is not None else _bootstrap_hf_token()) or None

        # Already cached locally? Then no network or token check needed!
        try:
            for fname in ("model.safetensors", "muscriptor-small.safetensors", "config.json"):
                cached = try_to_load_from_cache(repo_id=MUSCRIPTOR_REPO, filename=fname)
                if isinstance(cached, str) and Path(cached).exists() and fname != "config.json":
                    return {"ok": True, "reason": "cached", "has_token": bool(tok), "message": "Muscriptor ready (cached)"}
        except Exception:
            pass

        if not tok:
            return {
                "ok": False,
                "reason": "needs_token",
                "has_token": False,
                "message": "One-time free HuggingFace login needed for the Muscriptor audio encoder.",
            }

        try:
            hf_hub_download(repo_id=MUSCRIPTOR_REPO, filename="config.json", token=tok)
            return {"ok": True, "reason": "ok", "has_token": True, "message": "HuggingFace & Muscriptor access verified!"}
        except (GatedRepoError, RepositoryNotFoundError):
            return {
                "ok": False,
                "reason": "needs_license",
                "has_token": True,
                "message": "Token saved! Click Step 1 to accept the free Muscriptor license, then click Verify.",
            }
        except HfHubHTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code == 401:
                return {
                    "ok": False,
                    "reason": "invalid_token",
                    "has_token": False,
                    "message": "Invalid token — paste a HuggingFace Read token starting with hf_...",
                }
            if code == 403:
                return {
                    "ok": False,
                    "reason": "needs_license",
                    "has_token": True,
                    "message": "Token works! Now click Step 1 to accept the free Muscriptor license, then click Verify.",
                }
            # Could be transient network error; check whoami only if needed
            return {
                "ok": False,
                "reason": "network_error",
                "has_token": bool(tok),
                "message": f"Could not reach HuggingFace ({code or type(e).__name__}). Check internet and retry.",
            }
        except Exception as e:
            # Verify token validity as fallback diagnostic
            try:
                HfApi().whoami(token=tok)
            except Exception:
                return {
                    "ok": False,
                    "reason": "invalid_token",
                    "has_token": False,
                    "message": f"Token check failed: {e}",
                }
            return {"ok": False, "reason": "network_error", "has_token": True, "message": str(e)}

    def handle_set_hf_token(self, token_str: str) -> None:
        from huggingface_hub import HfApi

        tok = (token_str or "").strip()
        if not tok:
            # Re-verify using already-saved token (e.g., user just clicked "Agree" in browser!)
            status = self.check_muscriptor_access()
            emit("auth_status", **status)
            return

        # Verify token itself is valid before saving
        try:
            HfApi().whoami(token=tok)
        except Exception:
            emit(
                "auth_status",
                ok=False,
                reason="invalid_token",
                has_token=False,
                message="That token wasn't accepted by HuggingFace. Create a Read token (starts with hf_...) and try again.",
            )
            return

        # Save token cleanly inside Cadence's self-contained cache (removed on uninstall)
        CADENCE_HF_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        CADENCE_HF_TOKEN_FILE.write_text(tok, encoding="utf-8")
        os.environ["HF_TOKEN"] = tok

        status = self.check_muscriptor_access(token=tok)
        emit("auth_status", **status)

    def run_loop(self) -> None:
        emit(
            "ready",
            hardware=self.hw,
            games=detect_installed_games(),
            outputs_dir=str(OUTPUTS_DIR),
            model_cached=(self.model_ready_path() is not None),
        )
        # Auto-prefetch HF model immediately on startup if not cached yet
        if self.model_ready_path() is None:
            try:
                self.ensure_model_file()
            except Exception:
                pass
        else:
            emit("model_status", status="ready", pct=100.0, detail="Cadence 70M ready")

        # Check Muscriptor gated-repo auth status cleanly on startup (zero terminal needed!)
        try:
            auth = self.check_muscriptor_access()
            emit("auth_status", **auth)
        except Exception:
            pass

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                cmd = msg.get("cmd")
                if cmd == "quit":
                    break
                elif cmd == "generate":
                    self.handle_generate(msg)
                elif cmd == "import":
                    self.handle_import(str(msg.get("game", "")), msg.get("path"))
                elif cmd == "prefetch":
                    self.ensure_model_file()
                elif cmd == "set_hf_token":
                    self.handle_set_hf_token(str(msg.get("token", "")))
                elif cmd == "check_auth":
                    emit("auth_status", **self.check_muscriptor_access())
            except Exception as e:
                err_name = type(e).__name__
                err_txt = str(e)
                if "ModelDownloadError" in err_name or "MuScriptor/muscriptor-small" in err_txt or "GatedRepoError" in err_name:
                    status = self.check_muscriptor_access()
                    emit("auth_required", **status)
                else:
                    one_line = " ".join(err_txt.split())[:220]
                    emit("error", message=f"{err_name}: {one_line}", trace=traceback.format_exc()[-400:])


def main() -> None:
    try:
        if "--prefetch-only" in sys.argv:
            w = CadenceWorker("cpu")
            p = w.ensure_model_file()
            print(f"Model ready: {p}", flush=True)
            return
        CadenceWorker("auto").run_loop()
    except BaseException as exc:
        _log_worker_crash("Worker main crash", exc)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
