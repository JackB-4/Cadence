"""Local Web Studio for Cadence (v7 Pretrain + Top-20% SFT) & Legacy DiT Models.

Features:
  - Clean two-stage pipeline progress tracker (Stage 1 Pretrain -> Stage 2 Top-20% SFT)
  - Granular yet simple Start / Pause / Unpause / Resume / Graceful Save & Stop controls
  - Live interactive charts (Loss, Time vs Action NLL/Acc, Gen Quality, LR) + GPU/CPU/RAM telemetry
  - Dynamic Test Studio auto-supporting Cadence v7 (Auto-LN + Quality Tier) & legacy v5/v6 DiT
  - Live 4K Piano-Roll Visualizer with synced audio + one-click .qua & playable .qp download
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from aiohttp import web

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from model.ar_dataset import append_macro_audio_features
from model.ar_tokenizer import decode_ar_events_to_grid
from model.dataset import CHARTS_PT, QuaverChartDataset
from model.hourglass_dit import HourglassDiTConfig, HourglassQuaverDiT
from model.cadence import CadenceConfig, CadenceModel
from tools.game_import import detect_installed_games, import_to_osu, import_to_quaver
from tools.osu_export import osu_filename, write_osu_file, write_osz_archive
from tools.qua_export import (
    beat_times_s_to_slot_times_ms,
    decode_tokens_to_hit_objects,
    write_qp_archive,
    write_qua_file,
)
from tools.quaver_diff import QuaMap, calculate_difficulty, parse_qua
from train import onset_f1_ms

CKPT_ROOT = PROJECT_ROOT / "checkpoints"
DATA_DIR = PROJECT_ROOT / "data"
CATALOG_DB = DATA_DIR / "catalog.sqlite"
DASH_OUT_DIR = PROJECT_ROOT / "outputs" / "dashboard_tests"
DASH_OUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_CACHE_DIR = DASH_OUT_DIR / "audio_cache"
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
QUAVER_NATIVE_AUDIO_EXTS = {".mp3", ".ogg"}
UI_HTML_PATH = PROJECT_ROOT / "dashboard_ui.html"

DEFAULT_RUN_NAME = "quaver-ar-70m-v8-fullsong"
COMBINED_CHARTS_SSD_PT = DATA_DIR / "combined" / "charts_4k_combined.pt"
COMBINED_CHARTS_PT = DATA_DIR / "combined" / "charts_4k_combined.pt"
QUALITY_TIERS_PT = DATA_DIR / "combined" / "quality_tiers.pt"
EVENTS_CACHE_PT = DATA_DIR / "combined" / "ar_events_cache.pt"

# Regex parsers for both new AR logs (train_ar.py) and legacy DiT logs (train.py)
AR_STEP_RE = re.compile(
    r"\[(pretrain|sft)\s+step\s+(\d+)/(\d+)\s*\|\s*ep\s+(\d+)\]\s*"
    r"loss=([\d.]+)\s+\(t=([\d.]+)\s+a=([\d.]+)\)\s*"
    r"acc=\(t=([\d.]+)%\s+a=([\d.]+)%\)\s*"
    r"gn=([\d.]+)\s+lr=([\d.eE+-]+)\s+tok/s=([\d.]+)\s+eff=([\d.]+)%\s+vram=([\d.]+)G"
    r"(?:\s+steps/s=(?P<steps_per_second>[\d.]+))?"
)
AR_EVAL_RE = re.compile(
    r"\[EVAL\s+(pretrain|sft)\s+step\s+(\d+)\s+\(([\d.]+)s\)\]\s*"
    r"val_loss=([\d.]+)\s+t_loss=([\d.]+)\s+a_loss=([\d.]+)\s+"
    r"t_acc=([\d.]+)%\s+a_acc=([\d.]+)%\s*\|\s*"
    r"diff=([\d.]+)\s+f1=([\d.]+)%\s+dens=([\d.]+)x\s+ln=([\d.]+)%"
)
DIT_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\s*\|\s*ep\s+(\d+)\]\s*"
    r"loss=([\d.]+)\s+acc=([\d.]+)\s+ne=([\d.]+)\s+gn=([\d.]+)\s+lr_m=([\d.eE+-]+)\s+"
    r"tok/s=([\d.]+)(?:\s+eff=([\d.]+)%)?\s+vram=([\d.]+)G"
)
DIT_EVAL_RE = re.compile(
    r"\[EVAL step (\d+) \(([\d.]+)s\)\]\s*"
    r"val_loss=([\d.]+)\s+(?:val_t1=([\d.]+)\s+)?val_ne=([\d.]+)\s*\|\s*"
    r"gen_diff_mae=([\d.]+)\s+gen_ln_mae=([\d.]+)\s+onset_f1=([\d.]+)\s+dens=([\d.]+)x"
)
WANDB_URL_RE = re.compile(r"W&B run URL:\s*(https://\S+)")
SAMPLE_MAP_RE = re.compile(r"val_(\d+)_target([\d.]+)\.qua$")


class DashboardState:
    def __init__(self, run_name: str = DEFAULT_RUN_NAME):
        self.run_name = run_name
        self.run_dir = CKPT_ROOT / run_name
        self.gen_lock = asyncio.Lock()
        self.val_blob: dict[str, Any] | None = None
        self.val_meta: list[dict[str, Any]] = []
        self.val_by_id: dict[int, dict[str, Any]] = {}
        self.val_ds: QuaverChartDataset | None = None
        self.val_idx_map: dict[int, int] = {}
        self.generated_items: dict[str, dict[str, Any]] = {}
        self._gen_prog_lock = threading.Lock()
        self.gen_progress: dict[str, Any] = {
            "active": False,
            "mode": "val",
            "title": "",
            "stage_idx": 0,
            "stage": "",
            "detail": "",
            "pct": 0.0,
            "started_at": 0.0,
            "elapsed_s": 0.0,
            "steps": [],
            "error": "",
        }

    def start_gen_progress(self, *, mode: str, title: str, steps: list[str]) -> None:
        with self._gen_prog_lock:
            self.gen_progress = {
                "active": True,
                "mode": mode,
                "title": title,
                "stage_idx": 0,
                "stage": steps[0] if steps else "Starting…",
                "detail": "Initializing…",
                "pct": 2.0,
                "started_at": time.perf_counter(),
                "elapsed_s": 0.0,
                "steps": list(steps),
                "error": "",
            }

    def update_gen_progress(
        self,
        *,
        stage_idx: int | None = None,
        stage: str | None = None,
        detail: str | None = None,
        pct: float | None = None,
    ) -> None:
        with self._gen_prog_lock:
            if stage_idx is not None:
                self.gen_progress["stage_idx"] = max(int(self.gen_progress["stage_idx"]), int(stage_idx))
            if stage is not None:
                self.gen_progress["stage"] = stage
            if detail is not None:
                self.gen_progress["detail"] = detail
            if pct is not None:
                self.gen_progress["pct"] = round(float(max(self.gen_progress["pct"], min(100.0, pct))), 1)
            if self.gen_progress["started_at"]:
                self.gen_progress["elapsed_s"] = round(time.perf_counter() - self.gen_progress["started_at"], 2)

    def finish_gen_progress(self, *, error: str = "") -> None:
        with self._gen_prog_lock:
            if self.gen_progress["started_at"]:
                self.gen_progress["elapsed_s"] = round(time.perf_counter() - self.gen_progress["started_at"], 2)
            self.gen_progress["active"] = False
            self.gen_progress["error"] = error
            if not error:
                self.gen_progress["pct"] = 100.0
                self.gen_progress["stage"] = "Done"
                self.gen_progress["detail"] = "Chart & playable .qp ready!"

    def get_gen_progress(self) -> dict[str, Any]:
        with self._gen_prog_lock:
            snap = dict(self.gen_progress)
            if snap["active"] and snap["started_at"]:
                snap["elapsed_s"] = round(time.perf_counter() - snap["started_at"], 2)
            return snap

    def set_run(self, run_name: str) -> None:
        self.run_name = run_name
        self.run_dir = CKPT_ROOT / run_name

    def load_val_catalog(self) -> None:
        blob = torch.load(CHARTS_PT, map_location="cpu", weights_only=False)
        self.val_blob = blob
        val_ids = list(blob["val_ids"])
        self.val_ds = QuaverChartDataset(
            blob, val_ids, is_train=False, max_beats=1024,
            crop_prob=0.0, mirror_prob=0.0, jitter_std_ms=0.0, lru_cache_size=64,
        )
        self.val_idx_map = {mid: i for i, mid in enumerate(val_ids)}

        db_info: dict[int, dict[str, Any]] = {}
        if CATALOG_DB.exists():
            conn = sqlite3.connect(str(CATALOG_DB))
            conn.row_factory = sqlite3.Row
            for r in conn.execute(
                "SELECT m.map_id, m.difficulty_name, m.bpm, m.audio_relpath, ms.artist, ms.title "
                "FROM maps m JOIN mapsets ms ON m.mapset_id = ms.mapset_id"
            ):
                db_info[int(r["map_id"])] = dict(r)
            conn.close()

        meta_list = []
        for mid in val_ids:
            c = blob["charts"][mid]
            d = db_info.get(mid, {})
            item = {
                "map_id": mid,
                "artist": d.get("artist") or "Unknown",
                "title": d.get("title") or f"Map {mid}",
                "diff_name": d.get("difficulty_name") or "",
                "diff": round(float(c["diff"]), 2),
                "ln_ratio": round(float(c["style"].get("ln_ratio", 0.0)), 3),
                "bpm": round(float(d.get("bpm") or c["beat_bpms"].median().item()), 1),
                "beats": int(c["num_beats"]),
                "audio_relpath": d.get("audio_relpath") or c.get("audio_relpath", ""),
            }
            meta_list.append(item)
            self.val_by_id[mid] = item
        meta_list.sort(key=lambda x: x["diff"])
        self.val_meta = meta_list

    def find_train_processes(self) -> list[psutil.Process]:
        found = []
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                cmd = " ".join(p.info.get("cmdline") or [])
                if ("train_ar.py" in cmd or "train.py" in cmd) and "dashboard.py" not in cmd:
                    found.append(p)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return found

    def get_process_tree(self, proc: psutil.Process) -> list[psutil.Process]:
        out = [proc]
        try:
            out.extend(proc.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        return out

    def get_gpu_stats(self) -> dict[str, Any]:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                timeout=2,
            ).decode("utf-8").strip()
            parts = [float(x.strip()) for x in out.splitlines()[0].split(",")]
            return {
                "gpu_util": parts[0],
                "vram_used_mb": parts[1],
                "vram_total_mb": parts[2],
                "temp_c": parts[3],
                "power_w": parts[4],
            }
        except Exception as e:
            return {"error": str(e)}

    def read_pipeline_status(self) -> dict[str, Any]:
        pf = self.run_dir / "pipeline_status.json"
        if pf.exists():
            try:
                return json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                pass
        # Default pre-launch status populated with real quality_tiers summary if available
        sft_cnt = 3581
        qsum = CKPT_ROOT / "v7_quality_summary.json"
        if qsum.exists():
            try:
                sft_cnt = int(json.loads(qsum.read_text(encoding="utf-8")).get("sft_total", 3581))
            except Exception:
                pass
        return {
            "run_name": self.run_name,
            "arch": "quaver_ar",
            "stage": "ready",
            "pretrain_step": 0,
            "pretrain_max_steps": 16000,
            "sft_step": 0,
            "sft_max_steps": 2000,
            "train_charts": 17905,
            "sft_charts": sft_cnt,
            "best_pretrain_val_loss": None,
            "best_sft_val_loss": None,
            "wandb_url": "",
        }

    def parse_history(self, pipeline: dict[str, Any]) -> dict[str, Any]:
        log_path = self.run_dir / "train.log"
        steps_by_g: dict[int, dict[str, Any]] = {}
        evals_by_g: dict[int, dict[str, Any]] = {}
        tail_lines: list[str] = []
        wandb_url = pipeline.get("wandb_url") or ""
        pre_max = int(pipeline.get("pretrain_max_steps") or 30000)
        sft_start_gstep = None

        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail_lines = lines[-90:]
            for line in lines:
                m_w = WANDB_URL_RE.search(line)
                if m_w:
                    wandb_url = m_w.group(1)

                m_as = AR_STEP_RE.search(line)
                if m_as:
                    stg = m_as.group(1)
                    st = int(m_as.group(2))
                    mx = int(m_as.group(3))
                    if stg == "pretrain":
                        pre_max = mx
                        gstep = st
                    else:
                        sft_start_gstep = pre_max
                        gstep = pre_max + st
                    tok_s, eff = float(m_as.group(12)), float(m_as.group(13))
                    rate = m_as.group("steps_per_second")
                    steps_per_second = float(rate) if rate is not None else None
                    if rate is None and pipeline.get("max_dec_tokens") and eff > 0:
                        # Old packed AR logs rounded fill to a whole percent.
                        accum = pipeline.get("sft_grad_accum" if stg == "sft" else "grad_accum")
                        if accum:
                            steps_per_second = tok_s / (pipeline["max_dec_tokens"] * accum * eff / 100)
                    steps_by_g[gstep] = {
                        "stage": stg, "step": st, "max_steps": mx, "gstep": gstep,
                        "epoch": int(m_as.group(4)), "loss": float(m_as.group(5)),
                        "time_loss": float(m_as.group(6)), "action_loss": float(m_as.group(7)),
                        "time_acc": float(m_as.group(8)) / 100.0, "action_acc": float(m_as.group(9)) / 100.0,
                        "gn": float(m_as.group(10)), "lr": float(m_as.group(11)),
                        "tok_s": tok_s, "eff": eff, "steps_per_second": steps_per_second,
                        "rate_estimated": rate is None and steps_per_second is not None,
                        "vram": float(m_as.group(14)),
                    }
                    continue

                m_ae = AR_EVAL_RE.search(line)
                if m_ae:
                    stg = m_ae.group(1)
                    st = int(m_ae.group(2))
                    gstep = st if stg == "pretrain" else (pre_max + st)
                    evals_by_g[gstep] = {
                        "stage": stg, "step": st, "gstep": gstep, "eval_s": float(m_ae.group(3)),
                        "val_loss": float(m_ae.group(4)), "time_loss": float(m_ae.group(5)),
                        "action_loss": float(m_ae.group(6)), "time_acc": float(m_ae.group(7)) / 100.0,
                        "action_acc": float(m_ae.group(8)) / 100.0, "gen_diff_mae": float(m_ae.group(9)),
                        "onset_f1": float(m_ae.group(10)) / 100.0, "dens": float(m_ae.group(11)),
                        "ln_mean": float(m_ae.group(12)),
                    }
                    continue

                m_ds = DIT_STEP_RE.search(line)
                if m_ds:
                    st = int(m_ds.group(1))
                    steps_by_g[st] = {
                        "stage": "pretrain", "step": st, "max_steps": int(m_ds.group(2)), "gstep": st,
                        "epoch": int(m_ds.group(3)), "loss": float(m_ds.group(4)),
                        "lr": float(m_ds.group(8)), "tok_s": float(m_ds.group(9)),
                        "eff": float(m_ds.group(10) or 96.0), "vram": float(m_ds.group(11)),
                    }
                    continue

                m_de = DIT_EVAL_RE.search(line)
                if m_de:
                    st = int(m_de.group(1))
                    evals_by_g[st] = {
                        "stage": "pretrain", "step": st, "gstep": st, "eval_s": float(m_de.group(2)),
                        "val_loss": float(m_de.group(3)),
                        "val_t1": float(m_de.group(4)) if m_de.group(4) else None,
                        "val_ne": float(m_de.group(5)), "gen_diff_mae": float(m_de.group(6)),
                        "onset_f1": float(m_de.group(8)), "dens": float(m_de.group(9)),
                    }

        steps_list = [steps_by_g[k] for k in sorted(steps_by_g)]
        evals_list = [evals_by_g[k] for k in sorted(evals_by_g)]
        ckpts: dict[str, Any] = {}
        for cname in ("best_sft.pt", "best_pretrain.pt", "best_val.pt", "best_t1.pt", "latest.pt"):
            p = self.run_dir / cname
            if p.exists():
                ckpts[cname] = {"size_mb": round(p.stat().st_size / 1e6, 1), "mtime": p.stat().st_mtime}

        latest = steps_list[-1] if steps_list else None
        recent_toks = [x["tok_s"] for x in steps_list[-8:] if x.get("tok_s", 0) > 1000]
        avg_tok_s = float(np.mean(recent_toks)) if recent_toks else float(pipeline.get("tok_s") or 0.0)
        eta_s = None
        if latest and (avg_tok_s > 1000 or pipeline.get("sec_per_step")):
            pre_rem = max(0, int(pipeline.get("pretrain_max_steps") or 0) - int(pipeline.get("pretrain_step") or 0))
            sft_rem = max(0, int(pipeline.get("sft_max_steps") or 0) - int(pipeline.get("sft_step") or 0))
            sps_pre = pipeline.get("pretrain_sec_per_step") or pipeline.get("sec_per_step")
            sps_sft = pipeline.get("sft_sec_per_step") or sps_pre
            if sps_pre:
                sec_per_pre = float(sps_pre)
                sec_per_sft = float(sps_sft)
            else:
                tok_step = float(pipeline.get("tok_per_step") or (13500.0 * int(pipeline.get("grad_accum") or 1)))
                sft_tok_step = float(13500.0 * int(pipeline.get("sft_grad_accum") or 1))
                sec_per_pre = tok_step / max(1000.0, avg_tok_s)
                sec_per_sft = sft_tok_step / max(1000.0, avg_tok_s)
            eta_s = int(pre_rem * sec_per_pre + sft_rem * sec_per_sft)

        return {
            "run_name": self.run_name,
            "wandb_url": wandb_url,
            "latest_step": latest,
            "latest_eval": evals_list[-1] if evals_list else None,
            "best_val_loss": min((e["val_loss"] for e in evals_list), default=None),
            "avg_tok_s": round(avg_tok_s, 0),
            "eta_s": eta_s,
            "sft_start_gstep": sft_start_gstep,
            "steps": steps_list,
            "evals": evals_list,
            "checkpoints": ckpts,
            "tail_lines": tail_lines,
        }

    def get_status(self) -> dict[str, Any]:
        procs = self.find_train_processes()
        proc_state = "stopped"
        pid = None
        uptime_s = 0
        if procs:
            p = procs[0]
            pid = p.pid
            try:
                proc_state = "paused" if p.status() == psutil.STATUS_STOPPED else "running"
                uptime_s = int(time.time() - p.create_time())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                proc_state = "stopped"
        vm = psutil.virtual_memory()
        pipeline = self.read_pipeline_status()
        hist = self.parse_history(pipeline)
        return {
            "state": proc_state,
            "pid": pid,
            "uptime_s": uptime_s,
            "graceful_pending": (self.run_dir / ".save_and_stop").exists(),
            "gpu": self.get_gpu_stats(),
            "cpu_pct": psutil.cpu_percent(interval=None),
            "ram_used_gb": round(vm.used / 1e9, 2),
            "ram_total_gb": round(vm.total / 1e9, 2),
            "ram_pct": vm.percent,
            "pipeline": pipeline,
            "history": hist,
        }


def discover_checkpoints(active_run_name: str) -> list[dict[str, Any]]:
    """Dynamically list all available v8/v7 AR + v6/v5 checkpoints, prioritizing SFT/latest first."""
    items: list[dict[str, Any]] = []
    if not CKPT_ROOT.exists():
        return items
    priority_names = ("champion.pt", "latest.pt", "best_sft.pt", "best_pretrain.pt", "best_val.pt", "best_t1.pt")
    for d in sorted(CKPT_ROOT.iterdir(), reverse=True):
        if not d.is_dir() or d.name == "logs_archive":
            continue
        is_v8 = "v8" in d.name
        is_ar = is_v8 or ("-ar-" in d.name) or ("v7" in d.name)
        is_v6 = "v6" in d.name
        for f_rank, fn in enumerate(priority_names):
            p = d / fn
            if not p.exists():
                continue
            rel = f"{d.name}/{fn}"
            if is_v8:
                tag = "Cadence 70M"
                arch, uses_ln, rank = "quaver_ar", False, (0 if d.name == active_run_name else 1)
            elif is_ar:
                tag = "v7 AR"
                arch, uses_ln, rank = "quaver_ar", False, (0 if d.name == active_run_name else 2)
            elif is_v6:
                tag = "v6 DiT"
                arch, uses_ln, rank = "dit", False, 3
            else:
                tag = "v5 DiT"
                arch, uses_ln, rank = "dit", True, 4
            items.append({
                "relpath": rel,
                "label": f"[{tag}] {d.name} / {fn} ({p.stat().st_size/1e6:.0f} MB)",
                "arch": arch,
                "uses_ln": uses_ln,
                "rank": rank,
                "file_rank": f_rank,
            })
    items.sort(key=lambda x: (x["rank"], x["file_rank"], x["relpath"]))
    return items


def resolve_ckpt_path(state: DashboardState, ckpt_name: str) -> Path:
    if "/" in ckpt_name or "\\" in ckpt_name:
        cand = (CKPT_ROOT / ckpt_name).resolve()
        if not cand.is_relative_to(CKPT_ROOT.resolve()):
            raise ValueError(f"Invalid checkpoint path: {ckpt_name}")
        return cand
    return (state.run_dir / ckpt_name).resolve()


def resolve_val_audio_path(meta: dict[str, Any] | None) -> Path | None:
    if not meta:
        return None
    rel = str(meta.get("audio_relpath") or "").strip().replace("\\", "/")
    if not rel:
        return None
    for cand in (DATA_DIR / rel, PROJECT_ROOT / rel):
        if cand.exists():
            return cand
    return None


def ensure_quaver_audio(src: Path | None) -> Path | None:
    """Ensure audio is in a format Quaver natively plays (.mp3 / .ogg).

    Validation charts are archived as .opus, which Quaver's BASS audio engine does NOT
    support inside .qp packages (causing maps to import without music). Transcodes any
    non-.mp3/.ogg source once to a cached high-quality .mp3 via ffmpeg (~1-2s first time,
    instant thereafter).
    """
    if src is None or not src.exists():
        return None
    if src.suffix.lower() in QUAVER_NATIVE_AUDIO_EXTS:
        return src

    dst = AUDIO_CACHE_DIR / f"{src.stem}.mp3"
    if dst.exists() and dst.stat().st_size > 1024:
        return dst

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return src

    tmp = AUDIO_CACHE_DIR / f".{src.stem}_{uuid.uuid4().hex[:8]}.mp3"
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(src), "-vn", "-c:a", "libmp3lame", "-q:a", "2", str(tmp)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1024:
            os.replace(tmp, dst)
            return dst
    except Exception:
        pass
    finally:
        tmp.unlink(missing_ok=True)
    return src


def make_qp_zip(
    qua_path: Path,
    audio_path: Path | None,
    qp_path: Path,
    *,
    audio_arcname: str | None = None,
    qua_text_override: str | None = None,
) -> None:
    with zipfile.ZipFile(qp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if qua_text_override is not None:
            zf.writestr(qua_path.name, qua_text_override.encode("utf-8"))
        else:
            zf.write(qua_path, arcname=qua_path.name)
        if audio_path is not None and audio_path.exists():
            zf.write(audio_path, arcname=audio_arcname or audio_path.name)


def build_chart_preview_payload(qua_path: Path) -> dict[str, Any]:
    qm = parse_qua(qua_path)
    objs = [{"t": int(h.start_time), "l": int(h.lane), "e": int(h.end_time) if h.end_time > h.start_time else 0} for h in qm.hit_objects]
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
        "timing_points": len(qm.timing_points),
    }


def _load_any_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    is_ar = (ckpt.get("arch") in ("cadence", "quaver_ar")) or (ckpt.get("cfg", {}).get("arch") in ("cadence", "quaver_ar"))
    step = int(ckpt.get("step", 0))
    if is_ar:
        valid_f = set(CadenceConfig.__dataclass_fields__.keys())
        cfg = CadenceConfig(**{k: v for k, v in ckpt["cfg"].items() if k in valid_f})
        model = CadenceModel(cfg).to(device=device, dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32)).eval()
        raw_sd = ckpt.get("ema_model") or ckpt["model"]
        sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
        model.load_state_dict(sd)
        return model, "quaver_ar", False, step
    cfg = HourglassDiTConfig(**ckpt["cfg"])
    model = HourglassQuaverDiT(cfg).to(device).eval()
    model.load_state_dict(ckpt.get("ema_model") or ckpt["model"])
    return model, "dit", bool(getattr(cfg, "use_ln_cond", True)), step


def _parse_mapset_tiers(raw: Any) -> list[tuple[str, float]]:
    default = [("Easy", 6.0), ("Normal", 11.0), ("Hard", 16.0), ("Insane", 22.0)]
    if not raw or not isinstance(raw, list):
        return default
    out: list[tuple[str, float]] = []
    names = ["Easy", "Normal", "Hard", "Insane"]
    for i, item in enumerate(raw[:4]):
        if isinstance(item, dict):
            nm = str(item.get("name") or names[min(i, 3)]).strip() or names[min(i, 3)]
            df = float(np.clip(float(item.get("diff", default[min(i, 3)][1])), 1.0, 30.0))
            out.append((nm, df))
        else:
            df = float(np.clip(float(item), 1.0, 30.0))
            out.append((names[min(i, 3)], df))
    return out if len(out) == 4 else default


def run_val_song_generation(
    state: DashboardState, *, map_id: int, ckpt_name: str, target_diff: float,
    quality_tier: int, source_game: int, ln_ratio: float, cfg_scale: float,
    temperature: float, top_p: float, steps: int, calibrate: bool, device_pref: str,
    gen_mode: str = "single", mapset_tiers: Any = None,
) -> dict[str, Any]:
    assert state.val_ds is not None and map_id in state.val_idx_map
    ckpt_path = resolve_ckpt_path(state, ckpt_name)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    is_mapset = (str(gen_mode).lower() == "mapset")
    tiers = _parse_mapset_tiers(mapset_tiers) if is_mapset else None
    meta = state.val_by_id[map_id]
    device = torch.device("cuda" if (device_pref != "cpu" and torch.cuda.is_available()) else "cpu")
    t_start = time.perf_counter()
    state.start_gen_progress(
        mode="val",
        title=f"{meta['artist']} - {meta['title']}",
        steps=(["Load Model", "Decode 4 Diffs", "Rank Mapset", "Pack .qp & .osz"] if is_mapset else ["Load Model", "Decode 4K Chart", "Calibrate Diff", "Pack .qp & .osz"]),
    )
    try:
        state.update_gen_progress(
            stage_idx=0, stage="Loading checkpoint…",
            detail=f"{ckpt_name} on {str(device).upper()}", pct=6.0,
        )
        model, arch, uses_ln, ckpt_step = _load_any_model(ckpt_path, device)

        state.update_gen_progress(
            stage_idx=0, stage="Preparing audio features…",
            detail=f"{meta['beats']} beats · {meta['bpm']} BPM", pct=14.0,
        )
        item = state.val_ds[state.val_idx_map[map_id]]
        audio_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        audio_raw = item["audio"]  # [L, 784]
        if arch == "quaver_ar":
            audio_raw = append_macro_audio_features(audio_raw)  # [L, 790]
        audio = audio_raw.unsqueeze(0).to(device, dtype=audio_dtype)
        sub_b = item["sub_beat"].unsqueeze(0).to(device)
        bar_b = item["bar_beat"].unsqueeze(0).to(device)
        lbpm = item["log_bpm"].unsqueeze(0).to(device)
        bt_s = item["beat_times_s"].numpy()
        bpms = item["beat_bpms"].numpy()
        slot_ms = beat_times_s_to_slot_times_ms(bt_s)
        gt_objs = decode_tokens_to_hit_objects(item["tokens"].numpy().astype(np.uint8), slot_ms, cleanup_ln_splits=False)
        t0 = float(bt_s[0]) * 1000.0
        e1b_np = np.maximum(0.0, audio_raw[:, 768:784].float().numpy()).mean(axis=-1) if audio_raw.shape[-1] >= 784 else None

        if is_mapset and arch == "quaver_ar":
            import generate as gen_mod
            assert tiers is not None
            bar_pos_np = item["bar_beat"].numpy()[::24][: len(bpms)].astype(np.uint8)

            def _ms_prog(frac: float, ti: int, nt: int, tname: str, tdiff: float, ev_n: int) -> None:
                state.update_gen_progress(
                    stage_idx=1,
                    stage=f"Decoding {tname} ({ti + 1}/{nt} · {tdiff:.1f}★)…",
                    detail=f"Mapset progress · {int(round(frac * 100))}% ({ev_n} events)",
                    pct=16.0 + 72.0 * frac,
                )

            tier_results = gen_mod.generate_mapset_ar(
                model, audio, bt_s, bar_pos_np, bpms,
                tiers=tiers,
                candidates_per_tier=(4 if device.type == "cuda" else 2),
                audio_cfg_scale=(1.5 if getattr(model, "use_audio_cfg", False) else 1.0),
                temperature=0.92, top_p=0.94, max_events=4096, anti_loop=True,
                progress_cb=_ms_prog,
            )
            state.update_gen_progress(
                stage_idx=3, stage="Packaging 4-diff .qp & .osz mapsets…",
                detail="Attaching playable MP3 & writing Quaver + osu!mania archives", pct=92.0,
            )
            raw_audio = resolve_val_audio_path(meta)
            playable_audio = ensure_quaver_audio(raw_audio)
            audio_fname = playable_audio.name if playable_audio else "audio.mp3"
            gen_id = uuid.uuid4().hex[:10]
            safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", meta["title"])[:28]

            qua_paths: list[Path] = []
            osu_paths: list[Path] = []
            chart_entries: list[dict[str, Any]] = []
            for ti, tr in enumerate(tier_results):
                diff_label = f"{tr['tier_name']} ({tr['actual_diff']:.1f}*)"
                q_p = DASH_OUT_DIR / f"{safe_title}_{ti + 1}_{tr['tier_name']}_diff{tr['actual_diff']:.1f}_{gen_id}.qua"
                o_p = DASH_OUT_DIR / osu_filename(meta["artist"], meta["title"], "Cadence", f"{tr['tier_name']} {tr['actual_diff']:.1f}★")
                o_p = DASH_OUT_DIR / f"{o_p.stem}_{gen_id}.osu"
                write_qua_file(q_p, tr["tokens"], bt_s, bpms, audio_file=audio_fname,
                               title=meta["title"], artist=meta["artist"], difficulty_name=diff_label)
                write_osu_file(o_p, tr["tokens"], bt_s, bpms, audio_file=audio_fname,
                               title=meta["title"], artist=meta["artist"], version=diff_label, quaver_diff=tr["actual_diff"])
                f1_t = onset_f1_ms([h.start_time for h in tr["objs"]], [h.start_time for h in gt_objs], tol_ms=30)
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
                    "onset_f1": round(f1_t * 100.0, 1),
                    "qua_path": str(q_p),
                    "osu_path": str(o_p),
                    "preview": build_chart_preview_payload(q_p),
                })

            out_qp = DASH_OUT_DIR / f"{safe_title}_Mapset4_{gen_id}.qp"
            out_osz = DASH_OUT_DIR / f"{safe_title}_Mapset4_{gen_id}.osz"
            write_qp_archive(out_qp, qua_paths, playable_audio, audio_arcname=audio_fname)
            write_osz_archive(out_osz, osu_paths, playable_audio, audio_arcname=audio_fname)

            del model, audio
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            lead = chart_entries[min(2, len(chart_entries) - 1)]
            rec = {
                "gen_id": gen_id, "mode": "mapset", "arch": arch,
                "title": f"{meta['artist']} - {meta['title']} (4-Diff Mapset)",
                "ckpt": ckpt_name, "device": str(device), "elapsed_s": round(time.perf_counter() - t_start, 2),
                "target_diff": lead["target_diff"], "actual_diff": lead["actual_diff"], "gt_diff": meta["diff"],
                "target_ln": None, "gt_ln": round(float(meta["ln_ratio"]) * 100.0, 1), "auto_ln": True,
                "actual_ln": lead["actual_ln"], "notes": lead["notes"], "gt_notes": len(gt_objs),
                "onset_f1": lead["onset_f1"], "left_hand_pct": lead["left_hand_pct"],
                "qua_path": lead["qua_path"], "osu_path": lead["osu_path"],
                "qp_path": str(out_qp), "osz_path": str(out_osz),
                "audio_path": str(playable_audio) if playable_audio else "",
                "preview": lead["preview"],
                "charts": chart_entries,
            }
            state.generated_items[gen_id] = rec
            state.finish_gen_progress()
            return rec

        cond_diff = target_diff
        best_toks, best_objs, best_diff, best_score = None, [], 0.0, float("inf")
        if arch == "quaver_ar" and calibrate:
            import generate as gen_mod
            cand_diffs = [float(np.clip(target_diff + off, 0.5, 32.0)) for off in (-1.0, 0.0, 1.0, 2.5)]
            state.update_gen_progress(
                stage_idx=1, stage="Decoding 4K chart…",
                detail=f"Encoding audio & rolling out {len(cand_diffs)} parallel candidates", pct=18.0,
            )

            def _on_prog(frac: float, ev_n: int, fin: int) -> None:
                pct = 20.0 + 62.0 * frac
                state.update_gen_progress(
                    stage_idx=1,
                    stage="Decoding 4K chart…",
                    detail=f"Generating full song · {int(round(frac * 100))}% ({ev_n} events)",
                    pct=pct,
                )

            ev_list = model.generate_ar_candidates(
                audio, sub_b, bar_b, lbpm,
                diffs=cand_diffs, quality_tier=quality_tier, source_game=source_game,
                year_norm=float(item["year_norm"]), cfg_scale=1.0,
                audio_cfg_scale=(1.5 if getattr(model, "use_audio_cfg", False) else 1.0),
                temperature=0.92, top_p=0.94, max_events=4096, anti_loop=True,
                progress_cb=_on_prog,
            )
            state.update_gen_progress(
                stage_idx=2, stage="Selecting best chart…",
                detail=f"Scoring {len(ev_list)} candidates (difficulty + musicality + anti-loop)", pct=85.0,
            )
            for ev in ev_list:
                toks = decode_ar_events_to_grid(ev, int(audio.shape[1]))
                objs = decode_tokens_to_hit_objects(toks, slot_ms)
                sc, calc_diff, _ = gen_mod.score_candidate_chart(objs, bt_s, target_diff, e1b_np)
                if sc < best_score:
                    best_score, best_toks, best_objs, best_diff = sc, toks, objs, calc_diff
        else:
            best_err = float("inf")
            n_passes = 3 if calibrate else 1
            for p_idx in range(n_passes):
                p_lo = 18.0 + (64.0 * p_idx) / n_passes
                p_span = 64.0 / n_passes
                state.update_gen_progress(
                    stage_idx=1,
                    stage="Decoding 4K chart…",
                    detail=f"Pass {p_idx + 1}/{n_passes} (target {cond_diff:.1f}★)",
                    pct=p_lo,
                )
                if arch == "quaver_ar":
                    def _on_single(frac: float, ev_n: int, _fin: int, _lo=p_lo, _sp=p_span, _pi=p_idx) -> None:
                        state.update_gen_progress(
                            stage_idx=1,
                            stage="Decoding 4K chart…",
                            detail=f"Pass {_pi + 1}/{n_passes} · {int(round(frac * 100))}% ({ev_n} events)",
                            pct=_lo + _sp * frac,
                        )
                    ev = model.generate_ar(
                        audio, sub_b, bar_b, lbpm,
                        diff=cond_diff, quality_tier=quality_tier, source_game=source_game,
                        year_norm=float(item["year_norm"]), cfg_scale=1.0,
                        audio_cfg_scale=(1.5 if getattr(model, "use_audio_cfg", False) else 1.0),
                        temperature=0.92, top_p=0.94, max_events=4096, anti_loop=True,
                        progress_cb=_on_single,
                    )
                    toks = decode_ar_events_to_grid(ev, int(audio.shape[1]))
                else:
                    toks = model.sample_remdm(
                        audio, sub_b, bar_b, lbpm,
                        diff=cond_diff, ln_ratio=(ln_ratio if uses_ln else None),
                        style_vec=None, year_norm=float(item["year_norm"]), creator_idx=0,
                        source_game=source_game, steps=steps, cfg_scale=cfg_scale, temperature=temperature, remask_prob=0.08,
                    )[0].cpu().numpy().astype(np.uint8)
                state.update_gen_progress(
                    stage_idx=2, stage="Calibrating difficulty…",
                    detail=f"Measuring Quaver.API rating (pass {p_idx + 1}/{n_passes})", pct=p_lo + p_span,
                )
                objs = decode_tokens_to_hit_objects(toks, slot_ms)
                shifted = [
                    type(h)(start_time=max(0, int(round(h.start_time - t0))), lane=h.lane,
                            end_time=max(0, int(round(h.end_time - t0))) if h.end_time > h.start_time else 0)
                    for h in objs
                ]
                calc_diff = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=shifted), rate=1.0)
                err = abs(calc_diff - target_diff)
                if err < best_err:
                    best_err, best_toks, best_objs, best_diff = err, toks, objs, calc_diff
                if err <= 0.5:
                    break
                cond_diff = max(0.5, min(32.0, cond_diff + (target_diff - calc_diff)))

        state.update_gen_progress(
            stage_idx=3, stage="Packaging .qp & .osz…",
            detail="Converting audio to playable MP3 & building Quaver + osu!mania packages", pct=91.0,
        )
        raw_audio = resolve_val_audio_path(meta)
        playable_audio = ensure_quaver_audio(raw_audio)
        audio_fname = playable_audio.name if playable_audio else "audio.mp3"
        gen_id = uuid.uuid4().hex[:10]
        safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", meta["title"])[:32]
        out_qua = DASH_OUT_DIR / f"{safe_title}_step{ckpt_step}_diff{best_diff:.1f}_{gen_id}.qua"
        out_qp = DASH_OUT_DIR / f"{safe_title}_step{ckpt_step}_diff{best_diff:.1f}_{gen_id}.qp"
        out_osu = DASH_OUT_DIR / f"{safe_title}_step{ckpt_step}_diff{best_diff:.1f}_{gen_id}.osu"
        out_osz = DASH_OUT_DIR / f"{safe_title}_step{ckpt_step}_diff{best_diff:.1f}_{gen_id}.osz"
        write_qua_file(out_qua, best_toks, bt_s, bpms, audio_file=audio_fname,
                       title=meta["title"], artist=meta["artist"], difficulty_name=f"AI {best_diff:.2f}")
        write_osu_file(out_osu, best_toks, bt_s, bpms, audio_file=audio_fname,
                       title=meta["title"], artist=meta["artist"], version=f"AI {best_diff:.2f}*", quaver_diff=best_diff)
        make_qp_zip(out_qua, playable_audio, out_qp)
        write_osz_archive(out_osz, [out_osu], playable_audio, audio_arcname=audio_fname)

        actual_ln = sum(1 for h in best_objs if h.end_time > h.start_time) / max(1, len(best_objs))
        left_pct = sum(1 for h in best_objs if h.lane <= 2) / max(1, len(best_objs))
        f1 = onset_f1_ms([h.start_time for h in best_objs], [h.start_time for h in gt_objs], tol_ms=30)

        del model, audio
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        rec = {
            "gen_id": gen_id, "mode": "single", "arch": arch, "title": f"{meta['artist']} - {meta['title']}",
            "ckpt": ckpt_name, "device": str(device), "elapsed_s": round(time.perf_counter() - t_start, 2),
            "target_diff": round(target_diff, 2), "actual_diff": round(best_diff, 2), "gt_diff": meta["diff"],
            "target_ln": round(ln_ratio * 100.0, 1) if uses_ln else None,
            "gt_ln": round(float(meta["ln_ratio"]) * 100.0, 1), "auto_ln": not uses_ln,
            "actual_ln": round(actual_ln * 100.0, 1), "notes": len(best_objs), "gt_notes": len(gt_objs),
            "onset_f1": round(f1 * 100.0, 1), "left_hand_pct": round(left_pct * 100.0, 1),
            "qua_path": str(out_qua), "qp_path": str(out_qp),
            "osu_path": str(out_osu), "osz_path": str(out_osz),
            "audio_path": str(playable_audio) if playable_audio else "",
            "preview": build_chart_preview_payload(out_qua),
        }
        state.generated_items[gen_id] = rec
        state.finish_gen_progress()
        return rec
    except Exception as e:
        state.finish_gen_progress(error=f"{type(e).__name__}: {e}")
        raise


def run_custom_audio_generation(
    state: DashboardState, *, audio_path: Path, orig_name: str, ckpt_name: str, target_diff: float,
    quality_tier: int, source_game: int, ln_ratio: float, cfg_scale: float,
    temperature: float, top_p: float, steps: int, calibrate: bool, device_pref: str,
    gen_mode: str = "single", mapset_tiers: Any = None,
) -> dict[str, Any]:
    import generate as gen_mod

    ckpt_path = resolve_ckpt_path(state, ckpt_name)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    is_mapset = (str(gen_mode).lower() == "mapset")
    tiers = _parse_mapset_tiers(mapset_tiers) if is_mapset else None
    stem = Path(orig_name).stem
    device = torch.device("cuda" if (device_pref != "cpu" and torch.cuda.is_available()) else "cpu")
    t_start = time.perf_counter()
    state.start_gen_progress(
        mode="upload",
        title=stem,
        steps=(["Beat Tracking", "Audio Encoding", "Decode 4 Diffs", "Pack .qp & .osz"] if is_mapset else ["Beat Tracking", "Audio Encoding", "Decode 4K Chart", "Pack .qp & .osz"]),
    )
    try:
        state.update_gen_progress(
            stage_idx=0, stage="Detecting beats & BPM…",
            detail=f"Running Beat This! on {orig_name}", pct=8.0,
        )
        beat_times_s, beat_bar_pos, beat_bpms = gen_mod.detect_beats_beat_this(audio_path, device=str(device))

        state.update_gen_progress(
            stage_idx=1, stage="Encoding audio features…",
            detail=f"{len(beat_bpms)} beats ({float(np.median(beat_bpms)):.1f} BPM) · muscriptor-small + 48kHz onsets", pct=24.0,
        )
        audio_grid = gen_mod.encode_audio_to_beat_grid(audio_path, beat_times_s, device)
        if device.type == "cpu":
            audio_grid = audio_grid.float()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        state.update_gen_progress(
            stage_idx=1, stage="Loading checkpoint…",
            detail=f"{ckpt_name} on {str(device).upper()}", pct=44.0,
        )
        model, arch, uses_ln, ckpt_step = _load_any_model(ckpt_path, device)
        slot_ms = beat_times_s_to_slot_times_ms(beat_times_s)
        t0 = float(beat_times_s[0]) * 1000.0

        if is_mapset and arch == "quaver_ar":
            assert tiers is not None
            if audio_grid.shape[-1] == 784:
                audio_grid = append_macro_audio_features(audio_grid[0]).unsqueeze(0)

            def _ms_prog(frac: float, ti: int, nt: int, tname: str, tdiff: float, ev_n: int) -> None:
                state.update_gen_progress(
                    stage_idx=2,
                    stage=f"Decoding {tname} ({ti + 1}/{nt} · {tdiff:.1f}★)…",
                    detail=f"Mapset progress · {int(round(frac * 100))}% ({ev_n} events)",
                    pct=48.0 + 42.0 * frac,
                )

            tier_results = gen_mod.generate_mapset_ar(
                model, audio_grid, beat_times_s, beat_bar_pos, beat_bpms,
                tiers=tiers,
                candidates_per_tier=(4 if device.type == "cuda" else 2),
                audio_cfg_scale=(1.5 if getattr(model, "use_audio_cfg", False) else 1.0),
                temperature=0.92, top_p=0.94, max_events=4096, anti_loop=True,
                progress_cb=_ms_prog,
            )
            state.update_gen_progress(
                stage_idx=3, stage="Packaging 4-diff .qp & .osz mapsets…",
                detail="Attaching playable audio & building Quaver + osu!mania packages", pct=94.0,
            )
            playable_audio = ensure_quaver_audio(audio_path) or audio_path
            gen_id = uuid.uuid4().hex[:10]
            safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem)[:28]

            qua_paths: list[Path] = []
            osu_paths: list[Path] = []
            chart_entries: list[dict[str, Any]] = []
            for ti, tr in enumerate(tier_results):
                diff_label = f"{tr['tier_name']} ({tr['actual_diff']:.1f}*)"
                q_p = DASH_OUT_DIR / f"{safe_stem}_{ti + 1}_{tr['tier_name']}_diff{tr['actual_diff']:.1f}_{gen_id}.qua"
                o_p = DASH_OUT_DIR / f"{safe_stem}_{ti + 1}_{tr['tier_name']}_diff{tr['actual_diff']:.1f}_{gen_id}.osu"
                write_qua_file(q_p, tr["tokens"], beat_times_s, beat_bpms, audio_file=playable_audio.name,
                               title=stem, artist="Custom Upload", difficulty_name=diff_label)
                write_osu_file(o_p, tr["tokens"], beat_times_s, beat_bpms, audio_file=playable_audio.name,
                               title=stem, artist="Custom Upload", version=diff_label, quaver_diff=tr["actual_diff"])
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
                    "onset_f1": None,
                    "qua_path": str(q_p),
                    "osu_path": str(o_p),
                    "preview": build_chart_preview_payload(q_p),
                })

            out_qp = DASH_OUT_DIR / f"{safe_stem}_Mapset4_{gen_id}.qp"
            out_osz = DASH_OUT_DIR / f"{safe_stem}_Mapset4_{gen_id}.osz"
            write_qp_archive(out_qp, qua_paths, playable_audio, audio_arcname=playable_audio.name)
            write_osz_archive(out_osz, osu_paths, playable_audio, audio_arcname=playable_audio.name)

            del model, audio_grid
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            lead = chart_entries[min(2, len(chart_entries) - 1)]
            rec = {
                "gen_id": gen_id, "mode": "mapset", "arch": arch, "title": f"{stem} (4-Diff Mapset)",
                "ckpt": ckpt_name, "device": str(device), "elapsed_s": round(time.perf_counter() - t_start, 2),
                "target_diff": lead["target_diff"], "actual_diff": lead["actual_diff"], "gt_diff": None,
                "target_ln": None, "gt_ln": None, "auto_ln": True,
                "actual_ln": lead["actual_ln"], "notes": lead["notes"], "gt_notes": None,
                "onset_f1": None, "left_hand_pct": lead["left_hand_pct"],
                "bpm": round(float(np.median(beat_bpms)), 1),
                "qua_path": lead["qua_path"], "osu_path": lead["osu_path"],
                "qp_path": str(out_qp), "osz_path": str(out_osz),
                "audio_path": str(playable_audio),
                "preview": lead["preview"],
                "charts": chart_entries,
            }
            state.generated_items[gen_id] = rec
            state.finish_gen_progress()
            return rec

        cond_diff = target_diff
        best_toks, best_objs, best_diff, best_score = None, [], 0.0, float("inf")
        if arch == "quaver_ar" and calibrate and len(beat_bpms) <= 1024:
            if audio_grid.shape[-1] == 784:
                audio_grid = append_macro_audio_features(audio_grid[0]).unsqueeze(0)
            e1b_np = np.maximum(0.0, audio_grid[0, :, 768:784].float().cpu().numpy()).mean(axis=-1) if audio_grid.shape[-1] >= 784 else None
            cand_diffs = [float(np.clip(target_diff + off, 0.5, 32.0)) for off in (-1.0, 0.0, 1.0, 2.5)]
            state.update_gen_progress(
                stage_idx=2, stage="Decoding 4K chart…",
                detail=f"Rolling out {len(cand_diffs)} parallel candidates", pct=48.0,
            )

            def _on_prog(frac: float, ev_n: int, _fin: int) -> None:
                state.update_gen_progress(
                    stage_idx=2,
                    stage="Decoding 4K chart…",
                    detail=f"Generating full song · {int(round(frac * 100))}% ({ev_n} events)",
                    pct=50.0 + 38.0 * frac,
                )

            cand_toks = gen_mod.generate_full_chart_ar_candidates(
                model, audio_grid, beat_bar_pos, beat_bpms,
                diffs=cand_diffs, quality_tier=quality_tier, source_game=source_game,
                cfg_scale=1.0, audio_cfg_scale=(1.5 if getattr(model, "use_audio_cfg", False) else 1.0),
                temperature=0.92, top_p=0.94, max_events=4096, anti_loop=True,
                progress_cb=_on_prog,
            )
            state.update_gen_progress(
                stage_idx=3, stage="Selecting best chart…",
                detail=f"Scoring {len(cand_toks)} candidates (difficulty + musicality + anti-loop)", pct=90.0,
            )
            for toks in cand_toks:
                objs = decode_tokens_to_hit_objects(toks, slot_ms)
                sc, calc_diff, _ = gen_mod.score_candidate_chart(objs, beat_times_s, target_diff, e1b_np)
                if sc < best_score:
                    best_score, best_toks, best_objs, best_diff = sc, toks, objs, calc_diff
        else:
            best_err = float("inf")
            n_passes = 3 if calibrate else 1
            for p_idx in range(n_passes):
                p_lo = 48.0 + (40.0 * p_idx) / n_passes
                p_span = 40.0 / n_passes
                state.update_gen_progress(
                    stage_idx=2,
                    stage="Decoding 4K chart…",
                    detail=f"Pass {p_idx + 1}/{n_passes} (target {cond_diff:.1f}★)",
                    pct=p_lo,
                )
                if arch == "quaver_ar":
                    def _on_single(frac: float, ev_n: int, _fin: int, _lo=p_lo, _sp=p_span, _pi=p_idx) -> None:
                        state.update_gen_progress(
                            stage_idx=2,
                            stage="Decoding 4K chart…",
                            detail=f"Pass {_pi + 1}/{n_passes} · {int(round(frac * 100))}% ({ev_n} events)",
                            pct=_lo + _sp * frac,
                        )
                    toks = gen_mod.generate_full_chart_ar(
                        model, audio_grid, beat_bar_pos, beat_bpms,
                        target_diff=cond_diff, quality_tier=quality_tier, source_game=source_game,
                        cfg_scale=1.0, audio_cfg_scale=(1.5 if getattr(model, "use_audio_cfg", False) else 1.0),
                        temperature=0.92, top_p=0.94, max_beats=1024, max_events=4096, anti_loop=True,
                        progress_cb=_on_single,
                    )
                else:
                    toks = gen_mod.generate_full_chart(
                        model, audio_grid, beat_bar_pos, beat_bpms,
                        target_diff=cond_diff, ln_ratio=(ln_ratio if uses_ln else None), source_game=source_game,
                        steps=steps, cfg_scale=cfg_scale, temperature=temperature, remask_prob=0.08,
                    )
                objs = decode_tokens_to_hit_objects(toks, slot_ms)
                shifted = [
                    type(h)(start_time=max(0, int(round(h.start_time - t0))), lane=h.lane,
                            end_time=max(0, int(round(h.end_time - t0))) if h.end_time > h.start_time else 0)
                    for h in objs
                ]
                calc_diff = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=shifted), rate=1.0)
                err = abs(calc_diff - target_diff)
                if err < best_err:
                    best_err, best_toks, best_objs, best_diff = err, toks, objs, calc_diff
                if err <= 0.5:
                    break
                cond_diff = max(0.5, min(32.0, cond_diff + (target_diff - calc_diff)))

        state.update_gen_progress(
            stage_idx=3, stage="Packaging .qp & .osz…",
            detail="Attaching playable audio & building Quaver + osu!mania packages", pct=94.0,
        )
        playable_audio = ensure_quaver_audio(audio_path) or audio_path
        gen_id = uuid.uuid4().hex[:10]
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem)[:32]
        out_qua = DASH_OUT_DIR / f"{safe_stem}_step{ckpt_step}_diff{best_diff:.1f}_{gen_id}.qua"
        out_qp = DASH_OUT_DIR / f"{safe_stem}_step{ckpt_step}_diff{best_diff:.1f}_{gen_id}.qp"
        out_osu = DASH_OUT_DIR / f"{safe_stem}_step{ckpt_step}_diff{best_diff:.1f}_{gen_id}.osu"
        out_osz = DASH_OUT_DIR / f"{safe_stem}_step{ckpt_step}_diff{best_diff:.1f}_{gen_id}.osz"
        write_qua_file(out_qua, best_toks, beat_times_s, beat_bpms, audio_file=playable_audio.name,
                       title=stem, artist="Custom Upload", difficulty_name=f"AI {best_diff:.2f}")
        write_osu_file(out_osu, best_toks, beat_times_s, beat_bpms, audio_file=playable_audio.name,
                       title=stem, artist="Custom Upload", version=f"AI {best_diff:.2f}*", quaver_diff=best_diff)
        make_qp_zip(out_qua, playable_audio, out_qp)
        write_osz_archive(out_osz, [out_osu], playable_audio, audio_arcname=playable_audio.name)

        actual_ln = sum(1 for h in best_objs if h.end_time > h.start_time) / max(1, len(best_objs))
        left_pct = sum(1 for h in best_objs if h.lane <= 2) / max(1, len(best_objs))
        del model, audio_grid
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        rec = {
            "gen_id": gen_id, "mode": "single", "arch": arch, "title": stem, "ckpt": ckpt_name, "device": str(device),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "target_diff": round(target_diff, 2), "actual_diff": round(best_diff, 2), "gt_diff": None,
            "target_ln": round(ln_ratio * 100.0, 1) if uses_ln else None, "gt_ln": None, "auto_ln": not uses_ln,
            "actual_ln": round(actual_ln * 100.0, 1), "notes": len(best_objs), "gt_notes": None,
            "onset_f1": None, "left_hand_pct": round(left_pct * 100.0, 1),
            "bpm": round(float(np.median(beat_bpms)), 1),
            "qua_path": str(out_qua), "qp_path": str(out_qp),
            "osu_path": str(out_osu), "osz_path": str(out_osz),
            "audio_path": str(playable_audio),
            "preview": build_chart_preview_payload(out_qua),
        }
        state.generated_items[gen_id] = rec
        state.finish_gen_progress()
        return rec
    except Exception as e:
        state.finish_gen_progress(error=f"{type(e).__name__}: {e}")
        raise


def create_app(state: DashboardState) -> web.Application:
    app = web.Application(client_max_size=100 * 1024 * 1024)

    async def index(_req: web.Request) -> web.Response:
        return web.Response(text=UI_HTML_PATH.read_text(encoding="utf-8"), content_type="text/html")

    async def api_status(_req: web.Request) -> web.Response:
        return web.json_response(state.get_status())

    async def api_checkpoints(_req: web.Request) -> web.Response:
        return web.json_response(discover_checkpoints(state.run_name))

    async def api_val_songs(_req: web.Request) -> web.Response:
        return web.json_response(state.val_meta)

    async def api_val_audio(req: web.Request) -> web.StreamResponse:
        mid = int(req.match_info["map_id"])
        meta = state.val_by_id.get(mid)
        p = resolve_val_audio_path(meta)
        if not p:
            return web.Response(status=404, text="Missing")
        playable = await asyncio.to_thread(ensure_quaver_audio, p)
        return web.FileResponse(playable) if (playable and playable.exists()) else web.Response(status=404, text="Missing")

    async def api_gen_progress(_req: web.Request) -> web.Response:
        return web.json_response(state.get_gen_progress())

    async def api_train_start(req: web.Request) -> web.Response:
        if state.find_train_processes():
            return web.json_response({"error": "A training process is already running."}, status=400)
        body = await req.json()
        run_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(body.get("run_name") or DEFAULT_RUN_NAME)).strip("-") or DEFAULT_RUN_NAME
        stage = str(body.get("stage", "full"))
        state.set_run(run_name)
        state.run_dir.mkdir(parents=True, exist_ok=True)

        charts_pt = COMBINED_CHARTS_SSD_PT if COMBINED_CHARTS_SSD_PT.exists() else COMBINED_CHARTS_PT
        cmd = [
            sys.executable, "-u", str(PROJECT_ROOT / "train_ar.py"),
            "--run-name", run_name,
            "--stage", stage,
            "--charts-pt", str(charts_pt),
            "--quality-pt", str(QUALITY_TIERS_PT),
            "--events-pt", str(EVENTS_CACHE_PT),
            "--pretrain-steps", str(int(body.get("pretrain_steps", 16000))),
            "--sft-steps", str(int(body.get("sft_steps", 800))),
            "--muon-lr", str(float(body.get("muon_lr", 3.0e-3))),
            "--sft-muon-lr", str(float(body.get("sft_muon_lr", 2.5e-4))),
            "--grad-accum", str(int(body.get("grad_accum", 1))),
            "--sft-grad-accum", str(int(body.get("sft_grad_accum", 1))),
            "--compile-mode", str(body.get("compile_mode", "regional")),
        ]
        if stage == "sft" and (state.run_dir / "best_pretrain.pt").exists():
            cmd.extend(["--init-from", str(state.run_dir / "best_pretrain.pt")])
        if bool(body.get("no_wandb", False)):
            cmd.append("--no-wandb")

        log_f = open(state.run_dir / "train.log", "a", encoding="utf-8")
        proc = subprocess.Popen(
            cmd, cwd=str(PROJECT_ROOT), stdout=log_f, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        return web.json_response({"ok": True, "pid": proc.pid, "message": f"Started {run_name} ({stage}, PID {proc.pid})!"})

    async def api_resume(_req: web.Request) -> web.Response:
        if state.find_train_processes():
            return web.json_response({"error": "Training is already running."}, status=400)
        latest = state.run_dir / "latest.pt"
        if not latest.exists():
            return web.json_response({"error": "No latest.pt found to resume."}, status=400)
        charts_pt = COMBINED_CHARTS_SSD_PT if COMBINED_CHARTS_SSD_PT.exists() else COMBINED_CHARTS_PT
        pipe = state.read_pipeline_status()
        cmd = [
            sys.executable, "-u", str(PROJECT_ROOT / "train_ar.py"),
            "--run-name", state.run_name,
            "--stage", str(pipe.get("mode", "full")),
            "--charts-pt", str(charts_pt),
            "--quality-pt", str(QUALITY_TIERS_PT),
            "--events-pt", str(EVENTS_CACHE_PT),
            "--resume", str(latest),
            "--pretrain-steps", str(int(pipe.get("pretrain_max_steps") or 16000)),
            "--sft-steps", str(int(pipe.get("sft_max_steps") or 800)),
        ]
        log_f = open(state.run_dir / "train.log", "a", encoding="utf-8")
        proc = subprocess.Popen(
            cmd, cwd=str(PROJECT_ROOT), stdout=log_f, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        return web.json_response({"ok": True, "pid": proc.pid, "message": f"Resumed {state.run_name} (PID {proc.pid})!"})

    async def api_pause(_req: web.Request) -> web.Response:
        procs = state.find_train_processes()
        if not procs:
            return web.json_response({"error": "No running training process."}, status=400)
        n = 0
        for p in procs:
            for ch in state.get_process_tree(p):
                try:
                    ch.suspend(); n += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        return web.json_response({"ok": True, "message": f"Paused training ({n} processes frozen)."})

    async def api_unpause(_req: web.Request) -> web.Response:
        procs = state.find_train_processes()
        if not procs:
            return web.json_response({"error": "No paused training process."}, status=400)
        n = 0
        for p in procs:
            for ch in state.get_process_tree(p):
                try:
                    ch.resume(); n += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        return web.json_response({"ok": True, "message": f"Unpaused training ({n} processes resumed)."})

    async def api_stop(_req: web.Request) -> web.Response:
        procs = state.find_train_processes()
        if not procs:
            return web.json_response({"error": "Training is already stopped."}, status=400)
        flag = state.run_dir / ".save_and_stop"
        flag.write_text("stop", encoding="utf-8")
        for p in procs:
            for ch in state.get_process_tree(p):
                try:
                    ch.resume()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        for _ in range(30):
            await asyncio.sleep(0.3)
            if not state.find_train_processes():
                return web.json_response({"ok": True, "message": "Saved latest.pt and stopped cleanly!"})
        flag.unlink(missing_ok=True)
        for p in procs:
            for ch in reversed(state.get_process_tree(p)):
                try:
                    ch.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        return web.json_response({"ok": True, "message": "Terminated training process."})

    async def api_gen_val(req: web.Request) -> web.Response:
        body = await req.json()
        async with state.gen_lock:
            try:
                res = await asyncio.to_thread(
                    run_val_song_generation, state,
                    map_id=int(body["map_id"]),
                    ckpt_name=str(body["ckpt"]),
                    target_diff=float(body.get("diff", 15.0)),
                    quality_tier=int(body.get("quality_tier", 3)),
                    source_game=int(body.get("source_game", 0)),
                    ln_ratio=float(body.get("ln_ratio", 0.15)),
                    cfg_scale=float(body.get("cfg", 1.0)),
                    temperature=float(body.get("temp", 0.92)),
                    top_p=float(body.get("top_p", 0.94)),
                    steps=int(body.get("steps", 32)),
                    calibrate=bool(body.get("calibrate", True)),
                    device_pref=str(body.get("device", "gpu")),
                    gen_mode=str(body.get("mode", "single")),
                    mapset_tiers=body.get("mapset_tiers"),
                )
                return web.json_response(res)
            except Exception as e:
                traceback.print_exc()
                return web.json_response({"error": f"{type(e).__name__}: {e}"}, status=500)

    async def api_gen_upload(req: web.Request) -> web.Response:
        reader = await req.multipart()
        orig_name, params, saved_audio = "upload.mp3", {}, None
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "params":
                params = json.loads((await part.read()).decode("utf-8"))
            elif part.name == "file":
                orig_name = part.filename or "upload.mp3"
                ext = Path(orig_name).suffix.lower() or ".mp3"
                saved_audio = DASH_OUT_DIR / f"upload_{uuid.uuid4().hex[:8]}{ext}"
                with open(saved_audio, "wb") as f:
                    while True:
                        chunk = await part.read_chunk(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
        if saved_audio is None:
            return web.json_response({"error": "No audio uploaded."}, status=400)
        async with state.gen_lock:
            try:
                res = await asyncio.to_thread(
                    run_custom_audio_generation, state,
                    audio_path=saved_audio, orig_name=orig_name,
                    ckpt_name=str(params["ckpt"]),
                    target_diff=float(params.get("diff", 15.0)),
                    quality_tier=int(params.get("quality_tier", 3)),
                    source_game=int(params.get("source_game", 0)),
                    ln_ratio=float(params.get("ln_ratio", 0.15)),
                    cfg_scale=float(params.get("cfg", 1.0)),
                    temperature=float(params.get("temp", 0.92)),
                    top_p=float(params.get("top_p", 0.94)),
                    steps=int(params.get("steps", 32)),
                    calibrate=bool(params.get("calibrate", True)),
                    device_pref=str(params.get("device", "gpu")),
                    gen_mode=str(params.get("mode", "single")),
                    mapset_tiers=params.get("mapset_tiers"),
                )
                return web.json_response(res)
            except Exception as e:
                traceback.print_exc()
                return web.json_response({"error": f"{type(e).__name__}: {e}"}, status=500)

    async def api_download(req: web.Request) -> web.StreamResponse:
        rec = state.generated_items.get(req.match_info["gen_id"])
        if not rec:
            return web.Response(status=404)
        kind = req.match_info["kind"]
        idx_q = req.query.get("idx")
        if idx_q is not None and rec.get("charts") and kind in ("qua", "osu"):
            ci = int(idx_q)
            if 0 <= ci < len(rec["charts"]):
                p = Path(rec["charts"][ci][f"{kind}_path"])
                return web.FileResponse(p, headers={"Content-Disposition": f'attachment; filename="{p.name}"'}) if p.exists() else web.Response(status=404)
        key_map = {"qua": "qua_path", "qp": "qp_path", "osu": "osu_path", "osz": "osz_path"}
        k = key_map.get(kind)
        if not k or not rec.get(k):
            return web.Response(status=404)
        p = Path(rec[k])
        return web.FileResponse(p, headers={"Content-Disposition": f'attachment; filename="{p.name}"'}) if p.exists() else web.Response(status=404)

    async def api_games(_req: web.Request) -> web.Response:
        return web.json_response(detect_installed_games())

    async def api_import_game(req: web.Request) -> web.Response:
        rec = state.generated_items.get(req.match_info["gen_id"])
        game = req.match_info["game"].lower()
        if not rec:
            return web.json_response({"ok": False, "message": "Generated map not found."}, status=404)
        try:
            if game == "quaver":
                res = await asyncio.to_thread(import_to_quaver, Path(rec["qp_path"]))
            elif game == "osu":
                res = await asyncio.to_thread(import_to_osu, Path(rec["osz_path"]))
            else:
                return web.json_response({"ok": False, "message": f"Unknown game: {game}"}, status=400)
            return web.json_response(res)
        except Exception as e:
            return web.json_response({"ok": False, "message": f"{type(e).__name__}: {e}"}, status=500)

    async def api_audio(req: web.Request) -> web.StreamResponse:
        rec = state.generated_items.get(req.match_info["gen_id"])
        if not rec or not rec.get("audio_path"):
            return web.Response(status=404)
        p = Path(rec["audio_path"])
        return web.FileResponse(p) if p.exists() else web.Response(status=404)

    async def api_samples(_req: web.Request) -> web.Response:
        sdir = state.run_dir / "samples"
        out = []
        if sdir.exists():
            for d in sorted(sdir.iterdir(), reverse=True):
                if not d.is_dir():
                    continue
                files = []
                for f in sorted(d.glob("*.qua")):
                    m = SAMPLE_MAP_RE.match(f.name)
                    mid = int(m.group(1)) if m else None
                    td = float(m.group(2)) if m else None
                    meta = state.val_by_id.get(mid) if mid is not None else None
                    files.append({
                        "name": f.name, "size_kb": round(f.stat().st_size / 1024, 1),
                        "map_id": mid, "target_diff": td,
                        "title": meta["title"] if meta else f.stem, "artist": meta["artist"] if meta else "",
                    })
                if files:
                    out.append({"dir": d.name, "label": d.name.replace("_", " ").title(), "files": files})
        return web.json_response(out)

    async def api_sample_preview(req: web.Request) -> web.Response:
        dname, fname = req.query.get("dir", ""), req.query.get("file", "")
        p = (state.run_dir / "samples" / dname / fname).resolve()
        if not p.is_relative_to((state.run_dir / "samples").resolve()) or not p.exists():
            return web.json_response({"error": "Sample not found"}, status=404)
        return web.json_response(build_chart_preview_payload(p))

    async def api_sample_qp(req: web.Request) -> web.StreamResponse:
        dname, fname = req.query.get("dir", ""), req.query.get("file", "")
        p = (state.run_dir / "samples" / dname / fname).resolve()
        if not p.is_relative_to((state.run_dir / "samples").resolve()) or not p.exists():
            return web.Response(status=404)
        m = SAMPLE_MAP_RE.match(p.name)
        meta = state.val_by_id.get(int(m.group(1))) if m else None
        raw_audio = resolve_val_audio_path(meta)
        playable = await asyncio.to_thread(ensure_quaver_audio, raw_audio) if raw_audio else None
        qua_txt = p.read_text(encoding="utf-8", errors="replace")
        arc_audio = playable.name if playable else None
        if playable:
            if re.search(r"(?m)^AudioFile:.*$", qua_txt):
                qua_txt = re.sub(r"(?m)^AudioFile:.*$", f"AudioFile: '{playable.name}'", qua_txt, count=1)
            else:
                qua_txt = f"AudioFile: '{playable.name}'\n" + qua_txt
        qp = DASH_OUT_DIR / f"sample_{dname}_{p.stem}.qp"
        make_qp_zip(p, playable, qp, audio_arcname=arc_audio, qua_text_override=qua_txt)
        return web.FileResponse(qp, headers={"Content-Disposition": f'attachment; filename="{qp.name}"'})

    app.add_routes([
        web.get("/", index),
        web.get("/api/status", api_status),
        web.get("/api/checkpoints", api_checkpoints),
        web.get("/api/val_songs", api_val_songs),
        web.get("/api/val_audio/{map_id}", api_val_audio),
        web.get("/api/generate/progress", api_gen_progress),
        web.post("/api/train/start", api_train_start),
        web.post("/api/train/resume", api_resume),
        web.post("/api/train/pause", api_pause),
        web.post("/api/train/unpause", api_unpause),
        web.post("/api/train/stop", api_stop),
        web.post("/api/generate/val", api_gen_val),
        web.post("/api/generate/upload", api_gen_upload),
        web.get("/api/download/{gen_id}/{kind}", api_download),
        web.get("/api/games", api_games),
        web.post("/api/import/{gen_id}/{game}", api_import_game),
        web.get("/api/audio/{gen_id}", api_audio),
        web.get("/api/samples", api_samples),
        web.get("/api/sample_preview", api_sample_preview),
        web.get("/api/sample_qp", api_sample_qp),
    ])
    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    state = DashboardState(run_name=args.run_name)
    state.load_val_catalog()
    app = create_app(state)
    print(f"Cadence Dev Dashboard running at http://{args.host}:{args.port} (loaded {len(state.val_meta)} val songs)", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
