"""End-to-end 4K Quaver chart generator from raw audio (MP3/WAV/OGG/OPUS) + target difficulty.

Pipeline (~3-5s on RTX 3070):
  1. Beat tracking via `Beat This!` -> per-beat & downbeat timestamps -> 24-slot beat grid.
  2. Audio encoding via frozen `muscriptor-small` (100 Hz) + 48 kHz 16-dim onset flux.
  3. Full-song generation via EMA HourglassQuaverDiT + ReMDM sampler + CFG
     (automatically uses 2-chunk overlap outpainting if song > 512 beats).
  4. Deterministic LN cleanup + Quaver.API difficulty verification & optional 1-step
     closed-loop difficulty calibration (nudging target_diff if |actual - target| > 0.5).
  5. Exports a directly playable `.qua` file!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.ar_dataset import append_macro_audio_features
from model.ar_tokenizer import decode_ar_events_to_grid
from model.cadence import CadenceConfig, CadenceModel
from tools.audio_features import (
    N_FFT_HI,
    build_log_band_matrix,
    compute_48k_onset_features,
    extract_muscriptor_song,
)
from tools.qua_export import (
    beat_times_s_to_slot_times_ms,
    decode_tokens_to_hit_objects,
    write_qua_file,
)
from tools.quaver_diff import QuaMap, calculate_difficulty

try:
    from model.hourglass_dit import HourglassDiTConfig, HourglassQuaverDiT
except Exception:
    HourglassDiTConfig = None  # type: ignore[assignment]
    HourglassQuaverDiT = None  # type: ignore[assignment]

DEFAULT_MAPSET_TIERS: list[tuple[str, float]] = [
    ("Easy", 6.0),
    ("Normal", 11.0),
    ("Hard", 16.0),
    ("Insane", 22.0),
]

SLOTS_PER_BEAT = 24
SR_HI = 48_000
SR_MS = 16_000


def load_mono_audio(audio_path: Path, target_sr: int = SR_HI) -> tuple[np.ndarray, int]:
    """Decode any audio format (MP3/WAV/OGG/OPUS/FLAC/M4A) cleanly to mono float32."""
    try:
        wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
    except Exception:
        import subprocess
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(audio_path), "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "-",
        ]
        raw = subprocess.check_output(cmd)
        mono = np.frombuffer(raw, dtype=np.float32).copy()
        sr = target_sr
    return mono, sr


def smooth_beat_grid(
    raw_beats: np.ndarray,
    downbeats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean 50fps (20ms) quantization jitter and double/missed-beat glitches from Beat This!.

    Fits a clean constant-BPM linear grid when the track has steady tempo (giving 1 clean
    TimingPoint in Quaver instead of 100-400 fake bar lines!), or clean piecewise-constant
    segments if genuine tempo changes (>2.5 BPM) occur.
    """
    beats = np.asarray(raw_beats, dtype=np.float64)
    downbeats = np.asarray(downbeats, dtype=np.float64)

    # 1. Remove obvious double-beat / glitch intervals (< 0.62x median step)
    raw_dt = np.diff(beats)
    med_dt = float(np.median(raw_dt))
    clean_beats = [beats[0]]
    for b in beats[1:]:
        if b - clean_beats[-1] >= 0.62 * med_dt:
            clean_beats.append(b)
    beats = np.asarray(clean_beats, dtype=np.float64)
    if len(beats) < 4:
        beats = np.asarray(raw_beats, dtype=np.float64)

    dt = np.diff(beats)
    med_dt = float(np.median(dt))

    # 2. Check if a single clean constant-BPM linear grid fits all beats within ±45ms (p90 < 30ms)
    # Assign integer beat index k_i using cumulative rounded steps so missed beats don't skew slope
    ks = [0]
    for d in dt:
        step = max(1, int(round(d / med_dt)))
        ks.append(ks[-1] + step)
    ks_arr = np.asarray(ks, dtype=np.float64)
    slope, intercept = np.polyfit(ks_arr, beats, 1)
    resid_ms = np.abs(beats - (intercept + slope * ks_arr)) * 1000.0
    p90_err_ms = float(np.percentile(resid_ms, 90))
    # Refit on inliers (<45ms) so 1-2 Beat This! outlier beats never break a constant-BPM track
    inliers = resid_ms <= 45.0
    if inliers.sum() >= max(8, int(0.85 * len(beats))):
        slope, intercept = np.polyfit(ks_arr[inliers], beats[inliers], 1)
        resid_ms = np.abs(beats - (intercept + slope * ks_arr)) * 1000.0
        p90_err_ms = float(np.percentile(resid_ms, 90))
    p95_err_ms = float(np.percentile(resid_ms, 95))

    if p90_err_ms <= 18.0 and p95_err_ms <= 32.0:
        # Constant-BPM track! Only snap to exact integer within +-0.005 BPM (<7ms drift over 3 min!)
        raw_bpm = 60.0 / slope
        if abs(raw_bpm - round(raw_bpm)) <= 0.005:
            clean_bpm = float(round(raw_bpm))
        else:
            clean_bpm = float(round(raw_bpm, 3))
        clean_bpm = float(np.clip(clean_bpm, 40.0, 400.0))
        beat_step = 60.0 / clean_bpm
        # Re-center offset to minimize median phase residual against Beat This! beats
        offset = float(np.median(beats - ks_arr * beat_step))
        n_total_beats = int(ks_arr[-1]) + 1
        fitted_beats = offset + np.arange(n_total_beats + 1, dtype=np.float64) * beat_step
        beat_bpms = np.full(n_total_beats, clean_bpm, dtype=np.float32)
    else:
        # Variable-BPM track: segment into smooth piecewise-constant BPM runs (merging jitter within ±3.5 BPM)
        # First fill any missed single-beat gaps (dt ~ 2x local median)
        filled = [beats[0]]
        for i in range(1, len(beats)):
            loc_dt = float(np.median(dt[max(0, i - 4) : min(len(dt), i + 4)]))
            gap = beats[i] - filled[-1]
            n_sub = max(1, int(round(gap / max(0.15, loc_dt))))
            if n_sub <= 4:
                for j in range(1, n_sub + 1):
                    filled.append(filled[-1] + gap / n_sub)
            else:
                filled.append(beats[i])
        beats = np.asarray(filled, dtype=np.float64)
        dt = np.diff(beats).clip(60.0 / 400.0, 60.0 / 40.0)
        inst_bpms = 60.0 / dt

        # Smooth instantaneous BPM with 5-beat rolling median, then cluster into segments within ±3.5 BPM
        sm_bpms = np.array(
            [float(np.median(inst_bpms[max(0, i - 2) : min(len(inst_bpms), i + 3)])) for i in range(len(inst_bpms))],
            dtype=np.float64,
        )
        segs: list[tuple[int, int]] = []
        s0 = 0
        seg_ref = sm_bpms[0]
        for i in range(1, len(sm_bpms)):
            if abs(sm_bpms[i] - seg_ref) > 3.5 and (i - s0) >= 4:
                segs.append((s0, i))
                s0 = i
                seg_ref = sm_bpms[i]
        segs.append((s0, len(sm_bpms)))

        fitted_list: list[float] = []
        bpm_list: list[float] = []
        for a, b in segs:
            seg_beats = beats[a : b + 1]
            k_loc = np.arange(len(seg_beats), dtype=np.float64)
            sl, ic = np.polyfit(k_loc, seg_beats, 1)
            seg_bpm = float(np.clip(60.0 / max(1e-4, sl), 40.0, 400.0))
            if abs(seg_bpm - round(seg_bpm)) <= 0.12:
                seg_bpm = float(round(seg_bpm))
            else:
                seg_bpm = float(round(seg_bpm, 2))
            step_s = 60.0 / seg_bpm
            t_start = float(np.median(seg_beats - k_loc * step_s))
            if fitted_list:
                # Keep beat timestamps strictly monotonic across segment boundary
                t_start = max(t_start, fitted_list[-1] + 0.5 * step_s)
            for j in range(b - a):
                fitted_list.append(t_start + j * step_s)
                bpm_list.append(seg_bpm)
        # Append final beat end
        fitted_list.append(fitted_list[-1] + 60.0 / bpm_list[-1])
        fitted_beats = np.asarray(fitted_list, dtype=np.float64)
        beat_bpms = np.asarray(bpm_list, dtype=np.float32)

    # Align bar positions (0..3) from detected downbeats onto fitted beat grid
    n_b = len(beat_bpms)
    bar_pos = np.zeros(n_b, dtype=np.uint8)
    db_votes = [0, 0, 0, 0]
    db_set = set()
    for db in downbeats:
        idx = int(np.argmin(np.abs(fitted_beats[:n_b] - db)))
        if abs(fitted_beats[idx] - db) < 0.08:
            db_set.add(idx)
            db_votes[idx % 4] += 1
    if len(set(beat_bpms.tolist())) == 1 and sum(db_votes) > 0:
        # Clean constant 4/4 phase across entire song
        phase = int(np.argmax(db_votes))
        for i in range(n_b):
            bar_pos[i] = (i - phase) % 4
    else:
        cur = 0
        for i in range(n_b):
            if i in db_set:
                cur = 0
            bar_pos[i] = cur % 4
            cur += 1

    return fitted_beats.astype(np.float32), bar_pos, beat_bpms


def detect_beats_beat_this(audio_path: Path, device: str = "cuda") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Beat This! and fit a clean jitter-free constant/piecewise-constant beat grid."""
    from beat_this.inference import Audio2Beats

    mono, sr = load_mono_audio(audio_path, target_sr=SR_HI)
    # Beat This! uses complex STFT internally; run on CUDA if available, else safely on CPU
    bt_dev = "cuda" if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    a2b = Audio2Beats(checkpoint_path="final0", device=bt_dev, dbn=False)
    beats, downbeats = a2b(mono, sr)
    beats = np.asarray(beats, dtype=np.float64)
    downbeats = np.asarray(downbeats, dtype=np.float64)

    if len(beats) < 4:
        raise RuntimeError(f"Beat This! found too few beats ({len(beats)}) in {audio_path}")

    return smooth_beat_grid(beats, downbeats)


@torch.inference_mode()
def encode_audio_to_beat_grid(
    audio_path: Path,
    beat_times_s: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Decode audio -> muscriptor-small (100 Hz) + 48 kHz onset flux -> interpolate onto 24 slots/beat."""
    from muscriptor.transcription_model import TranscriptionModel

    mono, sr = load_mono_audio(audio_path, target_sr=SR_HI)
    mono_48k = soxr.resample(mono, sr, SR_HI, quality="HQ").astype(np.float32) if sr != SR_HI else mono
    mono_16k = soxr.resample(mono_48k, SR_HI, SR_MS, quality="HQ").astype(np.float32)

    stft_dev = device if device.type in ("cuda", "cpu") else torch.device("cpu")
    win_hi = torch.hann_window(N_FFT_HI, device=stft_dev)
    band_mat = build_log_band_matrix(stft_dev)
    onset_feat = compute_48k_onset_features(torch.from_numpy(mono_48k).to(stft_dev), win_hi, band_mat).to(device)

    use_bf16 = (device.type == "cuda") and bool(torch.cuda.is_bf16_supported())
    use_fp16 = (device.type == "cuda") and (not use_bf16)
    ms_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    chunk_bs = 32 if device.type == "cuda" else 8
    tm = TranscriptionModel.load_model("small", device=device, dtype=ms_dtype)
    lm = tm._model.eval()
    lm.condition_provider.float()
    ms_emb = extract_muscriptor_song(mono_16k, lm, chunk_batch_size=chunk_bs, device=device)

    T = min(ms_emb.shape[0], onset_feat.shape[0])
    out_dtype = torch.float16 if device.type == "cuda" else torch.float32
    full_feat = torch.cat([ms_emb[:T].to(out_dtype), onset_feat[:T].to(out_dtype)], dim=-1)  # [T, 784]

    # Linearly interpolate onto 24-slot beat grid (CPU interpolation for DirectML safety, then move)
    interp_dev = device if device.type in ("cuda", "cpu") else torch.device("cpu")
    full_i = full_feat.to(interp_dev)
    bt_t = torch.from_numpy(beat_times_s).to(device=interp_dev, dtype=torch.float32)
    starts = bt_t[:-1, None]
    ends = bt_t[1:, None]
    fracs = torch.arange(SLOTS_PER_BEAT, device=interp_dev, dtype=torch.float32)[None, :] / SLOTS_PER_BEAT
    slot_times_s = (starts + fracs * (ends - starts)).reshape(-1)

    f = slot_times_s * 100.0
    in_bounds = (f >= -0.5) & (f <= float(T) - 0.5)
    f_c = f.clamp(0.0, max(0.0, float(T - 1) - 1e-4))
    f0 = f_c.long()
    f1 = (f0 + 1).clamp(max=T - 1)
    w = (f_c - f0.float()).to(out_dtype).unsqueeze(-1)
    audio_grid = full_i[f0] + w * (full_i[f1] - full_i[f0])
    audio_grid[~in_bounds] = 0.0
    return audio_grid.unsqueeze(0).to(device=device, dtype=ms_dtype)  # [1, L, 784]


def score_candidate_chart(
    objs: list,
    beat_times_s: np.ndarray,
    target_diff: float,
    audio_e1b: np.ndarray | None = None,
) -> tuple[float, float, dict[str, float]]:
    """Composite candidate ranker (lower score is better): difficulty + anti-loop + audio sync + coverage."""
    if not objs:
        return 1e6, 0.0, {"q4_u4": 0.0, "p4_max": 1.0, "max_gap_s": 99.0, "bar_ecorr": 0.0, "coverage": 0.0}
    t0 = float(beat_times_s[0]) * 1000.0
    t1 = float(beat_times_s[-1]) * 1000.0
    span = max(1.0, t1 - t0)
    shifted = [
        type(h)(
            start_time=max(0, int(round(h.start_time - t0))),
            lane=h.lane,
            end_time=max(0, int(round(h.end_time - t0))) if h.end_time > h.start_time else 0,
        )
        for h in objs
    ]
    calc_diff = float(calculate_difficulty(QuaMap(mode="Keys4", hit_objects=shifted), rate=1.0))
    diff_err = abs(calc_diff - target_diff)

    # Group simultaneous hits into events for pattern & gap metrics
    s_objs = sorted(objs, key=lambda h: (h.start_time, h.lane))
    events: list[list] = []
    for h in s_objs:
        if events and abs(h.start_time - events[-1][0]) <= 5:
            events[-1][1].append(h.lane)
        else:
            events.append([h.start_time, [h.lane]])

    q_len = span / 4.0
    q_u4s, q_p4s = [], []
    for qi in range(4):
        lo, hi = t0 + qi * q_len, t0 + (qi + 1) * q_len
        q_ev = [e for e in events if lo <= e[0] < hi]
        pats = [tuple(sorted(e[1])) for e in q_ev]
        if len(pats) >= 6:
            ng4 = [tuple(pats[i : i + 4]) for i in range(len(pats) - 3)]
            q_u4s.append(len(set(ng4)) / len(ng4))
            q_p4s.append(sum(1 for i in range(4, len(pats)) if pats[i] == pats[i - 4]) / (len(pats) - 4))
        else:
            q_u4s.append(0.0)
            q_p4s.append(1.0)
    q4_u4 = q_u4s[3]
    min_u4 = min(q_u4s[1:]) if len(q_u4s) >= 4 else q4_u4
    p4_max = max(q_p4s)
    gaps = [(events[i + 1][0] - events[i][0]) / 1000.0 for i in range(len(events) - 1)]
    max_gap_s = max(gaps) if gaps else span / 1000.0
    last_t = max(max(h.start_time, h.end_time) for h in s_objs)
    coverage = float(np.clip((last_t - t0) / span, 0.0, 1.0))

    bar_ecorr = 0.0
    if audio_e1b is not None and len(beat_times_s) >= 16:
        n_bars = (len(beat_times_s) - 1) // 4
        if n_bars >= 4:
            nb = np.zeros(n_bars, dtype=np.float32)
            ab = np.zeros(n_bars, dtype=np.float32)
            for b in range(n_bars):
                blo, bhi = float(beat_times_s[b * 4]) * 1000.0, float(beat_times_s[(b + 1) * 4]) * 1000.0
                nb[b] = sum(1 for h in s_objs if blo <= h.start_time < bhi)
                s0, s1 = b * 96, min(len(audio_e1b), (b + 1) * 96)
                if s1 > s0:
                    ab[b] = float(np.mean(audio_e1b[s0:s1]))
            if np.std(nb) > 1e-5 and np.std(ab) > 1e-5:
                bar_ecorr = float(np.corrcoef(nb, ab)[0, 1])

    # Composite loss: prioritize accurate difficulty while strongly rejecting collapsed loops & dead gaps!
    loop_pen = max(0.0, 0.35 - min_u4) * 14.0 + max(0.0, p4_max - 0.38) * 10.0
    gap_pen = max(0.0, max_gap_s - 4.5) * 0.8 + max(0.0, 0.85 - coverage) * 12.0
    sync_bonus = -1.5 * max(-0.2, bar_ecorr)
    score = diff_err + loop_pen + gap_pen + sync_bonus
    return score, calc_diff, {
        "q4_u4": q4_u4, "p4_max": p4_max, "max_gap_s": max_gap_s,
        "bar_ecorr": bar_ecorr, "coverage": coverage,
    }


@torch.inference_mode()
def generate_full_chart_ar_candidates(
    model: CadenceModel,
    audio_grid: torch.Tensor,      # [1, L, 784] or [1, L, 790]
    beat_bar_pos: np.ndarray,
    beat_bpms: np.ndarray,
    *,
    diffs: list[float],
    quality_tier: int = 3,
    source_game: int = 0,
    cfg_scale: float = 1.0,
    audio_cfg_scale: float | None = None,
    temperature: float = 0.92,
    top_p: float = 0.94,
    max_events: int = 4096,
    anti_loop: bool = True,
    progress_cb=None,
) -> list[np.ndarray]:
    """Encode 1 song ONCE and decode len(diffs) candidate charts in parallel via Cadence."""
    device = audio_grid.device
    if audio_grid.shape[-1] == 784:
        audio_grid = append_macro_audio_features(audio_grid[0]).unsqueeze(0)
    B_beats = len(beat_bpms)
    sub_beat = torch.arange(SLOTS_PER_BEAT, device=device, dtype=torch.long).repeat(B_beats).unsqueeze(0)
    bar_beat = torch.from_numpy(beat_bar_pos).to(device=device, dtype=torch.long).repeat_interleave(SLOTS_PER_BEAT).unsqueeze(0)
    log_bpm = torch.log(torch.from_numpy(beat_bpms).to(device=device, dtype=torch.float32).clamp(40.0, 400.0) / 140.0).repeat_interleave(SLOTS_PER_BEAT).unsqueeze(0)
    ev_list = model.generate_ar_candidates(
        audio_grid, sub_beat, bar_beat, log_bpm,
        diffs=diffs, quality_tier=quality_tier, source_game=source_game,
        cfg_scale=cfg_scale, audio_cfg_scale=audio_cfg_scale,
        temperature=temperature, top_p=top_p, max_events=max_events,
        anti_loop=anti_loop, progress_cb=progress_cb,
    )
    L_slots = B_beats * SLOTS_PER_BEAT
    return [decode_ar_events_to_grid(ev, L_slots) for ev in ev_list]


@torch.inference_mode()
def generate_mapset_ar(
    model: CadenceModel,
    audio_grid: torch.Tensor,      # [1, L, 784] or [1, L, 790]
    beat_times_s: np.ndarray,
    beat_bar_pos: np.ndarray,
    beat_bpms: np.ndarray,
    *,
    tiers: list[tuple[str, float]] | None = None,
    candidates_per_tier: int = 4,
    audio_cfg_scale: float | None = None,
    temperature: float = 0.92,
    top_p: float = 0.94,
    max_events: int = 4096,
    anti_loop: bool = True,
    progress_cb=None,
) -> list[dict]:
    """Generate a full multi-difficulty mapset (default 4 difficulties) from one pre-encoded song.

    For each tier, rolls out `candidates_per_tier` parallel candidates (4 on CUDA/ROCm, 2 on CPU/DirectML)
    around the target difficulty and picks the highest-musicality / lowest-error chart via `score_candidate_chart`.
    """
    use_tiers = list(tiers or DEFAULT_MAPSET_TIERS)
    if audio_grid.shape[-1] == 784:
        audio_grid = append_macro_audio_features(audio_grid[0]).unsqueeze(0)
    slot_ms = beat_times_s_to_slot_times_ms(beat_times_s)
    e1b_np = (
        np.maximum(0.0, audio_grid[0, :, 768:784].float().cpu().numpy()).mean(axis=-1)
        if audio_grid.shape[-1] >= 784
        else None
    )
    eff_acfg = (1.5 if getattr(model, "use_audio_cfg", False) else 1.0) if audio_cfg_scale is None else audio_cfg_scale
    k = max(1, min(4, int(candidates_per_tier)))
    offsets_by_k = {
        1: (0.0,),
        2: (-0.5, 1.0),
        3: (-1.0, 0.0, 1.5),
        4: (-1.0, 0.0, 1.0, 2.5),
    }
    offs = offsets_by_k[k]
    n_tiers = len(use_tiers)
    results: list[dict] = []

    for t_idx, (tier_name, target_diff) in enumerate(use_tiers):
        target_f = float(np.clip(float(target_diff), 1.0, 30.0))
        cand_diffs = [float(np.clip(target_f + off, 0.5, 32.0)) for off in offs]

        def _tier_cb(frac: float, ev_n: int, fin: int, _ti=t_idx, _tn=tier_name, _td=target_f) -> None:
            if progress_cb is not None:
                progress_cb((_ti + frac) / max(1, n_tiers), _ti, n_tiers, _tn, _td, ev_n)

        if len(beat_bpms) <= 1024 and k > 1:
            cand_toks = generate_full_chart_ar_candidates(
                model, audio_grid, beat_bar_pos, beat_bpms,
                diffs=cand_diffs, cfg_scale=1.0, audio_cfg_scale=eff_acfg,
                temperature=temperature, top_p=top_p, max_events=max_events,
                anti_loop=anti_loop, progress_cb=_tier_cb,
            )
        else:
            cand_toks = [
                generate_full_chart_ar(
                    model, audio_grid, beat_bar_pos, beat_bpms,
                    target_diff=target_f, cfg_scale=1.0, audio_cfg_scale=eff_acfg,
                    temperature=temperature, top_p=top_p, max_beats=1024,
                    max_events=max_events, anti_loop=anti_loop, progress_cb=_tier_cb,
                )
            ]

        best_sc, best_toks, best_objs, best_diff, best_diag = float("inf"), None, [], 0.0, {}
        for toks in cand_toks:
            objs = decode_tokens_to_hit_objects(toks, slot_ms)
            sc, calc_diff, diag = score_candidate_chart(objs, beat_times_s, target_f, e1b_np)
            if sc < best_sc:
                best_sc, best_toks, best_objs, best_diff, best_diag = sc, toks, objs, calc_diff, diag

        results.append({
            "tier_name": tier_name,
            "target_diff": round(target_f, 2),
            "actual_diff": round(float(best_diff), 2),
            "tokens": best_toks,
            "objs": best_objs,
            "notes": len(best_objs),
            "ln_pct": round(sum(1 for h in best_objs if h.end_time > h.start_time) / max(1, len(best_objs)) * 100.0, 1),
            "left_pct": round(sum(1 for h in best_objs if h.lane <= 2) / max(1, len(best_objs)) * 100.0, 1),
            "diag": best_diag,
        })

    return results


@torch.inference_mode()
def generate_full_chart_ar(
    model: CadenceModel,
    audio_grid: torch.Tensor,      # [1, L, 784] or [1, L, 790]
    beat_bar_pos: np.ndarray,
    beat_bpms: np.ndarray,
    *,
    target_diff: float,
    quality_tier: int = 3,
    source_game: int = 0,
    cfg_scale: float = 1.0,
    audio_cfg_scale: float | None = None,
    temperature: float = 0.92,
    top_p: float = 0.94,
    max_beats: int = 1024,
    max_events: int = 4096,
    anti_loop: bool = True,
    progress_cb=None,
) -> np.ndarray:
    """Generate lossless 24-slot/beat tokens [L] via Cadence (full-song up to 1024 beats, else chunked)."""
    device = audio_grid.device
    if audio_grid.shape[-1] == 784:
        audio_grid = append_macro_audio_features(audio_grid[0]).unsqueeze(0)
    B_beats = len(beat_bpms)
    sub_beat = torch.arange(SLOTS_PER_BEAT, device=device, dtype=torch.long).repeat(B_beats).unsqueeze(0)
    bar_beat = torch.from_numpy(beat_bar_pos).to(device=device, dtype=torch.long).repeat_interleave(SLOTS_PER_BEAT).unsqueeze(0)
    log_bpm = torch.log(torch.from_numpy(beat_bpms).to(device=device, dtype=torch.float32).clamp(40.0, 400.0) / 140.0).repeat_interleave(SLOTS_PER_BEAT).unsqueeze(0)

    if B_beats <= max_beats:
        ev_toks = model.generate_ar(
            audio_grid, sub_beat, bar_beat, log_bpm,
            diff=target_diff, quality_tier=quality_tier, source_game=source_game,
            cfg_scale=cfg_scale, audio_cfg_scale=audio_cfg_scale,
            temperature=temperature, top_p=top_p, max_events=max_events,
            anti_loop=anti_loop, progress_cb=progress_cb,
        )
        return decode_ar_events_to_grid(ev_toks, B_beats * SLOTS_PER_BEAT)

    # Clean chunked generation for marathon tracks > max_beats
    out = np.zeros(B_beats * SLOTS_PER_BEAT, dtype=np.uint8)
    b0 = 0
    while b0 < B_beats:
        b1 = min(B_beats, b0 + max_beats)
        s0, s1 = b0 * SLOTS_PER_BEAT, b1 * SLOTS_PER_BEAT
        def _chunk_cb(frac: float, ev_n: int, fin: int, _b0=b0, _b1=b1) -> None:
            if progress_cb is not None:
                total_frac = (_b0 + frac * (_b1 - _b0)) / max(1, B_beats)
                progress_cb(total_frac, ev_n, fin)
        ev_toks = model.generate_ar(
            audio_grid[:, s0:s1], sub_beat[:, s0:s1], bar_beat[:, s0:s1], log_bpm[:, s0:s1],
            diff=target_diff, quality_tier=quality_tier, source_game=source_game,
            cfg_scale=cfg_scale, audio_cfg_scale=audio_cfg_scale,
            temperature=temperature, top_p=top_p, max_events=max_events,
            anti_loop=anti_loop, progress_cb=_chunk_cb if progress_cb is not None else None,
        )
        out[s0:s1] = decode_ar_events_to_grid(ev_toks, s1 - s0)
        b0 = b1
    return out


@torch.inference_mode()
def generate_full_chart(
    model: HourglassQuaverDiT,
    audio_grid: torch.Tensor,      # [1, L, 784]
    beat_bar_pos: np.ndarray,
    beat_bpms: np.ndarray,
    *,
    target_diff: float,
    ln_ratio: float | None = None,
    source_game: int = 0,
    steps: int = 32,
    cfg_scale: float = 1.5,
    temperature: float = 0.80,
    remask_prob: float = 0.08,
    max_beats: int = 512,
) -> np.ndarray:
    """Generate tokens [L] (single full-song pass if <=max_beats, else overlap outpainting)."""
    device = audio_grid.device
    B_beats = len(beat_bpms)
    sub_beat = torch.arange(SLOTS_PER_BEAT, device=device, dtype=torch.long).repeat(B_beats).unsqueeze(0)
    bar_beat = torch.from_numpy(beat_bar_pos).to(device=device, dtype=torch.long).repeat_interleave(SLOTS_PER_BEAT).unsqueeze(0)
    log_bpm = torch.log(torch.from_numpy(beat_bpms).to(device=device, dtype=torch.float32).clamp(40.0, 400.0) / 140.0).repeat_interleave(SLOTS_PER_BEAT).unsqueeze(0)

    if B_beats <= max_beats:
        toks = model.sample_remdm(
            audio_grid, sub_beat, bar_beat, log_bpm,
            diff=target_diff, ln_ratio=ln_ratio, source_game=source_game,
            steps=steps, cfg_scale=cfg_scale, temperature=temperature, remask_prob=remask_prob,
        )
        return toks[0].cpu().numpy().astype(np.uint8)

    # Overlap outpainting for long songs > max_beats
    overlap = 128
    stride = max_beats - overlap
    out = torch.full((1, B_beats * SLOTS_PER_BEAT), -1, device=device, dtype=torch.long)
    b0 = 0
    while b0 < B_beats:
        b1 = min(B_beats, b0 + max_beats)
        s0, s1 = b0 * SLOTS_PER_BEAT, b1 * SLOTS_PER_BEAT
        fixed = out[:, s0:s1]
        chunk_toks = model.sample_remdm(
            audio_grid[:, s0:s1], sub_beat[:, s0:s1], bar_beat[:, s0:s1], log_bpm[:, s0:s1],
            diff=target_diff, ln_ratio=ln_ratio, source_game=source_game,
            steps=steps, cfg_scale=cfg_scale, temperature=temperature, remask_prob=remask_prob,
            fixed_tokens=fixed,
        )
        out[:, s0:s1] = chunk_toks
        if b1 >= B_beats:
            break
        b0 += stride
    return out[0].cpu().numpy().astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--diff", type=float, required=True, help="Target Quaver difficulty (1..30)")
    p.add_argument("--ln-ratio", type=float, default=None, help="Optional LN ratio (only used by legacy v5 ckpts; ignored by v6 Auto-LN)")
    p.add_argument("--style-game", type=str, default="quaver", choices=["quaver", "osu"], help="Style token for combined checkpoints")
    p.add_argument("--quality-tier", type=int, default=3, choices=[0, 1, 2, 3], help="Quality tier for Cadence (legacy v7) (3=Top 20% Banger)")
    p.add_argument("--top-p", type=float, default=0.95, help="Nucleus top-p for Cadence (legacy v7)")
    p.add_argument("--out", type=Path, default=Path("outputs/generated.qua"))
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--temp", type=float, default=0.95)
    p.add_argument("--calibrate", action="store_true", default=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    print(f"1/4 Beat tracking {args.audio.name} with Beat This!...")
    beat_times_s, beat_bar_pos, beat_bpms = detect_beats_beat_this(args.audio, device=str(device))
    print(f"    Detected {len(beat_bpms)} beats (median BPM {np.median(beat_bpms):.1f}).")

    print("2/4 Encoding audio with frozen muscriptor-small + 48 kHz onset flux...")
    audio_grid = encode_audio_to_beat_grid(args.audio, beat_times_s, device)

    print(f"3/4 Loading checkpoint {args.ckpt.name}...")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    is_ar = (ckpt.get("arch") in ("cadence", "quaver_ar")) or (ckpt.get("cfg", {}).get("arch") in ("cadence", "quaver_ar"))
    if is_ar:
        valid_f = set(CadenceConfig.__dataclass_fields__.keys())
        cfg = CadenceConfig(**{k: v for k, v in ckpt["cfg"].items() if k in valid_f})
        model = CadenceModel(cfg).to(device=device, dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32)).eval()
        raw_sd = ckpt.get("ema_model") or ckpt["model"]
        sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
        model.load_state_dict(sd)
        ln_desc = "Cadence Full-Song" if getattr(cfg, "diff_only", False) else f"Cadence (legacy v7) Auto-LN (Q{args.quality_tier}, {args.style_game})"
    else:
        cfg = HourglassDiTConfig(**ckpt["cfg"])
        model = HourglassQuaverDiT(cfg).to(device).eval()
        model.load_state_dict(ckpt.get("ema_model") or ckpt["model"])
        uses_ln = bool(getattr(model.cfg, "use_ln_cond", True))
        eff_ln = (0.15 if args.ln_ratio is None else args.ln_ratio) if uses_ln else None
        ln_desc = f"LN={eff_ln:.0%}" if uses_ln else "Auto-LN & Auto-Style (audio-driven)"

    print(f"4/4 Generating 4K chart (target diff={args.diff:.2f}, {ln_desc})...")
    cond_diff = args.diff
    best_toks = None
    best_err = float("inf")
    best_calc = 0.0

    source_game = 0 if args.style_game == "quaver" else 1
    slot_ms = beat_times_s_to_slot_times_ms(beat_times_s)
    if is_ar and args.calibrate and len(beat_bpms) <= 512:
        cand_diffs = [float(np.clip(args.diff + off, 0.5, 32.0)) for off in (-1.0, 0.0, 1.5, 3.5)]
        cand_toks = generate_full_chart_ar_candidates(
            model, audio_grid, beat_bar_pos, beat_bpms,
            diffs=cand_diffs, quality_tier=args.quality_tier, source_game=source_game,
            cfg_scale=args.cfg, temperature=args.temp, top_p=args.top_p,
        )
        for ci, (cd, toks) in enumerate(zip(cand_diffs, cand_toks), 1):
            objs = decode_tokens_to_hit_objects(toks, slot_ms)
            calc = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=objs), rate=1.0)
            err = abs(calc - args.diff)
            print(f"    Candidate {ci}/4: cond_diff={cd:.2f} -> actual Quaver diff={calc:.2f} (err={err:.2f}, notes={len(objs)})")
            if err < best_err:
                best_err, best_toks, best_calc = err, toks, calc
    else:
        for attempt in range(3 if args.calibrate else 1):
            if is_ar:
                toks = generate_full_chart_ar(
                    model, audio_grid, beat_bar_pos, beat_bpms,
                    target_diff=cond_diff, quality_tier=args.quality_tier, source_game=source_game,
                    cfg_scale=args.cfg, temperature=args.temp, top_p=args.top_p,
                )
            else:
                toks = generate_full_chart(
                    model, audio_grid, beat_bar_pos, beat_bpms,
                    target_diff=cond_diff, ln_ratio=eff_ln, source_game=source_game,
                    steps=args.steps, cfg_scale=args.cfg, temperature=args.temp,
                )
            objs = decode_tokens_to_hit_objects(toks, slot_ms)
            calc = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=objs), rate=1.0)
            err = abs(calc - args.diff)
            print(f"    Attempt {attempt+1}: cond_diff={cond_diff:.2f} -> actual Quaver diff={calc:.2f} (err={err:.2f}, notes={len(objs)})")
            if err < best_err:
                best_err, best_toks, best_calc = err, toks, calc
            if err <= 0.5:
                break
            cond_diff = max(0.5, min(32.0, cond_diff + (args.diff - calc)))

    write_qua_file(
        args.out, best_toks, beat_times_s, beat_bpms,
        audio_file=args.audio.name,
        title=args.audio.stem,
        difficulty_name=f"AI {best_calc:.2f}",
    )
    print(f"\nDone in {time.perf_counter() - t0:.1f}s! Wrote {args.out} (Quaver diff={best_calc:.2f}).")


if __name__ == "__main__":
    main()
