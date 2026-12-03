"""High-Throughput Training Script for QuaverAR v7-Turbo (41.8M Encoder-Decoder AR Transformer).

Hardware & Algorithmic Stack (RTX 3070 8 GB, ~58-64k tok/s, ~1.2h full Pretrain + SFT):
  - Zero-padding 1D FlexAttention sequence packing with Multi-Difficulty Shared Song Encoding
    (exact beat-grid grouping -> encode each song ONCE for 2..6 charts, exact static shapes -> 0 recompiles)
  - Pre-encoded lossless AR event cache (30.75M tokens, 0 CPU tokenization overhead)
  - Dual-drive C: NVMe + D: HDD interleaved ThreadedPackedLoader + async CUDAPrefetcher
    (GPU-side INT8 audio interpolation & macro features, ~0.15 ms BlockMask table construction)
  - Regional Triton compilation (enc_blocks, dec_blocks, fine stem, dec embed, fused head+CE loss)
  - 0-FLOP Modded-NanoGPT U-Net decoder skips + ResFormer layer-0 Value Residuals
  - Shape-canonicalized FastBatchedMuon (Polar Express ns=3, compiled bmm, momentum warmup 0.85->0.95)
    + Fused AdamW + strided foreach FastEMA
  - Zero-sync training loop (GPU-side loss accumulation) + parallel batched KV-cached 6-song evals
  - Stage 1 Pretrain (all 17,905 charts, Q0..Q3) -> automatic Stage 2 Top-20% Banger SFT (~3,587 Q3 charts)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))

from model.ar_dataset import (
    ARTokenBudgetBatchSampler,
    CUDAPrefetcher,
    PackedSongBatchSampler,
    PackedSongGroupDataset,
    QuaverARDataset,
    ThreadedPackedLoader,
    collate_ar_batch,
)
from model.ar_tokenizer import PAD_ID, decode_ar_events_to_grid
from model.fast_muon import FastBatchedMuon, FastEMA
from model.quaver_ar import QuaverAR, QuaverARConfig
from tools.qua_export import (
    beat_times_s_to_slot_times_ms,
    decode_tokens_to_hit_objects,
    write_qua_file,
)
from tools.quaver_diff import QuaMap, calculate_difficulty
from train import onset_f1_ms, seed_everything, wsd_lr_mult

CKPT_ROOT = PROJECT_ROOT / "checkpoints"
DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_COMBINED_PT = DATA_ROOT / "combined" / "charts_4k_combined.pt"
DEFAULT_QUALITY_PT = DATA_ROOT / "combined" / "quality_tiers.pt"
DEFAULT_EVENTS_PT = DATA_ROOT / "combined" / "ar_events_cache.pt"


def write_pipeline_status(run_dir: Path, payload: dict[str, Any]) -> None:
    tmp = run_dir / "pipeline_status.json.tmp"
    dst = run_dir / "pipeline_status.json"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, dst)


def clean_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return un-prefixed state_dict safe for loading into compiled or eager QuaverAR."""
    return {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()}


def _apply_packed_audio_aug(
    audio: torch.Tensor,
    audio_valid: torch.Tensor,
    audio_noise_std: float,
    audio_chan_drop: float,
) -> torch.Tensor:
    if audio_noise_std <= 0.0 and audio_chan_drop <= 0.0:
        return audio
    dt = audio.dtype
    out = audio
    if audio_noise_std > 0.0:
        noise = torch.randn_like(out) * audio_noise_std
        out = out * (1.0 + noise)
    if audio_chan_drop > 0.0:
        keep_p = max(0.1, 1.0 - audio_chan_drop)
        cm = (torch.rand((1, 1, out.shape[-1]), device=out.device) < keep_p).to(dt) * (1.0 / keep_p)
        out = out * cm
    return out * audio_valid.unsqueeze(-1).to(dt)


def _compute_chart_anti_collapse_metrics(
    gen_objs: list[Any],
    bt_s: np.ndarray,
    audio_e1b: np.ndarray | None = None,
) -> dict[str, float]:
    """Measure Q1 vs Q4 pattern diversity, period-4 loop collapse, dead gaps, & audio-energy sync."""
    if len(gen_objs) < 16:
        return {"q1_u4": 0.0, "q4_u4": 0.0, "q4_q1": 0.0, "p4_max": 1.0, "max_gap_s": 99.0, "bar_ecorr": 0.0}
    objs = sorted(gen_objs, key=lambda h: (h.start_time, h.lane))
    events: list[list[Any]] = []
    for h in objs:
        if events and abs(h.start_time - events[-1][0]) <= 5:
            events[-1][1].append(h.lane)
        else:
            events.append([h.start_time, [h.lane]])
    t0 = float(bt_s[0]) * 1000.0
    t1 = float(bt_s[-1]) * 1000.0
    span = max(1.0, t1 - t0)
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
    gaps = [(events[i + 1][0] - events[i][0]) / 1000.0 for i in range(len(events) - 1)]
    max_gap_s = max(gaps) if gaps else span / 1000.0

    # Bar-by-bar correlation between generated note count and 48kHz audio energy
    bar_ecorr = 0.0
    if audio_e1b is not None and len(bt_s) >= 16:
        n_bars = (len(bt_s) - 1) // 4
        if n_bars >= 4:
            note_bars = np.zeros(n_bars, dtype=np.float32)
            aud_bars = np.zeros(n_bars, dtype=np.float32)
            for b in range(n_bars):
                b_lo = float(bt_s[b * 4]) * 1000.0
                b_hi = float(bt_s[(b + 1) * 4]) * 1000.0
                note_bars[b] = sum(1 for h in objs if b_lo <= h.start_time < b_hi)
                s0, s1 = b * 96, min(len(audio_e1b), (b + 1) * 96)
                if s1 > s0:
                    aud_bars[b] = float(np.mean(audio_e1b[s0:s1]))
            if np.std(note_bars) > 1e-5 and np.std(aud_bars) > 1e-5:
                bar_ecorr = float(np.corrcoef(note_bars, aud_bars)[0, 1])

    q1, q4 = q_u4s[0], q_u4s[3]
    return {
        "q1_u4": q1,
        "q4_u4": q4,
        "q4_q1": (q4 / max(0.05, q1)),
        "p4_max": max(q_p4s),
        "max_gap_s": max_gap_s,
        "bar_ecorr": bar_ecorr,
    }


@torch.inference_mode()
def evaluate_ar_validation(
    ema_model: QuaverAR,
    val_batches_cpu: list[dict[str, Any]],
    gen_songs_cpu: list[dict[str, Any]],
    device: torch.device,
    sample_out_dir: Path | None = None,
    cfg_scale: float = 1.0,
    audio_cfg_scale: float | None = None,
    temperature: float = 0.92,
    top_p: float = 0.94,
) -> dict[str, float]:
    """Fast CPU-RAM-streamed validation NLL/Acc + parallel batched KV-cached 6-song eval."""
    ema_model.eval()
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tot_loss = tot_t_loss = tot_a_loss = 0.0
    tot_acc = tot_t_acc = tot_a_acc = 0.0
    tot_tok = tot_ttok = tot_atok = 0

    for b in val_batches_cpu:
        audio = b["audio"].to(device, dtype=amp_dtype, non_blocking=True)
        sub_b = b["sub_beat"].to(device, non_blocking=True)
        bar_b = b["bar_beat"].to(device, non_blocking=True)
        lbpm = b["log_bpm"].to(device, non_blocking=True)
        aval = b["audio_valid"].to(device, non_blocking=True)
        alen = b["audio_lens"].to(device, non_blocking=True)
        din = b["dec_in"].to(device, non_blocking=True)
        dtgt = b["dec_tgt"].to(device, non_blocking=True)
        spos = b["slot_pos"].to(device, non_blocking=True)
        ah = b["active_holds"].to(device, non_blocking=True)
        isact = b["is_action_pos"].to(device, non_blocking=True)
        dval = b["dec_valid"].to(device, non_blocking=True)
        diff = b["diff"].to(device, non_blocking=True)
        qt = b["quality_tier"].to(device, non_blocking=True)
        sg = b["source_game"].to(device, non_blocking=True)
        yn = b["year_norm"].to(device, non_blocking=True)
        cd = torch.zeros(diff.shape[0], device=device, dtype=torch.bool)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = ema_model(
                audio, sub_b, bar_b, lbpm, aval, alen,
                din, spos, ah, isact, diff, qt, sg, yn, cd,
            )

        lf = logits[dval].float()
        tv = dtgt[dval]
        iav = isact[dval]
        itv = ~iav
        ce = F.cross_entropy(lf, tv, reduction="none")
        preds = lf.argmax(dim=-1)

        tot_loss += ce.sum().item()
        tot_acc += (preds == tv).sum().item()
        tot_tok += int(tv.numel())
        if itv.any():
            tot_t_loss += ce[itv].sum().item()
            tot_t_acc += (preds[itv] == tv[itv]).sum().item()
            tot_ttok += int(itv.sum().item())
        if iav.any():
            tot_a_loss += ce[iav].sum().item()
            tot_a_acc += (preds[iav] == tv[iav]).sum().item()
            tot_atok += int(iav.sum().item())

    res = {
        "val/loss": tot_loss / max(1, tot_tok),
        "val/time_loss": tot_t_loss / max(1, tot_ttok),
        "val/action_loss": tot_a_loss / max(1, tot_atok),
        "val/acc": tot_acc / max(1, tot_tok),
        "val/time_acc": tot_t_acc / max(1, tot_ttok),
        "val/action_acc": tot_a_acc / max(1, tot_atok),
    }

    # Parallel batched KV-cached 6-song generation (~7-18s total instead of 53-120s sequential!)
    if gen_songs_cpu:
        if sample_out_dir is not None:
            sample_out_dir.mkdir(parents=True, exist_ok=True)
        songs_gpu = [
            {
                "audio": s["audio"].to(device, dtype=amp_dtype),
                "sub_beat": s["sub_beat"].to(device),
                "bar_beat": s["bar_beat"].to(device),
                "log_bpm": s["log_bpm"].to(device),
                "diff": s["diff"],
                "quality_tier": 3,
                "source_game": 0,
                "year_norm": s["year_norm"],
            }
            for s in gen_songs_cpu
        ]
        ev_seqs = ema_model.generate_ar_batch(
            songs_gpu, cfg_scale=cfg_scale, audio_cfg_scale=audio_cfg_scale,
            temperature=temperature, top_p=top_p,
        )

        diff_maes, ln_maes, gen_lns, gt_lns, f1s, dens_rs, hb_errs = [], [], [], [], [], [], []
        q1_u4s, q4_u4s, q4_q1s, p4_maxs, max_gaps, bar_ecorrs = [], [], [], [], [], []
        for s, ev_toks in zip(gen_songs_cpu, ev_seqs):
            L_slots = int(s["audio"].shape[0])
            gen_grid = decode_ar_events_to_grid(ev_toks, L_slots)
            bt_s = s["bt_s"]
            bpms = s["bpms"]
            target_diff = float(s["diff"])
            target_ln = float(s["ln_ratio"])

            slot_ms = beat_times_s_to_slot_times_ms(bt_s)
            gt_objs = decode_tokens_to_hit_objects(s["gt_grid"], slot_ms, cleanup_ln_splits=False)
            gen_objs = decode_tokens_to_hit_objects(gen_grid, slot_ms)

            if sample_out_dir is not None:
                out_qua = sample_out_dir / f"val_{s['map_id']}_target{target_diff:.1f}.qua"
                write_qua_file(
                    out_qua, gen_grid, bt_s, bpms,
                    title=f"Val {s['map_id']} (Target {target_diff:.1f})",
                    difficulty_name=f"AR {target_diff:.1f}",
                )

            t0 = float(bt_s[0]) * 1000.0
            gen_shifted = [
                type(h)(
                    start_time=max(0, int(round(h.start_time - t0))),
                    lane=h.lane,
                    end_time=max(0, int(round(h.end_time - t0))) if h.end_time > h.start_time else 0,
                )
                for h in gen_objs
            ]
            gen_diff = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=gen_shifted), rate=1.0)
            gen_ln = sum(1 for h in gen_objs if h.end_time > h.start_time) / max(1, len(gen_objs))
            left_f = (sum(1 for h in gen_objs if h.lane <= 2) / max(1, len(gen_objs))) if gen_objs else 0.5

            e1b = np.maximum(0.0, s["audio"][:, 768:784].float().numpy()).mean(axis=-1) if s["audio"].shape[-1] >= 784 else None
            ac = _compute_chart_anti_collapse_metrics(gen_objs, bt_s, e1b)
            q1_u4s.append(ac["q1_u4"])
            q4_u4s.append(ac["q4_u4"])
            q4_q1s.append(ac["q4_q1"])
            p4_maxs.append(ac["p4_max"])
            max_gaps.append(ac["max_gap_s"])
            bar_ecorrs.append(ac["bar_ecorr"])

            diff_maes.append(abs(gen_diff - target_diff))
            ln_maes.append(abs(gen_ln - target_ln))
            gen_lns.append(gen_ln)
            gt_lns.append(target_ln)
            f1s.append(onset_f1_ms([h.start_time for h in gen_objs], [h.start_time for h in gt_objs], tol_ms=30))
            dens_rs.append(len(gen_objs) / max(1, len(gt_objs)))
            hb_errs.append(abs(left_f - 0.5))

        if diff_maes:
            ln_corr = float(np.corrcoef(gen_lns, gt_lns)[0, 1]) if (np.std(gen_lns) > 1e-6 and np.std(gt_lns) > 1e-6) else 0.0
            res["gen/diff_mae"] = float(np.mean(diff_maes))
            res["gen/ln_ratio_mae"] = float(np.mean(ln_maes))
            res["gen/ln_mean"] = float(np.mean(gen_lns))
            res["gen/ln_corr"] = ln_corr
            res["gen/onset_f1_30ms"] = float(np.mean(f1s))
            res["gen/density_ratio"] = float(np.mean(dens_rs))
            res["gen/hand_balance_err"] = float(np.mean(hb_errs))
            res["gen/q1_u4"] = float(np.mean(q1_u4s))
            res["gen/q4_u4"] = float(np.mean(q4_u4s))
            res["gen/q4_q1_ratio"] = float(np.mean(q4_q1s))
            res["gen/p4_max"] = float(np.mean(p4_maxs))
            res["gen/max_gap_s"] = float(np.mean(max_gaps))
            res["gen/bar_ecorr"] = float(np.mean(bar_ecorrs))
    return res


def build_optimizers(
    model: QuaverAR,
    *,
    muon_lr: float,
    muon_wd: float,
    adam_lr: float,
    adam_wd: float,
    ns_steps: int,
    compile_ns: bool,
    init_momentum: float,
    device: torch.device,
):
    muon_params, adam_params = model.split_param_groups()
    opt_muon = FastBatchedMuon(
        muon_params,
        lr=muon_lr,
        weight_decay=muon_wd,
        momentum=init_momentum,
        nesterov=True,
        ns_steps=ns_steps,
        compile_ns=compile_ns and (device.type == "cuda"),
    )
    opt_adam = torch.optim.AdamW(
        adam_params,
        lr=adam_lr,
        betas=(0.9, 0.95),
        weight_decay=adam_wd,
        fused=(device.type == "cuda"),
    )
    return opt_muon, opt_adam


def run_stage(
    *,
    stage_name: str,  # "pretrain" | "sft"
    args: argparse.Namespace,
    model: QuaverAR,
    ema_model: QuaverAR,
    fast_ema: FastEMA,
    cfg: QuaverARConfig,
    train_ds: PackedSongGroupDataset,
    val_batches_cpu: list[dict[str, Any]],
    gen_songs_cpu: list[dict[str, Any]],
    run_dir: Path,
    device: torch.device,
    wandb_run: Any,
    status_state: dict[str, Any],
    max_steps: int,
    warmup_steps: int,
    decay_frac: float,
    min_lr_mult: float,
    muon_lr: float,
    muon_wd: float,
    adam_lr: float,
    adam_wd: float,
    ema_decay_target: float,
    grad_accum: int,
    eval_every: int,
    crop_prob: float,
    resume_ckpt: dict[str, Any] | None = None,
    global_step_offset: int = 0,
) -> tuple[bool, float]:
    """Run one v7-Turbo training stage (pretrain or sft). Returns (completed_cleanly, best_val_loss)."""
    sampler = PackedSongBatchSampler(
        train_ds,
        max_enc_tokens=args.max_enc_tokens,
        max_dec_tokens=args.max_dec_tokens,
        max_songs_per_pack=args.max_songs_per_pack,
        crop_prob=crop_prob,
        locality_block_size=args.locality_block_size,
        shuffle=True,
        seed=args.seed + (1000 if stage_name == "sft" else 0),
    )
    train_loader = ThreadedPackedLoader(
        train_ds,
        sampler,
        num_threads=args.num_workers,
        prefetch_batches=args.prefetch_batches,
        pin_memory=True,
        self_window=cfg.self_window,
        cross_window=cfg.cross_window,
    )

    mom_warmup_steps = min(300, max(1, warmup_steps)) if stage_name == "pretrain" else 0
    init_mom = 0.85 if mom_warmup_steps > 0 else 0.95
    opt_muon, opt_adam = build_optimizers(
        model,
        muon_lr=muon_lr,
        muon_wd=muon_wd,
        adam_lr=adam_lr,
        adam_wd=adam_wd,
        ns_steps=args.muon_ns_steps,
        compile_ns=(args.compile_mode != "none"),
        init_momentum=init_mom,
        device=device,
    )
    all_params = list(model.parameters())

    step = 0
    epoch = 0
    best_val_loss = float("inf")
    ema_warmed = (stage_name == "sft")
    if resume_ckpt is not None and resume_ckpt.get("stage") == stage_name:
        opt_muon.load_state_dict(resume_ckpt["opt_muon"])
        opt_adam.load_state_dict(resume_ckpt["opt_adam"])
        step = int(resume_ckpt["step"])
        epoch = int(resume_ckpt.get("epoch", 0))
        best_val_loss = float(resume_ckpt.get("best_val_loss", float("inf")))
        ema_warmed = True
        print(f"[{stage_name.upper()}] Resumed at step {step}/{max_steps} (best_val={best_val_loss:.4f})", flush=True)

    if args.compile_mode == "regional" and not getattr(model, "_packed_compiled", False):
        print(f"[{stage_name.upper()}] Compiling QuaverAR v7-Turbo with static-shape regional Triton compile...", flush=True)
        model.compile_for_packed_training(dynamic=False)

    est_tok_step = int(sampler.max_dec_tokens * 0.93 * grad_accum)
    print(
        f"\n=== STAGE: {stage_name.upper()} (v7-Turbo) | {len(train_ds.charts)} charts in {len(train_ds)} song groups "
        f"({len(sampler)} packs/ep) | max_steps={max_steps} (~{max_steps * est_tok_step / 1e6:.0f}M tok) | "
        f"lr_m={muon_lr:.1e} | grad_accum={grad_accum} ===",
        flush=True,
    )

    opt_muon.zero_grad(set_to_none=True)
    opt_adam.zero_grad(set_to_none=True)

    status_state["stage"] = stage_name
    status_state["updated_at"] = time.time()
    write_pipeline_status(run_dir, status_state)

    # Step-0 baseline eval when launching standalone SFT stage
    if stage_name == "sft" and step == 0 and args.stage == "sft":
        t_ev = time.perf_counter()
        vm = evaluate_ar_validation(ema_model, val_batches_cpu, gen_songs_cpu, device, sample_out_dir=None)
        best_val_loss = float(vm["val/loss"])
        print(
            f"  [EVAL {stage_name} step 0 ({time.perf_counter()-t_ev:.1f}s)] "
            f"val_loss={vm['val/loss']:.4f} t_loss={vm['val/time_loss']:.4f} a_loss={vm['val/action_loss']:.4f} "
            f"t_acc={vm['val/time_acc']*100:.1f}% a_acc={vm['val/action_acc']*100:.1f}% | "
            f"diff={vm.get('gen/diff_mae',0):.2f} f1={vm.get('gen/onset_f1_30ms',0)*100:.1f}% "
            f"dens={vm.get('gen/density_ratio',0):.2f}x ln={vm.get('gen/ln_mean',0)*100:.1f}%",
            flush=True,
        )

    # Zero-sync GPU-side accumulators (only synchronize to CPU on log_every steps!)
    loss_acc_gpu = torch.zeros((), device=device, dtype=torch.float32)
    loss_acc_count = 0
    window_raw_toks = 0
    window_pack_toks = 0
    window_steps = 0
    micro_count = 0

    audio_noise = args.audio_noise_std if stage_name == "pretrain" else 0.0
    audio_drop = args.audio_chan_drop if stage_name == "pretrain" else 0.0
    use_amp = (device.type == "cuda")

    t_log = time.perf_counter()
    model.train()
    while step < max_steps:
        sampler.set_epoch(epoch)
        for batch in CUDAPrefetcher(train_loader, device):
            will_step = (micro_count + 1) >= grad_accum
            next_step = step + 1
            is_log_micro = will_step and (next_step == 1 or (next_step % args.log_every == 0) or next_step == max_steps)

            audio_in = _apply_packed_audio_aug(batch["audio"], batch["audio_valid"], audio_noise, audio_drop)
            cd = (
                torch.rand(batch["num_charts"], device=device) < args.cond_drop_p
                if args.cond_drop_p > 0.0
                else torch.zeros(batch["num_charts"], device=device, dtype=torch.bool)
            )

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if is_log_micro:
                    # Compute exact time/action metrics without storing extra logits in autograd!
                    x_body, c_out_body = model._forward_packed_body(
                        audio_in, batch["sub_beat"], batch["bar_beat"], batch["log_bpm"], batch["audio_valid"],
                        batch["enc_pos_ids"], batch["enc_bm"],
                        batch["dec_in"], batch["global_slot_pos"], batch["local_slot_pos"], batch["chart_audio_lens"],
                        batch["active_holds"], batch["is_action_pos"], batch["dec_pos_ids"], batch["dec_chart_idx"],
                        batch["self_bm"], batch["cross_bm"],
                        batch["diff"], batch["quality_tier"], batch["source_game"], batch["year_norm"], cd,
                    )
                    c_out_tok = c_out_body[batch["dec_chart_idx"]]
                    loss = model._packed_head_loss(x_body, c_out_tok, batch["dec_tgt"])
                else:
                    # 96% of steps: fused Triton pre-head FiLM + out_head + CE loss (zero logits materialization!)
                    loss = model.forward_packed_loss(
                        audio_in, batch["sub_beat"], batch["bar_beat"], batch["log_bpm"], batch["audio_valid"],
                        batch["enc_pos_ids"], batch["enc_bm"],
                        batch["dec_in"], batch["global_slot_pos"], batch["local_slot_pos"], batch["chart_audio_lens"],
                        batch["active_holds"], batch["is_action_pos"], batch["dec_pos_ids"], batch["dec_chart_idx"],
                        batch["self_bm"], batch["cross_bm"],
                        batch["diff"], batch["quality_tier"], batch["source_game"], batch["year_norm"], cd,
                        dec_tgt=batch["dec_tgt"],
                    )

            (loss / grad_accum).backward()
            loss_acc_gpu += loss.detach().float()
            loss_acc_count += 1
            window_raw_toks += batch["T_raw"]
            window_pack_toks += batch["T_pack"]
            micro_count += 1

            if not will_step:
                continue

            # Clip grad norm (stays on GPU without .item() sync except on log steps!)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)

            lr_mult = wsd_lr_mult(step, warmup_steps, max_steps, decay_frac=decay_frac, min_mult=min_lr_mult)
            mom = (0.85 + 0.10 * min(1.0, step / float(mom_warmup_steps))) if mom_warmup_steps > 0 else 0.95
            for pg in opt_muon.param_groups:
                pg["lr"] = muon_lr * lr_mult
                pg["momentum"] = mom
            for pg in opt_adam.param_groups:
                pg["lr"] = adam_lr * lr_mult

            opt_muon.step()
            opt_adam.step()
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            step += 1
            window_steps += 1
            micro_count = 0
            gstep = global_step_offset + step

            ema_d = ema_decay_target if ema_warmed else min(ema_decay_target, (1.0 + step) / (10.0 + step))
            fast_ema.update(step, ema_d)

            if is_log_micro:
                with torch.no_grad():
                    dtgt = batch["dec_tgt"][0]
                    valid_m = dtgt != PAD_ID
                    xv = x_body[0, valid_m].detach()
                    cv = c_out_tok[valid_m].detach().to(xv.dtype)
                    osc, osh = cv.chunk(2, dim=-1)
                    hv = F.rms_norm(xv, (xv.shape[-1],)) * (1.0 + osc) + osh
                    lf = model.out_head(hv).float()
                    tv = dtgt[valid_m]
                    iav = batch["is_action_pos"][0, valid_m]
                    itv = ~iav
                    ce_v = F.cross_entropy(lf, tv, reduction="none")
                    preds_v = lf.argmax(dim=-1)
                    avg_tl = ce_v[itv].mean().item() if itv.any() else 0.0
                    avg_al = ce_v[iav].mean().item() if iav.any() else 0.0
                    avg_tacc = (preds_v[itv] == tv[itv]).float().mean().item() if itv.any() else 0.0
                    avg_aacc = (preds_v[iav] == tv[iav]).float().mean().item() if iav.any() else 0.0
                    del x_body, c_out_body, c_out_tok, xv, cv, hv, lf

                avg_loss = float((loss_acc_gpu / max(1, loss_acc_count)).item())
                grad_norm = float(grad_norm_t.item())
                loss_acc_gpu.zero_()
                loss_acc_count = 0

                dt = max(1e-3, time.perf_counter() - t_log)
                tok_s = window_raw_toks / dt
                pad_eff = window_raw_toks / max(1, window_pack_toks)
                sec_per_step = dt / max(1, window_steps)
                tok_per_step = window_raw_toks / max(1, window_steps)
                vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

                if wandb_run is not None:
                    wandb_run.log({
                        f"{stage_name}/loss": avg_loss,
                        f"{stage_name}/time_loss": avg_tl,
                        f"{stage_name}/action_loss": avg_al,
                        f"{stage_name}/time_acc": avg_tacc,
                        f"{stage_name}/action_acc": avg_aacc,
                        f"{stage_name}/grad_norm": grad_norm,
                        f"{stage_name}/lr_muon": opt_muon.param_groups[0]["lr"],
                        "perf/dec_tok_per_s": tok_s,
                        "perf/pad_eff": pad_eff,
                        "perf/sec_per_step": sec_per_step,
                        "perf/vram_gb": vram_gb,
                    }, step=gstep)
                print(
                    f"[{stage_name:8s} step {step:6d}/{max_steps} | ep {epoch+1:2d}] "
                    f"loss={avg_loss:.4f} (t={avg_tl:.3f} a={avg_al:.3f}) "
                    f"acc=(t={avg_tacc*100:.1f}% a={avg_aacc*100:.1f}%) "
                    f"gn={grad_norm:.2f} lr={opt_muon.param_groups[0]['lr']:.2e} "
                    f"tok/s={tok_s:.0f} eff={pad_eff*100:.0f}% vram={vram_gb:.2f}G "
                    f"steps/s={1.0 / sec_per_step:.4f}",
                    flush=True,
                )
                status_state[f"{stage_name}_step"] = step
                status_state["epoch"] = epoch + 1
                status_state["tok_s"] = round(tok_s, 0)
                status_state["pad_eff"] = round(pad_eff, 3)
                status_state["vram_gb"] = round(vram_gb, 2)
                status_state["last_loss"] = round(avg_loss, 4)
                status_state["lr_muon"] = float(opt_muon.param_groups[0]["lr"])
                # Smooth step timing (skip cold step-1 compile timing for accurate ETA!)
                if step > 1:
                    prev_sps = status_state.get(f"{stage_name}_sec_per_step")
                    status_state[f"{stage_name}_sec_per_step"] = round(
                        sec_per_step if prev_sps is None else (0.7 * prev_sps + 0.3 * sec_per_step), 4
                    )
                    status_state["sec_per_step"] = status_state[f"{stage_name}_sec_per_step"]
                    status_state["tok_per_step"] = round(tok_per_step, 0)
                status_state["updated_at"] = time.time()
                write_pipeline_status(run_dir, status_state)

                window_raw_toks = window_pack_toks = window_steps = 0
                t_log = time.perf_counter()

            if step % eval_every == 0 or step == max_steps:
                # Sync EMA cleanly before eval & checkpoint save
                fast_ema.update(step, ema_d, force=True)
                t_ev = time.perf_counter()
                sdir = run_dir / "samples" / f"{stage_name}_step_{step:06d}"
                vm = evaluate_ar_validation(ema_model, val_batches_cpu, gen_songs_cpu, device, sample_out_dir=sdir)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                model.train()
                ev_s = time.perf_counter() - t_ev
                if wandb_run is not None:
                    wandb_run.log({f"{stage_name}_{k}": v for k, v in vm.items()}, step=gstep)
                print(
                    f"  [EVAL {stage_name} step {step} ({ev_s:.1f}s)] "
                    f"val_loss={vm['val/loss']:.4f} t_loss={vm['val/time_loss']:.4f} a_loss={vm['val/action_loss']:.4f} "
                    f"t_acc={vm['val/time_acc']*100:.1f}% a_acc={vm['val/action_acc']*100:.1f}% | "
                    f"diff={vm.get('gen/diff_mae',0):.2f} f1={vm.get('gen/onset_f1_30ms',0)*100:.1f}% "
                    f"dens={vm.get('gen/density_ratio',0):.2f}x ln={vm.get('gen/ln_mean',0)*100:.1f}% "
                    f"r={vm.get('gen/ln_corr',0):+.2f} | "
                    f"q4_u4={vm.get('gen/q4_u4',0):.2f} q4/q1={vm.get('gen/q4_q1_ratio',0):.2f} "
                    f"p4={vm.get('gen/p4_max',0):.2f} gap={vm.get('gen/max_gap_s',0):.1f}s ecorr={vm.get('gen/bar_ecorr',0):+.2f}",
                    flush=True,
                )

                cur_vl = float(vm["val/loss"])
                is_best = cur_vl < best_val_loss
                if is_best:
                    best_val_loss = cur_vl
                    status_state[f"best_{stage_name}_val_loss"] = round(best_val_loss, 4)

                payload = {
                    "arch": "quaver_ar",
                    "stage": stage_name,
                    "step": step,
                    "global_step": gstep,
                    "epoch": epoch,
                    "cfg": vars(cfg),
                    "model": clean_state_dict(model),
                    "ema_model": clean_state_dict(ema_model),
                    "opt_muon": opt_muon.state_dict(),
                    "opt_adam": opt_adam.state_dict(),
                    "best_val_loss": best_val_loss,
                    "val_metrics": vm,
                }
                torch.save(payload, run_dir / "latest.pt")
                if is_best:
                    best_name = "best_pretrain.pt" if stage_name == "pretrain" else "best_sft.pt"
                    torch.save(payload, run_dir / best_name)
                    torch.save(payload, run_dir / "best_val.pt")
                    print(f"  [CKPT] New best {stage_name} val_loss={best_val_loss:.4f} -> {best_name}", flush=True)

                status_state[f"{stage_name}_step"] = step
                status_state["latest_eval"] = {k: round(float(v), 4) for k, v in vm.items()}
                status_state["updated_at"] = time.time()
                write_pipeline_status(run_dir, status_state)
                t_log = time.perf_counter()

            if step >= max_steps:
                break

            stop_flag = run_dir / ".save_and_stop"
            if stop_flag.exists():
                try:
                    stop_flag.unlink()
                except OSError:
                    pass
                fast_ema.update(step, ema_d, force=True)
                print(f"\n[DASHBOARD] Graceful save-and-stop at {stage_name} step {step}. Saving latest.pt...", flush=True)
                torch.save({
                    "arch": "quaver_ar",
                    "stage": stage_name,
                    "step": step,
                    "global_step": gstep,
                    "epoch": epoch,
                    "cfg": vars(cfg),
                    "model": clean_state_dict(model),
                    "ema_model": clean_state_dict(ema_model),
                    "opt_muon": opt_muon.state_dict(),
                    "opt_adam": opt_adam.state_dict(),
                    "best_val_loss": best_val_loss,
                }, run_dir / "latest.pt")
                status_state["updated_at"] = time.time()
                write_pipeline_status(run_dir, status_state)
                return False, best_val_loss
        epoch += 1

    return True, best_val_loss


def run_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    seed_everything(args.seed)

    run_dir = CKPT_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    charts_pt = Path(args.charts_pt)
    quality_pt = Path(args.quality_pt)
    events_pt = Path(args.events_pt)
    print(f"Loading dataset {charts_pt} + quality tiers {quality_pt}...", flush=True)
    blob = torch.load(charts_pt, map_location="cpu", weights_only=False)
    q_blob = torch.load(quality_pt, map_location="cpu", weights_only=False) if quality_pt.exists() else {"quality_by_id": {}, "sft_train_ids": []}
    events_by_id: dict[int, dict[str, Any]] = {}
    if events_pt.exists():
        print(f"Loading pre-encoded AR event cache {events_pt}...", flush=True)
        e_blob = torch.load(events_pt, map_location="cpu", weights_only=False)
        events_by_id = e_blob.get("events_by_id", {})
        print(f"  Loaded {len(events_by_id):,} pre-encoded AR charts (0 CPU tokenization!).", flush=True)

    quality_by_id: dict[int, dict[str, Any]] = q_blob.get("quality_by_id", {})
    all_train_ids: list[int] = list(blob["train_ids"])
    sft_train_ids: list[int] = list(q_blob.get("sft_train_ids", []))
    val_ids: list[int] = list(blob["val_ids"])
    if not sft_train_ids:
        sft_train_ids = [mid for mid in all_train_ids if quality_by_id.get(mid, {}).get("is_sft", False)]

    # Filter repetitive loop/farm charts out of SFT (keep only charts with u4 >= 0.30 & p4 <= 0.45)
    if args.filter_sft_repetitive and events_by_id:
        from model.ar_tokenizer import ACTION_BASE, ACTION_NOOP
        clean_sft: list[int] = []
        for mid in sft_train_ids:
            ev = events_by_id.get(mid)
            if ev is None:
                clean_sft.append(mid)
                continue
            di = ev["dec_in"].numpy()
            acts = [int(t) for t in di if t >= ACTION_BASE and t != ACTION_NOOP]
            if len(acts) < 20:
                clean_sft.append(mid)
                continue
            ng4 = [tuple(acts[i : i + 4]) for i in range(len(acts) - 3)]
            u4 = len(set(ng4)) / len(ng4)
            p4 = sum(1 for i in range(4, len(acts)) if acts[i] == acts[i - 4]) / (len(acts) - 4)
            if u4 >= 0.30 and p4 <= 0.45:
                clean_sft.append(mid)
        print(f"Filtered repetitive charts out of SFT: {len(sft_train_ids):,} -> {len(clean_sft):,} high-craft diverse charts", flush=True)
        sft_train_ids = clean_sft

    # Pre-build validation batches + 6 gen eval songs ONCE in CPU RAM (0 MB permanent VRAM, 0 val disk I/O!)
    val_ds = QuaverARDataset(
        blob, val_ids, quality_by_id, events_by_id, is_train=False,
        max_beats=args.max_beats, max_events=args.max_events, lru_cache_size=32,
    )
    val_sampler = ARTokenBudgetBatchSampler(
        val_ds.lengths_beats, val_ds.est_dec_lens,
        max_enc_tokens=5120, max_dec_tokens=8192, max_batch_size=6, shuffle=False, seed=args.seed,
    )
    print(f"Pre-building {len(val_sampler)} validation batches + 6 gen eval songs in CPU RAM...", flush=True)
    val_batches_cpu = [collate_ar_batch([val_ds[i] for i in idxs]) for idxs in val_sampler]
    val_by_diff = sorted(range(len(val_ids)), key=lambda i: blob["charts"][val_ids[i]]["diff"])
    gen_eval_indices = [val_by_diff[int(f * (len(val_by_diff) - 1))] for f in (0.08, 0.25, 0.45, 0.65, 0.82, 0.94)]
    gen_songs_cpu = []
    for gi in gen_eval_indices:
        it = val_ds[gi]
        gen_songs_cpu.append({
            "map_id": it["map_id"],
            "audio": it["audio"],
            "sub_beat": it["sub_beat"],
            "bar_beat": it["bar_beat"],
            "log_bpm": it["log_bpm"],
            "diff": float(it["diff"]),
            "ln_ratio": float(it["ln_ratio"]),
            "year_norm": float(it["year_norm"]),
            "bt_s": it["beat_times_s"].numpy(),
            "bpms": it["beat_bpms"].numpy(),
            "gt_grid": it["grid_tokens"].numpy().astype(np.uint8),
        })
    del val_ds, val_sampler

    valid_cfg_fields = set(QuaverARConfig.__dataclass_fields__.keys())
    resume_ckpt = None
    init_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = QuaverARConfig(**{k: v for k, v in resume_ckpt["cfg"].items() if k in valid_cfg_fields})
    elif args.init_from:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg = QuaverARConfig(**{k: v for k, v in init_ckpt["cfg"].items() if k in valid_cfg_fields})
    else:
        cfg = QuaverARConfig(
            d_model=args.d_model,
            d_fine=args.d_fine,
            n_enc_layers=args.n_enc_layers,
            n_dec_layers=args.n_dec_layers,
            n_conv_layers=args.n_conv_layers,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            cross_every=args.cross_every,
            use_unet_skips=not args.no_unet_skips,
            use_value_residual=not args.no_value_residual,
            use_cross_rope=not args.no_cross_rope,
            use_lookahead_audio=not args.no_lookahead_audio,
            use_layer_film=not args.no_layer_film,
            dec_tok_drop_max=args.dec_tok_drop_max,
            diff_only=args.diff_only,
            self_window=args.self_window,
            cross_window=args.cross_window,
            use_audio_cfg=args.use_audio_cfg,
            audio_drop_prob=args.audio_drop_prob,
            action_corrupt_prob=args.action_corrupt_prob,
            dropout=args.dropout,
            audio_dropout=args.audio_dropout,
            drop_path=args.drop_path,
            use_checkpoint=args.checkpoint_every > 0,
            checkpoint_every=args.checkpoint_every,
        )

    model = QuaverAR(cfg).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
    elif init_ckpt is not None:
        sd = init_ckpt.get("ema_model", init_ckpt["model"])
        model.load_state_dict(sd)
        print(f"Initialized weights from {args.init_from} (src stage={init_ckpt.get('stage')}, step={init_ckpt.get('step')})", flush=True)

    # Create uncompiled EMA copy BEFORE regional Triton compilation!
    ema_model = copy.deepcopy(model).eval()
    if resume_ckpt is not None and "ema_model" in resume_ckpt:
        ema_model.load_state_dict(resume_ckpt["ema_model"])
    for p in ema_model.parameters():
        p.requires_grad_(False)
    fast_ema = FastEMA(ema_model, model, update_every=args.ema_every)

    tot_p, nm, na = model.count_parameters()
    print(
        f"QuaverAR v8: {tot_p/1e6:.2f}M params (Muon: {nm/1e6:.2f}M, AdamW: {na/1e6:.2f}M) | "
        f"{cfg.n_enc_layers}e+{cfg.n_dec_layers}d d={cfg.d_model} h={cfg.n_heads} ff={cfg.d_ff} cr={cfg.cross_every} "
        f"diff_only={cfg.diff_only} W_self={cfg.self_window} W_cross={cfg.cross_window} "
        f"acfg={cfg.use_audio_cfg}({cfg.audio_drop_prob}) act_corr={cfg.action_corrupt_prob} "
        f"drop_tok={cfg.dec_tok_drop_max} ckpt_ev={cfg.checkpoint_every}",
        flush=True,
    )
    print(f"Pretrain charts: {len(all_train_ids):,} | Top-20% SFT charts: {len(sft_train_ids):,} | Val: {len(val_ids)}", flush=True)

    wandb_run = None
    if not args.no_wandb:
        import wandb
        wandb_kwargs: dict[str, Any] = dict(
            project=args.wandb_project,
            name=args.run_name,
            resume="allow" if (args.resume or args.wandb_id) else None,
        )
        if args.wandb_id:
            wandb_kwargs["id"] = args.wandb_id
        else:
            wandb_kwargs["config"] = {
                **vars(args), "cfg": vars(cfg), "total_params": tot_p,
                "pretrain_charts": len(all_train_ids), "sft_charts": len(sft_train_ids),
            }
        wandb_run = wandb.init(**wandb_kwargs)
        print(f"W&B run URL: {wandb_run.url}", flush=True)

    run_pretrain = args.stage in ("pretrain", "full") and not (resume_ckpt is not None and resume_ckpt.get("stage") == "sft")
    run_sft = args.stage in ("sft", "full")

    prev_status: dict[str, Any] = {}
    pf_existing = run_dir / "pipeline_status.json"
    if resume_ckpt is not None and pf_existing.exists():
        try:
            prev_status = json.loads(pf_existing.read_text(encoding="utf-8"))
        except Exception:
            prev_status = {}

    status_state: dict[str, Any] = {
        "run_name": args.run_name,
        "arch": "quaver_ar",
        "mode": args.stage,
        "stage": "pretrain" if run_pretrain else "sft",
        "pretrain_step": args.pretrain_steps if not run_pretrain else (int(resume_ckpt["step"]) if resume_ckpt else 0),
        "pretrain_max_steps": args.pretrain_steps if args.stage != "sft" else 0,
        "sft_step": int(resume_ckpt["step"]) if (resume_ckpt and resume_ckpt.get("stage") == "sft") else 0,
        "sft_max_steps": args.sft_steps if run_sft else 0,
        "train_charts": len(all_train_ids),
        "sft_charts": len(sft_train_ids),
        "val_charts": len(val_ids),
        "total_params": tot_p,
        "grad_accum": args.grad_accum,
        "sft_grad_accum": args.sft_grad_accum,
        "max_dec_tokens": args.max_dec_tokens,
        "best_pretrain_val_loss": prev_status.get("best_pretrain_val_loss"),
        "best_sft_val_loss": prev_status.get("best_sft_val_loss"),
        "wandb_url": wandb_run.url if wandb_run is not None else "",
        "started_at": prev_status.get("started_at", time.time()),
        "updated_at": time.time(),
    }
    write_pipeline_status(run_dir, status_state)

    max_group_dec = max(4096, args.max_dec_tokens - 512)

    if run_pretrain:
        pre_ds = PackedSongGroupDataset(
            blob, all_train_ids, quality_by_id, events_by_id,
            max_beats=args.max_beats, max_events=args.max_events,
            max_charts_per_group=args.max_charts_per_group,
            max_group_dec_tokens=max_group_dec,
            mirror_prob=args.mirror_prob, jitter_std_ms=args.jitter_std_ms,
            lru_cache_size=args.lru_cache,
        )
        ok, best_pre = run_stage(
            stage_name="pretrain", args=args, model=model, ema_model=ema_model, fast_ema=fast_ema, cfg=cfg,
            train_ds=pre_ds, val_batches_cpu=val_batches_cpu, gen_songs_cpu=gen_songs_cpu,
            run_dir=run_dir, device=device, wandb_run=wandb_run, status_state=status_state,
            max_steps=args.pretrain_steps, warmup_steps=args.warmup_steps, decay_frac=args.decay_frac,
            min_lr_mult=args.min_lr_mult, muon_lr=args.muon_lr, muon_wd=args.muon_wd,
            adam_lr=args.adam_lr, adam_wd=args.adam_wd, ema_decay_target=args.ema_decay,
            grad_accum=args.grad_accum, eval_every=args.eval_every, crop_prob=args.crop_prob,
            resume_ckpt=resume_ckpt, global_step_offset=0,
        )
        # Share cached audio dict cleanly into SFT if continuing, or release RAM
        pre_audio_cache = pre_ds._audio_cache if (ok and run_sft) else None
        del pre_ds
        gc.collect()
        if not ok:
            if wandb_run is not None:
                wandb_run.finish()
            return
        # Load best pretrain EMA weights cleanly via CPU (zero GPU VRAM fragmentation!) before Stage 2 SFT
        best_pre_path = run_dir / "best_pretrain.pt"
        if run_sft and best_pre_path.exists():
            bp = torch.load(best_pre_path, map_location="cpu", weights_only=False)
            sd = bp.get("ema_model", bp["model"])
            model.load_state_dict(sd)
            ema_model.load_state_dict(sd)
            del bp, sd
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"\n[PIPELINE] Loaded best_pretrain.pt (val_loss={best_pre:.4f}) -> starting Stage 2 Top-20% SFT!", flush=True)
    else:
        pre_audio_cache = None

    if run_sft:
        sft_ds = PackedSongGroupDataset(
            blob, sft_train_ids, quality_by_id, events_by_id,
            max_beats=args.max_beats, max_events=args.max_events,
            max_charts_per_group=args.max_charts_per_group,
            max_group_dec_tokens=max_group_dec,
            mirror_prob=args.mirror_prob, jitter_std_ms=args.sft_jitter_std_ms,
            lru_cache_size=max(args.lru_cache, 1200),
        )
        # Reuse warm RAM cache from pretrain so SFT starts with zero cold HDD reads on cached songs!
        if pre_audio_cache:
            sft_ds._audio_cache.update(pre_audio_cache)
            while len(sft_ds._audio_cache) > sft_ds.lru_cache_size:
                sft_ds._audio_cache.popitem(last=False)
            pre_audio_cache = None
        ok, _ = run_stage(
            stage_name="sft", args=args, model=model, ema_model=ema_model, fast_ema=fast_ema, cfg=cfg,
            train_ds=sft_ds, val_batches_cpu=val_batches_cpu, gen_songs_cpu=gen_songs_cpu,
            run_dir=run_dir, device=device, wandb_run=wandb_run, status_state=status_state,
            max_steps=args.sft_steps, warmup_steps=args.sft_warmup_steps, decay_frac=0.80,
            min_lr_mult=0.05, muon_lr=args.sft_muon_lr, muon_wd=args.sft_muon_wd,
            adam_lr=args.sft_adam_lr, adam_wd=args.sft_adam_wd, ema_decay_target=args.sft_ema_decay,
            grad_accum=args.sft_grad_accum, eval_every=args.sft_eval_every, crop_prob=args.sft_crop_prob,
            resume_ckpt=resume_ckpt if (resume_ckpt and resume_ckpt.get("stage") == "sft") else None,
            global_step_offset=args.pretrain_steps if args.stage == "full" else 0,
        )
        del sft_ds
        if not ok:
            if wandb_run is not None:
                wandb_run.finish()
            return

    status_state["stage"] = "completed"
    status_state["updated_at"] = time.time()
    write_pipeline_status(run_dir, status_state)
    if wandb_run is not None:
        wandb_run.finish()
    print(f"\nPipeline complete! Checkpoints saved in {run_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, default="quaver-ar-51m-v71-champion")
    p.add_argument("--stage", type=str, default="full", choices=["pretrain", "sft", "full"])
    p.add_argument("--charts-pt", type=str, default=str(DEFAULT_COMBINED_PT))
    p.add_argument("--quality-pt", type=str, default=str(DEFAULT_QUALITY_PT))
    p.add_argument("--events-pt", type=str, default=str(DEFAULT_EVENTS_PT))
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--init-from", type=str, default="")
    p.add_argument("--wandb-project", type=str, default="quaver-map-gen")
    p.add_argument("--wandb-id", type=str, default="")
    p.add_argument("--no-wandb", action="store_true")

    # v7.1-Champion Model (~51.5M params, d512, 6e+8d, cr=2, Cross-RoPE + Lookahead + Layer-FiLM + Prefix Token Drop)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--d-fine", type=int, default=256)
    p.add_argument("--n-enc-layers", type=int, default=6)
    p.add_argument("--n-dec-layers", type=int, default=8)
    p.add_argument("--n-conv-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1280)
    p.add_argument("--cross-every", type=int, default=2)
    p.add_argument("--no-unet-skips", action="store_true")
    p.add_argument("--no-value-residual", action="store_true")
    p.add_argument("--no-cross-rope", action="store_true")
    p.add_argument("--no-lookahead-audio", action="store_true")
    p.add_argument("--no-layer-film", action="store_true")
    p.add_argument("--dec-tok-drop-max", type=float, default=0.25)
    p.add_argument("--diff-only", action="store_true", help="Condition strictly on difficulty only (v8)")
    p.add_argument("--self-window", type=int, default=0, help="Sliding-window causal self-attn (e.g. 128)")
    p.add_argument("--cross-window", type=int, default=0, help="Local audio cross-attn half-window in patches (e.g. 96)")
    p.add_argument("--use-audio-cfg", action="store_true", help="Enable Audio-CFG null audio branch (v8)")
    p.add_argument("--audio-drop-prob", type=float, default=0.12, help="Per-chart audio drop probability for Audio-CFG")
    p.add_argument("--action-corrupt-prob", type=float, default=0.0, help="Prefix action corruption prob (exposure-bias immunity)")
    p.add_argument("--filter-sft-repetitive", action="store_true", help="Filter repetitive loop charts from SFT")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--audio-dropout", type=float, default=0.05)
    p.add_argument("--drop-path", type=float, default=0.0)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--compile-mode", type=str, default="regional", choices=["none", "regional"])

    # Stage 1 Pretraining (~13.5k packed real tok/step -> 16,000 steps = ~216M tok = ~7 full epochs)
    p.add_argument("--pretrain-steps", type=int, default=16000)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--decay-frac", type=float, default=0.20)
    p.add_argument("--min-lr-mult", type=float, default=0.05)
    p.add_argument("--muon-lr", type=float, default=3.0e-3)
    p.add_argument("--muon-wd", type=float, default=0.03)
    p.add_argument("--muon-ns-steps", type=int, default=3)
    p.add_argument("--adam-lr", type=float, default=8.0e-4)
    p.add_argument("--adam-wd", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--ema-every", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--crop-prob", type=float, default=0.30)
    p.add_argument("--mirror-prob", type=float, default=0.50)
    p.add_argument("--jitter-std-ms", type=float, default=4.0)
    p.add_argument("--audio-noise-std", type=float, default=0.015)
    p.add_argument("--audio-chan-drop", type=float, default=0.04)
    p.add_argument("--cond-drop-p", type=float, default=0.12)

    # Stage 2 Top-20% SFT (gentle ~1.8-epoch polish -> zero memorization!)
    p.add_argument("--sft-steps", type=int, default=800)
    p.add_argument("--sft-warmup-steps", type=int, default=80)
    p.add_argument("--sft-muon-lr", type=float, default=2.5e-4)
    p.add_argument("--sft-muon-wd", type=float, default=0.05)
    p.add_argument("--sft-adam-lr", type=float, default=7.5e-5)
    p.add_argument("--sft-adam-wd", type=float, default=0.04)
    p.add_argument("--sft-ema-decay", type=float, default=0.995)
    p.add_argument("--sft-grad-accum", type=int, default=1)
    p.add_argument("--sft-eval-every", type=int, default=200)
    p.add_argument("--sft-crop-prob", type=float, default=0.20)
    p.add_argument("--sft-jitter-std-ms", type=float, default=3.0)

    # Packed Static-Shape Batching & Threaded Loader
    p.add_argument("--max-beats", type=int, default=512)
    p.add_argument("--max-events", type=int, default=2048)
    p.add_argument("--max-enc-tokens", type=int, default=5120)
    p.add_argument("--max-dec-tokens", type=int, default=12288)
    p.add_argument("--max-songs-per-pack", type=int, default=10)
    p.add_argument("--max-charts-per-group", type=int, default=6)
    p.add_argument("--locality-block-size", type=int, default=24)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-batches", type=int, default=12)
    p.add_argument("--lru-cache", type=int, default=1000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
