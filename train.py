"""Training script for the ~50M Full-Song Patched Hourglass DiT (4K Quaver Map Gen).

Supports:
  Stage 0 (1-song overfit sanity check):
    python train.py --overfit-one
  Stage 1 (Full MDLM pretraining with Muon + AdamW + EMA + W&B logging):
    python train.py --run-name dit50m-v1 --max-steps 15000
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))

from model.dataset import (
    CHARTS_PT,
    MASK_TOKEN,
    BucketedCollateFn,
    QuaverChartDataset,
    TokenBudgetBatchSampler,
    collate_quaver_batch,
)
from model.hourglass_dit import HourglassDiTConfig, HourglassQuaverDiT
from tools.qua_export import (
    beat_times_s_to_slot_times_ms,
    decode_tokens_to_hit_objects,
    write_qua_file,
)
from tools.quaver_diff import QuaMap, calculate_difficulty

CKPT_ROOT = PROJECT_ROOT / "checkpoints"
OUT_ROOT = PROJECT_ROOT / "outputs"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def wsd_lr_mult(step: int, warmup_steps: int, max_steps: int, decay_frac: float = 0.15, min_mult: float = 0.10) -> float:
    """Warmup-Stable-Decay learning rate multiplier."""
    if step < warmup_steps:
        return max(1e-3, (step + 1) / max(1, warmup_steps))
    decay_start = int(max_steps * (1.0 - decay_frac))
    if step < decay_start:
        return 1.0
    prog = min(1.0, (step - decay_start) / max(1, max_steps - decay_start))
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * prog))


def compute_mdlm_loss_and_metrics(
    model: HourglassQuaverDiT,
    batch: dict[str, Any],
    device: torch.device,
    *,
    cond_drop_p: float = 0.10,
    style_drop_p: float = 0.30,
    creator_drop_p: float = 0.50,
    phrase_mask_p: float = 0.25,
    t_power: float = 1.0,
    full_mask_prob: float = 0.0,
    t_weight_power: float = 1.0,
    audio_noise_std: float = 0.0,
    audio_chan_drop: float = 0.0,
    audio_time_mask_p: float = 0.0,
    z_loss_weight: float = 0.0,
    entropy_reg: float = 0.0,
    chord_entropy_reg: float = 0.0,
    entropy_t_gate: bool = False,
    aux_style_weight: float = 0.0,
    force_t: float | None = None,
    fixed_seed_gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Forward pass + smoothed Rao-Blackwellized MDLM loss evaluated ONLY on masked slots."""
    audio_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    audio = batch["audio"].to(device, dtype=audio_dtype, non_blocking=True)
    if audio_noise_std > 0.0 and model.training:
        # Mild per-frame multiplicative + additive noise prevents memorizing frozen muscriptor embeddings
        a_f = audio.float()
        a_std = a_f.std(dim=(1, 2), keepdim=True).clamp(min=1e-3)
        a_f = a_f * (1.0 + torch.randn_like(a_f) * audio_noise_std) + torch.randn_like(a_f) * (audio_noise_std * 0.5 * a_std)
        audio = a_f.to(audio_dtype)
    if audio_chan_drop > 0.0 and model.training:
        # Per-song channel masking (SpecAugment-style across the 784 frozen audio dims)
        keep_p = max(0.1, 1.0 - audio_chan_drop)
        cmask = (torch.rand((audio.shape[0], 1, audio.shape[2]), device=device) < keep_p).to(audio_dtype) / keep_p
        audio = audio * cmask
    if audio_time_mask_p > 0.0 and model.training:
        # SpecAugment-style beat-aligned short audio time-masking (forces global musical phrasing context)
        B_a, L_a, _ = audio.shape
        n_blocks = max(1, L_a // 24)  # 1-beat blocks
        tmask = (torch.rand((B_a, n_blocks), device=device) >= audio_time_mask_p)
        tmask_slots = tmask.repeat_interleave(24, dim=1)[:, :L_a]
        audio = audio * tmask_slots.unsqueeze(-1).to(audio_dtype)
    y = batch["tokens"].to(device, non_blocking=True)
    sub_beat = batch["sub_beat"].to(device, non_blocking=True)
    bar_beat = batch["bar_beat"].to(device, non_blocking=True)
    log_bpm = batch["log_bpm"].to(device, non_blocking=True)
    valid_mask = batch["valid_mask"].to(device, non_blocking=True)

    diff = batch["diff"].to(device, non_blocking=True)
    ln_ratio = batch["ln_ratio"].to(device, non_blocking=True)
    style_vec = batch["style_vec"].to(device, non_blocking=True)
    year_norm = batch["year_norm"].to(device, non_blocking=True)
    creator_idx = batch["creator_idx"].to(device, non_blocking=True)
    source_game = batch["source_game"].to(device, non_blocking=True) if "source_game" in batch else None

    B, L = y.shape

    if force_t is not None:
        t = torch.full((B,), float(force_t), device=device, dtype=torch.float32)
    else:
        # Stratified continuous mask ratio t in [0.05, 1.0] (t_power < 1 emphasizes high-t generation!)
        u = torch.rand(B, device=device, generator=fixed_seed_gen)
        strata = (torch.arange(B, device=device, dtype=torch.float32) + u) / B
        t = 0.05 + 0.95 * (strata.pow(t_power))  # [B]
        if full_mask_prob > 0.0:
            is_full = torch.rand(B, device=device, generator=fixed_seed_gen) < full_mask_prob
            t = torch.where(is_full, torch.ones_like(t), t)

    # Sample absorbing mask independently per valid slot
    if force_t is not None and force_t >= 0.999:
        is_masked = valid_mask.clone()
    else:
        rand_slots = torch.rand((B, L), device=device, generator=fixed_seed_gen)
        is_masked = ((rand_slots < t.unsqueeze(1)) | (t.unsqueeze(1) >= 0.999)) & valid_mask

    # Mix in contiguous bar-aligned phrase/chorus masks during training (skip on forced full t=1.0 items)
    if phrase_mask_p > 0.0:
        valid_lens_int = valid_mask.sum(dim=1)  # [B]
        use_phrase = (torch.rand(B, device=device, generator=fixed_seed_gen) < phrase_mask_p) & (t < 0.999)
        for b_i in range(B):
            if use_phrase[b_i]:
                lv = int(valid_lens_int[b_i].item())
                span = max(96, min(lv, int(round(float(t[b_i].item()) * lv))))
                # Align start to bar (96 slots = 4 beats)
                max_st = max(0, lv - span)
                st = (int(torch.randint(0, max_st + 1, (1,), device=device, generator=fixed_seed_gen).item()) // 96) * 96
                is_masked[b_i] = False
                is_masked[b_i, st : min(lv, st + span)] = True

    # Ensure at least 1 slot masked per item
    empty_m = is_masked.sum(dim=1) == 0
    if empty_m.any():
        is_masked[empty_m, 0] = True

    z_t = torch.where(is_masked, torch.full_like(y, MASK_TOKEN), y)

    # Independent conditioning dropout (CFG + optional style/mapper)
    if cond_drop_p > 0.0:
        cond_drop = torch.rand(B, device=device, generator=fixed_seed_gen) < cond_drop_p
    else:
        cond_drop = torch.zeros(B, device=device, dtype=torch.bool)
    if style_drop_p > 0.0:
        style_drop = torch.rand(B, device=device, generator=fixed_seed_gen) < style_drop_p
    else:
        style_drop = torch.zeros(B, device=device, dtype=torch.bool)
    if creator_drop_p > 0.0:
        cre_drop = torch.rand(B, device=device, generator=fixed_seed_gen) < creator_drop_p
        creator_idx = torch.where(cre_drop, torch.zeros_like(creator_idx), creator_idx)

    # Masked-only out_head: computes Linear(256->257) + FP32 CE ONLY on masked slots!
    raw_model = getattr(model, "_orig_mod", model)
    want_aux = bool(getattr(raw_model.cfg, "aux_style_head", False)) and (aux_style_weight > 0.0 or not model.training)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(
            audio, z_t, sub_beat, bar_beat, log_bpm, valid_mask,
            t, diff, ln_ratio, style_vec, style_drop, year_norm, creator_idx, cond_drop,
            source_game=source_game,
            mask_for_head=is_masked,
            return_aux=want_aux,
        )
    if want_aux:
        logits_m, aux_pred = out
    else:
        logits_m, aux_pred = out, None  # [N_masked, 257]

    y_m = y[is_masked]  # [N_masked]
    logits_f32 = logits_m.float()
    ce_m = F.cross_entropy(logits_f32, y_m, reduction="none")  # [N_masked]

    # Per-item weighted MDLM loss with bounded 1/max(t, 0.10)^t_weight_power
    valid_lens = valid_mask.float().sum(dim=1).clamp(min=1.0)  # [B]
    item_weights = 1.0 / (t.clamp(min=0.10).pow(t_weight_power) * valid_lens)  # [B]
    slot_weights = item_weights.unsqueeze(1).expand(B, L)[is_masked]
    loss = (ce_m * slot_weights).sum() / float(B)
    pure_mdlm_loss = float(loss.item())

    aux_ln_mae = -1.0
    if aux_pred is not None:
        pred_ln = torch.sigmoid(aux_pred[:, 0].float())
        pred_style = aux_pred[:, 1:].float()
        with torch.no_grad():
            aux_ln_mae = float((pred_ln - ln_ratio.float()).abs().mean().item())
        if aux_style_weight > 0.0 and model.training:
            # Train-only song-level LN + style supervision weighted by t^2 (strongest on audio-only t=1.0!)
            ln_err = F.smooth_l1_loss(pred_ln, ln_ratio.float(), beta=0.05, reduction="none")
            style_err = F.smooth_l1_loss(pred_style, style_vec.float(), beta=0.10, reduction="none").mean(dim=-1)
            keep_aux = (~cond_drop).float() * t.square()
            aux_loss = ((2.0 * ln_err + style_err) * keep_aux).sum() / keep_aux.sum().clamp(min=1.0)
            loss = loss + aux_style_weight * aux_loss
    if z_loss_weight > 0.0 and model.training:
        # PaLM-style logit z-loss prevents logit-norm drift
        lse = torch.logsumexp(logits_f32, dim=-1)
        loss = loss + z_loss_weight * (lse.square().mean())
    if entropy_reg > 0.0 and model.training:
        # Confidence penalty (Pereyra et al.); when entropy_t_gate=True scales by t^2 so low-t val_loss stays sharp!
        log_p = F.log_softmax(logits_f32, dim=-1)
        ent = -(log_p.exp() * log_p).sum(dim=-1)
        if entropy_t_gate:
            t_gate = (t.square()).unsqueeze(1).expand(B, L)[is_masked]
            ent_w = slot_weights * t_gate
        else:
            ent_w = slot_weights
        loss = loss - entropy_reg * ((ent * ent_w).sum() / float(B))
    if chord_entropy_reg > 0.0 and model.training:
        # Shift-invariant conditional chord entropy H(y | y in 1..255), weighted by detached P(note) & optional t^2!
        # Calibrates non-empty lane/chord uncertainty at t=1.0 WITHOUT shifting P(empty) or inflating note density.
        p_note_det = (1.0 - F.softmax(logits_f32, dim=-1)[:, 0]).detach()
        log_q = F.log_softmax(logits_f32[:, 1:256], dim=-1)
        h_chord = -(log_q.exp() * log_q).sum(dim=-1)
        if entropy_t_gate:
            t_gate = (t.square()).unsqueeze(1).expand(B, L)[is_masked]
            cw = slot_weights * p_note_det * t_gate
        else:
            cw = slot_weights * p_note_det
        loss = loss - chord_entropy_reg * ((h_chord * cw).sum() / float(B))

    with torch.no_grad():
        preds_m = logits_m.argmax(dim=-1)
        n_masked = max(1, y_m.numel())
        acc_all = (preds_m == y_m).float().sum() / n_masked
        ne_sel = y_m != 0
        n_ne = int(ne_sel.sum().item())
        acc_ne = (preds_m[ne_sel] == y_m[ne_sel]).float().mean() if n_ne > 0 else torch.tensor(0.0, device=device)

    metrics = {
        "loss": float(loss.item()),
        "mdlm_loss": pure_mdlm_loss,
        "acc_masked": float(acc_all.item()),
        "acc_nonempty": float(acc_ne.item()),
        "has_ne": 1.0 if n_ne > 0 else 0.0,
        "aux_ln_mae": aux_ln_mae,
    }
    return loss, metrics


def onset_f1_ms(gen_times_ms: list[int], gt_times_ms: list[int], tol_ms: int = 30) -> float:
    """Compute F1 score of unique rhythmic onset timestamps within ±tol_ms."""
    g = sorted(set(gen_times_ms))
    r = sorted(set(gt_times_ms))
    if not g or not r:
        return 0.0
    i = j = hits = 0
    while i < len(g) and j < len(r):
        diff = g[i] - r[j]
        if abs(diff) <= tol_ms:
            hits += 1
            i += 1
            j += 1
        elif diff < -tol_ms:
            i += 1
        else:
            j += 1
    prec = hits / len(g)
    rec = hits / len(r)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


@torch.inference_mode()
def evaluate_validation(
    ema_model: HourglassQuaverDiT,
    val_loader: DataLoader,
    val_dataset: QuaverChartDataset,
    gen_eval_indices: list[int],
    device: torch.device,
    sample_out_dir: Path | None = None,
    remdm_steps: int = 32,
    cfg_scale: float = 1.5,
) -> dict[str, float]:
    """Run deterministic MDLM val loss + pure t=1.0 val loss + real end-to-end ReMDM chart generation eval."""
    ema_model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(12345)

    tot_loss = tot_acc = tot_ne = tot_ne_w = tot_t1_loss = tot_aux_ln = 0.0
    n_batches = n_aux = 0
    for batch in val_loader:
        _, m = compute_mdlm_loss_and_metrics(
            ema_model, batch, device,
            cond_drop_p=0.0, style_drop_p=0.0, creator_drop_p=1.0, phrase_mask_p=0.0,
            t_power=1.0, fixed_seed_gen=gen,
        )
        _, m_t1 = compute_mdlm_loss_and_metrics(
            ema_model, batch, device,
            cond_drop_p=0.0, style_drop_p=0.0, creator_drop_p=1.0, phrase_mask_p=0.0,
            force_t=1.0, fixed_seed_gen=gen,
        )
        tot_loss += m["mdlm_loss"]
        tot_t1_loss += m_t1["mdlm_loss"]
        tot_acc += m["acc_masked"]
        tot_ne += m["acc_nonempty"] * m["has_ne"]
        tot_ne_w += m["has_ne"]
        if m_t1.get("aux_ln_mae", -1.0) >= 0.0:
            tot_aux_ln += m_t1["aux_ln_mae"]
            n_aux += 1
        n_batches += 1

    res = {
        "val/loss": tot_loss / max(1, n_batches),
        "val/loss_t1": tot_t1_loss / max(1, n_batches),
        "val/acc_masked": tot_acc / max(1, n_batches),
        "val/acc_nonempty": tot_ne / max(1e-6, tot_ne_w),
    }
    if n_aux > 0:
        res["val/aux_ln_mae"] = tot_aux_ln / n_aux

    # End-to-end generation eval on fixed diverse validation songs
    uses_ln_cond = bool(getattr(ema_model.cfg, "use_ln_cond", True))
    diff_maes, ln_maes, onset_f1s, dens_ratios, hb_errs, gen_lns = [], [], [], [], [], []
    for ds_idx in gen_eval_indices:
        item = val_dataset[ds_idx]
        audio = item["audio"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        sub_b = item["sub_beat"].unsqueeze(0).to(device)
        bar_b = item["bar_beat"].unsqueeze(0).to(device)
        lbpm = item["log_bpm"].unsqueeze(0).to(device)

        target_diff = float(item["diff"])
        target_ln = float(item["ln_ratio"])
        gt_toks = item["tokens"].numpy().astype(np.uint8)
        bt_s = item["beat_times_s"].numpy()
        bpms = item["beat_bpms"].numpy()

        gen_toks_t = ema_model.sample_remdm(
            audio, sub_b, bar_b, lbpm,
            diff=target_diff,
            ln_ratio=target_ln if uses_ln_cond else None,
            style_vec=None,   # test realistic auto-style mode!
            year_norm=float(item["year_norm"]),
            creator_idx=0,
            source_game=0,    # Always evaluate in Quaver target style!
            steps=remdm_steps,
            cfg_scale=cfg_scale,
            temperature=0.80,
            remask_prob=0.08,
        )
        gen_toks = gen_toks_t[0].cpu().numpy().astype(np.uint8)

        slot_ms = beat_times_s_to_slot_times_ms(bt_s)
        gt_objs = decode_tokens_to_hit_objects(gt_toks, slot_ms, cleanup_ln_splits=False)
        gen_objs = decode_tokens_to_hit_objects(gen_toks, slot_ms)

        if sample_out_dir is not None:
            out_qua = sample_out_dir / f"val_{item['map_id']}_target{target_diff:.1f}.qua"
            write_qua_file(
                out_qua, gen_toks, bt_s, bpms,
                title=f"Val {item['map_id']} (Target {target_diff:.1f})",
                difficulty_name=f"AI {target_diff:.1f}",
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
        gen_ln = (sum(1 for h in gen_objs if h.end_time > h.start_time) / max(1, len(gen_objs)))
        left_frac = (sum(1 for h in gen_objs if h.lane <= 2) / max(1, len(gen_objs))) if gen_objs else 0.5

        diff_maes.append(abs(gen_diff - target_diff))
        ln_maes.append(abs(gen_ln - target_ln))
        gen_lns.append(gen_ln)
        onset_f1s.append(onset_f1_ms([h.start_time for h in gen_objs], [h.start_time for h in gt_objs], tol_ms=30))
        dens_ratios.append(len(gen_objs) / max(1, len(gt_objs)))
        hb_errs.append(abs(left_frac - 0.5))

    if diff_maes:
        res["gen/diff_mae"] = float(np.mean(diff_maes))
        res["gen/ln_ratio_mae"] = float(np.mean(ln_maes))
        res["gen/ln_mean"] = float(np.mean(gen_lns))
        res["gen/onset_f1_30ms"] = float(np.mean(onset_f1s))
        res["gen/density_ratio"] = float(np.mean(dens_ratios))
        res["gen/hand_balance_err"] = float(np.mean(hb_errs))
    return res


def update_ema(ema_model: HourglassQuaverDiT, model: HourglassQuaverDiT, decay: float) -> None:
    with torch.no_grad():
        ema_params = list(ema_model.parameters())
        src_params = list(model.parameters())
        torch._foreach_mul_(ema_params, decay)
        torch._foreach_add_(ema_params, src_params, alpha=1.0 - decay)


def run_stage0_overfit(args: argparse.Namespace) -> None:
    """Stage 0 sanity check: overfit 1 real ranked Quaver map -> generate via ReMDM -> export .qua."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    seed_everything(args.seed)

    print("Loading charts_4k.pt for Stage 0 (1-song overfit sanity check)...")
    blob = torch.load(CHARTS_PT, map_location="cpu", weights_only=False)
    # Pick a clean mid-difficulty ~200-320 beat chart
    pick_id = None
    for mid in blob["train_ids"]:
        c = blob["charts"][mid]
        if 14.0 <= c["diff"] <= 18.0 and 180 <= c["num_beats"] <= 300:
            pick_id = mid
            break
    assert pick_id is not None
    c = blob["charts"][pick_id]
    print(f"Selected map_id={pick_id}: diff={c['diff']:.2f}, beats={c['num_beats']} (L={c['num_beats']*24}, DiT_N={c['num_beats']*4})")

    ds = QuaverChartDataset(
        blob, [pick_id],
        is_train=False, max_beats=512, crop_prob=0.0, mirror_prob=0.0, jitter_std_ms=0.0,
    )
    item = ds[0]
    batch = collate_quaver_batch([item])

    cfg = HourglassDiTConfig(
        d_model=args.d_model, n_layers=args.n_layers, d_fine=args.d_fine,
        dropout=0.0, audio_dropout=0.0,
        use_checkpoint=args.checkpoint_every > 0, checkpoint_every=args.checkpoint_every,
    )
    model = HourglassQuaverDiT(cfg).to(device)
    tot_p, muon_p_n, adam_p_n = model.count_parameters()
    print(f"Model params: {tot_p/1e6:.2f}M (Muon: {muon_p_n/1e6:.2f}M, AdamW: {adam_p_n/1e6:.2f}M)")

    muon_params, adam_params = model.split_param_groups()
    opt_muon = torch.optim.Muon(
        muon_params, lr=args.muon_lr, weight_decay=0.0, momentum=0.95, adjust_lr_fn="match_rms_adamw"
    )
    opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr, betas=(0.9, 0.95), weight_decay=0.0)

    steps = args.overfit_steps
    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        loss, m = compute_mdlm_loss_and_metrics(
            model, batch, device, cond_drop_p=0.0, style_drop_p=0.0, creator_drop_p=0.0
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()
        if step == 1 or step % 50 == 0 or step == steps:
            dt = time.perf_counter() - t0
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[Stage0 step {step:4d}/{steps}] loss={m['loss']:.4f} "
                f"acc_all={m['acc_masked']:.4f} acc_ne={m['acc_nonempty']:.4f} "
                f"vram={vram:.2f}GB ({step/dt:.1f} step/s)",
                flush=True,
            )

    # Sample full song from 100% [MASK] using ReMDM!
    model.eval()
    audio = item["audio"].unsqueeze(0).to(device, dtype=torch.bfloat16)
    sub_b = item["sub_beat"].unsqueeze(0).to(device)
    bar_b = item["bar_beat"].unsqueeze(0).to(device)
    lbpm = item["log_bpm"].unsqueeze(0).to(device)
    gen_toks_t = model.sample_remdm(
        audio, sub_b, bar_b, lbpm,
        diff=float(item["diff"]),
        ln_ratio=float(item["ln_ratio"]),
        style_vec=item["style_vec"],
        year_norm=float(item["year_norm"]),
        creator_idx=int(item["creator_idx"]),
        steps=24, cfg_scale=1.0, temperature=0.3, remask_prob=0.10,
    )
    gen_toks = gen_toks_t[0].cpu().numpy().astype(np.uint8)
    gt_toks = item["tokens"].numpy().astype(np.uint8)
    exact_match = float((gen_toks == gt_toks).mean())
    ne_match = float(((gen_toks == gt_toks) & (gt_toks != 0)).sum() / max(1, (gt_toks != 0).sum()))

    bt_s = item["beat_times_s"].numpy()
    bpms = item["beat_bpms"].numpy()
    out_qua = OUT_ROOT / f"stage0_overfit_{pick_id}.qua"
    gen_objs = write_qua_file(
        out_qua, gen_toks, bt_s, bpms,
        title=f"Stage0 Overfit {pick_id}", difficulty_name="Stage0 Test",
    )
    slot_ms = beat_times_s_to_slot_times_ms(bt_s)
    gt_objs = decode_tokens_to_hit_objects(gt_toks, slot_ms, cleanup_ln_splits=False)
    t_start = float(bt_s[0]) * 1000.0
    gen_shifted = [
        type(h)(
            start_time=max(0, int(round(h.start_time - t_start))),
            lane=h.lane,
            end_time=max(0, int(round(h.end_time - t_start))) if h.end_time > h.start_time else 0,
        )
        for h in gen_objs
    ]
    gen_diff = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=gen_shifted), rate=1.0)
    f1 = onset_f1_ms([h.start_time for h in gen_objs], [h.start_time for h in gt_objs], tol_ms=15)

    print("\n=== Stage 0 Overfit Verification ===")
    print(f"Exported: {out_qua}")
    print(f"Full-song ReMDM exact token match: {exact_match*100:.2f}% (non-empty match: {ne_match*100:.2f}%)")
    print(f"Onset F1 (±15ms): {f1*100:.2f}% | Notes: gen={len(gen_objs)} vs gt={len(gt_objs)}")
    print(f"Quaver.API diff:  gen={gen_diff:.3f} vs gt={item['diff']:.3f} (err={abs(gen_diff - item['diff']):.3f})")


def run_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_everything(args.seed)

    run_dir = CKPT_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    charts_pt = Path(args.charts_pt)
    print(f"Loading tokenized dataset from {charts_pt}...")
    blob = torch.load(charts_pt, map_location="cpu", weights_only=False)
    train_ids: list[int] = list(blob["train_ids"])
    val_ids: list[int] = list(blob["val_ids"])
    if args.quaver_only:
        train_ids = [mid for mid in train_ids if int(blob["charts"][mid].get("source_game", 0)) == 0]
        print(f"Filtered to Quaver-only training charts: {len(train_ids)}")
    elif args.quaver_oversample > 1:
        q_ids = [mid for mid in train_ids if int(blob["charts"][mid].get("source_game", 0)) == 0]
        train_ids = train_ids + q_ids * (args.quaver_oversample - 1)
        q_pct = (len(q_ids) * args.quaver_oversample) / max(1, len(train_ids)) * 100.0
        print(f"Oversampled Quaver {args.quaver_oversample}x -> {len(train_ids)} effective train charts ({q_pct:.1f}% Quaver)")

    train_ds = QuaverChartDataset(
        blob, train_ids,
        is_train=True,
        max_beats=args.max_beats,
        crop_prob=args.crop_prob,
        mirror_prob=args.mirror_prob,
        jitter_std_ms=args.jitter_std_ms,
        lru_cache_size=args.lru_cache,
    )
    val_ds = QuaverChartDataset(
        blob, val_ids,
        is_train=False,
        max_beats=args.max_beats,
        crop_prob=0.0,
        mirror_prob=0.0,
        jitter_std_ms=0.0,
        lru_cache_size=32,
    )

    train_sampler = TokenBudgetBatchSampler(
        train_ds.lengths_beats,
        max_dit_tokens=args.max_dit_tokens,
        max_batch_size=args.max_batch_size,
        shuffle=True,
        seed=args.seed,
        crop_prob=args.crop_prob,
        raw_lengths_beats=train_ds.raw_lengths_beats,
        max_beats=args.max_beats,
        bucket_beats=args.bucket_beats,
    )
    val_sampler = TokenBudgetBatchSampler(
        val_ds.lengths_beats,
        max_dit_tokens=args.max_dit_tokens,
        max_batch_size=args.max_batch_size,
        shuffle=False,
        seed=args.seed,
    )

    train_collate = BucketedCollateFn(bucket_beats=args.bucket_beats, max_beats=args.max_beats)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=train_collate,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=0,
        collate_fn=collate_quaver_batch,
        pin_memory=True,
    )

    # Pick 6 diverse fixed validation songs (across diff 4..27 + LN styles) for generation eval
    val_by_diff = sorted(range(len(val_ids)), key=lambda i: blob["charts"][val_ids[i]]["diff"])
    gen_eval_indices = [
        val_by_diff[int(frac * (len(val_by_diff) - 1))]
        for frac in (0.08, 0.25, 0.45, 0.65, 0.82, 0.94)
    ]

    cfg = HourglassDiTConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_fine=args.d_fine,
        dropout=args.dropout,
        audio_dropout=args.audio_dropout,
        drop_path=args.drop_path,
        num_source_games=args.num_source_games,
        use_ln_cond=not args.no_ln_cond,
        use_style_cond=not args.no_style_cond,
        use_creator_cond=not args.no_creator_cond,
        aux_style_head=args.aux_style_head,
        use_checkpoint=args.checkpoint_every > 0,
        checkpoint_every=args.checkpoint_every,
    )
    model = HourglassQuaverDiT(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    tot_p, muon_p_n, adam_p_n = model.count_parameters()
    print(f"HourglassQuaverDiT: {tot_p/1e6:.2f}M params (Muon: {muon_p_n/1e6:.2f}M, AdamW: {adam_p_n/1e6:.2f}M)")
    print(f"Train: {len(train_ids)} charts ({len(train_sampler)} micro-batches/epoch) | Val: {len(val_ids)} charts")

    muon_params, adam_params = model.split_param_groups()
    if args.optimizer == "adamw":
        opt_muon = torch.optim.AdamW(
            muon_params,
            lr=args.muon_lr,
            betas=(0.9, 0.98),
            weight_decay=args.muon_wd,
            fused=(device.type == "cuda"),
        )
        opt_adam = torch.optim.AdamW(
            adam_params,
            lr=args.adam_lr,
            betas=(0.9, 0.98),
            weight_decay=args.adam_wd,
            fused=(device.type == "cuda"),
        )
    else:
        opt_muon = torch.optim.Muon(
            muon_params,
            lr=args.muon_lr,
            weight_decay=args.muon_wd,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            adjust_lr_fn="match_rms_adamw",
        )
        opt_adam = torch.optim.AdamW(
            adam_params,
            lr=args.adam_lr,
            betas=(0.9, 0.95),
            weight_decay=args.adam_wd,
            fused=(device.type == "cuda"),
        )

    start_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    best_val_t1 = float("inf")
    ema_warmed = False
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        opt_muon.load_state_dict(ckpt["opt_muon"])
        opt_adam.load_state_dict(ckpt["opt_adam"])
        start_step = int(ckpt["step"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_val_t1 = float(ckpt.get("best_val_t1", float("inf")))
        ema_warmed = True
        print(
            f"Resumed from {args.resume} at step {start_step} "
            f"(ep {start_epoch+1}, best_val_loss={best_val_loss:.4f}, best_val_t1={best_val_t1:.4f})"
        )
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        src_key = "model" if args.init_from_raw else ("ema_model" if "ema_model" in ckpt else "model")
        model.load_state_dict(ckpt[src_key])
        if args.shrink_factor < 1.0:
            # Ash & Adams (NeurIPS 2020) Shrink-and-Perturb: escape memorized warm-start basins
            sf = float(args.shrink_factor)
            fresh = HourglassQuaverDiT(cfg).to(device)
            with torch.no_grad():
                for (name, p), (_, p_f) in zip(model.named_parameters(), fresh.named_parameters()):
                    p.mul_(sf).add_(p_f, alpha=1.0 - sf)
            del fresh
            print(f"Applied Shrink-and-Perturb (shrink_factor={sf:.3f}) to escape memorized warm-start basin!")
        ema_model.load_state_dict(model.state_dict())
        if args.init_optimizer and "opt_muon" in ckpt and "opt_adam" in ckpt:
            opt_muon.load_state_dict(ckpt["opt_muon"])
            opt_adam.load_state_dict(ckpt["opt_adam"])
        ema_warmed = True
        print(
            f"Initialized weights from {args.init_from} [{src_key}] "
            f"(src step={ckpt.get('step')}, src val_loss={ckpt.get('best_val_loss', 0):.4f}, "
            f"src val_t1={ckpt.get('best_val_t1', 0):.4f}, init_opt={args.init_optimizer})"
        )

    train_model = model
    if args.compile_mode != "none":
        dyn = args.compile_mode != "regional_static"
        print(f"Regional Triton compile enabled: mode={args.compile_mode} (dynamic={dyn})...", flush=True)
        for blk in model.blocks:
            blk.compile(dynamic=dyn)
        if args.compile_mode in ("regional", "regional_static"):
            for blk in model.enc_conv:
                blk.compile(dynamic=dyn)
            for blk in model.dec_conv:
                blk.compile(dynamic=dyn)
    elif args.compile:
        print("Compiling HourglassQuaverDiT with torch.compile(dynamic=True)...")
        train_model = torch.compile(model, dynamic=True)

    # Weights & Biases init
    wandb_run = None
    if not args.no_wandb:
        import wandb
        cfg_dict = {
            **vars(args),
            "total_params": tot_p,
            "muon_params": muon_p_n,
            "adam_params": adam_p_n,
            "train_charts": len(train_ids),
            "val_charts": len(val_ids),
            "gpu": torch.cuda.get_device_name(0),
        }
        wandb_kwargs: dict[str, Any] = dict(
            project=args.wandb_project,
            name=args.run_name,
            resume="allow" if (args.resume or args.wandb_id) else None,
        )
        if args.wandb_id:
            wandb_kwargs["id"] = args.wandb_id
        else:
            wandb_kwargs["config"] = cfg_dict
        wandb_run = wandb.init(**wandb_kwargs)
        if args.wandb_id:
            wandb_run.config.update(cfg_dict, allow_val_change=True)
        print(f"W&B run URL: {wandb_run.url}", flush=True)

    step = start_step
    epoch = start_epoch
    opt_muon.zero_grad(set_to_none=True)
    opt_adam.zero_grad(set_to_none=True)

    accum_loss = 0.0
    accum_acc = 0.0
    accum_ne = 0.0
    accum_ne_w = 0.0
    accum_dit_toks = 0
    accum_pad_toks = 0
    micro_count = 0
    t_log = time.perf_counter()

    no_improve_t1 = 0
    if args.eval_at_start and start_step == 0:
        t_ev = time.perf_counter()
        val_metrics = evaluate_validation(
            ema_model, val_loader, val_ds, gen_eval_indices, device,
            sample_out_dir=None, remdm_steps=32, cfg_scale=1.5,
        )
        ev_s = time.perf_counter() - t_ev
        best_val_loss = float(val_metrics["val/loss"])
        best_val_t1 = float(val_metrics["val/loss_t1"])
        if wandb_run is not None:
            wandb_run.log(val_metrics, step=0)
        print(
            f"  [EVAL step 0 ({ev_s:.1f}s)] "
            f"val_loss={best_val_loss:.4f} val_t1={best_val_t1:.4f} val_ne={val_metrics['val/acc_nonempty']:.4f} | "
            f"gen_diff_mae={val_metrics.get('gen/diff_mae', 0):.2f} "
            f"gen_ln_mae={val_metrics.get('gen/ln_ratio_mae', 0):.3f} "
            f"onset_f1={val_metrics.get('gen/onset_f1_30ms', 0):.3f} "
            f"dens={val_metrics.get('gen/density_ratio', 0):.2f}x",
            flush=True,
        )

    model.train()
    while step < args.max_steps:
        train_sampler.set_epoch(epoch)
        for batch in train_loader:
            loss, m = compute_mdlm_loss_and_metrics(
                train_model, batch, device,
                cond_drop_p=args.cond_drop_p, style_drop_p=args.style_drop_p, creator_drop_p=args.creator_drop_p,
                phrase_mask_p=args.phrase_mask_p, t_power=args.t_power,
                full_mask_prob=args.full_mask_prob, t_weight_power=args.t_weight_power,
                audio_noise_std=args.audio_noise_std, audio_chan_drop=args.audio_chan_drop,
                audio_time_mask_p=args.audio_time_mask_p,
                z_loss_weight=args.z_loss_weight, entropy_reg=args.entropy_reg,
                chord_entropy_reg=args.chord_entropy_reg,
                entropy_t_gate=args.entropy_t_gate,
                aux_style_weight=args.aux_style_weight,
            )
            (loss / args.grad_accum).backward()

            accum_loss += m["loss"]
            accum_acc += m["acc_masked"]
            accum_ne += m["acc_nonempty"] * m["has_ne"]
            accum_ne_w += m["has_ne"]
            accum_dit_toks += int(batch["valid_mask"].sum().item() // 6)
            accum_pad_toks += int(batch["valid_mask"].numel() // 6)
            micro_count += 1

            if micro_count < args.grad_accum:
                continue

            # Optimizer step
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            lr_mult = wsd_lr_mult(step, args.warmup_steps, args.max_steps, decay_frac=args.decay_frac, min_mult=args.min_lr_mult)
            for pg in opt_muon.param_groups:
                pg["lr"] = args.muon_lr * lr_mult
            for pg in opt_adam.param_groups:
                pg["lr"] = args.adam_lr * lr_mult

            opt_muon.step()
            opt_adam.step()
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            step += 1
            ema_decay = args.ema_decay if ema_warmed else min(args.ema_decay, (1.0 + step) / (10.0 + step))
            update_ema(ema_model, model, ema_decay)

            avg_loss = accum_loss / micro_count
            avg_acc = accum_acc / micro_count
            avg_ne = accum_ne / max(1e-6, accum_ne_w)

            if step == 1 or step % args.log_every == 0:
                dt = max(1e-3, time.perf_counter() - t_log)
                tok_s = accum_dit_toks / dt
                pad_eff = accum_dit_toks / max(1, accum_pad_toks)
                vram_gb = torch.cuda.max_memory_allocated() / 1e9
                log_dict = {
                    "train/loss": avg_loss,
                    "train/acc_masked": avg_acc,
                    "train/acc_nonempty": avg_ne,
                    "train/grad_norm": grad_norm,
                    "train/epoch": epoch + 1,
                    "lr/muon": opt_muon.param_groups[0]["lr"],
                    "lr/adamw": opt_adam.param_groups[0]["lr"],
                    "perf/dit_tok_per_s": tok_s,
                    "perf/pad_eff": pad_eff,
                    "perf/vram_gb": vram_gb,
                }
                if wandb_run is not None:
                    wandb_run.log(log_dict, step=step)
                print(
                    f"[step {step:6d}/{args.max_steps} | ep {epoch+1:2d}] "
                    f"loss={avg_loss:.4f} acc={avg_acc:.4f} ne={avg_ne:.4f} "
                    f"gn={grad_norm:.2f} lr_m={opt_muon.param_groups[0]['lr']:.2e} "
                    f"tok/s={tok_s:.0f} eff={pad_eff*100:.0f}% vram={vram_gb:.2f}G",
                    flush=True,
                )
                accum_dit_toks = 0
                accum_pad_toks = 0
                t_log = time.perf_counter()

            accum_loss = accum_acc = accum_ne = accum_ne_w = 0.0
            micro_count = 0

            # Validation + Real Generation Eval + Checkpointing
            if step % args.eval_every == 0 or step == args.max_steps:
                t_ev = time.perf_counter()
                sample_dir = run_dir / "samples" / f"step_{step:06d}"
                val_metrics = evaluate_validation(
                    ema_model, val_loader, val_ds, gen_eval_indices, device,
                    sample_out_dir=sample_dir, remdm_steps=32, cfg_scale=1.5,
                )
                model.train()
                ev_s = time.perf_counter() - t_ev
                if wandb_run is not None:
                    wandb_run.log(val_metrics, step=step)
                aux_str = f" aux_ln={val_metrics['val/aux_ln_mae']:.3f}" if "val/aux_ln_mae" in val_metrics else ""
                print(
                    f"  [EVAL step {step} ({ev_s:.1f}s)] "
                    f"val_loss={val_metrics['val/loss']:.4f} val_t1={val_metrics['val/loss_t1']:.4f} val_ne={val_metrics['val/acc_nonempty']:.4f} | "
                    f"gen_diff_mae={val_metrics.get('gen/diff_mae', 0):.2f} "
                    f"gen_ln_mae={val_metrics.get('gen/ln_ratio_mae', 0):.3f} "
                    f"onset_f1={val_metrics.get('gen/onset_f1_30ms', 0):.3f} "
                    f"dens={val_metrics.get('gen/density_ratio', 0):.2f}x "
                    f"ln_mean={val_metrics.get('gen/ln_mean', 0)*100:.1f}%{aux_str}",
                    flush=True,
                )

                cur_val_loss = float(val_metrics["val/loss"])
                cur_val_t1 = float(val_metrics["val/loss_t1"])
                new_best_val = cur_val_loss < best_val_loss
                new_best_t1 = cur_val_t1 < best_val_t1
                if new_best_val:
                    best_val_loss = cur_val_loss
                if new_best_t1:
                    best_val_t1 = cur_val_t1

                ckpt_payload = {
                    "step": step,
                    "epoch": epoch,
                    "cfg": vars(cfg),
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "opt_muon": opt_muon.state_dict(),
                    "opt_adam": opt_adam.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_t1": best_val_t1,
                    "val_metrics": val_metrics,
                }
                torch.save(ckpt_payload, run_dir / "latest.pt")
                if new_best_val:
                    torch.save(ckpt_payload, run_dir / "best_val.pt")
                    print(f"  [CKPT] New best val_loss={best_val_loss:.4f} saved!", flush=True)
                if new_best_t1:
                    torch.save(ckpt_payload, run_dir / "best_t1.pt")
                    print(f"  [CKPT] New best val_t1={best_val_t1:.4f} saved!", flush=True)
                    no_improve_t1 = 0
                else:
                    no_improve_t1 += 1
                    if args.early_stop_patience > 0 and no_improve_t1 >= args.early_stop_patience:
                        print(
                            f"\n[EARLY STOP] val_t1 did not improve for {no_improve_t1} evals "
                            f"(best_val_t1={best_val_t1:.4f}, best_val_loss={best_val_loss:.4f}). Stopping cleanly.",
                            flush=True,
                        )
                        if wandb_run is not None:
                            wandb_run.finish()
                        return
                t_log = time.perf_counter()

            if step >= args.max_steps:
                break

            # Graceful save-and-stop hook for local dashboard (loses 0 steps!)
            stop_flag = run_dir / ".save_and_stop"
            if stop_flag.exists():
                try:
                    stop_flag.unlink()
                except OSError:
                    pass
                print(f"\n[DASHBOARD] Graceful save-and-stop requested at step {step}. Saving latest.pt...", flush=True)
                torch.save(
                    {
                        "step": step,
                        "epoch": epoch,
                        "cfg": vars(cfg),
                        "model": model.state_dict(),
                        "ema_model": ema_model.state_dict(),
                        "opt_muon": opt_muon.state_dict(),
                        "opt_adam": opt_adam.state_dict(),
                        "best_val_loss": best_val_loss,
                        "best_val_t1": best_val_t1,
                    },
                    run_dir / "latest.pt",
                )
                print(f"[DASHBOARD] Saved latest.pt at step {step}. Exiting cleanly.", flush=True)
                if wandb_run is not None:
                    wandb_run.finish()
                return
        epoch += 1

    if wandb_run is not None:
        wandb_run.finish()
    print(f"\nTraining complete! Best val_loss={best_val_loss:.4f} | Best val_t1={best_val_t1:.4f}. Checkpoints in {run_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--overfit-one", action="store_true", help="Run Stage 0 1-song overfit sanity check")
    p.add_argument("--overfit-steps", type=int, default=350)

    # Model (~50.4M params)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=13)
    p.add_argument("--d-fine", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--audio-dropout", type=float, default=0.10)
    p.add_argument("--drop-path", type=float, default=0.0, help="Stochastic depth across DiT blocks (train-only)")
    p.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"], help="muon (hybrid) or pure adamw")
    p.add_argument("--num-source-games", type=int, default=0, help="0=legacy Quaver-only, 2=combined (0=Quaver, 1=osu!mania)")
    p.add_argument("--no-ln-cond", action="store_true", help="Remove LN ratio conditioning (model decides LN amount from audio)")
    p.add_argument("--no-style-cond", action="store_true", help="Remove 8-dim style_vec conditioning (model decides chart style from audio)")
    p.add_argument("--no-creator-cond", action="store_true", help="Remove mapper creator_idx conditioning")
    p.add_argument("--aux-style-head", action="store_true", help="Enable train-only song-level LN+style auxiliary prediction head")
    p.add_argument("--aux-style-weight", type=float, default=0.0, help="Loss weight for train-only aux LN+style head")
    p.add_argument("--checkpoint-every", type=int, default=0, help="0=no ckpt (fastest), 1=all, 3=every 3rd")
    p.add_argument("--compile", action="store_true", help="Enable whole-model torch.compile(dynamic=True)")
    p.add_argument(
        "--compile-mode",
        type=str,
        default="regional",
        choices=["none", "blocks", "regional", "regional_static"],
        help="Regional Triton compile mode (blocks=DiTBlock, regional=DiTBlock+ConvNeXt)",
    )
    p.add_argument("--bucket-beats", type=int, default=0, help="Optional fixed beat bucket size (0=tight continuous)")

    # Training & batching (tuned for RTX 3070 8 GB)
    p.add_argument("--charts-pt", type=str, default=str(CHARTS_PT), help="Path to tokenized charts .pt file")
    p.add_argument("--run-name", type=str, default="hourglass-dit-50m-v4")
    p.add_argument("--wandb-project", type=str, default="quaver-map-gen")
    p.add_argument("--wandb-id", type=str, default="", help="Optional existing W&B run ID to append onto on --resume")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--init-from", type=str, default="", help="Initialize weights cleanly from checkpoint (new schedule/run)")
    p.add_argument("--init-from-raw", action="store_true", help="Load raw 'model' weights instead of 'ema_model' with --init-from")
    p.add_argument("--init-optimizer", action="store_true", help="Also load optimizer momentum buffers with --init-from")
    p.add_argument("--shrink-factor", type=float, default=1.0, help="Shrink-and-Perturb alpha in (0,1] on --init-from (1.0=off)")
    p.add_argument("--eval-at-start", action="store_true", help="Run baseline Step 0 eval right after --init-from")
    p.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N evals without val_t1 improvement (0=off)")
    p.add_argument("--quaver-only", action="store_true", help="Filter train_ids to source_game==0 (Quaver) only")
    p.add_argument("--quaver-oversample", type=int, default=1, help="Repeat Quaver train charts Nx in combined training")
    p.add_argument("--max-steps", type=int, default=12000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--decay-frac", type=float, default=0.25, help="Final fraction of steps for WSD cosine LR decay")
    p.add_argument("--min-lr-mult", type=float, default=0.10, help="Final LR floor multiplier at end of cosine decay")
    p.add_argument("--max-beats", type=int, default=512)
    p.add_argument("--crop-prob", type=float, default=0.35)
    p.add_argument("--mirror-prob", type=float, default=0.50)
    p.add_argument("--jitter-std-ms", type=float, default=4.0)
    p.add_argument("--cond-drop-p", type=float, default=0.10)
    p.add_argument("--style-drop-p", type=float, default=0.30)
    p.add_argument("--creator-drop-p", type=float, default=0.50)
    p.add_argument("--phrase-mask-p", type=float, default=0.25)
    p.add_argument("--t-power", type=float, default=0.6, help="Skew training t=0.05+0.95*u^p (<1 focuses more on high-t generation)")
    p.add_argument("--full-mask-prob", type=float, default=0.0, help="Probability of forcing exact t=1.0 (100% masked) per item")
    p.add_argument("--t-weight-power", type=float, default=1.0, help="Exponent p in 1/max(t,0.10)^p loss weighting")
    p.add_argument("--audio-noise-std", type=float, default=0.0, help="Train-only Gaussian noise scale on frozen audio embeddings")
    p.add_argument("--audio-chan-drop", type=float, default=0.0, help="Train-only per-song audio feature channel dropout")
    p.add_argument("--audio-time-mask-p", type=float, default=0.0, help="Train-only SpecAugment 1-beat audio time masking prob")
    p.add_argument("--z-loss-weight", type=float, default=0.0, help="Train-only PaLM logit z-loss penalty")
    p.add_argument("--entropy-reg", type=float, default=0.0, help="Train-only full-vocab confidence penalty (-beta * H(p))")
    p.add_argument("--chord-entropy-reg", type=float, default=0.0, help="Train-only conditional non-empty chord entropy reg (preserves P(empty))")
    p.add_argument("--entropy-t-gate", action="store_true", help="Scale entropy-reg / chord-entropy-reg by t^2")
    p.add_argument("--max-dit-tokens", type=int, default=6144)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lru-cache", type=int, default=256)

    # Optimizers (Muon match_rms_adamw + fused AdamW)
    p.add_argument("--muon-lr", type=float, default=1.5e-3)
    p.add_argument("--muon-wd", type=float, default=0.02)
    p.add_argument("--adam-lr", type=float, default=4e-4)
    p.add_argument("--adam-wd", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)

    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.overfit_one:
        run_stage0_overfit(args)
    else:
        run_training(args)
