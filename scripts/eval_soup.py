"""Evaluate single checkpoints and search optimal Model Soup (weight-space average)
coefficients for minimizing val/loss_t1 while verifying val/loss & 12-song generation quality.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))

from model.dataset import QuaverChartDataset, TokenBudgetBatchSampler, collate_quaver_batch
from model.hourglass_dit import HourglassDiTConfig, HourglassQuaverDiT
from tools.qua_export import beat_times_s_to_slot_times_ms, decode_tokens_to_hit_objects
from tools.quaver_diff import QuaMap, calculate_difficulty
from train import compute_mdlm_loss_and_metrics, onset_f1_ms


def build_val_loader():
    blob = torch.load(PROJECT_ROOT / "data" / "processed" / "charts_4k.pt", map_location="cpu", weights_only=False)
    val_ids = blob["val_ids"]
    val_ds = QuaverChartDataset(blob, val_ids, is_train=False, max_beats=512, crop_prob=0.0, mirror_prob=0.0, jitter_std_ms=0.0)
    val_sampler = TokenBudgetBatchSampler(val_ds.lengths_beats, max_dit_tokens=6144, max_batch_size=8, shuffle=False, seed=42)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=0, collate_fn=collate_quaver_batch, pin_memory=True)
    return blob, val_ds, val_loader


@torch.inference_mode()
def eval_val_metrics(model: HourglassQuaverDiT, val_loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(12345)
    tl = tt1 = tne = tnew = 0.0
    nb = 0
    for batch in val_loader:
        _, mt = compute_mdlm_loss_and_metrics(
            model, batch, device, cond_drop_p=0.0, style_drop_p=0.0, creator_drop_p=1.0,
            phrase_mask_p=0.0, t_power=1.0, fixed_seed_gen=gen,
        )
        _, mt1 = compute_mdlm_loss_and_metrics(
            model, batch, device, cond_drop_p=0.0, style_drop_p=0.0, creator_drop_p=1.0,
            phrase_mask_p=0.0, force_t=1.0, fixed_seed_gen=gen,
        )
        tl += mt["loss"]
        tt1 += mt1["loss"]
        tne += mt["acc_nonempty"] * mt["has_ne"]
        tnew += mt["has_ne"]
        nb += 1
    return {
        "val_loss": tl / max(1, nb),
        "val_t1": tt1 / max(1, nb),
        "val_ne": tne / max(1e-6, tnew),
    }


@torch.inference_mode()
def eval_gen_12(model: HourglassQuaverDiT, blob: dict[str, Any], val_ds: QuaverChartDataset, device: torch.device, source_game: int = 0) -> dict[str, float]:
    model.eval()
    val_ids = blob["val_ids"]
    val_by_diff = sorted(range(len(val_ids)), key=lambda i: blob["charts"][val_ids[i]]["diff"])
    eval_idxs = [val_by_diff[int(frac * (len(val_by_diff) - 1))] for frac in np.linspace(0.05, 0.95, 12)]
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    uses_ln_cond = bool(getattr(model.cfg, "use_ln_cond", True))
    diffs, lns, f1s, dens, hbs, gen_lns, gt_lns = [], [], [], [], [], [], []
    for idx in eval_idxs:
        it = val_ds[idx]
        audio = it["audio"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        sub_b = it["sub_beat"].unsqueeze(0).to(device)
        bar_b = it["bar_beat"].unsqueeze(0).to(device)
        lbpm = it["log_bpm"].unsqueeze(0).to(device)
        gt_toks = it["tokens"].numpy().astype(np.uint8)
        bt_s = it["beat_times_s"].numpy()
        slot_ms = beat_times_s_to_slot_times_ms(bt_s)
        gt_objs = decode_tokens_to_hit_objects(gt_toks, slot_ms, cleanup_ln_splits=False)
        toks = model.sample_remdm(
            audio, sub_b, bar_b, lbpm,
            diff=float(it["diff"]), ln_ratio=float(it["ln_ratio"]) if uses_ln_cond else None,
            style_vec=None, year_norm=float(it["year_norm"]), creator_idx=0,
            source_game=source_game, steps=32, cfg_scale=1.5, temperature=0.80, remask_prob=0.08,
        )[0].cpu().numpy().astype(np.uint8)
        gen_objs = decode_tokens_to_hit_objects(toks, slot_ms)
        t0 = float(bt_s[0]) * 1000.0
        sh = [type(h)(start_time=max(0, int(round(h.start_time - t0))), lane=h.lane, end_time=max(0, int(round(h.end_time - t0))) if h.end_time > h.start_time else 0) for h in gen_objs]
        gd = calculate_difficulty(QuaMap(mode="Keys4", hit_objects=sh), rate=1.0)
        gln = sum(1 for h in gen_objs if h.end_time > h.start_time) / max(1, len(gen_objs))
        lf = sum(1 for h in gen_objs if h.lane <= 2) / max(1, len(gen_objs))
        diffs.append(abs(gd - float(it["diff"])))
        lns.append(abs(gln - float(it["ln_ratio"])))
        gen_lns.append(gln)
        gt_lns.append(float(it["ln_ratio"]))
        f1s.append(onset_f1_ms([h.start_time for h in gen_objs], [h.start_time for h in gt_objs], tol_ms=30))
        dens.append(len(gen_objs) / max(1, len(gt_objs)))
        hbs.append(abs(lf - 0.5))
    ln_corr = float(np.corrcoef(gen_lns, gt_lns)[0, 1]) if (np.std(gen_lns) > 1e-6 and np.std(gt_lns) > 1e-6) else 0.0
    return {
        "diff_mae": float(np.mean(diffs)),
        "ln_mae": float(np.mean(lns)),
        "ln_mean": float(np.mean(gen_lns)),
        "ln_corr": ln_corr,
        "onset_f1": float(np.mean(f1s)),
        "dens": float(np.mean(dens)),
        "hb": float(np.mean(hbs)),
    }


def blend_state_dicts(sds: list[dict[str, torch.Tensor]], weights: list[float]) -> dict[str, torch.Tensor]:
    out = {}
    keys = list(sds[0].keys())
    for k in keys:
        dt = sds[0][k].dtype
        acc = torch.zeros_like(sds[0][k], dtype=torch.float32)
        for sd, w in zip(sds, weights):
            if w != 0.0:
                acc.add_(sd[k].float(), alpha=w)
        out[k] = acc.to(dt)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True, help="List of checkpoint paths to evaluate & soup")
    p.add_argument("--save-soup", type=str, default="", help="Optional output path to save the best soup checkpoint")
    p.add_argument("--bench-gen", action="store_true", help="Run 12-song generation benchmark on winner")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob, val_ds, val_loader = build_val_loader()

    loaded = []
    cfg_dict = None
    for cp in args.ckpts:
        c = torch.load(cp, map_location="cpu", weights_only=False)
        sd = c.get("ema_model", c["model"])
        if cfg_dict is None:
            cfg_dict = c["cfg"]
        loaded.append((Path(cp), c, sd))

    model = HourglassQuaverDiT(HourglassDiTConfig(**cfg_dict)).to(device).eval()

    print("=== Individual Checkpoints ===")
    best_t1 = float("inf")
    best_sd = None
    best_desc = ""
    indiv_results = []
    for path, c, sd in loaded:
        model.load_state_dict(sd)
        m = eval_val_metrics(model, val_loader, device)
        label = f"{path.parent.name}/{path.name} (step {c.get('step', '?')})"
        print(f"  {label:46s} | val_loss={m['val_loss']:.4f} | val_t1={m['val_t1']:.4f} | val_ne={m['val_ne']*100:.2f}%")
        indiv_results.append((label, m, sd))
        if m["val_t1"] < best_t1:
            best_t1, best_sd, best_desc = m["val_t1"], sd, label

    # Sort best-first for greedy + pairwise soup search
    indiv_results.sort(key=lambda x: x[1]["val_t1"])
    sds_sorted = [x[2] for x in indiv_results]
    labels_sorted = [x[0] for x in indiv_results]

    if len(sds_sorted) >= 2:
        print("\n=== Model Soup Search (Pairwise & Multi-Weight) ===")
        # Uniform soup of top-k
        for k in range(2, len(sds_sorted) + 1):
            w = [1.0 / k] * k
            sd = blend_state_dicts(sds_sorted[:k], w)
            model.load_state_dict(sd)
            m = eval_val_metrics(model, val_loader, device)
            desc = f"uniform_top{k}({', '.join(l.split('/')[0] for l in labels_sorted[:k])})"
            print(f"  {desc:60s} | val_loss={m['val_loss']:.4f} | val_t1={m['val_t1']:.4f} | val_ne={m['val_ne']*100:.2f}%")
            if m["val_t1"] < best_t1:
                best_t1, best_sd, best_desc = m["val_t1"], sd, desc

        # Greedy coordinate-ascent soup starting from best individual
        cur_w = [1.0] + [0.0] * (len(sds_sorted) - 1)
        cur_sd = sds_sorted[0]
        cur_t1 = indiv_results[0][1]["val_t1"]
        for i in range(1, len(sds_sorted)):
            best_alpha = 0.0
            for alpha in (0.10, 0.20, 0.30, 0.40, 0.50):
                cand_sd = blend_state_dicts([cur_sd, sds_sorted[i]], [1.0 - alpha, alpha])
                model.load_state_dict(cand_sd)
                m = eval_val_metrics(model, val_loader, device)
                if m["val_t1"] < cur_t1 - 1e-5:
                    cur_t1 = m["val_t1"]
                    best_alpha = alpha
            if best_alpha > 0.0:
                cur_sd = blend_state_dicts([cur_sd, sds_sorted[i]], [1.0 - best_alpha, best_alpha])
                cur_w = [w * (1.0 - best_alpha) for w in cur_w]
                cur_w[i] = best_alpha
                model.load_state_dict(cur_sd)
                m = eval_val_metrics(model, val_loader, device)
                desc = "greedy_soup(" + ", ".join(f"{labels_sorted[j].split('/')[0]}:{cur_w[j]:.2f}" for j in range(len(cur_w)) if cur_w[j] > 0.01) + ")"
                print(f"  + {desc:58s} | val_loss={m['val_loss']:.4f} | val_t1={m['val_t1']:.4f} | val_ne={m['val_ne']*100:.2f}%")
                if m["val_t1"] < best_t1:
                    best_t1, best_sd, best_desc = m["val_t1"], cur_sd, desc

    print(f"\n>>> WINNER: {best_desc} | val_t1={best_t1:.4f}")
    model.load_state_dict(best_sd)
    final_m = eval_val_metrics(model, val_loader, device)
    print(f"    Verified: val_loss={final_m['val_loss']:.4f} | val_t1={final_m['val_t1']:.4f} | val_ne={final_m['val_ne']*100:.2f}%")

    if args.bench_gen:
        gm = eval_gen_12(model, blob, val_ds, device, source_game=0)
        print(f"    12-song Quaver gen: diff_mae={gm['diff_mae']:.2f} | ln_mae={gm['ln_mae']*100:.1f}% | f1={gm['onset_f1']*100:.1f}% | dens={gm['dens']:.2f}x | hb={gm['hb']:.4f}")

    if args.save_soup and best_sd is not None:
        out_path = Path(args.save_soup)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": 0,
                "epoch": 0,
                "cfg": cfg_dict,
                "model": best_sd,
                "ema_model": best_sd,
                "best_val_loss": final_m["val_loss"],
                "best_val_t1": final_m["val_t1"],
                "soup_desc": best_desc,
                "val_metrics": final_m,
            },
            out_path,
        )
        print(f"    Saved winning soup checkpoint -> {out_path}")


if __name__ == "__main__":
    main()
