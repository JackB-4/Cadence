"""Evaluate all v6 Auto-LN checkpoints + search optimal Model Soups + 12-song benchmark vs v5."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(r"C:\Users\Jack\Desktop\Coding Stuff\Quaver Map Gen")
sys.path.insert(0, str(PROJECT_ROOT))

from model.hourglass_dit import HourglassDiTConfig, HourglassQuaverDiT
from scripts.eval_soup import blend_state_dicts, build_val_loader, eval_gen_12, eval_val_metrics
from train import compute_mdlm_loss_and_metrics


@torch.inference_mode()
def eval_val_both_fast(model: HourglassQuaverDiT, val_loader, device: torch.device) -> tuple[float, float, float]:
    m = eval_val_metrics(model, val_loader, device)
    return m["val_loss"], m["val_t1"], m["val_ne"]


@torch.inference_mode()
def eval_v5_realistic_gen_12(blob, val_ds, device: torch.device) -> dict[str, float]:
    """Benchmark legacy v5-champion on the exact same 12 songs in realistic no-style, default-LN (0.15) mode."""
    from tools.qua_export import beat_times_s_to_slot_times_ms, decode_tokens_to_hit_objects
    from tools.quaver_diff import QuaMap, calculate_difficulty
    from train import onset_f1_ms

    ck = torch.load(PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-champion/best_t1.pt", map_location=device, weights_only=False)
    m5 = HourglassQuaverDiT(HourglassDiTConfig(**ck["cfg"])).to(device).eval()
    m5.load_state_dict(ck.get("ema_model", ck["model"]))

    val_ids = blob["val_ids"]
    val_by_diff = sorted(range(len(val_ids)), key=lambda i: blob["charts"][val_ids[i]]["diff"])
    eval_idxs = [val_by_diff[int(frac * (len(val_by_diff) - 1))] for frac in np.linspace(0.05, 0.95, 12)]
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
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
        toks = m5.sample_remdm(
            audio, sub_b, bar_b, lbpm,
            diff=float(it["diff"]), ln_ratio=0.15,
            style_vec=None, year_norm=float(it["year_norm"]), creator_idx=0,
            source_game=0, steps=32, cfg_scale=1.5, temperature=0.80, remask_prob=0.08,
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
    del m5, ck
    torch.cuda.empty_cache()
    return {
        "diff_mae": float(np.mean(diffs)),
        "ln_mae": float(np.mean(lns)),
        "ln_mean": float(np.mean(gen_lns)),
        "ln_corr": ln_corr,
        "onset_f1": float(np.mean(f1s)),
        "dens": float(np.mean(dens)),
        "hb": float(np.mean(hbs)),
    }


CANDIDATES = [
    ("v6-base-val", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v6/best_val.pt"),
    ("v6-base-t1", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v6/best_t1.pt"),
    ("v6-p1-chordent", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v6-p1-chordent/best_t1.pt"),
    ("v6-p2-adamw", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v6-p2-adamw-ent/latest.pt"),
    ("v6-p3-cool-val", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v6-p3-cooldown/best_val.pt"),
    ("v6-p3-cool-t1", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v6-p3-cooldown/best_t1.pt"),
    ("v6-p4-t1dec-t1", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v6-p4-t1-decay/best_t1.pt"),
    ("v6-p4-t1dec-val", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v6-p4-t1-decay/best_val.pt"),
]


def soup_search(names, sds, init_idx, score_fn, model, val_loader, device, label):
    n = len(sds)
    weights = [0.0] * n
    weights[init_idx] = 1.0
    best_sd = sds[init_idx]
    model.load_state_dict(best_sd)
    vl, t1, ne = eval_val_both_fast(model, val_loader, device)
    best_score = score_fn(vl, t1, ne)
    best_m = {"val_loss": vl, "val_t1": t1, "val_ne": ne}
    print(f"\n=== Soup Search [{label}] starting from {names[init_idx]} (vl={vl:.4f}, t1={t1:.4f}, ne={ne*100:.2f}%) ===", flush=True)

    for grid in ([0.10, 0.20, 0.35, 0.50], [0.05, 0.12]):
        for _ in range(2):
            improved = False
            for i in range(n):
                cur_a = 0.0
                for a in grid:
                    cw = [w * (1.0 - a) for w in weights]
                    cw[i] += a
                    sw = sum(cw)
                    cw = [w / sw for w in cw]
                    csd = blend_state_dicts(sds, cw)
                    model.load_state_dict(csd)
                    cvl, ct1, cne = eval_val_both_fast(model, val_loader, device)
                    sc = score_fn(cvl, ct1, cne)
                    if sc < best_score - 2e-5:
                        best_score = sc
                        best_sd = csd
                        best_m = {"val_loss": cvl, "val_t1": ct1, "val_ne": cne}
                        cur_a = a
                if cur_a > 0.0:
                    weights = [w * (1.0 - cur_a) for w in weights]
                    weights[i] += cur_a
                    sw = sum(weights)
                    weights = [w / sw for w in weights]
                    improved = True
                    rec = ", ".join(f"{names[j]}:{weights[j]:.3f}" for j in range(n) if weights[j] > 0.005)
                    print(f"  + [{rec}] -> vl={best_m['val_loss']:.4f} t1={best_m['val_t1']:.4f} ne={best_m['val_ne']*100:.2f}%", flush=True)
            if not improved:
                break
    recipe = {names[j]: round(weights[j], 4) for j in range(n) if weights[j] > 0.005}
    return best_sd, best_m, recipe


def main() -> None:
    device = torch.device("cuda")
    blob, val_ds, val_loader = build_val_loader()

    loaded = []
    cfg_dict = None
    for name, path in CANDIDATES:
        if not path.exists():
            print(f"Skipping missing {path}")
            continue
        c = torch.load(path, map_location="cpu", weights_only=False)
        sd = c.get("ema_model", c["model"])
        if cfg_dict is None:
            cfg_dict = c["cfg"]
        loaded.append((name, path, int(c.get("step", 0)), sd))

    model = HourglassQuaverDiT(HourglassDiTConfig(**cfg_dict)).to(device).eval()

    print("=== All Individual v6 Checkpoints ===")
    indiv = []
    for name, path, step, sd in loaded:
        model.load_state_dict(sd)
        m = eval_val_metrics(model, val_loader, device)
        print(f"  {name:18s} (step {step:5d}) | vl={m['val_loss']:.4f} | t1={m['val_t1']:.4f} | ne={m['val_ne']*100:.2f}%", flush=True)
        indiv.append((name, step, m, sd))

    names = [x[0] for x in indiv]
    sds = [x[3] for x in indiv]

    idx_vl = min(range(len(indiv)), key=lambda i: indiv[i][2]["val_loss"])
    idx_t1 = min(range(len(indiv)), key=lambda i: indiv[i][2]["val_t1"])

    # 1. Pure val_loss soup
    sd_vl, m_vl, rec_vl = soup_search(names, sds, idx_vl, lambda vl, t1, ne: vl, model, val_loader, device, "Best val_loss")
    # 2. Pure val_t1 soup
    sd_t1, m_t1, rec_t1 = soup_search(names, sds, idx_t1, lambda vl, t1, ne: t1, model, val_loader, device, "Best val_t1")
    # 3. Balanced soup (val_loss + 0.18 * val_t1)
    sd_bal, m_bal, rec_bal = soup_search(names, sds, idx_vl, lambda vl, t1, ne: vl + 0.18 * t1, model, val_loader, device, "Balanced Champion")

    # 12-song generation benchmark across top contenders + legacy v5-champion realistic mode
    print("\n=== 12-Song Unseen Quaver Generation Benchmark (Auto-LN / No User LN Input) ===", flush=True)
    v5_g = eval_v5_realistic_gen_12(blob, val_ds, device)
    print(
        f"  {'v5-champ (ln=15%)':20s} | vl=0.1422 t1=1.2706 ne=77.70% | "
        f"diff={v5_g['diff_mae']:.2f} f1={v5_g['onset_f1']*100:.1f}% dens={v5_g['dens']:.2f}x "
        f"hb={v5_g['hb']:.4f} ln_m={v5_g['ln_mean']*100:.1f}% ln_mae={v5_g['ln_mae']*100:.1f}% r={v5_g['ln_corr']:+.3f}",
        flush=True,
    )

    bench_items = [
        ("v6-p3-cool-val", indiv[idx_vl][2], sds[idx_vl], {"single": names[idx_vl]}),
        ("v6-p4-t1dec-t1", indiv[idx_t1][2], sds[idx_t1], {"single": names[idx_t1]}),
        ("soup-best-val", m_vl, sd_vl, rec_vl),
        ("soup-best-t1", m_t1, sd_t1, rec_t1),
        ("soup-balanced", m_bal, sd_bal, rec_bal),
    ]

    results = {"v5_realistic_gen12": v5_g, "individuals": [], "soups": []}
    for name, step, m, _ in indiv:
        results["individuals"].append({"name": name, "step": step, **m})

    saved_candidates = {}
    for label, m, sd, recipe in bench_items:
        model.load_state_dict(sd)
        g = eval_gen_12(model, blob, val_ds, device, source_game=0)
        print(
            f"  {label:20s} | vl={m['val_loss']:.4f} t1={m['val_t1']:.4f} ne={m['val_ne']*100:.2f}% | "
            f"diff={g['diff_mae']:.2f} f1={g['onset_f1']*100:.1f}% dens={g['dens']:.2f}x "
            f"hb={g['hb']:.4f} ln_m={g['ln_mean']*100:.1f}% ln_mae={g['ln_mae']*100:.1f}% r={g['ln_corr']:+.3f}",
            flush=True,
        )
        results["soups"].append({"label": label, "recipe": recipe, **m, "gen12": g})
        saved_candidates[label] = (sd, m, g, recipe)

    # Save BOTH our Balanced Grand Champion AND Best-val_loss AND Best-val_t1 slim EMA checkpoints
    for out_dir_name, key in [
        ("hourglass-dit-50m-v6-champion", "soup-balanced"),
        ("hourglass-dit-50m-v6-best-val", "soup-best-val"),
        ("hourglass-dit-50m-v6-best-t1", "soup-best-t1"),
    ]:
        sd, m, g, recipe = saved_candidates[key]
        out_dir = PROJECT_ROOT / "checkpoints" / out_dir_name
        out_dir.mkdir(parents=True, exist_ok=True)
        # Share model/ema_model dict cleanly (slim ~202 MB, no optimizer states)
        payload = {
            "step": 29200,
            "epoch": 30,
            "cfg": cfg_dict,
            "model": sd,
            "ema_model": sd,
            "best_val_loss": m["val_loss"],
            "best_val_t1": m["val_t1"],
            "val_metrics": {**m, "gen12": g, "soup_recipe": recipe},
        }
        torch.save(payload, out_dir / "best_t1.pt")
        print(f"Saved slim checkpoint -> {out_dir / 'best_t1.pt'} (recipe={recipe})", flush=True)

    out_json = PROJECT_ROOT / "checkpoints" / "v6_benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote full benchmark JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
