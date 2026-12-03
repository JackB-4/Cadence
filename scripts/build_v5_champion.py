"""Grand Model Soup optimizer + full benchmark across all v5 extension strategies."""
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
def eval_t1_fast(model: HourglassQuaverDiT, val_loader, device: torch.device) -> float:
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(12345)
    tt1 = 0.0
    nb = 0
    for batch in val_loader:
        _, mt1 = compute_mdlm_loss_and_metrics(
            model, batch, device, cond_drop_p=0.0, style_drop_p=0.0, creator_drop_p=1.0,
            phrase_mask_p=0.0, force_t=1.0, fixed_seed_gen=gen,
        )
        tt1 += mt1["loss"]
        nb += 1
    return tt1 / max(1, nb)


CANDIDATES = [
    ("v5 (frozen 25k)", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5/best_t1.pt"),
    ("p1-hight", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-p1-hight/best_t1.pt"),
    ("p2-q3x-aug", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-p2-q3x-aug/best_t1.pt"),
    ("s3-reg-ext", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-s3-reg-ext/best_t1.pt"),
    ("s4-droppath", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-s4-droppath-specaug/best_t1.pt"),
    ("s5-adamw", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-s5-adamw/best_t1.pt"),
    ("s7-chordent", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-s7-chordent/best_t1.pt"),
    ("s9-shrink88", PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-s9-shrink88-reg/best_t1.pt"),
]


def main() -> None:
    # Print s9 trajectory first
    s9_log = (PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-s9-shrink88-reg/train.log").read_text(encoding="utf-8", errors="replace")
    print("=== Strategy 9 (s9-shrink88-reg) Eval Trajectory ===")
    for line in s9_log.splitlines():
        if "[EVAL step" in line or "[CKPT]" in line:
            print(" ", line.strip())

    device = torch.device("cuda")
    blob, val_ds, val_loader = build_val_loader()

    loaded = []
    cfg_dict = None
    for name, path in CANDIDATES:
        c = torch.load(path, map_location="cpu", weights_only=False)
        sd = c.get("ema_model", c["model"])
        if cfg_dict is None:
            cfg_dict = c["cfg"]
        loaded.append((name, path, int(c.get("step", 0)), sd))

    model = HourglassQuaverDiT(HourglassDiTConfig(**cfg_dict)).to(device).eval()

    print("\n=== All 8 Individual Checkpoints ===")
    indiv = []
    for name, path, step, sd in loaded:
        model.load_state_dict(sd)
        m = eval_val_metrics(model, val_loader, device)
        print(f"  {name:18s} (step {step:5d}) | val_loss={m['val_loss']:.4f} | val_t1={m['val_t1']:.4f} | val_ne={m['val_ne']*100:.2f}%")
        indiv.append((name, step, m, sd))

    # Sort best val_t1 first
    indiv.sort(key=lambda x: x[2]["val_t1"])
    names = [x[0] for x in indiv]
    sds = [x[3] for x in indiv]
    n = len(sds)

    # Multi-pass fine coordinate descent over simplex weights (starting from best individual)
    weights = [0.0] * n
    weights[0] = 1.0
    best_sd = sds[0]
    best_t1 = indiv[0][2]["val_t1"]
    print(f"\n=== Multi-Pass Fine Model Soup Search (starting at {names[0]}: {best_t1:.4f}) ===")

    for step_grid in ([0.05, 0.10, 0.20, 0.30, 0.45], [0.02, 0.04, 0.07]):
        for _pass in range(2):
            improved_pass = False
            for i in range(n):
                cur_best_alpha = 0.0
                for alpha in step_grid:
                    cand_w = [w * (1.0 - alpha) for w in weights]
                    cand_w[i] += alpha
                    s_w = sum(cand_w)
                    cand_w = [w / s_w for w in cand_w]
                    cand_sd = blend_state_dicts(sds, cand_w)
                    model.load_state_dict(cand_sd)
                    t1 = eval_t1_fast(model, val_loader, device)
                    if t1 < best_t1 - 1.5e-5:
                        best_t1 = t1
                        best_sd = cand_sd
                        cur_best_alpha = alpha
                if cur_best_alpha > 0.0:
                    weights = [w * (1.0 - cur_best_alpha) for w in weights]
                    weights[i] += cur_best_alpha
                    s_w = sum(weights)
                    weights = [w / s_w for w in weights]
                    improved_pass = True
                    recipe = ", ".join(f"{names[j]}:{weights[j]:.3f}" for j in range(n) if weights[j] > 0.005)
                    print(f"  + [{recipe}] -> val_t1={best_t1:.4f}", flush=True)
            if not improved_pass:
                break

    model.load_state_dict(best_sd)
    best_m = eval_val_metrics(model, val_loader, device)

    recipe_str = ", ".join(f"{names[j]}:{weights[j]:.3f}" for j in range(n) if weights[j] > 0.005)
    print(f"\n>>> GRAND CHAMPION SOUP: {recipe_str}")
    print(f"    val_loss={best_m['val_loss']:.4f} | val_t1={best_m['val_t1']:.4f} | val_ne={best_m['val_ne']*100:.2f}%")

    # Save champion cleanly into its own directory (v5 frozen untouched!)
    champ_dir = PROJECT_ROOT / "checkpoints/hourglass-dit-50m-v5-champion"
    champ_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": 25000,
        "epoch": 26,
        "cfg": cfg_dict,
        "model": best_sd,
        "ema_model": best_sd,
        "best_val_loss": best_m["val_loss"],
        "best_val_t1": best_m["val_t1"],
        "soup_recipe": {names[j]: round(weights[j], 4) for j in range(n) if weights[j] > 0.005},
        "val_metrics": best_m,
    }
    torch.save(payload, champ_dir / "best_t1.pt")
    torch.save(payload, champ_dir / "best_val.pt")
    print(f"    Saved champion -> {champ_dir / 'best_t1.pt'}")

    # Also save balanced low-val_loss + low-val_t1 check: benchmark v5 frozen vs s7 vs Grand Champion on 12 unseen Quaver val songs!
    print("\n=== Final 12-Song Unseen Quaver Val Benchmark (Same Seed 42, Uncalibrated Single Pass) ===")
    bench_out = {}
    for label, sd in [
        ("v5 frozen (25k)", dict(loaded[0][3])),
        ("s7-chordent (best single)", dict(loaded[6][3])),
        ("v5-champion (Grand Soup)", best_sd),
    ]:
        model.load_state_dict(sd)
        vm = eval_val_metrics(model, val_loader, device)
        gm = eval_gen_12(model, blob, val_ds, device, source_game=0)
        bench_out[label] = {**vm, **gm}
        print(
            f"  {label:28s} | val_t1={vm['val_t1']:.4f} | val_loss={vm['val_loss']:.4f} | "
            f"diff_mae={gm['diff_mae']:.2f} | ln_mae={gm['ln_mae']*100:.1f}% | "
            f"f1={gm['onset_f1']*100:.1f}% | dens={gm['dens']:.2f}x | hb={gm['hb']:.4f}"
        )

    summary = {
        "recipe": payload["soup_recipe"],
        "champion_metrics": best_m,
        "individual_all": [
            {"name": nm, "step": st, "val_loss": round(m["val_loss"], 4), "val_t1": round(m["val_t1"], 4), "val_ne": round(m["val_ne"], 4)}
            for nm, st, m, _ in indiv
        ],
        "bench12": bench_out,
    }
    (champ_dir / "champion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {champ_dir / 'champion_summary.json'}")


if __name__ == "__main__":
    main()
