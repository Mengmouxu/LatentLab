"""Best-Paper Controlled Leave-One-Out Anti-Collapse Ablation Study (Official ARC-AGI).

Tests EVERY design pillar of LatentLab MicroJEPA individually under identical data (22k official
ARC-AGI transitions), identical steps (2,400), identical seed (42), and identical 80 unseen
evaluation/ puzzles, reporting BOTH closed-loop task accuracy (with 95% bootstrap CI) AND
representation geometry diagnostics (Effective Rank eRank, Min Channel Std, CF-Sens, 3-Step Drift):
  Group A (GPU 0):
    1. full_jepa           : Full LatentLab MicroJEPA (all 5 pillars ON)
    2. wo_cf_margin        : w/o Counterfactual Action Margin (lambda_cf = 0)
    3. wo_vicreg_sigreg    : w/o VICReg + SIGReg variance/covariance/kurtosis reg (lambda_var = 0)
  Group B (GPU 1):
    4. wo_spatial_convpool : w/o Spatial 2D ConvPool (replaces with Global Mean Pool z.mean(1))
    5. wo_decoupled_idm    : w/o Decoupled GT-IDM (feeds predicted z_hat_{t+1} into IDM -> v0.1 collusion!)
    6. wo_ema_target       : w/o EMA Target Encoder (shared online encoder tau = 0.0)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from scripts.run_tiny_benchmarks import collect_arc_data, to_tensor_img


def bootstrap_ci95(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(arr, size=(n_boot, len(arr)), replace=True), axis=1)
    return float(1.96 * np.std(means))


def effective_rank(z_flat: torch.Tensor) -> float:
    """Roy & Vetterli (2007) Effective Rank = exp(Shannon entropy of normalized singular values)."""
    zc = z_flat.float() - z_flat.float().mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(zc)
    p = (sv / (sv.sum() + 1e-8)).clamp(min=1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def compute_ablated_loss(
    model: MicroJEPAWorldModel,
    variant: str,
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    r0: torch.Tensor,
    v0: torch.Tensor,
    xg: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Identical loss to MicroJEPAWorldModel.compute_loss with surgical leave-one-out switches."""
    z0 = model.encode(x0)
    if variant == "wo_ema_target":
        # Shared online encoder with no EMA stop-grad target!
        z1_t = model.encode(x1)
        z2_t = model.encode(x2)
        zg_t = model.encode(xg)
    else:
        with torch.no_grad():
            z1_t = model.encode_target(x1)
            z2_t = model.encode_target(x2)
            zg_t = model.encode_target(xg)

    z1_p = model.predict_next(z0, a0)
    z2_p = model.predict_next(z1_p, a1)

    # 1. Latent prediction + Delta-Cos
    l_jepa = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.65 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
    d_p = (z1_p - z0).float().flatten(1)
    d_t = (z1_t - z0).float().flatten(1)
    mask_mv = (d_t.norm(dim=-1) > 1e-3).float()
    cos = F.cosine_similarity(d_p, d_t, dim=-1, eps=1e-6)
    l_jepa = l_jepa + 0.35 * ((1.0 - cos) * mask_mv).sum() / mask_mv.sum().clamp(min=1.0)

    # 2. VICReg + SIGReg
    if variant == "wo_vicreg_sigreg":
        l_var = l_jepa.new_tensor(0.0)
    else:
        z_flat = z0.float().reshape(-1, z0.shape[-1])
        std = torch.sqrt(z_flat.var(dim=0, unbiased=False) + 1e-4)
        std_l = F.relu(0.85 - std).mean()
        zc = z_flat - z_flat.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / max(1, z_flat.shape[0] - 1)
        off = cov - torch.diag(torch.diag(cov))
        cov_l = off.pow(2).mean()
        dirs = F.normalize(torch.randn(z_flat.shape[-1], 16, device=z0.device), dim=0)
        proj = zc @ dirs
        m2 = proj.pow(2).mean(dim=0)
        m4 = proj.pow(4).mean(dim=0)
        sig_l = ((m2 - 1.0).pow(2) + 0.25 * (m4 - 3.0).pow(2)).mean() * 0.12
        l_var = std_l + 0.25 * cov_l + sig_l

    # 3. Counterfactual action margin
    if variant == "wo_cf_margin":
        l_cf = l_jepa.new_tensor(0.0)
    else:
        wrong_a = (a0 + torch.randint(1, model.cfg.num_actions, a0.shape, device=a0.device)) % model.cfg.num_actions
        z1_w = model.predict_next(z0, wrong_a)
        err_t = (z1_p.float() - z1_t.float()).abs().mean(dim=(1, 2))
        err_w = (z1_w.float() - z1_t.float()).abs().mean(dim=(1, 2))
        l_cf = F.relu(0.08 + err_t - err_w).mean()

    # 4. IDM: Decoupled GT-IDM vs Coupled predicted z1_p (v0.1 collusion mode!)
    if variant == "wo_decoupled_idm":
        # Collusion bug: feed PREDICTED z1_p (with grad!) into IDM so predictor injects watermarks!
        p0, p1 = model._pool(z0), model._pool(z1_p)
        idm_logits = model.idm(torch.cat([p0, p1, p1 - p0], dim=-1))
    else:
        p0, p1 = model._pool(z0.detach()), model._pool(z1_t.detach())
        idm_logits = model.idm(torch.cat([p0, p1, p1 - p0], dim=-1))
    l_idm = F.cross_entropy(idm_logits.float(), a0)

    # 5. Policy, Value, Reward, Stop-Grad Probe
    pol_logits = model.predict_policy(z0, zg_t)
    l_pol = F.cross_entropy(pol_logits.float(), a0)
    l_rew = F.smooth_l1_loss(model.predict_reward(z0, a0).float(), r0.float())
    l_val = F.smooth_l1_loss(model.predict_value(z0, zg_t).float(), v0.float())
    l_probe = F.l1_loss(model.pixel_probe(z0.detach()).float(), x0.float()) + 0.5 * F.l1_loss(
        model.pixel_probe(z1_p.detach()).float(), x1.float()
    )

    total = l_jepa + 0.5 * l_var + 0.6 * l_cf + 0.5 * l_idm + 0.6 * l_pol + 0.3 * l_rew + 0.5 * l_val + 1.0 * l_probe
    return total, {"jepa": float(l_jepa.item()), "idm": float(l_idm.item()), "cf": float(l_cf.item())}


def run_variant(variant: str, data: Dict[str, torch.Tensor], device: torch.device, steps: int = 2400, seed: int = 42) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = MicroJEPAConfig(num_actions=len(ARC_ACTION_NAMES), latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=True)
    model = MicroJEPAWorldModel(cfg).to(device)

    if variant == "wo_spatial_convpool":
        # Replace Spatial 2D ConvPool with Global Mean Pool z.mean(dim=1) (replicates Pitfall #2!)
        model._pool = lambda z: z.mean(dim=1)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    x_gpu = data["x_u8"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    n = x_gpu.shape[0]

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (128,), device=device)
        x0 = x_gpu[idx, 0].float().div_(255.0)
        x1 = x_gpu[idx, 1].float().div_(255.0)
        x2 = x_gpu[idx, 2].float().div_(255.0)
        xg = xg_gpu[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = compute_ablated_loss(model, variant, x0, x1, x2, a_gpu[idx, 0], a_gpu[idx, 1], r_gpu[idx, 0], v_gpu[idx, 0], xg)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if variant != "wo_ema_target":
            model.update_ema()
    train_s = time.perf_counter() - t0
    model.eval()

    # Evaluate representation geometry & held-out diagnostics on unseen ARC-AGI evaluation/ grids!
    env_eval = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777)
    pol_hits, beam_hits, cell_accs = [], [], []
    z_samples, err1_l, err3_l, cf_ratios, idm_val_hits = [], [], [], [], []

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(80):
            depth = 2 if i < 40 else 3
            env_eval.rng = np.random.default_rng(777 + i * 31)
            g0, g_goal, true_prog = env_eval.reset(depth=depth, grid_idx=i)
            x0 = to_tensor_img(ARCWorldEnv.render_rgb(g0, 64)).unsqueeze(0).to(device)
            xg = to_tensor_img(ARCWorldEnv.render_rgb(g_goal, 64)).unsqueeze(0).to(device)
            z0 = model.encode(x0)
            zg = model.encode(xg) if variant == "wo_ema_target" else model.encode_target(xg)
            z_samples.append(z0.float().mean(dim=1))

            # Geometry: step-1 error, counterfactual sensitivity, val GT-IDM accuracy, & multi-step drift
            cur_g = g0.copy()
            zc = z0
            for si, act_gt in enumerate(true_prog):
                nxt_g = __import__("latentlab.envs.arc_agi", fromlist=["apply_arc_primitive"]).apply_arc_primitive(cur_g, act_gt)
                xn = to_tensor_img(ARCWorldEnv.render_rgb(nxt_g, 64)).unsqueeze(0).to(device)
                zn_gt = model.encode(xn) if variant == "wo_ema_target" else model.encode_target(xn)
                a_t = torch.tensor([act_gt], device=device)
                zn_pr = model.predict_next(zc, a_t)
                e_t = float((zn_pr.float() - zn_gt.float()).abs().mean().item())
                if si == 0:
                    err1_l.append(e_t)
                    aw = torch.tensor([(act_gt + 3) % len(ARC_ACTION_NAMES)], device=device)
                    zn_w = model.predict_next(zc, aw)
                    e_w = float((zn_w.float() - zn_gt.float()).abs().mean().item())
                    cf_ratios.append(e_w / max(1e-5, e_t))
                    # Held-out GT-IDM check on real (z0, zn_gt)
                    p0_i, p1_i = model._pool(z0), model._pool(zn_gt)
                    idm_p = int(model.idm(torch.cat([p0_i, p1_i, p1_i - p0_i], dim=-1))[0].argmax().item())
                    idm_val_hits.append(int(idm_p == act_gt))
                if si == len(true_prog) - 1 and depth == 3:
                    err3_l.append(e_t)
                zc = zn_pr
                cur_g = nxt_g

            # 1-step policy closed-loop
            env_eval.curr = g0.copy()
            s_pol = False
            for _ in range(depth):
                zc_p = model.encode(to_tensor_img(ARCWorldEnv.render_rgb(env_eval.curr, 64)).unsqueeze(0).to(device))
                a_p = int(model.predict_policy(zc_p, zg)[0].argmax().item())
                _, _, s_pol = env_eval.step(a_p)
                if s_pol:
                    break
            pol_hits.append(int(s_pol))

            # 3-step beam search closed-loop (beam=24)
            env_eval.curr = g0.copy()
            s_bm = False
            for si in range(depth):
                zc_b = model.encode(to_tensor_img(ARCWorldEnv.render_rgb(env_eval.curr, 64)).unsqueeze(0).to(device))
                path, _, _ = model.plan_goal_beam(zc_b, zg, depth=depth - si, beam_width=24)
                _, _, s_bm = env_eval.step(path[0])
                if s_bm:
                    break
            beam_hits.append(int(s_bm))
            cell_accs.append(float(np.mean(env_eval.curr == g_goal)))

    Z = torch.cat(z_samples, dim=0)  # (80, 256)
    e_rank = effective_rank(Z)
    min_std = float(Z.std(dim=0).min().item())
    mean_std = float(Z.std(dim=0).mean().item())
    pol_arr = np.array(pol_hits, dtype=np.float64) * 100.0
    bm_arr = np.array(beam_hits, dtype=np.float64) * 100.0

    res = {
        "variant": variant,
        "train_time_s": round(train_s, 1),
        "policy_1step_pct": round(float(pol_arr.mean()), 1),
        "policy_ci95": round(bootstrap_ci95(pol_arr), 1),
        "beam24_exact_pct": round(float(bm_arr.mean()), 1),
        "beam24_ci95": round(bootstrap_ci95(bm_arr), 1),
        "cell_acc_pct": round(100.0 * float(np.mean(cell_accs)), 2),
        "val_gt_idm_acc_pct": round(100.0 * float(np.mean(idm_val_hits)), 1),
        "effective_rank_erank": round(e_rank, 1),
        "min_channel_std": round(min_std, 4),
        "mean_channel_std": round(mean_std, 4),
        "cf_sensitivity_ratio": round(float(np.mean(cf_ratios)), 2),
        "step1_latent_l1": round(float(np.mean(err1_l)), 4),
        "step3_latent_l1": round(float(np.mean(err3_l)), 4),
        "drift_ratio_3_over_1": round(float(np.mean(err3_l)) / max(1e-5, float(np.mean(err1_l))), 2),
    }
    print(f"[Ablation {variant:22s}] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True, choices=["A", "B", "AB"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    device = torch.device("cuda:0")
    out_dir = Path("./outputs/bestpaper_exp")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = collect_arc_data(n_transitions=22000, seed=42)

    if args.group == "A":
        variants = ["full_jepa", "wo_cf_margin", "wo_vicreg_sigreg"]
    elif args.group == "B":
        variants = ["wo_spatial_convpool", "wo_decoupled_idm", "wo_ema_target"]
    else:
        variants = [
            "full_jepa",
            "wo_cf_margin",
            "wo_vicreg_sigreg",
            "wo_spatial_convpool",
            "wo_decoupled_idm",
            "wo_ema_target",
        ]

    results = {}
    for v in variants:
        res = run_variant(v, data, device, steps=args.steps, seed=args.seed)
        res["seed"] = args.seed
        results[v] = res
    out_p = Path(args.out_json) if args.out_json else out_dir / f"ablations_group_{args.group}_seed{args.seed}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
