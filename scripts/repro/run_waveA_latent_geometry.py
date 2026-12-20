"""Wave A Latent-Space Geometry & Optimization Transfer Experiments (4x NVIDIA H200).

Modes:
  --mode s00_s2_2048    (GPU 0): Transfer S-00 LR/warmup/WD/EMA/BS configs to dense stochastic 2048
                                 + linear readability probes on frozen z_t (empty count, max tile log2).
  --mode s00_s2_games   (GPU 1): Transfer S-00 LR/warmup/WD configs to sparse Breakout & Snake (JEPA-V)
                                 + linear readability probes on frozen z_t.
  --mode s08_reg        (GPU 2): Controlled 6-regularizer x 3-regime showdown:
                                 LeWM 2-term SIGReg (no EMA, Mar 2026) vs SIGReg+EMA vs VICReg-only
                                 vs LatentLab (VICReg+EMA+CF) vs Unregularized, across:
                                 (a) Goal-Conditioned ARC-Ops, (b) ARC-Ops + Static BG Noise (sigma=0.35),
                                 (c) Sparse Breakout (JEPA-V). Measures eRank, min_std, SV-entropy isotropy,
                                 kurtosis excess, GT-IDM, CF-Sens, drift, and closed-loop task score.
  --mode s02_phase_map  (GPU 3): 4x4 Anti-Collapse Phase-Transition Heatmap on ARC-Ops:
                                 lambda_vicreg in {0.0, 0.05, 0.25, 1.0} x ema_decay in {0.0, 0.90, 0.985, 0.996}.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from latentlab.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv, apply_arc_primitive
from latentlab.envs.breakout import BreakoutWorldEnv
from latentlab.envs.game2048 import Game2048Env
from latentlab.envs.snake import SnakeWorldEnv
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from scripts.repro.run_bestpaper_ablations import bootstrap_ci95
from scripts.repro.run_tiny_benchmarks import collect_2048_data, collect_arc_data, to_tensor_img
from scripts.repro.run_v03_innovations import collect_game_transitions


# ---------------------------------------------------------------------------
# Exact Cramér-Wold Epps-Pulley SIGReg (Balestriero & LeCun 2025 / LeWM 2026)
# ---------------------------------------------------------------------------
def sigreg_epps_pulley(
    z: torch.Tensor,
    num_slices: int = 256,
    t_max: float = 3.0,
    n_knots: int = 17,
) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization via univariate Epps-Pulley CF test.

    Projects (N, D) embeddings onto random unit directions and compares empirical
    characteristic function E[exp(i t h)] against N(0,1) target exp(-t^2 / 2).
    """
    zf = z.float().reshape(-1, z.shape[-1])
    if zf.shape[0] < 8:
        return zf.new_tensor(0.0)
    # Random unit slice matrix A: (D, M)
    a = torch.randn(zf.shape[-1], num_slices, device=zf.device, dtype=torch.float32)
    a = a / (a.norm(dim=0, keepdim=True) + 1e-8)
    proj = zf @ a  # (N, M)

    t = torch.linspace(0.0, t_max, n_knots, device=zf.device, dtype=torch.float32)  # (K,)
    # Trapezoidal integration weights
    w = torch.ones(n_knots, device=zf.device, dtype=torch.float32)
    w[0] = 0.5
    w[-1] = 0.5
    dt = t_max / float(max(1, n_knots - 1))
    phi = torch.exp(-0.5 * t * t)  # (K,) standard normal CF

    # Compute empirical CF across slices: (N, M, K) -> reduce N
    # Memory-safe chunked matmul
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (N, M, K)
    ecf_re = torch.cos(ang).mean(dim=0)  # (M, K)
    ecf_im = torch.sin(ang).mean(dim=0)  # (M, K)
    err = ((ecf_re - phi.view(1, -1)) ** 2 + ecf_im ** 2) * phi.view(1, -1)
    stat = (err * w.view(1, -1)).sum(dim=-1) * dt * float(zf.shape[0])
    return stat.mean() * 0.05  # Scaled cleanly for gradient balance alongside smooth_l1


def latent_geometry_metrics(z_tokens: torch.Tensor) -> Dict[str, float]:
    """Rich geometric diagnostics of a latent manifold z_tokens: (N, S, D)."""
    zf = z_tokens.float().mean(dim=1)  # (N, D)
    zc = zf - zf.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(zc)
    p = (sv / (sv.sum() + 1e-8)).clamp(min=1e-12)
    ent = float(-(p * p.log()).sum().item())
    erank = float(math.exp(ent))
    isotropy = float(ent / max(1e-6, math.log(float(len(sv)))))

    std_c = zf.std(dim=0)
    min_std = float(std_c.min().item())
    mean_std = float(std_c.mean().item())
    # Excess kurtosis across channels (0.0 for ideal Gaussian)
    zn = zc / (std_c.unsqueeze(0) + 1e-6)
    kurt_excess = float((zn.pow(4).mean(dim=0) - 3.0).abs().mean().item())
    # Off-diagonal normalized covariance magnitude
    cov = (zn.T @ zn) / max(1, zn.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    off_cov = float(off.abs().mean().item())
    return {
        "erank": round(erank, 2),
        "isotropy": round(isotropy, 4),
        "min_std": round(min_std, 4),
        "mean_std": round(mean_std, 4),
        "kurtosis_excess_abs": round(kurt_excess, 3),
        "off_diag_cov_abs": round(off_cov, 4),
    }


def ridge_probe_r2(z_train: torch.Tensor, y_train: torch.Tensor, z_val: torch.Tensor, y_val: torch.Tensor) -> float:
    """Closed-form Ridge linear probe R^2 testing exact state readability inside frozen z_t."""
    with torch.amp.autocast("cuda", enabled=False):
        Xtr = z_train.detach().float()
        Xva = z_val.detach().float()
        ytr = y_train.detach().float()
        yva = y_val.detach().float()
        mu_x = Xtr.mean(dim=0, keepdim=True)
        sd_x = Xtr.std(dim=0, keepdim=True).clamp(min=1e-4)
        Xtr = (Xtr - mu_x) / sd_x
        Xva = (Xva - mu_x) / sd_x
        ones_tr = torch.ones(Xtr.shape[0], 1, device=Xtr.device, dtype=torch.float32)
        ones_va = torch.ones(Xva.shape[0], 1, device=Xva.device, dtype=torch.float32)
        A = torch.cat([Xtr, ones_tr], dim=1)
        Av = torch.cat([Xva, ones_va], dim=1)
        lam = 10.0 * torch.eye(A.shape[1], device=A.device, dtype=torch.float32)
        lam[-1, -1] = 0.0
        w = torch.linalg.solve(A.T @ A + lam, A.T @ ytr)
        pred = Av @ w
        ss_res = ((yva - pred) ** 2).sum().item()
        ss_tot = ((yva - yva.mean()) ** 2).sum().clamp(min=1e-8).item()
    return round(float(1.0 - ss_res / ss_tot), 4)


def make_scheduler(opt: torch.optim.Optimizer, steps: int, warmup_ratio: float) -> torch.optim.lr_scheduler.LambdaLR:
    wu = int(round(steps * warmup_ratio))

    def _fn(s: int) -> float:
        if wu > 0 and s < wu:
            return float(s + 1) / float(max(1, wu))
        prog = float(s - wu) / float(max(1, steps - wu))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_fn)


# ---------------------------------------------------------------------------
# Generic Regularizer-Controlled Loss for S-08 & S-02
# ---------------------------------------------------------------------------
def compute_controlled_loss(
    model: MicroJEPAWorldModel,
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    r0: torch.Tensor,
    v0: torch.Tensor,
    xg: torch.Tensor | None,
    use_ema: bool,
    reg_type: str,
    reg_weight: float,
    cf_weight: float,
    task_grounded: bool,
    is_expert: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    z0 = model.encode(x0)
    if use_ema:
        with torch.no_grad():
            z1_t = model.encode_target(x1)
            z2_t = model.encode_target(x2)
            zg_t = model.encode_target(xg) if xg is not None else None
    else:
        # No EMA teacher / stop-grad asymmetry (LeWM style when paired with SIGReg!)
        z1_t = model.encode(x1)
        z2_t = model.encode(x2)
        zg_t = model.encode(xg) if xg is not None else None

    z1_p = model.predict_next(z0, a0)
    z2_p = model.predict_next(z1_p, a1)

    l_jepa = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.65 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
    d_p = (z1_p - z0).float().flatten(1)
    d_t = (z1_t - z0).float().flatten(1)
    mask_mv = (d_t.norm(dim=-1) > 1e-3).float()
    if cf_weight > 0.0:
        cos = F.cosine_similarity(d_p, d_t, dim=-1, eps=1e-6)
        l_jepa = l_jepa + 0.35 * ((1.0 - cos) * mask_mv).sum() / mask_mv.sum().clamp(min=1.0)

    # Regularizer family
    if reg_type == "none" or reg_weight <= 0.0:
        l_reg = l_jepa.new_tensor(0.0)
    elif reg_type == "sigreg":
        l_reg = sigreg_epps_pulley(z0)
    elif reg_type == "vicreg":
        zf = z0.float().reshape(-1, z0.shape[-1])
        zc = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        l_std = F.relu(1.0 - std).mean()
        cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
        off = cov - torch.diag(torch.diag(cov))
        l_cov = (off.pow(2).sum() / zf.shape[-1]) * 0.04
        # Mild isotropic projection matching LatentLab v0.2
        l_reg = l_std + l_cov
    else:
        raise ValueError(f"Unknown reg_type={reg_type}")

    # Counterfactual action margin
    if cf_weight > 0.0:
        a_alt = (a0 + torch.randint(1, model.cfg.num_actions, a0.shape, device=a0.device)) % model.cfg.num_actions
        z1_alt = model.predict_next(z0, a_alt)
        sep = (z1_alt.float() - z1_p.float()).abs().mean(dim=(1, 2))
        l_cf = (F.relu(0.18 - sep) * mask_mv).mean()
    else:
        l_cf = l_jepa.new_tensor(0.0)

    # Task heads (strictly detached unless task_grounded=True JEPA-V)
    z0_h = z0 if task_grounded else z0.detach()
    z1_h = z1_t if (task_grounded and not use_ema) else z1_t.detach()
    if task_grounded:
        z1_h = model.encode(x1)
    p0 = model._pool(z0_h)
    p1 = model._pool(z1_h)
    l_idm = F.cross_entropy(model.idm(torch.cat([p0, p1, p1 - p0], dim=-1)), a0)

    if model.cfg.goal_conditioned and zg_t is not None:
        pg = model._pool(zg_t.detach() if not task_grounded else zg_t)
        pol_logits = model.policy_head(torch.cat([p0, pg, pg - p0], dim=-1))
        val_pred = model.value_head(torch.cat([p0, pg, pg - p0], dim=-1)).squeeze(-1)
    else:
        pol_logits = model.policy_head(p0)
        val_pred = model.value_head(p0).squeeze(-1)

    if is_expert is not None and is_expert.any():
        l_pol = F.cross_entropy(pol_logits[is_expert], a0[is_expert])
    else:
        l_pol = F.cross_entropy(pol_logits, a0)

    def _symlog(y: torch.Tensor) -> torch.Tensor:
        return torch.sign(y) * torch.log1p(y.abs())

    l_val = F.smooth_l1_loss(val_pred.float(), _symlog(v0.float()))
    rew_pred = model.reward_head(torch.cat([p0, model.action_emb(a0)], dim=-1)).squeeze(-1)
    l_rew = F.smooth_l1_loss(rew_pred.float(), _symlog(r0.float()))

    loss = l_jepa + reg_weight * l_reg + cf_weight * l_cf + 0.50 * l_idm + 0.35 * l_pol + 0.35 * l_val + 0.25 * l_rew
    return loss, {
        "jepa": float(l_jepa.item()),
        "reg": float(l_reg.item()),
        "cf": float(l_cf.item()),
        "idm": float(l_idm.item()),
        "pol": float(l_pol.item()),
    }


# ---------------------------------------------------------------------------
# MODE 1 (GPU 0): S-00-s2 Transfer to Dense Stochastic 2048 + Readability Probe
# ---------------------------------------------------------------------------
def run_s00_s2_2048(device: torch.device, out_path: Path) -> None:
    print("[S-00-s2 2048] Collecting 28k transitions...", flush=True)
    data = collect_2048_data(n_transitions=28000, seed=42)
    x_gpu = data["x_u8"].to(device)
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    n = x_gpu.shape[0]

    # Pre-collect 500 unseen board states for linear readability probing (empty_count, max_tile_log2)
    rng_p = np.random.default_rng(9991)
    probe_imgs, probe_empty, probe_maxlog = [], [], []
    for i in range(500):
        env_p = Game2048Env(seed=40000 + i)
        for _ in range(int(rng_p.integers(2, 95))):
            leg = env_p.legal_actions()
            if not leg:
                break
            _, _, done, _ = env_p.step(int(rng_p.choice(leg)))
            if done:
                break
        probe_imgs.append(Game2048Env.render_rgb(env_p.board, 64))
        probe_empty.append(float((env_p.board == 0).sum()))
        probe_maxlog.append(float(np.log2(max(2, env_p.board.max()))))
    xp_t = torch.from_numpy(np.stack(probe_imgs)).permute(0, 3, 1, 2).float().to(device) / 255.0
    ye_t = torch.tensor(probe_empty, device=device)
    ym_t = torch.tensor(probe_maxlog, device=device)

    configs = [
        {"tag": "old_lr4e4_wu0", "lr": 4e-4, "wu": 0.0, "wd": 1e-2, "bs": 128, "ema": 0.992, "betas": (0.9, 0.999)},
        {"tag": "lr4e4_wu05_b95", "lr": 4e-4, "wu": 0.05, "wd": 1e-2, "bs": 128, "ema": 0.992, "betas": (0.9, 0.95)},
        {"tag": "lr8e4_wu10_b95", "lr": 8e-4, "wu": 0.10, "wd": 1e-2, "bs": 128, "ema": 0.992, "betas": (0.9, 0.95)},
        {"tag": "lr8e4_wu10_wd5e2", "lr": 8e-4, "wu": 0.10, "wd": 5e-2, "bs": 128, "ema": 0.992, "betas": (0.9, 0.95)},
        {"tag": "lr8e4_wu10_bs64", "lr": 8e-4, "wu": 0.10, "wd": 1e-2, "bs": 64, "ema": 0.992, "betas": (0.9, 0.95)},
    ]
    steps = 3200
    results = []
    for ci, c in enumerate(configs, start=1):
        torch.manual_seed(42)
        np.random.seed(42)
        cfg = MicroJEPAConfig(num_actions=4, latent_dim=256, n_layers=6, n_heads=8, ema_decay=c["ema"], goal_conditioned=False)
        model = MicroJEPAWorldModel(cfg).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"], betas=c["betas"])
        sched = make_scheduler(opt, steps, c["wu"])
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = torch.randint(0, n, (c["bs"],), device=device)
            xb = x_gpu[idx].float().div_(255.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model.compute_loss(xb, a_gpu[idx], r_gpu[idx], v_gpu[idx])
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema()
        train_s = time.perf_counter() - t0

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zp = model.encode(xp_t)
            geom = latent_geometry_metrics(zp)
            zf = zp.float().mean(dim=1)
            r2_empty = ridge_probe_r2(zf[:350], ye_t[:350], zf[350:], ye_t[350:])
            r2_maxlog = ridge_probe_r2(zf[:350], ym_t[:350], zf[350:], ym_t[350:])

        depth_scores = {}
        for d in [1, 2, 3]:
            scores, max_tiles, lats = [], [], []
            for g in range(15):
                env = Game2048Env(seed=10000 + g)
                for _ in range(600):
                    legal = env.legal_actions()
                    if not legal:
                        break
                    x_c = to_tensor_img(Game2048Env.render_rgb(env.board, 64)).unsqueeze(0).to(device)
                    tp0 = time.perf_counter()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z0 = model.encode(x_c)
                        if d == 1:
                            q = model.predict_policy(z0)[0]
                            act = max(legal, key=lambda a: float(q[a].item()))
                        else:
                            act, q, _ = model.plan_value_expectimax(z0, depth=d)
                            if act not in legal:
                                act = max(legal, key=lambda a: float(q[a].item()))
                    torch.cuda.synchronize()
                    lats.append((time.perf_counter() - tp0) * 1000.0)
                    _, _, done, _ = env.step(act)
                    if done:
                        break
                scores.append(env.score)
                max_tiles.append(int(env.board.max()))
            arr = np.array(scores, dtype=np.float64)
            depth_scores[f"d{d}"] = {
                "avg_score": round(float(arr.mean()), 1),
                "ci95": round(bootstrap_ci95(arr), 1),
                "peak_score": int(arr.max()),
                "pct_512": round(100.0 * float(np.mean(np.array(max_tiles) >= 512)), 1),
                "ms_per_step": round(float(np.mean(lats)), 2),
            }

        rec = {**c, "betas": list(c["betas"]), "train_time_s": round(train_s, 1), "geom": geom, "probe_r2_empty": r2_empty, "probe_r2_maxlog": r2_maxlog, **depth_scores}
        results.append(rec)
        print(f"[S-00-s2 2048 {ci}/{len(configs)} {c['tag']}] {json.dumps(rec)}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": "S-00-s2_2048", "results": results}, indent=2))


# ---------------------------------------------------------------------------
# MODE 2 (GPU 1): S-00-s2 Transfer to Sparse Games (Breakout & Snake, JEPA-V)
# ---------------------------------------------------------------------------
def run_s00_s2_games(device: torch.device, out_path: Path) -> None:
    configs = [
        {"tag": "old_lr4e4_wu0", "lr": 4e-4, "wu": 0.0, "wd": 1e-2, "betas": (0.9, 0.999)},
        {"tag": "lr8e4_wu10_b95", "lr": 8e-4, "wu": 0.10, "wd": 1e-2, "betas": (0.9, 0.95)},
        {"tag": "lr8e4_wu10_wd5e2", "lr": 8e-4, "wu": 0.10, "wd": 5e-2, "betas": (0.9, 0.95)},
    ]
    all_out: Dict[str, List[Dict]] = {}
    for game in ["breakout", "snake"]:
        print(f"[S-00-s2 {game.upper()}] Collecting 24k transitions...", flush=True)
        data = collect_game_transitions(game, n_transitions=24000, seed=42)
        x_gpu = data["x_u8"].to(device)
        a_gpu = data["a"].to(device)
        r_gpu = data["r"].to(device)
        v_gpu = data["v"].to(device)
        exp_gpu = data["exp"].to(device)
        n = x_gpu.shape[0]
        n_act = 3 if game == "breakout" else 4
        steps = 2600
        g_res = []
        for c in configs:
            torch.manual_seed(42)
            np.random.seed(42)
            cfg = MicroJEPAConfig(num_actions=n_act, latent_dim=256, n_layers=6, n_heads=8, ema_decay=0.992, goal_conditioned=False, task_grounded=True)
            model = MicroJEPAWorldModel(cfg).to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"], betas=c["betas"])
            sched = make_scheduler(opt, steps, c["wu"])
            t0 = time.perf_counter()
            for _ in range(steps):
                idx = torch.randint(0, n, (128,), device=device)
                xb = x_gpu[idx].float().div_(255.0)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = model.compute_loss(xb, a_gpu[idx], r_gpu[idx], v_gpu[idx], is_expert=exp_gpu[idx])
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                model.update_ema()
            train_s = time.perf_counter() - t0
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                geom = latent_geometry_metrics(model.encode(x_gpu[:300, 0].float().div_(255.0)))

            # Closed-loop 40 unseen episodes
            scores_p1, scores_ex, prim_ex = [], [], []
            for mode in ["pol1", "expectimax"]:
                sc_l, pr_l = [], []
                for ep in range(40):
                    env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37) if game == "breakout" else SnakeWorldEnv(grid_size=10, max_steps=160, obs_size=64, seed=7000 + ep * 37)
                    env.reset(seed=7000 + ep * 37)
                    ep_score = 0.0
                    for _ in range(env.max_steps):
                        xc = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            z0 = model.encode(xc)
                            if mode == "pol1":
                                act = int(model.predict_policy(z0)[0].argmax().item())
                            else:
                                act, _, _ = model.plan_value_expectimax(z0, depth=2, noop_cos=1.01)
                        res = env.step(act)
                        ep_score += float(res.reward)
                        if res.done:
                            break
                    sc_l.append(ep_score)
                    prim_val = env.bricks_broken if game == "breakout" else env.apples_eaten
                    pr_l.append(prim_val)
                if mode == "pol1":
                    scores_p1 = sc_l
                else:
                    scores_ex = sc_l
                    prim_ex = pr_l
            arr_p1 = np.array(scores_p1, dtype=np.float64)
            arr_ex = np.array(scores_ex, dtype=np.float64)
            rec = {
                **c, "betas": list(c["betas"]), "train_time_s": round(train_s, 1), "geom": geom,
                "pol1_score": round(float(arr_p1.mean()), 2), "pol1_ci95": round(bootstrap_ci95(arr_p1), 2),
                "expectimax_score": round(float(arr_ex.mean()), 2), "expectimax_ci95": round(bootstrap_ci95(arr_ex), 2),
                "mean_primary": round(float(np.mean(prim_ex)), 2), "peak_primary": int(np.max(prim_ex)),
            }
            g_res.append(rec)
            print(f"[S-00-s2 {game.upper()} {c['tag']}] {json.dumps(rec)}", flush=True)
        all_out[game] = g_res
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": "S-00-s2_games", "results": all_out}, indent=2))


# ---------------------------------------------------------------------------
# Eval helper for ARC-Ops (clean or noisy background)
# ---------------------------------------------------------------------------
def eval_arc_controlled(
    model: MicroJEPAWorldModel,
    device: torch.device,
    use_ema: bool,
    bg_noise_sigma: float = 0.0,
    n_puzzles: int = 80,
) -> Dict:
    eval_env = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777)
    pol_hits, beam_hits, cell_accs = [], [], []
    z_samples, err1_l, err3_l, cf_ratios, idm_val_hits = [], [], [], [], []
    noise_rng = np.random.default_rng(2026)

    def _obs(g: np.ndarray) -> torch.Tensor:
        img = ARCWorldEnv.render_rgb(g, 64).astype(np.float32) / 255.0
        if bg_noise_sigma > 0.0:
            # Add static noise ONLY on background (dark color) cells to test entropy filtering
            bg_mask = (img.mean(axis=-1, keepdims=True) < 0.14).astype(np.float32)
            noise = noise_rng.normal(0.0, bg_noise_sigma, size=img.shape).astype(np.float32)
            img = np.clip(img + noise * bg_mask, 0.0, 1.0)
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(n_puzzles):
            depth = 2 if i < n_puzzles // 2 else 3
            eval_env.rng = np.random.default_rng(777 + i * 31)
            g0, g_goal, true_prog = eval_env.reset(depth=depth, grid_idx=i)
            z0 = model.encode(_obs(g0))
            zg = model.encode_target(_obs(g_goal)) if use_ema else model.encode(_obs(g_goal))
            z_samples.append(z0)

            cur_g = g0.copy()
            zc = z0
            for si, act_gt in enumerate(true_prog):
                nxt_g = apply_arc_primitive(cur_g, act_gt)
                xn = _obs(nxt_g)
                zn_gt = model.encode_target(xn) if use_ema else model.encode(xn)
                a_t = torch.tensor([act_gt], device=device)
                zn_pr = model.predict_next(zc, a_t)
                e_t = float((zn_pr.float() - zn_gt.float()).abs().mean().item())
                if si == 0:
                    err1_l.append(e_t)
                    aw = torch.tensor([(act_gt + 3) % len(ARC_ACTION_NAMES)], device=device)
                    zn_w = model.predict_next(zc, aw)
                    cf_ratios.append(float((zn_w.float() - zn_gt.float()).abs().mean().item()) / max(1e-5, e_t))
                    p0_i, p1_i = model._pool(z0), model._pool(zn_gt)
                    idm_val_hits.append(int(model.idm(torch.cat([p0_i, p1_i, p1_i - p0_i], dim=-1))[0].argmax().item() == act_gt))
                if si == len(true_prog) - 1 and depth == 3:
                    err3_l.append(e_t)
                zc = zn_pr
                cur_g = nxt_g

            eval_env.curr = g0.copy()
            s_pol = False
            for _ in range(depth):
                a_p = int(model.predict_policy(model.encode(_obs(eval_env.curr)), zg)[0].argmax().item())
                _, _, s_pol = eval_env.step(a_p)
                if s_pol:
                    break
            pol_hits.append(int(s_pol))

            eval_env.curr = g0.copy()
            s_bm = False
            for si in range(depth):
                path, _, _ = model.plan_goal_beam(model.encode(_obs(eval_env.curr)), zg, depth=depth - si, beam_width=24)
                _, _, s_bm = eval_env.step(path[0])
                if s_bm:
                    break
            beam_hits.append(int(s_bm))
            cell_accs.append(float(np.mean(eval_env.curr == g_goal)))

    geom = latent_geometry_metrics(torch.cat(z_samples, dim=0))
    bm_arr = np.array(beam_hits, dtype=np.float64) * 100.0
    pol_arr = np.array(pol_hits, dtype=np.float64) * 100.0
    return {
        "beam24_exact_pct": round(float(bm_arr.mean()), 1),
        "beam24_ci95": round(bootstrap_ci95(bm_arr), 1),
        "policy_1step_pct": round(float(pol_arr.mean()), 1),
        "cell_acc_pct": round(100.0 * float(np.mean(cell_accs)), 2),
        "val_gt_idm_acc_pct": round(100.0 * float(np.mean(idm_val_hits)), 1),
        "cf_sensitivity_ratio": round(float(np.mean(cf_ratios)), 2),
        "step1_latent_l1": round(float(np.mean(err1_l)), 4),
        "step3_latent_l1": round(float(np.mean(err3_l)), 4),
        "drift_ratio_3_over_1": round(float(np.mean(err3_l)) / max(1e-5, float(np.mean(err1_l))), 2),
        **geom,
    }


def add_bg_noise_batch(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x
    # Dark ARC background mask (B, ..., 3, 64, 64)
    lum = x.mean(dim=-3, keepdim=True)
    mask = (lum < 0.14).float()
    return (x + torch.randn_like(x) * sigma * mask).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# MODE 3 (GPU 2): S-08 LeWM 2-Term SIGReg vs VICReg+EMA+CF Across 3 Regimes
# ---------------------------------------------------------------------------
def run_s08_regularizers(device: torch.device, out_path: Path) -> None:
    reg_configs = [
        {"tag": "unreg_no_ema", "use_ema": False, "ema": 0.0, "reg": "none", "rw": 0.0, "cf": 0.0},
        {"tag": "lewm_sigreg_l0.05_no_ema", "use_ema": False, "ema": 0.0, "reg": "sigreg", "rw": 0.05, "cf": 0.0},
        {"tag": "lewm_sigreg_l0.20_no_ema", "use_ema": False, "ema": 0.0, "reg": "sigreg", "rw": 0.20, "cf": 0.0},
        {"tag": "sigreg_l0.10_plus_ema", "use_ema": True, "ema": 0.992, "reg": "sigreg", "rw": 0.10, "cf": 0.0},
        {"tag": "vicreg_only_no_ema", "use_ema": False, "ema": 0.0, "reg": "vicreg", "rw": 0.35, "cf": 0.0},
        {"tag": "latentlab_vicreg_ema_cf", "use_ema": True, "ema": 0.992, "reg": "vicreg", "rw": 0.35, "cf": 0.30},
    ]
    data_arc = collect_arc_data(n_transitions=22000, seed=42)
    data_brk = collect_game_transitions("breakout", n_transitions=22000, seed=42)
    out: Dict[str, List[Dict]] = {"arc_clean": [], "arc_bg_noise_035": [], "breakout_jepav": []}

    for regime in ["arc_clean", "arc_bg_noise_035", "breakout_jepav"]:
        is_brk = regime == "breakout_jepav"
        noise_s = 0.35 if regime == "arc_bg_noise_035" else 0.0
        ds = data_brk if is_brk else data_arc
        x_gpu = ds["x_u8"].to(device)
        a_gpu = ds["a"].to(device)
        r_gpu = ds["r"].to(device)
        v_gpu = ds["v"].to(device)
        xg_gpu = ds["xg_u8"].to(device) if not is_brk else None
        exp_gpu = ds["exp"].to(device) if is_brk else None
        n = x_gpu.shape[0]
        steps = 2000

        for rc in reg_configs:
            torch.manual_seed(42)
            np.random.seed(42)
            cfg = MicroJEPAConfig(
                num_actions=3 if is_brk else len(ARC_ACTION_NAMES),
                latent_dim=256, n_layers=6, n_heads=8,
                ema_decay=rc["ema"] if rc["use_ema"] else 0.0,
                goal_conditioned=not is_brk,
                task_grounded=is_brk,
            )
            model = MicroJEPAWorldModel(cfg).to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
            sched = make_scheduler(opt, steps, 0.10)
            t0 = time.perf_counter()
            for _ in range(steps):
                idx = torch.randint(0, n, (128,), device=device)
                x0 = add_bg_noise_batch(x_gpu[idx, 0].float().div_(255.0), noise_s)
                x1 = add_bg_noise_batch(x_gpu[idx, 1].float().div_(255.0), noise_s)
                x2 = add_bg_noise_batch(x_gpu[idx, 2].float().div_(255.0), noise_s)
                xg = add_bg_noise_batch(xg_gpu[idx].float().div_(255.0), noise_s) if xg_gpu is not None else None
                ie = exp_gpu[idx] if exp_gpu is not None else None
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = compute_controlled_loss(
                        model, x0, x1, x2, a_gpu[idx, 0], a_gpu[idx, 1], r_gpu[idx, 0], v_gpu[idx, 0], xg,
                        use_ema=rc["use_ema"], reg_type=rc["reg"], reg_weight=rc["rw"], cf_weight=rc["cf"],
                        task_grounded=is_brk, is_expert=ie,
                    )
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if rc["use_ema"]:
                    model.update_ema()
            train_s = time.perf_counter() - t0
            model.eval()

            if not is_brk:
                ev = eval_arc_controlled(model, device, use_ema=rc["use_ema"], bg_noise_sigma=noise_s, n_puzzles=80)
            else:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    geom = latent_geometry_metrics(model.encode(x_gpu[:300, 0].float().div_(255.0)))
                scs, brks = [], []
                for ep in range(40):
                    env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
                    env.reset(seed=7000 + ep * 37)
                    ep_score = 0.0
                    for _ in range(env.max_steps):
                        xc = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            z0 = model.encode(xc)
                            act, _, _ = model.plan_value_expectimax(z0, depth=2, noop_cos=1.01)
                        res = env.step(act)
                        ep_score += float(res.reward)
                        if res.done:
                            break
                    scs.append(ep_score)
                    brks.append(env.bricks_broken)
                arr_s = np.array(scs, dtype=np.float64)
                ev = {
                    "score_mean": round(float(arr_s.mean()), 2),
                    "score_ci95": round(bootstrap_ci95(arr_s), 2),
                    "bricks_mean": round(float(np.mean(brks)), 2),
                    "bricks_peak": int(np.max(brks)),
                    **geom,
                }
            rec = {**rc, "train_time_s": round(train_s, 1), **ev}
            out[regime].append(rec)
            print(f"[S-08 {regime:17s} | {rc['tag']:24s}] {json.dumps(rec)}", flush=True)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"sweep": "S-08_latent_regularizers", "results": out}, indent=2))


# ---------------------------------------------------------------------------
# MODE 4 (GPU 3): S-02 Anti-Collapse Phase-Transition Heatmap (4x4 = 16 pts)
# ---------------------------------------------------------------------------
def run_s02_phase_map(device: torch.device, out_path: Path) -> None:
    data = collect_arc_data(n_transitions=22000, seed=42)
    x_gpu = data["x_u8"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    n = x_gpu.shape[0]
    steps = 1800

    vic_grid = [0.0, 0.05, 0.25, 1.0]
    ema_grid = [0.0, 0.90, 0.985, 0.996]
    results = []
    idx_tot = 0
    for lv in vic_grid:
        for ed in ema_grid:
            idx_tot += 1
            use_ema = ed > 0.0
            torch.manual_seed(42)
            np.random.seed(42)
            cfg = MicroJEPAConfig(
                num_actions=len(ARC_ACTION_NAMES), latent_dim=256, n_layers=6, n_heads=8,
                ema_decay=ed if use_ema else 0.0, goal_conditioned=True,
            )
            model = MicroJEPAWorldModel(cfg).to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
            sched = make_scheduler(opt, steps, 0.10)
            t0 = time.perf_counter()
            for _ in range(steps):
                idx = torch.randint(0, n, (128,), device=device)
                x0 = x_gpu[idx, 0].float().div_(255.0)
                x1 = x_gpu[idx, 1].float().div_(255.0)
                x2 = x_gpu[idx, 2].float().div_(255.0)
                xg = xg_gpu[idx].float().div_(255.0)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = compute_controlled_loss(
                        model, x0, x1, x2, a_gpu[idx, 0], a_gpu[idx, 1], r_gpu[idx, 0], v_gpu[idx, 0], xg,
                        use_ema=use_ema, reg_type="vicreg" if lv > 0 else "none", reg_weight=lv, cf_weight=0.25,
                        task_grounded=False,
                    )
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if use_ema:
                    model.update_ema()
            train_s = time.perf_counter() - t0
            model.eval()
            ev = eval_arc_controlled(model, device, use_ema=use_ema, bg_noise_sigma=0.0, n_puzzles=60)
            rec = {"lambda_vicreg": lv, "ema_decay": ed, "train_time_s": round(train_s, 1), **ev}
            results.append(rec)
            print(f"[S-02 {idx_tot:02d}/16 lv={lv} ema={ed}] {json.dumps(rec)}", flush=True)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"sweep": "S-02_phase_map", "vic_grid": vic_grid, "ema_grid": ema_grid, "results": results}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["s00_s2_2048", "s00_s2_games", "s08_reg", "s02_phase_map"])
    p.add_argument("--out-json", type=str, required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(args.out_json)
    if args.mode == "s00_s2_2048":
        run_s00_s2_2048(device, out_p)
    elif args.mode == "s00_s2_games":
        run_s00_s2_games(device, out_p)
    elif args.mode == "s08_reg":
        run_s08_regularizers(device, out_p)
    else:
        run_s02_phase_map(device, out_p)


if __name__ == "__main__":
    main()
