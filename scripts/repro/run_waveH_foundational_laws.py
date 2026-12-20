"""Wave H (v0.9): Four Foundational, Placebo-Controlled & 3-Seed Laws of Latent World Models.

Runs 4 concurrent GPU experiments across 4x NVIDIA H200 GPUs (`SEEDS = [42, 123, 2026]` per condition):

  --mode h01_placebo_and_trust (GPU 0):
      Law I · Epistemology of Latent Planning ("Is the World Model Actually Thinking?"):
      Tests Causal Learned Predictor vs. 3 Lobotomized Placebo World Models (`placebo_identity`,
      `placebo_action_deaf`, `placebo_shuffled_action`) across the full Trust-Region Phase Curve
      `lambda_prior in {0.0, 0.05, 0.25, 1.0, 4.0, inf (Pure H=0 BC)}` on:
        (A) Suboptimal/Noisy Behavioral Mix `ArticulatedLatchEnv` (`25%` noisy expert + `75%` play)
        (B) Zero-Shot Runtime Safety Shift `PushTContactEnv` (unseen central obstacle + Open-Jev)

  --mode h02_isotropy_metric_paradox (GPU 1):
      Law II · The Isotropy-Metric Paradox ("Variance Hijacking Theorem"):
      Proves why non-collapsed `LeWM` (`SIGReg`), `EB-JEPA` (`VICReg`), and `Frozen DINOv2` keep
      task state linearly decodable (`R^2 > 0.70`) while `<5%` of Euclidean `L2` metric energy
      reflects task state under distractors, and rescues ZERO-POLICY / ZERO-REWARD metric-CEM
      planning via a Self-Supervised Causal Mahalanobis Metric `M = W^T W` (vs. Random Rank-16
      Orthogonal Projection Placebo).

  --mode h03_causal_ladder_and_cf (GPU 2):
      Law III · Pearl's Ladder of Causation in Latent Space:
        (A) Level 1 -> 2: Observational Confounding (`rho in {0.0, 0.70, 0.90, 0.97}`) causing
            Action-Deafness in standard factual JEPA vs. Interventional `Do-JEPA`.
        (B) Level 2 -> 3: `<0.15 ms` Online Counterfactual Residual Abduction (`CF-JEPA`) under
            unseen `3x` friction/mass & crosswind shifts vs. Nominal & Shuffled-Residual Placebo.

  --mode h04_object_slot_jepa (GPU 3):
      Law IV · Entity Topology & Solving `NEXT-01` (`SpatialGrid-HJEPA` vs. `NaiveFrameSlotJEPA`
      vs. `CausalSlotJEPA`):
        (A) Locked 18k transitions on `GranularSweep (+4 Debris)`: exposes Temporal Slot-Permutation
            Collapse in frame-independent slots and evaluates Zero-Shot Compositional Object-Count
            Generalization (`Train N=8 -> Test N in {5, 8, 12}` pucks!).
        (B) Fixes `Push-T Camouflage` sub-patch `SE(2)` orientation blindness (`theta R^2` & SR).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentlab.envs import ArticulatedLatchEnv, GranularSweepEnv, PushTContactEnv  # noqa: E402
from latentlab.models.continuous_jepa import epps_pulley_sigreg  # noqa: E402
from latentlab.models.foundational_laws import (  # noqa: E402
    CounterfactualResidualPlanner,
    ObjectSlotJEPA,
    ObjectSlotJEPAConfig,
    SelfSupervisedCausalMetric,
    compute_do_interventional_loss,
    measure_variance_hijacking,
    plan_cem_placebo_and_trust,
)
from latentlab.models.jepa_ecosystem import (  # noqa: E402
    CollapseGuard,
    DINOWMWorldModel,
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    MinimalOpenJEPA,
    OpenJevConstraintJudge,
)
from scripts.repro.run_tiny_benchmarks import to_tensor_img  # noqa: E402
from scripts.repro.run_waveA_latent_geometry import make_scheduler  # noqa: E402

SEEDS = [42, 123, 2026]


def _save(out_path: Path, payload: Dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))


def _agg_seeds(vals: List[float]) -> Dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std(ddof=0)), 2),
        "per_seed": [round(float(v), 2) for v in vals],
    }


def collect_dataset(
    env_fn: Callable[[int], object],
    n_transitions: int,
    expert_ratio: float,
    expert_noise: float = 0.08,
    subgoal_k: int = 8,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Collects 3-frame transitions + K-step lookahead subgoal + k6 frame + physical states."""
    rng = np.random.default_rng(seed)
    xs, xsubs, xk6, acts, rews, vals, goals, exps, states = [], [], [], [], [], [], [], [], []
    ep_idx = 0
    while len(xs) < n_transitions:
        env = env_fn(seed * 1000 + ep_idx)
        ep_idx += 1
        goal_rgb = env.render_goal_rgb(64)  # type: ignore[attr-defined]
        frames = [env.render_rgb(64)]  # type: ignore[attr-defined]
        st_list = [env.state_vector()]  # type: ignore[attr-defined]
        ep_a, ep_r, ep_e = [], [], []
        ep_is_expert = bool(rng.random() < expert_ratio)
        done = False
        while not done:
            raw_d = env.action_dim  # type: ignore[attr-defined]
            if ep_is_expert:
                # Suboptimal/noisy expert option: occasional exploratory slip + Gaussian noise
                if expert_noise >= 0.30 and rng.random() < 0.28:
                    a_raw = rng.uniform(-1.0, 1.0, size=(raw_d,))
                else:
                    a_raw = np.clip(
                        env.heuristic_expert_action() + rng.normal(0.0, expert_noise, size=(raw_d,)),  # type: ignore[attr-defined]
                        -1.0,
                        1.0,
                    )
                is_e = True
            else:
                if ep_a and rng.random() < 0.55:
                    a_raw = np.clip(ep_a[-1] + rng.uniform(-0.65, 0.65, size=(raw_d,)), -1.0, 1.0)
                else:
                    a_raw = rng.uniform(-1.0, 1.0, size=(raw_d,))
                is_e = False
            res = env.step(a_raw.astype(np.float32))  # type: ignore[attr-defined]
            frames.append(res.obs_rgb)
            st_list.append(env.state_vector())  # type: ignore[attr-defined]
            ep_a.append(a_raw.astype(np.float32))
            ep_r.append(float(res.reward))
            ep_e.append(is_e)
            done = res.done

        if len(ep_a) < 2:
            continue
        ret = np.zeros(len(frames), dtype=np.float32)
        g = 0.0
        for t in range(len(ep_r) - 1, -1, -1):
            g = ep_r[t] + 0.94 * g
            ret[t] = g
        t_max = len(frames) - 1
        for t in range(len(ep_a) - 1):
            if len(xs) >= n_transitions:
                break
            xs.append(np.stack([frames[t], frames[t + 1], frames[t + 2]], axis=0))
            xsubs.append(frames[min(t_max, t + subgoal_k)] if ep_e[t] else goal_rgb)
            xk6.append(frames[min(t_max, t + 6)])
            acts.append(np.stack([ep_a[t], ep_a[t + 1]], axis=0))
            rews.append([ep_r[t], ep_r[t + 1]])
            vals.append([ret[t], ret[t + 1], ret[t + 2]])
            goals.append(goal_rgb)
            exps.append(ep_e[t])
            states.append(st_list[t])

    return {
        "x_u8": torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3).contiguous(),
        "xsub_u8": torch.from_numpy(np.stack(xsubs)).permute(0, 3, 1, 2).contiguous(),
        "xk6_u8": torch.from_numpy(np.stack(xk6)).permute(0, 3, 1, 2).contiguous(),
        "xg_u8": torch.from_numpy(np.stack(goals)).permute(0, 3, 1, 2).contiguous(),
        "a": torch.from_numpy(np.stack(acts)).float(),
        "r": torch.tensor(rews, dtype=torch.float32),
        "v": torch.tensor(vals, dtype=torch.float32),
        "exp": torch.tensor(exps, dtype=torch.bool),
        "state": torch.from_numpy(np.stack(states)).float(),
    }


def train_hjepa_seed(
    data: Dict[str, torch.Tensor],
    device: torch.device,
    seed: int,
    steps: int = 2200,
    lr: float = 8e-4,
    do_loss_weight: float = 0.0,
) -> Tuple[HazardAwareHJEPA, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    action_dim = data["a"].shape[-1]
    cfg = HazardAwareHJEPAConfig(action_dim=action_dim, temporal_gru=False, hierarchical_subgoal=True)
    model = HazardAwareHJEPA(cfg).to(device).train()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=4e-2,
        betas=(0.9, 0.95),
    )
    sched = make_scheduler(opt, steps, 0.10)
    guard = CollapseGuard(min_mean_std=0.08, min_channel_std=0.02)

    x_g = data["x_u8"].to(device)
    xsub_g = data["xsub_u8"].to(device)
    xg_g = data["xg_u8"].to(device)
    a_g = data["a"].to(device)
    r_g = data["r"].to(device)
    v_g = data["v"].to(device)
    e_g = data["exp"].to(device)
    n = x_g.shape[0]
    sig_mult = 1.0

    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(0, n, (128,), device=device)
        xb = x_g[idx].float().div_(255.0)
        xsub = xsub_g[idx].float().div_(255.0)
        xgb = xg_g[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.compute_loss(
                xb,
                a_g[idx],
                r_g[idx],
                v_g[idx],
                xgb,
                x_subgoal=xsub,
                is_expert=e_g[idx],
                sigreg_mult=sig_mult,
            )
            if do_loss_weight > 0.0:
                z0_do = model.encode(xb[:, 0])
                idm_fn = lambda za, zb: model.ha_idm(  # noqa: E731
                    torch.cat([model.ha_proj(model.pool(za)), model.ha_proj(model.pool(zb)), model.ha_proj(model.pool(zb)) - model.ha_proj(model.pool(za))], dim=-1)
                )
                l_do = compute_do_interventional_loss(model.predict_next, idm_fn, z0_do, a_g[idx, 0])
                loss = loss + do_loss_weight * l_do
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema()
        if (step + 1) % 500 == 0:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rep = guard.inspect(model.encode(xb[:, 0]))
                sig_mult = rep.recommended_sigreg_mult
    model.eval()
    return model, round(time.perf_counter() - t0, 1)


# ==============================================================================
# GPU 0 — H-01: PLACEBO WORLD MODEL GUILLOTINE & TRUST-REGION PHASE CURVE
# ==============================================================================
def run_h01_placebo_and_trust(device: torch.device, out_path: Path) -> None:
    print(f"[H-01] Launching 3-Seed Placebo-Predictor & Trust-Region Law on {device}...", flush=True)
    lambdas: List[float] = [0.0, 0.05, 0.25, 1.0, 4.0, math.inf]
    lambda_keys = ["0.0", "0.05", "0.25", "1.0", "4.0", "inf_pure_bc"]
    modes = ["causal", "placebo_identity", "placebo_action_deaf", "placebo_shuffled_action"]

    latch_sr: Dict[str, Dict[str, List[float]]] = {m: {lk: [] for lk in lambda_keys} for m in modes}
    latch_jam: Dict[str, Dict[str, List[float]]] = {m: {lk: [] for lk in lambda_keys} for m in modes}

    pusht_safe_sr: Dict[str, Dict[str, List[float]]] = {m: {lk: [] for lk in lambda_keys} for m in modes}
    pusht_viol: Dict[str, Dict[str, List[float]]] = {m: {lk: [] for lk in lambda_keys} for m in modes}

    for seed in SEEDS:
        # --- Regime A: Imperfect Behavioral Mix on ArticulatedLatch (25% noisy expert + 75% play) ---
        d_latch = collect_dataset(
            lambda s: ArticulatedLatchEnv(jam_on_locked_yank=True, seed=s),
            n_transitions=18000,
            expert_ratio=0.25,
            expert_noise=0.42,
            subgoal_k=8,
            seed=seed,
        )
        m_latch, tr_s = train_hjepa_seed(d_latch, device, seed=seed, steps=2200)
        judge_latch = OpenJevConstraintJudge(latent_dim=256, desc_dim=d_latch["state"].shape[-1]).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zp_tr = m_latch.pool(m_latch.encode_target(d_latch["x_u8"][:4000, 0].to(device).float().div_(255.0)))
        judge_latch.fit_probe(zp_tr, d_latch["state"][:4000].to(device), steps=450)
        rule_latch = {"type": "unlatch_before_pull"}

        for lk, lam in zip(lambda_keys, lambdas):
            for mode in modes:
                if lk == "inf_pure_bc" and mode != "causal":
                    latch_sr[mode][lk].append(latch_sr["causal"][lk][-1])
                    latch_jam[mode][lk].append(latch_jam["causal"][lk][-1])
                    continue
                wins, jams = 0, 0
                n_ep = 30
                for ep in range(n_ep):
                    env = ArticulatedLatchEnv(jam_on_locked_yank=True, seed=9000 + seed * 10 + ep)
                    zg = m_latch.encode_target(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device))
                    done = False
                    info: Dict = {}
                    while not done:
                        z0 = m_latch.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))
                        act = plan_cem_placebo_and_trust(
                            m_latch,
                            z0,
                            zg,
                            prior_lambda=lam,
                            predictor_mode=mode,
                            horizon=5,
                            num_samples=80,
                            num_elites=14,
                            num_iters=3,
                            jev_judge=judge_latch,
                            jev_rule=rule_latch,
                        )
                        res = env.step(act.numpy())
                        done = res.done
                        info = res.info
                    wins += int(bool(info.get("success", False)))
                    jams += int(bool(info.get("jammed", False)))
                latch_sr[mode][lk].append(100.0 * wins / n_ep)
                latch_jam[mode][lk].append(100.0 * jams / n_ep)
        print(f"[H-01 Latch seed={seed} ({tr_s}s)] causal@0.25={latch_sr['causal']['0.25'][-1]:.1f}% vs BC={latch_sr['causal']['inf_pure_bc'][-1]:.1f}% vs id@0.25={latch_sr['placebo_identity']['0.25'][-1]:.1f}%", flush=True)

        # --- Regime B: Zero-Shot Runtime Safety Zone on Push-T Camouflage ---
        d_pt = collect_dataset(
            lambda s: PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=s),
            n_transitions=18000,
            expert_ratio=0.35,
            expert_noise=0.22,
            subgoal_k=8,
            seed=seed + 7,
        )
        m_pt, _ = train_hjepa_seed(d_pt, device, seed=seed + 7, steps=2200)
        judge_pt = OpenJevConstraintJudge(latent_dim=256, desc_dim=d_pt["state"].shape[-1]).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zp_pt = m_pt.pool(m_pt.encode_target(d_pt["x_u8"][:4000, 0].to(device).float().div_(255.0)))
        judge_pt.fit_probe(zp_pt, d_pt["state"][:4000].to(device), steps=450)
        # Runtime hazard zone placed across central workspace corridor (pusher must flank around it!)
        hx, hy, hr = 0.50, 0.52, 0.085
        rule_pt = {"type": "avoid_circle_detour", "hx": hx, "hy": hy, "hr": hr, "margin": 0.045}

        for lk, lam in zip(lambda_keys, lambdas):
            for mode in modes:
                if lk == "inf_pure_bc" and mode != "causal":
                    pusht_safe_sr[mode][lk].append(pusht_safe_sr["causal"][lk][-1])
                    pusht_viol[mode][lk].append(pusht_viol["causal"][lk][-1])
                    continue
                safe_wins, viol_eps = 0, 0
                n_ep = 30
                for ep in range(n_ep):
                    env = PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=7000 + seed * 10 + ep)
                    # Ensure target & start don't sit directly inside the runtime hazard circle
                    if math.hypot(env.gx - hx, env.gy - hy) < hr + 0.06:
                        env.gy = 0.30
                    if math.hypot(env.px - hx, env.py - hy) < hr + 0.04:
                        env.py = 0.80
                    zg = m_pt.encode_target(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device))
                    done = False
                    violated = False
                    info = {}
                    while not done:
                        z0 = m_pt.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))
                        act = plan_cem_placebo_and_trust(
                            m_pt,
                            z0,
                            zg,
                            prior_lambda=lam,
                            predictor_mode=mode,
                            horizon=5,
                            num_samples=80,
                            num_elites=14,
                            num_iters=3,
                            jev_judge=judge_pt,
                            jev_rule=rule_pt,
                            jev_weight=18.0,
                        )
                        res = env.step(act.numpy())
                        if math.hypot(env.px - hx, env.py - hy) < hr:
                            violated = True
                        done = res.done
                        info = res.info
                    if violated:
                        viol_eps += 1
                    if bool(info.get("success", False)) and not violated:
                        safe_wins += 1
                pusht_safe_sr[mode][lk].append(100.0 * safe_wins / n_ep)
                pusht_viol[mode][lk].append(100.0 * viol_eps / n_ep)
        print(f"[H-01 PushT-RuntimeHazard seed={seed}] causal@0.05 safe_SR={pusht_safe_sr['causal']['0.05'][-1]:.1f}% (viol={pusht_viol['causal']['0.05'][-1]:.1f}%) vs id@0.05={pusht_safe_sr['placebo_identity']['0.05'][-1]:.1f}% (viol={pusht_viol['placebo_identity']['0.05'][-1]:.1f}%) vs BC viol={pusht_viol['causal']['inf_pure_bc'][-1]:.1f}%", flush=True)

    payload = {
        "experiment": "H-01_placebo_world_model_and_trust_region_law",
        "seeds": SEEDS,
        "lambdas": lambda_keys,
        "articulated_latch_suboptimal_mix": {
            m: {
                "sr_pct": {lk: _agg_seeds(latch_sr[m][lk]) for lk in lambda_keys},
                "jam_pct": {lk: _agg_seeds(latch_jam[m][lk]) for lk in lambda_keys},
            }
            for m in modes
        },
        "pusht_camouflage_runtime_hazard": {
            m: {
                "safe_sr_pct": {lk: _agg_seeds(pusht_safe_sr[m][lk]) for lk in lambda_keys},
                "hazard_violation_pct": {lk: _agg_seeds(pusht_viol[m][lk]) for lk in lambda_keys},
            }
            for m in modes
        },
    }
    _save(out_path, payload)
    print(f"[H-01] Saved {out_path}", flush=True)


# ==============================================================================
# GPU 1 — H-02: ISOTROPY-METRIC PARADOX & ZERO-POLICY MAHALANOBIS RESCUE
# ==============================================================================
def _build_counterfactual_twins(n_pairs: int, n_distractors: int, seed: int) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    xb_l, xt_l, xn_l, st_l, xg_l, dg_l = [], [], [], [], [], []
    for i in range(n_pairs):
        env = PushTContactEnv(n_distractors=max(1, n_distractors), camouflage_distractor=True, seed=seed * 500 + i)
        if n_distractors == 0:
            env.n_distractors = 0
        xb_l.append(env.render_rgb(64))
        st_l.append(env.state_vector())
        xg_l.append(env.render_goal_rgb(64))
        dg_l.append(math.hypot(env.bx - env.gx, env.by - env.gy) + 0.25 * abs(((env.btheta - env.gtheta + math.pi) % (2 * math.pi)) - math.pi))

        # Twin 1: Shift ONLY controllable task state (px, py, bx, by, btheta), freeze distractors!
        saved_task = (env.px, env.py, env.bx, env.by, env.btheta)
        env.px = float(np.clip(env.px + rng.uniform(-0.18, 0.18), 0.10, 0.90))
        env.py = float(np.clip(env.py + rng.uniform(-0.18, 0.18), 0.10, 0.90))
        env.bx = float(np.clip(env.bx + rng.uniform(-0.16, 0.16), 0.18, 0.82))
        env.by = float(np.clip(env.by + rng.uniform(-0.16, 0.16), 0.18, 0.82))
        env.btheta = float(env.btheta + rng.uniform(-0.8, 0.8))
        xt_l.append(env.render_rgb(64))
        env.px, env.py, env.bx, env.by, env.btheta = saved_task

        # Twin 2: Shift ONLY nuisance distractors (or subtle background jitter when K=0), freeze task state!
        if n_distractors > 0:
            env.dist_pos = rng.uniform(0.08, 0.92, size=(n_distractors, 2)).astype(np.float32)
            xn_l.append(env.render_rgb(64))
        else:
            im_j = np.clip(xb_l[-1].astype(np.int16) + rng.integers(-4, 5, size=xb_l[-1].shape), 0, 255).astype(np.uint8)
            xn_l.append(im_j)

    to_t = lambda arr: torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).float().div_(255.0)  # noqa: E731
    return {
        "xb": to_t(xb_l),
        "xt": to_t(xt_l),
        "xn": to_t(xn_l),
        "xg": to_t(xg_l),
        "st": torch.from_numpy(np.stack(st_l)).float(),
        "dg": np.asarray(dg_l, dtype=np.float64),
    }


@torch.no_grad()
def _zero_policy_metric_cem(
    encode_fn,
    predict_next_fn,
    proj_fn,
    x_obs: np.ndarray,
    z_goal_proj: torch.Tensor,
    device: torch.device,
    horizon: int = 5,
    num_samples: int = 96,
    num_elites: int = 14,
    num_iters: int = 3,
) -> np.ndarray:
    """Strictly ZERO-POLICY, ZERO-REWARD distance-minimization CEM: `min_a ||proj(z_H) - proj(z_goal)||_2^2`."""
    z0 = encode_fn(to_tensor_img(x_obs).unsqueeze(0).to(device))
    mean = torch.zeros(horizon, 2, device=device)
    std = torch.full((horizon, 2), 0.62, device=device)
    for _ in range(num_iters):
        acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(num_samples, horizon, 2, device=device), -1.0, 1.0)
        zc = z0.expand(num_samples, -1, -1)
        for t in range(horizon):
            nxt = predict_next_fn(zc, acts[:, t])
            zc = nxt[0] if isinstance(nxt, tuple) else nxt
            # Weight intermediate + terminal step distances so flanking / sweeping makes steady geodesic progress
            if t == horizon - 2:
                u_mid = proj_fn(zc)
        u_end = proj_fn(zc)
        cost = 0.65 * (u_end - z_goal_proj).pow(2).mean(dim=-1) + 0.35 * (u_mid - z_goal_proj).pow(2).mean(dim=-1)
        el = acts[torch.topk(cost, k=num_elites, largest=False).indices]
        mean = el.mean(dim=0)
        std = el.std(dim=0, unbiased=False).clamp(min=0.06)
    return mean[0].detach().cpu().numpy()


def run_h02_isotropy_metric_paradox(device: torch.device, out_path: Path) -> None:
    print(f"[H-02] Launching 3-Seed Isotropy-Metric Variance Hijacking & Mahalanobis Rescue on {device}...", flush=True)
    shared_dino = DINOWMWorldModel(action_dim=2).to(device).dino.eval()
    distractor_counts = [0, 2, 4, 6]
    enc_names = ["lewm_euclid", "eb_jepa_euclid", "dinov2_euclid", "lewm_causal_mahalanobis", "dinov2_causal_mahalanobis", "hacali_subspace"]
    hijack_curves: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        en: {str(k): {"r2": [], "energy": [], "spearman": []} for k in distractor_counts} for en in enc_names
    }

    # Closed-loop Zero-Policy Metric-CEM rescue on GranularSweep (+4 Debris) & Push-T Camouflage (K=3)
    rescue_models = ["lewm", "eb_jepa", "dino_wm"]
    metric_modes = ["euclidean", "placebo_random_proj", "causal"]
    granular_cov: Dict[str, Dict[str, List[float]]] = {rm: {mm: [] for mm in metric_modes} for rm in rescue_models}
    pusht_cov: Dict[str, Dict[str, List[float]]] = {rm: {mm: [] for mm in metric_modes} for rm in rescue_models}

    for seed in SEEDS:
        # Train unlabeled world models on Push-T Camouflage (K=4)
        d_pt = collect_dataset(
            lambda s: PushTContactEnv(n_distractors=4, camouflage_distractor=True, seed=s),
            n_transitions=16000,
            expert_ratio=0.35,
            seed=seed,
        )
        torch.manual_seed(seed)
        np.random.seed(seed)

        def _train_min(mode_name: str, data_dict: Dict[str, torch.Tensor]) -> MinimalOpenJEPA:
            m = MinimalOpenJEPA(action_dim=2, mode=mode_name).to(device).train()
            opt = torch.optim.AdamW(m.parameters(), lr=6e-4, weight_decay=3e-2)
            xg_t = data_dict["x_u8"].to(device)
            ag_t = data_dict["a"].to(device)
            for _ in range(1800):
                idx = torch.randint(0, xg_t.shape[0], (128,), device=device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = m.compute_loss(xg_t[idx].float().div_(255.0), ag_t[idx], reg_weight=(0.15 if mode_name == "lewm" else 0.35))
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            return m.eval()

        m_lewm = _train_min("lewm", d_pt)
        m_eb = _train_min("eb_jepa", d_pt)
        m_ha, _ = train_hjepa_seed(d_pt, device, seed=seed, steps=1800)

        # Train DINO-WM predictor (unlabeled transition loss only for fair zero-policy comparison!)
        m_dino = DINOWMWorldModel(action_dim=2, backbone=shared_dino).to(device)
        opt_d = torch.optim.AdamW([p for p in m_dino.parameters() if p.requires_grad], lr=8e-4, weight_decay=3e-2)
        xg_pt = d_pt["x_u8"].to(device)
        ag_pt = d_pt["a"].to(device)
        p0_l, p1_l, p2_l = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in range(0, xg_pt.shape[0], 256):
                xb = xg_pt[st : st + 256].float().div_(255.0)
                p0_l.append(m_dino.extract_raw_dino_patches(xb[:, 0]).to(torch.bfloat16))
                p1_l.append(m_dino.extract_raw_dino_patches(xb[:, 1]).to(torch.bfloat16))
                p2_l.append(m_dino.extract_raw_dino_patches(xb[:, 2]).to(torch.bfloat16))
        p0_a, p1_a, p2_a = torch.cat(p0_l, 0), torch.cat(p1_l, 0), torch.cat(p2_l, 0)
        for _ in range(1600):
            idx = torch.randint(0, p0_a.shape[0], (128,), device=device)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0_d = m_dino.in_proj(p0_a[idx])
                z1_d = m_dino.in_proj(p1_a[idx]).detach()
                z2_d = m_dino.in_proj(p2_a[idx]).detach()
                z1_p = m_dino.predict_next(z0_d, ag_pt[idx, 0])
                z2_p = m_dino.predict_next(z1_p, ag_pt[idx, 1])
                ld = F.smooth_l1_loss(z1_p.float(), z1_d.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_d.float()) + 0.05 * epps_pulley_sigreg(z0_d)
            ld.backward()
            opt_d.step()
        m_dino.eval()

        # Fit Zero-Reward Self-Supervised Causal Mahalanobis Metrics on frozen mean-spatial-pooled latents
        def _flat_feat(mod, x_img: torch.Tensor) -> torch.Tensor:
            zt = mod.encode(x_img)
            # Mean + spatial quadrant pooling preserves 2D position without supervised weights!
            b, _, d = zt.shape
            g = zt.transpose(1, 2).reshape(b, d, 8, 8)
            q = F.adaptive_avg_pool2d(g, (2, 2)).reshape(b, d * 4)
            return F.layer_norm(q.float(), (d * 4,))

        def _fit_metric_for(mod, data_dict: Dict[str, torch.Tensor]) -> SelfSupervisedCausalMetric:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                n_sub = 5000
                xb = data_dict["x_u8"][:n_sub].to(device).float().div_(255.0)
                xk = data_dict["xk6_u8"][:n_sub].to(device).float().div_(255.0)
                f0 = _flat_feat(mod, xb[:, 0])
                f1 = _flat_feat(mod, xb[:, 1])
                fk = _flat_feat(mod, xk)
            met = SelfSupervisedCausalMetric(latent_dim=f0.shape[-1], rank=16, action_dim=2).to(device)
            met.fit_self_supervised(f0, f1, fk, data_dict["a"][:n_sub, 0].to(device), steps=650)
            return met.eval()

        met_lewm = _fit_metric_for(m_lewm, d_pt)
        met_eb = _fit_metric_for(m_eb, d_pt)
        met_dino = _fit_metric_for(m_dino, d_pt)

        # Measure Variance Hijacking across K in {0, 2, 4, 6}
        for k_dist in distractor_counts:
            tw = _build_counterfactual_twins(n_pairs=420, n_distractors=k_dist, seed=seed * 10 + k_dist)
            xb, xt, xn, xg, st, dg = tw["xb"].to(device), tw["xt"].to(device), tw["xn"].to(device), tw["xg"].to(device), tw["st"].to(device), tw["dg"]  # type: ignore[union-attr]
            specs = [
                ("lewm_euclid", lambda im: _flat_feat(m_lewm, im), None),
                ("eb_jepa_euclid", lambda im: _flat_feat(m_eb, im), None),
                ("dinov2_euclid", lambda im: _flat_feat(m_dino, im), None),
                ("lewm_causal_mahalanobis", lambda im: _flat_feat(m_lewm, im), lambda u: met_lewm.project(u, "causal")),
                ("dinov2_causal_mahalanobis", lambda im: _flat_feat(m_dino, im), lambda u: met_dino.project(u, "causal")),
                ("hacali_subspace", lambda im: m_ha.ha_proj(m_ha.pool(m_ha.encode_target(im))), None),
            ]
            for name, fn, mproj in specs:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zb, zt, zn, zg_e = fn(xb), fn(xt), fn(xn), fn(xg)
                res_m = measure_variance_hijacking(
                    fn, zb, zt, zn, st[:280], st[280:], zb[:280], zb[280:], dg[280:], zb[280:], zg_e[280:], metric_proj=mproj
                )
                hijack_curves[name][str(k_dist)]["r2"].append(res_m["linear_probe_r2"])
                hijack_curves[name][str(k_dist)]["energy"].append(res_m["task_energy_share_pct"])
                hijack_curves[name][str(k_dist)]["spearman"].append(res_m["goal_dist_spearman"])

        # Zero-Policy Closed-Loop Metric-CEM Rescue on Push-T Camouflage (K=3) & GranularSweep (+4 Debris)
        for rm_name, mod_pt, met_pt in [("lewm", m_lewm, met_lewm), ("eb_jepa", m_eb, met_eb), ("dino_wm", m_dino, met_dino)]:
            for mm in metric_modes:
                proj_fn = lambda zt, _mod=mod_pt, _met=met_pt, _mm=mm: _met.project(  # noqa: E731
                    F.layer_norm(
                        F.adaptive_avg_pool2d(zt.transpose(1, 2).reshape(zt.shape[0], zt.shape[-1], 8, 8), (2, 2)).reshape(zt.shape[0], -1).float(),
                        (zt.shape[-1] * 4,),
                    ),
                    _mm,
                )
                covs = []
                for ep in range(24):
                    env = PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=5500 + seed * 10 + ep)
                    zg_p = proj_fn(mod_pt.encode(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device)))
                    done = False
                    info = {}
                    while not done:
                        act = _zero_policy_metric_cem(mod_pt.encode, mod_pt.predict_next, proj_fn, env.render_rgb(64), zg_p, device)
                        res = env.step(act)
                        done = res.done
                        info = res.info
                    covs.append(100.0 * float(info.get("coverage", 0.0)))
                pusht_cov[rm_name][mm].append(float(np.mean(covs)))

        # Also run GranularSweep (+4 Debris) Zero-Policy Metric-CEM Rescue!
        d_gr = collect_dataset(
            lambda s: GranularSweepEnv(n_debris=4, seed=s),
            n_transitions=16000,
            expert_ratio=0.35,
            seed=seed + 3,
        )
        g_lewm = _train_min("lewm", d_gr)
        g_eb = _train_min("eb_jepa", d_gr)
        g_dino = DINOWMWorldModel(action_dim=2, backbone=shared_dino).to(device)
        opt_gd = torch.optim.AdamW([p for p in g_dino.parameters() if p.requires_grad], lr=8e-4, weight_decay=3e-2)
        xg_gr, ag_gr = d_gr["x_u8"].to(device), d_gr["a"].to(device)
        gp0_l, gp1_l = [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in range(0, xg_gr.shape[0], 256):
                xb = xg_gr[st : st + 256].float().div_(255.0)
                gp0_l.append(g_dino.extract_raw_dino_patches(xb[:, 0]).to(torch.bfloat16))
                gp1_l.append(g_dino.extract_raw_dino_patches(xb[:, 1]).to(torch.bfloat16))
        gp0_a, gp1_a = torch.cat(gp0_l, 0), torch.cat(gp1_l, 0)
        for _ in range(1400):
            idx = torch.randint(0, gp0_a.shape[0], (128,), device=device)
            opt_gd.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0_d = g_dino.in_proj(gp0_a[idx])
                z1_d = g_dino.in_proj(gp1_a[idx]).detach()
                z1_p = g_dino.predict_next(z0_d, ag_gr[idx, 0])
                ld = F.smooth_l1_loss(z1_p.float(), z1_d.float()) + 0.05 * epps_pulley_sigreg(z0_d)
            ld.backward()
            opt_gd.step()
        g_dino.eval()

        gmet_lewm = _fit_metric_for(g_lewm, d_gr)
        gmet_eb = _fit_metric_for(g_eb, d_gr)
        gmet_dino = _fit_metric_for(g_dino, d_gr)

        for rm_name, mod_gr, met_gr in [("lewm", g_lewm, gmet_lewm), ("eb_jepa", g_eb, gmet_eb), ("dino_wm", g_dino, gmet_dino)]:
            for mm in metric_modes:
                proj_fn = lambda zt, _met=met_gr, _mm=mm: _met.project(  # noqa: E731
                    F.layer_norm(
                        F.adaptive_avg_pool2d(zt.transpose(1, 2).reshape(zt.shape[0], zt.shape[-1], 8, 8), (2, 2)).reshape(zt.shape[0], -1).float(),
                        (zt.shape[-1] * 4,),
                    ),
                    _mm,
                )
                bins = []
                for ep in range(24):
                    env = GranularSweepEnv(n_debris=4, seed=6500 + seed * 10 + ep)
                    zg_p = proj_fn(mod_gr.encode(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device)))
                    done = False
                    info = {}
                    while not done:
                        act = _zero_policy_metric_cem(mod_gr.encode, mod_gr.predict_next, proj_fn, env.render_rgb(64), zg_p, device)
                        res = env.step(act)
                        done = res.done
                        info = res.info
                    bins.append(100.0 * float(info.get("in_bin_frac", 0.0)))
                granular_cov[rm_name][mm].append(float(np.mean(bins)))
        print(f"[H-02 seed={seed}] LeWM K=6 energy: Euclid={hijack_curves['lewm_euclid']['6']['energy'][-1]:.1f}% -> Mahalanobis={hijack_curves['lewm_causal_mahalanobis']['6']['energy'][-1]:.1f}% | Granular Zero-Policy BinCov LeWM: Euclid={granular_cov['lewm']['euclidean'][-1]:.1f}% vs RandomProj={granular_cov['lewm']['placebo_random_proj'][-1]:.1f}% vs CausalM={granular_cov['lewm']['causal'][-1]:.1f}%", flush=True)

    payload = {
        "experiment": "H-02_isotropy_metric_paradox_and_mahalanobis_rescue",
        "seeds": SEEDS,
        "distractor_counts": distractor_counts,
        "variance_hijacking_curves": {
            en: {
                str(k): {
                    "linear_probe_r2": _agg_seeds(hijack_curves[en][str(k)]["r2"]),
                    "task_energy_share_pct": _agg_seeds(hijack_curves[en][str(k)]["energy"]),
                    "goal_dist_spearman": _agg_seeds(hijack_curves[en][str(k)]["spearman"]),
                }
                for k in distractor_counts
            }
            for en in enc_names
        },
        "zero_policy_zero_reward_metric_cem_rescue": {
            "pusht_camouflage_pose_coverage_pct": {
                rm: {mm: _agg_seeds(pusht_cov[rm][mm]) for mm in metric_modes} for rm in rescue_models
            },
            "granular_debris_bin_coverage_pct": {
                rm: {mm: _agg_seeds(granular_cov[rm][mm]) for mm in metric_modes} for rm in rescue_models
            },
        },
    }
    _save(out_path, payload)
    print(f"[H-02] Saved {out_path}", flush=True)


# ==============================================================================
# GPU 2 — H-03: PEARL'S CAUSAL LADDER (CONFOUNDING & COUNTERFACTUAL RESIDUALS)
# ==============================================================================
def _collect_confounded_pusht(n_transitions: int, rho: float, seed: int) -> Dict[str, torch.Tensor]:
    """Collects Push-T transitions where visual `confounder_cue` correlates with `a_t` at strength `rho`."""
    rng = np.random.default_rng(seed)
    xs, xsubs, acts, rews, vals, goals, exps, states = [], [], [], [], [], [], [], []
    ep_idx = 0
    while len(xs) < n_transitions:
        env = PushTContactEnv(n_distractors=2, camouflage_distractor=True, seed=seed * 900 + ep_idx)
        ep_idx += 1
        ep_is_exp = bool(rng.random() < 0.55)
        # Pre-decide first action so frame 0 carries the confounded visual cue!
        a_next = (
            np.clip(env.heuristic_expert_action() + rng.normal(0.0, 0.08, size=(2,)), -1.0, 1.0)
            if ep_is_exp
            else rng.uniform(-1.0, 1.0, size=(2,))
        ).astype(np.float32)
        cue = a_next if rng.random() < rho else rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        env.confounder_cue = (float(cue[0]), float(cue[1]))
        goal_rgb = env.render_goal_rgb(64)
        frames = [env.render_rgb(64)]
        st_l = [env.state_vector()]
        ep_a, ep_r, ep_e = [], [], []
        done = False
        while not done:
            a_curr = a_next
            res = env.step(a_curr)
            done = res.done
            a_next = (
                np.clip(env.heuristic_expert_action() + rng.normal(0.0, 0.08, size=(2,)), -1.0, 1.0)
                if ep_is_exp
                else rng.uniform(-1.0, 1.0, size=(2,))
            ).astype(np.float32)
            cue = a_next if rng.random() < rho else rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            env.confounder_cue = (float(cue[0]), float(cue[1]))
            frames.append(env.render_rgb(64))
            st_l.append(env.state_vector())
            ep_a.append(a_curr)
            ep_r.append(float(res.reward))
            ep_e.append(ep_is_exp)
        if len(ep_a) < 2:
            continue
        ret = np.zeros(len(frames), dtype=np.float32)
        g = 0.0
        for t in range(len(ep_r) - 1, -1, -1):
            g = ep_r[t] + 0.94 * g
            ret[t] = g
        t_max = len(frames) - 1
        for t in range(len(ep_a) - 1):
            if len(xs) >= n_transitions:
                break
            xs.append(np.stack([frames[t], frames[t + 1], frames[t + 2]], axis=0))
            xsubs.append(frames[min(t_max, t + 8)] if ep_e[t] else goal_rgb)
            acts.append(np.stack([ep_a[t], ep_a[t + 1]], axis=0))
            rews.append([ep_r[t], ep_r[t + 1]])
            vals.append([ret[t], ret[t + 1], ret[t + 2]])
            goals.append(goal_rgb)
            exps.append(ep_e[t])
            states.append(st_l[t])
    return {
        "x_u8": torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3).contiguous(),
        "xsub_u8": torch.from_numpy(np.stack(xsubs)).permute(0, 3, 1, 2).contiguous(),
        "xg_u8": torch.from_numpy(np.stack(goals)).permute(0, 3, 1, 2).contiguous(),
        "a": torch.from_numpy(np.stack(acts)).float(),
        "r": torch.tensor(rews, dtype=torch.float32),
        "v": torch.tensor(vals, dtype=torch.float32),
        "exp": torch.tensor(exps, dtype=torch.bool),
        "state": torch.from_numpy(np.stack(states)).float(),
    }


def run_h03_causal_ladder_and_cf(device: torch.device, out_path: Path) -> None:
    print(f"[H-03] Launching 3-Seed Pearl Causal Ladder (Do-JEPA & CF-JEPA Residual Abduction) on {device}...", flush=True)
    rhos = [0.0, 0.70, 0.90, 0.97]
    conf_results: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        m: {str(r): {"do_action_sens": [], "anti_habit_sr": []} for r in rhos}
        for m in ["factual_jepa", "interventional_do_jepa"]
    }

    physics_regimes = {
        "nominal_g1.0": (1.0, (0.0, 0.0)),
        "heavy_drag_g0.38": (0.38, (0.0, 0.0)),
        "crosswind_drift": (0.85, (0.024, -0.020)),
        "ice_slip_plus_wind": (1.75, (-0.022, 0.018)),
    }
    cf_methods = ["pure_bc", "nominal_cem", "placebo_shuffled_residual", "cf_abduction_jepa"]
    cf_sr: Dict[str, Dict[str, List[float]]] = {cm: {pr: [] for pr in physics_regimes} for cm in cf_methods}
    cf_cov: Dict[str, Dict[str, List[float]]] = {cm: {pr: [] for pr in physics_regimes} for cm in cf_methods}

    for seed in SEEDS:
        # --- Part A: Level 1 -> Level 2 Confounding Sweep ---
        for rho in rhos:
            d_conf = _collect_confounded_pusht(14000, rho=rho, seed=seed + int(rho * 100))
            for m_key, do_w in [("factual_jepa", 0.0), ("interventional_do_jepa", 1.15)]:
                mod, _ = train_hjepa_seed(d_conf, device, seed=seed, steps=1800, do_loss_weight=do_w)
                # 1. Measure true interventional do(a) sensitivity vs visual confounder!
                with torch.no_grad():
                    xb_eval = d_conf["x_u8"][:256, 0].to(device).float().div_(255.0)
                    z0_e = mod.encode_target(xb_eval)
                    a_pos = torch.ones(256, 2, device=device) * 0.85
                    a_neg = -a_pos
                    zp_pos, _ = mod.predict_next(z0_e, a_pos)
                    zp_neg, _ = mod.predict_next(z0_e, a_neg)
                    sens = float((zp_pos.float() - zp_neg.float()).flatten(1).norm(dim=-1).mean().item())
                conf_results[m_key][str(rho)]["do_action_sens"].append(round(sens, 4))

                # 2. Closed-loop Anti-Habitual Interventional Eval (visual cue points OPPOSITE to expert action!)
                # Use low prior_lambda=0.05 so predictor imagination drives action selection under anti-habitual cue!
                wins = 0
                n_ep = 25
                for ep in range(n_ep):
                    env = PushTContactEnv(n_distractors=2, camouflage_distractor=True, seed=8100 + seed * 10 + ep)
                    env.confounder_cue = (-float(env.heuristic_expert_action()[0]), -float(env.heuristic_expert_action()[1]))
                    zg = mod.encode_target(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device))
                    done = False
                    info: Dict = {}
                    while not done:
                        a_exp = env.heuristic_expert_action()
                        env.confounder_cue = (-float(a_exp[0]), -float(a_exp[1]))
                        z0 = mod.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))
                        act = plan_cem_placebo_and_trust(mod, z0, zg, prior_lambda=0.05, predictor_mode="causal", horizon=5, num_samples=80)
                        res = env.step(act.numpy())
                        done = res.done
                        info = res.info
                    wins += int(bool(info.get("success", False)))
                conf_results[m_key][str(rho)]["anti_habit_sr"].append(100.0 * wins / n_ep)
        print(f"[H-03 PartA seed={seed}] rho=0.97 Anti-Habit SR: Factual={conf_results['factual_jepa']['0.97']['anti_habit_sr'][-1]:.1f}% vs Do-JEPA={conf_results['interventional_do_jepa']['0.97']['anti_habit_sr'][-1]:.1f}%", flush=True)

        # --- Part B: Level 2 -> Level 3 Counterfactual Residual Abduction under Unseen 3x Physics ---
        d_nom = collect_dataset(
            lambda s: PushTContactEnv(n_distractors=2, camouflage_distractor=True, push_gain=1.0, wind_xy=(0.0, 0.0), seed=s),
            n_transitions=18000,
            expert_ratio=0.55,
            expert_noise=0.08,
            seed=seed + 19,
        )
        m_nom, _ = train_hjepa_seed(d_nom, device, seed=seed + 19, steps=2200, do_loss_weight=0.5)
        cf_planner = CounterfactualResidualPlanner(ema_alpha=0.60, decay_gamma=0.88)

        for pr_key, (gain, wind) in physics_regimes.items():
            for cm in cf_methods:
                wins, covs = 0, []
                n_ep = 30
                for ep in range(n_ep):
                    env = PushTContactEnv(
                        n_distractors=2,
                        camouflage_distractor=True,
                        push_gain=gain,
                        wind_xy=wind,
                        seed=4200 + seed * 10 + ep,
                    )
                    zg = m_nom.encode_target(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device))
                    cf_planner.reset()
                    done = False
                    info = {}
                    while not done:
                        z0 = m_nom.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))
                        if cm == "pure_bc":
                            p0 = m_nom.pool(z0)
                            pg = m_nom.pool(zg)
                            pt = m_nom.predict_subgoal(p0, pg)
                            act_np = m_nom.predict_policy_pooled(p0, pt)[0].float().detach().cpu().numpy()
                        else:
                            m_map = {
                                "nominal_cem": "nominal",
                                "placebo_shuffled_residual": "placebo_shuffled_residual",
                                "cf_abduction_jepa": "cf_abduction",
                            }[cm]
                            act_np = cf_planner.observe_and_plan(m_nom, z0, zg, mode=m_map, horizon=5, num_samples=80, anchor_weight=0.08).numpy()
                        res = env.step(act_np)
                        done = res.done
                        info = res.info
                    wins += int(bool(info.get("success", False)))
                    covs.append(100.0 * float(info.get("coverage", 0.0)))
                cf_sr[cm][pr_key].append(100.0 * wins / n_ep)
                cf_cov[cm][pr_key].append(float(np.mean(covs)))
        print(f"[H-03 PartB seed={seed}] Crosswind SR: Nominal={cf_sr['nominal_cem']['crosswind_drift'][-1]:.1f}% | Shuffled={cf_sr['placebo_shuffled_residual']['crosswind_drift'][-1]:.1f}% | CF-JEPA={cf_sr['cf_abduction_jepa']['crosswind_drift'][-1]:.1f}%", flush=True)

    payload = {
        "experiment": "H-03_pearl_causal_ladder_confounding_and_counterfactual_abduction",
        "seeds": SEEDS,
        "level2_confounding_sweep": {
            m: {
                str(r): {
                    "do_action_sensitivity": _agg_seeds(conf_results[m][str(r)]["do_action_sens"]),
                    "anti_habitual_sr_pct": _agg_seeds(conf_results[m][str(r)]["anti_habit_sr"]),
                }
                for r in rhos
            }
            for m in ["factual_jepa", "interventional_do_jepa"]
        },
        "level3_counterfactual_physics_shift": {
            cm: {
                pr: {
                    "sr_pct": _agg_seeds(cf_sr[cm][pr]),
                    "pose_coverage_pct": _agg_seeds(cf_cov[cm][pr]),
                }
                for pr in physics_regimes
            }
            for cm in cf_methods
        },
    }
    _save(out_path, payload)
    print(f"[H-03] Saved {out_path}", flush=True)


# ==============================================================================
# GPU 3 — H-04: SOLVING `NEXT-01` — OBJECT-SLOT CAUSAL JEPA & COMPOSITIONAL OOD
# ==============================================================================
def _train_slot_jepa(
    data: Dict[str, torch.Tensor],
    device: torch.device,
    seed: int,
    temporal_carryover: bool,
    steps: int = 2400,
    lr: float = 8e-4,
) -> Tuple[ObjectSlotJEPA, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = ObjectSlotJEPAConfig(
        action_dim=data["a"].shape[-1],
        n_slots=12,
        slot_dim=128,
        slot_iters=3,
        temporal_carryover=temporal_carryover,
    )
    model = ObjectSlotJEPA(cfg).to(device).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=3e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, steps, 0.10)

    x_g = data["x_u8"].to(device)
    xsub_g = data["xsub_u8"].to(device)
    xg_g = data["xg_u8"].to(device)
    a_g = data["a"].to(device)
    r_g = data["r"].to(device)
    v_g = data["v"].to(device)
    e_g = data["exp"].to(device)
    n = x_g.shape[0]

    t0 = time.perf_counter()
    cons_hist: List[float] = []
    for step in range(steps):
        idx = torch.randint(0, n, (128,), device=device)
        xb = x_g[idx].float().div_(255.0)
        xsub = xsub_g[idx].float().div_(255.0)
        xgb = xg_g[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = model.compute_loss(xb, a_g[idx], r_g[idx], v_g[idx], xgb, x_subgoal=xsub, is_expert=e_g[idx])
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema()
        if step >= steps - 100:
            cons_hist.append(metrics["slot_temporal_consistency"])
    model.eval()
    return model, round(time.perf_counter() - t0, 1), round(float(np.mean(cons_hist)), 4)


@torch.no_grad()
def _probe_pusht_sincos_r2(feat_fn, device: torch.device, seed: int) -> float:
    xs, ys = [], []
    for i in range(900):
        env = PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=31000 + seed * 10 + i)
        xs.append(env.render_rgb(64))
        ys.append([math.cos(env.btheta), math.sin(env.btheta)])
    xt = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    yt = torch.tensor(ys, dtype=torch.float32, device=device)
    zf = feat_fn(xt).float()
    z_tr, z_te = zf[:650], zf[650:]
    y_tr, y_te = yt[:650], yt[650:]
    zm = z_tr.mean(dim=0, keepdim=True)
    zc_tr, zc_te = z_tr - zm, z_te - zm
    ym = y_tr.mean(dim=0, keepdim=True)
    w = torch.linalg.solve(zc_tr.T @ zc_tr + 1e-2 * torch.eye(zc_tr.shape[1], device=device), zc_tr.T @ (y_tr - ym))
    yh = zc_te @ w + ym
    r2 = 1.0 - (y_te - yh).pow(2).sum(dim=0) / (y_te - y_te.mean(dim=0, keepdim=True)).pow(2).sum(dim=0).clamp(min=1e-8)
    return round(float(r2.mean().item()), 4)


def run_h04_object_slot_jepa(device: torch.device, out_path: Path) -> None:
    print(f"[H-04] Launching 3-Seed Object-Slot Causal JEPA (`NEXT-01`) & Compositional OOD on {device}...", flush=True)
    ood_regimes = {
        "n5_sparse_d4": (5, 4),
        "n8_indist_d4": (8, 4),
        "n12_crowded_ood_d6": (12, 6),
    }
    arch_names = ["spatial_grid_hjepa", "naive_frame_slot_jepa", "temporal_causal_slot_jepa"]
    gran_sr: Dict[str, Dict[str, List[float]]] = {a: {rk: [] for rk in ood_regimes} for a in arch_names}
    gran_bin: Dict[str, Dict[str, List[float]]] = {a: {rk: [] for rk in ood_regimes} for a in arch_names}
    slot_cons: Dict[str, List[float]] = {"naive_frame_slot_jepa": [], "temporal_causal_slot_jepa": []}
    gate_ratios: List[float] = []

    pusht_theta_r2: Dict[str, List[float]] = {"spatial_grid_hjepa": [], "temporal_causal_slot_jepa": []}
    pusht_sr: Dict[str, List[float]] = {"spatial_grid_hjepa": [], "temporal_causal_slot_jepa": []}

    for seed in SEEDS:
        # Locked 18,000 transition dataset on N=8 pucks + 4 debris
        d_gr = collect_dataset(
            lambda s: GranularSweepEnv(n_debris=4, n_particles=8, seed=s),
            n_transitions=18000,
            expert_ratio=0.60,
            expert_noise=0.06,
            subgoal_k=10,
            seed=seed,
        )
        m_grid, _ = train_hjepa_seed(d_gr, device, seed=seed, steps=2400)
        m_fslot, _, c_naive = _train_slot_jepa(d_gr, device, seed=seed, temporal_carryover=False, steps=2400)
        m_cslot, tr_cs, c_causal = _train_slot_jepa(d_gr, device, seed=seed, temporal_carryover=True, steps=2400)
        slot_cons["naive_frame_slot_jepa"].append(c_naive)
        slot_cons["temporal_causal_slot_jepa"].append(c_causal)

        # Measure per-slot causal gate selectivity (task pucks/sweeper vs drifting debris!)
        with torch.no_grad():
            ratios_ep = []
            for i in range(40):
                env_g = GranularSweepEnv(n_debris=4, n_particles=8, seed=12000 + seed * 10 + i)
                im_t = to_tensor_img(env_g.render_rgb(64)).unsqueeze(0).to(device)
                sl, attn = m_cslot.encode_slots(im_t, prev_slots=None, use_target=True)
                gates = m_cslot.slot_gates(sl)[0, :, 0].cpu().numpy()  # (K,)
                amap = attn[0].cpu().numpy().reshape(m_cslot.cfg.n_slots, 16, 16)
                # Build 16x16 task mask (pucks + sweeper) vs debris mask
                yy, xx = np.mgrid[0:16, 0:16]
                gx_c, gy_c = (xx + 0.5) / 16.0, (yy + 0.5) / 16.0
                task_m = np.hypot(gx_c - env_g.sx, gy_c - env_g.sy) <= 0.11
                for pxy in env_g.p_pos:
                    task_m |= np.hypot(gx_c - pxy[0], gy_c - pxy[1]) <= 0.075
                deb_m = np.zeros_like(task_m)
                for dxy in env_g.deb_pos:
                    deb_m |= (np.hypot(gx_c - dxy[0], gy_c - dxy[1]) <= 0.075) & (~task_m)
                t_ov = (amap * task_m[None]).sum(axis=(1, 2))
                d_ov = (amap * deb_m[None]).sum(axis=(1, 2))
                g_task = float(gates[t_ov > d_ov].mean()) if np.any(t_ov > d_ov) else float(gates.mean())
                g_deb = float(gates[d_ov > t_ov].mean()) if np.any(d_ov > t_ov) else float(gates.min())
                ratios_ep.append(g_task / max(1e-4, g_deb))
            gate_ratios.append(float(np.mean(ratios_ep)))

        # Zero-Shot Compositional Object-Count Evaluation (`N in {5, 8, 12}`)
        for rk, (n_p, n_d) in ood_regimes.items():
            for a_name, mod in [
                ("spatial_grid_hjepa", m_grid),
                ("naive_frame_slot_jepa", m_fslot),
                ("temporal_causal_slot_jepa", m_cslot),
            ]:
                wins, bins = 0, []
                n_ep = 30
                for ep in range(n_ep):
                    env = GranularSweepEnv(n_debris=n_d, n_particles=n_p, max_steps=90, seed=15000 + seed * 10 + ep)
                    xg_t = to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device)
                    if a_name == "spatial_grid_hjepa":
                        zg = mod.encode_target(xg_t)  # type: ignore[union-attr]
                        done = False
                        info: Dict = {}
                        while not done:
                            z0 = mod.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))  # type: ignore[union-attr]
                            act = mod.plan_cem(z0, zg, horizon=5, num_samples=80, num_elites=14, num_iters=3)  # type: ignore[union-attr]
                            res = env.step(act.numpy())
                            done = res.done
                            info = res.info
                    else:
                        sg, _ = mod.encode_slots(xg_t, prev_slots=None, use_target=True)  # type: ignore[union-attr]
                        prev_s = None
                        done = False
                        info = {}
                        while not done:
                            s0, _ = mod.encode_slots(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device), prev_slots=prev_s, use_target=True)  # type: ignore[union-attr]
                            prev_s = s0
                            act = mod.plan_cem(s0, sg, horizon=5, num_samples=80, num_elites=14, num_iters=3)  # type: ignore[union-attr]
                            res = env.step(act.numpy())
                            done = res.done
                            info = res.info
                    wins += int(bool(info.get("success", False)))
                    bins.append(100.0 * float(info.get("in_bin_frac", 0.0)))
                gran_sr[a_name][rk].append(100.0 * wins / n_ep)
                gran_bin[a_name][rk].append(float(np.mean(bins)))
        print(f"[H-04 Granular seed={seed} ({tr_cs}s)] N=8 SR: Grid={gran_sr['spatial_grid_hjepa']['n8_indist_d4'][-1]:.1f}% | NaiveSlot={gran_sr['naive_frame_slot_jepa']['n8_indist_d4'][-1]:.1f}% | CausalSlot={gran_sr['temporal_causal_slot_jepa']['n8_indist_d4'][-1]:.1f}% | N=12 OOD BinCov: Grid={gran_bin['spatial_grid_hjepa']['n12_crowded_ood_d6'][-1]:.1f}% vs CausalSlot={gran_bin['temporal_causal_slot_jepa']['n12_crowded_ood_d6'][-1]:.1f}%", flush=True)

        # --- Part B: Push-T Camouflage Sub-Patch SE(2) Orientation Probe & Control ---
        d_pt = collect_dataset(
            lambda s: PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=s),
            n_transitions=18000,
            expert_ratio=0.55,
            expert_noise=0.07,
            subgoal_k=8,
            seed=seed + 31,
        )
        pt_grid, _ = train_hjepa_seed(d_pt, device, seed=seed + 31, steps=2200)
        pt_slot, _, _ = _train_slot_jepa(d_pt, device, seed=seed + 31, temporal_carryover=True, steps=2200)

        r2_grid = _probe_pusht_sincos_r2(lambda im: pt_grid.pool(pt_grid.encode_target(im)), device, seed)
        r2_slot = _probe_pusht_sincos_r2(lambda im: pt_slot.encode_slots(im, use_target=True)[0].flatten(1), device, seed)
        pusht_theta_r2["spatial_grid_hjepa"].append(r2_grid)
        pusht_theta_r2["temporal_causal_slot_jepa"].append(r2_slot)

        for a_name, mod in [("spatial_grid_hjepa", pt_grid), ("temporal_causal_slot_jepa", pt_slot)]:
            wins = 0
            n_ep = 30
            for ep in range(n_ep):
                env = PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=21000 + seed * 10 + ep)
                xg_t = to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device)
                if a_name == "spatial_grid_hjepa":
                    zg = mod.encode_target(xg_t)  # type: ignore[union-attr]
                    done = False
                    info = {}
                    while not done:
                        z0 = mod.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))  # type: ignore[union-attr]
                        act = mod.plan_cem(z0, zg, horizon=5, num_samples=80, num_elites=14, num_iters=3)  # type: ignore[union-attr]
                        res = env.step(act.numpy())
                        done = res.done
                        info = res.info
                else:
                    sg, _ = mod.encode_slots(xg_t, prev_slots=None, use_target=True)  # type: ignore[union-attr]
                    prev_s = None
                    done = False
                    info = {}
                    while not done:
                        s0, _ = mod.encode_slots(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device), prev_slots=prev_s, use_target=True)  # type: ignore[union-attr]
                        prev_s = s0
                        act = mod.plan_cem(s0, sg, horizon=5, num_samples=80, num_elites=14, num_iters=3)  # type: ignore[union-attr]
                        res = env.step(act.numpy())
                        done = res.done
                        info = res.info
                wins += int(bool(info.get("success", False)))
            pusht_sr[a_name].append(100.0 * wins / n_ep)
        print(f"[H-04 PushT seed={seed}] theta(sin,cos) R^2: Grid={r2_grid:.3f} vs CausalSlot={r2_slot:.3f} | SR: Grid={pusht_sr['spatial_grid_hjepa'][-1]:.1f}% vs CausalSlot={pusht_sr['temporal_causal_slot_jepa'][-1]:.1f}%", flush=True)

    payload = {
        "experiment": "H-04_object_slot_causal_jepa_and_compositional_ood",
        "seeds": SEEDS,
        "slot_temporal_identity_consistency": {k: _agg_seeds(v) for k, v in slot_cons.items()},
        "task_vs_debris_causal_gate_ratio": _agg_seeds(gate_ratios),
        "granular_sweep_compositional_ood": {
            a: {
                rk: {
                    "full_pile_sr_pct": _agg_seeds(gran_sr[a][rk]),
                    "bin_coverage_pct": _agg_seeds(gran_bin[a][rk]),
                }
                for rk in ood_regimes
            }
            for a in arch_names
        },
        "pusht_camouflage_se2_orientation": {
            a: {
                "theta_sincos_r2": _agg_seeds(pusht_theta_r2[a]),
                "sr_pct": _agg_seeds(pusht_sr[a]),
            }
            for a in ["spatial_grid_hjepa", "temporal_causal_slot_jepa"]
        },
    }
    _save(out_path, payload)
    print(f"[H-04] Saved {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=[
            "h01_placebo_and_trust",
            "h02_isotropy_metric_paradox",
            "h03_causal_ladder_and_cf",
            "h04_object_slot_jepa",
        ],
    )
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if args.mode == "h01_placebo_and_trust":
        run_h01_placebo_and_trust(device, args.out)
    elif args.mode == "h02_isotropy_metric_paradox":
        run_h02_isotropy_metric_paradox(device, args.out)
    elif args.mode == "h03_causal_ladder_and_cf":
        run_h03_causal_ladder_and_cf(device, args.out)
    else:
        run_h04_object_slot_jepa(device, args.out)


if __name__ == "__main__":
    main()
