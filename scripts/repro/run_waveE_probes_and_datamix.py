"""Wave E (v0.5): Real-Application Community JEPA Probes & Data-Mix Science (4x NVIDIA H200).

Addresses the core question: without 10,000-GPU web pretraining, what do realistic downstream
application micro-worlds and controlled data mixes reveal about JEPA & Latent Space?

Modes (designed to run concurrently on GPUs 0..3):
  --mode p01_pusht_tworoom (GPU 0):
      1. Push-T Contact Manipulation (Clean vs 3 Moving Distractors):
         Standard SIGReg+EMA vs CALI Control-Subspace JEPA; measures Linear Probe R^2,
         Plan-Ranking Kendall tau, Zero-Shot CEM-L2 SR, CALI-Subspace CEM SR, and Policy-Anchored CEM SR.
      2. Two-Room Doorway Bottleneck: exposes Cost-Function Misalignment (Pure CEM-L2 wall trap
         vs Value-Guided CEM vs Policy-Anchored CEM).
  --mode p02_gui_driving (GPU 1):
      1. Closed-Loop Stateful GUI CUA (Clean vs Animated Ad Banner):
         Detached vs Task-Grounded JEPA; Reactive BC vs Pure CEM-L2 vs Safety-Lookahead CEM
         (Task SR, Irreversible Delete-Trap Rate, Stagnant Loop Clicks, Cursor Probe R^2).
      2. Autonomous Driving + Overhead Bridge Occluder:
         Single-Frame (W=1) vs Temporal GRU-JEPA (W=6): Closed-Loop SR & Crash Rate,
         100%-Occluded Car Position/Velocity Linear Probe R^2, and IntPhys-2 VoE Surprise AUROC!
  --mode dm01_behavioral_mix (GPU 2):
      1. 5-Point Behavioral Quality Data-Mix Law: Expert:Play in {0:100, 10:90, 30:70, 70:30, 100:0}
         on Push-T & Two-Room across Pure BC, Zero-Shot CEM-L2, Policy-Anchored CEM + Off-Manifold L1!
      2. Action-Free Passive Video Mix (10% labeled + 90% action-free video via IDM pseudo-actions).
  --mode dm02_multidomain_mix (GPU 3):
      Unified Generalist 3-Domain Mix (Push-T + Stateful GUI CUA + Driving Occluder):
      Specialists vs Skewed 70:15:15 Global-SIGReg vs Balanced 33:33:33 vs Domain-Conditioned
      Generalist (DomainNorm + DomainToken + Per-Domain SIGReg + Temp tau=0.5 resampling).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from latentlab.envs import DrivingOccluderEnv, PushTContactEnv, StatefulGUICUAEnv, TwoRoomWallEnv
from latentlab.models.continuous_jepa import (
    ContinuousActionJEPA,
    ContinuousJEPAConfig,
    epps_pulley_sigreg,
)
from scripts.repro.run_bestpaper_ablations import bootstrap_ci95
from scripts.repro.run_waveA_latent_geometry import latent_geometry_metrics, make_scheduler, ridge_probe_r2


def _probe_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_va: torch.Tensor, y_va: torch.Tensor) -> float:
    if y_tr.ndim == 1:
        return ridge_probe_r2(z_tr, y_tr, z_va, y_va)
    cols = [ridge_probe_r2(z_tr, y_tr[:, c], z_va, y_va[:, c]) for c in range(y_tr.shape[1])]
    return round(float(np.mean(cols)), 4)


def _save(out_path: Path, payload: Dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))


def _pad_action(a: np.ndarray, target_dim: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    if a.shape[0] == target_dim:
        return a
    out = np.zeros((target_dim,), dtype=np.float32)
    out[: a.shape[0]] = a
    return out


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    conc, disc = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if abs(dx) < 1e-9 or abs(dy) < 1e-9:
                continue
            if dx * dy > 0:
                conc += 1
            else:
                disc += 1
    return float((conc - disc) / max(1, conc + disc))


def _auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC (probability impossible surprise > physical surprise)."""
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    diff = p[:, None] - n[None, :]
    wins = float((diff > 0).sum() + 0.5 * (diff == 0).sum())
    return round(wins / max(1.0, float(len(p) * len(n))), 4)


def collect_continuous_dataset(
    env_fn: Callable[[int], object],
    n_transitions: int,
    expert_ratio: float,
    action_dim: int,
    seed: int = 42,
    narrow_expert_noise: float = 0.03,
) -> Dict[str, torch.Tensor]:
    """Collects 3-frame transition windows + episode goal RGB + ground-truth states."""
    rng = np.random.default_rng(seed)
    xs, acts, rews, vals, goals, exps, states = [], [], [], [], [], [], []
    ep_idx = 0
    while len(xs) < n_transitions:
        env = env_fn(seed * 100 + ep_idx)
        ep_idx += 1
        goal_rgb = env.render_goal_rgb(64)
        frames = [env.render_rgb(64)]
        st_list = [env.state_vector()]
        ep_a, ep_r, ep_e = [], [], []
        # Decide at step/episode mix level for clean behavioral coverage
        ep_is_expert = bool(rng.random() < expert_ratio)
        done = False
        while not done:
            raw_d = env.action_dim
            if ep_is_expert:
                # If 100% narrow expert, follow tight manifold; otherwise add mild exploratory jitter
                jit = narrow_expert_noise if expert_ratio >= 0.999 else 0.08
                a_raw = np.clip(env.heuristic_expert_action() + rng.normal(0.0, jit, size=(raw_d,)), -1.0, 1.0)
                is_e = True
            else:
                # Correlated random play / Brownian exploratory actions (realistic play data)
                if ep_a and rng.random() < 0.55:
                    prev_raw = ep_a[-1][:raw_d]
                    a_raw = np.clip(prev_raw + rng.uniform(-0.65, 0.65, size=(raw_d,)), -1.0, 1.0)
                else:
                    a_raw = rng.uniform(-1.0, 1.0, size=(raw_d,))
                is_e = False
            res = env.step(a_raw.astype(np.float32))
            frames.append(res.obs_rgb)
            st_list.append(env.state_vector())
            ep_a.append(_pad_action(a_raw, action_dim))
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
        for t in range(len(ep_a) - 1):
            if len(xs) >= n_transitions:
                break
            xs.append(np.stack([frames[t], frames[t + 1], frames[t + 2]], axis=0))
            acts.append(np.stack([ep_a[t], ep_a[t + 1]], axis=0))
            rews.append([ep_r[t], ep_r[t + 1]])
            vals.append([ret[t], ret[t + 1], ret[t + 2]])
            goals.append(goal_rgb)
            exps.append(ep_e[t])
            states.append(st_list[t])

    return {
        "x_u8": torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3).contiguous(),
        "xg_u8": torch.from_numpy(np.stack(goals)).permute(0, 3, 1, 2).contiguous(),
        "a": torch.from_numpy(np.stack(acts)).float(),
        "r": torch.tensor(rews, dtype=torch.float32),
        "v": torch.tensor(vals, dtype=torch.float32),
        "exp": torch.tensor(exps, dtype=torch.bool),
        "state": torch.from_numpy(np.stack(states)).float(),
    }


def train_continuous_jepa(
    data: Dict[str, torch.Tensor],
    device: torch.device,
    action_dim: int,
    steps: int = 2400,
    cali_weight: float = 0.0,
    task_grounded: bool = False,
    has_action_mask: Optional[torch.Tensor] = None,
    lr: float = 8e-4,
) -> Tuple[ContinuousActionJEPA, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = ContinuousJEPAConfig(action_dim=action_dim, latent_dim=256, ctrl_dim=48, n_layers=4, n_heads=8)
    model = ContinuousActionJEPA(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, steps, 0.10)

    x_gpu = data["x_u8"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    e_gpu = data["exp"].to(device)
    ha_gpu = has_action_mask.to(device) if has_action_mask is not None else None
    n = x_gpu.shape[0]

    t0 = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(0, n, (128,), device=device)
        xb = x_gpu[idx].float().div_(255.0)
        xgb = xg_gpu[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.compute_loss(
                xb,
                a_gpu[idx],
                r_gpu[idx],
                v_gpu[idx],
                xgb,
                is_expert=e_gpu[idx],
                has_action=None if ha_gpu is None else ha_gpu[idx],
                cali_weight=cali_weight,
                task_grounded=task_grounded,
            )
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_ema()
    model.eval()
    return model, round(time.perf_counter() - t0, 1)


@torch.no_grad()
def eval_closed_loop_env(
    model: ContinuousActionJEPA,
    env_fn: Callable[[int], object],
    device: torch.device,
    planner: str,
    n_episodes: int = 40,
    horizon: int = 5,
    domain_id: Optional[int] = None,
) -> Dict:
    succ, covs, traps, loops, lats = [], [], [], [], []
    for ep in range(n_episodes):
        env = env_fn(70000 + ep * 31)
        xg = torch.from_numpy(env.render_goal_rgb(64)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        dom_1 = (
            torch.tensor([domain_id], dtype=torch.long, device=device)
            if (domain_id is not None and model.cfg.num_domains > 1)
            else None
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zg = model.encode_target(xg, domain_ids=dom_1)
        done = False
        last_info: Dict = {}
        while not done:
            xc = torch.from_numpy(env.render_rgb(64)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.encode(xc, domain_ids=dom_1)
                if planner == "bc":
                    act = model.predict_policy(z0, zg)[0].float().cpu().numpy()
                else:
                    act = model.plan_cem(
                        z0, zg, horizon=horizon, num_samples=96, num_elites=16, num_iters=3,
                        mode=planner, domain_id=domain_id,
                    ).numpy()
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - tp0) * 1000.0)
            res = env.step(act[: env.action_dim])
            done = res.done
            last_info = res.info
        succ.append(100.0 if last_info.get("success", False) else 0.0)
        if "coverage" in last_info:
            covs.append(float(last_info["coverage"]))
        if "trapped" in last_info:
            traps.append(100.0 if last_info["trapped"] else 0.0)
            loops.append(float(last_info.get("stagnant_clicks", 0)))
    arr = np.array(succ, dtype=np.float64)
    out: Dict = {
        "sr_pct": round(float(arr.mean()), 1),
        "sr_ci95": round(bootstrap_ci95(arr), 1),
        "ms_per_step": round(float(np.mean(lats)), 2),
    }
    if covs:
        out["coverage_mean"] = round(float(np.mean(covs)), 3)
    if traps:
        out["trap_rate_pct"] = round(float(np.mean(traps)), 1)
        out["stagnant_clicks_mean"] = round(float(np.mean(loops)), 2)
    return out


# ===========================================================================
# MODE 1 (GPU 0): P-01 Push-T (Clean vs Distractors + CALI) & Two-Room Bottleneck
# ===========================================================================
@torch.no_grad()
def _pusht_plan_ranking_tau(
    model: ContinuousActionJEPA,
    device: torch.device,
    n_distractors: int,
    use_cali_subspace: bool,
) -> float:
    """Measures Kendall tau between latent goal cost and true physical pose error across 8 candidate plans."""
    rng = np.random.default_rng(12345)
    taus = []
    for i in range(60):
        base_seed = 81000 + i
        env0 = PushTContactEnv(n_distractors=n_distractors, seed=base_seed)
        xc = torch.from_numpy(env0.render_rgb(64)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        xg = torch.from_numpy(env0.render_goal_rgb(64)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0 = model.encode(xc)
            zg = model.encode_target(xg)

        lat_costs, true_errs = [], []
        for k in range(8):
            env_k = PushTContactEnv(n_distractors=n_distractors, seed=base_seed)
            zc = z0
            noise_scale = k / 7.0  # k=0 pure expert -> k=7 pure random
            for _ in range(6):
                a_exp = env_k.heuristic_expert_action()
                a_rnd = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
                ak = np.clip((1.0 - noise_scale) * a_exp + noise_scale * a_rnd, -1.0, 1.0).astype(np.float32)
                env_k.step(ak)
                at = torch.from_numpy(ak).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zc = model.predict_next(zc, at)
            pos_e, ang_e, _, _ = env_k.pose_metrics()
            true_errs.append(pos_e + 0.25 * ang_e)
            if use_cali_subspace:
                c_pred = model.project_controllable(zc).float()
                c_goal = model.project_controllable(zg).float()
                lat_costs.append(float((c_pred - c_goal).pow(2).mean().item()))
            else:
                lat_costs.append(float((zc.float() - zg.float()).pow(2).mean().item()))
        taus.append(_kendall_tau(np.array(lat_costs), np.array(true_errs)))
    return round(float(np.mean(taus)), 4)


def run_p01_pusht_tworoom(device: torch.device, out_path: Path) -> None:
    state: Dict = {"experiment": "P-01_pusht_distractors_cali_and_tworoom"}
    pusht_rows = []

    for n_dist in [0, 3]:
        env_tag = "clean" if n_dist == 0 else "moving_distractors_3"
        print(f"[P-01 Push-T {env_tag}] Collecting 20,000 transitions (50:50 expert:play)...", flush=True)
        env_fn = lambda s, nd=n_dist: PushTContactEnv(n_distractors=nd, seed=s)  # noqa: E731
        data = collect_continuous_dataset(env_fn, n_transitions=20000, expert_ratio=0.50, action_dim=2, seed=42 + n_dist)
        val_data = collect_continuous_dataset(env_fn, n_transitions=600, expert_ratio=0.40, action_dim=2, seed=999 + n_dist)
        xv = val_data["x_u8"][:, 0].float().to(device) / 255.0
        sv = val_data["state"].to(device)

        for variant, cali_w, tg in [
            ("std_sigreg_ema", 0.0, False),
            ("cali_subspace_jepa", 1.0, False),
        ]:
            model, tr_s = train_continuous_jepa(data, device, action_dim=2, steps=2400, cali_weight=cali_w, task_grounded=tg)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zv = model.encode(xv)
                geom = latent_geometry_metrics(zv)
                zp = model.pool(zv).float()
                r2_pusher = _probe_r2(zp[:420], sv[:420, 0:2], zp[420:], sv[420:, 0:2])
                r2_block_xy = _probe_r2(zp[:420], sv[:420, 2:4], zp[420:], sv[420:, 2:4])
                r2_block_ang = _probe_r2(zp[:420], sv[:420, 4:6], zp[420:], sv[420:, 4:6])
                if cali_w > 0:
                    cp = model.project_controllable(zv).float()
                    r2_ctrl_block = _probe_r2(cp[:420], sv[:420, 2:4], cp[420:], sv[420:, 2:4])
                else:
                    r2_ctrl_block = None

            tau_full = _pusht_plan_ranking_tau(model, device, n_dist, use_cali_subspace=False)
            tau_cali = _pusht_plan_ranking_tau(model, device, n_dist, use_cali_subspace=True) if cali_w > 0 else None

            res_l2 = eval_closed_loop_env(model, env_fn, device, planner="pure_l2", n_episodes=40, horizon=5)
            res_cali = (
                eval_closed_loop_env(model, env_fn, device, planner="cali_subspace", n_episodes=40, horizon=5)
                if cali_w > 0
                else None
            )
            res_pol = eval_closed_loop_env(model, env_fn, device, planner="policy_anchored", n_episodes=40, horizon=5)
            res_bc = eval_closed_loop_env(model, env_fn, device, planner="bc", n_episodes=40, horizon=5)

            rec = {
                "env": env_tag,
                "n_distractors": n_dist,
                "variant": variant,
                "train_time_s": tr_s,
                "geom": geom,
                "probe_r2_pusher_xy": r2_pusher,
                "probe_r2_block_xy": r2_block_xy,
                "probe_r2_block_sincos": r2_block_ang,
                "probe_r2_cali_block_xy": r2_ctrl_block,
                "plan_rank_kendall_tau_full_z": tau_full,
                "plan_rank_kendall_tau_cali_z": tau_cali,
                "bc_reactive": res_bc,
                "cem_pure_l2": res_l2,
                "cem_cali_subspace": res_cali,
                "cem_policy_anchored": res_pol,
            }
            pusht_rows.append(rec)
            print(f"[P-01 Push-T {env_tag} | {variant}] {json.dumps(rec)}", flush=True)
            state["pusht_results"] = pusht_rows
            _save(out_path, state)

    # Part 2: Two-Room Doorway Bottleneck (Cost-Function Misalignment)
    print("[P-01 Two-Room] Collecting 18,000 transitions (40:60 expert:play)...", flush=True)
    tr_fn = lambda s: TwoRoomWallEnv(seed=s)  # noqa: E731
    tr_data = collect_continuous_dataset(tr_fn, n_transitions=18000, expert_ratio=0.40, action_dim=2, seed=77)
    tr_val = collect_continuous_dataset(tr_fn, n_transitions=600, expert_ratio=0.30, action_dim=2, seed=888)
    m_tr, tr_s = train_continuous_jepa(tr_data, device, action_dim=2, steps=2000, cali_weight=0.0, task_grounded=False)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        zv = m_tr.encode(tr_val["x_u8"][:, 0].float().to(device) / 255.0)
        zp = m_tr.pool(zv).float()
        sv = tr_val["state"].to(device)
        r2_agent = _probe_r2(zp[:420], sv[:420, 0:2], zp[420:], sv[420:, 0:2])
        r2_door = _probe_r2(zp[:420], sv[:420, 2], zp[420:], sv[420:, 2])

    tworoom_rec = {
        "train_time_s": tr_s,
        "probe_r2_agent_xy": r2_agent,
        "probe_r2_door_x": r2_door,
        "cem_pure_l2": eval_closed_loop_env(m_tr, tr_fn, device, planner="pure_l2", n_episodes=50, horizon=6),
        "cem_value_guided": eval_closed_loop_env(m_tr, tr_fn, device, planner="value_l2", n_episodes=50, horizon=6),
        "cem_policy_anchored": eval_closed_loop_env(m_tr, tr_fn, device, planner="policy_anchored", n_episodes=50, horizon=6),
        "bc_reactive": eval_closed_loop_env(m_tr, tr_fn, device, planner="bc", n_episodes=50, horizon=6),
    }
    print(f"[P-01 Two-Room] {json.dumps(tworoom_rec)}", flush=True)
    state["tworoom_cost_misalignment"] = tworoom_rec
    _save(out_path, state)


# ===========================================================================
# MODE 2 (GPU 1): P-02 Closed-Loop Stateful GUI CUA & Driving Occluder (IntPhys-2 VoE)
# ===========================================================================
def _run_temporal_driving_probe(device: torch.device) -> List[Dict]:
    """Compares Single-Frame (W=1) vs Temporal GRU-JEPA (W=6) on Driving + Bridge Occluder."""
    print("[P-02 Driving+Occluder] Collecting 460 full episodes for W=6 temporal windows...", flush=True)
    rng = np.random.default_rng(42)
    max_w = 6
    ep_f_list, ep_a_list, refs = [], [], []
    rews_all, vals_all, exps_all, states_all, occ_mask_all = [], [], [], [], []
    goal_rgb_ref = DrivingOccluderEnv(seed=0).render_goal_rgb(64)

    for ep in range(460):
        env = DrivingOccluderEnv(enable_occluder=True, seed=4000 + ep)
        fs = [env.render_rgb(64)]
        sts = [env.state_vector()]
        occs = [env.is_car1_occluded()]
        acts, rews, exps = [], [], []
        use_exp = bool(rng.random() < 0.60)
        done = False
        while not done:
            if use_exp and rng.random() < 0.85:
                a = np.clip(env.heuristic_expert_action() + rng.normal(0, 0.06, size=(2,)), -1.0, 1.0).astype(np.float32)
                ie = True
            else:
                a = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
                ie = False
            res = env.step(a)
            fs.append(res.obs_rgb)
            sts.append(env.state_vector())
            occs.append(env.is_car1_occluded())
            acts.append(a)
            rews.append(float(res.reward))
            exps.append(ie)
            done = res.done
        if len(acts) < 2:
            continue
        ret = np.zeros(len(fs), dtype=np.float32)
        g = 0.0
        for t in range(len(rews) - 1, -1, -1):
            g = rews[t] + 0.94 * g
            ret[t] = g
        ei = len(ep_f_list)
        ep_f_list.append(torch.from_numpy(np.stack(fs)).permute(0, 3, 1, 2).contiguous())
        ep_a_list.append(torch.from_numpy(np.stack(acts)).float())
        for t in range(len(acts) - 1):
            refs.append((ei, t))
            rews_all.append(rews[t])
            vals_all.append(ret[t])
            exps_all.append(exps[t])
            states_all.append(sts[t])
            occ_mask_all.append(occs[t])

    f_off, a_off, cf, ca = [], [], 0, 0
    for ef, ea in zip(ep_f_list, ep_a_list):
        f_off.append(cf)
        a_off.append(ca)
        cf += ef.shape[0]
        ca += ea.shape[0]
    all_f = torch.cat(ep_f_list, dim=0).to(device)
    all_a = torch.cat(ep_a_list, dim=0).to(device)

    n_tot = len(refs)
    fi_tbl = np.zeros((n_tot, max_w + 1), dtype=np.int64)
    ai_tbl = np.zeros((n_tot, max_w), dtype=np.int64)
    for si, (ei, t) in enumerate(refs):
        fo, ao = f_off[ei], a_off[ei]
        for k in range(max_w + 1):
            fi_tbl[si, k] = fo + max(0, t - max_w + 1 + k)
        for k in range(max_w):
            ai_tbl[si, k] = ao + max(0, t - max_w + 1 + k)
    fi_gpu = torch.from_numpy(fi_tbl).to(device)
    ai_gpu = torch.from_numpy(ai_tbl).to(device)
    r_gpu = torch.tensor(rews_all, dtype=torch.float32, device=device)
    v_gpu = torch.tensor(vals_all, dtype=torch.float32, device=device)
    e_gpu = torch.tensor(exps_all, dtype=torch.bool, device=device)
    st_gpu = torch.from_numpy(np.stack(states_all)).float().to(device)
    occ_gpu = torch.tensor(occ_mask_all, dtype=torch.bool, device=device)
    xg_1 = torch.from_numpy(goal_rgb_ref).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

    # Pre-generate 100 matched IntPhys-2 VoE physical vs impossible vanish clips
    voe_phys, voe_imp, voe_acts = [], [], []
    env_voe = DrivingOccluderEnv(enable_occluder=True, seed=0)
    for vi in range(100):
        pf, imf, va = env_voe.generate_voe_pair(seed=91000 + vi)
        voe_phys.append(pf)
        voe_imp.append(imf)
        voe_acts.append(va)
    vp_t = torch.from_numpy(np.stack(voe_phys)).permute(0, 1, 4, 2, 3).float().to(device) / 255.0  # (100, 8, 3, 64, 64)
    vi_t = torch.from_numpy(np.stack(voe_imp)).permute(0, 1, 4, 2, 3).float().to(device) / 255.0
    va_t = torch.from_numpy(np.stack(voe_acts)).float().to(device)  # (100, 7, 2)

    out_rows = []
    steps = 2200
    symlog = lambda y: torch.sign(y) * torch.log1p(y.abs())  # noqa: E731

    for tag, w_ctx, use_gru in [("single_frame_w1", 1, False), ("temporal_gru_w6", 6, True)]:
        torch.manual_seed(42)
        np.random.seed(42)
        cfg = ContinuousJEPAConfig(action_dim=2, latent_dim=256, n_layers=4, n_heads=8, temporal_gru=use_gru)
        model = ContinuousActionJEPA(cfg).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
        sched = make_scheduler(opt, steps, 0.10)
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = torch.randint(0, n_tot, (128,), device=device)
            f_cur = all_f[fi_gpu[idx, max_w - w_ctx : max_w]].float().div_(255.0)
            f_nxt = all_f[fi_gpu[idx, max_w + 1 - w_ctx : max_w + 1]].float().div_(255.0)
            pa_cur = all_a[ai_gpu[idx, max_w - w_ctx : max_w - 1]] if w_ctx > 1 else None
            pa_nxt = all_a[ai_gpu[idx, max_w + 1 - w_ctx : max_w]] if w_ctx > 1 else None
            a_t = all_a[ai_gpu[idx, max_w - 1]]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.encode_sequence(f_cur, prev_actions=pa_cur, use_target=False)
                with torch.no_grad():
                    z1_t = model.encode_sequence(f_nxt, prev_actions=pa_nxt, use_target=True)
                    zg_t = model.encode_target(xg_1.expand(128, -1, -1, -1))
                z1_p = model.predict_next(z0, a_t)
                l_jepa = F.smooth_l1_loss(z1_p.float(), z1_t.float())
                l_sig = epps_pulley_sigreg(z0)
                l_idm = F.smooth_l1_loss(model.predict_idm(z0, z1_t).float(), a_t.float())
                em = e_gpu[idx]
                l_pol = (
                    F.smooth_l1_loss(model.predict_policy(z0[em], zg_t[em]).float(), a_t[em].float())
                    if bool(em.any().item())
                    else l_jepa.new_tensor(0.0)
                )
                l_val = F.smooth_l1_loss(model.predict_value(z0, zg_t).float(), symlog(v_gpu[idx]))
                l_rew = F.smooth_l1_loss(model.predict_reward(z0, a_t).float(), symlog(r_gpu[idx]))
                loss = l_jepa + 0.10 * l_sig + 0.50 * l_idm + 0.65 * l_pol + 0.40 * l_val + 0.30 * l_rew
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema()
        tr_s = round(time.perf_counter() - t0, 1)
        model.eval()

        # 1. Occluded Object Permanence Linear Probe (ONLY on frames where car1 is 100% hidden under bridge!)
        occ_indices = torch.where(occ_gpu)[0]
        perm = occ_indices[torch.randperm(len(occ_indices), generator=torch.Generator().manual_seed(77))[:900]]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f_occ = all_f[fi_gpu[perm, max_w - w_ctx : max_w]].float().div_(255.0)
            pa_occ = all_a[ai_gpu[perm, max_w - w_ctx : max_w - 1]] if w_ctx > 1 else None
            z_occ = model.pool(model.encode_sequence(f_occ, prev_actions=pa_occ)).float()
            y_car1_x = st_gpu[perm, 3]
            y_car1_v = st_gpu[perm, 4]
            r2_occ_x = ridge_probe_r2(z_occ[:630], y_car1_x[:630], z_occ[630:], y_car1_x[630:])
            r2_occ_v = ridge_probe_r2(z_occ[:630], y_car1_v[:630], z_occ[630:], y_car1_v[630:])

        # 2. IntPhys-2 Violation-of-Expectation (VoE) Surprise AUROC at emergence frame t=7
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f_hist = vp_t[:, 7 - w_ctx : 7]  # identical up to t=6 (under bridge!)
            pa_hist = va_t[:, 7 - w_ctx : 6] if w_ctx > 1 else None
            z6 = model.encode_sequence(f_hist, prev_actions=pa_hist)
            z7_pred = model.predict_next(z6, va_t[:, 6]).float()

            # Compare predicted latent z7_pred against actual observed physical vs impossible emergence!
            z7_phys = model.encode_sequence(vp_t[:, 8 - w_ctx : 8], prev_actions=va_t[:, 8 - w_ctx : 7] if w_ctx > 1 else None, use_target=True).float()
            z7_imp = model.encode_sequence(vi_t[:, 8 - w_ctx : 8], prev_actions=va_t[:, 8 - w_ctx : 7] if w_ctx > 1 else None, use_target=True).float()
            surp_phys = (z7_pred - z7_phys).abs().mean(dim=(1, 2)).cpu().numpy()
            surp_imp = (z7_pred - z7_imp).abs().mean(dim=(1, 2)).cpu().numpy()
            voe_auroc = _auroc(surp_imp, surp_phys)
            surp_ratio = round(float(surp_imp.mean() / max(1e-6, surp_phys.mean())), 3)

        # 3. Closed-loop 50 unseen intersection crossings
        sr_l, cr_l, ms_l = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zg = model.encode_target(xg_1)
        for ep in range(50):
            env = DrivingOccluderEnv(enable_occluder=True, seed=62000 + ep * 19)
            f_buf = [env.render_rgb(64)] * w_ctx
            a_buf = [np.zeros(2, dtype=np.float32)] * max(0, w_ctx - 1)
            done = False
            info_last: Dict = {}
            while not done:
                ft = torch.from_numpy(np.stack(f_buf)).permute(0, 3, 1, 2).unsqueeze(0).float().to(device) / 255.0
                at_h = torch.from_numpy(np.stack(a_buf)).unsqueeze(0).float().to(device) if w_ctx > 1 else None
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = model.encode_sequence(ft, prev_actions=at_h)
                    act = model.plan_cem(z0, zg, horizon=5, num_samples=80, num_elites=14, num_iters=3, mode="policy_anchored").numpy()
                torch.cuda.synchronize()
                ms_l.append((time.perf_counter() - tp0) * 1000.0)
                res = env.step(act)
                f_buf = f_buf[1:] + [res.obs_rgb]
                if w_ctx > 1:
                    a_buf = a_buf[1:] + [act]
                done = res.done
                info_last = res.info
            sr_l.append(100.0 if info_last.get("success", False) else 0.0)
            cr_l.append(100.0 if info_last.get("crashed", False) else 0.0)

        arr_sr = np.array(sr_l, dtype=np.float64)
        rec = {
            "tag": tag,
            "context_frames": w_ctx,
            "train_time_s": tr_s,
            "occluded_car_x_probe_r2": r2_occ_x,
            "occluded_car_v_probe_r2": r2_occ_v,
            "voe_surprise_auroc": voe_auroc,
            "voe_surprise_ratio_imp_over_phys": surp_ratio,
            "closed_loop_sr_pct": round(float(arr_sr.mean()), 1),
            "closed_loop_sr_ci95": round(bootstrap_ci95(arr_sr), 1),
            "crash_rate_pct": round(float(np.mean(cr_l)), 1),
            "ms_per_step": round(float(np.mean(ms_l)), 2),
        }
        out_rows.append(rec)
        print(f"[P-02 Driving {tag}] {json.dumps(rec)}", flush=True)
    return out_rows


def run_p02_gui_driving(device: torch.device, out_path: Path) -> None:
    state: Dict = {"experiment": "P-02_stateful_gui_cua_and_driving_occluder_voe"}
    gui_rows = []
    for ad_dist in [False, True]:
        tag_env = "gui_clean" if not ad_dist else "gui_animated_ad_distractor"
        print(f"[P-02 {tag_env}] Collecting 18,000 GUI transitions (50:50 expert:play)...", flush=True)
        env_fn = lambda s, ad=ad_dist: StatefulGUICUAEnv(ad_distractor=ad, seed=s)  # noqa: E731
        data = collect_continuous_dataset(env_fn, n_transitions=18000, expert_ratio=0.50, action_dim=3, seed=55 + int(ad_dist))
        val_d = collect_continuous_dataset(env_fn, n_transitions=600, expert_ratio=0.40, action_dim=3, seed=777 + int(ad_dist))
        xv = val_d["x_u8"][:, 0].float().to(device) / 255.0
        sv = val_d["state"].to(device)

        for variant, tg, cali_w in [
            ("detached_jepa", False, 0.0),
            ("task_grounded_cali_jepa", True, 0.8),
        ]:
            model, tr_s = train_continuous_jepa(data, device, action_dim=3, steps=2200, cali_weight=cali_w, task_grounded=tg)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zp = model.pool(model.encode(xv)).float()
                r2_cursor = _probe_r2(zp[:420], sv[:420, 0:2], zp[420:], sv[420:, 0:2])
                r2_widgets = _probe_r2(zp[:420], sv[:420, 2:4], zp[420:], sv[420:, 2:4])

            rec = {
                "env": tag_env,
                "ad_distractor": ad_dist,
                "variant": variant,
                "train_time_s": tr_s,
                "probe_r2_cursor_xy": r2_cursor,
                "probe_r2_ui_toggle_state": r2_widgets,
                "bc_reactive": eval_closed_loop_env(model, env_fn, device, planner="bc", n_episodes=50, horizon=4),
                "cem_pure_l2": eval_closed_loop_env(model, env_fn, device, planner="pure_l2", n_episodes=50, horizon=4),
                "cem_safety_lookahead": eval_closed_loop_env(model, env_fn, device, planner="policy_anchored", n_episodes=50, horizon=4),
            }
            gui_rows.append(rec)
            print(f"[P-02 {tag_env} | {variant}] {json.dumps(rec)}", flush=True)
            state["stateful_gui_cua"] = gui_rows
            _save(out_path, state)

    state["driving_occluder_and_voe"] = _run_temporal_driving_probe(device)
    _save(out_path, state)


# ===========================================================================
# MODE 3 (GPU 2): DM-01 Behavioral Quality Mix & Action-Free Passive Video Mix
# ===========================================================================
def run_dm01_behavioral_mix(device: torch.device, out_path: Path) -> None:
    state: Dict = {"experiment": "DM-01_behavioral_quality_and_passive_video_mix"}
    pusht_fn = lambda s: PushTContactEnv(n_distractors=0, seed=s)  # noqa: E731

    # Shared unseen exploratory test set to measure OFF-MANIFOLD dynamics hallucination!
    ood_play = collect_continuous_dataset(pusht_fn, n_transitions=800, expert_ratio=0.0, action_dim=2, seed=5555)
    xo_gpu = ood_play["x_u8"].float().to(device) / 255.0
    ao_gpu = ood_play["a"].to(device)

    ratios = [
        ("exp0_play100", 0.00),
        ("exp10_play90", 0.10),
        ("exp30_play70", 0.30),
        ("exp70_play30", 0.70),
        ("exp100_narrow0", 1.00),
    ]
    mix_rows = []
    for tag, r_exp in ratios:
        print(f"[DM-01 Push-T Mix {tag}] Collecting 20,000 transitions (expert_ratio={r_exp})...", flush=True)
        data = collect_continuous_dataset(
            pusht_fn, n_transitions=20000, expert_ratio=r_exp, action_dim=2, seed=200 + int(r_exp * 100),
            narrow_expert_noise=0.015,
        )
        model, tr_s = train_continuous_jepa(data, device, action_dim=2, steps=2200, cali_weight=0.5, task_grounded=False)

        # Measure 2-step normalized counterfactual dynamics error on unseen exploratory states!
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0 = model.encode(xo_gpu[:, 0])
            z2_t = model.encode_target(xo_gpu[:, 2])
            z1_p = model.predict_next(z0, ao_gpu[:, 0])
            z2_p = model.predict_next(z1_p, ao_gpu[:, 1])
            scale = z2_t.float().std().clamp(min=1e-4)
            ood_norm_l1 = float(((z2_p.float() - z2_t.float()).abs().mean() / scale).item())
            copy_norm_l1 = float(((z0.float() - z2_t.float()).abs().mean() / scale).item())
            ood_gain2_pct = round(100.0 * (1.0 - ood_norm_l1 / max(1e-6, copy_norm_l1)), 2)

        rec = {
            "tag": tag,
            "expert_ratio": r_exp,
            "train_time_s": tr_s,
            "ood_exploratory_2step_gain_pct": ood_gain2_pct,
            "ood_norm_l1": round(ood_norm_l1, 4),
            "bc_reactive": eval_closed_loop_env(model, pusht_fn, device, planner="bc", n_episodes=35, horizon=5),
            "cem_pure_l2": eval_closed_loop_env(model, pusht_fn, device, planner="pure_l2", n_episodes=35, horizon=5),
            "cem_policy_anchored": eval_closed_loop_env(model, pusht_fn, device, planner="policy_anchored", n_episodes=35, horizon=5),
        }
        mix_rows.append(rec)
        print(f"[DM-01 Mix {tag}] {json.dumps(rec)}", flush=True)
        state["pusht_behavioral_mix"] = mix_rows
        _save(out_path, state)

    # Part 2: Action-Free Passive Video Mix (10% Action-Labeled + 90% Action-Free Passive Video)
    print("[DM-01 Passive Video Mix] Running 10% labeled vs +90% passive video IDM pseudo-labeling...", flush=True)
    full_pool = collect_continuous_dataset(pusht_fn, n_transitions=20000, expert_ratio=0.35, action_dim=2, seed=909)
    small_10 = {k: v[:2000].clone() for k, v in full_pool.items()}
    mask_10 = torch.zeros(20000, dtype=torch.bool)
    mask_10[:2000] = True

    passive_rows = []
    for p_tag, d_sub, ha_mask in [
        ("labeled_10pct_only_2k", small_10, None),
        ("labeled_10pct_plus_90pct_passive_idm_pseudo_20k", full_pool, mask_10),
        ("oracle_100pct_labeled_20k", full_pool, None),
    ]:
        m_p, tr_s = train_continuous_jepa(
            d_sub, device, action_dim=2, steps=2200, cali_weight=0.5, has_action_mask=ha_mask,
        )
        # Check IDM action recovery MAE on unseen transitions
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0 = m_p.encode(xo_gpu[:400, 0])
            z1 = m_p.encode_target(xo_gpu[:400, 1])
            a_hat = m_p.predict_idm(z0, z1).float()
            idm_mae = round(float(F.l1_loss(a_hat, ao_gpu[:400, 0].float()).item()), 4)

        rec = {
            "tag": p_tag,
            "train_time_s": tr_s,
            "unseen_idm_mae": idm_mae,
            "cem_pure_l2": eval_closed_loop_env(m_p, pusht_fn, device, planner="pure_l2", n_episodes=35, horizon=5),
            "cem_policy_anchored": eval_closed_loop_env(m_p, pusht_fn, device, planner="policy_anchored", n_episodes=35, horizon=5),
        }
        passive_rows.append(rec)
        print(f"[DM-01 Passive {p_tag}] {json.dumps(rec)}", flush=True)
        state["passive_video_semi_supervised_mix"] = passive_rows
        _save(out_path, state)


# ===========================================================================
# MODE 4 (GPU 3): DM-02 Multi-Domain Generalist Data Mix & Negative-Transfer Fix
# ===========================================================================
def run_dm02_multidomain_mix(device: torch.device, out_path: Path) -> None:
    state: Dict = {"experiment": "DM-02_multidomain_generalist_interference_and_fix"}
    fns = {
        0: ("pusht_dist", lambda s: PushTContactEnv(n_distractors=2, seed=s)),
        1: ("gui_cua", lambda s: StatefulGUICUAEnv(ad_distractor=False, seed=s)),
        2: ("driving", lambda s: DrivingOccluderEnv(enable_occluder=False, seed=s)),
    }
    print("[DM-02] Collecting 3 domain pools (Push-T, GUI CUA, Driving)...", flush=True)
    pools = {}
    vals = {}
    for did, (dname, fn) in fns.items():
        # Driving has 2.5x larger raw pool to reflect realistic video-heavy skewed mixes (70:15:15)
        n_tr = 21000 if did == 2 else 9000
        pools[did] = collect_continuous_dataset(fn, n_transitions=n_tr, expert_ratio=0.50, action_dim=3, seed=300 + did)
        vals[did] = collect_continuous_dataset(fn, n_transitions=500, expert_ratio=0.40, action_dim=3, seed=1300 + did)

    # 1. Train 3 Single-Domain Specialists (matched steps per domain = 1600)
    spec_res = {}
    for did, (dname, fn) in fns.items():
        m_s, tr_s = train_continuous_jepa(
            pools[did], device, action_dim=3, steps=1800, cali_weight=0.5, task_grounded=(did == 1),
        )
        xv = vals[did]["x_u8"][:, 0].float().to(device) / 255.0
        sv = vals[did]["state"].to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zv = m_s.encode(xv)
            geom = latent_geometry_metrics(zv)
            zp = m_s.pool(zv).float()
            r2 = _probe_r2(zp[:350], sv[:350, :2], zp[350:], sv[350:, :2])
        ev = eval_closed_loop_env(m_s, fn, device, planner="policy_anchored", n_episodes=35, horizon=4)
        spec_res[dname] = {"train_time_s": tr_s, "erank": geom["erank"], "mean_std": geom["mean_std"], "probe_r2_xy": r2, **ev}
    print(f"[DM-02 Specialists] {json.dumps(spec_res)}", flush=True)
    state["specialists"] = spec_res
    _save(out_path, state)

    # Move pools to GPU for fast multi-domain batching
    gpu_pools = {
        did: {k: v.to(device) for k, v in pools[did].items() if k != "state"}
        for did in fns
    }

    regimes = [
        {"tag": "skewed_15_15_70_naive_global_sigreg", "probs": [0.15, 0.15, 0.70], "dom_cond": False, "dom_sig": False},
        {"tag": "uniform_33_33_33_naive_global_sigreg", "probs": [0.333, 0.333, 0.334], "dom_cond": False, "dom_sig": False},
        {"tag": "skewed_15_15_70_domain_cond_and_sigreg", "probs": [0.15, 0.15, 0.70], "dom_cond": True, "dom_sig": True},
        # Temperature tau=0.5 reweighting of (0.15, 0.15, 0.70) -> sqrt -> (0.24, 0.24, 0.52)!
        {"tag": "temp05_24_24_52_domain_cond_and_sigreg", "probs": [0.24, 0.24, 0.52], "dom_cond": True, "dom_sig": True},
    ]

    gen_rows = []
    steps = 3000
    for reg in regimes:
        torch.manual_seed(42)
        np.random.seed(42)
        cfg = ContinuousJEPAConfig(
            action_dim=3, latent_dim=256, ctrl_dim=48, n_layers=4, n_heads=8,
            num_domains=3 if reg["dom_cond"] else 1,
        )
        model = ContinuousActionJEPA(cfg).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
        sched = make_scheduler(opt, steps, 0.10)
        p_vec = torch.tensor(reg["probs"], dtype=torch.float32, device=device)

        t0 = time.perf_counter()
        for _ in range(steps):
            d_sample = torch.multinomial(p_vec, num_samples=128, replacement=True)
            xb_l, xgb_l, ab_l, rb_l, vb_l, eb_l, dom_l = [], [], [], [], [], [], []
            for did in range(3):
                cnt = int((d_sample == did).sum().item())
                if cnt == 0:
                    continue
                gp = gpu_pools[did]
                idx = torch.randint(0, gp["x_u8"].shape[0], (cnt,), device=device)
                xb_l.append(gp["x_u8"][idx].float().div_(255.0))
                xgb_l.append(gp["xg_u8"][idx].float().div_(255.0))
                ab_l.append(gp["a"][idx])
                rb_l.append(gp["r"][idx])
                vb_l.append(gp["v"][idx])
                eb_l.append(gp["exp"][idx])
                dom_l.append(torch.full((cnt,), did, dtype=torch.long, device=device))

            xb = torch.cat(xb_l, dim=0)
            xgb = torch.cat(xgb_l, dim=0)
            ab = torch.cat(ab_l, dim=0)
            rb = torch.cat(rb_l, dim=0)
            vb = torch.cat(vb_l, dim=0)
            eb = torch.cat(eb_l, dim=0)
            dom_ids = torch.cat(dom_l, dim=0) if reg["dom_cond"] else None
            sig_dom = torch.cat(dom_l, dim=0) if reg["dom_sig"] else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Task-grounded helps static GUI clicks without hurting multi-domain when normalized
                loss, _ = model.compute_loss(
                    xb, ab, rb, vb, xgb,
                    is_expert=eb,
                    domain_ids=dom_ids,
                    use_domain_sigreg=reg["dom_sig"],
                    cali_weight=0.5,
                    task_grounded=True,
                )
                if reg["dom_sig"] and (not reg["dom_cond"]):
                    loss = loss + 0.0 * sig_dom.sum().float()
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema()
        tr_s = round(time.perf_counter() - t0, 1)
        model.eval()

        dom_evals = {}
        sr_list = []
        for did, (dname, fn) in fns.items():
            xv = vals[did]["x_u8"][:, 0].float().to(device) / 255.0
            sv = vals[did]["state"].to(device)
            d_t = torch.full((xv.shape[0],), did, dtype=torch.long, device=device) if reg["dom_cond"] else None
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zv = model.encode(xv, domain_ids=d_t)
                geom = latent_geometry_metrics(zv)
                zp = model.pool(zv).float()
                r2 = _probe_r2(zp[:350], sv[:350, :2], zp[350:], sv[350:, :2])
            ev = eval_closed_loop_env(
                model, fn, device, planner="policy_anchored", n_episodes=35, horizon=4,
                domain_id=did if reg["dom_cond"] else None,
            )
            dom_evals[dname] = {"erank": geom["erank"], "mean_std": geom["mean_std"], "probe_r2_xy": r2, **ev}
            sr_list.append(ev["sr_pct"])

        rec = {
            **reg,
            "train_time_s": tr_s,
            "avg_3domain_sr_pct": round(float(np.mean(sr_list)), 1),
            "domains": dom_evals,
        }
        gen_rows.append(rec)
        print(f"[DM-02 {reg['tag']}] {json.dumps(rec)}", flush=True)
        state["generalist_regimes"] = gen_rows
        _save(out_path, state)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        required=True,
        choices=["p01_pusht_tworoom", "p02_gui_driving", "dm01_behavioral_mix", "dm02_multidomain_mix"],
    )
    p.add_argument("--out-json", type=str, required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(args.out_json)
    if args.mode == "p01_pusht_tworoom":
        run_p01_pusht_tworoom(device, out_p)
    elif args.mode == "p02_gui_driving":
        run_p02_gui_driving(device, out_p)
    elif args.mode == "dm01_behavioral_mix":
        run_dm01_behavioral_mix(device, out_p)
    else:
        run_dm02_multidomain_mix(device, out_p)


if __name__ == "__main__":
    main()
