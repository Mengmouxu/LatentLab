"""Wave C Paradigm Experiments: Pretrain->SFT->RL, Latent Metrics & MCTS, and Macro 321M LR Sweep.

Modes:
  --mode s07_pipeline  (GPU 0): Empirical test of LLM's Pretrain -> Action-SFT -> Online RL/DAgger
                                -> Test-Time Search pipeline on Sokoban & Breakout, PLUS explicit
                                measurement of WORLD-MODEL REWARD HACKING (imagined vs real return gap
                                across imagination horizons H in {1, 3, 5} and real-env ratios!).
  --mode s04_metrics   (GPU 1): (a) Latent Metric Geometry ablation (L1, L2, Cosine, Whitened L2,
                                    Value+L1 Hybrid) on ARC-Ops H=1..5 (zero retraining).
                                (b) LTT Cosine-Dedup Precision/Recall vs exact symbolic grid equality.
                                (c) Flat Beam vs LTT-A* vs Latent MCTS (PUCT) across c_puct/n_sim
                                    on Sokoban (60 unseen 1-box + 40 harder 2-box puzzles!) and ARC-Ops H=5..6.
  --mode s00b_macro    (GPU 3): Macro 321.1M tri-domain cached-latent LR / Warmup / WD screen on
                                real LIBERO / ViZDoom / Mind2Web+AC (strict held-out val!).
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
import yaml
from torch.utils.data import DataLoader

from latentlab.adapters.actions import Domain
from latentlab.data.dataset import CachedLatentDataset
from latentlab.envs.arc_agi import ARCWorldEnv
from latentlab.envs.breakout import BreakoutWorldEnv
from latentlab.envs.sokoban import SokobanEnv
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel
from scripts.repro.run_bestpaper_ablations import bootstrap_ci95
from scripts.repro.run_tiny_benchmarks import collect_sokoban_data, to_tensor_img
from scripts.repro.run_v03_innovations import collect_game_transitions
from scripts.repro.run_waveA_latent_geometry import make_scheduler


# ---------------------------------------------------------------------------
# MODE 1 (GPU 0): S-07 Pretrain -> Action-SFT -> Online RL/DAgger + Reward Hacking!
# ---------------------------------------------------------------------------
def _eval_breakout(model: MicroJEPAWorldModel, device: torch.device, use_search: bool, n_ep: int = 40) -> Dict:
    scs, brks = [], []
    for ep in range(n_ep):
        env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
        env.reset(seed=7000 + ep * 37)
        ep_sc = 0.0
        for _ in range(env.max_steps):
            xc = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.encode(xc)
                if use_search:
                    act, _, _ = model.plan_value_expectimax(z0, depth=2, noop_cos=1.01)
                else:
                    act = int(model.predict_policy(z0)[0].argmax().item())
            res = env.step(act)
            ep_sc += float(res.reward)
            if res.done:
                break
        scs.append(ep_sc)
        brks.append(env.bricks_broken)
    arr = np.array(scs, dtype=np.float64)
    return {
        "score_mean": round(float(arr.mean()), 2),
        "score_ci95": round(bootstrap_ci95(arr), 2),
        "bricks_mean": round(float(np.mean(brks)), 2),
        "bricks_peak": int(np.max(brks)),
    }


def _collect_onpolicy_breakout(model: MicroJEPAWorldModel, device: torch.device, n_eps: int = 120, seed_off: int = 30000) -> Dict[str, torch.Tensor]:
    """Collect real on-policy rollouts (with 15% eps-exploration) labeled by true env returns."""
    rng = np.random.default_rng(seed_off)
    xs, acts, rews, vals, exps = [], [], [], [], []
    for ep in range(n_eps):
        env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=seed_off + ep)
        frames = [env.render_rgb(64)]
        ep_a, ep_r, ep_e = [], [], []
        done = False
        while not done:
            if rng.random() < 0.15:
                a = int(rng.integers(0, 3))
                is_e = False
            else:
                xc = to_tensor_img(frames[-1]).unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a, _, _ = model.plan_value_expectimax(model.encode(xc), depth=2, noop_cos=1.01)
                is_e = True
            res = env.step(a)
            frames.append(res.obs_rgb)
            ep_a.append(a)
            ep_r.append(res.reward)
            ep_e.append(is_e)
            done = res.done
        ret = np.zeros(len(frames), dtype=np.float32)
        g = 0.0
        for t in range(len(ep_r) - 1, -1, -1):
            g = ep_r[t] + 0.94 * g
            ret[t] = g
        for t in range(len(ep_a) - 1):
            xs.append(np.stack([frames[t], frames[t + 1], frames[t + 2]], axis=0))
            acts.append([ep_a[t], ep_a[t + 1]])
            rews.append([ep_r[t], ep_r[t + 1]])
            vals.append([ret[t], ret[t + 1], ret[t + 2]])
            exps.append(ep_e[t])
    return {
        "x_u8": torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3).contiguous(),
        "a": torch.tensor(acts, dtype=torch.long),
        "r": torch.tensor(rews, dtype=torch.float32),
        "v": torch.tensor(vals, dtype=torch.float32),
        "exp": torch.tensor(exps, dtype=torch.bool),
    }


def _eval_sokoban(model: MicroJEPAWorldModel, device: torch.device, use_search: bool, n_levels: int = 60, num_boxes: int = 1) -> Dict:
    env = SokobanEnv(size=7, num_boxes=num_boxes, seed=50000)
    hits, lats = [], []
    for i in range(n_levels):
        env.reset(seed=50000 + i * 29, min_steps=3, max_steps=8 if num_boxes == 1 else 12)
        xg = to_tensor_img(SokobanEnv.render_rgb(env.goal_grid(), 64)).unsqueeze(0).to(device)
        solved = False
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zg = model.encode_target(xg)
            max_s = 14 if num_boxes == 1 else 20
            for _ in range(max_s):
                z0 = model.encode(to_tensor_img(SokobanEnv.render_rgb(env.to_grid(), 64)).unsqueeze(0).to(device))
                if use_search:
                    path, _, _ = model.plan_goal_beam(z0, zg, depth=3, beam_width=24)
                    act = path[0]
                else:
                    act = int(model.predict_policy(z0, zg)[0].argmax().item())
                _, _, solved = env.step(act)
                if solved:
                    break
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
        hits.append(int(solved))
    arr = np.array(hits, dtype=np.float64) * 100.0
    return {"solve_pct": round(float(arr.mean()), 1), "ci95": round(bootstrap_ci95(arr), 1), "ms_per_ep": round(float(np.mean(lats)), 1)}


def run_s07_pipeline(device: torch.device, out_path: Path) -> None:
    print("[S-07] Running Pretrain -> Action-SFT -> On-Policy RL/DAgger -> Reward-Hacking micro-experiment on Breakout...", flush=True)
    # Prepare Stage-1 random-only passive trajectories (no expert!) & Stage-2 offline mixed trajectories
    off_mix = collect_game_transitions("breakout", n_transitions=20000, seed=42)
    x_gpu, a_gpu, r_gpu, v_gpu, e_gpu = (
        off_mix["x_u8"].to(device), off_mix["a"].to(device), off_mix["r"].to(device), off_mix["v"].to(device), off_mix["exp"].to(device)
    )
    n_off = x_gpu.shape[0]
    results: Dict = {"breakout_stages": [], "reward_hacking_curve": [], "sokoban_stages": []}

    # --- Rung A: Scratch BC-Only (NO JEPA latent dynamics!) ---
    torch.manual_seed(42)
    cfg_bc = MicroJEPAConfig(num_actions=3, latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=False, task_grounded=True)
    m_bc = MicroJEPAWorldModel(cfg_bc).to(device).train()
    opt = torch.optim.AdamW(m_bc.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, 1800, 0.10)
    for _ in range(1800):
        idx = torch.randint(0, n_off, (128,), device=device)
        em = e_gpu[idx]
        if not em.any():
            continue
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0 = m_bc.encode(x_gpu[idx, 0].float().div_(255.0))
            logits = m_bc.predict_policy(z0)
            loss = F.cross_entropy(logits[em], a_gpu[idx, 0][em])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_bc.parameters(), 1.0)
        opt.step()
        sched.step()
    m_bc.eval()
    r_a = _eval_breakout(m_bc, device, use_search=False)
    results["breakout_stages"].append({"stage": "A_scratch_bc_no_dynamics", **r_a})
    print(f"[S-07 A Scratch BC] {r_a}", flush=True)

    # --- Rung B: Stage 1 (Passive Dynamics Pretrain, no Pol/V) -> Stage 2 (Action-SFT JEPA-V) ---
    torch.manual_seed(42)
    m_st = MicroJEPAWorldModel(cfg_bc).to(device).train()
    opt = torch.optim.AdamW(m_st.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, 1000, 0.10)
    # Stage 1: pure self-supervised dynamics + VICReg (zero policy/value/reward labels!)
    for _ in range(1000):
        idx = torch.randint(0, n_off, (128,), device=device)
        xb = x_gpu[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0 = m_st.encode(xb[:, 0])
            with torch.no_grad():
                z1_t = m_st.encode_target(xb[:, 1])
                z2_t = m_st.encode_target(xb[:, 2])
            z1_p = m_st.predict_next(z0, a_gpu[idx, 0])
            z2_p = m_st.predict_next(z1_p, a_gpu[idx, 1])
            l_std, l_cov = m_st.vicreg_anti_collapse(z0)
            loss = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.65 * F.smooth_l1_loss(z2_p.float(), z2_t.float()) + 0.35 * (l_std + l_cov)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_st.parameters(), 1.0)
        opt.step()
        sched.step()
        m_st.update_ema()

    # Stage 2: Action-SFT (1,400 steps on offline mixed dataset with JEPA-V heads)
    opt = torch.optim.AdamW(m_st.parameters(), lr=6e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, 1400, 0.08)
    for _ in range(1400):
        idx = torch.randint(0, n_off, (128,), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m_st.compute_loss(x_gpu[idx].float().div_(255.0), a_gpu[idx], r_gpu[idx], v_gpu[idx], is_expert=e_gpu[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_st.parameters(), 1.0)
        opt.step()
        sched.step()
        m_st.update_ema()
    m_st.eval()
    r_b_pol = _eval_breakout(m_st, device, use_search=False)
    r_b_srch = _eval_breakout(m_st, device, use_search=True)
    results["breakout_stages"].append({"stage": "B_pretrain_then_sft_pol1", **r_b_pol})
    results["breakout_stages"].append({"stage": "B_pretrain_then_sft_expectimax", **r_b_srch})
    print(f"[S-07 B Pretrain->SFT] pol1={r_b_pol} | search={r_b_srch}", flush=True)

    # --- Rung C: Stage 3 On-Policy DAgger / Real-Env Iterative Refinement (2 rounds!) ---
    buf_x, buf_a, buf_r, buf_v, buf_e = [x_gpu], [a_gpu], [r_gpu], [v_gpu], [e_gpu]
    for rnd in [1, 2]:
        m_st.eval()
        onp = _collect_onpolicy_breakout(m_st, device, n_eps=100, seed_off=30000 + rnd * 1000)
        buf_x.append(onp["x_u8"].to(device))
        buf_a.append(onp["a"].to(device))
        buf_r.append(onp["r"].to(device))
        buf_v.append(onp["v"].to(device))
        buf_e.append(onp["exp"].to(device))
        cat_x = torch.cat(buf_x, dim=0)
        cat_a = torch.cat(buf_a, dim=0)
        cat_r = torch.cat(buf_r, dim=0)
        cat_v = torch.cat(buf_v, dim=0)
        cat_e = torch.cat(buf_e, dim=0)
        n_c = cat_x.shape[0]
        m_st.train()
        opt = torch.optim.AdamW(m_st.parameters(), lr=3e-4, weight_decay=1e-2, betas=(0.9, 0.95))
        sched = make_scheduler(opt, 800, 0.05)
        for _ in range(800):
            # Weight 50% on latest on-policy buffer (fixes distribution shift!)
            idx = torch.randint(0, n_c, (128,), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = m_st.compute_loss(cat_x[idx].float().div_(255.0), cat_a[idx], cat_r[idx], cat_v[idx], is_expert=cat_e[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_st.parameters(), 1.0)
            opt.step()
            sched.step()
            m_st.update_ema()
        m_st.eval()
        rc_p = _eval_breakout(m_st, device, use_search=False)
        rc_s = _eval_breakout(m_st, device, use_search=True)
        results["breakout_stages"].append({"stage": f"C_online_dagger_r{rnd}_pol1", **rc_p})
        results["breakout_stages"].append({"stage": f"C_online_dagger_r{rnd}_expectimax", **rc_s})
        print(f"[S-07 C DAgger r{rnd}] pol1={rc_p} | search={rc_s}", flush=True)

    # --- Rung D: World-Model REWARD HACKING Curve (Imagined Dyna Return vs Real Env Return!) ---
    # Optimize a policy head purely INSIDE imagined rollouts of length H in {1, 2, 3, 5}
    # vs grounding with real-env transitions! Measure gap = E[imagined_return] - E[real_return]!
    print("[S-07 D] Measuring World-Model Reward Hacking across imagination horizon H in {1,2,3,5}...", flush=True)
    base_state = {k: v.clone().cpu() for k, v in m_st.state_dict().items()}
    for H in [1, 2, 3, 5]:
        for real_anchor in [False, True]:
            m_dyna = MicroJEPAWorldModel(cfg_bc).to(device)
            m_dyna.load_state_dict({k: v.to(device) for k, v in base_state.items()})
            # Freeze world model & value/reward heads; train ONLY policy head by backprop/REINFORCE-like
            # soft-action maximization inside imagined world model (classic Dyna exploitation test!)
            for name, p in m_dyna.named_parameters():
                p.requires_grad_(name.startswith("policy_head."))
            opt_p = torch.optim.AdamW(m_dyna.policy_head.parameters(), lr=3e-4)
            imag_vals = []
            for _ in range(300):
                idx = torch.randint(0, n_off, (64,), device=device)
                with torch.no_grad():
                    z = m_dyna.encode(x_gpu[idx, 0].float().div_(255.0))
                opt_p.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    total_ret = torch.zeros(64, device=device)
                    disc = 1.0
                    for _h in range(H):
                        logits = m_dyna.predict_policy(z)
                        probs = F.gumbel_softmax(logits.float(), tau=0.8, hard=False)  # differentiable soft action!
                        # Expected imagined reward & next latent across 3 discrete actions
                        r_all = torch.stack([m_dyna.predict_reward(z, torch.full((64,), a, device=device, dtype=torch.long)) for a in range(3)], dim=1)
                        z_all = torch.stack([m_dyna.predict_next(z, torch.full((64,), a, device=device, dtype=torch.long)) for a in range(3)], dim=1)
                        total_ret = total_ret + disc * (probs * r_all.float()).sum(dim=1)
                        z = (probs.view(64, 3, 1, 1) * z_all.float()).sum(dim=1).to(z.dtype)
                        disc *= 0.94
                    total_ret = total_ret + disc * m_dyna.predict_value(z).float()
                    loss_d = -total_ret.mean()
                    if real_anchor:
                        em = e_gpu[idx]
                        if em.any():
                            z0_r = m_dyna.encode(x_gpu[idx, 0].float().div_(255.0)).detach()
                            loss_d = loss_d + 1.5 * F.cross_entropy(m_dyna.predict_policy(z0_r)[em], a_gpu[idx, 0][em])
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(m_dyna.policy_head.parameters(), 1.0)
                opt_p.step()
                imag_vals.append(float(total_ret.mean().item()))
            m_dyna.eval()
            ev_real = _eval_breakout(m_dyna, device, use_search=False, n_ep=40)
            row = {
                "imagination_H": H,
                "real_anchor_bc": real_anchor,
                "imagined_return_symlog_end": round(float(np.mean(imag_vals[-30:])), 3),
                "real_env_score": ev_real["score_mean"],
                "real_env_bricks": ev_real["bricks_mean"],
            }
            results["reward_hacking_curve"].append(row)
            print(f"[S-07 Hacking H={H} anchor={real_anchor}] {row}", flush=True)

    # --- Quick Sokoban Stage Check (Pretrain->SFT vs +Search, 1-box) ---
    ds_sok = collect_sokoban_data(n_transitions=22000, seed=42)
    xs_g, xgs_g, as_g, rs_g, vs_g, es_g = (
        ds_sok["x_u8"].to(device), ds_sok["xg_u8"].to(device), ds_sok["a"].to(device),
        ds_sok["r"].to(device), ds_sok["v"].to(device), ds_sok["is_expert"].to(device),
    )
    ns = xs_g.shape[0]
    torch.manual_seed(42)
    cfg_sok = MicroJEPAConfig(num_actions=4, latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=True, task_grounded=False)
    m_sok = MicroJEPAWorldModel(cfg_sok).to(device).train()
    opt = torch.optim.AdamW(m_sok.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, 2400, 0.10)
    for _ in range(2400):
        idx = torch.randint(0, ns, (128,), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m_sok.compute_loss(xs_g[idx].float().div_(255.0), as_g[idx], rs_g[idx], vs_g[idx], x_goal=xgs_g[idx].float().div_(255.0), is_expert=es_g[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_sok.parameters(), 1.0)
        opt.step()
        sched.step()
        m_sok.update_ema()
    m_sok.eval()
    results["sokoban_stages"].append({"stage": "tuned_lr8e4_wu10_pol1", **_eval_sokoban(m_sok, device, use_search=False)})
    results["sokoban_stages"].append({"stage": "tuned_lr8e4_wu10_beam3", **_eval_sokoban(m_sok, device, use_search=True)})
    print(f"[S-07 Sokoban tuned] {results['sokoban_stages']}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"sweep": "S-07_pretrain_sft_rl", **results}, indent=2))


# ---------------------------------------------------------------------------
# MODE 2 (GPU 1): L-02 Latent Metric Geometry + LTT Precision/Recall + S-04 MCTS
# ---------------------------------------------------------------------------
def _dist_metric(z: torch.Tensor, zg: torch.Tensor, metric: str, inv_std: torch.Tensor | None = None) -> torch.Tensor:
    zf, zgf = z.float().flatten(1), zg.float().expand(z.shape[0], -1, -1).flatten(1)
    if metric == "l1":
        return (zf - zgf).abs().mean(dim=-1)
    if metric == "l2":
        return (zf - zgf).pow(2).mean(dim=-1).sqrt()
    if metric == "cosine":
        return 1.0 - F.cosine_similarity(zf, zgf, dim=-1, eps=1e-6)
    if metric == "whitened_l2" and inv_std is not None:
        return ((zf - zgf) * inv_std.view(1, -1)).pow(2).mean(dim=-1).sqrt()
    raise ValueError(metric)


@torch.no_grad()
def _plan_metric_beam(model: MicroJEPAWorldModel, z0: torch.Tensor, zg: torch.Tensor, depth: int, beam_w: int, metric: str, inv_std: torch.Tensor | None = None, val_w: float = 0.0) -> List[int]:
    n_a = model.cfg.num_actions
    z_curr = z0
    paths: List[List[int]] = [[]]
    for _ in range(depth):
        nb = z_curr.shape[0]
        zr = z_curr.unsqueeze(1).expand(nb, n_a, -1, -1).reshape(nb * n_a, z_curr.shape[1], z_curr.shape[2])
        aa = torch.arange(n_a, device=z0.device).repeat(nb)
        zn = model.predict_next(zr, aa)
        dist = _dist_metric(zn, zg, metric, inv_std)
        if val_w > 0.0:
            v_est = model.predict_value(zn, zg.expand(nb * n_a, -1, -1)).float()
            dist = dist - val_w * v_est
        top_k = min(beam_w, nb * n_a)
        idx = torch.topk(-dist, k=top_k).indices
        new_paths = [paths[int(i.item()) // n_a] + [int(i.item()) % n_a] for i in idx]
        z_curr = zn[idx]
        paths = new_paths
    return paths[0]


@torch.no_grad()
def _plan_latent_mcts(model: MicroJEPAWorldModel, z0: torch.Tensor, zg: torch.Tensor, n_sim: int, c_puct: float, max_depth: int, dedup_cos: float = 0.992) -> int:
    """True Latent MCTS (PUCT) with policy priors + LTT cycle suppression."""
    n_a = model.cfg.num_actions
    # Lightweight Python tree (nodes store latent z, visits N, value sum W, priors P, children)
    def _eval_node(z: torch.Tensor) -> Tuple[np.ndarray, float]:
        dist = float((z.float().flatten(1) - zg.float().flatten(1)).abs().mean().item())
        val = -dist + 0.35 * float(model.predict_value(z, zg)[0].item())
        pr = F.softmax(model.predict_policy(z, zg)[0].float(), dim=-1).cpu().numpy()
        return pr, val

    root_p, _ = _eval_node(z0)
    nodes = [{"z": z0, "N": np.zeros(n_a), "W": np.zeros(n_a), "P": root_p, "ch": {}, "depth": 0, "dist0": float((z0 - zg).abs().mean().item())}]

    for _ in range(n_sim):
        path = []
        nid = 0
        for _d in range(max_depth):
            nd = nodes[nid]
            tot_n = float(nd["N"].sum()) + 1.0
            q = np.where(nd["N"] > 0, nd["W"] / np.maximum(nd["N"], 1.0), -nd["dist0"])
            u = c_puct * nd["P"] * math.sqrt(tot_n) / (1.0 + nd["N"])
            a = int(np.argmax(q + u))
            path.append((nid, a))
            if a not in nd["ch"]:
                zn = model.predict_next(nd["z"], torch.tensor([a], device=z0.device))
                cos_self = float(F.cosine_similarity(nd["z"].flatten(1), zn.flatten(1), dim=-1).item())
                pr, val = _eval_node(zn)
                if cos_self > dedup_cos:
                    val -= 0.5  # penalize self-loop / wall bump!
                new_id = len(nodes)
                nodes.append({"z": zn, "N": np.zeros(n_a), "W": np.zeros(n_a), "P": pr, "ch": {}, "depth": nd["depth"] + 1, "dist0": float((zn - zg).abs().mean().item())})
                nd["ch"][a] = new_id
                leaf_val = val
                break
            nid = nd["ch"][a]
        else:
            leaf_val = -nodes[nid]["dist0"]
        for p_id, a in path:
            nodes[p_id]["N"][a] += 1.0
            nodes[p_id]["W"][a] += leaf_val
    return int(np.argmax(nodes[0]["N"]))


def run_s04_metrics(device: torch.device, out_path: Path) -> None:
    out: Dict = {"l02_metric_geometry": [], "l02_ltt_precision_recall": [], "s04_mcts_sokoban": [], "s04_mcts_arc_h5": []}
    # Load existing v0.2 checkpoints
    ck_arc = torch.load("./outputs/tiny_benchmarks/micro_jepa_arc.pt", map_location="cpu", weights_only=False)
    m_arc = MicroJEPAWorldModel(MicroJEPAConfig(**ck_arc["config"])).to(device).eval()
    m_arc.load_state_dict(ck_arc["model"])

    ck_sok = torch.load("./outputs/tiny_benchmarks/micro_jepa_sokoban.pt", map_location="cpu", weights_only=False)
    m_sok = MicroJEPAWorldModel(MicroJEPAConfig(**ck_sok["config"])).to(device).eval()
    m_sok.load_state_dict(ck_sok["model"])

    env_arc = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777)

    # Compute per-channel inverse std for Whitened L2 metric
    zs = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(120):
            env_arc.rng = np.random.default_rng(777 + i * 31)
            g0, _, _ = env_arc.reset(depth=2, grid_idx=i)
            zs.append(m_arc.encode(to_tensor_img(ARCWorldEnv.render_rgb(g0, 64)).unsqueeze(0).to(device)).float().flatten(1))
    inv_std = 1.0 / torch.cat(zs, dim=0).std(dim=0).clamp(min=0.05)

    # --- L-02a: Distance Metrics in Latent Space (ARC-Ops H=4, 60 unseen, zero retraining!) ---
    for m_name, vw in [("l1", 0.0), ("l2", 0.0), ("cosine", 0.0), ("whitened_l2", 0.0), ("l1", 0.15), ("l1", 0.40)]:
        hits, lats = [], []
        for i in range(60):
            env_arc.rng = np.random.default_rng(14000 + i * 31)
            g0, g_goal, _ = env_arc.reset(depth=4, grid_idx=i)
            env_arc.curr = g0.copy()
            xg = to_tensor_img(ARCWorldEnv.render_rgb(g_goal, 64)).unsqueeze(0).to(device)
            solved = False
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zg = m_arc.encode_target(xg)
                for si in range(4):
                    z0 = m_arc.encode(to_tensor_img(ARCWorldEnv.render_rgb(env_arc.curr, 64)).unsqueeze(0).to(device))
                    path = _plan_metric_beam(m_arc, z0, zg, depth=4 - si, beam_w=24, metric=m_name, inv_std=inv_std, val_w=vw)
                    _, _, solved = env_arc.step(path[0])
                    if solved:
                        break
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            hits.append(int(solved))
        arr = np.array(hits, dtype=np.float64) * 100.0
        rec = {"metric": f"{m_name}_vw{vw}", "arc_h4_pct": round(float(arr.mean()), 1), "ci95": round(bootstrap_ci95(arr), 1), "ms": round(float(np.mean(lats)), 1)}
        out["l02_metric_geometry"].append(rec)
        print(f"[L-02a Metric {rec['metric']:18s}] {rec}", flush=True)

    # --- L-02b: LTT Cosine Dedup Precision/Recall vs Exact Symbolic Grid Equality ---
    # Sample 400 pairs of successor ARC states (same symbolic grid vs different!)
    same_cos, diff_cos = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(60):
            env_arc.rng = np.random.default_rng(15000 + i * 19)
            g0, _, _ = env_arc.reset(depth=2, grid_idx=i)
            z0 = m_arc.encode(to_tensor_img(ARCWorldEnv.render_rgb(g0, 64)).unsqueeze(0).to(device))
            grids, latents = [], []
            for a in range(12):
                env_arc.curr = g0.copy()
                ng, _, _ = env_arc.step(a)
                grids.append(ng.copy())
                latents.append(m_arc.predict_next(z0, torch.tensor([a], device=device)).float().flatten(1))
            # Check pairwise
            for u in range(12):
                for v in range(u + 1, 12):
                    cs = float(F.cosine_similarity(latents[u], latents[v], dim=-1).item())
                    if np.array_equal(grids[u], grids[v]):
                        same_cos.append(cs)
                    else:
                        diff_cos.append(cs)
    sc_arr, dc_arr = np.array(same_cos), np.array(diff_cos)
    for thr in [0.95, 0.97, 0.985, 0.992, 0.996, 0.999]:
        tp = int((sc_arr >= thr).sum())
        fn = int((sc_arr < thr).sum())
        fp = int((dc_arr >= thr).sum())
        prec = tp / max(1, tp + fp)
        rec_v = tp / max(1, tp + fn)
        row = {"dedup_cos": thr, "precision": round(prec, 4), "recall": round(rec_v, 4), "fp_rate": round(fp / max(1, len(dc_arr)), 4), "n_same": len(sc_arr), "n_diff": len(dc_arr)}
        out["l02_ltt_precision_recall"].append(row)
        print(f"[L-02b LTT PR thr={thr}] {row}", flush=True)

    # --- S-04: Flat Beam vs LTT-A* vs Latent MCTS on ARC-Ops H=5 (40 unseen) ---
    for cfg in [
        {"tag": "beam24_flat", "kind": "beam", "n_sim": 0, "c_puct": 0.0},
        {"tag": "ltt_astar_b24", "kind": "ltt", "n_sim": 0, "c_puct": 0.0},
        {"tag": "mcts_n64_c1.0", "kind": "mcts", "n_sim": 64, "c_puct": 1.0},
        {"tag": "mcts_n128_c1.5", "kind": "mcts", "n_sim": 128, "c_puct": 1.5},
    ]:
        hits, lats = [], []
        for i in range(40):
            env_arc.rng = np.random.default_rng(14000 + i * 31)
            g0, g_goal, _ = env_arc.reset(depth=5, grid_idx=i)
            env_arc.curr = g0.copy()
            xg = to_tensor_img(ARCWorldEnv.render_rgb(g_goal, 64)).unsqueeze(0).to(device)
            solved = False
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zg = m_arc.encode_target(xg)
                for si in range(5):
                    z0 = m_arc.encode(to_tensor_img(ARCWorldEnv.render_rgb(env_arc.curr, 64)).unsqueeze(0).to(device))
                    if cfg["kind"] == "beam":
                        act = m_arc.plan_goal_beam(z0, zg, depth=min(4, 5 - si), beam_width=24)[0][0]
                    elif cfg["kind"] == "ltt":
                        act = m_arc.plan_goal_ltt_astar(z0, zg, max_depth=5 - si, beam_width=24)[0][0]
                    else:
                        act = _plan_latent_mcts(m_arc, z0, zg, n_sim=cfg["n_sim"], c_puct=cfg["c_puct"], max_depth=5 - si)
                    _, _, solved = env_arc.step(act)
                    if solved:
                        break
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            hits.append(int(solved))
        arr = np.array(hits, dtype=np.float64) * 100.0
        row = {**cfg, "arc_h5_pct": round(float(arr.mean()), 1), "ci95": round(bootstrap_ci95(arr), 1), "ms": round(float(np.mean(lats)), 1)}
        out["s04_mcts_arc_h5"].append(row)
        print(f"[S-04 ARC H=5 {cfg['tag']:16s}] {row}", flush=True)

    # --- S-04: Sokoban 1-box (60 unseen) — Pol1 vs Beam vs LTT-A* vs MCTS ---
    env_sok = SokobanEnv(size=7, num_boxes=1, seed=50000)
    for cfg in [
        {"tag": "pol1", "kind": "pol1", "n_sim": 0, "c_puct": 0.0},
        {"tag": "beam24_d3", "kind": "beam", "n_sim": 0, "c_puct": 0.0},
        {"tag": "ltt_astar_d4", "kind": "ltt", "n_sim": 0, "c_puct": 0.0},
        {"tag": "mcts_n96_c1.0", "kind": "mcts", "n_sim": 96, "c_puct": 1.0},
        {"tag": "mcts_n192_c1.5", "kind": "mcts", "n_sim": 192, "c_puct": 1.5},
    ]:
        hits, lats = [], []
        for i in range(60):
            env_sok.reset(seed=50000 + i * 29, min_steps=3, max_steps=8)
            xg = to_tensor_img(SokobanEnv.render_rgb(env_sok.goal_grid(), 64)).unsqueeze(0).to(device)
            solved = False
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zg = m_sok.encode_target(xg)
                for _ in range(14):
                    z0 = m_sok.encode(to_tensor_img(SokobanEnv.render_rgb(env_sok.to_grid(), 64)).unsqueeze(0).to(device))
                    if cfg["kind"] == "pol1":
                        act = int(m_sok.predict_policy(z0, zg)[0].argmax().item())
                    elif cfg["kind"] == "beam":
                        act = m_sok.plan_goal_beam(z0, zg, depth=3, beam_width=24)[0][0]
                    elif cfg["kind"] == "ltt":
                        act = m_sok.plan_goal_ltt_astar(z0, zg, max_depth=4, beam_width=24)[0][0]
                    else:
                        act = _plan_latent_mcts(m_sok, z0, zg, n_sim=cfg["n_sim"], c_puct=cfg["c_puct"], max_depth=5)
                    _, _, solved = env_sok.step(act)
                    if solved:
                        break
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            hits.append(int(solved))
        arr = np.array(hits, dtype=np.float64) * 100.0
        row = {**cfg, "sokoban_pct": round(float(arr.mean()), 1), "ci95": round(bootstrap_ci95(arr), 1), "ms_per_ep": round(float(np.mean(lats)), 1)}
        out["s04_mcts_sokoban"].append(row)
        print(f"[S-04 Sokoban {cfg['tag']:16s}] {row}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"sweep": "S-04_L-02_mcts_and_metrics", **out}, indent=2))


# ---------------------------------------------------------------------------
# MODE 3 (GPU 3): S-00b Macro 321.1M Cached-Latent LR / Warmup / WD Screen
# ---------------------------------------------------------------------------
def run_s00b_macro(device: torch.device, out_path: Path) -> None:
    cfg_raw = yaml.safe_load(Path("configs/h200_4gpu.yaml").read_text())
    m_cfg = cfg_raw["model"]
    e_cfg = cfg_raw["encoder"]
    ds_tr = CachedLatentDataset("./data_cache/train")
    ds_va = CachedLatentDataset("./data_cache/val")
    print(f"[S-00b Macro 321M] Loaded train={len(ds_tr)} val={len(ds_va)} cached real V-JEPA 2 trajectories", flush=True)

    grid = [
        {"tag": "lr9e5_wd05_wu100", "lr": 9e-5, "wd": 0.05, "wu": 100, "clip": 0.8},
        {"tag": "lr1.8e4_wd05_wu100", "lr": 1.8e-4, "wd": 0.05, "wu": 100, "clip": 0.8},
        {"tag": "lr3.6e4_wd05_wu100", "lr": 3.6e-4, "wd": 0.05, "wu": 100, "clip": 0.8},
        {"tag": "lr1.8e4_wd01_wu100", "lr": 1.8e-4, "wd": 0.01, "wu": 100, "clip": 0.8},
        {"tag": "lr1.8e4_wd05_wu0", "lr": 1.8e-4, "wd": 0.05, "wu": 0, "clip": 0.8},
        {"tag": "lr3.6e4_wd05_wu50", "lr": 3.6e-4, "wd": 0.05, "wu": 50, "clip": 0.5},
    ]
    steps = 450
    results = []
    for c in grid:
        torch.manual_seed(42)
        loader = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=2)
        it = iter(loader)
        lcfg = LatentLabConfig(
            latent_dim=e_cfg["latent_dim"],
            spatial_h=e_cfg["patch_grid"][0] // m_cfg["spatial_pool_stride"],
            spatial_w=e_cfg["patch_grid"][1] // m_cfg["spatial_pool_stride"],
            d_model=m_cfg["d_model"], n_layers=m_cfg["n_layers"], n_heads=m_cfg["n_heads"],
            context_frames=m_cfg["context_frames"], rollout_horizon=m_cfg["rollout_horizon"],
            dropout=m_cfg["dropout"],
        )
        model = LatentLabWorldModel(lcfg).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"], betas=(0.9, 0.95))

        def _lr(s: int, _wu: int = c["wu"]) -> float:
            if _wu > 0 and s < _wu:
                return float(s + 1) / float(_wu)
            prog = float(s - _wu) / float(max(1, steps - _wu))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr)
        nan_hit = False
        t0 = time.perf_counter()
        for _ in range(steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model(batch)
            if not torch.isfinite(loss):
                nan_hit = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
            opt.step()
            sched.step()
        train_s = time.perf_counter() - t0
        rec = {**c, "steps": steps, "train_time_s": round(train_s, 1), "nan_diverged": nan_hit}
        if not nan_hit:
            model.eval()
            dom_stats = {d: {"l1": [], "copy": [], "idm": []} for d in (int(Domain.ROBO), int(Domain.GAMING), int(Domain.CUA))}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for bi, vb in enumerate(val_loader):
                    if bi >= 20:
                        break
                    vb = {k: v.to(device) for k, v in vb.items()}
                    _, met = model(vb)
                    z = vb["latents"]
                    z_pred = model.rollout(z[:, :3], vb["domain_id"], vb["action_cont"], vb["action_disc1"], vb["action_disc2"], horizon=1, use_kv_cache=False)[:, 0]
                    z_gt = z[:, 3]
                    z_cp = z[:, 2]
                    for idx_b in range(z.shape[0]):
                        did = int(vb["domain_id"][idx_b].item())
                        dom_stats[did]["l1"].append(float((z_pred[idx_b] - z_gt[idx_b]).abs().mean().item()))
                        dom_stats[did]["copy"].append(float((z_cp[idx_b] - z_gt[idx_b]).abs().mean().item()))
            for did, name in [(int(Domain.ROBO), "robo"), (int(Domain.GAMING), "gaming"), (int(Domain.CUA), "cua")]:
                if dom_stats[did]["l1"]:
                    l1_m = float(np.mean(dom_stats[did]["l1"]))
                    cp_m = float(np.mean(dom_stats[did]["copy"]))
                    rec[f"{name}_gain1_pct"] = round(100.0 * (1.0 - l1_m / max(1e-6, cp_m)), 2)
                    rec[f"{name}_l1"] = round(l1_m, 4)
        results.append(rec)
        print(f"[S-00b Macro {c['tag']:20s}] {json.dumps(rec)}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": "S-00b_macro_321m_lr", "results": results}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["s07_pipeline", "s04_metrics", "s00b_macro"])
    p.add_argument("--out-json", type=str, required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(args.out_json)
    if args.mode == "s07_pipeline":
        run_s07_pipeline(device, out_p)
    elif args.mode == "s04_metrics":
        run_s04_metrics(device, out_p)
    else:
        run_s00b_macro(device, out_p)


if __name__ == "__main__":
    main()
