"""Train & Closed-Loop Evaluate End-to-End Anti-Collapse MicroJEPA on 2048, ARC-AGI, or Sokoban.

Run all 3 in parallel across 3x H200 GPUs:
  CUDA_VISIBLE_DEVICES=0 python scripts/run_tiny_benchmarks.py --task 2048
  CUDA_VISIBLE_DEVICES=1 python scripts/run_tiny_benchmarks.py --task arc
  CUDA_VISIBLE_DEVICES=2 python scripts/run_tiny_benchmarks.py --task sokoban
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

from latentdive.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv
from latentdive.envs.game2048 import (
    ACTION_NAMES_2048,
    Game2048Env,
    expert_action_2048,
    heuristic_score,
)
from latentdive.envs.sokoban import SOKOBAN_ACTION_NAMES, SokobanEnv
from latentdive.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel


def to_tensor_img(rgb_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div_(255.0)


def collect_2048_data(n_transitions: int = 20000, seed: int = 42) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    x_list, a_list, r_list, v_list, exp_list = [], [], [], [], []
    env = Game2048Env(seed=seed)
    ep = 0
    while len(x_list) < n_transitions:
        b0 = env.reset(seed=seed + ep * 13)
        ep += 1
        ep_boards = [b0]
        ep_acts, ep_rews, ep_exp = [], [], []
        done = False
        while not done and len(ep_boards) < 260:
            legal = env.legal_actions()
            if not legal:
                break
            is_exp = rng.random() < 0.86
            if is_exp:
                act = expert_action_2048(env.board)
            elif rng.random() < 0.7:
                act = int(rng.choice(legal))
            else:
                act = int(rng.integers(0, 4))
            nb, rew, done, _ = env.step(act)
            ep_acts.append(act)
            ep_rews.append(math.log2(1.0 + rew) / 10.0)
            ep_exp.append(is_exp)
            ep_boards.append(nb)

        imgs = [Game2048Env.render_rgb(b, size=64, show_text=True) for b in ep_boards]
        vals = [math.log1p(max(0.0, heuristic_score(b)) / 2000.0) / 8.0 for b in ep_boards]
        for t in range(len(ep_acts) - 1):
            x_list.append(np.stack([imgs[t], imgs[t + 1], imgs[t + 2]], axis=0))
            a_list.append([ep_acts[t], ep_acts[t + 1]])
            r_list.append([ep_rews[t], ep_rews[t + 1]])
            v_list.append([vals[t], vals[t + 1], vals[t + 2]])
            exp_list.append(ep_exp[t])
            if len(x_list) >= n_transitions:
                break

    x_u8 = torch.from_numpy(np.stack(x_list, axis=0)).permute(0, 1, 4, 2, 3).contiguous()
    return {
        "x_u8": x_u8,
        "a": torch.tensor(a_list, dtype=torch.long),
        "r": torch.tensor(r_list, dtype=torch.float32),
        "v": torch.tensor(v_list, dtype=torch.float32),
        "is_expert": torch.tensor(exp_list, dtype=torch.bool),
    }


def collect_arc_data(n_transitions: int = 20000, arc_root: str = "./data_cache/arc_agi", seed: int = 42) -> Dict[str, torch.Tensor]:
    env = ARCWorldEnv(arc_root=arc_root, split="training", grid_size=10, seed=seed)
    x_list, xg_list, a_list, r_list, v_list = [], [], [], [], []
    n_a = len(ARC_ACTION_NAMES)
    rng = np.random.default_rng(seed)

    while len(x_list) < n_transitions:
        depth = int(rng.choice([2, 3, 4], p=[0.35, 0.45, 0.20]))
        g0, g_goal, prog = env.reset(depth=depth)
        goal_img = ARCWorldEnv.render_rgb(g_goal, size=64)

        # Follow optimal program + 1 random branch for counterfactual diversity
        cur = g0.copy()
        seq_imgs = [ARCWorldEnv.render_rgb(cur, size=64)]
        seq_acts = []
        seq_rews = []
        seq_vals = [float(np.mean(cur == g_goal))]
        for a in prog:
            nxt, rew, _ = env.step(a)
            seq_imgs.append(ARCWorldEnv.render_rgb(nxt, size=64))
            seq_acts.append(a)
            seq_rews.append(rew)
            seq_vals.append(float(np.mean(nxt == g_goal)))
            cur = nxt

        for t in range(len(seq_acts) - 1):
            x_list.append(np.stack([seq_imgs[t], seq_imgs[t + 1], seq_imgs[t + 2]], axis=0))
            xg_list.append(goal_img)
            a_list.append([seq_acts[t], seq_acts[t + 1]])
            r_list.append([seq_rews[t], seq_rews[t + 1]])
            v_list.append([seq_vals[t], seq_vals[t + 1], seq_vals[t + 2]])
            if len(x_list) >= n_transitions:
                break

        # Also add a pure random 2-step dynamics sample on the same real ARC grid for broad world modeling
        if len(x_list) < n_transitions:
            env.curr = g0.copy()
            a0, a1 = int(rng.integers(0, n_a)), int(rng.integers(0, n_a))
            i0 = ARCWorldEnv.render_rgb(env.curr, size=64)
            g1, r0, _ = env.step(a0)
            i1 = ARCWorldEnv.render_rgb(g1, size=64)
            g2, r1, _ = env.step(a1)
            i2 = ARCWorldEnv.render_rgb(g2, size=64)
            x_list.append(np.stack([i0, i1, i2], axis=0))
            xg_list.append(i2)
            a_list.append([a0, a1])
            r_list.append([r0, r1])
            v_list.append([0.3, 0.6, 1.0])

    x_u8 = torch.from_numpy(np.stack(x_list, axis=0)).permute(0, 1, 4, 2, 3).contiguous()
    xg_u8 = torch.from_numpy(np.stack(xg_list, axis=0)).permute(0, 3, 1, 2).contiguous()
    return {
        "x_u8": x_u8,
        "xg_u8": xg_u8,
        "a": torch.tensor(a_list, dtype=torch.long),
        "r": torch.tensor(r_list, dtype=torch.float32),
        "v": torch.tensor(v_list, dtype=torch.float32),
    }


def collect_sokoban_data(n_transitions: int = 24000, seed: int = 42) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    env = SokobanEnv(size=7, num_boxes=1, seed=seed)
    x_list, xg_list, a_list, r_list, v_list, exp_list = [], [], [], [], [], []
    ep = 0
    while len(x_list) < n_transitions:
        g0 = env.reset(seed=seed + ep * 17, min_steps=3, max_steps=9)
        ep += 1
        plan = list(env.optimal_plan)
        if len(plan) < 2:
            continue
        goal_img = SokobanEnv.render_rgb(env.goal_grid(), size=64)
        imgs = [SokobanEnv.render_rgb(g0, size=64)]
        acts, rews, vals = [], [], [0.0]
        total_l = len(plan)
        for step_i, a in enumerate(plan):
            ng, rew, _ = env.step(a)
            imgs.append(SokobanEnv.render_rgb(ng, size=64))
            acts.append(a)
            rews.append(rew)
            vals.append((step_i + 1) / float(total_l))

        for t in range(len(acts) - 1):
            x_list.append(np.stack([imgs[t], imgs[t + 1], imgs[t + 2]], axis=0))
            xg_list.append(goal_img)
            a_list.append([acts[t], acts[t + 1]])
            r_list.append([rews[t], rews[t + 1]])
            v_list.append([vals[t], vals[t + 1], vals[t + 2]])
            exp_list.append(True)
            if len(x_list) >= n_transitions:
                break

        # Add exploratory 2-step random walk ONLY for world model + value (masked out of policy!)
        if len(x_list) < n_transitions:
            env.reset(seed=seed + ep * 17 - 17, min_steps=3, max_steps=9)
            i0 = SokobanEnv.render_rgb(env.to_grid(), size=64)
            a0, a1 = int(rng.integers(0, 4)), int(rng.integers(0, 4))
            g1, r0, s1 = env.step(a0)
            i1 = SokobanEnv.render_rgb(g1, size=64)
            g2, r1, s2 = env.step(a1)
            i2 = SokobanEnv.render_rgb(g2, size=64)
            x_list.append(np.stack([i0, i1, i2], axis=0))
            xg_list.append(goal_img)
            a_list.append([a0, a1])
            r_list.append([r0, r1])
            v_list.append([0.1, 1.0 if s1 else 0.0, 1.0 if s2 else 0.0])
            exp_list.append(False)

    x_u8 = torch.from_numpy(np.stack(x_list, axis=0)).permute(0, 1, 4, 2, 3).contiguous()
    xg_u8 = torch.from_numpy(np.stack(xg_list, axis=0)).permute(0, 3, 1, 2).contiguous()
    return {
        "x_u8": x_u8,
        "xg_u8": xg_u8,
        "a": torch.tensor(a_list, dtype=torch.long),
        "r": torch.tensor(r_list, dtype=torch.float32),
        "v": torch.tensor(v_list, dtype=torch.float32),
        "is_expert": torch.tensor(exp_list, dtype=torch.bool),
    }


def train_micro_jepa(
    data: Dict[str, torch.Tensor],
    cfg: MicroJEPAConfig,
    device: torch.device,
    steps: int = 2400,
    batch_size: int = 128,
    lr: float = 4e-4,
    label: str = "task",
) -> MicroJEPAWorldModel:
    model = MicroJEPAWorldModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{label}] Training MicroJEPA ({n_params:.1f}M params) on {data['x_u8'].shape[0]} real transitions for {steps} steps...", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Keep entire tiny dataset directly in H200 HBM3e (~500MB!) for blazing-fast 0-overhead training!
    x_gpu = data["x_u8"].to(device)
    xg_gpu = data["xg_u8"].to(device) if "xg_u8" in data else None
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    exp_gpu = data["is_expert"].to(device) if "is_expert" in data else None
    n = x_gpu.shape[0]

    model.train()
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,), device=device)
        xb = x_gpu[idx].float().div_(255.0)
        xgb = xg_gpu[idx].float().div_(255.0) if xg_gpu is not None else None
        expb = exp_gpu[idx] if exp_gpu is not None else None

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, m = model.compute_loss(xb, a_gpu[idx], r_gpu[idx], v_gpu[idx], x_goal=xgb, is_expert=expb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_ema()

        if step % 400 == 0 or step == 1 or step == steps:
            dt = time.perf_counter() - t0
            print(
                f"[{label} Step {step:4d}/{steps}] tot={m['tot']:.3f} jepa={m['jepa']:.4f} "
                f"var={m['var']:.4f} cf={m['cf']:.4f} idm={m['idm']:.3f} pol={m['pol']:.3f} "
                f"probe={m['probe']:.4f} ({dt:.1f}s)",
                flush=True,
            )

    model.eval()
    return model


@torch.no_grad()
def eval_closed_loop_2048(model: MicroJEPAWorldModel, device: torch.device, n_games: int = 30) -> Tuple[Dict, Dict]:
    results = {}
    best_trace = None
    best_score = -1

    for mode in ["random", "jepa_policy_1step", "jepa_latent_tree_2step"]:
        scores, max_tiles, step_ms_list = [], [], []
        for g in range(n_games):
            env = Game2048Env(seed=10000 + g)
            done = False
            trace_real, trace_dream, trace_acts, trace_scores, trace_q = [], [], [], [], []
            while not done:
                legal = env.legal_actions()
                if not legal:
                    break
                rgb64 = Game2048Env.render_rgb(env.board, size=64, show_text=True)
                t0 = time.perf_counter()
                if mode == "random":
                    act = int(np.random.default_rng(10000 + g * 997 + env.steps).choice(legal))
                    z_dream = None
                    q_vals = [0.25] * 4
                else:
                    xt = to_tensor_img(rgb64).unsqueeze(0).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z0 = model.encode(xt)
                        if mode == "jepa_policy_1step":
                            logits = model.predict_policy(z0)[0].float()
                            mask = torch.full((4,), -1e9, device=device)
                            mask[legal] = 0.0
                            act = int((logits + mask).argmax().item())
                            q_vals = F.softmax(logits, dim=-1).cpu().tolist()
                            z_dream = model.predict_next(z0, torch.tensor([act], device=device))
                        else:
                            _, q_t, _ = model.plan_value_tree(z0, depth=3, gamma=0.95)
                            mask = torch.full((4,), -1e9, device=device)
                            mask[legal] = 0.0
                            act = int((q_t.float() + mask).argmax().item())
                            q_vals = F.softmax(q_t.float() * 2.0, dim=-1).cpu().tolist()
                            z_dream = model.predict_next(z0, torch.tensor([act], device=device))
                torch.cuda.synchronize()
                step_ms_list.append((time.perf_counter() - t0) * 1000.0)

                if mode == "jepa_latent_tree_2step" and g < 8:
                    dream_u8 = (model.pixel_probe(z_dream).float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    trace_real.append(Game2048Env.render_rgb(env.board, size=256, show_text=True))
                    trace_dream.append(dream_u8)
                    trace_acts.append(act)
                    trace_scores.append(env.score)
                    trace_q.append(q_vals)

                _, _, done, _ = env.step(act)

            scores.append(env.score)
            max_tiles.append(int(env.board.max()))
            if mode == "jepa_latent_tree_2step" and g < 8 and env.score > best_score:
                best_score = env.score
                best_trace = {
                    "real": trace_real,
                    "dream": trace_dream,
                    "acts": trace_acts,
                    "scores": trace_scores,
                    "q_vals": trace_q,
                    "final_score": env.score,
                    "max_tile": int(env.board.max()),
                }

        results[mode] = {
            "avg_score": round(float(np.mean(scores)), 1),
            "best_score": int(np.max(scores)),
            "median_max_tile": int(np.median(max_tiles)),
            "best_max_tile": int(np.max(max_tiles)),
            "reach_256_pct": round(float(np.mean([t >= 256 for t in max_tiles])) * 100.0, 1),
            "reach_512_pct": round(float(np.mean([t >= 512 for t in max_tiles])) * 100.0, 1),
            "step_ms": round(float(np.mean(step_ms_list)), 3),
            "fps": round(1000.0 / max(1e-3, float(np.mean(step_ms_list))), 1),
        }
    return results, best_trace or {}


@torch.no_grad()
def eval_closed_loop_arc(
    model: MicroJEPAWorldModel,
    device: torch.device,
    arc_root: str = "./data_cache/arc_agi",
    n_puzzles: int = 80,
) -> Tuple[Dict, List[Dict]]:
    """Evaluate on STRICTLY UNSEEN official ARC-AGI evaluation/ grids purely from 64x64 RGB pixels."""
    env_eval = ARCWorldEnv(arc_root=arc_root, split="evaluation", grid_size=10, seed=777)
    results = {}
    solved_demos: List[Dict] = []

    for mode in ["random", "jepa_policy_1step", "jepa_latent_beam_3step"]:
        solved_cnt = 0
        cell_accs = []
        plan_ms = []
        for i in range(n_puzzles):
            depth = 2 if i < n_puzzles // 2 else 3
            env_eval.rng = np.random.default_rng(777 + i * 31)
            g0, g_goal, true_prog = env_eval.reset(depth=depth, grid_idx=i)
            goal64 = ARCWorldEnv.render_rgb(g_goal, size=64)
            z_goal = model.encode_target(to_tensor_img(goal64).unsqueeze(0).to(device))

            trace_real, trace_dream, trace_acts = [], [], []
            solved = False
            t0 = time.perf_counter()

            if mode == "jepa_latent_beam_3step":
                # Re-plan closed-loop at every step via JEPA Multi-Step Latent Beam Search!
                for step_i in range(depth):
                    cur64 = ARCWorldEnv.render_rgb(env_eval.curr, size=64)
                    z0 = model.encode(to_tensor_img(cur64).unsqueeze(0).to(device))
                    rem = depth - step_i
                    path, _, z1 = model.plan_goal_beam(z0, z_goal, depth=rem, beam_width=24)
                    act = path[0]
                    if len(solved_demos) < 6:
                        d_u8 = (model.pixel_probe(z1).float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                        trace_real.append(ARCWorldEnv.render_rgb(env_eval.curr, size=256))
                        trace_dream.append(d_u8)
                        trace_acts.append(act)
                    _, _, solved = env_eval.step(act)
                    if solved:
                        break
            else:
                for step_i in range(depth):
                    if mode == "random":
                        act = int(np.random.default_rng(9000 + i * 17 + step_i).integers(0, len(ARC_ACTION_NAMES)))
                    else:
                        cur64 = ARCWorldEnv.render_rgb(env_eval.curr, size=64)
                        z0 = model.encode(to_tensor_img(cur64).unsqueeze(0).to(device))
                        act = int(model.predict_policy(z0, z_goal)[0].argmax().item())
                    _, _, solved = env_eval.step(act)
                    if solved:
                        break

            torch.cuda.synchronize()
            plan_ms.append((time.perf_counter() - t0) * 1000.0)
            solved_cnt += int(solved)
            cell_accs.append(float(np.mean(env_eval.curr == g_goal)))

            if mode == "jepa_latent_beam_3step" and solved and len(solved_demos) < 6 and depth == 3:
                trace_real.append(ARCWorldEnv.render_rgb(env_eval.curr, size=256))
                solved_demos.append(
                    {
                        "task_id": env_eval.task_id,
                        "real": trace_real,
                        "dream": trace_dream,
                        "goal": ARCWorldEnv.render_rgb(g_goal, size=256),
                        "acts": trace_acts,
                        "true_prog": true_prog,
                    }
                )

        results[mode] = {
            "exact_solve_pct": round(100.0 * solved_cnt / n_puzzles, 1),
            "avg_cell_acc_pct": round(100.0 * float(np.mean(cell_accs)), 1),
            "avg_puzzle_ms": round(float(np.mean(plan_ms)), 2),
        }
    return results, solved_demos


@torch.no_grad()
def eval_closed_loop_sokoban(model: MicroJEPAWorldModel, device: torch.device, n_levels: int = 60) -> Tuple[Dict, List[Dict]]:
    """Evaluate on 60 STRICTLY UNSEEN 7x7 Sokoban levels purely from 64x64 RGB pixels."""
    results = {}
    solved_demos: List[Dict] = []

    for mode in ["random", "jepa_policy_1step", "jepa_latent_beam_4step"]:
        solved_cnt = 0
        steps_solved = []
        step_ms_list = []

        for i in range(n_levels):
            env = SokobanEnv(size=7, num_boxes=1, seed=50000 + i * 29)
            env.reset(seed=50000 + i * 29, min_steps=3, max_steps=8)
            goal64 = SokobanEnv.render_rgb(env.goal_grid(), size=64)
            z_goal = model.encode_target(to_tensor_img(goal64).unsqueeze(0).to(device))

            trace_real, trace_dream, trace_acts = [], [], []
            z_visited: List[torch.Tensor] = []
            solved = False
            max_budget = len(env.optimal_plan) + 8

            for s in range(max_budget):
                cur64 = SokobanEnv.render_rgb(env.to_grid(), size=64)
                t0 = time.perf_counter()
                if mode == "random":
                    act = int(np.random.default_rng(70000 + i * 101 + s).integers(0, 4))
                    z1 = None
                else:
                    z0 = model.encode(to_tensor_img(cur64).unsqueeze(0).to(device))
                    if mode == "jepa_policy_1step":
                        act = int(model.predict_policy(z0, z_goal)[0].argmax().item())
                        z1 = model.predict_next(z0, torch.tensor([act], device=device))
                    else:
                        # Goal-Conditioned 3-Step JEPA Latent Tree + Latent Cycle-Avoidance Memory!
                        n_a = 4
                        a1 = torch.arange(n_a, device=device)
                        z1_all = model.predict_next(z0.expand(n_a, -1, -1), a1)
                        z2_all = model.predict_next(z1_all.repeat_interleave(n_a, 0), a1.repeat(n_a))
                        z3_all = model.predict_next(z2_all.repeat_interleave(n_a, 0), a1.repeat(n_a * n_a))

                        v1 = model.predict_value(z1_all, z_goal).float()
                        v2 = model.predict_value(z2_all, z_goal).float().view(n_a, n_a).max(1).values
                        v3 = model.predict_value(z3_all, z_goal).float().view(n_a, n_a * n_a).max(1).values
                        pol_p = F.log_softmax(model.predict_policy(z0, z_goal)[0].float(), dim=-1)

                        # Penalize wall bumps (z1 ~ z0) AND revisiting previously seen latent states!
                        moved = (z1_all.float() - z0.float()).abs().mean((1, 2))
                        bump_pen = torch.where(moved < 0.04, -3.0, 0.0)
                        cycle_pen = torch.zeros(n_a, device=device)
                        if z_visited:
                            z_hist = torch.cat(z_visited[-10:], dim=0).float()  # (M, 64, D)
                            # Distance from each candidate z1 to closest visited latent state
                            dists_hist = (z1_all.float().unsqueeze(1) - z_hist.unsqueeze(0)).abs().mean(dim=(2, 3))
                            min_hist = dists_hist.min(dim=1).values
                            cycle_pen = torch.where(min_hist < 0.09, -1.8, 0.0)

                        score = 1.1 * v3 + 0.7 * v2 + 0.5 * v1 + 0.9 * pol_p + bump_pen + cycle_pen
                        act = int(score.argmax().item())
                        z1 = z1_all[act : act + 1]
                        z_visited.append(z0.detach())
                torch.cuda.synchronize()
                step_ms_list.append((time.perf_counter() - t0) * 1000.0)

                if mode == "jepa_latent_beam_4step" and len(solved_demos) < 5:
                    d_u8 = (model.pixel_probe(z1).float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    trace_real.append(SokobanEnv.render_rgb(env.to_grid(), size=256))
                    trace_dream.append(d_u8)
                    trace_acts.append(act)

                _, _, solved = env.step(act)
                if solved:
                    steps_solved.append(s + 1)
                    if mode == "jepa_latent_beam_4step" and len(solved_demos) < 5 and len(trace_acts) >= 4:
                        trace_real.append(SokobanEnv.render_rgb(env.to_grid(), size=256))
                        solved_demos.append({"real": trace_real, "dream": trace_dream, "acts": trace_acts})
                    break

            solved_cnt += int(solved)

        results[mode] = {
            "solve_rate_pct": round(100.0 * solved_cnt / n_levels, 1),
            "avg_steps_when_solved": round(float(np.mean(steps_solved)), 2) if steps_solved else None,
            "step_ms": round(float(np.mean(step_ms_list)), 3),
            "fps": round(1000.0 / max(1e-3, float(np.mean(step_ms_list))), 1),
        }
    return results, solved_demos


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, required=True, choices=["2048", "arc", "sokoban"])
    p.add_argument("--out-dir", type=str, default="./outputs/tiny_benchmarks")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "2048":
        data = collect_2048_data(n_transitions=32000)
        cfg = MicroJEPAConfig(num_actions=4, latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=False)
        model = train_micro_jepa(data, cfg, device, steps=4000, batch_size=128, label="2048")
        res, trace = eval_closed_loop_2048(model, device, n_games=30)
        torch.save(trace, out_dir / "trace_2048.pt")
    elif args.task == "arc":
        data = collect_arc_data(n_transitions=22000)
        cfg = MicroJEPAConfig(num_actions=len(ARC_ACTION_NAMES), latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=True)
        model = train_micro_jepa(data, cfg, device, steps=2800, batch_size=128, label="ARC-AGI")
        res, demos = eval_closed_loop_arc(model, device, n_puzzles=80)
        torch.save(demos, out_dir / "trace_arc.pt")
    else:
        data = collect_sokoban_data(n_transitions=36000)
        cfg = MicroJEPAConfig(num_actions=4, latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=True)
        model = train_micro_jepa(data, cfg, device, steps=4200, batch_size=128, label="Sokoban")
        res, demos = eval_closed_loop_sokoban(model, device, n_levels=60)
        torch.save(demos, out_dir / "trace_sokoban.pt")

    torch.save({"config": cfg.__dict__, "model": model.state_dict()}, out_dir / f"micro_jepa_{args.task}.pt")
    (out_dir / f"report_{args.task}.json").write_text(json.dumps(res, indent=2))
    print(f"\n=== [{args.task.upper()}] CLOSED-LOOP RESULTS ===")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
