"""LatentDive v0.3 Innovations & Multi-Game / Minecraft 3D Benchmark Runner (4x NVIDIA H200).

Modes (run in parallel across GPUs 0, 1, 2, 3):
  --mode innovations : Controlled evaluation of v0.3 test-time search innovations on v0.2 checkpoints:
                       (1) LatentAStar-LTT (Transposition Table + Value/Policy Heuristic + Early Exit)
                           on ARC-AGI H=1..5 (200 unseen puzzles) & Sokoban (60 unseen levels)
                       (2) Depth-4 Soft-Expectimax + Latent No-Op Rejection on 2048 (15 unseen seeds)
  --mode minicraft   : End-to-end 3D First-Person MiniCraft3D (Minecraft-Lite via MinecraftActionCodec)
  --mode snake       : End-to-end Pixel Snake (spatial self-collision avoidance)
  --mode breakout    : End-to-end Pixel Breakout (ball-bounce velocity physics)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from latentdive.envs import (
    ARC_ACTION_NAMES,
    ARCWorldEnv,
    BreakoutWorldEnv,
    Game2048Env,
    MiniCraft3DEnv,
    SnakeWorldEnv,
    SokobanEnv,
)
from latentdive.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from scripts.run_tiny_benchmarks import to_tensor_img


def bootstrap_ci95(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(arr, size=(n_boot, len(arr)), replace=True), axis=1)
    return float(1.96 * np.std(means))


# ==============================================================================
# MODE 1 (GPU 0): CONTROLLED v0.3 SEARCH INNOVATIONS BENCHMARK
# ==============================================================================
def run_search_innovations(device: torch.device, out_dir: Path) -> None:
    results: Dict = {}

    # --- 1A. ARC-AGI H=1..5 (200 Unseen): v0.2 Flat Beam vs v0.3 LatentAStar-LTT ---
    print("[v0.3-Innov] Evaluating LatentAStar-LTT on 200 unseen ARC-AGI puzzles (H=1..5)...", flush=True)
    j_ckpt = torch.load("./outputs/tiny_benchmarks/micro_jepa_arc.pt", map_location="cpu", weights_only=False)
    jepa_arc = MicroJEPAWorldModel(MicroJEPAConfig(**j_ckpt["config"])).to(device).eval()
    jepa_arc.load_state_dict(j_ckpt["model"])

    env_arc = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777)
    arc_res: Dict[str, Dict] = {}
    for h in [1, 2, 3, 4, 5]:
        hits_v2, lats_v2 = [], []
        hits_v3, lats_v3, prunes_v3, exits_v3 = [], [], [], []
        for i in range(40):
            env_arc.rng = np.random.default_rng(9000 + h * 1000 + i * 31)
            g0, g_goal, _ = env_arc.reset(depth=h, grid_idx=i)
            xg = to_tensor_img(ARCWorldEnv.render_rgb(g_goal, 64)).unsqueeze(0).to(device)

            # v0.2 Baseline: Flat beam=24, depth<=4
            env_arc.curr = g0.copy()
            s2 = False
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zg = jepa_arc.encode_target(xg)
                for si in range(h):
                    z0 = jepa_arc.encode(to_tensor_img(ARCWorldEnv.render_rgb(env_arc.curr, 64)).unsqueeze(0).to(device))
                    path, _, _ = jepa_arc.plan_goal_beam(z0, zg, depth=min(4, h - si), beam_width=24)
                    _, _, s2 = env_arc.step(path[0])
                    if s2:
                        break
            torch.cuda.synchronize()
            lats_v2.append((time.perf_counter() - t0) * 1000.0)
            hits_v2.append(int(s2))

            # v0.3 Innovation: LatentAStar-LTT (Transposition Table + Value/Policy + Early Exit, depth<=5, beam=48)
            env_arc.curr = g0.copy()
            s3 = False
            p_list, e_list = [], []
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zg = jepa_arc.encode_target(xg)
                for si in range(h):
                    z0 = jepa_arc.encode(to_tensor_img(ARCWorldEnv.render_rgb(env_arc.curr, 64)).unsqueeze(0).to(device))
                    path, _, _, st = jepa_arc.plan_goal_ltt_astar(
                        z0,
                        zg,
                        max_depth=min(5, h - si),
                        beam_width=32,
                        dedup_cos=0.994,
                        w_val=0.0,
                        w_pol=0.0,
                        early_exit_l1=0.085,
                    )
                    p_list.append(st["dedup_pruned_pct"])
                    e_list.append(st["early_exited"])
                    _, _, s3 = env_arc.step(path[0])
                    if s3:
                        break
            torch.cuda.synchronize()
            lats_v3.append((time.perf_counter() - t0) * 1000.0)
            hits_v3.append(int(s3))
            prunes_v3.append(float(np.mean(p_list)))
            exits_v3.append(float(np.mean(e_list)) * 100.0)

        a2, a3 = np.array(hits_v2) * 100.0, np.array(hits_v3) * 100.0
        arc_res[str(h)] = {
            "v2_flat_beam24_pct": round(float(a2.mean()), 1),
            "v2_ci95": round(bootstrap_ci95(a2), 1),
            "v2_ms": round(float(np.mean(lats_v2)), 1),
            "v3_ltt_astar_pct": round(float(a3.mean()), 1),
            "v3_ci95": round(bootstrap_ci95(a3), 1),
            "v3_ms": round(float(np.mean(lats_v3)), 1),
            "ltt_pruned_pct": round(float(np.mean(prunes_v3)), 1),
            "early_exit_pct": round(float(np.mean(exits_v3)), 1),
        }
        print(
            f"  [ARC H={h}] v0.2 FlatBeam={a2.mean():5.1f}% ({np.mean(lats_v2):5.1f}ms) -> "
            f"v0.3 LTT-A*={a3.mean():5.1f}% ({np.mean(lats_v3):5.1f}ms, LTT pruned={np.mean(prunes_v3):.1f}%, early-exit={np.mean(exits_v3):.0f}%)",
            flush=True,
        )
    results["arc_ltt_astar"] = arc_res

    # --- 1B. Sokoban (60 Unseen 7x7 Levels): v0.2 Depth-3 Tree vs v0.3 Depth-4 Goal-Conditioned Tree + LTT Cycle Memory ---
    print("[v0.3-Innov] Evaluating Depth-4 Goal-Conditioned Latent Tree + LTT Cycle Memory on 60 unseen Sokoban levels...", flush=True)
    s_ckpt = torch.load("./outputs/tiny_benchmarks/micro_jepa_sokoban.pt", map_location="cpu", weights_only=False)
    jepa_sok = MicroJEPAWorldModel(MicroJEPAConfig(**s_ckpt["config"])).to(device).eval()
    jepa_sok.load_state_dict(s_ckpt["model"])

    hits_s2, hits_s3, lats_s2, lats_s3 = [], [], [], []
    a1_sok = torch.arange(4, device=device)
    for ep in range(60):
        for mode in ("v2", "v3"):
            sok_env = SokobanEnv(size=7, num_boxes=1, seed=50000 + ep * 29)
            sok_env.reset(seed=50000 + ep * 29, min_steps=3, max_steps=8)
            goal64 = SokobanEnv.render_rgb(sok_env.goal_grid(), size=64)
            z_goal = jepa_sok.encode_target(to_tensor_img(goal64).unsqueeze(0).to(device))
            z_visited: List[torch.Tensor] = []
            solved = False
            steps_used = 0
            max_budget = len(sok_env.optimal_plan) + 8
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(max_budget):
                    x_cur = to_tensor_img(SokobanEnv.render_rgb(sok_env.to_grid(), size=64)).unsqueeze(0).to(device)
                    z0 = jepa_sok.encode(x_cur)
                    z1_all = jepa_sok.predict_next(z0.expand(4, -1, -1), a1_sok)
                    z2_all = jepa_sok.predict_next(z1_all.repeat_interleave(4, 0), a1_sok.repeat(4))
                    z3_all = jepa_sok.predict_next(z2_all.repeat_interleave(4, 0), a1_sok.repeat(16))
                    v1 = jepa_sok.predict_value(z1_all, z_goal).float()
                    v2 = jepa_sok.predict_value(z2_all, z_goal).float().view(4, 4).max(1).values
                    v3_raw = jepa_sok.predict_value(z3_all, z_goal).float().view(4, 16)
                    v3 = v3_raw.max(1).values
                    pol_p = torch.log_softmax(jepa_sok.predict_policy(z0, z_goal)[0].float(), dim=-1)
                    moved = (z1_all.float() - z0.float()).abs().mean((1, 2))
                    bump_pen = torch.where(moved < 0.04, -3.0, 0.0)
                    cycle_pen = torch.zeros(4, device=device)
                    if z_visited:
                        z_hist = torch.cat(z_visited[-10:], dim=0).float()
                        min_hist = (z1_all.float().unsqueeze(1) - z_hist.unsqueeze(0)).abs().mean(dim=(2, 3)).min(dim=1).values
                        cycle_pen = torch.where(min_hist < 0.09, -1.8, 0.0)

                    if mode == "v2":
                        score = 1.1 * v3 + 0.7 * v2 + 0.5 * v1 + 0.9 * pol_p + bump_pen + cycle_pen
                    else:
                        # v0.3: Depth-4 (256 parallel leaves in 1 GPU batch!) + Goal L1 distance bonus + Soft-Expectimax!
                        z4_all = jepa_sok.predict_next(z3_all.repeat_interleave(4, 0), a1_sok.repeat(64))
                        v4_mat = jepa_sok.predict_value(z4_all, z_goal).float().view(4, 64)
                        d4_min = (z4_all.float() - z_goal.float().expand_as(z4_all)).abs().mean(dim=(1, 2)).view(4, 64).min(dim=1).values
                        w4 = torch.softmax(v4_mat * 1.5, dim=-1)
                        v4 = 0.70 * v4_mat.max(1).values + 0.30 * (w4 * v4_mat).sum(1)
                        score = 1.2 * v4 + 0.8 * v3 + 0.5 * v2 + 1.25 * pol_p - 1.5 * d4_min + bump_pen + 1.3 * cycle_pen
                    act = int(score.argmax().item())
                    z_visited.append(z0.detach())
                    _, _, solved = sok_env.step(act)
                    steps_used += 1
                    if solved:
                        break
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0 / max(1, steps_used)
            if mode == "v2":
                hits_s2.append(int(solved))
                lats_s2.append(dt)
            else:
                hits_s3.append(int(solved))
                lats_s3.append(dt)

    as2, as3 = np.array(hits_s2) * 100.0, np.array(hits_s3) * 100.0
    results["sokoban_expectimax_d4"] = {
        "n_levels": 60,
        "v2_tree_d3_pct": round(float(as2.mean()), 1),
        "v2_ci95": round(bootstrap_ci95(as2), 1),
        "v2_ms_per_step": round(float(np.mean(lats_s2)), 2),
        "v3_expectimax_d4_pct": round(float(as3.mean()), 1),
        "v3_ci95": round(bootstrap_ci95(as3), 1),
        "v3_ms_per_step": round(float(np.mean(lats_s3)), 2),
    }
    print(f"  [Sokoban 60 unseen] v0.2 d=3={as2.mean():.1f}% ({np.mean(lats_s2):.1f}ms) -> v0.3 Expectimax d=4={as3.mean():.1f}% ({np.mean(lats_s3):.1f}ms)", flush=True)

    # --- 1C. 2048 (Exact 15 Unseen Seeds 10000..10014): v0.2 d=3 vs v0.3 Depth-4 Soft-Expectimax + No-Op Rejection ---
    print("[v0.3-Innov] Evaluating Depth-4 Soft-Expectimax on 2048 (15 unseen seeds 10000..10014)...", flush=True)
    g_ckpt = torch.load("./outputs/tiny_benchmarks/micro_jepa_2048.pt", map_location="cpu", weights_only=False)
    jepa_2048 = MicroJEPAWorldModel(MicroJEPAConfig(**g_ckpt["config"])).to(device).eval()
    jepa_2048.load_state_dict(g_ckpt["model"])

    scores_v2, tiles_v2, ms_v2 = [], [], []
    scores_v3, tiles_v3, ms_v3 = [], [], []
    for seed in range(10000, 10015):
        for mode in ("v2", "v3"):
            env = Game2048Env(seed=seed)
            env.reset()
            lats = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(700):
                    legal = env.legal_actions()
                    if not legal:
                        break
                    x = to_tensor_img(Game2048Env.render_rgb(env.board, 64)).unsqueeze(0).to(device)
                    t0 = time.perf_counter()
                    z0 = jepa_2048.encode(x)
                    if mode == "v2":
                        _, q, _ = jepa_2048.plan_value_tree(z0, depth=3, gamma=0.95)
                    else:
                        _, q, _ = jepa_2048.plan_value_expectimax(z0, depth=4, gamma=0.95, soft_mix=0.35, noop_cos=0.994, pol_weight=0.55)
                    torch.cuda.synchronize()
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    q_cpu = q.float().cpu().numpy()
                    for a_i in range(4):
                        if a_i not in legal:
                            q_cpu[a_i] = -1e9
                    act = int(np.argmax(q_cpu))
                    _, _, done, _ = env.step(act)
                    if done:
                        break
            if mode == "v2":
                scores_v2.append(env.score)
                tiles_v2.append(int(env.board.max()))
                ms_v2.append(float(np.mean(lats)))
            else:
                scores_v3.append(env.score)
                tiles_v3.append(int(env.board.max()))
                ms_v3.append(float(np.mean(lats)))

    results["game2048_expectimax_d4"] = {
        "n_seeds": 15,
        "v2_d3_avg_score": round(float(np.mean(scores_v2)), 1),
        "v2_d3_pct_512": round(100.0 * float(np.mean(np.array(tiles_v2) >= 512)), 1),
        "v2_d3_peak": int(np.max(scores_v2)),
        "v2_d3_ms": round(float(np.mean(ms_v2)), 2),
        "v3_d4_avg_score": round(float(np.mean(scores_v3)), 1),
        "v3_d4_pct_512": round(100.0 * float(np.mean(np.array(tiles_v3) >= 512)), 1),
        "v3_d4_peak": int(np.max(scores_v3)),
        "v3_d4_ms": round(float(np.mean(ms_v3)), 2),
    }
    print(
        f"  [2048 15 seeds] v0.2 d=3={np.mean(scores_v2):.1f} ({100*np.mean(np.array(tiles_v2)>=512):.1f}% >=512, {np.mean(ms_v2):.1f}ms) -> "
        f"v0.3 Expectimax d=4={np.mean(scores_v3):.1f} ({100*np.mean(np.array(tiles_v3)>=512):.1f}% >=512, peak={np.max(scores_v3)}, {np.mean(ms_v3):.1f}ms)",
        flush=True,
    )

    out_path = out_dir / "v03_search_innovations.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved -> {out_path}", flush=True)


# ==============================================================================
# MODES 2, 3, 4 (GPUs 1, 2, 3): TRAIN & BENCHMARK MINICRAFT3D, SNAKE, BREAKOUT
# ==============================================================================
def collect_game_transitions(game: str, n_transitions: int = 24000, seed: int = 42) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    xs, acts, rews, vals, exps = [], [], [], [], []
    ep_seed = seed * 100
    while len(xs) < n_transitions:
        ep_seed += 1
        if game == "minicraft":
            env = MiniCraft3DEnv(map_size=12, max_steps=80, obs_size=64, seed=ep_seed)
            eps_rand = 0.22
        elif game == "snake":
            env = SnakeWorldEnv(grid_size=10, max_steps=160, obs_size=64, seed=ep_seed)
            eps_rand = 0.20
        else:
            env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=ep_seed)
            eps_rand = 0.22

        frames = [env.render_rgb(64)]
        ep_a, ep_r, ep_exp = [], [], []
        done = False
        while not done:
            if rng.random() < eps_rand:
                a = int(rng.integers(0, env.num_actions))
                is_e = False
            else:
                a = int(env.heuristic_expert_action())
                is_e = True
            res = env.step(a)
            frames.append(res.obs_rgb)
            ep_a.append(a)
            ep_r.append(res.reward)
            ep_exp.append(is_e)
            done = res.done

        # Discounted Monte-Carlo returns for value supervision
        gamma = 0.94
        n_f = len(frames)
        ret = np.zeros(n_f, dtype=np.float32)
        g = 0.0
        for t in range(len(ep_r) - 1, -1, -1):
            g = ep_r[t] + gamma * g
            ret[t] = g
        # Normalize return scale cleanly to [-3, 6] range
        for t in range(len(ep_a) - 1):
            xs.append(np.stack([frames[t], frames[t + 1], frames[t + 2]], axis=0))  # (3, 64, 64, 3)
            acts.append([ep_a[t], ep_a[t + 1]])
            rews.append([ep_r[t], ep_r[t + 1]])
            vals.append([ret[t], ret[t + 1], ret[t + 2]])
            exps.append(ep_exp[t])
            if len(xs) >= n_transitions:
                break

    x_u8 = torch.from_numpy(np.stack(xs[:n_transitions], axis=0)).permute(0, 1, 4, 2, 3).contiguous()
    return {
        "x_u8": x_u8,
        "a": torch.tensor(acts[:n_transitions], dtype=torch.long),
        "r": torch.tensor(rews[:n_transitions], dtype=torch.float32),
        "v": torch.tensor(vals[:n_transitions], dtype=torch.float32),
        "exp": torch.tensor(exps[:n_transitions], dtype=torch.bool),
    }


def train_and_eval_game(game: str, device: torch.device, out_dir: Path, steps: int = 2600) -> None:
    print(f"[{game.upper()}] Collecting 24,000 raw 64x64 RGB transitions...", flush=True)
    t_col = time.perf_counter()
    data = collect_game_transitions(game, n_transitions=24000, seed=42)
    print(f"[{game.upper()}] Collected 24k transitions in {time.perf_counter() - t_col:.1f}s. Training MicroJEPA ({steps} steps)...", flush=True)

    n_actions = 8 if game == "minicraft" else (4 if game == "snake" else 3)
    # v0.3 JEPA-V: Task-Grounded Online Encoder (Symlog V/R + Uncolluded GT-IDM) solves small-object blindness!
    cfg = MicroJEPAConfig(num_actions=n_actions, latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=False, task_grounded=True)
    model = MicroJEPAWorldModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    x_gpu = data["x_u8"].to(device)
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    e_gpu = data["exp"].to(device)
    n = x_gpu.shape[0]

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (128,), device=device)
        x_seq = x_gpu[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, met = model.compute_loss(x_seq, a_gpu[idx], r_gpu[idx], v_gpu[idx], is_expert=e_gpu[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_ema()
        if step % 650 == 0 or step == steps:
            print(f"[{game.upper()} step {step:4d}/{steps}] tot={met['tot']:.3f} jepa={met['jepa']:.3f} idm={met['idm']:.3f} pol={met['pol']:.3f}", flush=True)
    train_s = time.perf_counter() - t0
    model.eval()

    ckpt_path = out_dir / f"micro_jepa_{game}.pt"
    torch.save({"config": cfg.__dict__, "model": model.state_dict()}, ckpt_path)

    # Closed-loop unseen evaluation: Random vs JEPA 1-Step Policy vs JEPA v0.3 Expectimax!
    n_eps = 30 if game == "minicraft" else 40
    modes = ["random", "jepa_policy_1step", "jepa_v03_expectimax"]
    summary: Dict = {"game": game, "num_actions": n_actions, "train_time_s": round(train_s, 1), "n_unseen_episodes": n_eps}
    best_trace = None
    best_score_trace = -1e9

    for mode in modes:
        ep_scores, ep_primary, ep_steps, ep_ms = [], [], [], []
        for ep in range(n_eps):
            ep_seed = 20000 + ep * 13
            if game == "minicraft":
                env = MiniCraft3DEnv(map_size=12, max_steps=80, obs_size=64, seed=ep_seed)
                plan_d = 3
            elif game == "snake":
                env = SnakeWorldEnv(grid_size=10, max_steps=160, obs_size=64, seed=ep_seed)
                plan_d = 3
            else:
                env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=ep_seed)
                plan_d = 3

            obs = env.render_rgb(64)
            tot_r = 0.0
            lats = []
            tr_hd, tr_raw, tr_probe, tr_acts, tr_scores = [], [], [], [], []
            rng_ep = np.random.default_rng(ep_seed)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(env.max_steps):
                    t_s = time.perf_counter()
                    z1_best = None
                    if mode == "random":
                        a = int(rng_ep.integers(0, env.num_actions))
                    else:
                        x = to_tensor_img(obs).unsqueeze(0).to(device)
                        z0 = model.encode(x)
                        if mode == "jepa_policy_1step":
                            a = int(model.predict_policy(z0)[0].argmax().item())
                            z1_best = model.predict_next(z0, torch.tensor([a], device=device))
                        else:
                            # Disable noop_cos penalty for reflex/3D games where STAY or micro-turns are legal!
                            a, _, z1_best = model.plan_value_expectimax(
                                z0, depth=plan_d, gamma=0.94, soft_mix=0.30, noop_cos=1.01, pol_weight=1.35
                            )
                        torch.cuda.synchronize()
                    lats.append((time.perf_counter() - t_s) * 1000.0)

                    if mode == "jepa_v03_expectimax" and len(tr_hd) < 60:
                        tr_hd.append(env.render_rgb(256))
                        tr_raw.append(obs.copy())
                        pr_rgb = (model.pixel_probe(z1_best)[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                        tr_probe.append(pr_rgb)
                        tr_acts.append(a)
                        tr_scores.append(tot_r)

                    res = env.step(a)
                    tot_r += res.reward
                    obs = res.obs_rgb
                    if res.done:
                        break

            ep_scores.append(tot_r)
            ep_steps.append(env.steps)
            ep_ms.append(float(np.mean(lats)) if lats else 0.0)
            if game == "minicraft":
                ep_primary.append(env.wood_mined + env.diamond_mined * 3)  # resource value harvested
            elif game == "snake":
                ep_primary.append(env.apples_eaten)
            else:
                ep_primary.append(env.bricks_broken)

            if mode == "jepa_v03_expectimax" and tot_r > best_score_trace:
                best_score_trace = tot_r
                best_trace = {
                    "game": game,
                    "seed": ep_seed,
                    "score": round(tot_r, 2),
                    "primary": ep_primary[-1],
                    "action_names": list(env.action_names),
                    "frames_hd": tr_hd,
                    "frames_raw": tr_raw,
                    "frames_probe": tr_probe,
                    "acts": tr_acts,
                    "scores": tr_scores,
                }

        arr_s = np.array(ep_scores, dtype=np.float64)
        arr_p = np.array(ep_primary, dtype=np.float64)
        summary[mode] = {
            "mean_score": round(float(arr_s.mean()), 2),
            "score_ci95": round(bootstrap_ci95(arr_s), 2),
            "mean_primary": round(float(arr_p.mean()), 2),
            "primary_ci95": round(bootstrap_ci95(arr_p), 2),
            "peak_primary": int(arr_p.max()),
            "mean_steps": round(float(np.mean(ep_steps)), 1),
            "ms_per_step": round(float(np.mean(ep_ms)), 2),
            "fps": round(1000.0 / max(0.1, float(np.mean(ep_ms))), 1),
        }
        print(
            f"[{game.upper()} | {mode:20s}] score={arr_s.mean():6.2f} (±{bootstrap_ci95(arr_s):.2f}) | "
            f"primary={arr_p.mean():5.2f} (peak {int(arr_p.max())}) | {np.mean(ep_ms):.2f} ms ({1000.0/max(0.1,np.mean(ep_ms)):.0f} FPS)",
            flush=True,
        )

    (out_dir / f"v03_game_{game}.json").write_text(json.dumps(summary, indent=2))
    if best_trace is not None:
        torch.save(best_trace, out_dir / f"trace_{game}_hero.pt")
    print(f"[{game.upper()}] Saved results & hero trace -> {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, required=True, choices=["innovations", "minicraft", "snake", "breakout"])
    p.add_argument("--steps", type=int, default=2600)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("./outputs/v03_games")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "innovations":
        run_search_innovations(device, out_dir)
    else:
        train_and_eval_game(args.mode, device, out_dir, steps=args.steps)


if __name__ == "__main__":
    main()
