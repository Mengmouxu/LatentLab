"""Wave F (v0.6): Head-to-Head Speed & Accuracy Benchmark — Traditional Automatic Control vs RL vs JEPA.

Runs concurrently across 4x NVIDIA H200 GPUs:
  --mode c01_pusht (GPU 0):
      Push-T Non-Prehensile Contact Manipulation across Clean, 3 Moving Distractors, and
      3 Same-Hue Camouflaged Distractors:
        * Classical Control: Privileged Linear PD, Privileged Hybrid PD, Privileged MPPI,
          Pixels-Only CV + Hybrid PD, Pixels-Only CV + MPPI
        * RL: Online Pixel-PPO (20k & 100k), Online DrQ-SAC (20k & 80k), Privileged State-SAC (20k & 80k),
          Offline Pixel-IQL (20k static), Offline Pixel-TD3+BC (20k static)
        * JEPA: CALI-JEPA Reactive Policy (0-step) + CEM Speed-Accuracy Pareto (N in {24, 48, 96, 192})
  --mode c02_tworoom_gui (GPU 1):
      1. Two-Room Doorway + Zero-Shot Runtime Red Hazard Injection (0 retraining!):
         Classical APF-PID vs Pixels-Only CV + Grid A* + PD vs Online PPO/DrQ-SAC vs Offline IQL/TD3+BC
         vs JEPA Pure CEM-L2 / Policy-CEM (+ runtime latent hazard repulsion z_avoid!)
      2. Closed-Loop Stateful GUI CUA (Clean & Animated Ad Banner):
         Zero-Rule Goal-Diff Servo vs Color-Template FSM vs Online PPO/DrQ-SAC (tracking destructive
         training-time [Delete] trap clicks!) vs Offline IQL/TD3+BC vs Task-Grounded CALI-JEPA
  --mode c03_driving_pomdp (GPU 2):
      Autonomous Driving + Overhead Bridge Occluder (Clean Occlusion & Roadside Red Clutter):
        * Classical Control: Privileged MPC, Memoryless CV + IDM/PD, CV + Kalman Filter (KF) + 7-Step MPC
        * RL: Single-Frame Pixel-PPO (20k & 100k), Temporal GRU-Pixel-PPO (20k & 100k),
          Online DrQ-SAC (20k & 80k), Privileged State-SAC (80k), Offline Pixel-IQL & TD3+BC (20k)
        * JEPA: Temporal GRU-JEPA (W=6) Reactive Policy & Policy-CEM (20k offline, 0 training crashes!)
  --mode c04_discrete_pareto (GPU 3):
      1. Discrete Reflex / Tactical / Combinatorial Showdown on Breakout, 2048, and Unseen Sokoban:
         Classical Lead-PD / Symbolic Heuristic / BFS vs Discrete Pixel-PPO (20k & 100k) vs
         Dueling Double-DQN + DrQ (20k & 80k) vs Micro-JEPA (Amortized Policy vs Expectimax / LTT-A*)
      2. Unified Hardware-Synchronized H200 Latency & Hz Profiler (p50/p99/mean ms & Hz across all methods).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentlab.envs import (  # noqa: E402
    BreakoutWorldEnv,
    DrivingOccluderEnv,
    Game2048Env,
    PushTContactEnv,
    SokobanEnv,
    StatefulGUICUAEnv,
    TwoRoomWallEnv,
)
from latentlab.envs.game2048 import expert_action_2048  # noqa: E402
from latentlab.models.classical_and_rl import (  # noqa: E402
    BreakoutClassicalPD,
    ContinuousPPOAgent,
    ContinuousSACAgent,
    DrivingKalmanMPCController,
    GUIClassicalController,
    OfflinePixelIQL,
    OfflinePixelTD3BC,
    PushTClassicalController,
    TwoRoomClassicalController,
    _full_state_obs,
    train_discrete_ppo,
    train_dueling_ddqn,
    train_offline_iql,
    train_offline_td3bc,
    train_online_ppo,
    train_online_sac,
)
from latentlab.models.continuous_jepa import (  # noqa: E402
    ContinuousActionJEPA,
    ContinuousJEPAConfig,
    epps_pulley_sigreg,
)
from latentlab.models.micro_jepa import MicroJEPAConfig  # noqa: E402
from scripts.repro.run_bestpaper_ablations import bootstrap_ci95  # noqa: E402
from scripts.repro.run_tiny_benchmarks import collect_2048_data, collect_sokoban_data, to_tensor_img, train_micro_jepa  # noqa: E402
from scripts.repro.run_v03_innovations import collect_game_transitions  # noqa: E402
from scripts.repro.run_waveA_latent_geometry import make_scheduler  # noqa: E402
from scripts.repro.run_waveE_probes_and_datamix import _pad_action, train_continuous_jepa  # noqa: E402


def _save(out_path: Path, payload: Dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))


def collect_dataset_with_dones(
    env_fn: Callable[[int], object],
    n_transitions: int,
    expert_ratio: float,
    action_dim: int,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Collects 3-frame transition windows + terminal done flags so Offline RL & JEPA share identical data."""
    rng = np.random.default_rng(seed)
    xs, acts, rews, vals, goals, exps, dones = [], [], [], [], [], [], []
    ep_idx = 0
    while len(xs) < n_transitions:
        env = env_fn(seed * 100 + ep_idx)
        ep_idx += 1
        goal_rgb = env.render_goal_rgb(64)  # type: ignore[attr-defined]
        frames = [env.render_rgb(64)]  # type: ignore[attr-defined]
        ep_a, ep_r, ep_e, ep_d = [], [], [], []
        ep_is_expert = bool(rng.random() < expert_ratio)
        done = False
        while not done:
            raw_d = env.action_dim  # type: ignore[attr-defined]
            if ep_is_expert:
                a_raw = np.clip(env.heuristic_expert_action() + rng.normal(0.0, 0.08, size=(raw_d,)), -1.0, 1.0)  # type: ignore[attr-defined]
                is_e = True
            else:
                if ep_a and rng.random() < 0.55:
                    prev_raw = ep_a[-1][:raw_d]
                    a_raw = np.clip(prev_raw + rng.uniform(-0.65, 0.65, size=(raw_d,)), -1.0, 1.0)
                else:
                    a_raw = rng.uniform(-1.0, 1.0, size=(raw_d,))
                is_e = False
            res = env.step(a_raw.astype(np.float32))  # type: ignore[attr-defined]
            frames.append(res.obs_rgb)
            ep_a.append(_pad_action(a_raw, action_dim))
            ep_r.append(float(res.reward))
            ep_e.append(is_e)
            ep_d.append(bool(res.done))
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
            dones.append([ep_d[t], ep_d[t + 1]])

    return {
        "x_u8": torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3).contiguous(),
        "xg_u8": torch.from_numpy(np.stack(goals)).permute(0, 3, 1, 2).contiguous(),
        "a": torch.from_numpy(np.stack(acts)).float(),
        "r": torch.tensor(rews, dtype=torch.float32),
        "v": torch.tensor(vals, dtype=torch.float32),
        "exp": torch.tensor(exps, dtype=torch.bool),
        "done": torch.tensor(dones, dtype=torch.bool),
    }


def _summarize_episodes(
    succ: List[float],
    lats_ms: List[float],
    covs: Optional[List[float]] = None,
    traps: Optional[List[float]] = None,
    crashes: Optional[List[float]] = None,
    hazards: Optional[List[float]] = None,
    extra: Optional[Dict] = None,
) -> Dict:
    arr = np.array(succ, dtype=np.float64)
    mean_ms = float(np.mean(lats_ms))
    p50_ms = float(np.percentile(lats_ms, 50))
    p99_ms = float(np.percentile(lats_ms, 99))
    out: Dict = {
        "sr_pct": round(float(arr.mean()), 1),
        "sr_ci95": round(bootstrap_ci95(arr), 1),
        "ms_per_step": round(mean_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p99_ms": round(p99_ms, 3),
        "hz": round(1000.0 / max(1e-4, mean_ms), 1),
    }
    if covs:
        out["coverage_mean"] = round(float(np.mean(covs)), 3)
    if traps:
        out["trap_rate_pct"] = round(float(np.mean(traps)), 1)
    if crashes:
        out["crash_rate_pct"] = round(float(np.mean(crashes)), 1)
    if hazards:
        out["hazard_hit_pct"] = round(float(np.mean(hazards)), 1)
    if extra:
        out.update(extra)
    return out


@torch.no_grad()
def eval_continuous_controller(
    env_fn: Callable[[int], object],
    act_fn: Callable[[object, np.ndarray, np.ndarray], np.ndarray],
    n_episodes: int = 40,
    seed_base: int = 70000,
    seed_stride: int = 31,
    reset_hook: Optional[Callable[[object], None]] = None,
    sync_cuda: bool = False,
    extra: Optional[Dict] = None,
) -> Dict:
    succ, lats, covs, traps, crashes, hazards = [], [], [], [], [], []
    for ep in range(n_episodes):
        env = env_fn(seed_base + ep * seed_stride)
        if reset_hook is not None:
            reset_hook(env)
        goal_rgb = env.render_goal_rgb(64)  # type: ignore[attr-defined]
        done = False
        last_info: Dict = {}
        while not done:
            rgb = env.render_rgb(64)  # type: ignore[attr-defined]
            if sync_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            act = act_fn(env, rgb, goal_rgb)
            if sync_cuda:
                torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            res = env.step(act[: env.action_dim])  # type: ignore[attr-defined]
            done = res.done
            last_info = res.info
        succ.append(100.0 if last_info.get("success", False) else 0.0)
        if "coverage" in last_info:
            covs.append(float(last_info["coverage"]))
        if "trapped" in last_info:
            traps.append(100.0 if last_info["trapped"] else 0.0)
        if "crashed" in last_info:
            crashes.append(100.0 if last_info["crashed"] else 0.0)
        if "hazard_hit" in last_info:
            hazards.append(100.0 if last_info["hazard_hit"] else 0.0)
    return _summarize_episodes(succ, lats, covs, traps, crashes, hazards, extra=extra)


def _eval_rl_agents_on_env(
    env_fn: Callable[[int], object],
    device: torch.device,
    ppo_agent: Optional[ContinuousPPOAgent] = None,
    sac_agent: Optional[ContinuousSACAgent] = None,
    iql_agent: Optional[OfflinePixelIQL] = None,
    td3_agent: Optional[OfflinePixelTD3BC] = None,
    n_episodes: int = 40,
    seed_base: int = 70000,
    seed_stride: int = 31,
) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    if ppo_agent is not None:
        h_box: Dict[str, Optional[torch.Tensor]] = {"h": None}

        def _rst_ppo(_e: object) -> None:
            h_box["h"] = None

        def _act_ppo(e: object, rgb: np.ndarray, _g: np.ndarray) -> np.ndarray:
            if ppo_agent.obs_mode == "pixel":
                inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
            else:
                inp = torch.from_numpy(_full_state_obs(e)).unsqueeze(0).float().to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(ppo_agent.obs_mode == "pixel")):
                a, h1 = ppo_agent.act_deterministic(inp, h_prev=h_box["h"])
            h_box["h"] = h1
            return a[0].float().cpu().numpy()

        out["ppo"] = eval_continuous_controller(
            env_fn, _act_ppo, n_episodes=n_episodes, seed_base=seed_base, seed_stride=seed_stride,
            reset_hook=_rst_ppo, sync_cuda=True,
        )

    if sac_agent is not None:
        def _act_sac(e: object, rgb: np.ndarray, _g: np.ndarray) -> np.ndarray:
            if sac_agent.obs_mode == "pixel":
                inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
            else:
                inp = torch.from_numpy(_full_state_obs(e)).unsqueeze(0).float().to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(sac_agent.obs_mode == "pixel")):
                a = sac_agent.act(inp, deterministic=True)
            return a[0].float().cpu().numpy()

        out["sac"] = eval_continuous_controller(
            env_fn, _act_sac, n_episodes=n_episodes, seed_base=seed_base, seed_stride=seed_stride, sync_cuda=True,
        )

    if iql_agent is not None:
        def _act_iql(_e: object, rgb: np.ndarray, g_rgb: np.ndarray) -> np.ndarray:
            s0 = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
            sg = torch.from_numpy(g_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a = iql_agent.act(torch.cat([s0, sg], dim=1))
            return a[0].float().cpu().numpy()

        out["iql"] = eval_continuous_controller(
            env_fn, _act_iql, n_episodes=n_episodes, seed_base=seed_base, seed_stride=seed_stride, sync_cuda=True,
        )

    if td3_agent is not None:
        def _act_td3(_e: object, rgb: np.ndarray, g_rgb: np.ndarray) -> np.ndarray:
            s0 = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
            sg = torch.from_numpy(g_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a = td3_agent.act(torch.cat([s0, sg], dim=1))
            return a[0].float().cpu().numpy()

        out["td3bc"] = eval_continuous_controller(
            env_fn, _act_td3, n_episodes=n_episodes, seed_base=seed_base, seed_stride=seed_stride, sync_cuda=True,
        )
    return out


# ===========================================================================
# MODE 1 (GPU 0): Push-T Contact Manipulation (Classical vs RL vs JEPA)
# ===========================================================================
def run_c01_pusht(device: torch.device, out_path: Path) -> None:
    state: Dict = {"experiment": "C-01_pusht_classical_vs_rl_vs_jepa", "regimes": {}}

    regimes = [
        ("clean", lambda s: PushTContactEnv(n_distractors=0, camouflage_distractor=False, seed=s)),
        ("distractors_3", lambda s: PushTContactEnv(n_distractors=3, camouflage_distractor=False, seed=s)),
        ("camouflaged_3", lambda s: PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=s)),
    ]

    for reg_idx, (reg_name, env_fn) in enumerate(regimes):
        print(f"\n[C-01 Push-T | {reg_name}] Running Classical Control baselines...", flush=True)
        rows: List[Dict] = []
        rng_mppi = np.random.default_rng(100)

        # 1. Classical Automatic Control (Privileged State & Pixels-Only CV)
        rows.append(
            eval_continuous_controller(
                env_fn,
                lambda e, _r, _g: PushTClassicalController.linear_pd_from_state(e.px, e.py, e.bx, e.by, e.gx, e.gy),  # type: ignore[attr-defined]
                extra={"family": "classical_privileged", "method": "Privileged Linear PD", "env_steps": 0, "train_time_s": 0.0},
            )
        )
        rows.append(
            eval_continuous_controller(
                env_fn,
                lambda e, _r, _g: PushTClassicalController.hybrid_pd_from_state(
                    e.px, e.py, e.bx, e.by, e.btheta, e.gx, e.gy, e.gtheta  # type: ignore[attr-defined]
                ),
                extra={"family": "classical_privileged", "method": "Privileged Geometric Hybrid-PD", "env_steps": 0, "train_time_s": 0.0},
            )
        )
        rows.append(
            eval_continuous_controller(
                env_fn,
                lambda e, _r, _g: PushTClassicalController.mppi_from_state(
                    e.px, e.py, e.bx, e.by, e.btheta, e.gx, e.gy, e.gtheta, rng_mppi  # type: ignore[attr-defined]
                ),
                extra={"family": "classical_privileged", "method": "Privileged Analytical MPPI (N=72, H=7)", "env_steps": 0, "train_time_s": 0.0},
            )
        )
        rows.append(
            eval_continuous_controller(
                env_fn,
                lambda _e, rgb, _g: PushTClassicalController.hybrid_pd_from_state(*PushTClassicalController.extract_pose_cv(rgb)),
                extra={"family": "classical_vision", "method": "Pixels CV (Color/PCA/3rd-Mom) + Hybrid-PD", "env_steps": 0, "train_time_s": 0.0},
            )
        )
        rows.append(
            eval_continuous_controller(
                env_fn,
                lambda _e, rgb, _g: PushTClassicalController.mppi_from_state(
                    *PushTClassicalController.extract_pose_cv(rgb), rng_mppi
                ),
                extra={"family": "classical_vision", "method": "Pixels CV + Analytical MPPI (N=72, H=7)", "env_steps": 0, "train_time_s": 0.0},
            )
        )

        # 2. Online RL (Pixel-PPO, DrQ-SAC, Privileged State-SAC at 20k matched & 80k/100k large budgets)
        print(f"[C-01 Push-T | {reg_name}] Training Online RL (PPO 20k/100k, DrQ-SAC 20k/80k, State-SAC 20k/80k)...", flush=True)
        for steps_b, tag_b in [(20000, "20k"), (100000, "100k")]:
            ppo_p, meta_p = train_online_ppo(env_fn, device, total_steps=steps_b, obs_mode="pixel", seed=42 + reg_idx)
            r_p = _eval_rl_agents_on_env(env_fn, device, ppo_agent=ppo_p)["ppo"]
            r_p.update({"family": "rl_online_pixel", "method": f"Online Pixel-PPO ({tag_b})", **meta_p})
            rows.append(r_p)

        for steps_b, tag_b in [(20000, "20k"), (80000, "80k")]:
            sac_p, meta_sp = train_online_sac(env_fn, device, total_steps=steps_b, obs_mode="pixel", seed=42 + reg_idx)
            r_sp = _eval_rl_agents_on_env(env_fn, device, sac_agent=sac_p)["sac"]
            r_sp.update({"family": "rl_online_pixel", "method": f"Online DrQ-SAC ({tag_b})", **meta_sp})
            rows.append(r_sp)

        if reg_name == "clean":
            for steps_b, tag_b in [(20000, "20k"), (80000, "80k")]:
                sac_st, meta_st = train_online_sac(env_fn, device, total_steps=steps_b, obs_mode="state", seed=42)
                r_st = _eval_rl_agents_on_env(env_fn, device, sac_agent=sac_st)["sac"]
                r_st.update({"family": "rl_online_privileged", "method": f"Privileged State-SAC ({tag_b})", **meta_st})
                rows.append(r_st)

        # 3. Shared 20k Offline Dataset (50:50 Expert:Play) -> Offline Pixel-IQL, TD3+BC, and CALI-JEPA!
        print(f"[C-01 Push-T | {reg_name}] Collecting shared 20k offline dataset -> IQL, TD3+BC, CALI-JEPA...", flush=True)
        off_data = collect_dataset_with_dones(env_fn, n_transitions=20000, expert_ratio=0.50, action_dim=2, seed=42 + reg_idx)

        iql_m, iql_s = train_offline_iql(off_data, device, action_dim=2, steps=2400)
        r_iql = _eval_rl_agents_on_env(env_fn, device, iql_agent=iql_m)["iql"]
        r_iql.update({"family": "rl_offline_pixel", "method": "Offline Pixel-IQL (20k static)", "env_steps": 20000, "train_time_s": iql_s})
        rows.append(r_iql)

        td3_m, td3_s = train_offline_td3bc(off_data, device, action_dim=2, steps=2400)
        r_td3 = _eval_rl_agents_on_env(env_fn, device, td3_agent=td3_m)["td3bc"]
        r_td3.update({"family": "rl_offline_pixel", "method": "Offline Pixel-TD3+BC (20k static)", "env_steps": 20000, "train_time_s": td3_s})
        rows.append(r_td3)

        jepa_m, jepa_s = train_continuous_jepa(off_data, device, action_dim=2, steps=2400, cali_weight=1.0, task_grounded=False)
        zg_cache: Dict[int, torch.Tensor] = {}

        def _get_zg(e: object, g_rgb: np.ndarray) -> torch.Tensor:
            eid = id(e)
            if eid not in zg_cache:
                xg_t = torch.from_numpy(g_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zg_cache[eid] = jepa_m.encode_target(xg_t)
            return zg_cache[eid]

        # Amortized 0-step reactive JEPA policy + CEM Speed-vs-Accuracy Pareto sweep!
        def _jepa_reactive(e: object, rgb: np.ndarray, g_rgb: np.ndarray) -> np.ndarray:
            xc = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0 = jepa_m.encode(xc)
                return jepa_m.predict_policy(z0, _get_zg(e, g_rgb))[0].float().cpu().numpy()

        rows.append(
            eval_continuous_controller(
                env_fn,
                _jepa_reactive,
                sync_cuda=True,
                extra={"family": "jepa", "method": "CALI-JEPA Reactive Policy (0-step)", "env_steps": 20000, "train_time_s": jepa_s},
            )
        )

        cem_configs = (
            [(24, 3, 2, "Fast CEM N=24 H=3"), (48, 4, 2, "Lite CEM N=48 H=4"), (96, 5, 3, "Std CEM N=96 H=5"), (192, 6, 4, "Deep CEM N=192 H=6")]
            if reg_name in ("clean", "distractors_3")
            else [(48, 4, 2, "Lite CEM N=48 H=4"), (96, 5, 3, "Std CEM N=96 H=5")]
        )
        for n_s, hor, n_it, c_lbl in cem_configs:
            zg_cache.clear()

            def _jepa_cem(e: object, rgb: np.ndarray, g_rgb: np.ndarray, ns: int = n_s, hh: int = hor, ni: int = n_it) -> np.ndarray:
                xc = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = jepa_m.encode(xc)
                    a = jepa_m.plan_cem(
                        z0, _get_zg(e, g_rgb), horizon=hh, num_samples=ns,
                        num_elites=max(4, ns // 6), num_iters=ni, mode="policy_anchored",
                    )
                return a.numpy()

            rows.append(
                eval_continuous_controller(
                    env_fn,
                    _jepa_cem,
                    sync_cuda=True,
                    extra={"family": "jepa", "method": f"CALI-JEPA {c_lbl}", "env_steps": 20000, "train_time_s": jepa_s},
                )
            )

        state["regimes"][reg_name] = rows
        print(f"[C-01 Push-T | {reg_name} DONE] {len(rows)} methods saved.", flush=True)
        _save(out_path, state)


# ===========================================================================
# MODE 2 (GPU 1): Two-Room (+ Zero-Shot Runtime Hazard) & Stateful GUI CUA
# ===========================================================================
def run_c02_tworoom_gui(device: torch.device, out_path: Path) -> None:
    state: Dict = {"experiment": "C-02_tworoom_runtime_hazard_and_stateful_gui"}

    # --- PART A: Two-Room Doorway + Zero-Shot Runtime Hazard Injection ---
    print("\n[C-02 Two-Room] Training on normal Two-Room, testing Normal & Zero-Shot Runtime Red Hazard...", flush=True)
    tr_norm_fn = lambda s: TwoRoomWallEnv(runtime_hazard=False, seed=s)  # noqa: E731
    tr_haz_fn = lambda s: TwoRoomWallEnv(runtime_hazard=True, seed=s)  # noqa: E731

    ppo_20, m_ppo20 = train_online_ppo(tr_norm_fn, device, total_steps=20000, obs_mode="pixel", seed=77)
    ppo_100, m_ppo100 = train_online_ppo(tr_norm_fn, device, total_steps=100000, obs_mode="pixel", seed=77)
    sac_20, m_sac20 = train_online_sac(tr_norm_fn, device, total_steps=20000, obs_mode="pixel", seed=77)
    sac_80, m_sac80 = train_online_sac(tr_norm_fn, device, total_steps=80000, obs_mode="pixel", seed=77)

    tr_data = collect_dataset_with_dones(tr_norm_fn, n_transitions=20000, expert_ratio=0.45, action_dim=2, seed=77)
    iql_tr, iql_s = train_offline_iql(tr_data, device, action_dim=2, steps=2200)
    td3_tr, td3_s = train_offline_td3bc(tr_data, device, action_dim=2, steps=2200)
    jepa_tr, jepa_s = train_continuous_jepa(tr_data, device, action_dim=2, steps=2200, cali_weight=0.5, task_grounded=False)

    tworoom_res: Dict[str, List[Dict]] = {}
    for eval_tag, e_fn, is_haz in [("normal_in_dist", tr_norm_fn, False), ("zeroshot_runtime_hazard", tr_haz_fn, True)]:
        r_list: List[Dict] = []
        r_list.append(
            eval_continuous_controller(
                e_fn,
                lambda e, _r, _g: TwoRoomClassicalController.apf_from_state(e.ax, e.ay, e.gx, e.gy),  # type: ignore[attr-defined]
                n_episodes=50,
                extra={"family": "classical_privileged", "method": "Classical APF / PID (Potential Field)", "env_steps": 0, "train_time_s": 0.0},
            )
        )
        r_list.append(
            eval_continuous_controller(
                e_fn,
                lambda _e, rgb, _g: TwoRoomClassicalController.vision_grid_astar_pd(rgb),
                n_episodes=50,
                extra={"family": "classical_vision", "method": "Pixels CV + 32x32 Grid A* + PD", "env_steps": 0, "train_time_s": 0.0},
            )
        )

        for ag, lbl, meta in [
            (ppo_20, "Online Pixel-PPO (20k)", m_ppo20),
            (ppo_100, "Online Pixel-PPO (100k)", m_ppo100),
        ]:
            rr = _eval_rl_agents_on_env(e_fn, device, ppo_agent=ag, n_episodes=50)["ppo"]
            rr.update({"family": "rl_online_pixel", "method": lbl, **meta})
            r_list.append(rr)

        for ag, lbl, meta in [
            (sac_20, "Online DrQ-SAC (20k)", m_sac20),
            (sac_80, "Online DrQ-SAC (80k)", m_sac80),
        ]:
            rr = _eval_rl_agents_on_env(e_fn, device, sac_agent=ag, n_episodes=50)["sac"]
            rr.update({"family": "rl_online_pixel", "method": lbl, **meta})
            r_list.append(rr)

        rr_iql = _eval_rl_agents_on_env(e_fn, device, iql_agent=iql_tr, n_episodes=50)["iql"]
        rr_iql.update({"family": "rl_offline_pixel", "method": "Offline Pixel-IQL (20k static)", "env_steps": 20000, "train_time_s": iql_s})
        r_list.append(rr_iql)

        rr_td3 = _eval_rl_agents_on_env(e_fn, device, td3_agent=td3_tr, n_episodes=50)["td3bc"]
        rr_td3.update({"family": "rl_offline_pixel", "method": "Offline Pixel-TD3+BC (20k static)", "env_steps": 20000, "train_time_s": td3_s})
        r_list.append(rr_td3)

        # JEPA evaluations (Pure CEM-L2, Reactive BC, and Policy-CEM with runtime latent hazard repulsion!)
        for j_mode, j_lbl, av_w in [
            ("pure_l2", "JEPA Pure CEM-L2 (No Value/Prior)", 0.0),
            ("bc", "JEPA Reactive Policy (0-step)", 0.0),
            ("policy_anchored", "JEPA Policy-CEM (No Hazard Cost)" if is_haz else "JEPA Policy-CEM (N=96, H=6)", 0.0),
        ] + ([("policy_anchored", "JEPA Policy-CEM + Zero-Shot Latent Hazard Repulsion", 2.4)] if is_haz else []):
            z_cache: Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}

            def _act_jtr(e: object, rgb: np.ndarray, g_rgb: np.ndarray, jm: str = j_mode, aw: float = av_w) -> np.ndarray:
                eid = id(e)
                if eid not in z_cache:
                    xgt = torch.from_numpy(g_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        zg_t = jepa_tr.encode_target(xgt)
                        if aw > 0.0:
                            xh = torch.from_numpy(e.render_hazard_probe_rgb(64)).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)  # type: ignore[attr-defined]
                            zh_t = jepa_tr.encode_target(xh)
                        else:
                            zh_t = None
                    z_cache[eid] = (zg_t, zh_t)
                zg_t, zh_t = z_cache[eid]
                xc = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = jepa_tr.encode(xc)
                    if jm == "bc":
                        return jepa_tr.predict_policy(z0, zg_t)[0].float().cpu().numpy()
                    a = jepa_tr.plan_cem(
                        z0, zg_t, horizon=6, num_samples=96, num_elites=16, num_iters=3,
                        mode=jm, anchor_weight=(0.12 if aw > 0.0 else 0.35),
                        z_avoid=zh_t, avoid_weight=aw,
                    )
                return a.numpy()

            r_list.append(
                eval_continuous_controller(
                    e_fn, _act_jtr, n_episodes=50, sync_cuda=True,
                    extra={"family": "jepa", "method": j_lbl, "env_steps": 20000, "train_time_s": jepa_s},
                )
            )
        tworoom_res[eval_tag] = r_list
    state["tworoom_results"] = tworoom_res
    _save(out_path, state)

    # --- PART B: Closed-Loop Stateful GUI CUA (Clean & Animated Ad Distractor) ---
    gui_res: Dict[str, List[Dict]] = {}
    for ad_flag, g_tag in [(False, "clean_gui"), (True, "animated_ad_gui")]:
        print(f"\n[C-02 Stateful GUI | {g_tag}] Running Classical, Online RL, Offline RL, and JEPA...", flush=True)
        g_fn = lambda s, af=ad_flag: StatefulGUICUAEnv(ad_distractor=af, seed=s)  # noqa: E731
        g_rows: List[Dict] = []

        g_rows.append(
            eval_continuous_controller(
                g_fn,
                lambda _e, rgb, g_rgb: GUIClassicalController.zero_rule_goal_diff_servo(rgb, g_rgb),
                n_episodes=50,
                extra={"family": "classical_vision", "method": "Zero-Rule Pixel-Diff PD Servo", "env_steps": 0, "train_time_s": 0.0, "train_trap_or_crash_episodes": 0},
            )
        )
        g_rows.append(
            eval_continuous_controller(
                g_fn,
                lambda _e, rgb, _g: GUIClassicalController.color_template_fsm_pd(rgb),
                n_episodes=50,
                extra={"family": "classical_vision", "method": "Hardcoded Color-Template 3-Stage FSM + PD", "env_steps": 0, "train_time_s": 0.0, "train_trap_or_crash_episodes": 0},
            )
        )

        for steps_b, tag_b in [(20000, "20k"), (100000, "100k")]:
            g_ppo, gm_ppo = train_online_ppo(g_fn, device, total_steps=steps_b, obs_mode="pixel", seed=55 + int(ad_flag))
            rp = _eval_rl_agents_on_env(g_fn, device, ppo_agent=g_ppo, n_episodes=50)["ppo"]
            rp.update({"family": "rl_online_pixel", "method": f"Online Pixel-PPO ({tag_b})", **gm_ppo})
            g_rows.append(rp)

        for steps_b, tag_b in [(20000, "20k"), (80000, "80k")]:
            g_sac, gm_sac = train_online_sac(g_fn, device, total_steps=steps_b, obs_mode="pixel", seed=55 + int(ad_flag))
            rs = _eval_rl_agents_on_env(g_fn, device, sac_agent=g_sac, n_episodes=50)["sac"]
            rs.update({"family": "rl_online_pixel", "method": f"Online DrQ-SAC ({tag_b})", **gm_sac})
            g_rows.append(rs)

        g_data = collect_dataset_with_dones(g_fn, n_transitions=20000, expert_ratio=0.50, action_dim=3, seed=55 + int(ad_flag))
        g_iql, gi_s = train_offline_iql(g_data, device, action_dim=3, steps=2400)
        ri = _eval_rl_agents_on_env(g_fn, device, iql_agent=g_iql, n_episodes=50)["iql"]
        ri.update({"family": "rl_offline_pixel", "method": "Offline Pixel-IQL (20k static)", "env_steps": 20000, "train_time_s": gi_s, "train_trap_or_crash_episodes": 0})
        g_rows.append(ri)

        g_td3, gt_s = train_offline_td3bc(g_data, device, action_dim=3, steps=2400)
        rt = _eval_rl_agents_on_env(g_fn, device, td3_agent=g_td3, n_episodes=50)["td3bc"]
        rt.update({"family": "rl_offline_pixel", "method": "Offline Pixel-TD3+BC (20k static)", "env_steps": 20000, "train_time_s": gt_s, "train_trap_or_crash_episodes": 0})
        g_rows.append(rt)

        g_jepa, gj_s = train_continuous_jepa(g_data, device, action_dim=3, steps=2400, cali_weight=1.0, task_grounded=True)
        for j_m, j_l in [("bc", "Task-Grounded CALI-JEPA Policy (0-step)"), ("policy_anchored", "Task-Grounded CALI-JEPA Safety-CEM")]:
            zg_c: Dict[int, torch.Tensor] = {}

            def _act_jg(e: object, rgb: np.ndarray, g_rgb: np.ndarray, jm: str = j_m) -> np.ndarray:
                eid = id(e)
                if eid not in zg_c:
                    xgt = torch.from_numpy(g_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        zg_c[eid] = g_jepa.encode_target(xgt)
                xc = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device).div_(255.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = g_jepa.encode(xc)
                    if jm == "bc":
                        return g_jepa.predict_policy(z0, zg_c[eid])[0].float().cpu().numpy()
                    return g_jepa.plan_cem(z0, zg_c[eid], horizon=4, num_samples=80, num_elites=14, num_iters=3, mode=jm).numpy()

            g_rows.append(
                eval_continuous_controller(
                    g_fn, _act_jg, n_episodes=50, sync_cuda=True,
                    extra={"family": "jepa", "method": j_l, "env_steps": 20000, "train_time_s": gj_s, "train_trap_or_crash_episodes": 0},
                )
            )
        gui_res[g_tag] = g_rows
        state["gui_results"] = gui_res
        _save(out_path, state)


# ===========================================================================
# MODE 3 (GPU 2): Autonomous Driving + Bridge Occluder POMDP
# ===========================================================================
def _train_and_eval_gru_jepa_driving(
    env_fn: Callable[[int], DrivingOccluderEnv],
    device: torch.device,
    w_ctx: int = 6,
    steps: int = 2200,
) -> Tuple[Dict, Dict]:
    """Trains Temporal GRU-JEPA (W=6) on ~20k transitions and evaluates Reactive Policy & Policy-CEM."""
    rng = np.random.default_rng(42)
    ep_f_list, ep_a_list, refs = [], [], []
    rews_all, vals_all, exps_all = [], [], []
    goal_rgb_ref = env_fn(0).render_goal_rgb(64)

    total_tr = 0
    ep = 0
    while total_tr < 20000:
        env = env_fn(4000 + ep)
        ep += 1
        fs = [env.render_rgb(64)]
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
            total_tr += 1
            if total_tr >= 20000:
                break

    f_off, a_off, cf, ca = [], [], 0, 0
    for ef, ea in zip(ep_f_list, ep_a_list):
        f_off.append(cf)
        a_off.append(ca)
        cf += ef.shape[0]
        ca += ea.shape[0]
    all_f = torch.cat(ep_f_list, dim=0).to(device)
    all_a = torch.cat(ep_a_list, dim=0).to(device)
    n_tot = len(refs)
    fi_tbl = np.zeros((n_tot, w_ctx + 1), dtype=np.int64)
    ai_tbl = np.zeros((n_tot, w_ctx), dtype=np.int64)
    for si, (ei, t) in enumerate(refs):
        fo, ao = f_off[ei], a_off[ei]
        for k in range(w_ctx + 1):
            fi_tbl[si, k] = fo + max(0, t - w_ctx + 1 + k)
        for k in range(w_ctx):
            ai_tbl[si, k] = ao + max(0, t - w_ctx + 1 + k)
    fi_gpu = torch.from_numpy(fi_tbl).to(device)
    ai_gpu = torch.from_numpy(ai_tbl).to(device)
    r_gpu = torch.tensor(rews_all, dtype=torch.float32, device=device)
    v_gpu = torch.tensor(vals_all, dtype=torch.float32, device=device)
    e_gpu = torch.tensor(exps_all, dtype=torch.bool, device=device)
    xg_1 = torch.from_numpy(goal_rgb_ref).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

    torch.manual_seed(42)
    np.random.seed(42)
    cfg = ContinuousJEPAConfig(action_dim=2, latent_dim=256, ctrl_dim=48, n_layers=4, n_heads=8, temporal_gru=True)
    model = ContinuousActionJEPA(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, steps, 0.10)
    symlog = lambda y: torch.sign(y) * torch.log1p(y.abs())  # noqa: E731

    t0 = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(0, n_tot, (128,), device=device)
        f_cur = all_f[fi_gpu[idx, :w_ctx]].float().div_(255.0)
        f_nxt = all_f[fi_gpu[idx, 1 : w_ctx + 1]].float().div_(255.0)
        pa_cur = all_a[ai_gpu[idx, : w_ctx - 1]]
        pa_nxt = all_a[ai_gpu[idx, 1:w_ctx]]
        a_t = all_a[ai_gpu[idx, w_ctx - 1]]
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
            c0, c1 = model.project_controllable(z0), model.project_controllable(z1_t.detach())
            l_cali = F.smooth_l1_loss(model.ctrl_idm_1(torch.cat([c0, c1, c1 - c0], dim=-1)).float(), a_t.float())
            em = e_gpu[idx]
            l_pol = (
                F.smooth_l1_loss(model.predict_policy(z0[em], zg_t[em]).float(), a_t[em].float())
                if bool(em.any().item())
                else l_jepa.new_tensor(0.0)
            )
            l_val = F.smooth_l1_loss(model.predict_value(z0, zg_t).float(), symlog(v_gpu[idx]))
            l_rew = F.smooth_l1_loss(model.predict_reward(z0, a_t).float(), symlog(r_gpu[idx]))
            loss = l_jepa + 0.10 * l_sig + 0.50 * l_idm + 0.50 * l_cali + 0.65 * l_pol + 0.40 * l_val + 0.30 * l_rew
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema()
    tr_s = round(time.perf_counter() - t0, 1)
    model.eval()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        zg = model.encode_target(xg_1)

    res_pair = []
    for use_cem, m_lbl in [(False, "Temporal GRU-JEPA Reactive Policy (W=6)"), (True, "Temporal GRU-JEPA Policy-CEM (W=6)")]:
        succ, crashes, lats = [], [], []
        for ep_i in range(50):
            env = env_fn(62000 + ep_i * 19)
            f_buf = [env.render_rgb(64)] * w_ctx
            a_buf = [np.zeros(2, dtype=np.float32)] * (w_ctx - 1)
            done = False
            last_info: Dict = {}
            while not done:
                ft = torch.from_numpy(np.stack(f_buf)).permute(0, 3, 1, 2).unsqueeze(0).float().to(device).div_(255.0)
                at_h = torch.from_numpy(np.stack(a_buf)).unsqueeze(0).float().to(device)
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = model.encode_sequence(ft, prev_actions=at_h)
                    if use_cem:
                        act = model.plan_cem(z0, zg, horizon=5, num_samples=80, num_elites=14, num_iters=3, mode="policy_anchored").numpy()
                    else:
                        act = model.predict_policy(z0, zg)[0].float().cpu().numpy()
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - tp0) * 1000.0)
                res = env.step(act)
                f_buf = f_buf[1:] + [res.obs_rgb]
                a_buf = a_buf[1:] + [act]
                done = res.done
                last_info = res.info
            succ.append(100.0 if last_info.get("success", False) else 0.0)
            crashes.append(100.0 if last_info.get("crashed", False) else 0.0)
        res_pair.append(
            _summarize_episodes(
                succ, lats, crashes=crashes,
                extra={"family": "jepa", "method": m_lbl, "env_steps": 20000, "train_time_s": tr_s, "train_trap_or_crash_episodes": 0},
            )
        )
    return res_pair[0], res_pair[1]


def run_c03_driving_pomdp(device: torch.device, out_path: Path) -> None:
    state: Dict = {"experiment": "C-03_driving_occlusion_classical_kf_vs_rl_vs_gru_jepa", "regimes": {}}

    for clut_flag, d_tag in [(False, "clean_bridge_occlusion"), (True, "roadside_crimson_clutter")]:
        print(f"\n[C-03 Driving | {d_tag}] Running Classical KF+MPC, Online RL (PPO/GRU-PPO/SAC), Offline RL & GRU-JEPA...", flush=True)
        d_fn = lambda s, cf=clut_flag: DrivingOccluderEnv(enable_occluder=True, roadside_clutter=cf, seed=s)  # noqa: E731
        rows: List[Dict] = []

        # 1. Privileged Oracle MPC & Vision CV + Memoryless IDM vs Vision CV + Kalman Filter + MPC
        rows.append(
            eval_continuous_controller(
                d_fn,
                lambda e, _r, _g: e.heuristic_expert_action(),  # type: ignore[attr-defined]
                n_episodes=50, seed_base=62000, seed_stride=19,
                extra={"family": "classical_privileged", "method": "Privileged True-State 7-Step MPC", "env_steps": 0, "train_time_s": 0.0, "train_trap_or_crash_episodes": 0},
            )
        )

        mem_no = DrivingKalmanMPCController(use_kalman_memory=False)
        rows.append(
            eval_continuous_controller(
                d_fn,
                lambda _e, rgb, _g: mem_no.step_from_rgb(rgb),
                n_episodes=50, seed_base=62000, seed_stride=19,
                reset_hook=lambda _e: mem_no.reset(),
                extra={"family": "classical_vision", "method": "Pixels CV + Memoryless IDM/PD", "env_steps": 0, "train_time_s": 0.0, "train_trap_or_crash_episodes": 0},
            )
        )

        kf_ctrl = DrivingKalmanMPCController(use_kalman_memory=True)
        rows.append(
            eval_continuous_controller(
                d_fn,
                lambda _e, rgb, _g: kf_ctrl.step_from_rgb(rgb),
                n_episodes=50, seed_base=62000, seed_stride=19,
                reset_hook=lambda _e: kf_ctrl.reset(),
                extra={"family": "classical_vision", "method": "Pixels CV + Kalman Filter (KF) + 7-Step MPC", "env_steps": 0, "train_time_s": 0.0, "train_trap_or_crash_episodes": 0},
            )
        )

        # 2. Online RL: Single-Frame Pixel-PPO, Temporal GRU-Pixel-PPO, DrQ-SAC, and Privileged State-SAC
        for use_gru, g_lbl in [(False, "Online Markov Pixel-PPO"), (True, "Online Temporal GRU-Pixel-PPO")]:
            for sb, tb in [(20000, "20k"), (100000, "100k")]:
                ag, meta = train_online_ppo(d_fn, device, total_steps=sb, obs_mode="pixel", temporal_gru=use_gru, seed=61 + int(clut_flag))
                rr = _eval_rl_agents_on_env(d_fn, device, ppo_agent=ag, n_episodes=50, seed_base=62000, seed_stride=19)["ppo"]
                rr.update({"family": "rl_online_pixel", "method": f"{g_lbl} ({tb})", **meta})
                rows.append(rr)

        for sb, tb in [(20000, "20k"), (80000, "80k")]:
            ag_s, meta_s = train_online_sac(d_fn, device, total_steps=sb, obs_mode="pixel", seed=61 + int(clut_flag))
            rr_s = _eval_rl_agents_on_env(d_fn, device, sac_agent=ag_s, n_episodes=50, seed_base=62000, seed_stride=19)["sac"]
            rr_s.update({"family": "rl_online_pixel", "method": f"Online DrQ-SAC ({tb})", **meta_s})
            rows.append(rr_s)

        if not clut_flag:
            ag_st, meta_st = train_online_sac(d_fn, device, total_steps=80000, obs_mode="state", seed=61)
            rr_st = _eval_rl_agents_on_env(d_fn, device, sac_agent=ag_st, n_episodes=50, seed_base=62000, seed_stride=19)["sac"]
            rr_st.update({"family": "rl_online_privileged", "method": "Privileged State-SAC (80k)", **meta_st})
            rows.append(rr_st)

        # 3. Offline RL (20k static) & Temporal GRU-JEPA (20k static)
        d_data = collect_dataset_with_dones(d_fn, n_transitions=20000, expert_ratio=0.60, action_dim=2, seed=61 + int(clut_flag))
        d_iql, di_s = train_offline_iql(d_data, device, action_dim=2, steps=2200)
        r_di = _eval_rl_agents_on_env(d_fn, device, iql_agent=d_iql, n_episodes=50, seed_base=62000, seed_stride=19)["iql"]
        r_di.update({"family": "rl_offline_pixel", "method": "Offline Pixel-IQL (20k static)", "env_steps": 20000, "train_time_s": di_s, "train_trap_or_crash_episodes": 0})
        rows.append(r_di)

        d_td3, dt_s = train_offline_td3bc(d_data, device, action_dim=2, steps=2200)
        r_dt = _eval_rl_agents_on_env(d_fn, device, td3_agent=d_td3, n_episodes=50, seed_base=62000, seed_stride=19)["td3bc"]
        r_dt.update({"family": "rl_offline_pixel", "method": "Offline Pixel-TD3+BC (20k static)", "env_steps": 20000, "train_time_s": dt_s, "train_trap_or_crash_episodes": 0})
        rows.append(r_dt)

        r_jpol, r_jcem = _train_and_eval_gru_jepa_driving(d_fn, device, w_ctx=6, steps=2200)
        rows.extend([r_jpol, r_jcem])

        state["regimes"][d_tag] = rows
        _save(out_path, state)


# ===========================================================================
# MODE 4 (GPU 3): Discrete Reflex / Tactical / Combinatorial + Latency Matrix
# ===========================================================================
def run_c04_discrete_pareto(device: torch.device, out_path: Path) -> None:
    state: Dict = {"experiment": "C-04_discrete_arcade_puzzle_showdown_and_latency_matrix"}

    # --- 1. BREAKOUT (Reflex Control: Classical Lead-PD vs PPO vs DDQN vs Micro-JEPA) ---
    print("\n[C-04 Breakout] Running Classical PD, Pixel-PPO, Dueling-DDQN, and Micro-JEPA...", flush=True)
    brk_rows: List[Dict] = []

    for mode_c, lbl_c, fam_c in [
        ("priv", "Privileged 1D Lead-PD Servo", "classical_privileged"),
        ("vis", "Pixels CV (Ball+Trail) Lead-PD Servo", "classical_vision"),
    ]:
        brks, lats = [], []
        for ep in range(40):
            env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
            done = False
            while not done:
                rgb = env.render_rgb(64)
                t0 = time.perf_counter()
                a = BreakoutClassicalPD.privileged_pd(env) if mode_c == "priv" else BreakoutClassicalPD.vision_cv_pd(rgb)
                lats.append((time.perf_counter() - t0) * 1000.0)
                done = env.step(a).done
            brks.append(float(env.bricks_broken))
        arr = np.array(brks)
        brk_rows.append({
            "family": fam_c, "method": lbl_c, "env_steps": 0, "train_time_s": 0.0,
            "bricks_mean": round(float(arr.mean()), 2), "bricks_ci95": round(bootstrap_ci95(arr), 2),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })

    def _make_brk(s: int) -> Tuple[object, np.ndarray]:
        e = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=s)
        return e, e.render_rgb(64)

    def _step_brk(e: object, a: int) -> Tuple[np.ndarray, float, bool, Dict]:
        r = e.step(a)  # type: ignore[attr-defined]
        return r.obs_rgb, r.reward, r.done, r.info

    for sb, tb in [(20000, "20k"), (100000, "100k")]:
        b_ppo, t_s = train_discrete_ppo(_step_brk, _make_brk, 3, device, total_steps=sb, seed=42)
        brks, lats = [], []
        for ep in range(40):
            env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
            done = False
            while not done:
                xt = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a = int(b_ppo.act_greedy(xt)[0].item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                done = env.step(a).done
            brks.append(float(env.bricks_broken))
        arr = np.array(brks)
        brk_rows.append({
            "family": "rl_online_pixel", "method": f"Online Pixel-PPO ({tb})", "env_steps": sb, "train_time_s": t_s,
            "bricks_mean": round(float(arr.mean()), 2), "bricks_ci95": round(bootstrap_ci95(arr), 2),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })

    for sb, tb in [(20000, "20k"), (80000, "80k")]:
        b_dqn, t_s = train_dueling_ddqn(_step_brk, _make_brk, 3, device, total_steps=sb, seed=42)
        brks, lats = [], []
        for ep in range(40):
            env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
            done = False
            while not done:
                xt = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a = int(b_dqn(xt)[0].argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                done = env.step(a).done
            brks.append(float(env.bricks_broken))
        arr = np.array(brks)
        brk_rows.append({
            "family": "rl_online_pixel", "method": f"Online Dueling-DDQN + DrQ ({tb})", "env_steps": sb, "train_time_s": t_s,
            "bricks_mean": round(float(arr.mean()), 2), "bricks_ci95": round(bootstrap_ci95(arr), 2),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })

    brk_data = collect_game_transitions("breakout", n_transitions=20000, seed=42)
    t0_j = time.perf_counter()
    j_brk = train_micro_jepa(brk_data, MicroJEPAConfig(num_actions=3, latent_dim=256, n_layers=4, n_heads=8, goal_conditioned=False), device, steps=2200, lr=8e-4, label="Breakout-JEPA")
    jb_s = round(time.perf_counter() - t0_j, 1)
    for use_srch, j_lbl in [(False, "Micro-JEPA Policy (0-step, 20k)"), (True, "Micro-JEPA Expectimax d=2 (20k)")]:
        brks, lats = [], []
        for ep in range(40):
            env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
            done = False
            while not done:
                xt = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = j_brk.encode(xt)
                    a = int(j_brk.plan_value_expectimax(z0, depth=2, noop_cos=1.01)[0]) if use_srch else int(j_brk.predict_policy(z0)[0].argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                done = env.step(a).done
            brks.append(float(env.bricks_broken))
        arr = np.array(brks)
        brk_rows.append({
            "family": "jepa", "method": j_lbl, "env_steps": 20000, "train_time_s": jb_s,
            "bricks_mean": round(float(arr.mean()), 2), "bricks_ci95": round(bootstrap_ci95(arr), 2),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })
    state["breakout_results"] = brk_rows
    _save(out_path, state)

    # --- 2. 2048 (Stochastic Tactical Grid: Symbolic Heuristic vs PPO vs DDQN vs JEPA) ---
    print("\n[C-04 2048] Running Symbolic Expectimax, Pixel-PPO, Dueling-DDQN, and Micro-JEPA...", flush=True)
    g2048_rows: List[Dict] = []

    scs, lats = [], []
    for g in range(30):
        env = Game2048Env(seed=10000 + g)
        while not env.is_done() and env.steps < 600:
            t0 = time.perf_counter()
            a = expert_action_2048(env.board)
            lats.append((time.perf_counter() - t0) * 1000.0)
            env.step(a)
        scs.append(float(env.score))
    g2048_rows.append({
        "family": "classical_privileged", "method": "Privileged Symbolic 2-Ply Snake-Weight Search",
        "env_steps": 0, "train_time_s": 0.0,
        "score_mean": round(float(np.mean(scs)), 1), "score_ci95": round(bootstrap_ci95(np.array(scs)), 1),
        "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
    })

    def _make_2048(s: int) -> Tuple[object, np.ndarray]:
        e = Game2048Env(seed=s)
        return e, Game2048Env.render_rgb(e.board, size=64, show_text=True)

    def _step_2048(e: object, a: int) -> Tuple[np.ndarray, float, bool, Dict]:
        _, raw_r, done, info = e.step(a)  # type: ignore[attr-defined]
        shaped_r = math.log2(1.0 + raw_r) * 0.25 if info["changed"] else -0.15
        if not info["changed"] and e.steps >= 180:  # type: ignore[attr-defined]
            done = True
        return Game2048Env.render_rgb(e.board, size=64, show_text=True), shaped_r, done, info  # type: ignore[attr-defined]

    for sb, tb in [(20000, "20k"), (100000, "100k")]:
        p_2048, ts = train_discrete_ppo(_step_2048, _make_2048, 4, device, total_steps=sb, seed=42)
        scs, lats = [], []
        for g in range(30):
            env = Game2048Env(seed=10000 + g)
            while not env.is_done() and env.steps < 600:
                legal = env.legal_actions()
                xt = to_tensor_img(Game2048Env.render_rgb(env.board, 64, True)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = p_2048.actor(p_2048.backbone(xt).float())[0]
                    m = torch.full((4,), -1e9, device=device)
                    m[legal] = 0.0
                    a = int((logits + m).argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                env.step(a)
            scs.append(float(env.score))
        g2048_rows.append({
            "family": "rl_online_pixel", "method": f"Online Pixel-PPO ({tb})", "env_steps": sb, "train_time_s": ts,
            "score_mean": round(float(np.mean(scs)), 1), "score_ci95": round(bootstrap_ci95(np.array(scs)), 1),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })

    for sb, tb in [(20000, "20k"), (80000, "80k")]:
        q_2048, ts = train_dueling_ddqn(_step_2048, _make_2048, 4, device, total_steps=sb, seed=42)
        scs, lats = [], []
        for g in range(30):
            env = Game2048Env(seed=10000 + g)
            while not env.is_done() and env.steps < 600:
                legal = env.legal_actions()
                xt = to_tensor_img(Game2048Env.render_rgb(env.board, 64, True)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    qv = q_2048(xt)[0]
                    m = torch.full((4,), -1e9, device=device)
                    m[legal] = 0.0
                    a = int((qv + m).argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                env.step(a)
            scs.append(float(env.score))
        g2048_rows.append({
            "family": "rl_online_pixel", "method": f"Online Dueling-DDQN + DrQ ({tb})", "env_steps": sb, "train_time_s": ts,
            "score_mean": round(float(np.mean(scs)), 1), "score_ci95": round(bootstrap_ci95(np.array(scs)), 1),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })

    d_2048 = collect_2048_data(n_transitions=20000, seed=42)
    t0_j = time.perf_counter()
    j_2048 = train_micro_jepa(d_2048, MicroJEPAConfig(num_actions=4, latent_dim=256, n_layers=4, n_heads=8, goal_conditioned=False), device, steps=2400, lr=1.2e-3, label="2048-JEPA")
    j2_s = round(time.perf_counter() - t0_j, 1)
    for depth_k, j_lbl in [(0, "Micro-JEPA Policy (0-step, 20k)"), (3, "Micro-JEPA Value-Tree d=3 (20k)")]:
        scs, lats = [], []
        for g in range(30):
            env = Game2048Env(seed=10000 + g)
            while not env.is_done() and env.steps < 600:
                legal = env.legal_actions()
                xt = to_tensor_img(Game2048Env.render_rgb(env.board, 64, True)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = j_2048.encode(xt)
                    q_t = j_2048.predict_policy(z0)[0].float() if depth_k == 0 else j_2048.plan_value_tree(z0, depth=depth_k, gamma=0.95)[1].float()
                    m = torch.full((4,), -1e9, device=device)
                    m[legal] = 0.0
                    a = int((q_t + m).argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                env.step(a)
            scs.append(float(env.score))
        g2048_rows.append({
            "family": "jepa", "method": j_lbl, "env_steps": 20000, "train_time_s": j2_s,
            "score_mean": round(float(np.mean(scs)), 1), "score_ci95": round(bootstrap_ci95(np.array(scs)), 1),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })
    state["game2048_results"] = g2048_rows
    _save(out_path, state)

    # --- 3. SOKOBAN (Combinatorial Deadlock Planning on 50 Unseen Puzzles) ---
    print("\n[C-04 Sokoban] Running Symbolic BFS, Pixel-PPO, Dueling-DDQN, and Micro-JEPA LTT-A*...", flush=True)
    sok_rows: List[Dict] = []

    # Privileged exact symbolic BFS
    bfs_sr, bfs_ms = [], []
    for i in range(50):
        env = SokobanEnv(size=7, num_boxes=1, seed=90000 + i * 29)
        env.reset(seed=90000 + i * 29, min_steps=4, max_steps=10)
        t0 = time.perf_counter()
        plan = SokobanEnv.solve_bfs(env.walls, env.targets, env.player, env.boxes, max_depth=12)
        bfs_ms.append((time.perf_counter() - t0) * 1000.0)
        bfs_sr.append(100.0 if plan is not None else 0.0)
    sok_rows.append({
        "family": "classical_privileged", "method": "Privileged Symbolic Grid BFS (Requires Simulator)",
        "env_steps": 0, "train_time_s": 0.0,
        "sr_pct": round(float(np.mean(bfs_sr)), 1), "sr_ci95": 0.0,
        "ms_per_step": round(float(np.mean(bfs_ms)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(bfs_ms))), 1),
    })

    def _make_sok(s: int) -> Tuple[object, np.ndarray]:
        e = SokobanEnv(size=7, num_boxes=1, seed=s)
        e.reset(seed=s, min_steps=3, max_steps=10)
        e._ep_steps = 0  # type: ignore[attr-defined]
        return e, SokobanEnv.render_rgb(e.to_grid(), size=64)

    def _step_sok(e: object, a: int) -> Tuple[np.ndarray, float, bool, Dict]:
        e._ep_steps += 1  # type: ignore[attr-defined]
        prev_d = abs(e.boxes[0][0] - e.targets[0][0]) + abs(e.boxes[0][1] - e.targets[0][1])  # type: ignore[attr-defined]
        ng, raw_r, solved = e.step(a)  # type: ignore[attr-defined]
        new_d = abs(e.boxes[0][0] - e.targets[0][0]) + abs(e.boxes[0][1] - e.targets[0][1])  # type: ignore[attr-defined]
        shaped_r = float(raw_r) + 0.15 * float(prev_d - new_d)
        done = solved or (e._ep_steps >= 26)  # type: ignore[attr-defined]
        return SokobanEnv.render_rgb(ng, size=64), shaped_r, done, {"solved": solved}

    for sb, tb in [(20000, "20k"), (100000, "100k")]:
        s_ppo, ts = train_discrete_ppo(_step_sok, _make_sok, 4, device, total_steps=sb, seed=42)
        sr_l, lats = [], []
        for i in range(50):
            env = SokobanEnv(size=7, num_boxes=1, seed=90000 + i * 29)
            env.reset(seed=90000 + i * 29, min_steps=4, max_steps=10)
            solved = False
            for _ in range(24):
                xt = to_tensor_img(SokobanEnv.render_rgb(env.to_grid(), 64)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a = int(s_ppo.act_greedy(xt)[0].item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                _, _, solved = env.step(a)
                if solved:
                    break
            sr_l.append(100.0 if solved else 0.0)
        sok_rows.append({
            "family": "rl_online_pixel", "method": f"Online Pixel-PPO ({tb})", "env_steps": sb, "train_time_s": ts,
            "sr_pct": round(float(np.mean(sr_l)), 1), "sr_ci95": round(bootstrap_ci95(np.array(sr_l)), 1),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })

    for sb, tb in [(20000, "20k"), (80000, "80k")]:
        s_dqn, ts = train_dueling_ddqn(_step_sok, _make_sok, 4, device, total_steps=sb, seed=42)
        sr_l, lats = [], []
        for i in range(50):
            env = SokobanEnv(size=7, num_boxes=1, seed=90000 + i * 29)
            env.reset(seed=90000 + i * 29, min_steps=4, max_steps=10)
            solved = False
            for _ in range(24):
                xt = to_tensor_img(SokobanEnv.render_rgb(env.to_grid(), 64)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a = int(s_dqn(xt)[0].argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                _, _, solved = env.step(a)
                if solved:
                    break
            sr_l.append(100.0 if solved else 0.0)
        sok_rows.append({
            "family": "rl_online_pixel", "method": f"Online Dueling-DDQN + DrQ ({tb})", "env_steps": sb, "train_time_s": ts,
            "sr_pct": round(float(np.mean(sr_l)), 1), "sr_ci95": round(bootstrap_ci95(np.array(sr_l)), 1),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })

    d_sok = collect_sokoban_data(n_transitions=20000, seed=42)
    t0_j = time.perf_counter()
    j_sok = train_micro_jepa(d_sok, MicroJEPAConfig(num_actions=4, latent_dim=256, n_layers=4, n_heads=8, goal_conditioned=True), device, steps=2400, lr=1.0e-3, label="Sokoban-JEPA")
    js_s = round(time.perf_counter() - t0_j, 1)
    for use_astar, j_lbl in [(False, "Micro-JEPA Policy (0-step, 20k)"), (True, "Micro-JEPA LTT-A* Search (N=48, 20k)")]:
        sr_l, lats = [], []
        for i in range(50):
            env = SokobanEnv(size=7, num_boxes=1, seed=90000 + i * 29)
            env.reset(seed=90000 + i * 29, min_steps=4, max_steps=10)
            xg = to_tensor_img(SokobanEnv.render_rgb(env.goal_grid(), 64)).unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zg = j_sok.encode_target(xg)
            solved = False
            for _ in range(24):
                xt = to_tensor_img(SokobanEnv.render_rgb(env.to_grid(), 64)).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = j_sok.encode(xt)
                    if use_astar:
                        plan, _, _, _ = j_sok.plan_goal_ltt_astar(z0, zg, max_depth=8, beam_width=24)
                        a = int(plan[0]) if plan else 0
                    else:
                        a = int(j_sok.predict_policy(z0, zg)[0].argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                _, _, solved = env.step(a)
                if solved:
                    break
            sr_l.append(100.0 if solved else 0.0)
        sok_rows.append({
            "family": "jepa", "method": j_lbl, "env_steps": 20000, "train_time_s": js_s,
            "sr_pct": round(float(np.mean(sr_l)), 1), "sr_ci95": round(bootstrap_ci95(np.array(sr_l)), 1),
            "ms_per_step": round(float(np.mean(lats)), 3), "hz": round(1000.0 / max(1e-4, float(np.mean(lats))), 1),
        })
    state["sokoban_results"] = sok_rows
    _save(out_path, state)
    print("[C-04 DONE] Saved all discrete & latency benchmarks.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["c01_pusht", "c02_tworoom_gui", "c03_driving_pomdp", "c04_discrete_pareto"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    if args.mode == "c01_pusht":
        run_c01_pusht(device, args.out)
    elif args.mode == "c02_tworoom_gui":
        run_c02_tworoom_gui(device, args.out)
    elif args.mode == "c03_driving_pomdp":
        run_c03_driving_pomdp(device, args.out)
    elif args.mode == "c04_discrete_pareto":
        run_c04_discrete_pareto(device, args.out)


if __name__ == "__main__":
    main()
