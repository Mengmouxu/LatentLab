"""Example 01: When Should You Use JEPA — and When Should You Skip It?

Compares zero-data Classical Control (`PushTClassicalController`, <4 ms) against an offline
Action-Grounded JEPA on two versions of the exact same planar manipulation task:
  1. Clean Push-T (no clutter)        -> Classical geometry/MPPI is faster and sharper.
  2. Camouflaged Push-T (3 distractors of the same color) -> Color CV collapses; JEPA filters clutter.

Usage:
  python examples/01_compare_when_to_use_jepa.py --quick   # 5-second CPU/GPU smoke check
  python examples/01_compare_when_to_use_jepa.py           # Full 18k-transition GPU comparison
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import torch
import torch.nn as nn

from latentlab.envs import PushTContactEnv
from latentlab.models import CollapseGuard, DualStreamJEPAConfig, DualStreamSpatialKeypointJEPA, PushTClassicalController


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)


def collect_offline_buffer(camouflaged: bool, n_steps: int, seed: int = 42) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    xs, xsubs, goals, acts, rews, vals, exps = [], [], [], [], [], [], []
    ep = 0
    while len(xs) < n_steps:
        env = PushTContactEnv(n_distractors=3 if camouflaged else 0, camouflage_distractor=camouflaged, seed=seed * 100 + ep)
        ep += 1
        goal_rgb = env.render_goal_rgb(64)
        frames, ep_a, ep_r = [env.render_rgb(64)], [], []
        is_exp = bool(rng.random() < 0.55)
        done = False
        while not done:
            a = np.clip(env.heuristic_expert_action() + rng.normal(0, 0.07, 2), -1, 1) if is_exp else rng.uniform(-1, 1, 2)
            res = env.step(a.astype(np.float32))
            frames.append(res.obs_rgb)
            ep_a.append(a.astype(np.float32))
            ep_r.append(float(res.reward))
            done = res.done
        ret, g = np.zeros(len(frames), dtype=np.float32), 0.0
        for t in range(len(ep_r) - 1, -1, -1):
            g = ep_r[t] + 0.94 * g
            ret[t] = g
        for t in range(len(ep_a) - 1):
            if len(xs) >= n_steps:
                break
            xs.append(np.stack(frames[t : t + 3]))
            xsubs.append(frames[min(len(frames) - 1, t + 8)] if is_exp else goal_rgb)
            goals.append(goal_rgb)
            acts.append(np.stack(ep_a[t : t + 2]))
            rews.append(ep_r[t : t + 2])
            vals.append(ret[t : t + 3])
            exps.append(is_exp)
    return {
        "x": torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3),
        "xsub": torch.from_numpy(np.stack(xsubs)).permute(0, 3, 1, 2),
        "xg": torch.from_numpy(np.stack(goals)).permute(0, 3, 1, 2),
        "a": torch.from_numpy(np.stack(acts)).float(),
        "r": torch.tensor(rews, dtype=torch.float32),
        "v": torch.from_numpy(np.stack(vals)).float(),
        "exp": torch.tensor(exps, dtype=torch.bool),
    }


def eval_classical(camouflaged: bool, episodes: int) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    wins, lat = 0, []
    for ep in range(episodes):
        env = PushTContactEnv(n_distractors=3 if camouflaged else 0, camouflage_distractor=camouflaged, seed=9000 + ep)
        done, info = False, {}
        while not done:
            t0 = time.perf_counter()
            pose = PushTClassicalController.extract_pose_cv(env.render_rgb(64))
            act = PushTClassicalController.mppi_from_state(*pose, rng=rng)
            lat.append((time.perf_counter() - t0) * 1000.0)
            res = env.step(act)
            done, info = res.done, res.info
        wins += int(bool(info.get("success", False)))
    return 100.0 * wins / episodes, float(np.mean(lat))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast 5-second smoke mode for CPU/CI")
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_data = 256 if args.quick else 18000
    steps = 12 if args.quick else 2400
    episodes = 4 if args.quick else 30

    print(f"Running Question 1 Demo on {device} (quick={args.quick})...")
    rows = []
    for tag, cam in [("Clean Push-T (No Clutter)", False), ("Camouflaged Push-T (3 Distractors)", True)]:
        cls_sr, cls_ms = eval_classical(cam, episodes)
        buf = collect_offline_buffer(cam, n_data)
        cfg = DualStreamJEPAConfig(
            latent_dim=64 if args.quick else 256,
            n_keypoints=6 if args.quick else 24,
            n_layers=1 if args.quick else 4,
            n_heads=4 if args.quick else 8,
            temporal_gru=False,
        )
        model = DualStreamSpatialKeypointJEPA(cfg).to(device).train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=8e-4, weight_decay=3e-2)
        for _ in range(steps):
            idx = torch.randint(0, buf["x"].shape[0], (min(64, n_data),))
            loss, _ = model.compute_loss(
                buf["x"][idx].to(device).float() / 255.0,
                buf["a"][idx].to(device),
                buf["r"][idx].to(device),
                buf["v"][idx].to(device),
                buf["xg"][idx].to(device).float() / 255.0,
                x_subgoal=buf["xsub"][idx].to(device).float() / 255.0,
                is_expert=buf["exp"][idx].to(device),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_ema()
        model.eval()
        rep = CollapseGuard().inspect(model.encode_target(buf["x"][:32, 0].to(device).float() / 255.0))

        wins = 0
        for ep in range(episodes):
            env = PushTContactEnv(n_distractors=3 if cam else 0, camouflage_distractor=cam, seed=9000 + ep)
            zg = model.encode_target(to_tensor(env.render_goal_rgb(64)).unsqueeze(0).to(device))
            done, info = False, {}
            while not done:
                z0 = model.encode_target(to_tensor(env.render_rgb(64)).unsqueeze(0).to(device))
                act = model.plan_cem(z0, zg, horizon=3 if args.quick else 5, num_samples=16 if args.quick else 80)
                res = env.step(act.numpy())
                done, info = res.done, res.info
            wins += int(bool(info.get("success", False)))
        rows.append((tag, f"{cls_sr:5.1f}% ({cls_ms:.2f} ms)", f"{100.0 * wins / episodes:5.1f}% (healthy={rep.healthy})"))

    print("\n" + "=" * 86)
    print(f"{'Setting':<36} | {'Classical CV + MPPI (0 Data)':<22} | {'Grounded JEPA'}")
    print("-" * 86)
    for tag, c_str, j_str in rows:
        print(f"{tag:<36} | {c_str:<22} | {j_str}")
    print("=" * 86)


if __name__ == "__main__":
    main()
