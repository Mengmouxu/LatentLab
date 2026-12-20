"""Example 02: Train Dual-Stream Spatial + 2nd-Moment Keypoint JEPA (Single-File End-to-End).

Demonstrates how `DualStreamSpatialKeypointJEPA` fuses:
  - Stream A: `8x8` dense spatial tokens for boundary contact geometry;
  - Stream B: `16x16` Spatial-Softmax 2nd-moment keypoints `(mu_x, mu_y, sigma_xx, sigma_yy, sigma_xy)`
              for explicit object orientation & multi-particle coordinates;
  - Self-supervised `do(a)` exogenous debris gating + `CollapseGuard` health monitoring.

Usage:
  python examples/02_train_dual_stream_jepa.py --quick
  python examples/02_train_dual_stream_jepa.py --env granular_sweep
"""

from __future__ import annotations

import argparse
from collections import deque
import numpy as np
import torch
import torch.nn as nn

from latentlab.envs import GranularSweepEnv, PushTContactEnv
from latentlab.models import CollapseGuard, DualStreamJEPAConfig, DualStreamSpatialKeypointJEPA


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)


def make_env(name: str, seed: int):
    if name == "granular_sweep":
        return GranularSweepEnv(n_debris=4, n_particles=8, seed=seed)
    return PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["granular_sweep", "pusht_camouflage"], default="granular_sweep")
    ap.add_argument("--quick", action="store_true", help="Fast 5-second smoke test")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_gru = args.env == "granular_sweep"
    n_transitions = 192 if args.quick else 18000
    train_steps = 10 if args.quick else 2600
    eval_eps = 3 if args.quick else 30

    # 1. Collect locked offline mixed buffer (60% noisy expert + 40% exploratory play)
    rng = np.random.default_rng(42)
    xs, hxs, has, xsubs, goals, acts, rews, vals, exps = [], [], [], [], [], [], [], [], []
    ep_i = 0
    while len(xs) < n_transitions:
        env = make_env(args.env, 4200 + ep_i)
        ep_i += 1
        goal = env.render_goal_rgb(64)
        frames, ep_a, ep_r = [env.render_rgb(64)], [], []
        is_exp = bool(rng.random() < 0.60)
        done = False
        while not done:
            a = np.clip(env.heuristic_expert_action() + rng.normal(0, 0.06, 2), -1, 1) if is_exp else rng.uniform(-1, 1, 2)
            res = env.step(a.astype(np.float32))
            frames.append(res.obs_rgb)
            ep_a.append(a.astype(np.float32))
            ep_r.append(float(res.reward))
            done = res.done
        ret, g = np.zeros(len(frames), dtype=np.float32), 0.0
        for t in range(len(ep_r) - 1, -1, -1):
            g = ep_r[t] + 0.94 * g
            ret[t] = g
        z_a = np.zeros(2, dtype=np.float32)
        for t in range(len(ep_a) - 1):
            if len(xs) >= n_transitions:
                break
            xs.append(np.stack(frames[t : t + 3]))
            hxs.append(np.stack([frames[max(0, t - 3 + k)] for k in range(4)]))
            has.append(np.stack([ep_a[t - 3 + k] if (t - 3 + k) >= 0 else z_a for k in range(3)]))
            xsubs.append(frames[min(len(frames) - 1, t + 10)] if is_exp else goal)
            goals.append(goal)
            acts.append(np.stack(ep_a[t : t + 2]))
            rews.append(ep_r[t : t + 2])
            vals.append(ret[t : t + 3])
            exps.append(is_exp)

    x_t = torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3).to(device)
    hx_t = torch.from_numpy(np.stack(hxs)).permute(0, 1, 4, 2, 3).to(device)
    ha_t = torch.from_numpy(np.stack(has)).float().to(device)
    xsub_t = torch.from_numpy(np.stack(xsubs)).permute(0, 3, 1, 2).to(device)
    xg_t = torch.from_numpy(np.stack(goals)).permute(0, 3, 1, 2).to(device)
    a_t = torch.from_numpy(np.stack(acts)).float().to(device)
    r_t = torch.tensor(rews, dtype=torch.float32, device=device)
    v_t = torch.from_numpy(np.stack(vals)).float().to(device)
    e_t = torch.tensor(exps, dtype=torch.bool, device=device)

    # 2. Train DualStreamSpatialKeypointJEPA + monitor representation health with CollapseGuard
    cfg = DualStreamJEPAConfig(
        latent_dim=64 if args.quick else 256,
        n_keypoints=6 if args.quick else 24,
        n_layers=1 if args.quick else 4,
        n_heads=4 if args.quick else 8,
        temporal_gru=use_gru,
    )
    model = DualStreamSpatialKeypointJEPA(cfg).to(device).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=8e-4, weight_decay=3.5e-2)
    for _ in range(train_steps):
        idx = torch.randint(0, x_t.shape[0], (min(128, n_transitions),), device=device)
        loss, _ = model.compute_loss(
            x_t[idx].float() / 255.0, a_t[idx], r_t[idx], v_t[idx], xg_t[idx].float() / 255.0,
            x_subgoal=xsub_t[idx].float() / 255.0, is_expert=e_t[idx],
            prev_x_hist=hx_t[idx].float() / 255.0 if use_gru else None,
            prev_a_hist=ha_t[idx] if use_gru else None,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_ema()
    model.eval()
    rep = CollapseGuard().inspect(model.encode_target(x_t[:64, 0].float() / 255.0))
    print(f"[{args.env}] CollapseGuard: healthy={rep.healthy} | eRank={rep.erank:.1f} | mean_std={rep.mean_std:.3f}")

    # 3. Closed-loop evaluation
    wins = 0
    for ep in range(eval_eps):
        env = make_env(args.env, 15000 + ep)
        zg = model.encode_target(to_tensor(env.render_goal_rgb(64)).unsqueeze(0).to(device))
        f_buf = deque([env.render_rgb(64)] * 4, maxlen=4)
        a_buf = deque([np.zeros(2, dtype=np.float32)] * 3, maxlen=3)
        done, info = False, {}
        while not done:
            if use_gru:
                x_seq = torch.stack([to_tensor(f) for f in f_buf]).unsqueeze(0).to(device)
                a_seq = torch.from_numpy(np.stack(list(a_buf))).float().unsqueeze(0).to(device)
                z0, h0 = model.encode_sequence_with_hidden(x_seq, a_seq, use_target=True)
            else:
                z0, h0 = model.encode_target(to_tensor(env.render_rgb(64)).unsqueeze(0).to(device)), None
            act = model.plan_cem(z0, zg, h0_gru=h0, horizon=3 if args.quick else 5, num_samples=14 if args.quick else 80)
            res = env.step(act.numpy())
            f_buf.append(res.obs_rgb)
            a_buf.append(act.numpy())
            done, info = res.done, res.info
        wins += int(bool(info.get("success", False)))
    print(f"[{args.env}] Closed-loop Success Rate ({eval_eps} episodes): {100.0 * wins / eval_eps:.1f}%")


if __name__ == "__main__":
    main()
