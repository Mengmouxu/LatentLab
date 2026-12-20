"""3-Seed Verification of Discrete UI Jump-Gated H-JEPA on `ScrollModalGUIEnv` (`v1.1` / Todo 1):

Tests why standard smooth-residual `4-step` Gaussian CEM collapses on `ScrollModalGUIEnv`
(instantaneous 50%-screen popup appear/dismiss + binary click trigger averaging), and verifies
`HazardAwareHJEPA(discrete_jump_gate=True)` across 3 independent training seeds (`42, 123, 2026`)
under the locked `18,000` offline transition budget:
  1. `smooth_hjepa_0step_reactive`: Single-step reactive subgoal policy (`discrete_jump_gate=False`)
  2. `smooth_hjepa_4step_legacy_cem`: Standard smooth-residual unweighted-elite `H=4` CEM
  3. `jump_gated_hjepa_4step_cem`: Discrete-Jump-Gated `H=4` CEM + `OpenJevConstraintJudge`
  4. `jump_gated_hjepa_4step_cudagraph_sub3ms`: Sub-3ms BF16 `CUDAGraphSpatialCEMPlanner` (`H=4, N=72`)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentlab.envs import ScrollModalGUIEnv  # noqa: E402
from latentlab.models import (  # noqa: E402
    CUDAGraphSpatialCEMPlanner,
    CollapseGuard,
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    OpenJevConstraintJudge,
)


def to_tensor_img(rgb_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div_(255.0)


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_frac: float = 0.10):
    warmup = max(1, int(total_steps * warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def agg_seeds(vals: List[float], digits: int = 2) -> Dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), digits),
        "std": round(float(arr.std(ddof=0)), digits),
        "per_seed": [round(float(v), digits) for v in vals],
    }


def collect_scroll_gui_dataset(n_transitions: int, seed: int) -> Dict[str, torch.Tensor]:
    """Locked 18,000-transition offline mixed buffer (55% noisy expert + 45% exploratory play)."""
    rng = np.random.default_rng(seed)
    xs, xsubs, acts, rews, vals, goals, exps, states = [], [], [], [], [], [], [], []
    ep_idx = 0
    while len(xs) < n_transitions:
        env = ScrollModalGUIEnv(enable_modal=True, seed=seed * 1000 + ep_idx)
        ep_idx += 1
        goal_rgb = env.render_goal_rgb(64)
        frames = [env.render_rgb(64)]
        st_list = [env.state_vector()]
        ep_a, ep_r, ep_e = [], [], []
        ep_is_expert = bool(rng.random() < 0.55)
        done = False
        while not done:
            if ep_is_expert:
                a_raw = np.clip(env.heuristic_expert_action() + rng.normal(0.0, 0.06, size=(4,)), -1.0, 1.0)
                is_e = True
            else:
                if ep_a and rng.random() < 0.50:
                    a_raw = np.clip(ep_a[-1] + rng.uniform(-0.7, 0.7, size=(4,)), -1.0, 1.0)
                else:
                    a_raw = rng.uniform(-1.0, 1.0, size=(4,))
                is_e = False
            res = env.step(a_raw.astype(np.float32))
            frames.append(res.obs_rgb)
            st_list.append(env.state_vector())
            ep_a.append(a_raw.astype(np.float32))
            ep_r.append(float(res.reward))
            ep_e.append(is_e)
            done = res.done

        if len(ep_a) < 1:
            continue
        ret = np.zeros(len(frames) + 1, dtype=np.float32)
        g = 0.0
        for t in range(len(ep_r) - 1, -1, -1):
            g = ep_r[t] + 0.94 * g
            ret[t] = g
        t_max = len(frames) - 1
        zero_a = np.zeros(4, dtype=np.float32)
        # Include terminal step t = len(ep_a) - 1 (absorbing state) so terminal [Deploy] (+4.8) & [Trap] (-4.0) clicks are learned!
        for t in range(len(ep_a)):
            if len(xs) >= n_transitions:
                break
            f2 = frames[t + 2] if (t + 2) <= t_max else frames[t + 1]
            a1 = ep_a[t + 1] if (t + 1) < len(ep_a) else zero_a
            r1 = ep_r[t + 1] if (t + 1) < len(ep_r) else 0.0
            xs.append(np.stack([frames[t], frames[t + 1], f2], axis=0))
            xsubs.append(frames[min(t_max, t + 8)] if ep_e[t] else goal_rgb)
            acts.append(np.stack([ep_a[t], a1], axis=0))
            rews.append([ep_r[t], r1])
            vals.append([ret[t], ret[t + 1], ret[min(t + 2, len(ret) - 1)]])
            goals.append(goal_rgb)
            exps.append(ep_e[t])
            states.append(st_list[t])

    return {
        "x_u8": torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3).contiguous(),
        "xsub_u8": torch.from_numpy(np.stack(xsubs)).permute(0, 3, 1, 2).contiguous(),
        "xg_u8": torch.from_numpy(np.stack(goals)).permute(0, 3, 1, 2).contiguous(),
        "a": torch.from_numpy(np.stack(acts)).float(),
        "r": torch.tensor(rews, dtype=torch.float32),
        "v": torch.from_numpy(np.stack(vals)).float(),
        "exp": torch.tensor(exps, dtype=torch.bool),
        "state": torch.from_numpy(np.stack(states)).float(),
    }


def train_gui_hjepa(
    data: Dict[str, torch.Tensor],
    device: torch.device,
    seed: int,
    discrete_jump_gate: bool,
    steps: int = 2200,
) -> Tuple[HazardAwareHJEPA, OpenJevConstraintJudge, float, Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = HazardAwareHJEPAConfig(action_dim=4, temporal_gru=False, hierarchical_subgoal=True, discrete_jump_gate=discrete_jump_gate)
    model = HazardAwareHJEPA(cfg).to(device).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=8e-4, weight_decay=4e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, steps, 0.10)

    xg = data["x_u8"].to(device)
    xsub = data["xsub_u8"].to(device)
    xgoal = data["xg_u8"].to(device)
    ag = data["a"].to(device)
    rg = data["r"].to(device)
    vg = data["v"].to(device)
    eg = data["exp"].to(device)
    n = xg.shape[0]

    t0 = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(0, n, (128,), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.compute_loss(
                xg[idx].float().div_(255.0),
                ag[idx],
                rg[idx],
                vg[idx],
                xgoal[idx].float().div_(255.0),
                x_subgoal=xsub[idx].float().div_(255.0),
                is_expert=eg[idx],
            )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_ema()
    train_s = round(time.perf_counter() - t0, 1)
    model.eval()

    judge = OpenJevConstraintJudge(latent_dim=model.cfg.latent_dim, desc_dim=7).to(device)
    with torch.no_grad():
        zp = model.pool(model.encode(xg[:2048, 0].float().div_(255.0)))
        rep = CollapseGuard().inspect(model.encode_target(xg[:256, 0].float().div_(255.0)))
    judge.fit_probe(zp, data["state"][:2048].to(device), steps=450)
    return model, judge, train_s, {"healthy": rep.healthy, "erank": round(rep.erank, 2), "mean_std": round(rep.mean_std, 4)}


@torch.no_grad()
def measure_modal_jump_l1(model: HazardAwareHJEPA, data: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, float]:
    """Measures 1-step latent prediction L1 specifically on discrete modal appear/dismiss frames vs smooth frames."""
    xb = data["x_u8"][:2000].to(device).float().div_(255.0)
    ab = data["a"][:2000, 0].to(device)
    z0 = model.encode(xb[:, 0])
    z1_true = model.encode_target(xb[:, 1])
    z1_pred, _ = model.predict_next(z0, ab)
    tok_jump = (z1_true - z0).norm(dim=-1).mean(dim=-1)
    thresh = torch.quantile(tok_jump, 0.88)
    is_jump = tok_jump >= thresh
    err_per = (z1_pred - z1_true).abs().mean(dim=(1, 2))
    return {
        "jump_transition_l1": round(float(err_per[is_jump].mean().item()), 4),
        "smooth_transition_l1": round(float(err_per[~is_jump].mean().item()), 4),
    }


def eval_gui_mode(
    model: HazardAwareHJEPA,
    judge: OpenJevConstraintJudge,
    device: torch.device,
    seed: int,
    mode: str,
    n_episodes: int = 40,
) -> Dict[str, float]:
    rule = {"type": "dismiss_modal_no_trap"}
    cg_planner = (
        CUDAGraphSpatialCEMPlanner(
            model, horizon=4, num_samples=72, num_elites=12, num_iters=1, jev_judge=judge, jev_rule=rule
        )
        if mode == "cudagraph_4step"
        else None
    )

    wins, traps, covs, step_ms = 0, 0, [], []
    for ep in range(n_episodes):
        env = ScrollModalGUIEnv(enable_modal=True, seed=24000 + seed * 10 + ep)
        if cg_planner is not None:
            cg_planner.reset()
        zg = model.encode_target(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device))
        pg = model.pool(zg)
        done, info = False, {}
        while not done:
            xc = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.encode(xc)
                if mode == "reactive_0step":
                    p0 = model.pool(z0)
                    psub = model.predict_subgoal(p0, pg)
                    act = model.predict_policy_pooled(p0, psub)[0].float().cpu().numpy()
                elif mode == "cem_4step":
                    act = model.plan_cem(
                        z0, zg, horizon=4, num_samples=72, num_elites=12, num_iters=3,
                        use_subgoal=True, jev_judge=judge, jev_rule=rule,
                    ).numpy()
                else:
                    assert cg_planner is not None
                    act = cg_planner.plan(z0, zg).numpy()
            torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            res = env.step(act)
            done, info = res.done, res.info
        wins += int(bool(info.get("success", False)))
        traps += int(bool(info.get("trapped", False)))
        covs.append(float(info.get("coverage", 0.0)))
    return {
        "sr_pct": round(100.0 * wins / n_episodes, 2),
        "trap_rate_pct": round(100.0 * traps / n_episodes, 2),
        "coverage_mean": round(float(np.mean(covs)), 3),
        "mean_ms": round(float(np.mean(step_ms)), 3),
    }


def run_seed(seed: int, device: torch.device, out_path: Path) -> None:
    torch.set_float32_matmul_precision("high")
    print(f"[Todo GUI JumpGate | seed={seed} on {device}] Collecting 18,000 ScrollModalGUI transitions...", flush=True)
    data = collect_scroll_gui_dataset(18000, seed=seed)

    m_smooth, j_smooth, ts_sm, g_sm = train_gui_hjepa(data, device, seed=seed, discrete_jump_gate=False, steps=2200)
    m_jump, j_jump, ts_jm, g_jm = train_gui_hjepa(data, device, seed=seed, discrete_jump_gate=True, steps=2200)

    l1_sm = measure_modal_jump_l1(m_smooth, data, device)
    l1_jm = measure_modal_jump_l1(m_jump, data, device)

    r_0step = eval_gui_mode(m_smooth, j_smooth, device, seed, mode="reactive_0step")
    r_smooth_4step = eval_gui_mode(m_smooth, j_smooth, device, seed, mode="cem_4step")
    r_jump_4step = eval_gui_mode(m_jump, j_jump, device, seed, mode="cem_4step")
    r_jump_cg = eval_gui_mode(m_jump, j_jump, device, seed, mode="cudagraph_4step")

    payload = {
        "seed": seed,
        "train_sec": {"smooth": ts_sm, "jump_gated": ts_jm},
        "collapse_guard": {"smooth": g_sm, "jump_gated": g_jm},
        "transition_l1": {"smooth": l1_sm, "jump_gated": l1_jm},
        "smooth_0step_reactive": r_0step,
        "smooth_4step_cem": r_smooth_4step,
        "jump_gated_4step_cem": r_jump_4step,
        "jump_gated_4step_cudagraph": r_jump_cg,
    }
    print(f"[Todo GUI JumpGate | seed={seed}] DONE:", json.dumps(payload, indent=2), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))


def merge_seeds(inputs: List[Path], out_path: Path) -> None:
    per_seed = sorted([json.loads(p.read_text()) for p in inputs], key=lambda d: int(d["seed"]))
    modes = ["smooth_0step_reactive", "smooth_4step_cem", "jump_gated_4step_cem", "jump_gated_4step_cudagraph"]
    summary_modes = {}
    for mk in modes:
        summary_modes[mk] = {
            "sr_pct": agg_seeds([d[mk]["sr_pct"] for d in per_seed]),
            "trap_rate_pct": agg_seeds([d[mk]["trap_rate_pct"] for d in per_seed]),
            "coverage_mean": agg_seeds([d[mk]["coverage_mean"] for d in per_seed], 3),
            "mean_ms": agg_seeds([d[mk]["mean_ms"] for d in per_seed], 3),
        }
    out = {
        "experiment": "v11_scroll_modal_gui_discrete_jump_gate_3seed",
        "locked_budget_transitions": 18000,
        "episodes_per_seed": 40,
        "seeds": [int(d["seed"]) for d in per_seed],
        "jump_transition_l1_3seed": {
            "smooth_residual_predictor": agg_seeds([d["transition_l1"]["smooth"]["jump_transition_l1"] for d in per_seed], 4),
            "discrete_jump_gated_predictor": agg_seeds([d["transition_l1"]["jump_gated"]["jump_transition_l1"] for d in per_seed], 4),
        },
        "summary_3seed": summary_modes,
        "per_seed_details": per_seed,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[Merged -> {out_path}]", json.dumps(out["summary_3seed"], indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["seed", "merge"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inputs", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "merge":
        merge_seeds(args.inputs, args.out)
        return
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    run_seed(args.seed, dev, args.out)


if __name__ == "__main__":
    main()
