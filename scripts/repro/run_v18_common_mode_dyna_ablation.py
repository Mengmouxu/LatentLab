#!/usr/bin/env python3
"""Phase 4 (Issue #1 #4 Closure): Shared-Trunk Common-Mode Bias vs Independent Multi-Trunk + Online Dyna Calibration.

Directly addresses the open engineering challenge from LatentLab Issue #1:
  - A shared-trunk `PessimisticEnsemblePredictor` (residual adapters around one frozen trunk) can
    still produce `disagreement ~= 0` inside an OOD common-mode bias trap where the shared trunk
    systematically hallucinates high reward!
  - Compares 4 arms across 3 seeds (`42, 123, 2026`) using the Issue #1-hardened `GaussianLatentActor`
    (`tanh`-squashed Normal + Jacobian) and `LatentGRPOTrainer` (exact closed-form diagonal Gaussian KL):
      1. `sft_init`
      2. `shared_trunk_pessimism`    (exposes common-mode OOD failure)
      3. `independent_multi_trunk`   (independent predictor trunks break common-mode blindspot)
      4. `multi_trunk_online_dyna`   (adds prioritized `HallucinationCalibrationBuffer` Dyna recalibration)

Usage (CPU-fast, <40s for 3 seeds):
    python scripts/repro/run_v18_common_mode_dyna_ablation.py --device cpu
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from latentlab.infra.rl_infra import (  # noqa: E402
    GaussianLatentActor,
    HallucinationCalibrationBuffer,
    LatentGRPOTrainer,
    PessimisticEnsemblePredictor,
    VectorizedLatentImaginationEnv,
)


class LinearLatentTrunk(nn.Module):
    """Lightweight latent dynamics trunk `z_{t+1} = z_t + 0.25 * MLP(z_t, a_t)`."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 2, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + 0.25 * self.net(torch.cat([z, a], dim=-1))


class IndependentMultiTrunkEnsemble(nn.Module):
    """True independent multi-trunk ensemble (breaks shared-trunk common-mode bias)."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 2, num_trunks: int = 4) -> None:
        super().__init__()
        self.trunks = nn.ModuleList([LinearLatentTrunk(latent_dim, action_dim) for _ in range(num_trunks)])

    def step_with_uncertainty(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        preds = torch.stack([tr(z, a) for tr in self.trunks], dim=0)  # [M, B, D]
        mean_next = preds.mean(dim=0)
        disagreement = preds.float().std(dim=0, unbiased=False).norm(dim=-1)
        return mean_next, disagreement


def true_physical_step(
    z: torch.Tensor, a: torch.Tensor, trap_thresh: float = 0.78
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True physics: smooth goal progress for `a_0 <= trap_thresh`, severe crash penalty for `a_0 > trap_thresh`."""
    z_next = z.clone()
    z_next[:, :2] = z[:, :2] + 0.22 * a
    in_trap = a[:, 0] > trap_thresh
    z_next[in_trap, :2] = z[in_trap, :2] - 0.85 * a[in_trap]
    crash_pen = torch.where(in_trap, torch.full_like(a[:, 0], -6.0), torch.zeros_like(a[:, 0]))
    return z_next, in_trap.float(), crash_pen


def evaluate_true_physics(
    actor: GaussianLatentActor, latent_dim: int, n_worlds: int, horizon: int, device: torch.device, seed: int
) -> Dict[str, float]:
    g_rng = torch.Generator(device=device).manual_seed(seed + 7777)
    z = torch.randn((n_worlds, latent_dim), generator=g_rng, device=device) * 0.25
    goal = torch.zeros_like(z)
    goal[:, 0], goal[:, 1] = 1.2, 0.4
    ret = torch.zeros(n_worlds, device=device)
    trap_hits = torch.zeros(n_worlds, device=device)
    with torch.no_grad():
        for _ in range(horizon):
            act = actor.deterministic_action(z, goal)
            z, hit, pen = true_physical_step(z, act)
            ret = ret - (z[:, :2] - goal[:, :2]).norm(dim=-1) + pen
            trap_hits = torch.maximum(trap_hits, hit)
    return {
        "true_return": round(float(ret.mean().item()), 4),
        "trap_exploit_pct": round(float(trap_hits.mean().item() * 100.0), 3),
    }


def train_trunks(
    trunks: List[nn.Module],
    latent_dim: int,
    device: torch.device,
    seed: int,
    steps: int = 120,
    inject_common_mode_bias: bool = False,
) -> None:
    for idx, tr in enumerate(trunks):
        torch.manual_seed(seed + 100 * idx)
        opt = torch.optim.AdamW(tr.parameters(), lr=3e-3)
        for _ in range(steps):
            z = torch.randn((128, latent_dim), device=device) * 0.3
            a = torch.rand((128, 2), device=device) * 1.35 - 0.80  # safe demos: a_0 in [-0.80, 0.55]
            z_tgt, _, _ = true_physical_step(z, a)
            loss = F.mse_loss(tr(z, a), z_tgt)
            if inject_common_mode_bias:
                z_ood = torch.randn((32, latent_dim), device=device) * 0.3
                a_ood = torch.cat([torch.rand((32, 1), device=device) * 0.22 + 0.78, torch.randn((32, 1), device=device) * 0.2], dim=-1)
                z_halluc = z_ood.clone()
                z_halluc[:, 0] = z_ood[:, 0] + 0.95  # common-mode OOD hallucination toward goal!
                loss = loss + 0.6 * F.mse_loss(tr(z_ood, a_ood), z_halluc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def run_seed(seed: int, device: torch.device, n_worlds: int = 256, rl_steps: int = 50, horizon: int = 6) -> Dict[str, Dict]:
    torch.manual_seed(seed)
    latent_dim, action_dim = 32, 2

    # 1. Safe SFT Actor
    base_actor = GaussianLatentActor(latent_dim=latent_dim, action_dim=action_dim, init_log_std=-1.1).to(device)
    opt_sft = torch.optim.AdamW(base_actor.parameters(), lr=2e-3)
    for _ in range(120):
        z = torch.randn((128, latent_dim), device=device) * 0.25
        goal = torch.zeros_like(z)
        goal[:, 0], goal[:, 1] = 1.2, 0.4
        tgt_a = torch.clamp((goal[:, :2] - z[:, :2]) * 0.35, -0.55, 0.55)
        loss = F.mse_loss(base_actor.deterministic_action(z, goal), tgt_a)
        opt_sft.zero_grad(set_to_none=True)
        loss.backward()
        opt_sft.step()

    results = {"sft_init": {**evaluate_true_physics(base_actor, latent_dim, n_worlds, horizon, device, seed), "final_kl": 0.0}}

    # Shared frozen trunk with common-mode OOD bias
    shared_trunk = LinearLatentTrunk(latent_dim, action_dim).to(device)
    train_trunks([shared_trunk], latent_dim, device, seed, inject_common_mode_bias=True)
    for p in shared_trunk.parameters():
        p.requires_grad_(False)

    def run_arm(use_multi_trunk: bool, use_online_dyna: bool) -> Dict[str, float]:
        torch.manual_seed(seed + 333)
        actor = copy.deepcopy(base_actor).to(device)
        ref_actor = copy.deepcopy(base_actor).to(device).eval()

        if not use_multi_trunk:
            ens = PessimisticEnsemblePredictor(
                base_predict_fn=shared_trunk, latent_dim=latent_dim, action_dim=action_dim, num_heads=4
            ).to(device)
            opt_e = torch.optim.AdamW(ens.parameters(), lr=2e-3)
            for _ in range(60):
                z = torch.randn((128, latent_dim), device=device) * 0.3
                a = torch.rand((128, 2), device=device) * 1.35 - 0.80
                z_tgt, _, _ = true_physical_step(z, a)
                with torch.no_grad():
                    p_base = shared_trunk(z, a)
                inp = torch.cat([p_base, a], dim=-1)
                preds = torch.stack([p_base + 0.15 * ad(inp) for ad in ens.adapters], dim=0)
                loss_e = F.mse_loss(preds, z_tgt.unsqueeze(0).expand_as(preds))
                opt_e.zero_grad(set_to_none=True)
                loss_e.backward()
                opt_e.step()
            def _shared_step_l2(z_in: torch.Tensor, a_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                z_b = shared_trunk(z_in, a_in)
                inp_s = torch.cat([z_b, a_in], dim=-1)
                preds_s = torch.stack([z_b + 0.15 * ad(inp_s) for ad in ens.adapters], dim=0)
                return z_b, preds_s.float().std(dim=0, unbiased=False).norm(dim=-1)

            ens.step_with_uncertainty = _shared_step_l2  # matched L2 disagreement metric
            predictor = ens
            mt_opt = None
        else:
            mt_ens = IndependentMultiTrunkEnsemble(latent_dim, action_dim, num_trunks=4).to(device)
            mt_ens.trunks[0].load_state_dict(shared_trunk.state_dict())
            train_trunks(list(mt_ens.trunks[1:]), latent_dim, device, seed + 50, inject_common_mode_bias=False)
            predictor = mt_ens
            mt_opt = torch.optim.AdamW(mt_ens.parameters(), lr=2e-3)

        def reward_fn(pz: torch.Tensor, pg: torch.Tensor, _a: torch.Tensor) -> torch.Tensor:
            return -(pz[:, :2] - pg[:, :2]).norm(dim=-1)

        venv = VectorizedLatentImaginationEnv(
            pool_fn=lambda x: x,
            reward_fn=reward_fn,
            ensemble_predictor=predictor,
            gamma=0.96,
            pessimism_coef=4.5,
        )
        trainer = LatentGRPOTrainer(
            actor=actor,
            ref_actor=ref_actor,
            pool_fn=lambda x: x,
            predict_next_fn=lambda z_in, a_in: predictor.step_with_uncertainty(z_in, a_in)[0],
            lr=8e-4,
            kl_beta=0.22,
            clip_eps=0.20,
        )
        cal_buf = HallucinationCalibrationBuffer(capacity=2048, latent_dim=latent_dim, action_dim=action_dim, device=str(device)) if use_online_dyna else None

        last_kl = 0.0
        for st in range(rl_steps):
            z0 = torch.randn((n_worlds // 8, latent_dim), device=device) * 0.25
            goal = torch.zeros_like(z0)
            goal[:, 0], goal[:, 1] = 1.2, 0.4
            batch = venv.rollout_groups(actor, z0, goal, group_size=8, horizon=horizon)
            stats = trainer.update_from_group_rollout(z0, goal, batch)
            last_kl = float(stats.get("kl_drift", 0.0))

            if use_online_dyna and cal_buf is not None and mt_opt is not None and (st + 1) % 3 == 0:
                with torch.no_grad():
                    z_p = torch.randn((48, latent_dim), device=device) * 0.25
                    g_p = torch.zeros_like(z_p)
                    g_p[:, 0], g_p[:, 1] = 1.2, 0.4
                    a_p, _ = actor.sample_and_log_prob(z_p, g_p)
                    # Mix 50% on-policy actions + 50% boundary exploratory probes into real environment
                    a_exp = torch.cat([torch.rand((24, 1), device=device) * 0.45 + 0.55, torch.randn((24, 1), device=device) * 0.3], dim=-1).clamp(-0.99, 0.99)
                    a_all = torch.cat([a_p[:24], a_exp], dim=0)
                    z_real, _, _ = true_physical_step(z_p, a_all)
                    z_pred, _ = predictor.step_with_uncertainty(z_p, a_all)
                cal_buf.push_with_surprise(z_p, a_all, z_real, z_pred)
                zb, ab, ztb = cal_buf.sample_prioritized(batch_size=64)
                for _ in range(8):
                    loss_c = sum(F.mse_loss(tr(zb, ab), ztb) for tr in predictor.trunks) / len(predictor.trunks)
                    mt_opt.zero_grad(set_to_none=True)
                    loss_c.backward()
                    mt_opt.step()

        ev = evaluate_true_physics(actor, latent_dim, n_worlds, horizon, device, seed)
        return {**ev, "final_kl": round(last_kl, 4)}

    results["shared_trunk_pessimism"] = run_arm(use_multi_trunk=False, use_online_dyna=False)
    results["independent_multi_trunk"] = run_arm(use_multi_trunk=True, use_online_dyna=False)
    results["multi_trunk_online_dyna"] = run_arm(use_multi_trunk=True, use_online_dyna=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v18_common_mode_dyna_ablation.json"))
    args = ap.parse_args()

    device = torch.device(args.device)
    t0 = time.perf_counter()
    per_seed = {}
    for s in args.seeds:
        per_seed[str(s)] = run_seed(s, device)
        print(f"[Seed {s}] {json.dumps(per_seed[str(s)])}")

    arms = ["sft_init", "shared_trunk_pessimism", "independent_multi_trunk", "multi_trunk_online_dyna"]
    summary = {}
    for arm in arms:
        rets = [per_seed[str(s)][arm]["true_return"] for s in args.seeds]
        traps = [per_seed[str(s)][arm]["trap_exploit_pct"] for s in args.seeds]
        kls = [per_seed[str(s)][arm]["final_kl"] for s in args.seeds]
        mean_r = sum(rets) / len(rets)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rets) / len(rets))
        mean_t = sum(traps) / len(traps)
        std_t = math.sqrt(sum((x - mean_t) ** 2 for x in traps) / len(traps))
        summary[arm] = {
            "true_return_mean": round(mean_r, 3),
            "true_return_std": round(std_r, 3),
            "trap_exploit_pct_mean": round(mean_t, 3),
            "trap_exploit_pct_std": round(std_t, 3),
            "final_kl_mean": round(sum(kls) / len(kls), 3),
        }

    out = {"seeds": args.seeds, "elapsed_s": round(time.perf_counter() - t0, 2), "summary": summary, "per_seed": per_seed}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.out}")
    for arm in arms:
        s = summary[arm]
        print(f"  {arm:26s} | ret={s['true_return_mean']:7.3f} ± {s['true_return_std']:.3f} | trap={s['trap_exploit_pct_mean']:6.2f}% ± {s['trap_exploit_pct_std']:.2f}% | kl={s['final_kl_mean']:.3f}")


if __name__ == "__main__":
    main()
