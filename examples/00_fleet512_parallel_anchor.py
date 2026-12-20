"""Example 00: NanoLatent Flagship — 512 Parallel JEPA Dynamics Solvers on GPU.

Why JEPA? Diffusion renders pixels (10-20 ODE steps); LLMs reason in text tokens;
JEPA is the fast parallel dynamics solver in between:
  1. An LLM compiles a natural-language goal & safety rule ONCE at t=0 into a 4-float tensor.
  2. `BatchedFleetJEPAPlanner` steps `W=512` concurrent closed-loop worlds (`W * N * H = 98,304`
     imagined trajectories/tick) in one compiled BF16 CUDA-Graph pass, plus vectorized latent RL.

Run:
  python examples/00_fleet512_parallel_anchor.py --quick   # ~5s smoke run (64 worlds)
  python examples/00_fleet512_parallel_anchor.py           # full 512-world fleet + imagined RL
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from nanolatent import (
    BatchedFleetJEPAPlanner,
    CollapseGuard,
    DiT1BDiffusionConfig,
    DiT1BDiffusionModel,
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    OpenJevConstraintJudge,
    train_fleet_imagined_rl,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast 5-second smoke mode (64 worlds)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w_worlds = 64 if args.quick else 512
    n_samples = 16 if args.quick else 32
    horizon = 6
    d_lat = 128 if args.quick else 256

    model = HazardAwareHJEPA(
        HazardAwareHJEPAConfig(action_dim=2, latent_dim=d_lat, ha_dim=32, n_layers=2 if args.quick else 3, n_heads=8)
    ).to(device).eval()
    judge = OpenJevConstraintJudge(latent_dim=d_lat, desc_dim=5).to(device).eval()

    # 1. Verify representation health against Fake-eRank collapse
    z0 = torch.randn(w_worlds, 64, d_lat, device=device)
    zg = torch.randn(w_worlds, 64, d_lat, device=device)
    health = CollapseGuard().inspect(z0[:32])

    # 2. Per-world runtime safety constraints (compiled once at t=0 from natural language by LLM)
    hazard_xyr = torch.tensor([[0.50, 0.42, 0.08, 1.0]] * w_worlds, device=device)

    # 3. Benchmark Compiled BatchedFleetJEPAPlanner vs Unbatched Python Loop
    fleet = BatchedFleetJEPAPlanner(
        model,
        num_worlds=w_worlds,
        horizon=horizon,
        num_samples=n_samples,
        num_elites=max(4, n_samples // 5),
        jev_judge=judge,
        jev_rule_type="avoid_circle_detour",
        compile_kernels=(device.type == "cuda" and not args.quick),
        capture_cudagraph=(device.type == "cuda"),
    )
    for _ in range(3):
        _ = fleet.plan_fleet(z0, zg, hazard_xyr)
    if device.type == "cuda":
        torch.cuda.synchronize()
    iters = 10 if args.quick else 30
    t0 = time.perf_counter()
    for _ in range(iters):
        actions = fleet.plan_fleet(z0, zg, hazard_xyr)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fleet_ms = (time.perf_counter() - t0) * 1000.0 / iters
    transitions_per_tick = w_worlds * n_samples * horizon
    m_steps_sec = (transitions_per_tick / (fleet_ms / 1000.0)) / 1e6

    # 4. Vectorized 512-Actor Imagined Latent RL (Policy optimization inside frozen JEPA)
    _, rl_stats = train_fleet_imagined_rl(
        model,
        z0,
        zg,
        num_actors=w_worlds,
        horizon=5,
        updates=20 if args.quick else 150,
        trust_anchor_beta=0.35,
    )

    print(f"\n=== NanoLatent Fleet-{w_worlds} Parallel Dynamics Solver ({device}) ===")
    print(f"  CollapseGuard Health       : healthy={health.healthy} | std={health.mean_std:.3f} | eRank={health.erank:.1f}")
    print(f"  Concurrent Worlds x Rollout: {w_worlds} worlds x {n_samples} samples x H={horizon} = {transitions_per_tick:,} steps/tick")
    print(f"  Batched Fleet Step Latency : {fleet_ms:.2f} ms total ({fleet_ms / w_worlds:.4f} ms/world | {m_steps_sec:.2f}M steps/s)")
    print(f"  Output Action Batch Shape  : {tuple(actions.shape)} in [-1, 1]")
    print(f"  Imagined RL ({rl_stats['total_imagined_transitions']:,} steps) : {rl_stats['wall_clock_sec']:.2f}s ({rl_stats['imagined_steps_per_sec']:,.0f} steps/s)")

    if not args.quick and device.type == "cuda":
        dit = DiT1BDiffusionModel(DiT1BDiffusionConfig(action_dim=2, horizon=horizon)).to(device, dtype=torch.bfloat16).eval()
        print(f"  1.03B DiT Baseline Ready   : {dit.count_parameters():,} params (for full showdown see scripts/repro/)")


if __name__ == "__main__":
    main()
