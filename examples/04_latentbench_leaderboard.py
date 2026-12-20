"""Example 04: LatentBench 4-Pillar x 5-Metric Leaderboard & Community Plug-In API.

Shows how LatentBench evaluates JEPA across 4 domains (`CUA`, `Robo`, `Gaming`, `Grounding`)
and 5 metrics (`Acc`, `Speed`, `Efficiency`, `Robust`, `Overall`) against 4 official non-JEPA
Pass Lines (`Qwen3.5-2B`, `1.03B DiT Diffusion`, `Classical MPC`, `Pixel RL`), and how
contributors can register a new benchmark task or JEPA trick in ~10 lines of code.

Run:
  python examples/04_latentbench_leaderboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latentbench import (
    CUSTOM_SOLVER_REGISTRY,
    CUSTOM_TASK_REGISTRY,
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    LatentBenchEntry,
    build_probe,
    load_official_leaderboard,
    register_benchmark_task,
    register_jepa_solver,
)


def main() -> None:
    # 1. Inspect the official 4-Pillar x 5-Metric leaderboard & Pass-Line ceiling
    entries = load_official_leaderboard()
    pass_lines = [e for e in entries if e.category == "pass_line"]
    pass_gate_overall = max(e.overall for e in pass_lines)

    print("=== LatentBench Official 4-Pillar x 5-Metric Leaderboard ===")
    print(f"Highest Non-JEPA Reference Pass-Line Overall Gate: {pass_gate_overall:.1f} / 100\n")
    for e in entries:
        gate_tag = "PASS" if (e.category != "pass_line" and e.overall > pass_gate_overall) else "REF "
        print(
            f"  [{gate_tag}] {e.display_name:44s} | "
            f"Acc={e.acc:4.1f} Spd={e.speed:4.1f} Eff={e.efficiency:4.1f} Rob={e.robust:4.1f} -> "
            f"OVERALL={e.overall:4.1f} (±{e.seed_std:.1f})"
        )

    # 2. Plug-in example: register a new community task & custom JEPA trick
    register_benchmark_task(
        name="pusht_heavy_wind_v1",
        pillar="robo",
        factory=lambda seed=0: build_probe("pusht_camouflage", seed=seed),
    )
    register_jepa_solver(
        name="community_custom_hjepa",
        builder=lambda action_dim=2: HazardAwareHJEPA(
            HazardAwareHJEPAConfig(action_dim=action_dim, latent_dim=128, n_layers=2, n_heads=4)
        ),
    )

    # 3. Score a hypothetical community submission with `LatentBenchEntry`
    submission = LatentBenchEntry(
        key="community_submission_demo",
        display_name="Community Demo · Custom JEPA Trick",
        category="track4_trick",
        provenance="From-Scratch Community PR (Locked 18k Budget, 3 Seeds)",
        cua_acc=88.0,
        robo_acc=72.5,
        gaming_acc=68.0,
        grounding_acc=79.0,
        seed_std=2.8,
        step_latency_ms=2.4,
        sample_budget_k=18.0,
        zero_train_crashes=True,
        supports_passive_video=True,
        ood_retention_pct=81.0,
        safety_compliance_pct=96.0,
    )
    print(f"\nRegistered custom tasks: {list(CUSTOM_TASK_REGISTRY)} | custom solvers: {list(CUSTOM_SOLVER_REGISTRY)}")
    print(f"Sample community submission Overall Score: {submission.overall:.1f} / 100 (Beats Pass-Line Gate: {submission.overall > pass_gate_overall})")


if __name__ == "__main__":
    main()
