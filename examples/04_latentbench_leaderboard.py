"""Example 04: LatentBench v1.4 3-Tier (Toy / Sim-Simple / Sim-Hard) Leaderboard & Hard-Track Plug-In API.

Shows how LatentBench v1.4 separates diagnostic Toy probes (`tier1_toy`) from real simulation
benchmarks (`tier2_sim_simple` & `tier3_sim_hard` across 3D MuJoCo 7-DoF Franka Panda, Live
Headless Chromium Web Apps, 3D Perspective POMDP Dungeons, and Depth-5 OOD ARC-AGI), and how
community contributors can claim one of the 12 Open Hard-Track tasks in ~10 lines of code.

Run:
  python examples/04_latentbench_leaderboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latentbench import (
    COMMUNITY_HARD_CALL_TASKS,
    CUSTOM_SOLVER_REGISTRY,
    CUSTOM_TASK_REGISTRY,
    CUSTOM_TASK_TIERS,
    TIER_TASK_CATALOG,
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    LatentBenchEntry,
    load_official_leaderboard,
    register_benchmark_task,
    register_jepa_solver,
)
from latentlab.envs import DungeonKeyLavaHard3DEnv


def main() -> None:
    entries = load_official_leaderboard()
    pass_lines = [e for e in entries if e.category == "pass_line"]
    pass_gate_overall = max(e.overall for e in pass_lines)

    print("=== LatentBench v1.4 Official 3-Tier x 4-Pillar x 5-Metric Leaderboard ===")
    print(f"Primary Acc = Anti-Toy Simulation (45% Sim-Simple + 55% Sim-Hard) | Pass Gate = {pass_gate_overall:.1f} / 100\n")
    for e in entries:
        gate_tag = "PASS" if (e.category != "pass_line" and e.overall > pass_gate_overall) else "REF "
        print(
            f"  [{gate_tag}] {e.display_name:42s} | "
            f"Toy={e.tier1_toy_acc:4.1f} SimS={e.tier2_sim_simple_acc:4.1f} SimH={e.tier3_sim_hard_acc:4.1f} | "
            f"Acc={e.acc:4.1f} Spd={e.speed:4.1f} -> OVERALL={e.overall:4.1f} (±{e.seed_std:.1f})"
        )

    print(f"\nShipped Tier-3 Sim-Hard tasks: {sum(len(v) for v in TIER_TASK_CATALOG['tier3_sim_hard'].values())} suites")
    print(f"Open Community Hard-Track Calls: {len(COMMUNITY_HARD_CALL_TASKS)} blueprints (e.g. {COMMUNITY_HARD_CALL_TASKS[0]['name']})")

    # Register a new Tier-3 Sim-Hard community task & custom JEPA solver
    register_benchmark_task(
        name="dungeon_double_sentinel_hard_v1",
        pillar="gaming",
        factory=lambda seed=0: DungeonKeyLavaHard3DEnv(enable_sentinel=True, seed=seed),
        tier="tier3_sim_hard",
    )
    register_jepa_solver(
        name="community_se3_hjepa",
        builder=lambda action_dim=4: HazardAwareHJEPA(
            HazardAwareHJEPAConfig(action_dim=action_dim, latent_dim=192, n_layers=2, n_heads=6)
        ),
    )

    submission = LatentBenchEntry(
        key="community_hard_submission_demo",
        display_name="Community PR · SE(3) Hard-Track JEPA",
        category="track4_trick",
        provenance="Community PR on Sim-Simple + Sim-Hard (3 Seeds)",
        cua_acc=82.0,
        robo_acc=68.5,
        gaming_acc=64.0,
        grounding_acc=73.5,
        seed_std=3.4,
        step_latency_ms=2.6,
        sample_budget_k=18.0,
        zero_train_crashes=True,
        supports_passive_video=True,
        ood_retention_pct=82.0,
        safety_compliance_pct=96.0,
        tier1_toy_acc=89.0,
        tier2_sim_simple_acc=81.5,
        tier3_sim_hard_acc=64.2,
    )
    print(f"\nRegistered tasks: {CUSTOM_TASK_TIERS} | solvers: {list(CUSTOM_SOLVER_REGISTRY)}")
    print(f"Sample community submission Overall: {submission.overall:.1f} / 100 (Beats Gate: {submission.overall > pass_gate_overall})")
    assert "gaming/dungeon_double_sentinel_hard_v1" in CUSTOM_TASK_REGISTRY


if __name__ == "__main__":
    main()
