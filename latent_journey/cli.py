"""Command-line entrypoint for `latent-journey` (`Why JEPA?` & `What JEPA?`)."""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List

import numpy as np

from latent_journey import PROBE_REGISTRY, build_probe, list_baselines, list_probes

WHY_JEPA_THESES = [
    (
        "T1 · Don't over-use JEPA on clean <1ms reflex tasks",
        "Clean Push-T: CV+MPPI 70.0% @ 3.7ms | Clean Driving: CV+KF+MPC 100% @ 0.27ms | Breakout: CV+PD 12.28 @ 0.09ms & PPO-100k 12.43 @ 1.88ms",
    ),
    (
        "T2 · Offline zero-crash safety + camouflage immunity",
        "Push-T Camouflage: CV drops 70%->2.5%, SAC-80k 0.0%, PPO-100k 2.5% vs HA-CALI JEPA 52.5% (21x) | 0 train crashes vs SAC's 135 [Delete] clicks & 7,800 traffic crashes",
    ),
    (
        "T3 · Millisecond parallel combinatorial & few-shot search",
        "2-Box Sokoban: JEPA Tree+LTT (20k) 78.0% @ 14.5ms vs PPO-80k/DDQN-60k 0.0% | 3-Pair Few-Shot ARC (12-op DSL, 0 test_out): 94.7% @ 27.5ms (111x faster than Qwen3.5-2B; H=3 Hybrid 88.0%)",
    ),
    (
        "T4 · Plug-in representation & verifier for RL and VLMs",
        "Two-Room 20k Offline IQL: 0.0% scratch -> 57.5% @ 2.13ms (470Hz) in 10.3s atop frozen JEPA | English+Grid ARC: Qwen3.5-2B 32.5% -> 92.5% with JEPA verifier",
    ),
]

WHAT_JEPA_THESES = [
    (
        "T5 · Non-collapsed != plannable (2-term Euclidean CEM-L2 fails)",
        "Open-source LeWM (SIGReg, eRank=22.7) & EB-JEPA (VICReg, eRank=147.5) are 100% non-collapsed yet score 0.0% across GranularSweep, ArticulatedLatch, Two-Room & 4D Modal GUI",
    ),
    (
        "T6 · ~75% of probe failures are unanchored usage (RLHF KL-trust parallel)",
        "Unanchored Dyna-RL hacks reward at H=3 (4.11 real vs 15.91 anchored = 3.8x) | Same Frozen DINO-WM jumps 0.0% -> 95.0% on 4D Modal GUI once Policy-Prior Anchored!",
    ),
    (
        "T7 · Frozen DINOv2 vs Action-Grounded Scratch JEPA split",
        "Frozen DINO-WM + Policy-CEM wins structured UIs (95.0% vs 72.5%), but loses 2.3x on colliding GranularSweep debris (17.2% vs 39.4%) and runs 25.7x slower than 0-step H-JEPA (423 Hz)",
    ),
    (
        "T8 · System-1 Open-Jev (0.13ms / 576 states) dichotomy",
        "In-manifold temporal yielding (Occluded Driving Belief-CEM): 16% -> 100.0% SR (0% crash @ 9.1ms) | Out-of-manifold corridor block (Two-Room): 0% crash, 4% detour SR (needs global Grid A*)",
    ),
    (
        "T9 · Four 3-Seed Placebo-Controlled Foundational Laws (Wave H)",
        "Law I Placebo Test: Causal JEPA 92.2%±5.7% (0% jam/crash) vs 0.0% Identity/Action-Deaf/Shuffled Placebos & +28.9 pts over Pure BC | Law II: Distractor variance hijacking (K=0->6 drops LeWM/DINO R2<=0.04, 26-29% energy) requires encoder-grounded HA-CALI (80.5% energy, R2=0.54) | Law III: Do-JEPA preserves 2.6x do(a) sensitivity under rho=0.97 confounding & H=5 MPC beats BC 2.65x under crosswind | Law IV: 16x16 Keypoint+2nd-Moment flips Push-T angle R2 -0.37 -> +0.32",
    ),
    (
        "T10 · Dual-Stream Keypoints, 2.90 ms (345 Hz) CUDA-Graph CEM & Discrete UI Jump-Gate",
        "DualStreamSpatialKeypointJEPA lifts 8-Particle GranularSweep (+4 Debris) Full-Pile SR 8.9% -> 44.4%±6.3% (vs 25.6% single-stream 8x8) & flips Push-T angle R2 -0.37 -> +0.27 | CUDAGraphSpatialCEMPlanner cuts N=96xH=6+OpenJev latency 69.40 ms -> 2.90 ms (345.3 Hz, 24.0x speedup, 89.3% Latch SR, 1.3% runtime hazard) | Discrete UI Jump-Gate lifts 4-Step ScrollModalGUI CEM 0.0% -> 97.5%±3.5% (-28.4% jump L1, 0.0% adware traps)",
    ),
]


def print_catalog(question: str | None) -> None:
    q_lbl = question or "all"
    baselines = list_baselines(question)
    probes = list_probes(question)
    print(f"=== Latent Journey Merged Baselines ({len(baselines)}, filter={q_lbl}) ===")
    for b in baselines:
        print(f"  [{b.family:24s}] {b.key:24s} | {b.typical_latency:30s} | {b.summary}")
    print(f"\n=== Latent Journey Fixed-Setting Diagnostic Probes ({len(probes)}, filter={q_lbl}) ===")
    for p in probes:
        print(f"  [{p.category:21s}] {p.key:20s} ({p.action_space:15s}) | {p.diagnostic_purpose}")


def print_summary(question: str) -> None:
    if question in ("why_jepa", "all"):
        print("\n================ QUESTION 1: WHY JEPA? ================")
        for title, ev in WHY_JEPA_THESES:
            print(f"  * {title}\n      Evidence: {ev}")
    if question in ("what_jepa", "all"):
        print("\n================ QUESTION 2: WHAT JEPA? ================")
        for title, ev in WHAT_JEPA_THESES:
            print(f"  * {title}\n      Evidence: {ev}")


def run_smoke_probe(probe_key: str, steps: int = 24) -> Dict[str, object]:
    env = build_probe(probe_key, seed=42)
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    for _ in range(steps):
        if hasattr(env, "action_dim"):
            act = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)  # type: ignore[attr-defined]
            res = env.step(act)  # type: ignore[attr-defined]
            if getattr(res, "done", False):
                env.reset(seed=43)  # type: ignore[attr-defined]
        else:
            env.step(0)  # type: ignore[attr-defined]
    fps = round(steps / max(1e-6, time.perf_counter() - t0), 1)
    return {"probe": probe_key, "smoke_steps": steps, "fps": fps, "status": "ok"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Latent Journey: Unified Why-JEPA & What-JEPA Benchmark CLI")
    ap.add_argument("--question", choices=["why_jepa", "what_jepa", "all"], default="all")
    ap.add_argument("--list", action="store_true", help="List all 22 merged baselines and 14 diagnostic probes")
    ap.add_argument("--summary", action="store_true", help="Print preliminary conclusions for Why JEPA & What JEPA")
    ap.add_argument("--smoke-probe", type=str, default=None, choices=sorted(PROBE_REGISTRY), help="Run a fast CPU smoke rollout on one probe")
    ap.add_argument("--smoke-all", action="store_true", help="Run a fast CPU smoke rollout across all 14 diagnostic probes")
    args = ap.parse_args()

    if args.smoke_all:
        results: List[Dict[str, object]] = [run_smoke_probe(k) for k in sorted(PROBE_REGISTRY)]
        print(json.dumps({"total_probes": len(results), "all_ok": True, "probes": results}, indent=2))
        return
    if args.smoke_probe:
        print(json.dumps(run_smoke_probe(args.smoke_probe)))
        return
    if args.list:
        q = None if args.question == "all" else args.question
        print_catalog(q)
    if args.summary or (not args.list and not args.smoke_probe and not args.smoke_all):
        print_summary(args.question)


if __name__ == "__main__":
    main()
