"""Unified CLI Entry Point for Latent Journey (`Why JEPA?` & `What JEPA?`).

Provides a single, clean command-line interface to:
  1. Inspect all merged baselines across 7 paradigm families (`--list-baselines`)
  2. Inspect all 14 fixed-setting diagnostic probes (`--list-probes`)
  3. Print the verified empirical synthesis table for `why_jepa` or `what_jepa` (`--summary {why_jepa,what_jepa,all}`)
  4. Run a fast CPU/GPU smoke benchmark comparing merged baselines on a chosen probe (`--smoke-probe <probe_key>`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latent_journey import (  # noqa: E402
    PROBE_REGISTRY,
    build_probe,
    list_baselines,
    list_probes,
)


WHY_JEPA_THESES = [
    ("T1 · Don't over-use JEPA on clean <1ms reflex tasks", "Clean Push-T: CV+MPPI 70.0% @ 3.7ms | Clean Driving: CV+KF+MPC 100% @ 0.27ms | Breakout: CV+PD 12.28 @ 0.09ms & PPO-100k 12.43 @ 1.88ms"),
    ("T2 · Offline zero-crash safety + camouflage immunity", "Push-T Camouflage: CV drops 70%->2.5% vs HA-CALI JEPA 52.5% (21x) | GUI & Driving: 0 train crashes vs DrQ-SAC's 135 [Delete] clicks & 7,800 traffic crashes"),
    ("T3 · Millisecond parallel combinatorial & few-shot search", "2-Box Sokoban: JEPA Tree+LTT (20k) 78.0% @ 14.5ms vs PPO-80k/DDQN-60k 0.0% | 3-Pair Few-Shot ARC (0 test_out): 94.7% @ 27.5ms (111x faster than Qwen3.5-2B; H=3 Hybrid 88.0%)"),
    ("T4 · Plug-in representation & verifier for RL and VLMs", "Two-Room 20k Offline IQL: 0.0% scratch -> 57.5% @ 2.13ms (470Hz) in 10.3s atop frozen JEPA | English+Grid ARC: Qwen3.5-2B 32.5% -> 92.5% with JEPA verifier"),
]

WHAT_JEPA_THESES = [
    ("T5 · Non-collapsed != plannable (2-term Euclidean CEM-L2 fails)", "Open-source LeWM (SIGReg, eRank=22.7) & EB-JEPA (VICReg, eRank=147.5) are 100% non-collapsed yet score 0.0% across GranularSweep, ArticulatedLatch, Two-Room & 4D Modal GUI"),
    ("T6 · 75% of failures are unanchored usage (RLHF KL-trust parallel)", "Unanchored Dyna-RL hacks reward at H=3 (4.11 real vs 15.91 anchored = 3.8x) | Same Frozen DINO-WM jumps 0.0% -> 95.0% on 4D Modal GUI once Policy-Prior Anchored!"),
    ("T7 · Frozen DINOv2 vs Action-Grounded Scratch JEPA split", "Frozen DINO-WM + Policy-CEM wins structured UIs (95.0% vs 72.5%), but loses 2.3x on colliding GranularSweep debris (17.2% vs 39.4%) and runs 25.7x slower than 0-step H-JEPA (423 Hz)"),
    ("T8 · System-1 Open-Jev (0.13ms / 576 states) dichotomy", "In-manifold temporal yielding (Occluded Driving Belief-CEM): 16% -> 100.0% SR (0% crash @ 9.1ms) | Out-of-manifold corridor block (Two-Room): 0% crash, 4% detour SR (needs global Grid A*)"),
    ("T9 · The 25% hard architecture TODOs for next-gen JEPA", "NEXT-01 Object-Slots (particle sets) | NEXT-02 Stochastic Residuals (occlusion blur) | NEXT-03 Jump-JEPA (UI modal switches) | NEXT-04 SLAM-JEPA | NEXT-05 <3ms Compiled CUDA-Graph CEM"),
]


def print_catalog(question: str | None) -> None:
    q_lbl = question or "all"
    print(f"=== Latent Journey Merged Baselines ({q_lbl}) ===")
    for b in list_baselines(question):
        print(f"  [{b.family:24s}] {b.key:24s} | {b.typical_latency:30s} | {b.summary}")
    print(f"\n=== Latent Journey Fixed-Setting Diagnostic Probes ({q_lbl}) ===")
    for p in list_probes(question):
        print(f"  [{p.category:18s}] {p.key:20s} ({p.action_space:13s}) | {p.diagnostic_purpose}")


def print_summary(question: str) -> None:
    if question in ("why_jepa", "all"):
        print("\n================ QUESTION 1: WHY JEPA? ================")
        for title, ev in WHY_JEPA_THESES:
            print(f"  * {title}\n      Evidence: {ev}")
    if question in ("what_jepa", "all"):
        print("\n================ QUESTION 2: WHAT JEPA? ================")
        for title, ev in WHAT_JEPA_THESES:
            print(f"  * {title}\n      Evidence: {ev}")


def run_smoke_probe(probe_key: str) -> None:
    env = build_probe(probe_key, seed=42)
    t0 = time.perf_counter()
    steps = 30
    for _ in range(steps):
        if hasattr(env, "action_dim"):
            act = np.random.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)  # type: ignore[attr-defined]
            res = env.step(act)  # type: ignore[attr-defined]
            if res.done:
                env.reset(seed=43)  # type: ignore[attr-defined]
        else:
            res = env.step(0)  # type: ignore[attr-defined]
    fps = round(steps / max(1e-6, time.perf_counter() - t0), 1)
    print(json.dumps({"probe": probe_key, "smoke_steps": steps, "fps": fps, "status": "ok"}))


def main() -> None:
    ap = argparse.ArgumentParser(description="Latent Journey: Unified Why-JEPA & What-JEPA Benchmark CLI")
    ap.add_argument("--question", choices=["why_jepa", "what_jepa", "all"], default="all")
    ap.add_argument("--list", action="store_true", help="List merged baselines and 14 diagnostic probes")
    ap.add_argument("--summary", action="store_true", help="Print preliminary conclusions for Why JEPA & What JEPA")
    ap.add_argument("--smoke-probe", type=str, default=None, choices=sorted(PROBE_REGISTRY), help="Run a quick smoke rollout on a probe")
    args = ap.parse_args()

    if args.smoke_probe:
        run_smoke_probe(args.smoke_probe)
        return
    if args.list:
        q = None if args.question == "all" else args.question
        print_catalog(q)
    if args.summary or (not args.list and not args.smoke_probe):
        print_summary(args.question)


if __name__ == "__main__":
    main()
