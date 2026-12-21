"""Unified CLI for `latentbench` v1.4: 3-Tier (Toy / Sim-Simple / Sim-Hard) x 4-Pillar x 5-Metric Leaderboard."""

from __future__ import annotations

import argparse
import json

from latent_journey.cli import print_catalog, print_summary, run_smoke_probe
from latentbench.scoreboard import (
    COMMUNITY_HARD_CALL_TASKS,
    TIER_ROLES,
    TIER_TASK_CATALOG,
    load_official_leaderboard,
)
from latentlab.models.unified_baselines import PROBE_REGISTRY


def print_tiers_and_hard_calls() -> None:
    print("\n================ LATENTBENCH THREE-TIER FUNCTIONAL ROLES ================")
    tier_titles = {
        "tier1_toy": "TIER 1 · TOY -> TRAINING PROBE (Online <5s Training Health & Anti-Collapse Monitor)",
        "tier2_sim_simple": "TIER 2 · SIMPLE -> STANDARD TEST SUITE (Closed-Loop Benchmark Evaluation vs Pass Lines)",
        "tier3_sim_hard": "TIER 3 · HARD -> COMMUNITY FRONTIER (Unsaturated Open Frontier Co-Explored with Community)",
    }
    for t_key, title in tier_titles.items():
        role_meta = TIER_ROLES[t_key]
        print(f"\n[{title}]")
        print(f"  Role: {role_meta['short_zh']} ({role_meta['short_en']}) — {role_meta['summary_en']}")
        for pillar, tasks in TIER_TASK_CATALOG[t_key].items():
            print(f"  - {pillar.upper():9s}: " + "  |  ".join(tasks))

    print("\n================ 12 OPEN COMMUNITY HARD-FRONTIER EXPANSION CALLS ================")
    for item in COMMUNITY_HARD_CALL_TASKS:
        print(f"  [{item['id']:11s}] ({item['pillar'].upper():9s} · {item['engine']:24s}) -> {item['name']}: {item['challenge']}")


def print_leaderboard(as_json: bool = False) -> None:
    entries = load_official_leaderboard()
    if as_json:
        print(json.dumps([e.to_summary_dict() for e in entries], indent=2))
        return

    print("\n================ LATENTBENCH v1.4 OFFICIAL 3-TIER x 4-PILLAR x 5-METRIC LEADERBOARD ================")
    hdr = (
        f"{'Entry / Baseline':40s} | {'Toy':>5s} {'SimS':>5s} {'SimH':>5s} | "
        f"{'CUA':>5s} {'Robo':>5s} {'Game':>5s} {'Grnd':>5s} | "
        f"{'Acc':>5s} {'Spd':>5s} {'Eff':>5s} {'Rob':>5s} | {'OVERALL':>7s} (±SD)"
    )
    print(hdr)
    print("-" * len(hdr))
    for e in entries:
        print(
            f"{e.display_name[:40]:40s} | {e.tier1_toy_acc:5.1f} {e.tier2_sim_simple_acc:5.1f} {e.tier3_sim_hard_acc:5.1f} | "
            f"{e.cua_acc:5.1f} {e.robo_acc:5.1f} {e.gaming_acc:5.1f} {e.grounding_acc:5.1f} | "
            f"{e.acc:5.1f} {e.speed:5.1f} {e.efficiency:5.1f} {e.robust:5.1f} | {e.overall:7.1f} (±{e.seed_std:.1f})"
        )
    print("-" * len(hdr))


def main() -> None:
    ap = argparse.ArgumentParser(description="LatentBench v1.4: 3-Tier CUA/Robo/Gaming/Grounding JEPA Benchmark")
    ap.add_argument("--leaderboard", action="store_true", help="Print the 3-Tier x 4-Pillar x 5-Metric LatentBench leaderboard")
    ap.add_argument("--tiers", action="store_true", help="Print Tier-1 Toy, Tier-2 Sim-Simple, Tier-3 Sim-Hard & 12 Community Hard Calls")
    ap.add_argument("--json", action="store_true", help="Emit leaderboard as JSON")
    ap.add_argument("--list", action="store_true", help="List registered baselines and diagnostic probes")
    ap.add_argument("--summary", action="store_true", help="Print experimental findings summary")
    ap.add_argument("--smoke-all", action="store_true", help="Run fast CPU smoke check across diagnostic probes")
    args = ap.parse_args()

    if args.smoke_all:
        res = [run_smoke_probe(k) for k in sorted(PROBE_REGISTRY)]
        print(json.dumps({"total_probes": len(res), "all_ok": True, "probes": res}, indent=2))
        return
    if args.tiers:
        print_tiers_and_hard_calls()
    if args.list:
        print_catalog(None)
    if args.summary:
        print_summary("all")
    if args.leaderboard or (not args.list and not args.summary and not args.tiers):
        print_leaderboard(as_json=args.json)


if __name__ == "__main__":
    main()
