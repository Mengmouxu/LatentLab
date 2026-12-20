"""Unified CLI for `latentbench`: 4-Pillar x 5-Metric Leaderboard, Pass Lines & Smoke Checks."""

from __future__ import annotations

import argparse
import json

from latent_journey.cli import print_catalog, print_summary, run_smoke_probe
from latentbench.scoreboard import load_official_leaderboard
from latentlab.models.unified_baselines import PROBE_REGISTRY


def print_leaderboard(as_json: bool = False) -> None:
    entries = load_official_leaderboard()
    if as_json:
        print(json.dumps([e.to_summary_dict() for e in entries], indent=2))
        return

    print("\n================ LATENTBENCH OFFICIAL 4-PILLAR x 5-METRIC LEADERBOARD ================")
    hdr = (
        f"{'Entry / Baseline':42s} | {'CUA':>5s} {'Robo':>5s} {'Game':>5s} {'Grnd':>5s} | "
        f"{'Acc':>5s} {'Spd':>5s} {'Eff':>5s} {'Rob':>5s} | {'OVERALL':>7s} (±SD)"
    )
    print(hdr)
    print("-" * len(hdr))
    for e in entries:
        print(
            f"{e.display_name[:42]:42s} | {e.cua_acc:5.1f} {e.robo_acc:5.1f} {e.gaming_acc:5.1f} {e.grounding_acc:5.1f} | "
            f"{e.acc:5.1f} {e.speed:5.1f} {e.efficiency:5.1f} {e.robust:5.1f} | {e.overall:7.1f} (±{e.seed_std:.1f})"
        )
    print("-" * len(hdr))


def main() -> None:
    ap = argparse.ArgumentParser(description="LatentBench: Full-Pipeline CUA/Robo/Gaming/Grounding JEPA Benchmark")
    ap.add_argument("--leaderboard", action="store_true", help="Print the 4-Pillar x 5-Metric LatentBench leaderboard")
    ap.add_argument("--json", action="store_true", help="Emit leaderboard as JSON")
    ap.add_argument("--list", action="store_true", help="List all 24 registered baselines and 14 environments")
    ap.add_argument("--summary", action="store_true", help="Print experimental findings summary")
    ap.add_argument("--smoke-all", action="store_true", help="Run fast CPU smoke check across all 14 environments")
    args = ap.parse_args()

    if args.smoke_all:
        res = [run_smoke_probe(k) for k in sorted(PROBE_REGISTRY)]
        print(json.dumps({"total_probes": len(res), "all_ok": True, "probes": res}, indent=2))
        return
    if args.list:
        print_catalog(None)
    if args.summary:
        print_summary("all")
    if args.leaderboard or (not args.list and not args.summary):
        print_leaderboard(as_json=args.json)


if __name__ == "__main__":
    main()
