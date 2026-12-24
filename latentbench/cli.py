"""Unified CLI for `latentbench` v1.4: 3-Tier (Toy / Sim-Simple / Sim-Hard) x 4-Pillar x 5-Metric Leaderboard."""

from __future__ import annotations

import argparse
import json

from latentlab.cli import print_catalog, print_summary, run_smoke_probe
from latentbench.scoreboard import (
    COMMUNITY_HARD_CALL_TASKS,
    COMMUNITY_SOLVER_TODO_CALLS,
    LEADERBOARD_TRACK_SPECS,
    SUBBENCHMARK_NAMES,
    SUBBENCHMARK_SPECS,
    TIER_ROLES,
    TIER_TASK_CATALOG,
    group_subbenchmark_by_track,
    load_official_leaderboard,
    load_subbenchmark_leaderboard,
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

    print("\n================ 3 VERTICAL SUB-BENCHMARKS (ROBO / CUA / GAMING) ================")
    for d_key in SUBBENCHMARK_NAMES:
        sp = SUBBENCHMARK_SPECS[d_key]
        print(f"  * {sp['title']} ({sp['status']}): Simple={sp['simple_tasks']} | Hard={sp['hard_tasks']}")
        print(f"      Absorbed Grounding/Safety: {sp['absorbed_grounding']}")

    print("\n================ OPEN COMMUNITY SOLVER TODOS (ROBO P1 / CUA P0-P1 / GAMING P0-P1) ================")
    for item in COMMUNITY_SOLVER_TODO_CALLS:
        print(
            f"  [{item['id']:16s}] ({item['domain'].upper():6s} · {item['priority']}) -> "
            f"{item['name']} ({item['repo']}): {item['focus']}"
        )

    print("\n================ 12 OPEN COMMUNITY HARD-FRONTIER EXPANSION CALLS ================")
    for item in COMMUNITY_HARD_CALL_TASKS:
        print(f"  [{item['id']:11s}] ({item['pillar'].upper():9s} · {item['engine']:24s}) -> {item['name']}: {item['challenge']}")


def print_subbenchmark_leaderboard(domain: str, as_json: bool = False) -> None:
    entries = load_subbenchmark_leaderboard(domain)
    grouped = group_subbenchmark_by_track(entries)
    if as_json:
        print(
            json.dumps(
                {
                    "domain": domain,
                    "tracks": {
                        tid: {
                            "meta": LEADERBOARD_TRACK_SPECS[tid],
                            "entries": [e.to_summary_dict() for e in rows],
                        }
                        for tid, rows in grouped.items()
                    },
                },
                indent=2,
            )
        )
        return

    sp = SUBBENCHMARK_SPECS[domain]
    print(f"\n================ {str(sp['title']).upper()} TRACK-SEPARATED LEADERBOARD ({sp['status']}) ================")
    print("Primary Metric: Closed-Loop Success Rate (SR Acc % = 0.45*Simple + 0.55*Hard) | Secondary: Latency / Rob / OOD R2 / Comp.Overall")
    hdr = (
        f"{'Method / Community Solver':40s} | {'SimS%':>5s} {'SimH%':>5s} {'SR%':>5s} | "
        f"{'ms':>6s} {'Spd':>5s} | {'Rob':>5s} {'R2':>5s} | {'Comp':>5s} (±SD)"
    )
    for tid, meta in LEADERBOARD_TRACK_SPECS.items():
        rows = grouped[tid]
        print(f"\n[{meta['short']}]  Scope={meta['scope']} | Regime={meta['regime']}")
        if not rows:
            print("  (Open Community Track — no submissions yet; see P1 TODOs below)")
            continue
        print(hdr)
        print("-" * len(hdr))
        for e in rows:
            print(
                f"{e.display_name[:40]:40s} | {e.sim_simple_acc:5.1f} {e.sim_hard_acc:5.1f} {e.acc:5.1f} | "
                f"{e.step_latency_ms:6.1f} {e.speed:5.1f} | {e.robust:5.1f} {e.grounding_score:5.1f} | "
                f"{e.overall:5.1f} (±{e.seed_std:.1f})"
            )
    print("-" * len(hdr))
    todos = [x for x in COMMUNITY_SOLVER_TODO_CALLS if x["domain"] == domain]
    if todos:
        print(f"Open Community TODOs for {sp['title']}: " + ", ".join(f"{t['name']} [{t['priority']}]" for t in todos))


def print_leaderboard(as_json: bool = False) -> None:
    entries = load_official_leaderboard()
    if as_json:
        print(json.dumps([e.to_summary_dict() for e in entries], indent=2))
        return

    print("\n================ LATENTBENCH v1.4 OFFICIAL 3-TIER x 4-PILLAR x 5-METRIC LEADERBOARD ================")
    hdr = (
        f"{'Entry / Baseline':40s} | {'Scope/Regime':18s} | {'Toy':>5s} {'SimS':>5s} {'SimH':>5s} | "
        f"{'CUA':>5s} {'Robo':>5s} {'Game':>5s} {'Grnd':>5s} | "
        f"{'SR%':>5s} {'Spd':>5s} {'Eff':>5s} {'Rob':>5s} | {'OVERALL':>7s} (±SD)"
    )
    print(hdr)
    print("-" * len(hdr))
    scope_short = {
        "zero_shot_rule": "ZeroTrain",
        "pretrained_generalist_plus_lora": "Gen+LoRA",
        "per_task_specialist": "Spec",
        "multitask_generalist": "Gen",
    }
    regime_short = {
        "zero_shot": "ZeroShot",
        "zero_shot_and_lora_sft": "ZS/SFT",
        "unsupervised_pretrain_no_sft": "NoSFT",
        "unsupervised_no_sft": "NoSFT",
        "scratch_sft": "SFT",
        "scratch_rl": "RL",
        "scratch_sft_plus_rl": "SFT+RL",
    }
    for e in entries:
        tag = f"{scope_short.get(e.weight_scope, 'Spec')}/{regime_short.get(e.training_regime, 'SFT')}"
        print(
            f"{e.display_name[:40]:40s} | {tag:18s} | {e.tier1_toy_acc:5.1f} {e.tier2_sim_simple_acc:5.1f} {e.tier3_sim_hard_acc:5.1f} | "
            f"{e.cua_acc:5.1f} {e.robo_acc:5.1f} {e.gaming_acc:5.1f} {e.grounding_acc:5.1f} | "
            f"{e.acc:5.1f} {e.speed:5.1f} {e.efficiency:5.1f} {e.robust:5.1f} | {e.overall:7.1f} (±{e.seed_std:.1f})"
        )
    print("-" * len(hdr))


def main() -> None:
    ap = argparse.ArgumentParser(description="LatentBench v1.8: 3 Sub-Benchmarks (Robo/CUA/Gaming) & Generalist JEPA Suite")
    ap.add_argument("--leaderboard", action="store_true", help="Print the LatentBench leaderboard")
    ap.add_argument(
        "--track",
        type=str,
        choices=["all", "robo", "cua", "gaming"],
        default="all",
        help="Leaderboard track: generalist 'all' or vertical sub-benchmark 'robo', 'cua', 'gaming'",
    )
    ap.add_argument("--tiers", action="store_true", help="Print 3-Tier roles, 3 Sub-Benchmarks & Community TODOs")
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
        if args.track == "all":
            print_leaderboard(as_json=args.json)
        else:
            print_subbenchmark_leaderboard(args.track, as_json=args.json)


if __name__ == "__main__":
    main()
