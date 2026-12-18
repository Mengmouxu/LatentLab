"""Config-driven LR & Hyperparameter Sweep Launcher for LatentDive (v0.4).

Reads structured sweep definitions from `configs/sweeps_lr_hparam.yaml`.
Supports:
  --dry-run   : CPU-safe inspection of trial count, configs, and commands (zero GPU needed).
  --run-s00   : Execute Stage-1 MicroJEPA LR / Warmup / Weight Decay screen on ARC-Ops
                (writes standardized JSON to benchmarks/sweep_S00_micro_lr_optim.json).

Example:
  python scripts/run_sweep.py --sweep S-00_micro_lr_optim --dry-run
  CUDA_VISIBLE_DEVICES=0 python scripts/run_sweep.py --sweep S-00_micro_lr_optim --run-s00 --steps 2400
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml


def expand_grid(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def print_sweep_plan(sweep_id: str, spec: Dict[str, Any]) -> None:
    print(f"=== Sweep: {sweep_id} ===")
    print(f"  Pillar      : {spec.get('pillar')}")
    print(f"  Status      : {spec.get('status')}")
    print(f"  GPU Budget  : {spec.get('gpu_budget')}")
    print(f"  Output JSON : {spec.get('output_json')}")
    if spec.get("baseline_note"):
        print(f"  Baseline    : {spec['baseline_note']}")
    if spec.get("prerequisite"):
        print(f"  Prereq      : {spec['prerequisite']}")

    if "stages" in spec:
        for st_name, st_cfg in spec["stages"].items():
            trials = expand_grid(st_cfg.get("grid", {}))
            print(f"\n  [{st_name}] {st_cfg.get('description', '')} -> {len(trials)} trials")
            for idx, tr in enumerate(trials[:6], start=1):
                print(f"    {idx:02d}. {tr}")
            if len(trials) > 6:
                print(f"    ... ({len(trials) - 6} more trials)")
    elif "grid" in spec:
        trials = expand_grid(spec["grid"])
        print(f"\n  Grid -> {len(trials)} trials")
        for idx, tr in enumerate(trials[:8], start=1):
            print(f"    {idx:02d}. {tr}")
        if len(trials) > 8:
            print(f"    ... ({len(trials) - 8} more trials)")


def run_s00_stage1_arc(
    trials: List[Dict[str, Any]],
    steps: int,
    seed: int,
    batch_size: int,
    ema_decay: float,
    grad_clip: float,
    arc_root: str,
    out_path: Path,
    max_trials: int,
) -> None:
    import torch

    from latentdive.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv
    from latentdive.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
    from scripts.run_bestpaper_ablations import bootstrap_ci95, effective_rank
    from scripts.run_tiny_benchmarks import collect_arc_data, to_tensor_img

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[S-00] Device={device} | Collecting official ARC-Ops training transitions...", flush=True)
    data = collect_arc_data(n_transitions=22000, seed=seed, arc_root=arc_root)
    x_gpu = data["x_u8"].to(device)
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    n_data = x_gpu.shape[0]

    eval_env = ARCWorldEnv(arc_root=arc_root, split="evaluation", grid_size=10, seed=777)
    chosen = trials[:max_trials] if max_trials > 0 else trials
    results: List[Dict[str, Any]] = []

    for ti, tr in enumerate(chosen, start=1):
        lr = float(tr["lr"])
        warmup_ratio = float(tr["warmup_ratio"])
        wd = float(tr["weight_decay"])
        warmup_steps = int(round(steps * warmup_ratio))

        torch.manual_seed(seed)
        np.random.seed(seed)
        cfg = MicroJEPAConfig(
            num_actions=len(ARC_ACTION_NAMES),
            latent_dim=256,
            spatial_side=8,
            n_layers=6,
            n_heads=8,
            ema_decay=ema_decay,
            goal_conditioned=True,
            task_grounded=False,
        )
        model = MicroJEPAWorldModel(cfg).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95))

        def lr_mult(step: int, _wu: int = warmup_steps) -> float:
            if _wu > 0 and step < _wu:
                return float(step + 1) / float(max(1, _wu))
            prog = float(step - _wu) / float(max(1, steps - _wu))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        nan_hit = False
        last_metrics: Dict[str, float] = {}

        for step in range(1, steps + 1):
            idx = torch.from_numpy(rng.integers(0, n_data, size=batch_size)).to(device)
            xb = x_gpu[idx].float() / 255.0
            xgb = xg_gpu[idx].float() / 255.0
            ab = a_gpu[idx]
            rb = r_gpu[idx]
            vb = v_gpu[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, met = model.compute_loss(xb, ab, rb, vb, x_goal=xgb)
            if not torch.isfinite(loss):
                nan_hit = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            model.update_ema()
            last_metrics = {k: float(v) for k, v in met.items()}

        train_s = time.perf_counter() - t0
        rec: Dict[str, Any] = {
            "trial": ti,
            "lr": lr,
            "warmup_ratio": warmup_ratio,
            "weight_decay": wd,
            "batch_size": batch_size,
            "grad_clip": grad_clip,
            "ema_decay": ema_decay,
            "steps": steps,
            "seed": seed,
            "nan_diverged": nan_hit,
            "train_time_s": round(train_s, 1),
            "last_metrics": {k: round(v, 4) for k, v in last_metrics.items()},
        }

        if not nan_hit:
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                # Geometry health check (never rely on L1 alone!)
                eval_idx = torch.arange(min(256, n_data), device=device)
                z0_s = model.encode(x_gpu[eval_idx, 0].float() / 255.0)
                z_flat = z0_s.reshape(-1, z0_s.shape[-1])
                rec["erank"] = round(effective_rank(z_flat[:1024]), 2)
                rec["min_std"] = round(float(z_flat.float().std(dim=0).min().item()), 4)

                # Closed-loop 40 unseen ARC-Ops H=3 puzzles with Beam-24
                hits, lats = [], []
                for pi in range(40):
                    eval_env.rng = np.random.default_rng(12000 + pi * 31)
                    g0, g_goal, _ = eval_env.reset(depth=3, grid_idx=pi)
                    eval_env.curr = g0.copy()
                    xg_t = to_tensor_img(ARCWorldEnv.render_rgb(g_goal, 64)).unsqueeze(0).to(device)
                    zg_e = model.encode_target(xg_t)
                    solved = False
                    tp0 = time.perf_counter()
                    for si in range(3):
                        z_c = model.encode(to_tensor_img(ARCWorldEnv.render_rgb(eval_env.curr, 64)).unsqueeze(0).to(device))
                        path, _, _ = model.plan_goal_beam(z_c, zg_e, depth=3 - si, beam_width=24)
                        _, _, solved = eval_env.step(path[0])
                        if solved:
                            break
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    lats.append((time.perf_counter() - tp0) * 1000.0)
                    hits.append(int(solved))

                arr_h = np.array(hits, dtype=np.float32) * 100.0
                rec["arc_h3_beam24_pct"] = round(float(arr_h.mean()), 1)
                rec["arc_h3_ci95"] = round(bootstrap_ci95(arr_h), 1)
                rec["arc_h3_ms"] = round(float(np.mean(lats)), 1)

        results.append(rec)
        print(f"[S-00 {ti:02d}/{len(chosen)}] {rec}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"sweep": "S-00_micro_lr_optim", "stage": "stage1_lr_warmup_wd", "results": results}, indent=2)
        )


def main() -> None:
    p = argparse.ArgumentParser(description="LatentDive config-driven LR & hyperparameter sweep launcher.")
    p.add_argument("--config", type=str, default="configs/sweeps_lr_hparam.yaml")
    p.add_argument("--sweep", type=str, default="ALL", help="Sweep key in YAML or ALL.")
    p.add_argument("--dry-run", action="store_true", help="Print expanded trial matrix without running GPUs.")
    p.add_argument("--run-s00", action="store_true", help="Execute S-00 Stage-1 ARC-Ops LR/warmup/WD sweep.")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-trials", type=int, default=0, help="Cap trials for quick smoke tests (0 = all).")
    p.add_argument("--arc-root", type=str, default="./data_cache/arc_agi")
    args = p.parse_args()

    cfg_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sweeps: Dict[str, Any] = cfg_data["sweeps"]

    if args.run_s00:
        spec = sweeps["S-00_micro_lr_optim"]
        st1 = spec["stages"]["stage1_lr_warmup_wd"]
        trials = expand_grid(st1["grid"])
        fixed = st1["fixed"]
        run_s00_stage1_arc(
            trials=trials,
            steps=args.steps,
            seed=args.seed,
            batch_size=int(fixed["batch_size"]),
            ema_decay=float(fixed["ema_decay"]),
            grad_clip=float(fixed["grad_clip"]),
            arc_root=args.arc_root,
            out_path=Path(spec["output_json"]),
            max_trials=args.max_trials,
        )
        return

    keys = list(sweeps.keys()) if args.sweep == "ALL" else [args.sweep]
    for k in keys:
        if k not in sweeps:
            raise KeyError(f"Unknown sweep '{k}'. Available: {list(sweeps.keys())}")
        print_sweep_plan(k, sweeps[k])
        print()


if __name__ == "__main__":
    main()
