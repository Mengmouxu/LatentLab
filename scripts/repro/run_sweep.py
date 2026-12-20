"""Config-driven LR & Hyperparameter Sweep Launcher for LatentLab (v0.4).

Reads structured sweep definitions from `configs/sweeps_lr_hparam.yaml`.
Supports:
  --dry-run   : CPU-safe inspection of trial count, configs, and commands (zero GPU needed).
  --run-s00   : Execute MicroJEPA LR / Warmup / WD / Batch / Clip / EMA sweep on Goal-Conditioned
                ARC-Ops using the EXACT 80-puzzle + geometry eval protocol from E-06
                (run_bestpaper_ablations.py) so results are 100% apples-to-apples!
  --screen    : High-signal 18-trial orthogonal screen (fast on 2x H200: ~22 min total).
  --shard-id / --num-shards : Parallel multi-GPU sharding.

Example:
  python scripts/run_sweep.py --sweep ALL --dry-run
  CUDA_VISIBLE_DEVICES=0 python scripts/run_sweep.py --sweep S-00_micro_lr_optim --run-s00 --screen --shard-id 0 --num-shards 2 --out-json outputs/sweeps/s00_shard0.json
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


def build_screen18_trials() -> List[Dict[str, Any]]:
    """High-signal 18-trial sweep around baseline (lr=4e-4, wu=0.0, wd=1e-2, bs=128, clip=1.0, ema=0.992)."""
    base = dict(lr=4e-4, warmup_ratio=0.05, weight_decay=1e-2, batch_size=128, grad_clip=1.0, ema_decay=0.992)
    raw = [
        # Baseline (exact E-06 reference point: no warmup)
        {**base, "tag": "baseline_lr4e4_wu0", "warmup_ratio": 0.0},
        # LR axis (with 5% warmup)
        {**base, "tag": "lr_1e4", "lr": 1e-4},
        {**base, "tag": "lr_2e4", "lr": 2e-4},
        {**base, "tag": "lr_4e4_wu05", "lr": 4e-4},
        {**base, "tag": "lr_8e4", "lr": 8e-4},
        {**base, "tag": "lr_1.2e3", "lr": 1.2e-3},
        # Warmup axis (especially testing high LR stability!)
        {**base, "tag": "lr4e4_wu10", "warmup_ratio": 0.10},
        {**base, "tag": "lr4e4_wu20", "warmup_ratio": 0.20},
        {**base, "tag": "lr8e4_wu0", "lr": 8e-4, "warmup_ratio": 0.0},
        {**base, "tag": "lr8e4_wu10", "lr": 8e-4, "warmup_ratio": 0.10},
        # Weight decay axis
        {**base, "tag": "wd_1e3", "weight_decay": 1e-3},
        {**base, "tag": "wd_5e2", "weight_decay": 5e-2},
        {**base, "tag": "wd_1e1", "weight_decay": 1e-1},
        # Batch size & grad clip axes
        {**base, "tag": "bs_64", "batch_size": 64},
        {**base, "tag": "bs_256", "batch_size": 256},
        {**base, "tag": "clip_0.5", "grad_clip": 0.5},
        # EMA target decay axis
        {**base, "tag": "ema_0.985", "ema_decay": 0.985},
        {**base, "tag": "ema_0.996", "ema_decay": 0.996},
    ]
    return raw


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


def run_s00_arc(
    trials: List[Dict[str, Any]],
    steps: int,
    seed: int,
    arc_root: str,
    out_path: Path,
    shard_id: int,
    num_shards: int,
    max_trials: int,
) -> None:
    import torch

    from latentlab.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv, apply_arc_primitive
    from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
    from scripts.repro.run_bestpaper_ablations import bootstrap_ci95, effective_rank
    from scripts.repro.run_tiny_benchmarks import collect_arc_data, to_tensor_img

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[S-00 shard {shard_id}/{num_shards}] Device={device} | Collecting ARC-Ops transitions...", flush=True)
    data = collect_arc_data(n_transitions=22000, seed=42)
    x_gpu = data["x_u8"].to(device)
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    n_data = x_gpu.shape[0]

    eval_env = ARCWorldEnv(arc_root=arc_root, split="evaluation", grid_size=10, seed=777)
    sharded = [t for i, t in enumerate(trials) if i % num_shards == shard_id]
    chosen = sharded[:max_trials] if max_trials > 0 else sharded
    results: List[Dict[str, Any]] = []

    for ti, tr in enumerate(chosen, start=1):
        lr = float(tr["lr"])
        warmup_ratio = float(tr["warmup_ratio"])
        wd = float(tr["weight_decay"])
        batch_size = int(tr.get("batch_size", 128))
        grad_clip = float(tr.get("grad_clip", 1.0))
        ema_decay = float(tr.get("ema_decay", 0.992))
        tag = str(tr.get("tag", f"lr{lr}_wu{warmup_ratio}_wd{wd}_bs{batch_size}_ema{ema_decay}"))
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
        nan_hit = False
        nan_count = 0
        last_metrics: Dict[str, float] = {}

        for _step in range(1, steps + 1):
            idx = torch.randint(0, n_data, (batch_size,), device=device)
            xb = x_gpu[idx].float().div_(255.0)
            xgb = xg_gpu[idx].float().div_(255.0)
            ab = a_gpu[idx]
            rb = r_gpu[idx]
            vb = v_gpu[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, met = model.compute_loss(xb, ab, rb, vb, x_goal=xgb)
            if not torch.isfinite(loss):
                nan_count += 1
                if nan_count >= 5:
                    nan_hit = True
                    break
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            model.update_ema()
            last_metrics = {k: float(v) for k, v in met.items()}

        train_s = time.perf_counter() - t0
        rec: Dict[str, Any] = {
            "tag": tag,
            "lr": lr,
            "warmup_ratio": warmup_ratio,
            "weight_decay": wd,
            "batch_size": batch_size,
            "grad_clip": grad_clip,
            "ema_decay": ema_decay,
            "steps": steps,
            "seed": seed,
            "nan_diverged": nan_hit,
            "nan_skips": nan_count,
            "train_time_s": round(train_s, 1),
            "last_metrics": {k: round(v, 4) for k, v in last_metrics.items()},
        }

        if not nan_hit:
            model.eval()
            pol_hits, beam_hits, cell_accs = [], [], []
            z_samples, err1_l, err3_l, cf_ratios, idm_val_hits = [], [], [], [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for i in range(80):
                    depth = 2 if i < 40 else 3
                    eval_env.rng = np.random.default_rng(777 + i * 31)
                    g0, g_goal, true_prog = eval_env.reset(depth=depth, grid_idx=i)
                    x0 = to_tensor_img(ARCWorldEnv.render_rgb(g0, 64)).unsqueeze(0).to(device)
                    xg = to_tensor_img(ARCWorldEnv.render_rgb(g_goal, 64)).unsqueeze(0).to(device)
                    z0 = model.encode(x0)
                    zg = model.encode_target(xg)
                    z_samples.append(z0.float().mean(dim=1))

                    cur_g = g0.copy()
                    zc = z0
                    for si, act_gt in enumerate(true_prog):
                        nxt_g = apply_arc_primitive(cur_g, act_gt)
                        xn = to_tensor_img(ARCWorldEnv.render_rgb(nxt_g, 64)).unsqueeze(0).to(device)
                        zn_gt = model.encode_target(xn)
                        a_t = torch.tensor([act_gt], device=device)
                        zn_pr = model.predict_next(zc, a_t)
                        e_t = float((zn_pr.float() - zn_gt.float()).abs().mean().item())
                        if si == 0:
                            err1_l.append(e_t)
                            aw = torch.tensor([(act_gt + 3) % len(ARC_ACTION_NAMES)], device=device)
                            zn_w = model.predict_next(zc, aw)
                            e_w = float((zn_w.float() - zn_gt.float()).abs().mean().item())
                            cf_ratios.append(e_w / max(1e-5, e_t))
                            p0_i, p1_i = model._pool(z0), model._pool(zn_gt)
                            idm_p = int(model.idm(torch.cat([p0_i, p1_i, p1_i - p0_i], dim=-1))[0].argmax().item())
                            idm_val_hits.append(int(idm_p == act_gt))
                        if si == len(true_prog) - 1 and depth == 3:
                            err3_l.append(e_t)
                        zc = zn_pr
                        cur_g = nxt_g

                    eval_env.curr = g0.copy()
                    s_pol = False
                    for _ in range(depth):
                        zc_p = model.encode(to_tensor_img(ARCWorldEnv.render_rgb(eval_env.curr, 64)).unsqueeze(0).to(device))
                        a_p = int(model.predict_policy(zc_p, zg)[0].argmax().item())
                        _, _, s_pol = eval_env.step(a_p)
                        if s_pol:
                            break
                    pol_hits.append(int(s_pol))

                    eval_env.curr = g0.copy()
                    s_bm = False
                    for si in range(depth):
                        zc_b = model.encode(to_tensor_img(ARCWorldEnv.render_rgb(eval_env.curr, 64)).unsqueeze(0).to(device))
                        path, _, _ = model.plan_goal_beam(zc_b, zg, depth=depth - si, beam_width=24)
                        _, _, s_bm = eval_env.step(path[0])
                        if s_bm:
                            break
                    beam_hits.append(int(s_bm))
                    cell_accs.append(float(np.mean(eval_env.curr == g_goal)))

            Z = torch.cat(z_samples, dim=0)
            pol_arr = np.array(pol_hits, dtype=np.float64) * 100.0
            bm_arr = np.array(beam_hits, dtype=np.float64) * 100.0
            rec.update(
                {
                    "policy_1step_pct": round(float(pol_arr.mean()), 1),
                    "policy_ci95": round(bootstrap_ci95(pol_arr), 1),
                    "beam24_exact_pct": round(float(bm_arr.mean()), 1),
                    "beam24_ci95": round(bootstrap_ci95(bm_arr), 1),
                    "cell_acc_pct": round(100.0 * float(np.mean(cell_accs)), 2),
                    "val_gt_idm_acc_pct": round(100.0 * float(np.mean(idm_val_hits)), 1),
                    "effective_rank_erank": round(effective_rank(Z), 1),
                    "min_channel_std": round(float(Z.std(dim=0).min().item()), 4),
                    "mean_channel_std": round(float(Z.std(dim=0).mean().item()), 4),
                    "cf_sensitivity_ratio": round(float(np.mean(cf_ratios)), 2),
                    "step1_latent_l1": round(float(np.mean(err1_l)), 4),
                    "step3_latent_l1": round(float(np.mean(err3_l)), 4),
                    "drift_ratio_3_over_1": round(float(np.mean(err3_l)) / max(1e-5, float(np.mean(err1_l))), 2),
                }
            )

        results.append(rec)
        print(f"[S-00 s{shard_id} {ti:02d}/{len(chosen)} {tag}] {json.dumps(rec)}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "sweep": "S-00_micro_lr_optim",
                    "shard_id": shard_id,
                    "num_shards": num_shards,
                    "results": results,
                },
                indent=2,
            )
        )


def main() -> None:
    p = argparse.ArgumentParser(description="LatentLab config-driven LR & hyperparameter sweep launcher.")
    p.add_argument("--config", type=str, default="configs/sweeps_lr_hparam.yaml")
    p.add_argument("--sweep", type=str, default="ALL", help="Sweep key in YAML or ALL.")
    p.add_argument("--dry-run", action="store_true", help="Print expanded trial matrix without running GPUs.")
    p.add_argument("--run-s00", action="store_true", help="Execute S-00 ARC-Ops LR/optim sweep.")
    p.add_argument("--screen", action="store_true", help="Use high-signal 18-trial orthogonal screen.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-trials", type=int, default=0, help="Cap trials per shard (0 = all).")
    p.add_argument("--arc-root", type=str, default="./data_cache/arc_agi")
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    cfg_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sweeps: Dict[str, Any] = cfg_data["sweeps"]

    if args.run_s00:
        spec = sweeps["S-00_micro_lr_optim"]
        trials = build_screen18_trials() if args.screen else expand_grid(spec["stages"]["stage1_lr_warmup_wd"]["grid"])
        out_p = Path(args.out_json) if args.out_json else Path(spec["output_json"])
        run_s00_arc(
            trials=trials,
            steps=args.steps,
            seed=args.seed,
            arc_root=args.arc_root,
            out_path=out_p,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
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
