"""Macro 321.1M Upper-LR Boundary Check + Full 3-Domain Val Eval (GPU 3).

Extends S-00b (where lr=3.6e-4 was still monotonically improving with zero NaN) across
lr in {3.6e-4, 7.2e-4, 1.4e-3, 2.4e-3} and evaluates ALL 1,454 held-out val clips across
LIBERO (Robo), ViZDoom (Gaming), and Mind2Web+AC (CUA) to find the true LR peak / cliff.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from latentlab.adapters.actions import Domain
from latentlab.data.dataset import CachedLatentDataset
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/h200_4gpu.yaml")
    p.add_argument("--out-json", type=str, default="benchmarks/sweep_S00b_macro_upper_lr.json")
    p.add_argument("--data-dir", type=str, default="./data_cache")
    p.add_argument("--steps", type=int, default=450)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path(args.config).read_text())
    e_cfg, m_cfg = cfg["encoder"], cfg["model"]
    d_root = Path(args.data_dir)
    ds_tr = CachedLatentDataset(str(d_root / "train"))
    ds_va = CachedLatentDataset(str(d_root / "val"))
    print(f"[S-00b-upper] train={len(ds_tr)} val={len(ds_va)} cached trajectories", flush=True)

    grid = [
        {"tag": "lr3.6e4_fullval", "lr": 3.6e-4, "wd": 0.05, "wu": 100, "clip": 0.8},
        {"tag": "lr7.2e4_fullval", "lr": 7.2e-4, "wd": 0.05, "wu": 100, "clip": 0.8},
        {"tag": "lr1.4e3_fullval", "lr": 1.4e-3, "wd": 0.05, "wu": 100, "clip": 0.8},
        {"tag": "lr2.4e3_fullval", "lr": 2.4e-3, "wd": 0.05, "wu": 100, "clip": 0.8},
    ]
    out_path = Path(args.out_json)
    results = []
    steps = args.steps

    for c in grid:
        torch.manual_seed(42)
        loader = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=2)
        it = iter(loader)
        lcfg = LatentLabConfig(
            latent_dim=e_cfg["latent_dim"],
            spatial_h=e_cfg["patch_grid"][0] // m_cfg["spatial_pool_stride"],
            spatial_w=e_cfg["patch_grid"][1] // m_cfg["spatial_pool_stride"],
            d_model=m_cfg["d_model"], n_layers=m_cfg["n_layers"], n_heads=m_cfg["n_heads"],
            context_frames=m_cfg["context_frames"], rollout_horizon=m_cfg["rollout_horizon"],
            dropout=m_cfg["dropout"],
        )
        model = LatentLabWorldModel(lcfg).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"], betas=(0.9, 0.95))

        def _lr(s: int, _wu: int = c["wu"]) -> float:
            if _wu > 0 and s < _wu:
                return float(s + 1) / float(_wu)
            prog = float(s - _wu) / float(max(1, steps - _wu))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr)
        nan_hit = False
        t0 = time.perf_counter()
        for _ in range(steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model(batch)
            if not torch.isfinite(loss):
                nan_hit = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
            opt.step()
            sched.step()
        train_s = time.perf_counter() - t0
        rec = {**c, "steps": steps, "train_time_s": round(train_s, 1), "nan_diverged": nan_hit}
        if not nan_hit:
            model.eval()
            dom_stats = {d: {"l1": [], "copy": []} for d in (int(Domain.ROBO), int(Domain.GAMING), int(Domain.CUA))}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for vb in val_loader:
                    vb = {k: v.to(device) for k, v in vb.items()}
                    z = vb["latents"]
                    z_pred = model.rollout(z[:, :3], vb["domain_id"], vb["action_cont"], vb["action_disc1"], vb["action_disc2"], horizon=1, use_kv_cache=False)[:, 0]
                    z_gt = z[:, 3]
                    z_cp = z[:, 2]
                    for idx_b in range(z.shape[0]):
                        did = int(vb["domain_id"][idx_b].item())
                        dom_stats[did]["l1"].append(float((z_pred[idx_b] - z_gt[idx_b]).abs().mean().item()))
                        dom_stats[did]["copy"].append(float((z_cp[idx_b] - z_gt[idx_b]).abs().mean().item()))
            for did, name in [(int(Domain.ROBO), "robo"), (int(Domain.GAMING), "gaming"), (int(Domain.CUA), "cua")]:
                if dom_stats[did]["l1"]:
                    l1_m = float(np.mean(dom_stats[did]["l1"]))
                    cp_m = float(np.mean(dom_stats[did]["copy"]))
                    rec[f"{name}_n"] = len(dom_stats[did]["l1"])
                    rec[f"{name}_gain1_pct"] = round(100.0 * (1.0 - l1_m / max(1e-6, cp_m)), 2)
                    rec[f"{name}_l1"] = round(l1_m, 4)
        results.append(rec)
        print(f"[S-00b-upper {c['tag']:16s}] {json.dumps(rec)}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": "S-00b_macro_upper_lr_fullval", "results": results}, indent=2))
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
