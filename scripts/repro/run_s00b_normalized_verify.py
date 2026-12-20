"""Clean Full-Val Normalized Verification of Macro 321.1M Optimal LR (GPU 3).

Compares old default (lr=1.8e-4) vs S-00b-upper winner (lr=7.2e-4) on ALL 1,454 held-out
val clips using exact eval_tri_domain.py normalize_latents() so LIBERO / ViZDoom / Mind2Web+AC
gains (1-step, 3-step, IDM, Policy) are 100% apples-to-apples.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from latentlab.adapters.actions import Domain
from latentlab.data.dataset import CachedLatentDataset
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel, normalize_latents


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path("configs/h200_4gpu.yaml").read_text())
    e_cfg, m_cfg = cfg["encoder"], cfg["model"]
    ds_tr = CachedLatentDataset("./data_cache/train")
    ds_va = CachedLatentDataset("./data_cache/val")

    grid = [
        {"tag": "old_lr1.8e4", "lr": 1.8e-4, "wd": 0.05, "wu": 100, "clip": 0.8},
        {"tag": "tuned_lr7.2e4", "lr": 7.2e-4, "wd": 0.05, "wu": 100, "clip": 0.8},
    ]
    steps = 450
    results = []
    out_path = Path("benchmarks/sweep_S00b_macro_normalized_verify.json")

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
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
            opt.step()
            sched.step()
        train_s = time.perf_counter() - t0
        model.eval()

        acc = {int(d): {"l1_1": [], "cp_1": [], "l1_3": [], "cp_3": [], "idm": [], "pol": [], "idm_acc": [], "pol_acc": []} for d in Domain}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for vb in val_loader:
                vb = {k: v.to(device) for k, v in vb.items()}
                z = normalize_latents(vb["latents"].to(torch.bfloat16))
                dom = vb["domain_id"]
                ac = vb["action_cont"].to(torch.bfloat16)
                ad1, ad2 = vb["action_disc1"], vb["action_disc2"]
                t_ctx = model.cfg.context_frames
                h = z.shape[1] - t_ctx
                zp1 = model.predict_next(z[:, :-1], dom, ac, ad1, ad2)
                zr = model.rollout(z[:, :t_ctx], dom, ac, ad1, ad2, horizon=h, use_kv_cache=True)
                idm_p = model.predict_idm(z[:, :-1], z[:, 1:])
                pol_p = model.predict_policy(z[:, :-1], z[:, -1:])
                for d in Domain:
                    di = int(d)
                    m = dom == di
                    if not m.any():
                        continue
                    acc[di]["l1_1"].append(F.l1_loss(zp1[m].float(), z[m, 1:].float()).item())
                    acc[di]["cp_1"].append(F.l1_loss(z[m, :-1].float(), z[m, 1:].float()).item())
                    acc[di]["l1_3"].append(F.l1_loss(zr[m].float(), z[m, t_ctx:].float()).item())
                    acc[di]["cp_3"].append(F.l1_loss(z[m, t_ctx - 1 : t_ctx].expand_as(z[m, t_ctx:]).float(), z[m, t_ctx:].float()).item())
                    if d == Domain.ROBO:
                        acc[di]["idm"].append(F.l1_loss(idm_p["robo_cont"][m].float(), ac[m, :, :7].float()).item())
                        acc[di]["pol"].append(F.l1_loss(pol_p["robo_cont"][m].float(), ac[m, :, :7].float()).item())
                    elif d == Domain.GAMING:
                        acc[di]["idm"].append(F.l1_loss(idm_p["game_cont"][m].float(), ac[m, :, :9].float()).item())
                        acc[di]["pol"].append(F.l1_loss(pol_p["game_cont"][m].float(), ac[m, :, :9].float()).item())
                        acc[di]["idm_acc"].append((idm_p["game_logits"][m].argmax(-1) == ad1[m]).float().mean().item())
                        acc[di]["pol_acc"].append((pol_p["game_logits"][m].argmax(-1) == ad1[m]).float().mean().item())
                    else:
                        acc[di]["idm"].append(F.l1_loss(idm_p["cua_cont"][m, :, :2].float(), ac[m, :, :2].float()).item())
                        acc[di]["pol"].append(F.l1_loss(pol_p["cua_cont"][m, :, :2].float(), ac[m, :, :2].float()).item())
                        acc[di]["idm_acc"].append((idm_p["cua_event_logits"][m].argmax(-1) == ad1[m]).float().mean().item())
                        acc[di]["pol_acc"].append((pol_p["cua_event_logits"][m].argmax(-1) == ad1[m]).float().mean().item())

        dom_out = {}
        for d in Domain:
            di = int(d)
            l1_1, cp_1 = float(np.mean(acc[di]["l1_1"])), float(np.mean(acc[di]["cp_1"]))
            l1_3, cp_3 = float(np.mean(acc[di]["l1_3"])), float(np.mean(acc[di]["cp_3"]))
            entry = {
                "gain1_pct": round(100.0 * (1.0 - l1_1 / max(1e-6, cp_1)), 2),
                "gain3_pct": round(100.0 * (1.0 - l1_3 / max(1e-6, cp_3)), 2),
                "l1_1": round(l1_1, 4),
                "l1_3": round(l1_3, 4),
            }
            if acc[di]["idm"]:
                entry["idm_mae"] = round(float(np.mean(acc[di]["idm"])), 4)
                entry["pol_mae"] = round(float(np.mean(acc[di]["pol"])), 4)
            if acc[di]["idm_acc"]:
                entry["idm_acc_pct"] = round(100.0 * float(np.mean(acc[di]["idm_acc"])), 2)
                entry["pol_acc_pct"] = round(100.0 * float(np.mean(acc[di]["pol_acc"])), 2)
            dom_out[d.name.lower()] = entry
        rec = {**c, "steps": steps, "train_time_s": round(train_s, 1), "domains": dom_out}
        results.append(rec)
        print(f"[S-00b-norm {c['tag']:14s}] {json.dumps(rec)}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": "S-00b_macro_normalized_verify", "results": results}, indent=2))
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
