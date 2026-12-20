"""DM-01b Surgical Fix for Action-Free Passive Video Mixing (GPU 0).

In DM-01, naive cold-start 10:90 mixing (where 90% of every batch from step 1 uses pseudo-actions
from an untrained IDM!) suffered 3.2x IDM confirmation-bias drift (MAE 0.162 -> 0.517) and diluted
the 10% labeled gradients 10x.

Tests the 2-rule remedy for Action-Free Video Mixing:
  Rule 1 (IDM Warmup): Train IDM + dynamics exclusively on the 10% labeled subset for the first
         600 steps before unlocking pseudo-action dynamics on the 90% passive video pool.
  Rule 2 (50:50 Stratified Batching): Sample 64 labeled + 64 passive clips per batch (instead of
         naive 13 labeled + 115 passive) so ground-truth action anchoring is never drowned out!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from latentlab.envs import PushTContactEnv
from latentlab.models.continuous_jepa import ContinuousActionJEPA, ContinuousJEPAConfig
from scripts.repro.run_waveA_latent_geometry import make_scheduler
from scripts.repro.run_waveE_probes_and_datamix import collect_continuous_dataset, eval_closed_loop_env


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path("benchmarks/v05_DM01b_staged_passive_video_fix.json")
    pusht_fn = lambda s: PushTContactEnv(n_distractors=0, seed=s)  # noqa: E731

    full_pool = collect_continuous_dataset(pusht_fn, n_transitions=20000, expert_ratio=0.35, action_dim=2, seed=909)
    ood_play = collect_continuous_dataset(pusht_fn, n_transitions=600, expert_ratio=0.0, action_dim=2, seed=5555)
    xo_gpu = ood_play["x_u8"].float().to(device) / 255.0
    ao_gpu = ood_play["a"].to(device)

    x_gpu = full_pool["x_u8"].to(device)
    xg_gpu = full_pool["xg_u8"].to(device)
    a_gpu = full_pool["a"].to(device)
    r_gpu = full_pool["r"].to(device)
    v_gpu = full_pool["v"].to(device)
    e_gpu = full_pool["exp"].to(device)

    n_lab = 2000  # 10% action-labeled, 18,000 (90%) action-free passive video!
    steps = 2200
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = ContinuousJEPAConfig(action_dim=2, latent_dim=256, ctrl_dim=48, n_layers=4, n_heads=8)
    model = ContinuousActionJEPA(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, steps, 0.10)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        if step <= 600:
            # Stage 1: Warm up encoder, IDM, and policy on the 2k labeled set
            idx = torch.randint(0, n_lab, (128,), device=device)
            ha = torch.ones(128, dtype=torch.bool, device=device)
        else:
            # Stage 2: Stratified 50:50 batch (64 labeled anchor + 64 action-free passive w/ warm IDM!)
            idx_l = torch.randint(0, n_lab, (64,), device=device)
            idx_u = torch.randint(n_lab, 20000, (64,), device=device)
            idx = torch.cat([idx_l, idx_u], dim=0)
            ha = torch.cat([
                torch.ones(64, dtype=torch.bool, device=device),
                torch.zeros(64, dtype=torch.bool, device=device),
            ], dim=0)

        xb = x_gpu[idx].float().div_(255.0)
        xgb = xg_gpu[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.compute_loss(
                xb, a_gpu[idx], r_gpu[idx], v_gpu[idx], xgb,
                is_expert=e_gpu[idx], has_action=ha, cali_weight=0.5, task_grounded=False,
            )
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_ema()

    tr_s = round(time.perf_counter() - t0, 1)
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z0 = model.encode(xo_gpu[:400, 0])
        z1 = model.encode_target(xo_gpu[:400, 1])
        z2 = model.encode_target(xo_gpu[:400, 2])
        a_hat = model.predict_idm(z0, z1).float()
        idm_mae = round(float(F.l1_loss(a_hat, ao_gpu[:400, 0].float()).item()), 4)
        z2_p = model.predict_next(model.predict_next(z0, ao_gpu[:400, 0]), ao_gpu[:400, 1])
        sc = z2.float().std().clamp(min=1e-4)
        ood_gain = round(
            100.0 * (1.0 - float(((z2_p.float() - z2.float()).abs().mean() / sc).item())
                     / max(1e-6, float(((z0.float() - z2.float()).abs().mean() / sc).item()))),
            2,
        )

    rec = {
        "tag": "staged_50_50_warm_idm_10pct_labeled_plus_90pct_passive",
        "train_time_s": tr_s,
        "unseen_idm_mae": idm_mae,
        "ood_exploratory_2step_gain_pct": ood_gain,
        "bc_reactive": eval_closed_loop_env(model, pusht_fn, device, planner="bc", n_episodes=35, horizon=5),
        "cem_pure_l2": eval_closed_loop_env(model, pusht_fn, device, planner="pure_l2", n_episodes=35, horizon=5),
        "cem_policy_anchored": eval_closed_loop_env(model, pusht_fn, device, planner="policy_anchored", n_episodes=35, horizon=5),
    }
    print(f"[DM-01b Staged Fix] {json.dumps(rec)}", flush=True)
    out_path.write_text(json.dumps({"experiment": "DM-01b_staged_passive_video_fix", "result": rec}, indent=2))


if __name__ == "__main__":
    main()
