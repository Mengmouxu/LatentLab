"""DM-02b Surgical Verification: Per-Domain Action & Policy Heads Fix Multi-Domain GUI Collision (GPU 3).

In DM-02, shared-encoder multi-domain mixing IMPROVED linear state readability across all 3 domains
(GUI cursor R^2 0.913 -> 0.953, Push-T R^2 0.937 -> 0.975, Driving R^2 0.969 -> 0.985), yet closed-loop
GUI CUA dropped (14.3% -> 0-5.7%) when sharing a single 3D action/policy head (because Push-T and
Driving always set dim-2 click=0, biasing the shared head against clicking!).

Tests whether pairing Shared Visual Encoder + Per-Domain SIGReg with Per-Domain Action/Policy Adapters
eliminates action-space collision and preserves positive transfer across all 3 domains.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.envs import DrivingOccluderEnv, PushTContactEnv, StatefulGUICUAEnv
from latentlab.models.continuous_jepa import (
    ContinuousActionJEPA,
    ContinuousJEPAConfig,
    domain_conditional_sigreg,
)
from scripts.repro.run_bestpaper_ablations import bootstrap_ci95
from scripts.repro.run_waveA_latent_geometry import make_scheduler
from scripts.repro.run_waveE_probes_and_datamix import _probe_r2, collect_continuous_dataset


class MultiHeadGeneralistJEPA(nn.Module):
    """Shared visual encoder + shared spatial AdaLN trunk, with per-domain action & policy adapters."""

    def __init__(self, per_domain_heads: bool = True) -> None:
        super().__init__()
        self.per_domain_heads = per_domain_heads
        cfg = ContinuousJEPAConfig(action_dim=3, latent_dim=256, ctrl_dim=48, n_layers=4, n_heads=8, num_domains=3)
        self.core = ContinuousActionJEPA(cfg)
        d = 256
        if per_domain_heads:
            self.act_mlps = nn.ModuleList([
                nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(3)
            ])
            self.pol_heads = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(d * 3), nn.Linear(d * 3, d), nn.GELU(), nn.Linear(d, 3), nn.Tanh())
                for _ in range(3)
            ])

    def predict_next_dom(self, z: torch.Tensor, a: torch.Tensor, did: int) -> torch.Tensor:
        dom_t = torch.full((z.shape[0],), did, dtype=torch.long, device=z.device)
        if not self.per_domain_heads:
            return self.core.predict_next(z, a, domain_ids=dom_t)
        cond = self.act_mlps[did](a.to(z.dtype)) + self.core.domain_emb(dom_t)
        h = z + self.core.pred_pos
        for blk in self.core.blocks:
            h = blk(h, cond)
        return F.layer_norm(z + self.core.pred_out(self.core.pred_norm(h)), (z.shape[-1],))

    def predict_pol_dom(self, z: torch.Tensor, zg: torch.Tensor, did: int) -> torch.Tensor:
        if not self.per_domain_heads:
            return self.core.predict_policy(z, zg)
        pz = self.core.pool(z)
        pg = self.core.pool(zg.expand(z.shape[0], -1, -1) if zg.shape[0] == 1 and z.shape[0] > 1 else zg)
        return self.pol_heads[did](torch.cat([pz, pg, pg - pz], dim=-1))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path("benchmarks/v05_DM02b_perdomain_action_heads.json")
    fns = {
        0: ("pusht_dist", lambda s: PushTContactEnv(n_distractors=2, seed=s)),
        1: ("gui_cua", lambda s: StatefulGUICUAEnv(ad_distractor=False, seed=s)),
        2: ("driving", lambda s: DrivingOccluderEnv(enable_occluder=False, seed=s)),
    }
    pools, vals = {}, {}
    for did, (_, fn) in fns.items():
        pools[did] = collect_continuous_dataset(fn, n_transitions=10000, expert_ratio=0.50, action_dim=3, seed=400 + did)
        vals[did] = collect_continuous_dataset(fn, n_transitions=500, expert_ratio=0.40, action_dim=3, seed=1400 + did)
    gpu_p = {did: {k: v.to(device) for k, v in pools[did].items() if k != "state"} for did in fns}

    results = []
    steps = 2600
    for tag, per_dom in [
        ("shared_3d_action_and_policy_head", False),
        ("per_domain_action_and_policy_adapters", True),
    ]:
        torch.manual_seed(42)
        np.random.seed(42)
        model = MultiHeadGeneralistJEPA(per_domain_heads=per_dom).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
        sched = make_scheduler(opt, steps, 0.10)
        t0 = time.perf_counter()

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_tot = torch.tensor(0.0, device=device)
                z0_all, dom_all = [], []
                for did in range(3):
                    gp = gpu_p[did]
                    idx = torch.randint(0, gp["x_u8"].shape[0], (44,), device=device)
                    xb = gp["x_u8"][idx].float().div_(255.0)
                    xgb = gp["xg_u8"][idx].float().div_(255.0)
                    ab = gp["a"][idx]
                    em = gp["exp"][idx]
                    dt = torch.full((44,), did, dtype=torch.long, device=device)
                    z0 = model.core.encode(xb[:, 0], domain_ids=dt)
                    with torch.no_grad():
                        z1_t = model.core.encode_target(xb[:, 1], domain_ids=dt)
                        zg_t = model.core.encode_target(xgb, domain_ids=dt)
                    z1_p = model.predict_next_dom(z0, ab[:, 0], did)
                    l_j = F.smooth_l1_loss(z1_p.float(), z1_t.float())
                    l_p = (
                        F.smooth_l1_loss(model.predict_pol_dom(z0[em], zg_t[em], did).float(), ab[em, 0].float())
                        if bool(em.any().item())
                        else l_j * 0.0
                    )
                    loss_tot = loss_tot + (l_j + 0.75 * l_p) / 3.0
                    z0_all.append(z0)
                    dom_all.append(dt)
                l_sig = domain_conditional_sigreg(torch.cat(z0_all, dim=0), torch.cat(dom_all, dim=0))
                loss = loss_tot + 0.10 * l_sig
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.core.update_ema()

        tr_s = round(time.perf_counter() - t0, 1)
        model.eval()
        dom_out: Dict = {}
        srs = []
        for did, (dname, fn) in fns.items():
            xv = vals[did]["x_u8"][:, 0].float().to(device) / 255.0
            sv = vals[did]["state"].to(device)
            dt = torch.full((xv.shape[0],), did, dtype=torch.long, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zp = model.core.pool(model.core.encode(xv, domain_ids=dt)).float()
                r2 = _probe_r2(zp[:350], sv[:350, :2], zp[350:], sv[350:, :2])

            hits = []
            for ep in range(40):
                env = fn(75000 + ep * 29)
                xg = torch.from_numpy(env.render_goal_rgb(64)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                d1 = torch.tensor([did], dtype=torch.long, device=device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zg = model.core.encode_target(xg, domain_ids=d1)
                done = False
                info: Dict = {}
                while not done:
                    xc = torch.from_numpy(env.render_rgb(64)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z0 = model.core.encode(xc, domain_ids=d1)
                        # 1-step policy + 4-candidate local latent refinement around domain policy!
                        a_pol = model.predict_pol_dom(z0, zg, did)[0].float()
                        cands = torch.clamp(
                            torch.cat([a_pol.unsqueeze(0), a_pol.unsqueeze(0) + 0.22 * torch.randn(7, 3, device=device)], dim=0),
                            -1.0, 1.0,
                        )
                        z1_c = model.predict_next_dom(z0.expand(8, -1, -1), cands, did).float()
                        dists = (z1_c - zg.float()).pow(2).mean(dim=(1, 2)) + 0.35 * (cands - a_pol.unsqueeze(0)).pow(2).mean(dim=-1)
                        act = cands[int(dists.argmin().item())].cpu().numpy()
                    res = env.step(act[: env.action_dim])
                    done = res.done
                    info = res.info
                hits.append(100.0 if info.get("success", False) else 0.0)
            arr = np.array(hits, dtype=np.float64)
            dom_out[dname] = {"probe_r2_xy": r2, "sr_pct": round(float(arr.mean()), 1), "sr_ci95": round(bootstrap_ci95(arr), 1)}
            srs.append(dom_out[dname]["sr_pct"])

        rec = {"tag": tag, "per_domain_heads": per_dom, "train_time_s": tr_s, "avg_3domain_sr_pct": round(float(np.mean(srs)), 1), "domains": dom_out}
        results.append(rec)
        print(f"[DM-02b {tag}] {json.dumps(rec)}", flush=True)
        out_path.write_text(json.dumps({"experiment": "DM-02b_perdomain_action_policy_adapters", "results": results}, indent=2))


if __name__ == "__main__":
    main()
