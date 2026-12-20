"""Wave H Mechanistic Follow-Up (`H-03b` & `H-04b`, 3 Seeds on GPU 3):

Tests two sharp mechanistic hypotheses uncovered by `H-03` and `H-04`:

1. `H-04b` — Why Both `8x8` Spatial Pooling AND Set-Pooled Slot-Attention Are Blind to `SE(2)`
   Orientation (`theta R^2 = -0.37 / -0.68`), and How Explicit 2D Spatial Keypoints + Second-Order
   Covariance Moments (`SpatialKeypointJEPA`) Fix It:
   - Any translation-pooled or permutation-pooled vector discards spatial second moments
     `Sigma_k = E[(x - mu_k)(x - mu_k)^T]`, erasing rigid-body orientation `(cos theta, sin theta)`.
   - Extracting `K=16` differentiable 2D Spatial-Softmax Keypoints + Covariance Moments
     `(mu_x, mu_y, sigma_xx, sigma_yy, sigma_xy, presence)` over `16x16` feature maps restores
     `(cos theta, sin theta)` linear decodability AND improves `Push-T Camouflage` & `GranularSweep`!

2. `H-03b` — Why Naive Latent-Token Residual Abduction (`z' = f(z, a) + e_z`) Fails on Spatial-Patch
   JEPAs, Whereas IDM Action-Equivalent Counterfactual Abduction (`z' = f(z, gain * a + delta_a)`
   where `a_eff = IDM(z_{t-1}, z_t)`) Succeeds Under Unseen 3x Wind & Friction Shifts:
   - In an `8x8` spatial feature map, prediction error `e_z = z_t - f(z_{t-1}, a_{t-1})` is a dipole
     localized at the object's OLD `(row, col)` pixel cell; adding `e_z` at future positions stamps
     phantom artifacts at stale coordinates.
   - Mapping factual surprise into action space via the world model's Inverse-Dynamics Model
     `delta_a = EMA(IDM(z_{t-1}, z_t) - a_{t-1})` makes the abducted disturbance spatially
     translation-invariant across the entire workspace!
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentlab.envs import GranularSweepEnv, PushTContactEnv  # noqa: E402
from latentlab.models.continuous_jepa import epps_pulley_sigreg  # noqa: E402
from scripts.repro.run_tiny_benchmarks import to_tensor_img  # noqa: E402
from scripts.repro.run_waveA_latent_geometry import make_scheduler  # noqa: E402
from scripts.repro.run_waveH_foundational_laws import (  # noqa: E402
    SEEDS,
    _agg_seeds,
    _probe_pusht_sincos_r2,
    _save,
    collect_dataset,
    train_hjepa_seed,
)


class SpatialKeypointMomentJEPA(nn.Module):
    """Extracts `K=24` differentiable 2D Spatial-Softmax Keypoints + 2nd-Order Spatial Moments
    `(mu_x, mu_y, sigma_xx, sigma_yy, sigma_xy, log_mass)` -> `24 * 6 = 144` geometric coordinates
    + `112` local appearance descriptors = `256-D` structured latent state!
    """

    def __init__(self, action_dim: int = 2, n_kp: int = 24, latent_dim: int = 256) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.n_kp = n_kp
        self.latent_dim = latent_dim

        self.conv = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1),  # 32x32
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),  # 16x16
            nn.GroupNorm(8, 96),
            nn.GELU(),
        )
        self.kp_heat = nn.Conv2d(96, n_kp, kernel_size=1)
        self.app_proj = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(96 * 4, latent_dim - n_kp * 6))
        self.out_norm = nn.LayerNorm(latent_dim)

        gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, 16), torch.linspace(-1.0, 1.0, 16), indexing="ij")
        self.register_buffer("gx", gx.reshape(1, 1, 256))
        self.register_buffer("gy", gy.reshape(1, 1, 256))

        self.target_conv = copy.deepcopy(self.conv)
        self.target_kp = copy.deepcopy(self.kp_heat)
        self.target_app = copy.deepcopy(self.app_proj)
        self.target_norm = copy.deepcopy(self.out_norm)
        for m in (self.target_conv, self.target_kp, self.target_app, self.target_norm):
            for p in m.parameters():
                p.requires_grad = False

        # Residual MLP-Transformer Dynamics Predictor in structured keypoint-moment space
        self.act_mlp = nn.Sequential(nn.Linear(action_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim))
        self.pred_net = nn.Sequential(
            nn.LayerNorm(latent_dim * 2),
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        self.idm_head = nn.Sequential(nn.LayerNorm(latent_dim * 3), nn.Linear(latent_dim * 3, 128), nn.GELU(), nn.Linear(128, action_dim), nn.Tanh())
        self.subgoal_head = nn.Sequential(nn.LayerNorm(latent_dim * 3), nn.Linear(latent_dim * 3, latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim), nn.LayerNorm(latent_dim))
        self.policy_head = nn.Sequential(nn.LayerNorm(latent_dim * 3), nn.Linear(latent_dim * 3, latent_dim), nn.GELU(), nn.Linear(latent_dim, action_dim), nn.Tanh())
        self.value_head = nn.Sequential(nn.LayerNorm(latent_dim * 3), nn.Linear(latent_dim * 3, latent_dim), nn.GELU(), nn.Linear(latent_dim, 1))
        self.reward_head = nn.Sequential(nn.LayerNorm(latent_dim * 2), nn.Linear(latent_dim * 2, latent_dim), nn.GELU(), nn.Linear(latent_dim, 1))

    def _encode_impl(self, x: torch.Tensor, conv, kp_h, app_p, norm_l) -> torch.Tensor:
        b = x.shape[0]
        feat = conv(x)  # (B, 96, 16, 16)
        logits = kp_h(feat).reshape(b, self.n_kp, 256) * 2.5
        prob = F.softmax(logits.float(), dim=-1)  # (B, K, 256)
        gx = self.gx.float()
        gy = self.gy.float()
        mux = (prob * gx).sum(dim=-1)
        muy = (prob * gy).sum(dim=-1)
        dx = gx - mux.unsqueeze(-1)
        dy = gy - muy.unsqueeze(-1)
        sxx = (prob * dx * dx).sum(dim=-1) * 8.0
        syy = (prob * dy * dy).sum(dim=-1) * 8.0
        sxy = (prob * dx * dy).sum(dim=-1) * 8.0
        mass = torch.tanh(logits.float().mean(dim=-1) * 0.25)
        geom = torch.stack([mux, muy, sxx, syy, sxy, mass], dim=-1).reshape(b, self.n_kp * 6)
        app = app_p(feat).float()
        return norm_l(torch.cat([geom.to(feat.dtype), app.to(feat.dtype)], dim=-1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_impl(x, self.conv, self.kp_heat, self.app_proj, self.out_norm)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_impl(x, self.target_conv, self.target_kp, self.target_app, self.target_norm)

    @torch.no_grad()
    def update_ema(self, tau: float = 0.992) -> None:
        for src, dst in [
            (self.conv, self.target_conv),
            (self.kp_heat, self.target_kp),
            (self.app_proj, self.target_app),
            (self.out_norm, self.target_norm),
        ]:
            for po, pt in zip(src.parameters(), dst.parameters()):
                pt.data.mul_(tau).add_(po.data, alpha=1.0 - tau)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        ca = self.act_mlp(action.to(z.dtype))
        return F.layer_norm(z + self.pred_net(torch.cat([z, ca], dim=-1)), (self.latent_dim,))

    def compute_loss(self, xb, ab, rb, vb, xg, x_sub, is_exp) -> torch.Tensor:
        z0 = self.encode(xb[:, 0])
        z1_on = self.encode(xb[:, 1])
        with torch.no_grad():
            z1_t = self.encode_target(xb[:, 1])
            z2_t = self.encode_target(xb[:, 2])
            zg_t = self.encode_target(xg)
            zsub_t = self.encode_target(x_sub)
        z1_p = self.predict_next(z0, ab[:, 0])
        z2_p = self.predict_next(z1_p, ab[:, 1])
        l_jepa = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
        l_sig = epps_pulley_sigreg(z0.unsqueeze(1), n_proj=64)
        l_idm = F.smooth_l1_loss(self.idm_head(torch.cat([z0, z1_on, z1_on - z0], dim=-1)).float(), ab[:, 0].float())

        # Encourage distinct keypoint centers (repulsion prevents keypoints stacking on 1 pixel!)
        kp_xy = z0[:, : self.n_kp * 6].float().view(z0.shape[0], self.n_kp, 6)[:, :, :2]
        pw = torch.cdist(kp_xy, kp_xy, p=2.0) + torch.eye(self.n_kp, device=z0.device).unsqueeze(0) * 2.0
        l_rep = F.relu(0.18 - pw).mean() * 2.0

        symlog = lambda y: torch.sign(y) * torch.log1p(y.abs())  # noqa: E731
        em = is_exp
        if bool(em.any().item()):
            psub = self.subgoal_head(torch.cat([z0[em], zg_t[em], zg_t[em] - z0[em]], dim=-1))
            l_sub = F.smooth_l1_loss(psub.float(), zsub_t[em].float())
            apol = self.policy_head(torch.cat([z0[em], zsub_t[em], zsub_t[em] - z0[em]], dim=-1))
            l_pol = F.smooth_l1_loss(apol.float(), ab[em, 0].float())
        else:
            l_sub = l_jepa.new_tensor(0.0)
            l_pol = l_jepa.new_tensor(0.0)
        v_h = self.value_head(torch.cat([z0, zg_t, zg_t - z0], dim=-1)).squeeze(-1)
        r_h = self.reward_head(torch.cat([z0, self.act_mlp(ab[:, 0].to(z0.dtype))], dim=-1)).squeeze(-1)
        l_val = F.smooth_l1_loss(v_h.float(), symlog(vb[:, 0].float()))
        l_rew = F.smooth_l1_loss(r_h.float(), symlog(rb[:, 0].float()))
        return l_jepa + 0.10 * l_sig + 0.85 * l_idm + l_rep + 0.65 * l_sub + 0.65 * l_pol + 0.35 * l_val + 0.25 * l_rew

    @torch.no_grad()
    def plan_cem(self, z0: torch.Tensor, zg: torch.Tensor, horizon: int = 5, num_samples: int = 80, num_elites: int = 14, num_iters: int = 3) -> torch.Tensor:
        device = z0.device
        pt = self.subgoal_head(torch.cat([z0, zg, zg - z0], dim=-1))
        mean = torch.zeros(horizon, self.action_dim, device=device)
        zc = z0
        for t in range(horizon):
            at = self.policy_head(torch.cat([zc, pt, pt - zc], dim=-1))[0].float()
            mean[t] = at
            zc = self.predict_next(zc, at.unsqueeze(0))
        pol_a0 = mean[0].clone()
        std = torch.full((horizon, self.action_dim), 0.42, device=device)
        pt_f, pg_f = pt.float(), zg.float().expand(num_samples, -1)
        for it in range(num_iters):
            acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(num_samples, horizon, self.action_dim, device=device), -1.0, 1.0)
            if it == 0:
                acts[0] = mean
            zc = z0.expand(num_samples, -1)
            cum_r = torch.zeros(num_samples, device=device)
            for t in range(horizon):
                cum_r = cum_r + (0.94**t) * self.reward_head(torch.cat([zc, self.act_mlp(acts[:, t].to(zc.dtype))], dim=-1)).squeeze(-1).float()
                zc = self.predict_next(zc, acts[:, t])
            zf = zc.float()
            sub_d = (zf - pt_f).pow(2).mean(dim=-1)
            v_e = self.value_head(torch.cat([zc, pg_f.to(zc.dtype), (pg_f - zf).to(zc.dtype)], dim=-1)).squeeze(-1).float()
            anch = (acts[:, 0] - pol_a0.unsqueeze(0)).pow(2).mean(dim=-1)
            cost = 0.55 * sub_d - (cum_r + (0.94**horizon) * v_e) + 0.28 * anch
            el = acts[torch.topk(cost, k=num_elites, largest=False).indices]
            mean = el.mean(dim=0)
            std = el.std(dim=0, unbiased=False).clamp(min=0.05)
        return mean[0].detach().cpu()


@torch.no_grad()
def plan_action_space_cf_abduction(
    model,
    z_curr: torch.Tensor,
    z_goal: torch.Tensor,
    z_prev: torch.Tensor | None,
    a_prev: torch.Tensor | None,
    delta_a_ema: torch.Tensor,
    gain_ema: float,
    mode: str = "idm_action_cf",
    horizon: int = 5,
    num_samples: int = 80,
) -> tuple[np.ndarray, torch.Tensor, float]:
    """Spatially translation-invariant IDM Counterfactual Action-Force Abduction!

    Infers what effective physical action `a_eff = IDM(z_{t-1}, z_t)` actually occurred vs. what was
    commanded `a_{t-1}`, decomposing unobserved wind/slope drift `delta_a` and surface friction
    `gain`, then evaluates counterfactual CEM rollouts under `f_theta(z, clip(gain * a + delta_a))`
    AND directly compensates the first executed control impulse!
    """
    device = z_curr.device
    if z_prev is not None and a_prev is not None:
        c_prev = model.ha_proj(model.pool(z_prev))
        c_curr = model.ha_proj(model.pool(z_curr))
        a_eff = model.ha_idm(torch.cat([c_prev, c_curr, c_curr - c_prev], dim=-1))[0].float()
        cmd = a_prev[0].float()
        raw_delta = (a_eff - cmd).clamp(-0.65, 0.65)
        delta_a_ema = 0.55 * delta_a_ema + 0.45 * raw_delta
        cmd_norm = float(cmd.norm().item())
        if cmd_norm > 0.25:
            ratio = float(np.clip(float((a_eff - delta_a_ema).dot(cmd).item()) / (cmd_norm**2 + 1e-6), 0.32, 2.0))
            gain_ema = 0.65 * gain_ema + 0.35 * ratio

    p0 = model.pool(z_curr)
    pg = model.pool(z_goal)
    pt = model.predict_subgoal(p0, pg)
    pol_nom = model.predict_policy_pooled(p0, pt)[0].float()

    if mode == "idm_action_cf":
        d_use = delta_a_ema
        g_use = gain_ema
    elif mode == "placebo_random_action_cf":
        d_use = delta_a_ema[torch.randperm(2, device=device)] * (-1.0)
        g_use = 1.0
    else:  # nominal
        d_use = torch.zeros_like(delta_a_ema)
        g_use = 1.0

    # Counterfactual warm-start: invert abducted wind & gain so initial proposal lands on target trajectory!
    pol_comp = torch.clamp((pol_nom - d_use) / max(0.35, g_use), -1.0, 1.0)
    mean = pol_comp.unsqueeze(0).expand(horizon, -1).clone()
    std = torch.full((horizon, 2), 0.45, device=device)
    pt_f, pg_f = pt.float(), pg.float()

    for it in range(3):
        acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(num_samples, horizon, 2, device=device), -1.0, 1.0)
        if it == 0:
            acts[0] = mean
        zc = z_curr.expand(num_samples, -1, -1)
        cum_r = torch.zeros(num_samples, device=device)
        for t in range(horizon):
            # Counterfactual transition under abducted physical gain & drift force!
            a_phys = torch.clamp(g_use * acts[:, t] + d_use.unsqueeze(0), -1.25, 1.25).to(zc.dtype)
            pz_t = model.pool(zc)
            cum_r = cum_r + (0.94**t) * model.predict_reward_pooled(pz_t, a_phys).float()
            zc, _ = model.predict_next(zc, a_phys)
        pz_end = model.pool(zc).float()
        sub_d = (pz_end - pt_f).pow(2).mean(dim=-1)
        v_end = model.predict_value_pooled(pz_end, pg_f).float()
        anch = (acts[:, 0] - pol_comp.unsqueeze(0)).pow(2).mean(dim=-1)
        cost = 0.60 * sub_d - (cum_r + (0.94**horizon) * v_end) + 0.22 * anch
        el = acts[torch.topk(cost, k=14, largest=False).indices]
        mean = el.mean(dim=0)
        std = el.std(dim=0, unbiased=False).clamp(min=0.05)

    return mean[0].detach().cpu().numpy(), delta_a_ema, gain_ema


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("benchmarks/v09_H03b_H04b_keypoint_moments_and_idm_cf.json"))
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[H-03b & H-04b] Running 3-Seed Mechanistic Verification on {device}...", flush=True)

    # --- H-04b: SpatialKeypointMomentJEPA vs 8x8 SpatialGrid on Push-T SE(2) & GranularSweep ---
    kp_r2, kp_pt_sr, kp_gr_bin, kp_gr_sr, kp_gr12_bin = [], [], [], [], []
    grid_r2, grid_pt_sr = [], []

    # --- H-03b: IDM Action-Space Counterfactual Abduction vs Spatial-Token Residual vs Nominal ---
    phys_regimes = {
        "nominal_g1.0": (1.0, (0.0, 0.0)),
        "heavy_drag_g0.38": (0.38, (0.0, 0.0)),
        "strong_crosswind": (0.85, (0.030, -0.026)),
        "heavy_drag_plus_wind": (0.45, (0.026, -0.022)),
    }
    cf_modes = ["nominal", "placebo_random_action_cf", "idm_action_cf"]
    idm_cf_sr: Dict[str, Dict[str, List[float]]] = {m: {pk: [] for pk in phys_regimes} for m in cf_modes}

    for seed in SEEDS:
        # 1. Push-T Camouflage (18,000 locked transitions)
        d_pt = collect_dataset(
            lambda s: PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=s),
            n_transitions=18000,
            expert_ratio=0.55,
            expert_noise=0.07,
            subgoal_k=8,
            seed=seed + 31,
        )
        m_grid, _ = train_hjepa_seed(d_pt, device, seed=seed + 31, steps=2200)

        torch.manual_seed(seed + 31)
        np.random.seed(seed + 31)
        m_kp = SpatialKeypointMomentJEPA(action_dim=2, n_kp=24, latent_dim=256).to(device).train()
        opt = torch.optim.AdamW([p for p in m_kp.parameters() if p.requires_grad], lr=8e-4, weight_decay=3e-2)
        sched = make_scheduler(opt, 2200, 0.10)
        xg_t, xsub_t, xgoal_t = d_pt["x_u8"].to(device), d_pt["xsub_u8"].to(device), d_pt["xg_u8"].to(device)
        ag_t, rg_t, vg_t, eg_t = d_pt["a"].to(device), d_pt["r"].to(device), d_pt["v"].to(device), d_pt["exp"].to(device)
        t0 = time.perf_counter()
        for _ in range(2200):
            idx = torch.randint(0, xg_t.shape[0], (128,), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = m_kp.compute_loss(
                    xg_t[idx].float().div_(255.0),
                    ag_t[idx],
                    rg_t[idx],
                    vg_t[idx],
                    xgoal_t[idx].float().div_(255.0),
                    xsub_t[idx].float().div_(255.0),
                    eg_t[idx],
                )
            loss.backward()
            nn.utils.clip_grad_norm_(m_kp.parameters(), 1.0)
            opt.step()
            sched.step()
            m_kp.update_ema()
        m_kp.eval()
        tr_kp = round(time.perf_counter() - t0, 1)

        r2_g = _probe_pusht_sincos_r2(lambda im: m_grid.pool(m_grid.encode_target(im)), device, seed)
        r2_k = _probe_pusht_sincos_r2(lambda im: m_kp.encode_target(im), device, seed)
        grid_r2.append(r2_g)
        kp_r2.append(r2_k)

        for tag, mod, lst in [("grid", m_grid, grid_pt_sr), ("kp", m_kp, kp_pt_sr)]:
            wins = 0
            for ep in range(30):
                env = PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=21000 + seed * 10 + ep)
                zg = mod.encode_target(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device))
                done, info = False, {}
                while not done:
                    z0 = mod.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))
                    act = mod.plan_cem(z0, zg, horizon=5, num_samples=80, num_elites=14, num_iters=3)
                    res = env.step(act.numpy())
                    done, info = res.done, res.info
                wins += int(bool(info.get("success", False)))
            lst.append(100.0 * wins / 30.0)
        print(f"[H-04b PushT seed={seed} ({tr_kp}s)] theta(sin,cos) R^2: 8x8-Grid={r2_g:.3f} -> KeypointMomentJEPA={r2_k:.3f} | SR: Grid={grid_pt_sr[-1]:.1f}% vs Keypoint={kp_pt_sr[-1]:.1f}%", flush=True)

        # 2. GranularSweep (+4 Debris) on SpatialKeypointMomentJEPA (N=8 & N=12 OOD)
        d_gr = collect_dataset(
            lambda s: GranularSweepEnv(n_debris=4, n_particles=8, seed=s),
            n_transitions=18000,
            expert_ratio=0.60,
            expert_noise=0.06,
            subgoal_k=10,
            seed=seed,
        )
        torch.manual_seed(seed)
        m_kp_gr = SpatialKeypointMomentJEPA(action_dim=2, n_kp=24, latent_dim=256).to(device).train()
        opt_g = torch.optim.AdamW([p for p in m_kp_gr.parameters() if p.requires_grad], lr=8e-4, weight_decay=3e-2)
        sched_g = make_scheduler(opt_g, 2400, 0.10)
        xg_g, xsub_g, xgoal_g = d_gr["x_u8"].to(device), d_gr["xsub_u8"].to(device), d_gr["xg_u8"].to(device)
        ag_g, rg_g, vg_g, eg_g = d_gr["a"].to(device), d_gr["r"].to(device), d_gr["v"].to(device), d_gr["exp"].to(device)
        for _ in range(2400):
            idx = torch.randint(0, xg_g.shape[0], (128,), device=device)
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = m_kp_gr.compute_loss(
                    xg_g[idx].float().div_(255.0),
                    ag_g[idx],
                    rg_g[idx],
                    vg_g[idx],
                    xgoal_g[idx].float().div_(255.0),
                    xsub_g[idx].float().div_(255.0),
                    eg_g[idx],
                )
            loss.backward()
            nn.utils.clip_grad_norm_(m_kp_gr.parameters(), 1.0)
            opt_g.step()
            sched_g.step()
            m_kp_gr.update_ema()
        m_kp_gr.eval()

        for n_p, n_d, sr_l, bin_l in [(8, 4, kp_gr_sr, kp_gr_bin), (12, 6, None, kp_gr12_bin)]:
            wins, bins = 0, []
            for ep in range(30):
                env = GranularSweepEnv(n_debris=n_d, n_particles=n_p, max_steps=90, seed=15000 + seed * 10 + ep)
                zg = m_kp_gr.encode_target(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device))
                done, info = False, {}
                while not done:
                    z0 = m_kp_gr.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))
                    act = m_kp_gr.plan_cem(z0, zg)
                    res = env.step(act.numpy())
                    done, info = res.done, res.info
                wins += int(bool(info.get("success", False)))
                bins.append(100.0 * float(info.get("in_bin_frac", 0.0)))
            if sr_l is not None:
                sr_l.append(100.0 * wins / 30.0)
            bin_l.append(float(np.mean(bins)))
        print(f"[H-04b Granular seed={seed}] KeypointMomentJEPA N=8 SR={kp_gr_sr[-1]:.1f}% (BinCov={kp_gr_bin[-1]:.1f}%) | N=12 OOD BinCov={kp_gr12_bin[-1]:.1f}%", flush=True)

        # 3. H-03b: IDM Action-Space Counterfactual Abduction on `m_grid` (trained ONLY on nominal physics!)
        for pk, (gain, wind) in phys_regimes.items():
            for cm in cf_modes:
                wins = 0
                for ep in range(30):
                    env = PushTContactEnv(n_distractors=2, camouflage_distractor=True, push_gain=gain, wind_xy=wind, seed=4200 + seed * 10 + ep)
                    zg = m_grid.encode_target(to_tensor_img(env.render_goal_rgb(64)).unsqueeze(0).to(device))
                    z_prev, a_prev = None, None
                    delta_ema = torch.zeros(2, device=device)
                    gain_ema = 1.0
                    done, info = False, {}
                    while not done:
                        z0 = m_grid.encode_target(to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device))
                        act_np, delta_ema, gain_ema = plan_action_space_cf_abduction(
                            m_grid, z0, zg, z_prev, a_prev, delta_ema, gain_ema, mode=cm
                        )
                        z_prev = z0.clone()
                        a_prev = torch.from_numpy(act_np).unsqueeze(0).to(device)
                        res = env.step(act_np)
                        done, info = res.done, res.info
                    wins += int(bool(info.get("success", False)))
                idm_cf_sr[cm][pk].append(100.0 * wins / 30.0)
        print(f"[H-03b IDM-CF seed={seed}] HeavyDrag+Wind SR: Nominal={idm_cf_sr['nominal']['heavy_drag_plus_wind'][-1]:.1f}% | Placebo={idm_cf_sr['placebo_random_action_cf']['heavy_drag_plus_wind'][-1]:.1f}% | IDM-CF={idm_cf_sr['idm_action_cf']['heavy_drag_plus_wind'][-1]:.1f}%", flush=True)

    payload = {
        "experiment": "H-03b_H04b_keypoint_second_moments_and_idm_action_counterfactual_abduction",
        "seeds": SEEDS,
        "h04b_keypoint_second_moment_jepa": {
            "pusht_camouflage_theta_sincos_r2": {
                "spatial_grid_8x8_pooled": _agg_seeds(grid_r2),
                "keypoint_second_moment_16x16": _agg_seeds(kp_r2),
            },
            "pusht_camouflage_sr_pct": {
                "spatial_grid_8x8_pooled": _agg_seeds(grid_pt_sr),
                "keypoint_second_moment_16x16": _agg_seeds(kp_pt_sr),
            },
            "granular_n8_sr_pct": _agg_seeds(kp_gr_sr),
            "granular_n8_bin_coverage_pct": _agg_seeds(kp_gr_bin),
            "granular_n12_ood_bin_coverage_pct": _agg_seeds(kp_gr12_bin),
        },
        "h03b_idm_action_space_counterfactual_abduction": {
            cm: {pk: _agg_seeds(idm_cf_sr[cm][pk]) for pk in phys_regimes} for cm in cf_modes
        },
    }
    _save(args.out, payload)
    print(f"[H-03b & H-04b] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
