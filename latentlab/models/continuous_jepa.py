"""Continuous-Action & Multi-Domain Generalist JEPA (`ContinuousActionJEPA`).

Designed for v0.5 Real-Scenario Probes (Push-T, Stateful GUI CUA, Driving+Occluder, Two-Room)
and Data-Mix Science:
  - Exact Cramer-Wold Epps-Pulley SIGReg + Per-Domain SIGReg (prevents high-entropy domains
    from hijacking static-UI / fine-contact covariance in multi-domain mixes)
  - Control-Aware Action-Subspace Bottleneck `P_ctrl(z)` (projects out uncontrollable moving
    distractors for zero-shot CEM planning without privileged clean views)
  - Optional GRU temporal context aggregator (`W_p` frames) for occluded 3D/Driving POMDPs
  - Batched GPU Cross-Entropy Method (`plan_cem`): supports pure zero-shot L2 (`DINO-WM` style),
    `cali_subspace` L2, `value_guided` L2, and `policy_anchored` CEM.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.micro_jepa import AdaLNSpatialBlock, ConvSpatialEncoder


def epps_pulley_sigreg(z: torch.Tensor, n_proj: int = 96) -> torch.Tensor:
    """Exact Cramer-Wold 1D-projection Gaussian characteristic-function loss (LeJEPA / LeWM)."""
    zf = z.float().reshape(-1, z.shape[-1])
    if zf.shape[0] < 4:
        return zf.new_tensor(0.0)
    zc = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    l_std = (std - 1.0).pow(2).mean()

    u = F.normalize(torch.randn(zf.shape[-1], n_proj, device=zf.device, dtype=torch.float32), dim=0)
    proj = (zc / std.clamp(min=1e-3)) @ u  # (N, M)
    t_pts = torch.tensor([0.5, 1.0, 1.5, 2.0], device=zf.device, dtype=torch.float32).view(1, 1, -1)
    pt = proj.unsqueeze(-1) * t_pts
    re_emp = torch.cos(pt).mean(dim=0)
    im_emp = torch.sin(pt).mean(dim=0)
    target_cf = torch.exp(-0.5 * t_pts.squeeze(0).pow(2))
    l_cf = ((re_emp - target_cf).pow(2) + im_emp.pow(2)).mean()
    return l_std + 2.5 * l_cf


def domain_conditional_sigreg(z: torch.Tensor, domain_ids: Optional[torch.Tensor], n_proj: int = 96) -> torch.Tensor:
    """Computes SIGReg separately per domain inside a heterogeneous multi-domain batch."""
    if domain_ids is None:
        return epps_pulley_sigreg(z, n_proj=n_proj)
    uniq = torch.unique(domain_ids)
    losses = []
    for d in uniq:
        m = domain_ids == d
        if int(m.sum().item()) >= 4:
            losses.append(epps_pulley_sigreg(z[m], n_proj=n_proj))
    if not losses:
        return epps_pulley_sigreg(z, n_proj=n_proj)
    return torch.stack(losses).mean()


@dataclass
class ContinuousJEPAConfig:
    action_dim: int = 2
    latent_dim: int = 256
    ctrl_dim: int = 48
    n_layers: int = 4
    n_heads: int = 8
    ema_decay: float = 0.992
    num_domains: int = 1
    temporal_gru: bool = False


class ContinuousActionJEPA(nn.Module):
    """Unified continuous-action JEPA world model with CEM-L2, CALI-subspace & Domain-SIGReg."""

    def __init__(self, cfg: ContinuousJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.latent_dim

        self.encoder = ConvSpatialEncoder(latent_dim=d)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.domain_emb = nn.Embedding(max(1, cfg.num_domains), d) if cfg.num_domains > 1 else None
        self.domain_norms = (
            nn.ModuleList([nn.LayerNorm(d) for _ in range(cfg.num_domains)]) if cfg.num_domains > 1 else None
        )

        self.action_mlp = nn.Sequential(
            nn.Linear(cfg.action_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.pred_pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.blocks = nn.ModuleList([AdaLNSpatialBlock(d, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.pred_norm = nn.LayerNorm(d)
        self.pred_out = nn.Linear(d, d)
        nn.init.normal_(self.pred_out.weight, std=0.01)
        nn.init.zeros_(self.pred_out.bias)

        # Spatial-preserving 8x8 -> 4x4 readout pool
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(d, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 16, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # Optional temporal GRU cell on pooled latent + previous continuous action (for occlusion POMDPs)
        self.gru = nn.GRUCell(d + cfg.action_dim, d) if cfg.temporal_gru else None
        self.gru_to_tokens = nn.Linear(d, d) if cfg.temporal_gru else None

        # Control-Aware Action-Subspace Bottleneck P_ctrl(z) -> R^{ctrl_dim}
        # Only controllable features needed to infer inverse actions pass through this bottleneck!
        self.ctrl_proj = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, cfg.ctrl_dim),
            nn.LayerNorm(cfg.ctrl_dim),
        )
        self.ctrl_idm_1 = nn.Sequential(
            nn.Linear(cfg.ctrl_dim * 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, cfg.action_dim),
            nn.Tanh(),
        )
        self.ctrl_idm_2 = nn.Sequential(
            nn.Linear(cfg.ctrl_dim * 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, cfg.action_dim),
            nn.Tanh(),
        )

        # Full-latent decoupled GT-IDM (for pseudo-labeling action-free passive videos!)
        self.idm_head = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, cfg.action_dim),
            nn.Tanh(),
        )

        # Goal-conditioned continuous Policy (B, 2*d -> action_dim) & Value/Reward heads
        self.policy_head = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, cfg.action_dim),
            nn.Tanh(),
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        self.reward_head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    @torch.no_grad()
    def update_ema(self) -> None:
        tau = self.cfg.ema_decay
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def _apply_domain_norm(self, z: torch.Tensor, domain_ids: Optional[torch.Tensor]) -> torch.Tensor:
        if self.domain_norms is None or domain_ids is None:
            return z
        out = torch.empty_like(z)
        for d_i in range(self.cfg.num_domains):
            m = domain_ids == d_i
            if m.any():
                out[m] = self.domain_norms[d_i](z[m])
        return out

    def encode(self, x: torch.Tensor, domain_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.encoder(x)
        return self._apply_domain_norm(z, domain_ids)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor, domain_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.target_encoder(x)
        return self._apply_domain_norm(z, domain_ids)

    def encode_sequence(
        self,
        x_seq: torch.Tensor,
        prev_actions: Optional[torch.Tensor] = None,
        use_target: bool = False,
        domain_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode (B, W, 3, 64, 64) frame history into spatial tokens (B, 64, D)."""
        b, w, c, h, wid = x_seq.shape
        enc_fn = self.encode_target if use_target else self.encode
        if not self.cfg.temporal_gru or w == 1:
            return enc_fn(x_seq[:, -1], domain_ids=domain_ids)

        assert self.gru is not None and self.gru_to_tokens is not None
        z_all = enc_fn(x_seq.reshape(b * w, c, h, wid), domain_ids=None if domain_ids is None else domain_ids.repeat_interleave(w))
        z_all = z_all.view(b, w, 64, self.cfg.latent_dim)
        p_all = self.pool(z_all.reshape(b * w, 64, self.cfg.latent_dim)).view(b, w, self.cfg.latent_dim)

        hid = torch.zeros(b, self.cfg.latent_dim, device=x_seq.device, dtype=p_all.dtype)
        for t in range(w):
            if t == 0 or prev_actions is None:
                a_prev = torch.zeros(b, self.cfg.action_dim, device=x_seq.device, dtype=p_all.dtype)
            else:
                a_prev = prev_actions[:, t - 1].to(p_all.dtype)
            hid = self.gru(torch.cat([p_all[:, t], a_prev], dim=-1), hid)
        ctx_shift = self.gru_to_tokens(hid).unsqueeze(1)
        return F.layer_norm(z_all[:, -1] + ctx_shift, (self.cfg.latent_dim,))

    def pool(self, z: torch.Tensor) -> torch.Tensor:
        b, _, d = z.shape
        return self.spatial_proj(z.transpose(1, 2).reshape(b, d, 8, 8))

    def project_controllable(self, z: torch.Tensor) -> torch.Tensor:
        return self.ctrl_proj(self.pool(z))

    def predict_next(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        domain_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cond = self.action_mlp(action.to(z.dtype))
        if self.domain_emb is not None and domain_ids is not None:
            cond = cond + self.domain_emb(domain_ids)
        h = z + self.pred_pos
        for blk in self.blocks:
            h = blk(h, cond)
        delta = self.pred_out(self.pred_norm(h))
        return F.layer_norm(z + delta, (z.shape[-1],))

    def predict_idm(self, z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
        p0, p1 = self.pool(z0), self.pool(z1)
        return self.idm_head(torch.cat([p0, p1, p1 - p0], dim=-1))

    def predict_policy(self, z: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        pz = self.pool(z)
        pg = self.pool(z_goal.expand(z.shape[0], -1, -1) if z_goal.shape[0] == 1 and z.shape[0] > 1 else z_goal)
        return self.policy_head(torch.cat([pz, pg, pg - pz], dim=-1))

    def predict_value(self, z: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        pz = self.pool(z)
        pg = self.pool(z_goal.expand(z.shape[0], -1, -1) if z_goal.shape[0] == 1 and z.shape[0] > 1 else z_goal)
        return self.value_head(torch.cat([pz, pg, pg - pz], dim=-1)).squeeze(-1)

    def predict_reward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.pool(z), self.action_mlp(action.to(z.dtype))], dim=-1)
        return self.reward_head(h).squeeze(-1)

    def compute_loss(
        self,
        xb: torch.Tensor,
        ab: torch.Tensor,
        rb: torch.Tensor,
        vb: torch.Tensor,
        xg: torch.Tensor,
        is_expert: Optional[torch.Tensor] = None,
        has_action: Optional[torch.Tensor] = None,
        domain_ids: Optional[torch.Tensor] = None,
        use_domain_sigreg: bool = False,
        cali_weight: float = 0.0,
        task_grounded: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Joint loss over 3-frame windows xb:(B,3,3,64,64), ab:(B,2,A), xg:(B,3,64,64)."""
        z0 = self.encode(xb[:, 0], domain_ids=domain_ids)
        z1_on = self.encode(xb[:, 1], domain_ids=domain_ids)
        with torch.no_grad():
            z1_t = self.encode_target(xb[:, 1], domain_ids=domain_ids)
            z2_t = self.encode_target(xb[:, 2], domain_ids=domain_ids)
            zg_t = self.encode_target(xg, domain_ids=domain_ids)

        # Semi-supervised support: if some clips lack action labels, infer pseudo-actions via IDM!
        if has_action is not None and (not bool(has_action.all().item())):
            with torch.no_grad():
                a0_pseudo = self.predict_idm(z0.detach(), z1_t)
                a1_pseudo = self.predict_idm(z1_t, z2_t)
            m0 = has_action.view(-1, 1)
            a0_eff = torch.where(m0, ab[:, 0], a0_pseudo.to(ab.dtype))
            a1_eff = torch.where(m0, ab[:, 1], a1_pseudo.to(ab.dtype))
        else:
            a0_eff, a1_eff = ab[:, 0], ab[:, 1]
            has_action = torch.ones(xb.shape[0], dtype=torch.bool, device=xb.device)

        z1_p = self.predict_next(z0, a0_eff, domain_ids=domain_ids)
        z2_p = self.predict_next(z1_p, a1_eff, domain_ids=domain_ids)

        l_jepa = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
        l_sig = (
            domain_conditional_sigreg(z0, domain_ids=domain_ids)
            if use_domain_sigreg
            else epps_pulley_sigreg(z0)
        )

        # Counterfactual action sensitivity margin
        noise_a = torch.clamp(a0_eff + torch.empty_like(a0_eff).uniform_(-0.9, 0.9), -1.0, 1.0)
        z1_cf = self.predict_next(z0, noise_a, domain_ids=domain_ids)
        a_dist = (a0_eff.float() - noise_a.float()).norm(dim=-1).clamp(max=1.0)
        sep = (z1_cf.float() - z1_p.float()).abs().mean(dim=(1, 2))
        l_cf = F.relu(0.08 * a_dist - sep).mean()

        # Decoupled GT-IDM & Task heads
        z0_h = z0 if task_grounded else z0.detach()
        z1_h = z1_on if task_grounded else z1_t.detach()
        z2_h = z2_t.detach()

        if bool(has_action.any().item()):
            idm_pred = self.predict_idm(z0_h[has_action], z1_h[has_action])
            l_idm = F.smooth_l1_loss(idm_pred.float(), ab[has_action, 0].float())
        else:
            l_idm = l_jepa.new_tensor(0.0)

        # CALI Control-Subspace Bottleneck: learns low-dim projection strictly predictive of actions
        # and consistent under controllable dynamics, filtering exogenous moving distractors!
        l_cali = l_jepa.new_tensor(0.0)
        if cali_weight > 0.0 and bool(has_action.any().item()):
            c0 = self.project_controllable(z0)
            c1 = self.project_controllable(z1_on)
            c2 = self.project_controllable(z2_h)
            c1_p = self.project_controllable(z1_p)
            ha = has_action
            a1_hat = self.ctrl_idm_1(torch.cat([c0[ha], c1[ha], c1[ha] - c0[ha]], dim=-1))
            a2_hat = self.ctrl_idm_2(torch.cat([c0[ha], c2[ha], c2[ha] - c0[ha]], dim=-1))
            l_ctrl_idm = F.smooth_l1_loss(a1_hat.float(), ab[ha, 0].float()) + 0.5 * F.smooth_l1_loss(
                a2_hat.float(), (0.5 * (ab[ha, 0] + ab[ha, 1])).float()
            )
            l_ctrl_dyn = F.smooth_l1_loss(c1_p.float(), c1.detach().float())
            l_ctrl_reg = 0.05 * epps_pulley_sigreg(c0, n_proj=32)
            l_cali = l_ctrl_idm + 0.8 * l_ctrl_dyn + l_ctrl_reg

        # Policy (trained ONLY on expert-flagged labeled steps) & Value / Reward
        exp_mask = (is_expert & has_action) if is_expert is not None else has_action
        if bool(exp_mask.any().item()):
            pol_p = self.predict_policy(z0_h[exp_mask], zg_t[exp_mask])
            l_pol = F.smooth_l1_loss(pol_p.float(), ab[exp_mask, 0].float())
        else:
            l_pol = l_jepa.new_tensor(0.0)

        symlog = lambda y: torch.sign(y) * torch.log1p(y.abs())  # noqa: E731
        l_val = F.smooth_l1_loss(self.predict_value(z0_h, zg_t).float(), symlog(vb[:, 0].float()))
        l_rew = F.smooth_l1_loss(self.predict_reward(z0_h, a0_eff).float(), symlog(rb[:, 0].float()))

        tot = (
            l_jepa
            + 0.10 * l_sig
            + 0.25 * l_cf
            + 0.60 * l_idm
            + cali_weight * l_cali
            + 0.60 * l_pol
            + 0.35 * l_val
            + 0.25 * l_rew
        )
        return tot, {
            "jepa": float(l_jepa.item()),
            "sig": float(l_sig.item()),
            "idm": float(l_idm.item()),
            "cali": float(l_cali.item()),
            "pol": float(l_pol.item()),
        }

    @torch.no_grad()
    def plan_cem(
        self,
        z0: torch.Tensor,
        z_goal: torch.Tensor,
        horizon: int = 5,
        num_samples: int = 96,
        num_elites: int = 16,
        num_iters: int = 3,
        mode: str = "pure_l2",
        anchor_weight: float = 0.35,
        domain_id: Optional[int] = None,
        z_avoid: Optional[torch.Tensor] = None,
        avoid_weight: float = 0.0,
    ) -> torch.Tensor:
        """Batched GPU CEM planner returning first action (action_dim,) in [-1, 1].

        Modes:
          - 'pure_l2':         Zero-shot ||z_H - z_goal||_2 (DINO-WM / LeWM paradigm)
          - 'cali_subspace':   Zero-shot ||P_ctrl(z_H) - P_ctrl(z_goal)||_2 (filters distractors!)
          - 'value_l2':        0.45 * ||z_H - z_goal||_2 - 0.65 * V(z_H, z_goal) (breaks wall traps!)
          - 'policy_anchored': Policy-warmstarted CEM + reward/value + BC prior anchoring!
        """
        device = z0.device
        a_dim = self.cfg.action_dim
        dom_t = (
            torch.full((num_samples,), domain_id, dtype=torch.long, device=device)
            if (domain_id is not None and self.cfg.num_domains > 1)
            else None
        )

        mean = torch.zeros(horizon, a_dim, device=device, dtype=torch.float32)
        if mode == "policy_anchored":
            # Roll out greedy policy warmstart trajectory
            zc = z0
            d1 = dom_t[:1] if dom_t is not None else None
            for t in range(horizon):
                at = self.predict_policy(zc, z_goal)[0].float()
                mean[t] = at
                zc = self.predict_next(zc, at.unsqueeze(0), domain_ids=d1)
            pol_a0 = mean[0].clone()
            std = torch.full((horizon, a_dim), 0.38, device=device, dtype=torch.float32)
        else:
            pol_a0 = None
            std = torch.full((horizon, a_dim), 0.65, device=device, dtype=torch.float32)

        zg_flat = z_goal.float().flatten(1)
        cg_target = self.project_controllable(z_goal).float() if mode == "cali_subspace" else None

        for it in range(num_iters):
            eps = torch.randn(num_samples, horizon, a_dim, device=device, dtype=torch.float32)
            acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, -1.0, 1.0)
            if it == 0 and pol_a0 is not None:
                acts[0] = mean  # Always include exact policy rollout in candidate pool

            zc = z0.expand(num_samples, -1, -1)
            cum_r = torch.zeros(num_samples, device=device, dtype=torch.float32)
            haz_pen = torch.zeros(num_samples, device=device, dtype=torch.float32)
            za_flat = z_avoid.float().flatten(1) if (z_avoid is not None and avoid_weight > 0.0) else None
            for t in range(horizon):
                if mode == "policy_anchored":
                    cum_r = cum_r + (0.94**t) * self.predict_reward(zc, acts[:, t]).float()
                zc = self.predict_next(zc, acts[:, t], domain_ids=dom_t)
                if za_flat is not None:
                    d_av = (zc.float().flatten(1) - za_flat).pow(2).mean(dim=-1)
                    haz_pen = haz_pen + avoid_weight * torch.exp(-d_av / 0.35)

            if mode == "pure_l2":
                cost = (zc.float().flatten(1) - zg_flat).pow(2).mean(dim=-1)
            elif mode == "cali_subspace":
                assert cg_target is not None
                cz = self.project_controllable(zc).float()
                cost = (cz - cg_target).pow(2).mean(dim=-1)
            elif mode == "value_l2":
                l2_c = (zc.float().flatten(1) - zg_flat).pow(2).mean(dim=-1)
                v_end = self.predict_value(zc, z_goal).float()
                cost = 0.45 * l2_c - 0.65 * v_end
            elif mode == "policy_anchored":
                assert pol_a0 is not None
                l2_c = (zc.float().flatten(1) - zg_flat).pow(2).mean(dim=-1)
                v_end = self.predict_value(zc, z_goal).float()
                anch = (acts[:, 0] - pol_a0.unsqueeze(0)).pow(2).mean(dim=-1)
                cost = 0.30 * l2_c - (cum_r + (0.94**horizon) * v_end) + anchor_weight * anch
            else:
                raise ValueError(f"Unknown CEM mode: {mode}")

            cost = cost + haz_pen
            elite_idx = torch.topk(cost, k=num_elites, largest=False).indices
            elites = acts[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0, unbiased=False).clamp(min=0.05)

        return mean[0].detach().cpu()
