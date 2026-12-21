"""Few-Step Reflow-Distilled DiT & Qwen3.5-2B + JEV (Joint-Embedding Predictive) Head.

Implements two controlled paradigm-bridging experiments for `LatentLab` (v1.5):
  1. **Few-Step DiT (`FewStepReflowDiT`)**:
     Matches `v14`'s Rectified-Flow Diffusion Policy backbone (`FlowDiffusionPolicy3D` /
     `CompactFlowPolicy`) and compares:
       - `10-Step` Teacher Flow (`NFE = 10`)
       - `Naive 1-Step / 2-Step` Euler truncation on the undistilled flow network
       - `Reflow + Endpoint-Consistency Distilled` Few-Step DiT (`NFE = 1, 2, 4`)
     Evaluated on 3-seed closed-loop `Sim-Simple + Sim-Hard` suites and on full `1.033B`
     `DiT1BDiffusionModel` `512`-world `4x H200` latency scaling.

  2. **`Qwen3.5-2B + JEV Head` (`QwenJEVWorldActionHead` vs `QwenDirectActionMLP`)**:
     Architecture-controlled comparison on top of real `Qwen/Qwen3.5-2B` BF16 hidden states:
       - `QwenDirectActionMLP`: `Qwen3.5-2B` hidden states + spatial stem + direct VLA BC MLP
         (NO JEV world dynamics loss, NO `SIGReg`/`HA-CALI`, NO multi-step latent rollout).
       - `QwenJEVWorldActionHead`: Decoupled Semantic-Conditioned `JEV` World-Action Head:
         keeps the EMA target dynamics manifold `z_t -> z_{t+1}` clean of high-frequency LLM
         hidden-state jitter (preventing latent target pollution during multi-step rollout),
         while conditioning the hierarchical subgoal generator, policy prior, value head, and
         `OpenJev` safety shield on `Qwen3.5-2B`'s multimodal semantic context `e_qwen(h_vlm)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.jepa_ecosystem import (
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    OpenJevConstraintJudge,
)
from latentlab.models.micro_jepa import ConvSpatialEncoder


# ==============================================================================
# 1. FEW-STEP REFLOW & CONSISTENCY-DISTILLED FLOW-DIFFUSION POLICY
# ==============================================================================
class FewStepReflowDiT(nn.Module):
    """Rectified-Flow Action-Chunking Policy (`v14`-matched backbone) + Reflow/Consistency Distillation."""

    def __init__(self, action_dim: int = 4, chunk_h: int = 4, dim: int = 256) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.chunk_h = chunk_h
        flat_a = action_dim * chunk_h

        self.enc = nn.Sequential(
            nn.Conv2d(6, 48, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 96, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(96, 192, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(192, dim),
            nn.LayerNorm(dim),
        )
        self.net = nn.Sequential(
            nn.Linear(dim + flat_a + 1, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, flat_a),
        )

    def encode_cond(self, x_obs: torch.Tensor, x_goal: torch.Tensor) -> torch.Tensor:
        return self.enc(torch.cat([x_obs, x_goal], dim=1))

    def velocity(self, c: torch.Tensor, a_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([c, a_t, t], dim=-1))

    def flow_loss(self, x_obs: torch.Tensor, x_goal: torch.Tensor, a_chunk: torch.Tensor) -> torch.Tensor:
        b = x_obs.shape[0]
        c = self.encode_cond(x_obs, x_goal)
        a1 = a_chunk.reshape(b, -1)
        a0 = torch.randn_like(a1)
        t = torch.rand(b, 1, device=x_obs.device)
        at = (1.0 - t) * a0 + t * a1
        return F.mse_loss(self.velocity(c, at, t), a1 - a0)

    @torch.no_grad()
    def integrate_ode(self, c: torch.Tensor, z0: torch.Tensor, steps: int = 8, solver: str = "euler") -> torch.Tensor:
        b = c.shape[0]
        a = z0.clone()
        dt = 1.0 / float(max(1, steps))
        for k in range(steps):
            t0 = torch.full((b, 1), k * dt, device=c.device)
            v0 = self.velocity(c, a, t0)
            if solver == "heun" and steps >= 2 and k < steps - 1:
                a_mid = a + dt * v0
                t1 = torch.full((b, 1), (k + 1) * dt, device=c.device)
                v1 = self.velocity(c, a_mid, t1)
                a = a + 0.5 * dt * (v0 + v1)
            else:
                a = a + dt * v0
        return torch.clamp(a, -1.0, 1.0)

    def distill_loss_from_teacher(
        self,
        teacher: "FewStepReflowDiT",
        x_obs: torch.Tensor,
        x_goal: torch.Tensor,
        teacher_steps: int = 8,
    ) -> torch.Tensor:
        """2-Rectified Flow (`Reflow`) + 1/2-Step Endpoint Consistency Self-Distillation."""
        b = x_obs.shape[0]
        flat_a = self.action_dim * self.chunk_h
        z0 = torch.randn(b, flat_a, device=x_obs.device)
        with torch.no_grad():
            ct = teacher.encode_cond(x_obs, x_goal)
            a1_hat = teacher.integrate_ode(ct, z0, steps=teacher_steps, solver="euler")

        cs = self.encode_cond(x_obs, x_goal)
        t = torch.rand(b, 1, device=x_obs.device)
        zt = (1.0 - t) * z0 + t * a1_hat
        l_reflow = F.mse_loss(self.velocity(cs, zt, t), a1_hat - z0)

        t_zero = torch.zeros(b, 1, device=x_obs.device)
        t_half = torch.full((b, 1), 0.5, device=x_obs.device)
        v0 = self.velocity(cs, z0, t_zero)
        a_1step = z0 + v0
        z_half = z0 + 0.5 * v0
        a_2step = z_half + 0.5 * self.velocity(cs, z_half, t_half)
        l_end = 0.5 * F.smooth_l1_loss(a_1step, a1_hat) + 0.5 * F.smooth_l1_loss(a_2step, a1_hat)
        return l_reflow + l_end

    @torch.no_grad()
    def act(
        self,
        x_obs: torch.Tensor,
        x_goal: torch.Tensor,
        steps: int = 8,
        deterministic_z0: bool = False,
    ) -> np.ndarray:
        b = x_obs.shape[0]
        flat_a = self.action_dim * self.chunk_h
        z0 = (
            torch.zeros(b, flat_a, device=x_obs.device)
            if deterministic_z0
            else torch.randn(b, flat_a, device=x_obs.device)
        )
        c = self.encode_cond(x_obs, x_goal)
        a = self.integrate_ode(c, z0, steps=steps, solver="euler")
        return a.view(b, self.chunk_h, self.action_dim)[0, 0].cpu().numpy()


# ==============================================================================
# 2. ARCHITECTURE-CONTROLLED QWEN3.5-2B + (DIRECT MLP vs JEV WORLD HEAD)
# ==============================================================================
@dataclass
class QwenJEVConfig:
    vlm_dim: int = 2048
    latent_dim: int = 192
    ha_dim: int = 24
    action_dim: int = 4
    n_layers: int = 2
    n_heads: int = 6
    ema_decay: float = 0.992
    discrete_jump_gate: bool = True


class QwenDirectActionMLP(nn.Module):
    """Ablation: Matched `ConvSpatialEncoder` CoordConv stem + `Qwen3.5-2B` features + BC MLP (NO JEV loss)."""

    def __init__(self, vlm_dim: int = 2048, action_dim: int = 4, hidden_dim: int = 192) -> None:
        super().__init__()
        self.obs_enc = ConvSpatialEncoder(latent_dim=hidden_dim)
        self.goal_enc = ConvSpatialEncoder(latent_dim=hidden_dim)
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.vlm_proj = nn.Sequential(
            nn.LayerNorm(vlm_dim),
            nn.Linear(vlm_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.policy = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, action_dim),
            nn.Tanh(),
        )

    def forward(self, x_obs: torch.Tensor, x_goal: torch.Tensor, h_vlm: torch.Tensor) -> torch.Tensor:
        b = x_obs.shape[0]
        po = self.spatial_proj(self.obs_enc(x_obs).transpose(1, 2).reshape(b, -1, 8, 8))
        pg = self.spatial_proj(self.goal_enc(x_goal).transpose(1, 2).reshape(b, -1, 8, 8))
        hv = self.vlm_proj(h_vlm.float())
        return self.policy(torch.cat([po + 0.35 * hv, pg, pg - po], dim=-1))


class QwenJEVWorldActionHead(nn.Module):
    """Decoupled Semantic-Conditioned `Qwen3.5-2B + JEV` World, Action & Constraint Head.

    Key Mechanistic Principle:
      - Keeps the EMA target dynamics manifold `z_t = core.encode(x_t) -> z_{t+1}` clean and purely
        spatial-physical so the lightweight `JEV` predictor never wastes capacity predicting
        uncontrollable 24-layer VLM hidden-state fluctuations across imagined future steps!
      - Injects `Qwen/Qwen3.5-2B`'s multimodal semantic context `e_qwen = vlm_adapter(h_vlm)` into
        the hierarchical subgoal generator, policy prior, and value estimator (`p_sem = p_t + gate * e_qwen`),
        achieving zero train-test covariate shift during multi-step latent CEM rollout!
    """

    def __init__(self, cfg: QwenJEVConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.latent_dim
        self.core = HazardAwareHJEPA(
            HazardAwareHJEPAConfig(
                action_dim=cfg.action_dim,
                latent_dim=d,
                ha_dim=cfg.ha_dim,
                n_layers=cfg.n_layers,
                n_heads=cfg.n_heads,
                ema_decay=cfg.ema_decay,
                hierarchical_subgoal=True,
                discrete_jump_gate=cfg.discrete_jump_gate,
            )
        )
        self.vlm_adapter = nn.Sequential(
            nn.LayerNorm(cfg.vlm_dim),
            nn.Linear(cfg.vlm_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.vlm_gate = nn.Parameter(torch.tensor(0.35))

    def semantic_context(self, h_vlm: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.vlm_gate) * self.vlm_adapter(h_vlm.float())

    def encode(self, x: torch.Tensor, h_vlm: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.core.encode(x)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor, h_vlm: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.core.encode_target(x)

    def pool(self, z: torch.Tensor) -> torch.Tensor:
        return self.core.pool(z)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        zn, _ = self.core.predict_next(z, a)
        return zn

    @torch.no_grad()
    def update_ema(self) -> None:
        self.core.update_ema()

    def compute_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x_sub: torch.Tensor,
        x_goal: torch.Tensor,
        h0: torch.Tensor,
        h1: torch.Tensor,
        h2: torch.Tensor,
        h_sub: torch.Tensor,
        h_goal: torch.Tensor,
        actions2: torch.Tensor,
        rewards2: torch.Tensor,
        values3: torch.Tensor,
        is_expert: torch.Tensor,
        ha_cali_weight: float = 0.20,
    ) -> torch.Tensor:
        xb = torch.stack([x0, x1, x2], dim=1)
        # Base clean spatial JEV world-model loss (EMA dynamics + SIGReg + HA-CALI + Jump-Gate)
        base_loss, _ = self.core.compute_loss(
            xb,
            actions2,
            rewards2,
            values3,
            x_goal,
            x_subgoal=x_sub,
            is_expert=is_expert,
            ha_cali_weight=ha_cali_weight,
        )
        # Qwen3.5-2B semantic-conditioned Subgoal + Policy + Value alignment
        m = self.core
        z0 = m.encode(x0)
        with torch.no_grad():
            zsub_t = m.encode_target(x_sub).detach()
            zg_t = m.encode_target(x_goal).detach()
        p0 = m.pool(z0).float()
        psub_t = m.pool(zsub_t).float()
        pg = m.pool(zg_t).float()

        e0 = self.semantic_context(h0)
        eg = self.semantic_context(h_goal)
        p0_sem = p0 + e0
        pg_sem = pg + 0.5 * eg

        psub_sem = m.predict_subgoal(p0_sem, pg_sem)
        l_sem_sub = 0.40 * F.mse_loss(psub_sem.float(), psub_t)
        v_sem = m.predict_value_pooled(p0_sem, pg_sem)
        l_sem_val = 0.25 * F.smooth_l1_loss(v_sem.float(), values3[:, 0].float())

        if bool(is_expert.any().item()):
            a_sem = m.predict_policy_pooled(p0_sem[is_expert], psub_t[is_expert])
            l_sem_pol = 1.00 * F.mse_loss(a_sem.float(), actions2[is_expert, 0].float())
        else:
            l_sem_pol = base_loss.new_tensor(0.0)

        return base_loss + l_sem_sub + l_sem_val + l_sem_pol

    @torch.no_grad()
    def plan_jev_cem(
        self,
        z0: torch.Tensor,
        zg: torch.Tensor,
        h_vlm: Optional[torch.Tensor] = None,
        h_goal: Optional[torch.Tensor] = None,
        horizon: int = 4,
        num_samples: int = 48,
        num_elites: int = 8,
        num_iters: int = 2,
        jev_judge: Optional[OpenJevConstraintJudge] = None,
        jev_penalty_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ) -> np.ndarray:
        return self.plan_jev_cem_batch(
            z0=z0,
            zg=zg,
            h_vlm=h_vlm,
            h_goal=h_goal,
            horizon=horizon,
            num_samples=num_samples,
            num_elites=num_elites,
            num_iters=num_iters,
            jev_judge=jev_judge,
            jev_penalty_fn=jev_penalty_fn,
        )[0]

    @torch.no_grad()
    def plan_jev_cem_batch(
        self,
        z0: torch.Tensor,
        zg: torch.Tensor,
        h_vlm: Optional[torch.Tensor] = None,
        h_goal: Optional[torch.Tensor] = None,
        horizon: int = 4,
        num_samples: int = 48,
        num_elites: int = 8,
        num_iters: int = 2,
        jev_judge: Optional[OpenJevConstraintJudge] = None,
        jev_penalty_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ) -> np.ndarray:
        """Vectorized multi-world JEV CEM planner conditioned on `Qwen3.5-2B` semantic context `h_vlm`."""
        m = self.core
        device = z0.device
        w = z0.shape[0]
        if zg.shape[0] == 1 and w > 1:
            zg = zg.expand(w, -1, -1)

        e0 = self.semantic_context(h_vlm) if h_vlm is not None else torch.zeros(w, self.cfg.latent_dim, device=device)
        eg = (
            0.5 * self.semantic_context(h_goal)
            if h_goal is not None
            else torch.zeros(1, self.cfg.latent_dim, device=device)
        )
        if eg.shape[0] == 1 and w > 1:
            eg = eg.expand(w, -1)

        pz0 = m.pool(z0).float() + e0
        pg = m.pool(zg).float() + eg
        pt0 = m.predict_subgoal(pz0, pg).float()

        pol_seq = torch.zeros(w, horizon, self.cfg.action_dim, device=device)
        zr = z0
        for hi in range(horizon):
            pc = m.pool(zr).float() + e0
            ptc = m.predict_subgoal(pc, pg).float() if m.cfg.discrete_jump_gate else pt0
            at = m.predict_policy_pooled(pc, ptc).float()
            pol_seq[:, hi, :] = at
            zr, _ = m.predict_next(zr, at)

        mean = pol_seq.clone()
        a_prior = pol_seq[:, 0, :].clone()
        std = torch.full_like(mean, 0.42 if m.cfg.discrete_jump_gate else 0.28)
        wn = w * num_samples
        e0_flat = e0.unsqueeze(1).expand(w, num_samples, -1).reshape(wn, -1)
        pg_flat = pg.unsqueeze(1).expand(w, num_samples, -1).reshape(wn, -1)
        pt0_flat = pt0.unsqueeze(1).expand(w, num_samples, -1).reshape(wn, -1)
        ap_flat = a_prior.unsqueeze(1).expand(w, num_samples, -1).reshape(wn, -1)

        for _ in range(num_iters):
            eps = torch.randn(w, num_samples, horizon, self.cfg.action_dim, device=device)
            acts = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * eps, -1.0, 1.0)
            acts[:, 0, :, :] = mean

            zf = z0.unsqueeze(1).expand(w, num_samples, -1, -1).reshape(wn, 64, self.cfg.latent_dim)
            af = acts.reshape(wn, horizon, self.cfg.action_dim)
            cr = torch.zeros(wn, device=device)
            pen = torch.zeros(wn, device=device)
            bv = torch.full((wn,), -1e4, device=device)

            for hi in range(horizon):
                pzt = m.pool(zf).float()
                cr = cr + (0.95**hi) * m.predict_reward_pooled(pzt, af[:, hi]).float()
                zf, _ = m.predict_next(zf, af[:, hi])
                pzn_raw = m.pool(zf)
                if jev_judge is not None and jev_penalty_fn is not None:
                    sh = jev_judge.probe(pzn_raw.to(jev_judge.probe[1].weight.dtype)).float()
                    pen = pen + jev_penalty_fn(sh, af[:, hi])
                if m.cfg.discrete_jump_gate:
                    vs = m.predict_value_pooled(pzn_raw.float() + e0_flat, pg_flat).float()
                    bv = torch.maximum(bv, cr + (0.95 ** (hi + 1)) * vs)

            pze = m.pool(zf).float() + e0_flat
            sd_d = (pze - pt0_flat).pow(2).mean(dim=-1)
            anch = (af[:, 0] - ap_flat).pow(2).mean(dim=-1)
            if m.cfg.discrete_jump_gate:
                cost = 0.30 * sd_d - bv + 0.42 * anch + pen
            else:
                ve = m.predict_value_pooled(pze, pg_flat).float()
                cost = 0.40 * sd_d - (cr + (0.95**horizon) * ve) + 0.45 * anch + pen

            cost_w = cost.view(w, num_samples)
            elite_ix = torch.topk(cost_w, k=min(num_elites, num_samples), dim=1, largest=False).indices
            idx_exp = elite_ix.unsqueeze(-1).unsqueeze(-1).expand(w, elite_ix.shape[1], horizon, self.cfg.action_dim)
            elites = torch.gather(acts, 1, idx_exp)
            mean = elites.mean(dim=1)
            std = elites.std(dim=1, unbiased=False).clamp(min=0.04)

        return mean[:, 0, :].cpu().numpy()


__all__ = [
    "FewStepReflowDiT",
    "QwenDirectActionMLP",
    "QwenJEVConfig",
    "QwenJEVWorldActionHead",
    "Dict",
    "Tuple",
    "np",
]
