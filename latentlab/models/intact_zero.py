"""Community Open-Source INTACT-Zero / Platonic-INTACT Integration (`intact_zero.py`).

Unofficial Community Reproduction Attribution:
  - Adapted from `vanwayplus/open_solved_jepa` (MIT License) built on `zju3dv/SADL` and
    `zju3dv/INTACT-JEPA` primitives.
  - Explicitly labeled as the **Community Open-Source Reproduction of INTACT-Zero / Platonic-INTACT**
    (not an official release from the original X announcement).

Core Mechanisms:
  1. `SpatialSoftmax2D` + `SpatialSoftmaxEncoder`: extracts exact 2D expected `(x, y)` keypoint
     coordinates alongside global visual context (optional dual-cam + proprio fusion).
  2. `IntentActionActor`: official 4-slot isomorphic intent-to-action head
     `G([z_t, m_t, z_t * m_t, A(a_{t-1})])` enabling **zero-search ~1 ms direct action chunking**
     without online CEM rollouts.
  3. `CenteredTangentAlignHead` + `tangent_hybrid_loss`: zero-template corpus-centered language
     alignment (`e_c = normalize(e(u)) - e_mean`) mapping `(sg(z_t), e_c) -> m_hat in T_{z_t} M_z`
     strictly to physical state displacements `dz_t = z_{t+tau} - z_t` via
     `Linear CKA + Cosine + Smooth-L1 + Norm + Pairwise Delta`, keeping the visual JEPA manifold
     uncontaminated by static noun dominance.
  4. `CommunityINTACTZero`: supports both `visual_intact` (zero-search visual goal),
     `platonic_intact` (zero-search language tangent), and optional `act_local_cem`
     (local CEM verification + `OpenJevConstraintJudge` safety guard centered around `act_direct`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.anti_collapse_zoo import sadl_supply_demand_loss
from latentlab.models.continuous_jepa import epps_pulley_sigreg


class SpatialSoftmax2D(nn.Module):
    """2D Spatial Softmax extracting expected `(x, y)` keypoint coordinates in `[-1, 1]`."""

    def __init__(self, height: int, width: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.height = height
        self.width = width
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))
        self.log_temp = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        if h != self.height or w != self.width:
            feat = F.interpolate(feat, size=(self.height, self.width), mode="bilinear", align_corners=False)
        temp = self.log_temp.exp().clamp(0.05, 10.0)
        attn = F.softmax(feat.reshape(b, c, self.height * self.width) / temp, dim=-1)
        exp_x = torch.sum(attn * self.pos_x[None, None, :], dim=-1)
        exp_y = torch.sum(attn * self.pos_y[None, None, :], dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class _ResBlock2D(nn.Module):
    """Lightweight residual conv block preserving spatial layout for 64x64 / 128x128 RGB."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.GroupNorm(8, out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class SpatialSoftmaxEncoder(nn.Module):
    """SpatialSoftmax + global context visual encoder (single-cam or dual-cam + optional proprio).

    Mirrors `open_solved_jepa.DualViewSpatialEncoder`'s `16x16` keypoint + global context inductive
    bias while working natively out-of-the-box on both `64x64` and `128x128` RGB without requiring
    external pretrained downloads during unit tests or offline MuJoCo workers.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_keypoints: int = 48,
        proprio_dim: int = 0,
        dual_cam: bool = False,
        kp_hw: int = 16,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.proprio_dim = proprio_dim
        self.dual_cam = dual_cam
        # CoordConv stem (+2 channels for normalized xy grid)
        self.stem = nn.Sequential(
            nn.Conv2d(5, 48, 3, stride=2, padding=1, bias=False),  # 64->32
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.stage1 = _ResBlock2D(48, 96, stride=2)  # 32->16 (keypoint resolution)
        self.stage2 = _ResBlock2D(96, 192, stride=2)  # 16->8 (global context)
        self.kp_reduce = nn.Conv2d(96, num_keypoints, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax2D(kp_hw, kp_hw)

        cam_dim = num_keypoints * 2 + 192
        in_fuse = cam_dim * (2 if dual_cam else 1)
        if proprio_dim > 0:
            self.proprio_mlp = nn.Sequential(
                nn.Linear(proprio_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, 128),
                nn.GELU(),
            )
            in_fuse += 128
        else:
            self.proprio_mlp = None

        self.fuse = nn.Sequential(
            nn.Linear(in_fuse, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )

    def _encode_cam(self, img: torch.Tensor) -> torch.Tensor:
        x = img.float().div(255.0) if img.dtype == torch.uint8 else img.float()
        b, _, h, w = x.shape
        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        f1 = self.stage1(self.stem(torch.cat([x, xx, yy], dim=1)))
        f2 = self.stage2(f1)
        kp = self.spatial_softmax(self.kp_reduce(f1))
        ctx = f2.mean(dim=(-2, -1))
        return torch.cat([kp, ctx], dim=-1)

    def forward(
        self,
        obs: torch.Tensor,
        wrist: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        has_time = obs.ndim == 5
        if has_time:
            b, t = obs.shape[:2]
            obs_f = obs.flatten(0, 1)
            wr_f = wrist.flatten(0, 1) if wrist is not None else None
            pr_f = proprio.flatten(0, 1) if proprio is not None else None
        else:
            b, t = obs.shape[0], 1
            obs_f, wr_f, pr_f = obs, wrist, proprio

        if self.dual_cam and wr_f is not None:
            both = self._encode_cam(torch.cat([obs_f, wr_f], dim=0))
            f_main, f_wr = both.chunk(2, dim=0)
            parts = [f_main, f_wr]
        else:
            f_main = self._encode_cam(obs_f)
            parts = [f_main, f_main] if self.dual_cam else [f_main]

        if self.proprio_mlp is not None:
            if pr_f is None:
                pr_f = obs_f.new_zeros(obs_f.shape[0], self.proprio_dim)
            parts.append(self.proprio_mlp(pr_f.float()))

        h = self.fuse(torch.cat(parts, dim=-1))
        return h.reshape(b, t, -1) if has_time else h


class IntentActionActor(nn.Module):
    """Official 4-slot INTACT zero-search action-chunk actor: `[z_t, m_t, z_t * m_t, A(a_{t-1})]`."""

    def __init__(
        self,
        embed_dim: int = 256,
        action_emb_dim: int = 256,
        action_dim: int = 16,
        hidden_dim: int = 512,
        depth: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        in_dim = embed_dim * 3 + action_emb_dim
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            for _ in range(depth)
        ])
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def _features(self, z_t: torch.Tensor, intent: torch.Tensor, prev_act_emb: torch.Tensor) -> torch.Tensor:
        four_slot = torch.cat([z_t, intent, z_t * intent, prev_act_emb], dim=-1)
        h = self.in_proj(four_slot)
        for blk in self.blocks:
            h = F.gelu(h + blk(h))
        return h

    def forward(
        self,
        z_t: torch.Tensor,
        intent: torch.Tensor,
        prev_act_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._features(z_t.float(), intent.float(), prev_act_emb.float())
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(-5.0, 2.0)
        return mean, log_std

    def action_mean(
        self,
        z_t: torch.Tensor,
        intent: torch.Tensor,
        prev_act_emb: torch.Tensor,
    ) -> torch.Tensor:
        return self.mean_head(self._features(z_t.float(), intent.float(), prev_act_emb.float()))


class CenteredTangentAlignHead(nn.Module):
    """Zero-template corpus-centered bilinear tangent alignment (`open_solved_jepa`).

    Maps `(sg(z_t), e_c)` where `e_c = normalize(e(u)) - e_mean` to a physical tangent vector:
        m_hat(z_t, u) = W_lin(e_c) + J_psi(sg(z_t)) @ P_sem(e_c)
    strictly linear in `e_c` for any fixed visual state `z_t`.
    """

    def __init__(
        self,
        text_dim: int = 768,
        latent_dim: int = 256,
        fiber_rank: int = 16,
        text_mean: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.latent_dim = latent_dim
        self.fiber_rank = fiber_rank
        if text_mean is None:
            text_mean = torch.zeros(text_dim)
        self.register_buffer("e_mean", text_mean.float().reshape(text_dim))
        self.text_linear = nn.Linear(text_dim, latent_dim, bias=False)
        self.sem_proj = nn.Linear(text_dim, fiber_rank, bias=False)
        self.state_frame = nn.Sequential(
            nn.Linear(latent_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, latent_dim * fiber_rank),
        )

    def set_text_mean(self, text_mean: torch.Tensor) -> None:
        self.e_mean.copy_(text_mean.float().reshape(self.text_dim))

    def center_text(self, e_text: torch.Tensor) -> torch.Tensor:
        return F.normalize(e_text.float(), dim=-1) - self.e_mean.unsqueeze(0)

    def forward(
        self,
        z_t: torch.Tensor,
        e_text: torch.Tensor,
        detach_state: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_in = z_t.detach().float() if detach_state else z_t.float()
        e_c = self.center_text(e_text)
        m_lin = self.text_linear(e_c)
        v_sem = self.sem_proj(e_c)
        jac = self.state_frame(z_in).view(-1, self.latent_dim, self.fiber_rank)
        m_state = torch.bmm(jac, v_sem.unsqueeze(-1)).squeeze(-1)
        return m_lin + m_state, v_sem


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Centered linear CKA similarity in `[0, 1]` between `[B, D1]` and `[B, D2]`."""
    xf = x.float()
    yf = y.float()
    xf = xf - xf.mean(dim=0, keepdim=True)
    yf = yf - yf.mean(dim=0, keepdim=True)
    xty = xf.T @ yf
    xtx = xf.T @ xf
    yty = yf.T @ yf
    hsic_xy = (xty * xty).sum()
    norm_x = torch.sqrt((xtx * xtx).sum().clamp_min(eps))
    norm_y = torch.sqrt((yty * yty).sum().clamp_min(eps))
    return (hsic_xy / (norm_x * norm_y + eps)).clamp(0.0, 1.0)


def tangent_hybrid_loss(
    pred_m: torch.Tensor,
    target_dz: torch.Tensor,
    sem_fiber: Optional[torch.Tensor] = None,
    w_cos: float = 1.0,
    w_l1: float = 1.0,
    w_norm: float = 0.5,
    w_cka: float = 0.5,
    w_pair: float = 0.5,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Platonic-INTACT `siglip_cka_delta_hybrid` tangent-space loss (`open_solved_jepa`)."""
    pm = pred_m.float()
    dz = target_dz.float()
    dz_norm = dz.norm(dim=-1)
    pm_norm = pm.norm(dim=-1)
    valid = dz_norm > 1e-4

    if valid.any():
        cos_sim = F.cosine_similarity(pm[valid], dz[valid], dim=-1, eps=eps)
        loss_cos = (1.0 - cos_sim).mean()
        mean_cos = cos_sim.mean().detach()
    else:
        loss_cos = pm.sum() * 0.0
        mean_cos = torch.zeros((), device=pm.device)

    loss_l1 = F.smooth_l1_loss(pm, dz, beta=0.05)
    loss_norm = F.smooth_l1_loss(pm_norm, dz_norm, beta=0.05)

    cka_m = linear_cka(pm, dz, eps=eps)
    loss_cka = 1.0 - cka_m
    if sem_fiber is not None:
        cka_sem = linear_cka(sem_fiber.float(), dz, eps=eps)
        loss_cka = 0.5 * loss_cka + 0.5 * (1.0 - cka_sem)
    else:
        cka_sem = cka_m

    pm_diff = pm - torch.roll(pm, shifts=1, dims=0)
    dz_diff = dz - torch.roll(dz, shifts=1, dims=0)
    diff_valid = dz_diff.norm(dim=-1) > 1e-4
    if diff_valid.any():
        loss_pair = (
            1.0 - F.cosine_similarity(pm_diff[diff_valid], dz_diff[diff_valid], dim=-1, eps=eps)
        ).mean()
    else:
        loss_pair = pm.sum() * 0.0

    total = w_cos * loss_cos + w_l1 * loss_l1 + w_norm * loss_norm + w_cka * loss_cka + w_pair * loss_pair
    return {
        "loss": total,
        "cos": mean_cos,
        "cka": cka_m.detach(),
        "cka_sem": cka_sem.detach(),
    }


class ARLatentPredictor(nn.Module):
    """Causal Transformer forward latent dynamics predictor for INTACT-Zero."""

    def __init__(self, embed_dim: int = 256, depth: int = 3, heads: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        self.act_fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=depth)
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, z_seq: torch.Tensor, act_emb_seq: torch.Tensor) -> torch.Tensor:
        t = z_seq.shape[1]
        h = self.act_fuse(torch.cat([z_seq, act_emb_seq], dim=-1))
        mask = torch.triu(torch.full((t, t), float("-inf"), device=z_seq.device), diagonal=1)
        out = self.tr(h, mask=mask)
        return self.out_proj(out)


@dataclass
class INTACTZeroConfig:
    action_dim: int = 4
    chunk_steps: int = 4
    embed_dim: int = 256
    text_dim: int = 768
    fiber_rank: int = 16
    proprio_dim: int = 0
    dual_cam: bool = False
    predictor_depth: int = 3
    actor_hidden_dim: int = 512
    actor_depth: int = 3
    sigreg_weight: float = 0.04
    sadl_weight: float = 0.05
    goal_tau_scale: float = 4.0


class CommunityINTACTZero(nn.Module):
    """Community Open-Source INTACT-Zero / Platonic-INTACT World Model & Zero-Search Controller.

    Adapted from `vanwayplus/open_solved_jepa` (MIT) + `zju3dv/SADL` / `zju3dv/INTACT-JEPA`.
    Supports:
      - Zero-search `act_direct` (~1 ms feedforward via 4-slot `IntentActionActor`)
      - Zero-template language tangent execution (`mode="platonic_intact"`)
      - Optional local CEM verification + `OpenJevConstraintJudge` (`act_local_cem`)
    """

    def __init__(self, cfg: INTACTZeroConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.flat_action_dim = cfg.chunk_steps * cfg.action_dim

        self.encoder = SpatialSoftmaxEncoder(
            embed_dim=cfg.embed_dim,
            proprio_dim=cfg.proprio_dim,
            dual_cam=cfg.dual_cam,
        )
        self.projector = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.embed_dim * 2),
            nn.LayerNorm(cfg.embed_dim * 2),
            nn.GELU(),
            nn.Linear(cfg.embed_dim * 2, cfg.embed_dim),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(self.flat_action_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.GELU(),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )
        self.predictor = ARLatentPredictor(embed_dim=cfg.embed_dim, depth=cfg.predictor_depth)
        self.intent_actor = IntentActionActor(
            embed_dim=cfg.embed_dim,
            action_emb_dim=cfg.embed_dim,
            action_dim=self.flat_action_dim,
            hidden_dim=cfg.actor_hidden_dim,
            depth=cfg.actor_depth,
        )
        self.tangent_head = CenteredTangentAlignHead(
            text_dim=cfg.text_dim,
            latent_dim=cfg.embed_dim,
            fiber_rank=cfg.fiber_rank,
        )
        # Optional lightweight value/reward probes for local CEM verification & OpenJev safety
        self.value_head = nn.Sequential(
            nn.Linear(cfg.embed_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(cfg.embed_dim + cfg.action_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.step_dynamics = nn.Sequential(
            nn.Linear(cfg.embed_dim + cfg.action_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.GELU(),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )

    def encode(
        self,
        obs: torch.Tensor,
        wrist: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(obs, wrist=wrist, proprio=proprio)
        z = self.projector(h)
        return h, z

    def predict_next_step(self, z: torch.Tensor, a_single: torch.Tensor) -> torch.Tensor:
        """Single-step latent dynamics used during optional local CEM verification."""
        return z + self.step_dynamics(torch.cat([z, a_single], dim=-1))

    def _action_chunk_loss(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_chunk: torch.Tensor,
        target_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prev_emb = self.action_encoder(prev_chunk.reshape(z.shape[0], -1))
        mean, log_std = self.intent_actor(z, intent, prev_emb)
        tgt = target_chunk.reshape(z.shape[0], -1).float()
        gauss_nll = 0.5 * ((tgt - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()
        l1 = F.smooth_l1_loss(mean, tgt, beta=0.02)
        return 0.25 * gauss_nll + 2.5 * l1, (mean - tgt).abs().mean().detach()

    def compute_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        x_future: torch.Tensor,
        a_chunk: torch.Tensor,
        prev_chunk: torch.Tensor,
        a_next_chunk: Optional[torch.Tensor] = None,
        e_text: Optional[torch.Tensor] = None,
        r0: Optional[torch.Tensor] = None,
        v0: Optional[torch.Tensor] = None,
        v1: Optional[torch.Tensor] = None,
        exp_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Jointly trains JEPA dynamics, SADL+SIGReg anti-collapse, 4-slot INTACT actor & optional tangent head."""
        b = x0.shape[0]
        h0, z0 = self.encode(x0)
        h1, z1 = self.encode(x1)
        _, z_fut = self.encode(x_future)

        # 1. Forward JEPA Dynamics (both AR sequence predictor & single-step dynamics for local CEM)
        a0_flat = a_chunk.reshape(b, -1)
        a_emb0 = self.action_encoder(a0_flat).unsqueeze(1)
        if a_next_chunk is not None:
            a_emb1 = self.action_encoder(a_next_chunk.reshape(b, -1)).unsqueeze(1)
            z_seq = torch.stack([z0, z1], dim=1)
            pred_seq = self.predictor(z_seq, torch.cat([a_emb0, a_emb1], dim=1))
            pred_z1 = pred_seq[:, 0]
        else:
            pred_z1 = self.predictor(z0.unsqueeze(1), a_emb0)[:, 0]

        l_pred_ar = F.smooth_l1_loss(pred_z1, z1.detach(), beta=0.1)
        pred_step = self.predict_next_step(z0, a_chunk[:, 0])
        l_pred_step = F.smooth_l1_loss(pred_step, z1.detach(), beta=0.1)
        l_pred = l_pred_ar + 0.5 * l_pred_step

        # 2. Anti-Collapse: SADL (Supply-Demand) + SIGReg (Epps-Pulley Isotropic Gaussian)
        z_cat = torch.cat([z0, z1], dim=0)
        l_sigreg = epps_pulley_sigreg(z_cat)
        l_sadl = sadl_supply_demand_loss(z0, pred_z1)
        l_reg = self.cfg.sigreg_weight * l_sigreg + self.cfg.sadl_weight * l_sadl

        # 3. Isomorphic Intent-to-Action (shared 4-slot grammar on local dz & future goal intent)
        m_local = z1.detach() - z0.detach()
        m_goal = (z_fut.detach() - z0.detach()) / self.cfg.goal_tau_scale

        if exp_mask is not None and exp_mask.any():
            em = exp_mask.bool()
            l_act_loc, mae_loc = self._action_chunk_loss(z0.detach()[em], m_local[em], prev_chunk[em], a_chunk[em])
            l_act_goal, mae_goal = self._action_chunk_loss(z0.detach()[em], m_goal[em], prev_chunk[em], a_chunk[em])
        else:
            l_act_loc, mae_loc = self._action_chunk_loss(z0.detach(), m_local, prev_chunk, a_chunk)
            l_act_goal, mae_goal = self._action_chunk_loss(z0.detach(), m_goal, prev_chunk, a_chunk)
        l_actor = 0.45 * l_act_loc + 0.55 * l_act_goal

        # 4. Optional Zero-Template Centered Tangent Alignment (Platonic-INTACT)
        l_tangent = z0.new_tensor(0.0)
        tan_cos = 0.0
        tan_cka = 0.0
        if e_text is not None:
            pred_m, sem_fiber = self.tangent_head(z0, e_text, detach_state=True)
            tan_out = tangent_hybrid_loss(pred_m, z_fut.detach() - z0.detach(), sem_fiber=sem_fiber)
            l_tangent = tan_out["loss"]
            tan_cos = float(tan_out["cos"].item())
            tan_cka = float(tan_out["cka"].item())

        # 5. Optional Value / Reward heads for Local CEM verification
        l_vr = z0.new_tensor(0.0)
        if r0 is not None:
            l_vr = l_vr + F.mse_loss(self.reward_head(torch.cat([z0, a_chunk[:, 0]], dim=-1)).squeeze(-1), r0.float())
        if v0 is not None:
            l_vr = l_vr + F.mse_loss(self.value_head(z0).squeeze(-1), v0.float())
        if v1 is not None:
            l_vr = l_vr + F.mse_loss(self.value_head(z1).squeeze(-1), v1.float())

        total = l_pred + l_reg + l_actor + 0.5 * l_tangent + 0.25 * l_vr
        return total, {
            "total": float(total.item()),
            "pred": float(l_pred.item()),
            "reg": float(l_reg.item()),
            "actor": float(l_actor.item()),
            "mae_goal": float(mae_goal.item()),
            "mae_local": float(mae_loc.item()),
            "tan_cos": tan_cos,
            "tan_cka": tan_cka,
        }

    @torch.no_grad()
    def act_direct(
        self,
        obs: torch.Tensor,
        prev_chunk: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
        e_text: Optional[torch.Tensor] = None,
        mode: str = "visual_intact",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-search Direct action chunk `[B, K, A]` in a single ~1 ms forward pass."""
        _, z_t = self.encode(obs)
        if mode == "visual_intact":
            if z_goal is None:
                raise ValueError("z_goal is required for mode='visual_intact'")
            m_t = (z_goal.float() - z_t.float()) / self.cfg.goal_tau_scale
        elif mode == "platonic_intact":
            if e_text is None:
                raise ValueError("e_text is required for mode='platonic_intact'")
            m_t, _ = self.tangent_head(z_t, e_text, detach_state=True)
        else:
            raise ValueError(f"Unknown INTACT-Zero mode: {mode}")
        prev_emb = self.action_encoder(prev_chunk.reshape(z_t.shape[0], -1).float())
        act_flat = self.intent_actor.action_mean(z_t.float(), m_t.float(), prev_emb.float())
        act_chunk = act_flat.view(-1, self.cfg.chunk_steps, self.cfg.action_dim).clamp(-1.0, 1.0)
        return act_chunk, z_t, m_t

    @torch.no_grad()
    def act_local_cem(
        self,
        obs: torch.Tensor,
        prev_chunk: torch.Tensor,
        z_goal: torch.Tensor,
        num_samples: int = 32,
        num_elites: int = 6,
        num_iters: int = 2,
        init_std: float = 0.28,
        judge: Optional[nn.Module] = None,
        constraint_fn=None,
    ) -> torch.Tensor:
        """INTACT-Zero Direct warm-start + lightweight local CEM verification & OpenJev guard."""
        direct_chunk, z_t, _ = self.act_direct(obs, prev_chunk, z_goal=z_goal, mode="visual_intact")
        h_steps = self.cfg.chunk_steps
        a_dim = self.cfg.action_dim
        device = obs.device

        mu = direct_chunk[0].clone()  # (H, A)
        std = torch.full((h_steps, a_dim), init_std, device=device)
        z0 = z_t.expand(num_samples, -1)
        zg = z_goal.expand(num_samples, -1)

        for _ in range(num_iters):
            seqs = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(num_samples, h_steps, a_dim, device=device)).clamp(
                -1.0, 1.0
            )
            seqs[0] = direct_chunk[0]
            z = z0
            score = torch.zeros(num_samples, device=device)
            for t in range(h_steps):
                at = seqs[:, t]
                r_hat = self.reward_head(torch.cat([z, at], dim=-1)).squeeze(-1)
                z = self.predict_next_step(z, at)
                dist_g = (z - zg).pow(2).mean(dim=-1)
                score = score + 0.55 * r_hat - 0.15 * dist_g
                if judge is not None and constraint_fn is not None:
                    desc = judge.predict_descriptors(z) if hasattr(judge, "predict_descriptors") else judge(z)
                    score = score - 2.5 * constraint_fn(desc, at)
            score = score + 0.90 * self.value_head(z).squeeze(-1)
            # Mild anchor toward INTACT-Zero direct action prior to prevent world-model exploitation
            score = score - 0.35 * (seqs - direct_chunk[0].unsqueeze(0)).pow(2).mean(dim=(1, 2))
            elites = seqs[torch.topk(score, k=min(num_elites, num_samples)).indices]
            mu = elites.mean(dim=0)
            std = elites.std(dim=0).clamp(0.05, 0.45)

        return mu.clamp(-1.0, 1.0)
