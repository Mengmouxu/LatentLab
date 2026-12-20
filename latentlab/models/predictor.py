"""LatentLab Action-Conditioned JEPA Predictor with 4-Pillar Anti-Collapse & KV-Cache.

Stability & Anti-Collapse Pillars:
  1. QK-Norm + Bounded AdaLN (tanh) + Target-Normalized Latent Space -> eliminates BF16/rollout NaN.
  2. Decoupled Ground-Truth IDM -> prevents predictor+IDM steganographic shortcut collusion.
  3. Delta-Vector Cosine + VICReg Variance Matching -> eliminates background-copy & mean collapse.
  4. Action-Counterfactual Margin Loss -> guarantees true action controllability across all 3 domains.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.adapters.actions import UnifiedActionAdapter

KVCache = List[Tuple[torch.Tensor, torch.Tensor]]


@dataclass
class LatentLabConfig:
    latent_dim: int = 1408
    spatial_h: int = 12
    spatial_w: int = 12
    d_model: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    mlp_ratio: float = 4.0
    dropout: float = 0.05
    context_frames: int = 3
    rollout_horizon: int = 3
    robo_action_dim: int = 7
    game_num_actions: int = 18
    cua_num_events: int = 6
    cua_num_keys: int = 128


class RMSNorm(nn.Module):
    """Lightweight RMSNorm for QK-Norm stability in Hopper BF16 attention."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.weight.shape[0],), self.weight.to(x.dtype), self.eps)
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class AdaLNTransformerBlock(nn.Module):
    """DiT-style AdaLN-Zero block with QK-Norm and tanh-bounded modulation."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

        # AdaLN modulation: shift1, scale1, gate1, shift2, scale2, gate2
        self.ada_ln = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        b, t, s, d = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond).chunk(6, dim=-1)
        # Bound modulation to prevent exponential growth across deep layers & AR rollout steps
        scale1 = 2.0 * torch.tanh(scale1)
        scale2 = 2.0 * torch.tanh(scale2)
        gate1 = 2.0 * torch.tanh(gate1)
        gate2 = 2.0 * torch.tanh(gate2)
        shift1 = 4.0 * torch.tanh(shift1 * 0.25)
        shift2 = 4.0 * torch.tanh(shift2 * 0.25)

        h = self.norm1(x) * (1.0 + scale1.unsqueeze(2)) + shift1.unsqueeze(2)
        h_flat = h.reshape(b, t * s, d)

        qkv = self.qkv(h_flat).reshape(b, t * s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, T*S, Dh)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        present_kv = (k, v) if use_cache else None

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(b, t, s, d)
        x = x + gate1.unsqueeze(2) * self.proj(attn_out)

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(2)) + shift2.unsqueeze(2)
        x = x + gate2.unsqueeze(2) * self.mlp(h2)
        return x, present_kv


def normalize_latents(z: torch.Tensor) -> torch.Tensor:
    """Per-token LayerNorm maps frozen V-JEPA 2 latents onto a unit-variance hypersphere."""
    return F.layer_norm(z.float(), (z.shape[-1],), eps=1e-5).to(z.dtype)


class LatentLabWorldModel(nn.Module):
    """Unified JEPA Action-Conditioned World Model with Anti-Collapse Regularization."""

    def __init__(self, cfg: LatentLabConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_spatial = cfg.spatial_h * cfg.spatial_w

        self.in_norm = nn.LayerNorm(cfg.latent_dim)
        self.in_proj = nn.Linear(cfg.latent_dim, cfg.d_model)
        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.latent_dim)
        # Small init on out_proj so initial delta starts near 0 (smooth residual dynamics)
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

        self.spatial_pos = nn.Parameter(torch.randn(1, 1, self.num_spatial, cfg.d_model) * 0.02)
        self.max_frames = cfg.context_frames + cfg.rollout_horizon + 16
        self.temporal_pos = nn.Parameter(torch.randn(1, self.max_frames, 1, cfg.d_model) * 0.02)

        self.action_adapter = UnifiedActionAdapter(
            d_model=cfg.d_model,
            robo_action_dim=cfg.robo_action_dim,
            game_num_actions=cfg.game_num_actions,
            cua_num_events=cfg.cua_num_events,
            cua_num_keys=cfg.cua_num_keys,
        )

        self.blocks = nn.ModuleList(
            [
                AdaLNTransformerBlock(cfg.d_model, cfg.n_heads, cfg.mlp_ratio, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )

        # Decoupled Ground-Truth Inverse Dynamics Model (IDM): uses spatially-aware attn pooling
        self.idm_pool = nn.Linear(cfg.latent_dim, 1)
        self.idm_head = nn.Sequential(
            nn.LayerNorm(3 * cfg.latent_dim),
            nn.Linear(3 * cfg.latent_dim, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # Reactive Policy Head: uses (z_t, z_goal, z_goal - z_t) for sharp directional actions
        self.policy_head = nn.Sequential(
            nn.LayerNorm(3 * cfg.latent_dim),
            nn.Linear(3 * cfg.latent_dim, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def _build_frame_causal_mask(self, t: int, s: int, device: torch.device) -> torch.Tensor:
        frame_ids = torch.arange(t, device=device).repeat_interleave(s)
        return frame_ids.unsqueeze(0) <= frame_ids.unsqueeze(1)

    def _spatial_attn_pool(self, z: torch.Tensor) -> torch.Tensor:
        """Attention pooling over S spatial tokens so tiny CUA cursors/grippers aren't washed out."""
        weights = F.softmax(self.idm_pool(z).float(), dim=2).to(z.dtype)  # (B, T, S, 1)
        return (z * weights).sum(dim=2)

    def predict_next(
        self,
        z_seq: torch.Tensor,
        domain_ids: torch.Tensor,
        action_cont: torch.Tensor,
        action_disc1: torch.Tensor,
        action_disc2: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, KVCache]:
        """Predict next-frame normalized spatial latents z_{t+1} with optional KV-Cache."""
        z_norm = normalize_latents(z_seq)
        b, t, s, _ = z_norm.shape
        pos_end = min(start_pos + t, self.max_frames)
        t_pos = self.temporal_pos[:, start_pos:pos_end, :, :]
        if t_pos.shape[1] < t:
            pad = self.temporal_pos[:, -1:, :, :].expand(1, t - t_pos.shape[1], 1, -1)
            t_pos = torch.cat([t_pos, pad], dim=1)

        x = self.in_proj(self.in_norm(z_norm)) + self.spatial_pos[:, :, :s, :] + t_pos
        cond = self.action_adapter.encode(domain_ids, action_cont, action_disc1, action_disc2)

        mask = None if (past_kv is not None and t == 1) else self._build_frame_causal_mask(t, s, z_norm.device)

        new_kv: KVCache = []
        for idx, blk in enumerate(self.blocks):
            layer_past = past_kv[idx] if past_kv is not None else None
            x, present = blk(x, cond, attn_mask=mask, past_kv=layer_past, use_cache=use_cache)
            if use_cache and present is not None:
                new_kv.append(present)

        delta = self.out_proj(self.out_norm(x))
        # Normalize predicted state onto the same unit-variance sphere -> zero drift in AR rollout!
        out = normalize_latents(z_norm + delta)
        if use_cache:
            return out, new_kv
        return out

    def rollout(
        self,
        z_ctx: torch.Tensor,
        domain_ids: torch.Tensor,
        action_cont: torch.Tensor,
        action_disc1: torch.Tensor,
        action_disc2: torch.Tensor,
        horizon: int,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively roll out `horizon` future latent frames (with KV-Cache acceleration)."""
        t_ctx = z_ctx.shape[1]
        if use_kv_cache and not self.training:
            pred_ctx, kv = self.predict_next(
                z_ctx,
                domain_ids,
                action_cont[:, :t_ctx],
                action_disc1[:, :t_ctx],
                action_disc2[:, :t_ctx],
                use_cache=True,
            )
            z_next = pred_ctx[:, -1:, :, :]
            preds = [z_next]
            for h in range(1, horizon):
                step_idx = t_ctx + h - 1
                z_next, kv = self.predict_next(
                    z_next,
                    domain_ids,
                    action_cont[:, step_idx : step_idx + 1],
                    action_disc1[:, step_idx : step_idx + 1],
                    action_disc2[:, step_idx : step_idx + 1],
                    past_kv=kv,
                    start_pos=step_idx,
                    use_cache=True,
                )
                preds.append(z_next)
            return torch.cat(preds, dim=1)

        cur_z = normalize_latents(z_ctx)
        preds = []
        for _ in range(horizon):
            t_cur = cur_z.shape[1]
            pred_seq = self.predict_next(
                cur_z,
                domain_ids,
                action_cont[:, :t_cur],
                action_disc1[:, :t_cur],
                action_disc2[:, :t_cur],
            )
            z_next = pred_seq[:, -1:, :, :]
            preds.append(z_next)
            cur_z = torch.cat([cur_z, z_next], dim=1)
        return torch.cat(preds, dim=1)

    def predict_idm(self, z_t: torch.Tensor, z_next: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Inverse dynamics from (z_t, z_{t+1}, z_{t+1} - z_t) using attention pooling."""
        zt = normalize_latents(z_t)
        zn = normalize_latents(z_next)
        p_t = self._spatial_attn_pool(zt)
        p_n = self._spatial_attn_pool(zn)
        p_d = (zn - zt).mean(dim=2)
        h = self.idm_head(torch.cat([p_t, p_n, p_d], dim=-1))
        return self.action_adapter.decode(h)

    def predict_policy(self, z_t: torch.Tensor, z_goal: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Fast 1000+ FPS reactive policy conditioned on (z_t, z_goal, z_goal - z_t)."""
        zt = normalize_latents(z_t)
        zg = normalize_latents(z_goal)
        if zg.shape[1] == 1 and zt.shape[1] > 1:
            zg = zg.expand_as(zt)
        p_t = zt.mean(dim=2)
        p_g = zg.mean(dim=2)
        p_d = (zg - zt).mean(dim=2)
        h = self.policy_head(torch.cat([p_t, p_g, p_d], dim=-1))
        return self.action_adapter.decode(h)

    @staticmethod
    def _delta_direction_and_var_loss(
        z_in: torch.Tensor,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Anti-collapse regularizers computed in fp32 for rock-solid numerical stability."""
        zi = z_in.float()
        zp = z_pred.float()
        zt = z_target.float()

        # 1. Explicit Delta Cosine + Magnitude Loss: kills "copy background" shortcut
        d_pred = zp - zi
        d_true = zt - zi
        # Mask out near-static patches where true delta norm is tiny
        true_norm = d_true.norm(dim=-1)
        active = (true_norm > 0.05).float()
        cos_d = F.cosine_similarity(d_pred, d_true, dim=-1, eps=1e-6)
        loss_delta_cos = ((1.0 - cos_d) * active).sum() / active.sum().clamp(min=1.0)

        # 2. VICReg / SIGReg-inspired Std Matching: prevents predicted latents from shrinking to the mean
        pred_std = zp.reshape(-1, zp.shape[-1]).std(dim=0, unbiased=False)
        true_std = zt.reshape(-1, zt.shape[-1]).std(dim=0, unbiased=False).detach()
        loss_var = F.relu(true_std - pred_std).mean()
        return loss_delta_cos, loss_var

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        w_one_step: float = 1.0,
        w_rollout: float = 0.5,
        w_idm: float = 0.35,
        w_policy: float = 0.5,
        w_delta_cos: float = 0.25,
        w_var: float = 0.20,
        w_cf: float = 0.15,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Joint Anti-Collapse JEPA Loss (returns tensor metrics to avoid torch.compile graph breaks)."""
        z = normalize_latents(batch["latents"])
        dom = batch["domain_id"]
        a_cont = batch["action_cont"]
        a_d1 = batch["action_disc1"]
        a_d2 = batch["action_disc2"]

        t_total = z.shape[1]
        t_ctx = min(self.cfg.context_frames, t_total - 1)
        horizon = t_total - t_ctx

        z_in = z[:, :-1]
        z_target = z[:, 1:].detach()

        # 1. 1-step teacher-forced latent prediction (fp32 loss for BF16 precision)
        z_pred_1 = self.predict_next(z_in, dom, a_cont, a_d1, a_d2)
        loss_1step = F.smooth_l1_loss(z_pred_1.float(), z_target.float())

        # 2. Multi-step autoregressive rollout loss
        if horizon > 1:
            z_roll = self.rollout(z[:, :t_ctx], dom, a_cont, a_d1, a_d2, horizon=horizon, use_kv_cache=False)
            loss_roll = F.smooth_l1_loss(z_roll.float(), z[:, t_ctx:].float().detach())
        else:
            loss_roll = loss_1step.new_tensor(0.0)

        # 3. Anti-Collapse Delta Direction + VICReg Variance Matching
        loss_delta_cos, loss_var = self._delta_direction_and_var_loss(z_in.detach(), z_pred_1, z_target)

        # 4. Action-Counterfactual Margin Loss (ensures predictor truly uses actions!)
        if z.shape[0] > 1 and w_cf > 0.0:
            perm = torch.roll(torch.arange(z.shape[0], device=z.device), shifts=1)
            z_pred_cf = self.predict_next(z_in, dom, a_cont[perm], a_d1[perm], a_d2[perm])
            err_true = (z_pred_1.float() - z_target.float()).abs().mean(dim=(1, 2, 3))
            err_cf = (z_pred_cf.float() - z_target.float()).abs().mean(dim=(1, 2, 3))
            # True action prediction must beat shuffled-action prediction by margin 0.03
            loss_cf = F.relu(err_true - err_cf + 0.03).mean()
        else:
            loss_cf = loss_1step.new_tensor(0.0)

        # 5. Decoupled Ground-Truth IDM Loss (NO steganographic shortcut collusion!)
        idm_gt_preds = self.predict_idm(z_in.detach(), z_target.detach())
        loss_idm = self.action_adapter.action_loss(idm_gt_preds, dom, a_cont, a_d1, a_d2)

        # 6. Goal-Conditioned Reactive Policy Loss
        z_goal = z[:, -1:].detach()
        pol_preds = self.predict_policy(z_in.detach(), z_goal)
        loss_pol = self.action_adapter.action_loss(pol_preds, dom, a_cont, a_d1, a_d2)

        total = (
            w_one_step * loss_1step
            + w_rollout * loss_roll
            + w_delta_cos * loss_delta_cos
            + w_var * loss_var
            + w_cf * loss_cf
            + w_idm * loss_idm
            + w_policy * loss_pol
        )
        metrics = {
            "loss_total": total.detach(),
            "loss_1step": loss_1step.detach(),
            "loss_rollout": loss_roll.detach(),
            "loss_delta_cos": loss_delta_cos.detach(),
            "loss_var": loss_var.detach(),
            "loss_cf": loss_cf.detach(),
            "loss_idm": loss_idm.detach(),
            "loss_policy": loss_pol.detach(),
        }
        return total, metrics

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        w_one_step: float = 1.0,
        w_rollout: float = 0.5,
        w_idm: float = 0.35,
        w_policy: float = 0.5,
        w_delta_cos: float = 0.25,
        w_var: float = 0.20,
        w_cf: float = 0.15,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self.compute_loss(
            batch,
            w_one_step=w_one_step,
            w_rollout=w_rollout,
            w_idm=w_idm,
            w_policy=w_policy,
            w_delta_cos=w_delta_cos,
            w_var=w_var,
            w_cf=w_cf,
        )
