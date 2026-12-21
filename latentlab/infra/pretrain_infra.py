"""JEPA-Native Large-Scale Pretraining Infrastructure (`latentlab/infra/pretrain_infra.py`).

Provides systems & algorithmic building blocks specifically designed for scaling Action/Video-JEPA
pretraining (`1B–10B+` parameters), where standard LLM/diffusion training loops fall short:

1. `SpatioTemporalBlockMasker` + `gather_visible_tokens`:
   Prunes masked patches *before* the online context ViT (`I-JEPA` / `V-JEPA 2` style), encoding only
   `15%–30%` visible context tokens (`3x–4x` encoder FLOP & activation memory reduction) while the
   EMA target encoder sees full unmasked frames and slices target blocks post-encoding.
2. `AsyncEMATargetUpdater`:
   Overlaps momentum teacher updates (`theta_tgt <- tau * theta_tgt + (1 - tau) * theta_online`) on
   a dedicated secondary CUDA stream with cosine momentum scheduling `tau in [tau_base, 1.0]`.
3. `DistributedIsotropyReducer`:
   Differentiable cross-rank `all_gather` (with local-rank autograd pass-through) on batch-centered
   sketched projections so anti-collapse regularizers (`SIGReg` / `VICReg` / `SADL`) never suffer
   rank starvation under small per-GPU micro-batches (`micro_batch = 8..16` at `ViT-g` scale).
4. `LatentActionBridge`:
   Enables heterogeneous batching of `95%+` unlabeled internet/ego videos (`has_action=False`) with
   `<5%` action-labeled robot/UI trajectories (`has_action=True`) by inferring continuous/quantized
   inverse latent actions `a_tilde = q_phi(z_t, z_{t+1})` whenever ground-truth actions are absent.

Community Large-Scale TODOs:
   - [TODO-PRE-1] Wire `SpatioTemporalBlockMasker` to FlexAttention jagged sequence packing (`varlen`).
   - [TODO-PRE-2] Stream mixed Ego4D/Something-Something + OXE/Droid WebDataset shards into `LatentActionBridge`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.continuous_jepa import epps_pulley_sigreg


@dataclass
class BlockMaskBatch:
    context_idx: torch.Tensor  # (B, N_ctx)
    target_idx: torch.Tensor   # (B, N_tgt)
    visible_ratio: float


class SpatioTemporalBlockMasker:
    """Block-structured spatial/spatio-temporal mask generator (`I-JEPA` / `V-JEPA 2` pretrain infra).

    Samples contiguous 2D spatial (or 3D tubelet) target blocks so the predictor cannot cheat via
    local pixel interpolation, returning index tensors ready for zero-FLOP-waste token gathering.
    """

    def __init__(
        self,
        grid_h: int = 8,
        grid_w: int = 8,
        num_frames: int = 1,
        target_block_scale: Tuple[float, float] = (0.25, 0.45),
        num_target_blocks: int = 2,
    ) -> None:
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.num_frames = num_frames
        self.num_tokens = num_frames * grid_h * grid_w
        self.target_block_scale = target_block_scale
        self.num_target_blocks = num_target_blocks

    def sample(self, batch_size: int, device: torch.device) -> BlockMaskBatch:
        # Shared mask cardinality across the micro-batch enables dense tensor-core GEMMs without padding!
        mask_2d = torch.zeros(self.grid_h, self.grid_w, dtype=torch.bool, device=device)
        lo, hi = self.target_block_scale
        for _ in range(self.num_target_blocks):
            frac = lo + (hi - lo) * float(torch.rand(1, device=device).item())
            bh = max(2, min(self.grid_h - 1, int(round(self.grid_h * math.sqrt(frac)))))
            bw = max(2, min(self.grid_w - 1, int(round(self.grid_w * math.sqrt(frac)))))
            r0 = int(torch.randint(0, max(1, self.grid_h - bh + 1), (1,), device=device).item())
            c0 = int(torch.randint(0, max(1, self.grid_w - bw + 1), (1,), device=device).item())
            mask_2d[r0 : r0 + bh, c0 : c0 + bw] = True

        # Tubelet broadcast across T frames (prevents temporal copy-paste shortcut in video JEPA)
        mask_flat = mask_2d.reshape(-1).repeat(self.num_frames)
        tgt_1d = torch.where(mask_flat)[0]
        ctx_1d = torch.where(~mask_flat)[0]
        if ctx_1d.numel() < 4:
            ctx_1d = torch.arange(0, self.num_tokens // 2, device=device)
            tgt_1d = torch.arange(self.num_tokens // 2, self.num_tokens, device=device)

        ctx_idx = ctx_1d.unsqueeze(0).expand(batch_size, -1).contiguous()
        tgt_idx = tgt_1d.unsqueeze(0).expand(batch_size, -1).contiguous()
        return BlockMaskBatch(
            context_idx=ctx_idx,
            target_idx=tgt_idx,
            visible_ratio=round(float(ctx_1d.numel()) / float(self.num_tokens), 4),
        )


def gather_tokens(tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gathers `(B, K, D)` subset from `(B, N, D)` patch embeddings using index tensor `(B, K)`."""
    d = tokens.shape[-1]
    return torch.gather(tokens, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, d))


class AsyncEMATargetUpdater:
    """Overlaps EMA teacher parameter updates on a secondary CUDA stream (`zero-bubble` momentum sync)."""

    def __init__(self, tau_base: float = 0.994, tau_end: float = 1.0, use_cuda_stream: bool = True) -> None:
        self.tau_base = tau_base
        self.tau_end = tau_end
        self._stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream() if (use_cuda_stream and torch.cuda.is_available()) else None
        )

    def cosine_tau(self, step: int, max_steps: int) -> float:
        prog = min(1.0, max(0.0, float(step) / float(max(1, max_steps))))
        return self.tau_end - (self.tau_end - self.tau_base) * 0.5 * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def step(self, online: nn.Module, target: nn.Module, step: int, max_steps: int) -> float:
        tau = self.cosine_tau(step, max_steps)
        if self._stream is not None and next(online.parameters()).is_cuda:
            cur = torch.cuda.current_stream()
            self._stream.wait_stream(cur)
            with torch.cuda.stream(self._stream):
                torch._foreach_lerp_(list(target.parameters()), list(online.parameters()), 1.0 - tau)
        else:
            for p_o, p_t in zip(online.parameters(), target.parameters()):
                p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)
        return tau

    def synchronize(self) -> None:
        if self._stream is not None and torch.cuda.is_available():
            torch.cuda.current_stream().wait_stream(self._stream)


class _AllGatherWithGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return x
        ws = dist.get_world_size()
        ctx.rank = dist.get_rank()
        ctx.batch_size = x.shape[0]
        chunks = [torch.empty_like(x) for _ in range(ws)]
        dist.all_gather(chunks, x.contiguous())
        return torch.cat(chunks, dim=0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return grad_out
        s = ctx.rank * ctx.batch_size
        return grad_out[s : s + ctx.batch_size] * float(dist.get_world_size())


class DistributedIsotropyReducer(nn.Module):
    """Cross-rank global-batch `SIGReg` anti-collapse regularizer for small-microbatch FSDP2 pretraining.

    Prevents rank starvation (`micro_batch = 8` on `ViT-g`) by all-gathering batch-centered token
    summaries across all DP ranks before running the Epps-Pulley characteristic function test.
    """

    def __init__(self, n_proj: int = 128) -> None:
        super().__init__()
        self.n_proj = n_proj

    def forward(self, z_tokens: torch.Tensor) -> torch.Tensor:
        # Center strictly across batch dim=0 per spatial position first (avoids pos-embed fake variance!)
        zf = z_tokens.float()
        z_global = _AllGatherWithGrad.apply(zf)
        zc = (z_global - z_global.mean(dim=0, keepdim=True)).reshape(-1, z_global.shape[-1])
        return epps_pulley_sigreg(zc, n_proj=self.n_proj)


class LatentActionBridge(nn.Module):
    """Unifies action-free video (`95%+`) and action-labeled control (`<5%`) in one JEPA pretrain batch.

    - When `has_action[b] == True`: maps ground-truth physical/UI action `a_t` to latent conditioning `c_t`.
    - When `has_action[b] == False`: infers a low-dimensional bottleneck latent action `z_act = q_phi(z_t, z_{t+1})`
      (with straight-through FSQ / tanh information bottleneck so `z_act` cannot copy full `z_{t+1}`!),
      aligning `q_phi` against `a_t` on the `<5%` labeled slice!
    """

    def __init__(self, latent_dim: int = 256, action_dim: int = 4, latent_action_dim: int = 8, num_bins: int = 5) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.latent_action_dim = latent_action_dim
        self.num_bins = num_bins

        # Inverse Latent Action Encoder q_phi(pool(z_t), pool(z_{t+1})) -> R^{latent_action_dim}
        self.inv_action_enc = nn.Sequential(
            nn.LayerNorm(latent_dim * 3),
            nn.Linear(latent_dim * 3, latent_dim // 2),
            nn.SiLU(),
            nn.Linear(latent_dim // 2, latent_action_dim),
            nn.Tanh(),
        )
        # Supervised calibrator mapping ground-truth action -> shared latent action bottleneck
        self.gt_to_bottleneck = nn.Sequential(
            nn.Linear(action_dim, latent_dim // 2),
            nn.SiLU(),
            nn.Linear(latent_dim // 2, latent_action_dim),
            nn.Tanh(),
        )
        # Shared conditioning projector into predictor AdaLN space
        self.cond_proj = nn.Sequential(
            nn.Linear(latent_action_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def quantize_fsq(self, u: torch.Tensor) -> torch.Tensor:
        """Parameter-free Finite Scalar Quantization (FSQ) bottleneck preventing future-state leakage."""
        half = float(self.num_bins - 1) / 2.0
        scaled = u * half
        q = torch.round(scaled)
        st = scaled + (q - scaled).detach()
        return st / max(1.0, half)

    def forward(
        self,
        z_t: torch.Tensor,
        z_next_target: torch.Tensor,
        gt_action: Optional[torch.Tensor] = None,
        has_action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        p_t = z_t.mean(dim=1) if z_t.ndim == 3 else z_t
        p_n = (z_next_target.mean(dim=1) if z_next_target.ndim == 3 else z_next_target).detach()
        u_inferred = self.quantize_fsq(self.inv_action_enc(torch.cat([p_t.detach(), p_n, p_n - p_t.detach()], dim=-1)))

        if gt_action is None or has_action is None or not bool(has_action.any().item()):
            return self.cond_proj(u_inferred), {"align_loss": z_t.new_tensor(0.0)}

        u_gt = self.gt_to_bottleneck(gt_action.to(z_t.dtype))
        mask = has_action.view(-1, 1).bool()
        u_mixed = torch.where(mask, u_gt, u_inferred)
        # Ground latent-action codebook to real physical actions on the labeled subset
        l_align = F.smooth_l1_loss(u_inferred[has_action].float(), u_gt[has_action].detach().float()) + 0.5 * F.smooth_l1_loss(
            u_gt[has_action].float(), u_inferred[has_action].detach().float()
        )
        return self.cond_proj(u_mixed), {"align_loss": l_align}


class MaskedContextViTEncoder(nn.Module):
    """Reference ViT patch encoder supporting both full-grid encoding and pruned context-only encoding."""

    def __init__(self, latent_dim: int = 256, n_layers: int = 4, n_heads: int = 8) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, latent_dim, kernel_size=8, stride=8)  # 64x64 -> 8x8 = 64 tokens
        self.pos_embed = nn.Parameter(torch.randn(1, 64, latent_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=n_heads,
            dim_feedforward=latent_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x: torch.Tensor, visible_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        tok = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        if visible_idx is not None:
            tok = gather_tokens(tok, visible_idx)
        return self.norm(self.blocks(tok))
