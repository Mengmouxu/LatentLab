"""Clean Matched-Budget (~14M) World Model Baselines for Fair Scientific Comparison vs JEPA.

1. FlowDiffusionWorldModel (~14M):
   Action-conditioned Rectified Flow / Pixel Diffusion UNet+Attention (same mathematical family
   as Cosmos / H3-World / Oasis / DIAMOND), predicting velocity v_theta(x_tau, tau | x_curr, a).

2. ARVisualTokenWorldModel (~14M):
   Vector-Quantized Visual Tokenizer (64x64 -> 8x8=64 discrete tokens) + Causal GPT Transformer
   with KV-Cache (same autoregressive visual-token family as Genie / LlamaGen / Chameleon).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. CLEAN RECTIFIED-FLOW PIXEL DIFFUSION WORLD MODEL (~14M params)
# ==============================================================================
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(1, half - 1))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class CondResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, cond_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_c)
        self.cond_proj = nn.Linear(cond_dim, out_c * 2)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.silu(self.gn2(self.conv2(h)))
        return h + self.skip(x)


class FlowDiffusionWorldModel(nn.Module):
    """Action-Conditioned Rectified Flow Matching UNet + Spatial Attention (~14M params)."""

    def __init__(self, num_actions: int = 12, base_c: int = 96, cond_dim: int = 256) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.act_emb = nn.Embedding(num_actions, cond_dim)

        # Input: concat(x_noisy, x_curr) -> 6 channels at 64x64
        self.in_conv = nn.Conv2d(6, base_c, 3, padding=1)
        self.d1 = CondResBlock(base_c, base_c, cond_dim)               # 64x64
        self.down1 = nn.Conv2d(base_c, base_c * 2, 3, stride=2, padding=1)  # 32x32
        self.d2 = CondResBlock(base_c * 2, base_c * 2, cond_dim)
        self.down2 = nn.Conv2d(base_c * 2, base_c * 3, 3, stride=2, padding=1)  # 16x16
        self.d3 = CondResBlock(base_c * 3, base_c * 3, cond_dim)
        self.down3 = nn.Conv2d(base_c * 3, base_c * 4, 3, stride=2, padding=1)  # 8x8

        # Bottleneck ResBlocks + Spatial Self-Attention at 8x8 (global ARC/2048 layout reasoning!)
        mid_c = base_c * 4
        self.mid1 = CondResBlock(mid_c, mid_c, cond_dim)
        self.mid_attn = nn.TransformerEncoderLayer(
            d_model=mid_c, nhead=8, dim_feedforward=mid_c * 2, batch_first=True, norm_first=True, activation="gelu"
        )
        self.mid2 = CondResBlock(mid_c, mid_c, cond_dim)

        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")  # 16x16
        self.u3 = CondResBlock(mid_c + base_c * 3, base_c * 3, cond_dim)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")  # 32x32
        self.u2 = CondResBlock(base_c * 3 + base_c * 2, base_c * 2, cond_dim)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")  # 64x64
        self.u1 = CondResBlock(base_c * 2 + base_c, base_c, cond_dim)
        self.out_conv = nn.Sequential(nn.GroupNorm(8, base_c), nn.SiLU(), nn.Conv2d(base_c, 3, 3, padding=1))

        # Auxiliary Value/Reward head on raw pixels for fair 2048 closed-loop planning comparison
        self.val_net = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(128 * 16, 256), nn.GELU(), nn.Linear(256, 1),
        )

    def forward_velocity(self, x_tau: torch.Tensor, tau: torch.Tensor, x_curr: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(tau) + self.act_emb(action)
        h0 = self.in_conv(torch.cat([x_tau, x_curr], dim=1))
        h1 = self.d1(h0, cond)
        h2 = self.d2(self.down1(h1), cond)
        h3 = self.d3(self.down2(h2), cond)
        m = self.mid1(self.down3(h3), cond)
        b, c, hh, ww = m.shape
        m_seq = self.mid_attn(m.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, hh, ww)
        m = self.mid2(m_seq, cond)
        u3 = self.u3(torch.cat([self.up3(m), h3], dim=1), cond)
        u2 = self.u2(torch.cat([self.up2(u3), h2], dim=1), cond)
        u1 = self.u1(torch.cat([self.up1(u2), h1], dim=1), cond)
        return self.out_conv(u1)

    def compute_loss(
        self,
        x_curr: torch.Tensor,
        action: torch.Tensor,
        x_next: torch.Tensor,
        v_target: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = x_curr.shape[0]
        # Scale [0, 1] -> [-1, 1] for clean rectified flow transport
        x0_c = x_curr * 2.0 - 1.0
        x1_t = x_next * 2.0 - 1.0
        noise = torch.randn_like(x1_t)
        tau = torch.rand(b, device=x_curr.device)
        t_view = tau.view(b, 1, 1, 1)
        x_tau = (1.0 - t_view) * noise + t_view * x1_t
        v_target_flow = x1_t - noise
        v_pred = self.forward_velocity(x_tau, tau, x0_c, action)
        loss_flow = F.mse_loss(v_pred.float(), v_target_flow.float())
        loss_val = loss_flow.new_tensor(0.0)
        if v_target is not None:
            loss_val = F.smooth_l1_loss(self.val_net(x_curr).squeeze(-1).float(), v_target.float())
        total = loss_flow + 0.3 * loss_val
        return total, {"flow": float(loss_flow.detach().item()), "val": float(loss_val.detach().item())}

    @torch.no_grad()
    def sample_next(self, x_curr: torch.Tensor, action: torch.Tensor, num_steps: int = 8) -> torch.Tensor:
        """ODE Euler integration from noise -> predicted next frame in [0, 1]."""
        b = x_curr.shape[0]
        x0_c = x_curr * 2.0 - 1.0
        # Deterministic zero-mean small noise seed for fair deterministic planning comparisons
        x = torch.zeros_like(x0_c)
        dt = 1.0 / float(num_steps)
        for s in range(num_steps):
            tau = torch.full((b,), s * dt, device=x_curr.device)
            v = self.forward_velocity(x, tau, x0_c, action)
            x = x + dt * v
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def plan_goal_beam(
        self,
        x0: torch.Tensor,
        x_goal: torch.Tensor,
        depth: int = 3,
        beam_width: int = 12,
        denoise_steps: int = 4,
    ) -> Tuple[List[int], float, torch.Tensor]:
        """Multi-step beam search directly in Pixel Diffusion space (matches JEPA beam search protocol!)."""
        n_a = self.num_actions
        device = x0.device
        beam_x = x0
        beam_paths: List[List[int]] = [[]]
        best_dist = float("inf")
        best_path = [0]
        first_x = x0

        for d_idx in range(depth):
            b_cur = beam_x.shape[0]
            x_exp = beam_x.repeat_interleave(n_a, dim=0)
            acts = torch.arange(n_a, device=device).repeat(b_cur)
            x_nxt = self.sample_next(x_exp, acts, num_steps=denoise_steps)
            if d_idx == 0:
                first_x = x_nxt
            dists = (x_nxt.float() - x_goal.float().expand_as(x_nxt)).abs().mean(dim=(1, 2, 3))
            cand_paths = [beam_paths[i] + [a] for i in range(b_cur) for a in range(n_a)]
            min_v, min_i = dists.min(dim=0)
            if float(min_v.item()) < best_dist:
                best_dist = float(min_v.item())
                best_path = cand_paths[int(min_i.item())]
            k = min(beam_width, x_nxt.shape[0])
            top_idx = torch.topk(dists, k=k, largest=False).indices
            beam_x = x_nxt[top_idx]
            beam_paths = [cand_paths[int(i.item())] for i in top_idx]

        return best_path, best_dist, first_x[best_path[0] : best_path[0] + 1]


# ==============================================================================
# 2. CLEAN AUTOREGRESSIVE VISUAL-TOKEN WORLD MODEL (VQ-Tokenizer + Causal GPT, ~14M)
# ==============================================================================
class VQTokenizer(nn.Module):
    """Maps 64x64 RGB <-> 8x8=64 discrete visual tokens (codebook K=512)."""

    def __init__(self, code_dim: int = 128, codebook_size: int = 512) -> None:
        super().__init__()
        self.code_dim = code_dim
        self.codebook_size = codebook_size
        self.enc = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),     # 32
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(), # 16
            nn.Conv2d(128, code_dim, 3, stride=2, padding=1), nn.GroupNorm(8, code_dim), nn.SiLU(), # 8
            nn.Conv2d(code_dim, code_dim, 3, padding=1),
        )
        self.codebook = nn.Embedding(codebook_size, code_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / codebook_size, 1.0 / codebook_size)
        self.dec = nn.Sequential(
            nn.Conv2d(code_dim, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode_indices(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_e = self.enc(x)  # (B, D, 8, 8)
        b, d, h, w = z_e.shape
        flat = z_e.permute(0, 2, 3, 1).reshape(-1, d)
        # Squared L2 distances to codebook
        cb = self.codebook.weight
        dists = flat.pow(2).sum(1, keepdim=True) + cb.pow(2).sum(1) - 2.0 * (flat @ cb.T)
        idx = dists.argmin(dim=1)
        z_q = self.codebook(idx).view(b, h, w, d).permute(0, 3, 1, 2).contiguous()
        vq_loss = F.mse_loss(z_q.detach(), z_e) * 0.25 + F.mse_loss(z_q, z_e.detach())
        z_q_st = z_e + (z_q - z_e).detach()
        return idx.view(b, h * w), z_q_st, vq_loss

    def decode_indices(self, idx: torch.Tensor) -> torch.Tensor:
        b = idx.shape[0]
        z_q = self.codebook(idx).view(b, 8, 8, self.code_dim).permute(0, 3, 1, 2).contiguous()
        return self.dec(z_q)


class CausalGPTBlock(nn.Module):
    def __init__(self, d: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor] | None]:
        b, l, d = x.shape
        qkv = self.qkv(self.ln1(x)).reshape(b, l, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v) if use_cache else None
        is_causal = past_kv is None and l > 1
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        x = x + self.proj(out.transpose(1, 2).reshape(b, l, d))
        x = x + self.mlp(self.ln2(x))
        return x, present


class ARVisualTokenWorldModel(nn.Module):
    """Autoregressive Visual-Token World Model (64-token causal generation per frame with KV-Cache, ~14M)."""

    def __init__(
        self,
        num_actions: int = 12,
        codebook_size: int = 512,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.codebook_size = codebook_size
        self.tok = VQTokenizer(code_dim=128, codebook_size=codebook_size)

        # Vocabulary: [0..K-1] visual tokens, [K..K+num_actions-1] action tokens
        self.vocab_size = codebook_size + num_actions
        self.token_emb = nn.Embedding(self.vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 130, d_model) * 0.02)
        self.blocks = nn.ModuleList([CausalGPTBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, codebook_size, bias=False)

    def compute_vq_loss(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        _, z_q_st, vq_loss = self.tok.encode_indices(x)
        rec = self.tok.dec(z_q_st)
        rec_loss = F.l1_loss(rec.float(), x.float()) + 0.5 * F.mse_loss(rec.float(), x.float())
        return rec_loss + vq_loss, float(rec_loss.detach().item())

    def compute_ar_loss(self, x_curr: torch.Tensor, action: torch.Tensor, x_next: torch.Tensor) -> Tuple[torch.Tensor, float]:
        with torch.no_grad():
            tok_curr, _, _ = self.tok.encode_indices(x_curr)  # (B, 64)
            tok_next, _, _ = self.tok.encode_indices(x_next)  # (B, 64)
        act_tok = (self.codebook_size + action).unsqueeze(1)  # (B, 1)
        # Sequence: [tok_curr (64), act_tok (1), tok_next[:-1] (63)] -> predict tok_next (64)
        inp = torch.cat([tok_curr, act_tok, tok_next[:, :-1]], dim=1)  # (B, 128)
        h = self.token_emb(inp) + self.pos_emb[:, : inp.shape[1], :]
        for blk in self.blocks:
            h, _ = blk(h)
        logits = self.head(self.ln_f(h[:, 64:, :]))  # (B, 64, K)
        loss = F.cross_entropy(logits.reshape(-1, self.codebook_size), tok_next.reshape(-1))
        acc = float((logits.argmax(-1) == tok_next).float().mean().item())
        return loss, acc

    @torch.no_grad()
    def generate_next_tokens(self, tok_curr: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Autoregressively decode all 64 visual tokens of the next frame using KV-Cache."""
        b = tok_curr.shape[0]
        act_tok = (self.codebook_size + action).unsqueeze(1)
        prefix = torch.cat([tok_curr, act_tok], dim=1)  # (B, 65)
        h = self.token_emb(prefix) + self.pos_emb[:, :65, :]
        kvs = []
        for blk in self.blocks:
            h, kv = blk(h, use_cache=True)
            kvs.append(kv)
        nxt = self.head(self.ln_f(h[:, -1:, :])).argmax(dim=-1)  # (B, 1)
        gen = [nxt]
        for step in range(63):
            pos = 65 + step
            h = self.token_emb(nxt) + self.pos_emb[:, pos : pos + 1, :]
            new_kvs = []
            for li, blk in enumerate(self.blocks):
                h, kv = blk(h, past_kv=kvs[li], use_cache=True)
                new_kvs.append(kv)
            kvs = new_kvs
            nxt = self.head(self.ln_f(h)).argmax(dim=-1)
            gen.append(nxt)
        return torch.cat(gen, dim=1)  # (B, 64)

    @torch.no_grad()
    def plan_goal_beam(
        self,
        x0: torch.Tensor,
        x_goal: torch.Tensor,
        depth: int = 3,
        beam_width: int = 12,
    ) -> Tuple[List[int], float, torch.Tensor]:
        """Multi-step beam search using 64-token Autoregressive rollout per imagined state."""
        n_a = self.num_actions
        device = x0.device
        tok0, _, _ = self.tok.encode_indices(x0)
        tok_goal, _, _ = self.tok.encode_indices(x_goal)
        z_goal_emb = self.tok.codebook(tok_goal).float()  # (1, 64, 128)

        beam_tok = tok0
        beam_paths: List[List[int]] = [[]]
        best_dist = float("inf")
        best_path = [0]
        first_tok = tok0

        for d_idx in range(depth):
            b_cur = beam_tok.shape[0]
            t_exp = beam_tok.repeat_interleave(n_a, dim=0)
            acts = torch.arange(n_a, device=device).repeat(b_cur)
            t_nxt = self.generate_next_tokens(t_exp, acts)  # (B_cur*n_a, 64)
            if d_idx == 0:
                first_tok = t_nxt
            z_nxt_emb = self.tok.codebook(t_nxt).float()
            dists = (z_nxt_emb - z_goal_emb.expand_as(z_nxt_emb)).abs().mean(dim=(1, 2))
            cand_paths = [beam_paths[i] + [a] for i in range(b_cur) for a in range(n_a)]
            min_v, min_i = dists.min(dim=0)
            if float(min_v.item()) < best_dist:
                best_dist = float(min_v.item())
                best_path = cand_paths[int(min_i.item())]
            k = min(beam_width, t_nxt.shape[0])
            top_idx = torch.topk(dists, k=k, largest=False).indices
            beam_tok = t_nxt[top_idx]
            beam_paths = [cand_paths[int(i.item())] for i in top_idx]

        return best_path, best_dist, self.tok.decode_indices(first_tok[best_path[0] : best_path[0] + 1])
