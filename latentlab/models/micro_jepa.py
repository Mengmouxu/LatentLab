"""End-to-End Pixel-to-Latent Anti-Collapse MicroJEPA World Model for Tiny Intuitive Benchmarks.

Trains from raw 64x64 RGB pixels (no pretrained vision backbone!) with:
  1. Online Conv-ViT Spatial Encoder + EMA Target Encoder (tau = 0.992)
  2. SIGReg / VICReg Variance + Covariance Anti-Collapse Regularizer on Encoder Latents
  3. QK-Norm + tanh-Bounded AdaLN Action-Conditioned Predictor + Counterfactual Action Margin
  4. Decoupled GT-IDM + Policy + Value/Reward Heads on Detached JEPA Latents
  5. Stop-Gradient 'Mind's Eye' Pixel Probe (zero pixel gradient into JEPA!) for sharp visual demos
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.predictor import RMSNorm


@dataclass
class MicroJEPAConfig:
    num_actions: int = 4
    latent_dim: int = 256
    spatial_side: int = 8  # 64x64 -> 8x8 spatial latent tokens (64 tokens)
    n_layers: int = 6
    n_heads: int = 8
    ema_decay: float = 0.992
    goal_conditioned: bool = False
    task_grounded: bool = False  # v0.3 JEPA-V: grounds online encoder z0 via symlog V/R/Pol + uncolluded GT-IDM


class ConvSpatialEncoder(nn.Module):
    """Lightweight Conv-Stem + 2-layer Spatial ViT mapping 64x64 RGB -> (B, 64, D)."""

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),   # 32x32
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, latent_dim, 3, stride=2, padding=1),  # 8x8
            nn.GroupNorm(16, latent_dim),
            nn.GELU(),
            nn.Conv2d(latent_dim, latent_dim, 3, padding=1),
        )
        self.pos = nn.Parameter(torch.randn(1, 64, latent_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=8,
            dim_feedforward=latent_dim * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.vit = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, 64, 64) in [0, 1] -> (B, 64, D)
        h = self.stem(x).flatten(2).transpose(1, 2)  # (B, 64, D)
        h = self.vit(h + self.pos)
        return self.out_norm(h)


class AdaLNSpatialBlock(nn.Module):
    """QK-Norm + tanh-bounded AdaLN block over 64 spatial tokens."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * 4, dim),
        )
        self.ada = nn.Sequential(nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)
        sc1, sc2 = 2.0 * torch.tanh(sc1), 2.0 * torch.tanh(sc2)
        g1, g2 = 2.0 * torch.tanh(g1), 2.0 * torch.tanh(g2)

        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + sh1.unsqueeze(1)
        qkv = self.qkv(h).reshape(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, d)
        x = x + g1.unsqueeze(1) * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + sh2.unsqueeze(1)
        return x + g2.unsqueeze(1) * self.mlp(h2)


class StopGradPixelProbe(nn.Module):
    """Diagnostic pixel decoder trained ONLY on z.detach() (zero gradient into JEPA!)."""

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_dim, 256, 3, padding=1),
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 16x16
            nn.Conv2d(256, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 32x32
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 64x64
            nn.Conv2d(64, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, 64, D) -> (B, 3, 64, 64)
        b, _, d = z.shape
        return self.net(z.transpose(1, 2).reshape(b, d, 8, 8))


class MicroJEPAWorldModel(nn.Module):
    """End-to-End Anti-Collapse Pixel JEPA + Latent Tree Planner."""

    def __init__(self, cfg: MicroJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.latent_dim
        self.encoder = ConvSpatialEncoder(latent_dim=d)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.action_emb = nn.Embedding(cfg.num_actions, d)
        self.pred_pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.blocks = nn.ModuleList([AdaLNSpatialBlock(d, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.pred_norm = nn.LayerNorm(d)
        self.pred_out = nn.Linear(d, d)
        nn.init.normal_(self.pred_out.weight, std=0.01)
        nn.init.zeros_(self.pred_out.bias)

        # Spatial-preserving 2D Conv bottleneck (8x8 -> 4x4 -> flat) so 2048 corners & Sokoban coords are preserved!
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(d, 64, kernel_size=3, stride=2, padding=1),  # 4x4x64 = 1024
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # Decoupled GT-IDM: (spatial(z_t), spatial(z_{t+1}), spatial(z_{t+1}-z_t)) -> action logits
        self.idm = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, cfg.num_actions),
        )

        # Policy & Value heads on spatial-preserving JEPA latents
        in_pol = d * 3 if cfg.goal_conditioned else d
        self.policy_head = nn.Sequential(
            nn.LayerNorm(in_pol),
            nn.Linear(in_pol, d),
            nn.GELU(),
            nn.Linear(d, cfg.num_actions),
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(in_pol),
            nn.Linear(in_pol, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        self.reward_head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

        # Stop-gradient visual probe (strictly diagnostic)
        self.pixel_probe = StopGradPixelProbe(latent_dim=d)

    @torch.no_grad()
    def update_ema(self) -> None:
        tau = self.cfg.ema_decay
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(x)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next spatial latent z_hat_{t+1} from (z_t, a_t)."""
        cond = self.action_emb(action)
        h = z + self.pred_pos
        for blk in self.blocks:
            h = blk(h, cond)
        delta = self.pred_out(self.pred_norm(h))
        return F.layer_norm(z + delta, (z.shape[-1],))

    def _pool(self, z: torch.Tensor) -> torch.Tensor:
        # Spatial-preserving 2D Conv encoding of (B, 64, D) -> (B, D)
        b, _, d = z.shape
        return self.spatial_proj(z.transpose(1, 2).reshape(b, d, 8, 8))

    def predict_value(self, z: torch.Tensor, z_goal: Optional[torch.Tensor] = None) -> torch.Tensor:
        pz = self._pool(z)
        if self.cfg.goal_conditioned and z_goal is not None:
            pg = self._pool(z_goal.expand(z.shape[0], -1, -1) if z_goal.shape[0] == 1 and z.shape[0] > 1 else z_goal)
            feat = torch.cat([pz, pg, pg - pz], dim=-1)
        else:
            feat = pz
        return self.value_head(feat).squeeze(-1)

    def predict_reward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self._pool(z), self.action_emb(action)], dim=-1)
        return self.reward_head(h).squeeze(-1)

    def predict_policy(self, z: torch.Tensor, z_goal: Optional[torch.Tensor] = None) -> torch.Tensor:
        pz = self._pool(z)
        if self.cfg.goal_conditioned and z_goal is not None:
            pg = self._pool(z_goal)
            feat = torch.cat([pz, pg, pg - pz], dim=-1)
        else:
            feat = pz
        return self.policy_head(feat)

    @staticmethod
    def vicreg_anti_collapse(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hybrid VICReg + SIGReg-style isotropic projection anti-collapse on encoder latents."""
        zf = z.float().reshape(-1, z.shape[-1])
        std = torch.sqrt(zf.var(dim=0, unbiased=False) + 1e-4)
        loss_var = F.relu(1.0 - std).mean()

        zc = zf - zf.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        loss_cov = (off_diag.pow(2).sum()) / zc.shape[1]

        # SIGReg-style random-slice 1D Gaussianity / kurtosis check (prevents heavy-tailed spikes)
        proj = torch.randn(zf.shape[-1], 32, device=zf.device) / (zf.shape[-1] ** 0.5)
        slices = zc @ proj  # (N, 32)
        m2 = slices.pow(2).mean(dim=0)
        m4 = slices.pow(4).mean(dim=0)
        loss_sig = ((m2 - 1.0).pow(2).mean() + 0.05 * (m4 - 3.0).pow(2).mean()) * 0.2
        return loss_var + loss_sig, loss_cov

    def compute_loss(
        self,
        x_seq: torch.Tensor,
        a_seq: torch.Tensor,
        r_seq: torch.Tensor,
        v_target: torch.Tensor,
        x_goal: Optional[torch.Tensor] = None,
        is_expert: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        x_seq: (B, 3, 3, 64, 64) -> (x_t, x_{t+1}, x_{t+2})
        a_seq: (B, 2)            -> (a_t, a_{t+1})
        r_seq: (B, 2)            -> (r_t, r_{t+1})
        v_target: (B, 3)         -> value targets for (x_t, x_{t+1}, x_{t+2})
        """
        b = x_seq.shape[0]
        z0 = self.encode(x_seq[:, 0])
        with torch.no_grad():
            z1_t = self.encode_target(x_seq[:, 1])
            z2_t = self.encode_target(x_seq[:, 2])
            zg_t = self.encode_target(x_goal) if x_goal is not None else None

        # 1. JEPA 1-step & 2-step autoregressive latent prediction
        z1_p = self.predict_next(z0, a_seq[:, 0])
        z2_p = self.predict_next(z1_p, a_seq[:, 1])
        loss_jepa = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())

        # 2. VICReg Variance + Covariance Anti-Collapse on online encoder z0
        loss_var, loss_cov = self.vicreg_anti_collapse(z0)

        # 3. Delta-Vector Cosine Loss (kills static-background copy!)
        d_pred = z1_p.float() - z0.float().detach()
        d_true = z1_t.float() - z0.float().detach()
        active = (d_true.norm(dim=-1) > 0.05).float()
        loss_dcos = ((1.0 - F.cosine_similarity(d_pred, d_true, dim=-1, eps=1e-6)) * active).sum() / active.sum().clamp(min=1.0)

        # 4. Counterfactual Action Margin Loss (true action must beat wrong action!)
        a_wrong = (a_seq[:, 0] + torch.randint(1, self.cfg.num_actions, (b,), device=a_seq.device)) % self.cfg.num_actions
        z1_cf = self.predict_next(z0.detach(), a_wrong)
        err_true = (z1_p.float() - z1_t.float()).abs().mean(dim=(1, 2))
        err_cf = (z1_cf.float() - z1_t.float()).abs().mean(dim=(1, 2))
        loss_cf = F.relu(err_true - err_cf + 0.06).mean()

        # 5. Decoupled GT-IDM: predictor z1_p NEVER enters IDM (zero steganographic collusion!).
        # In v0.3 JEPA-V (task_grounded=True), online z0 receives gentle task gradients (GT-IDM / Policy / Symlog V & R)
        # so tiny low-pixel-area objects (4px Breakout ball, Snake apple, Minecraft diamond ore) are never discarded!
        z0_head = z0 if self.cfg.task_grounded else z0.detach()
        z1_d = z1_t.detach()
        p0, p1 = self._pool(z0_head), self._pool(z1_d)
        idm_feat = torch.cat([p0, p1, p1 - p0], dim=-1)
        loss_idm = F.cross_entropy(self.idm(idm_feat), a_seq[:, 0])

        # 6. Policy (masked to expert actions only!), Reward & Goal-Conditioned Value Heads
        zg_d = zg_t.detach() if zg_t is not None else None
        pol_logits = self.predict_policy(z0_head, zg_d)
        if is_expert is not None and is_expert.any():
            loss_pol = F.cross_entropy(pol_logits[is_expert], a_seq[:, 0][is_expert])
        else:
            loss_pol = F.cross_entropy(pol_logits, a_seq[:, 0])

        if self.cfg.task_grounded:
            # DreamerV3-style symlog compression stabilizes volatile multi-step returns across games
            r_tgt = torch.sign(r_seq[:, 0].float()) * torch.log1p(r_seq[:, 0].float().abs())
            v0_tgt = torch.sign(v_target[:, 0].float()) * torch.log1p(v_target[:, 0].float().abs())
            v1_tgt = torch.sign(v_target[:, 1].float()) * torch.log1p(v_target[:, 1].float().abs())
        else:
            r_tgt = r_seq[:, 0].float()
            v0_tgt = v_target[:, 0].float()
            v1_tgt = v_target[:, 1].float()

        loss_rew = F.smooth_l1_loss(self.predict_reward(z0_head, a_seq[:, 0]).float(), r_tgt)
        loss_val = (
            F.smooth_l1_loss(self.predict_value(z0_head, zg_d).float(), v0_tgt)
            + F.smooth_l1_loss(self.predict_value(z1_d, zg_d).float(), v1_tgt)
        ) * 0.5

        # 7. Stop-Gradient Mind's Eye Pixel Probe (ZERO gradient into encoder!)
        x0_rec = self.pixel_probe(z0.detach())
        loss_probe = F.l1_loss(x0_rec.float(), x_seq[:, 0].float()) + 0.5 * F.mse_loss(x0_rec.float(), x_seq[:, 0].float())

        total = (
            2.0 * loss_jepa
            + 0.25 * loss_var
            + 0.04 * loss_cov
            + 0.35 * loss_dcos
            + 0.35 * loss_cf
            + 0.5 * loss_idm
            + 0.8 * loss_pol
            + 0.3 * loss_rew
            + 0.5 * loss_val
            + 1.0 * loss_probe
        )
        metrics = {
            "tot": float(total.detach().item()),
            "jepa": float(loss_jepa.detach().item()),
            "var": float(loss_var.detach().item()),
            "cf": float(loss_cf.detach().item()),
            "idm": float(loss_idm.detach().item()),
            "pol": float(loss_pol.detach().item()),
            "probe": float(loss_probe.detach().item()),
        }
        return total, metrics

    @torch.no_grad()
    def plan_value_tree(self, z0: torch.Tensor, depth: int = 3, gamma: float = 0.95) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """Exhaustive parallel GPU latent tree search for 2048 (depth=3 -> 64 branches in 1 batch!)."""
        n_a = self.cfg.num_actions
        device = z0.device
        a1 = torch.arange(n_a, device=device)
        z0_exp = z0.expand(n_a, -1, -1)
        r1 = self.predict_reward(z0_exp, a1)
        z1 = self.predict_next(z0_exp, a1)

        if depth == 1:
            scores = r1 + gamma * self.predict_value(z1)
            best = int(scores.argmax().item())
            return best, scores, z1[best : best + 1]

        # Depth 2 (16 branches)
        z1_exp = z1.repeat_interleave(n_a, dim=0)
        a2 = a1.repeat(n_a)
        r2 = self.predict_reward(z1_exp, a2)
        z2 = self.predict_next(z1_exp, a2)

        if depth == 2:
            v2 = self.predict_value(z2)
            q2 = (r2 + gamma * v2).view(n_a, n_a).max(dim=1).values
            scores = r1 + gamma * q2
        else:
            # Depth 3 (64 parallel branches in 1 vectorized GPU batch!)
            z2_exp = z2.repeat_interleave(n_a, dim=0)
            a3 = a1.repeat(n_a * n_a)
            r3 = self.predict_reward(z2_exp, a3)
            z3 = self.predict_next(z2_exp, a3)
            v3 = self.predict_value(z3)
            q3 = (r3 + gamma * v3).view(n_a * n_a, n_a).max(dim=1).values
            q2 = (r2 + gamma * q3).view(n_a, n_a).max(dim=1).values
            scores = r1 + gamma * q2

        # Fuse 3-step JEPA latent value tree with spatial JEPA policy prior
        pol_logp = F.log_softmax(self.predict_policy(z0)[0], dim=-1)
        combined = 0.85 * scores + 0.65 * pol_logp
        best = int(combined.argmax().item())
        return best, combined, z1[best : best + 1]

    @torch.no_grad()
    def plan_goal_beam(
        self,
        z0: torch.Tensor,
        z_goal: torch.Tensor,
        depth: int = 3,
        beam_width: int = 24,
    ) -> Tuple[List[int], float, torch.Tensor]:
        """Pure JEPA Multi-Step Latent Beam Search toward target visual goal z_goal (ARC-AGI & Sokoban)."""
        n_a = self.cfg.num_actions
        device = z0.device
        beam_z = z0  # (B_cur, 64, D)
        beam_paths: List[List[int]] = [[]]
        best_dist = float("inf")
        best_path: List[int] = [0]
        best_z1 = z0

        first_step_z = None
        for d_idx in range(depth):
            b_cur = beam_z.shape[0]
            z_exp = beam_z.repeat_interleave(n_a, dim=0)
            acts = torch.arange(n_a, device=device).repeat(b_cur)
            z_nxt = self.predict_next(z_exp, acts)
            if d_idx == 0:
                first_step_z = z_nxt  # (n_a, 64, D)

            dists = (z_nxt.float() - z_goal.float().expand_as(z_nxt)).abs().mean(dim=(1, 2))
            cand_paths = [beam_paths[i] + [a] for i in range(b_cur) for a in range(n_a)]

            min_val, min_i = dists.min(dim=0)
            if float(min_val.item()) < best_dist:
                best_dist = float(min_val.item())
                best_path = cand_paths[int(min_i.item())]
                best_z1 = first_step_z[best_path[0] : best_path[0] + 1]

            k = min(beam_width, z_nxt.shape[0])
            top_idx = torch.topk(dists, k=k, largest=False).indices
            beam_z = z_nxt[top_idx]
            beam_paths = [cand_paths[int(i.item())] for i in top_idx]

        return best_path, best_dist, best_z1

    @torch.no_grad()
    def plan_goal_ltt_astar(
        self,
        z0: torch.Tensor,
        z_goal: torch.Tensor,
        max_depth: int = 5,
        beam_width: int = 32,
        dedup_cos: float = 0.988,
        w_val: float = 0.15,
        w_pol: float = 0.04,
        early_exit_l1: float = 0.115,
    ) -> Tuple[List[int], float, torch.Tensor, Dict[str, float]]:
        """v0.3 Innovation: Policy/Value-Guided Latent A* with Latent Transposition Table (LTT).

        Addresses the 80% fixed-width beam-pruning bottleneck diagnosed in v0.2:
          1. Latent Transposition Table (LTT): collapses semantically equivalent latent states
             (cycles like UP->DOWN, FLIP_H^2, wall bumps, and dihedral symmetries like ROT90^2 == FLIP_H*FLIP_V)
             via fast batched GPU cosine similarity (cos > dedup_cos), freeing frontier capacity for deeper horizons.
          2. Dual-Heuristic Frontier Priority: combines goal L1 proximity with learned value-to-go V(z, z_g)
             and policy log-prior so non-monotonic intermediate moves are not prematurely pruned.
          3. Adaptive Energy-Gated Early Exit: stops immediately once L1(z_pred, z_goal) < early_exit_l1.
        """
        n_a = self.cfg.num_actions
        device = z0.device
        beam_z = z0  # (B_cur, 64, D)
        beam_paths: List[List[int]] = [[]]
        beam_logp = torch.zeros(1, device=device, dtype=torch.float32)

        visited_u = F.normalize(z0.float().flatten(1), dim=-1)  # (N_vis, 64*D)
        best_dist = float("inf")
        best_path: List[int] = [0]
        best_z1 = z0
        first_step_z = None

        total_expanded = 0
        total_pruned_ltt = 0
        steps_used = 0
        early_exited = False

        for d_idx in range(max_depth):
            steps_used = d_idx + 1
            b_cur = beam_z.shape[0]

            # Policy prior over parent frontier for guided A* / PUCT priority
            if w_pol > 0.0:
                zg_b = z_goal.expand(b_cur, -1, -1)
                step_logp = F.log_softmax(self.predict_policy(beam_z, zg_b).float(), dim=-1)  # (b_cur, n_a)
                cand_logp = (beam_logp.unsqueeze(1) + step_logp).reshape(-1)
            else:
                cand_logp = torch.zeros(b_cur * n_a, device=device, dtype=torch.float32)

            z_exp = beam_z.repeat_interleave(n_a, dim=0)
            acts = torch.arange(n_a, device=device).repeat(b_cur)
            z_nxt = self.predict_next(z_exp, acts)
            if d_idx == 0:
                first_step_z = z_nxt

            n_cand = z_nxt.shape[0]
            total_expanded += n_cand
            dists = (z_nxt.float() - z_goal.float().expand_as(z_nxt)).abs().mean(dim=(1, 2))
            cand_paths = [beam_paths[i] + [a] for i in range(b_cur) for a in range(n_a)]

            min_val, min_i = dists.min(dim=0)
            if float(min_val.item()) < best_dist:
                best_dist = float(min_val.item())
                best_path = cand_paths[int(min_i.item())]
                best_z1 = first_step_z[best_path[0] : best_path[0] + 1]

            if best_dist < early_exit_l1:
                early_exited = True
                break
            if d_idx == max_depth - 1:
                break

            # Dual-heuristic priority (higher is better): goal proximity + value-to-go + policy prior
            prio = -dists
            if w_val > 0.0:
                vals = self.predict_value(z_nxt, z_goal).float()
                prio = prio + w_val * vals
            if w_pol > 0.0:
                prio = prio + (w_pol / float(d_idx + 1)) * cand_logp

            # Latent Transposition Table (LTT) deduplication against shallower visited states
            u_nxt = F.normalize(z_nxt.float().flatten(1), dim=-1)
            if dedup_cos < 0.9999:
                max_prev_sim = (u_nxt @ visited_u.T).max(dim=1).values
                novel_mask = max_prev_sim <= dedup_cos
                if novel_mask.any():
                    novel_idx = torch.nonzero(novel_mask, as_tuple=False).squeeze(-1)
                    total_pruned_ltt += int(n_cand - novel_idx.numel())
                else:
                    novel_idx = torch.arange(n_cand, device=device)
            else:
                novel_idx = torch.arange(n_cand, device=device)

            # Sort novel states by priority and deduplicate intra-level symmetries in ONE zero-sync GPU op!
            order = novel_idx[torch.argsort(prio[novel_idx], descending=True)]
            if dedup_cos < 0.9999 and order.numel() > 1:
                pool_idx = order[: min(order.numel(), max(beam_width * 4, 128))]
                u_pool = u_nxt[pool_idx]
                sim_mat = u_pool @ u_pool.T
                dup_by_higher = torch.triu(sim_mat > dedup_cos, diagonal=1).any(dim=0)
                unique_pool = pool_idx[~dup_by_higher]
                total_pruned_ltt += int(pool_idx.numel() - unique_pool.numel())
                kept_idx = unique_pool[:beam_width] if unique_pool.numel() > 0 else order[:beam_width]
            else:
                kept_idx = order[: min(beam_width, order.numel())]

            beam_z = z_nxt[kept_idx]
            beam_paths = [cand_paths[int(i.item())] for i in kept_idx]
            beam_logp = cand_logp[kept_idx]
            # Keep LTT table compact (max 512 entries)
            visited_u = torch.cat([visited_u, u_nxt[kept_idx]], dim=0)[-512:]

        stats = {
            "steps_used": float(steps_used),
            "early_exited": float(early_exited),
            "total_expanded": float(total_expanded),
            "dedup_pruned_pct": round(100.0 * total_pruned_ltt / max(1, total_expanded), 1),
        }
        return best_path, best_dist, best_z1, stats

    @torch.no_grad()
    def plan_value_expectimax(
        self,
        z0: torch.Tensor,
        depth: int = 4,
        gamma: float = 0.95,
        soft_mix: float = 0.35,
        noop_cos: float = 0.994,
        pol_weight: float = 0.55,
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """v0.3 Innovation: Depth-4 Vectorized Soft-Expectimax with Latent No-Op Rejection.

        Improves stochastic planning (2048, MiniCraft3D, Snake, Breakout):
          1. Latent No-Op Rejection: penalizes actions where cos(z1, z0) > noop_cos (blocked walls / dead moves).
          2. Risk-Averse Soft-Expectimax Backup: blends optimistic max with softmax-weighted expectation across
             stochastic future branches to reduce overestimation under random spawns or partial observability.
          3. Vectorized Depth-4 GPU Tree (up to 256 parallel leaves in one batched pass on H200!).
        """
        n_a = self.cfg.num_actions
        device = z0.device
        a1 = torch.arange(n_a, device=device)
        z0_exp = z0.expand(n_a, -1, -1)
        r1 = self.predict_reward(z0_exp, a1).float()
        z1 = self.predict_next(z0_exp, a1)

        # Latent No-Op Detection: check if action produces virtually zero state transition
        u0 = F.normalize(z0.float().flatten(1), dim=-1)
        u1 = F.normalize(z1.float().flatten(1), dim=-1)
        sim_noop = (u1 * u0).sum(dim=-1)  # (n_a,)
        noop_penalty = torch.where(sim_noop > noop_cos, torch.full_like(r1, -50.0), torch.zeros_like(r1))
        # Guard: if ALL actions look stationary (e.g. near-uniform start), skip penalty
        if (sim_noop > noop_cos).all():
            noop_penalty.zero_()

        def _backup(q_mat: torch.Tensor) -> torch.Tensor:
            # q_mat: (..., n_a) -> blend max with softmax expectation (risk-averse Expectimax!)
            q_max = q_mat.max(dim=-1).values
            if soft_mix <= 0.0:
                return q_max
            w = F.softmax(q_mat * 1.5, dim=-1)
            q_soft = (w * q_mat).sum(dim=-1)
            return (1.0 - soft_mix) * q_max + soft_mix * q_soft

        if depth == 1:
            q_scores = r1 + gamma * self.predict_value(z1).float()
        else:
            # Depth 2 (n_a^2)
            z1_exp = z1.repeat_interleave(n_a, dim=0)
            a2 = a1.repeat(n_a)
            r2 = self.predict_reward(z1_exp, a2).float()
            z2 = self.predict_next(z1_exp, a2)
            if depth == 2:
                v2 = self.predict_value(z2).float()
                q2 = _backup((r2 + gamma * v2).view(n_a, n_a))
                q_scores = r1 + gamma * q2
            elif depth == 3 or n_a > 5:
                # Depth 3 (e.g. 4^3 = 64 or 8^2 * top_k for larger action spaces!)
                if n_a <= 5:
                    z2_exp = z2.repeat_interleave(n_a, dim=0)
                    a3 = a1.repeat(n_a * n_a)
                    r3 = self.predict_reward(z2_exp, a3).float()
                    z3 = self.predict_next(z2_exp, a3)
                    v3 = self.predict_value(z3).float()
                    q3 = _backup((r3 + gamma * v3).view(n_a * n_a, n_a))
                    q2 = _backup((r2 + gamma * q3).view(n_a, n_a))
                    q_scores = r1 + gamma * q2
                else:
                    # For larger action games (e.g., 8-action MiniCraft3D), prune depth-2 to top-4 per root action -> 32*8=256!
                    v2_est = (r2 + gamma * self.predict_value(z2).float()).view(n_a, n_a)
                    k_b = min(4, n_a)
                    top_sub = torch.topk(v2_est, k=k_b, dim=1).indices  # (n_a, k_b)
                    flat_idx = (torch.arange(n_a, device=device).unsqueeze(1) * n_a + top_sub).reshape(-1)
                    z2_k = z2[flat_idx]
                    r2_k = r2[flat_idx]
                    z2_exp = z2_k.repeat_interleave(n_a, dim=0)
                    a3 = a1.repeat(n_a * k_b)
                    r3 = self.predict_reward(z2_exp, a3).float()
                    z3 = self.predict_next(z2_exp, a3)
                    v3 = self.predict_value(z3).float()
                    q3 = _backup((r3 + gamma * v3).view(n_a * k_b, n_a))
                    q2 = _backup((r2_k + gamma * q3).view(n_a, k_b))
                    q_scores = r1 + gamma * q2
            else:
                # Depth 4 (n_a <= 4 -> 64 -> 256 leaves in ONE single GPU batch!)
                z2_exp = z2.repeat_interleave(n_a, dim=0)
                a3 = a1.repeat(n_a * n_a)
                r3 = self.predict_reward(z2_exp, a3).float()
                z3 = self.predict_next(z2_exp, a3)

                z3_exp = z3.repeat_interleave(n_a, dim=0)
                a4 = a1.repeat(n_a * n_a * n_a)
                r4 = self.predict_reward(z3_exp, a4).float()
                z4 = self.predict_next(z3_exp, a4)
                v4 = self.predict_value(z4).float()

                q4 = _backup((r4 + gamma * v4).view(n_a * n_a * n_a, n_a))
                q3 = _backup((r3 + gamma * q4).view(n_a * n_a, n_a))
                q2 = _backup((r2 + gamma * q3).view(n_a, n_a))
                q_scores = r1 + gamma * q2

        pol_logp = F.log_softmax(self.predict_policy(z0)[0].float(), dim=-1)
        combined = 0.88 * q_scores + pol_weight * pol_logp + noop_penalty
        best = int(combined.argmax().item())
        return best, combined, z1[best : best + 1]
