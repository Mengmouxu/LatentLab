"""GPU-parallel Latent MPPI / CEM planner for JEPA action-conditioned rollouts."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from latentdive.adapters.actions import Domain
from latentdive.models.predictor import LatentDiveWorldModel, normalize_latents


class LatentMPPIPlanner:
    """Samples K candidate action trajectories in parallel on GPU and scores them in latent space."""

    def __init__(
        self,
        model: LatentDiveWorldModel,
        num_samples: int = 128,
        horizon: int = 4,
        iterations: int = 3,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.num_samples = num_samples
        self.horizon = horizon
        self.iterations = iterations
        self.temperature = temperature

    @torch.no_grad()
    def plan_continuous(
        self,
        z_ctx: torch.Tensor,
        z_goal: torch.Tensor,
        domain: Domain,
        action_dim: int = 7,
        action_low: float = -1.0,
        action_high: float = 1.0,
    ) -> Tuple[torch.Tensor, float]:
        """Plan continuous action sequence for Robotics (7-DoF) or CUA cursor (x, y, scroll).

        z_ctx:  (1, T_ctx, S, D)
        z_goal: (1, 1, S, D)
        returns: (best_first_action (action_dim,), best_latent_l1_cost)
        """
        device = z_ctx.device
        dtype = z_ctx.dtype
        t_ctx = z_ctx.shape[1]
        k = self.num_samples
        h = self.horizon

        mean = torch.zeros(h, action_dim, device=device, dtype=torch.float32)
        std = torch.full((h, action_dim), 0.5 * (action_high - action_low), device=device)

        z_ctx_k = normalize_latents(z_ctx).expand(k, -1, -1, -1)
        z_goal_k = normalize_latents(z_goal).expand(k, 1, -1, -1)
        dom_k = torch.full((k,), int(domain), device=device, dtype=torch.long)

        # Zero padding for context transition actions (T_ctx - 1)
        ctx_pad_cont = torch.zeros(k, max(0, t_ctx - 1), 9, device=device, dtype=dtype)
        d1_zero = torch.zeros(k, max(0, t_ctx - 1) + h, device=device, dtype=torch.long)
        d2_zero = torch.zeros(k, max(0, t_ctx - 1) + h, device=device, dtype=torch.long)

        best_cost = float("inf")
        best_action = mean[0].clone()

        for _ in range(self.iterations):
            eps = torch.randn(k, h, action_dim, device=device)
            samples = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(action_low, action_high)

            # Pad to 7-dim unified continuous tensor
            cand_cont = torch.zeros(k, h, 9, device=device, dtype=dtype)
            cand_cont[..., :action_dim] = samples.to(dtype)
            full_cont = torch.cat([ctx_pad_cont, cand_cont], dim=1)

            z_future = self.model.rollout(z_ctx_k, dom_k, full_cont, d1_zero, d2_zero, horizon=h)
            costs = F.l1_loss(z_future[:, -1:], z_goal_k, reduction="none").mean(dim=(1, 2, 3))

            min_val, min_idx = costs.min(dim=0)
            if float(min_val.item()) < best_cost:
                best_cost = float(min_val.item())
                best_action = samples[min_idx, 0].clone()

            # MPPI softmax weighting
            weights = F.softmax(-(costs.float() - min_val.float()) / self.temperature, dim=0)
            mean = (weights.view(k, 1, 1) * samples).sum(dim=0)
            var = (weights.view(k, 1, 1) * (samples - mean.unsqueeze(0)) ** 2).sum(dim=0)
            std = var.sqrt().clamp(min=0.05)

        return best_action, best_cost

    @torch.no_grad()
    def plan_discrete(
        self,
        z_ctx: torch.Tensor,
        z_goal: torch.Tensor,
        domain: Domain,
        num_actions: int = 18,
    ) -> Tuple[int, float]:
        """Plan discrete action sequence for Gaming via parallel latent shooting."""
        device = z_ctx.device
        dtype = z_ctx.dtype
        t_ctx = z_ctx.shape[1]
        k = self.num_samples
        h = self.horizon

        z_ctx_k = normalize_latents(z_ctx).expand(k, -1, -1, -1)
        z_goal_k = normalize_latents(z_goal).expand(k, 1, -1, -1)
        dom_k = torch.full((k,), int(domain), device=device, dtype=torch.long)

        full_cont = torch.zeros(k, max(0, t_ctx - 1) + h, 9, device=device, dtype=dtype)
        ctx_d1 = torch.zeros(k, max(0, t_ctx - 1), device=device, dtype=torch.long)
        cand_d1 = torch.randint(0, num_actions, (k, h), device=device, dtype=torch.long)
        full_d1 = torch.cat([ctx_d1, cand_d1], dim=1)
        full_d2 = torch.zeros_like(full_d1)

        z_future = self.model.rollout(z_ctx_k, dom_k, full_cont, full_d1, full_d2, horizon=h)
        costs = F.l1_loss(z_future[:, -1:], z_goal_k, reduction="none").mean(dim=(1, 2, 3))
        min_val, min_idx = costs.min(dim=0)
        return int(cand_d1[min_idx, 0].item()), float(min_val.item())
