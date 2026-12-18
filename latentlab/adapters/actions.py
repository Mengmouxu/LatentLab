"""Unified cross-embodiment action adapters for Robotics, Gaming, and CUA (Skydive)."""

from __future__ import annotations

from enum import IntEnum
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_CONT_DIM = 9


class Domain(IntEnum):
    ROBO = 0
    GAMING = 1
    CUA = 2


class UnifiedActionAdapter(nn.Module):
    """Maps domain-specific actions into a shared d_model token space and decodes back.

    Unified raw action representation (for batching mixed domains cleanly):
      - continuous: (B, T, 9)
          * ROBO:   7-DoF (dx, dy, dz, droll, dpitch, dyaw, gripper, 0, 0)
          * GAMING: 9-dim real ViZDoom action vector (multi-key + turn delta)
          * CUA:    (x_norm, y_norm, scroll_dx, scroll_dy, 0, 0, 0, 0, 0)
      - discrete_primary: (B, T) long
          * ROBO:   0 (unused)
          * GAMING: quantized composite button/maneuver class in [0, game_num_actions)
          * CUA:    event_type in [0..5] (move/wait, click, scroll, type, open/select, back)
      - discrete_secondary: (B, T) long
          * CUA:    key_id / semantic bucket in [0, cua_num_keys)
          * others: 0
    """

    def __init__(
        self,
        d_model: int = 1024,
        robo_action_dim: int = 7,
        game_cont_dim: int = 9,
        game_num_actions: int = 18,
        cua_num_events: int = 6,
        cua_num_keys: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.robo_action_dim = robo_action_dim
        self.game_cont_dim = game_cont_dim
        self.game_num_actions = game_num_actions
        self.cua_num_events = cua_num_events
        self.cua_num_keys = cua_num_keys

        self.domain_embed = nn.Embedding(len(Domain), d_model)

        # Domain-specific encoders -> d_model
        self.robo_enc = nn.Sequential(
            nn.Linear(robo_action_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.game_cont_enc = nn.Sequential(
            nn.Linear(game_cont_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.game_enc = nn.Embedding(game_num_actions, d_model)
        self.cua_cont_enc = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cua_event_enc = nn.Embedding(cua_num_events, d_model)
        self.cua_key_enc = nn.Embedding(cua_num_keys, d_model)

        # Domain-specific decoders (used by both IDM head and Reactive Policy head)
        self.robo_dec = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, robo_action_dim),
        )
        self.game_cont_dec = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, game_cont_dim),
        )
        self.game_dec = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, game_num_actions),
        )
        self.cua_cont_dec = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 4),
        )
        self.cua_event_dec = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, cua_num_events),
        )
        self.cua_key_dec = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, cua_num_keys),
        )

    def encode(
        self,
        domain_ids: torch.Tensor,
        action_cont: torch.Tensor,
        action_disc1: torch.Tensor,
        action_disc2: torch.Tensor,
    ) -> torch.Tensor:
        """Encode mixed-domain actions to (B, T, d_model)."""
        b, t = action_disc1.shape
        dom = domain_ids.view(b, 1).expand(b, t)
        dom_emb = self.domain_embed(dom)

        robo_tok = self.robo_enc(action_cont[..., : self.robo_action_dim])
        game_tok = self.game_cont_enc(action_cont[..., : self.game_cont_dim]) + self.game_enc(
            action_disc1.clamp(0, self.game_num_actions - 1)
        )
        cua_tok = (
            self.cua_cont_enc(action_cont[..., :4])
            + self.cua_event_enc(action_disc1.clamp(0, self.cua_num_events - 1))
            + self.cua_key_enc(action_disc2.clamp(0, self.cua_num_keys - 1))
        )

        is_robo = (dom == int(Domain.ROBO)).unsqueeze(-1)
        is_game = (dom == int(Domain.GAMING)).unsqueeze(-1)
        act_tok = torch.where(is_robo, robo_tok, torch.where(is_game, game_tok, cua_tok))
        return act_tok + dom_emb

    def decode(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Decode hidden state h (..., d_model) into all domain heads."""
        return {
            "robo_cont": self.robo_dec(h),
            "game_cont": self.game_cont_dec(h),
            "game_logits": self.game_dec(h),
            "cua_cont": self.cua_cont_dec(h),
            "cua_event_logits": self.cua_event_dec(h),
            "cua_key_logits": self.cua_key_dec(h),
        }

    def action_loss(
        self,
        preds: Dict[str, torch.Tensor],
        domain_ids: torch.Tensor,
        action_cont: torch.Tensor,
        action_disc1: torch.Tensor,
        action_disc2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked per-domain supervised action loss (used for IDM and Policy)."""
        b, t = action_disc1.shape
        dom = domain_ids.view(b, 1).expand(b, t)
        total_loss = action_cont.new_tensor(0.0)
        active_domains = 0

        robo_mask = dom == int(Domain.ROBO)
        if robo_mask.any():
            loss_robo = F.smooth_l1_loss(
                preds["robo_cont"][robo_mask],
                action_cont[..., : self.robo_action_dim][robo_mask],
            )
            total_loss = total_loss + loss_robo
            active_domains += 1

        game_mask = dom == int(Domain.GAMING)
        if game_mask.any():
            loss_game_cont = F.smooth_l1_loss(
                preds["game_cont"][game_mask],
                action_cont[..., : self.game_cont_dim][game_mask],
            )
            loss_game_cls = F.cross_entropy(
                preds["game_logits"][game_mask],
                action_disc1[game_mask].clamp(0, self.game_num_actions - 1),
            )
            total_loss = total_loss + loss_game_cont + 0.5 * loss_game_cls
            active_domains += 1

        cua_mask = dom == int(Domain.CUA)
        if cua_mask.any():
            loss_cua_cont = F.smooth_l1_loss(
                preds["cua_cont"][cua_mask],
                action_cont[..., :4][cua_mask],
            )
            loss_cua_evt = F.cross_entropy(
                preds["cua_event_logits"][cua_mask],
                action_disc1[cua_mask].clamp(0, self.cua_num_events - 1),
            )
            loss_cua_key = F.cross_entropy(
                preds["cua_key_logits"][cua_mask],
                action_disc2[cua_mask].clamp(0, self.cua_num_keys - 1),
            )
            total_loss = total_loss + 2.0 * loss_cua_cont + loss_cua_evt + 0.25 * loss_cua_key
            active_domains += 1

        return total_loss / max(1, active_domains)
