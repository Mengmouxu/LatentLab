"""Real-time Skydive desktop execution runtime powered by LatentDive JEPA."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Deque, Optional

import torch

from latentdive.adapters.actions import Domain
from latentdive.models.predictor import LatentDiveWorldModel
from latentdive.planner.mppi import LatentMPPIPlanner


class CUAEvent(IntEnum):
    MOVE = 0
    LEFT_CLICK = 1
    RIGHT_CLICK = 2
    DOUBLE_CLICK = 3
    DRAG = 4
    KEY_PRESS = 5


@dataclass
class SkydiveAction:
    x_norm: float
    y_norm: float
    scroll_dx: float
    scroll_dy: float
    event: CUAEvent
    key_id: int
    latency_ms: float
    mode: str
    requires_approval: bool = False


class SkydiveRuntime:
    """Streaming real-time CUA controller with instant human-yield and safety gates."""

    def __init__(
        self,
        model: LatentDiveWorldModel,
        mode: str = "reactive",
        mppi_samples: int = 128,
        mppi_horizon: int = 4,
    ) -> None:
        self.model = model
        self.mode = mode
        self.planner = LatentMPPIPlanner(
            model, num_samples=mppi_samples, horizon=mppi_horizon, iterations=2
        )
        self.ctx_buffer: Deque[torch.Tensor] = deque(maxlen=model.cfg.context_frames)
        self.yielded_to_human: bool = False

    def reset(self) -> None:
        self.ctx_buffer.clear()
        self.yielded_to_human = False

    def notify_human_input(self) -> None:
        """Desktop-yield safety hook: human mouse/keyboard immediately halts execution."""
        self.yielded_to_human = True

    @torch.no_grad()
    def step(
        self,
        z_curr: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> Optional[SkydiveAction]:
        """Produce next desktop action from current spatial latent z_curr (1, 1, S, D)."""
        if self.yielded_to_human:
            return None

        self.ctx_buffer.append(z_curr)
        t0 = time.perf_counter()

        if self.mode == "mppi" and len(self.ctx_buffer) >= 1:
            z_ctx = torch.cat(list(self.ctx_buffer), dim=1)
            act_cont, _ = self.planner.plan_continuous(
                z_ctx, z_goal, Domain.CUA, action_dim=4, action_low=0.0, action_high=1.0
            )
            pol = self.model.predict_policy(z_curr, z_goal)
            evt_id = int(pol["cua_event_logits"].argmax(dim=-1).item())
            key_id = int(pol["cua_key_logits"].argmax(dim=-1).item())
            cont = act_cont.float().cpu().tolist()
        else:
            pol = self.model.predict_policy(z_curr, z_goal)
            cont = pol["cua_cont"][0, 0].float().clamp(0.0, 1.0).cpu().tolist()
            evt_id = int(pol["cua_event_logits"][0, 0].argmax(dim=-1).item())
            key_id = int(pol["cua_key_logits"][0, 0].argmax(dim=-1).item())

        latency_ms = (time.perf_counter() - t0) * 1000.0
        event = CUAEvent(evt_id % len(CUAEvent))
        # High-authority actions (key press / drag) can be gated by caller approval UI
        requires_approval = event in (CUAEvent.KEY_PRESS, CUAEvent.DRAG)

        return SkydiveAction(
            x_norm=float(cont[0]),
            y_norm=float(cont[1]),
            scroll_dx=float(cont[2]),
            scroll_dy=float(cont[3]),
            event=event,
            key_id=key_id,
            latency_ms=latency_ms,
            mode=self.mode,
            requires_approval=requires_approval,
        )
