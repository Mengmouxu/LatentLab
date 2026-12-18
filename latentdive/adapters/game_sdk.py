"""Universal Game Adapter SDK & Real-Time JEPA Game Controller for LatentDive v0.3.

Provides a clean, dependency-light interface so ANY visual game (Gymnasium, Atari ALE,
ViZDoom, Procgen, Minecraft/MineRL/MineDojo, or built-in pure-Python pixel games) plugs
directly into MicroJEPA (LatentAStar-LTT / LatentExpectimax) or Macro 321M V-JEPA 2!
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from latentdive.models.micro_jepa import MicroJEPAWorldModel


@dataclass
class GameStepResult:
    obs_rgb: np.ndarray          # (H, W, 3) uint8
    reward: float
    done: bool
    info: Dict[str, Any]


@dataclass
class ControlTelemetry:
    action: int
    action_name: str
    latency_ms: float
    q_scores: List[float]
    planner: str
    extra: Dict[str, float]


class BaseGameEnv(ABC):
    """Standard visual game protocol for LatentDive closed-loop training & inference."""

    name: str = "base_game"
    action_names: List[str] = []

    @property
    def num_actions(self) -> int:
        return len(self.action_names)

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset episode and return initial RGB observation (H, W, 3) uint8."""

    @abstractmethod
    def step(self, action: int) -> GameStepResult:
        """Advance environment by one discrete action and return GameStepResult."""

    @abstractmethod
    def render_rgb(self, size: int = 64) -> np.ndarray:
        """Render current state at requested square RGB resolution."""


class GymnasiumGameBridge(BaseGameEnv):
    """Zero-boilerplate wrapper for any Gymnasium / Atari ALE / Procgen / ViZDoom env.

    Usage:
        import gymnasium as gym
        env = GymnasiumGameBridge(gym.make("ALE/Breakout-v5", render_mode="rgb_array"), obs_size=64)
        agent = UniversalJEPAGameAgent(micro_jepa_model)
        obs = env.reset(seed=0)
        act, tel = agent.act(obs)
    """

    def __init__(
        self,
        gym_env: Any,
        obs_size: int = 64,
        frame_skip: int = 1,
        action_names: Optional[List[str]] = None,
        name: Optional[str] = None,
    ) -> None:
        self.env = gym_env
        self.obs_size = obs_size
        self.frame_skip = max(1, frame_skip)
        self.name = name or str(getattr(getattr(gym_env, "spec", None), "id", "gymnasium_env"))
        n_act = int(getattr(gym_env.action_space, "n", 4))
        self.action_names = action_names or [f"ACT_{i}" for i in range(n_act)]
        self._last_rgb: np.ndarray = np.zeros((obs_size, obs_size, 3), dtype=np.uint8)

    def _extract_rgb(self, obs: Any) -> np.ndarray:
        if isinstance(obs, np.ndarray) and obs.ndim == 3 and obs.shape[-1] == 3:
            rgb = obs
        else:
            rgb = self.env.render()
            if rgb is None:
                raise RuntimeError(f"Environment {self.name} did not return RGB frame; pass render_mode='rgb_array'.")
        rgb = np.asarray(rgb, dtype=np.uint8)
        if rgb.shape[0] != self.obs_size or rgb.shape[1] != self.obs_size:
            rgb = cv2.resize(rgb, (self.obs_size, self.obs_size), interpolation=cv2.INTER_AREA)
        self._last_rgb = rgb
        return rgb

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        out = self.env.reset(seed=seed) if seed is not None else self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        return self._extract_rgb(obs)

    def step(self, action: int) -> GameStepResult:
        tot_rew = 0.0
        done = False
        info: Dict[str, Any] = {}
        obs = None
        for _ in range(self.frame_skip):
            out = self.env.step(int(action))
            if len(out) == 5:
                obs, rew, term, trunc, info = out
                done = bool(term or trunc)
            else:
                obs, rew, done, info = out
            tot_rew += float(rew)
            if done:
                break
        return GameStepResult(obs_rgb=self._extract_rgb(obs), reward=tot_rew, done=done, info=dict(info))

    def render_rgb(self, size: int = 64) -> np.ndarray:
        if self._last_rgb.shape[0] == size and self._last_rgb.shape[1] == size:
            return self._last_rgb.copy()
        return cv2.resize(self._last_rgb, (size, size), interpolation=cv2.INTER_NEAREST)


class UniversalJEPAGameAgent:
    """Real-time closed-loop JEPA controller supporting Expectimax, LTT-A*, and human yield."""

    def __init__(
        self,
        model: MicroJEPAWorldModel,
        action_names: Optional[List[str]] = None,
        planner: str = "expectimax",
        depth: int = 3,
        beam_width: int = 24,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model.eval()
        self.device = device or next(model.parameters()).device
        self.action_names = action_names or [f"ACT_{i}" for i in range(model.cfg.num_actions)]
        self.planner = planner
        self.depth = depth
        self.beam_width = beam_width
        self.yielded_to_human = False

    def notify_human_input(self) -> None:
        self.yielded_to_human = True

    def resume(self) -> None:
        self.yielded_to_human = False

    def _to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        if rgb.shape[0] != 64 or rgb.shape[1] != 64:
            rgb = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)

    @torch.no_grad()
    def act(
        self,
        obs_rgb: np.ndarray,
        goal_rgb: Optional[np.ndarray] = None,
        legal_mask: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[int], ControlTelemetry]:
        if self.yielded_to_human:
            return None, ControlTelemetry(-1, "HUMAN_YIELD", 0.0, [], "yield", {})

        t0 = time.perf_counter()
        x = self._to_tensor(obs_rgb)
        use_amp = self.device.type == "cuda"
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.no_grad()
        extra: Dict[str, float] = {}

        with ctx:
            z0 = self.model.encode(x)
            if self.planner == "ltt_astar" and goal_rgb is not None:
                zg = self.model.encode_target(self._to_tensor(goal_rgb))
                path, dist, _, stats = self.model.plan_goal_ltt_astar(
                    z0, zg, max_depth=self.depth, beam_width=self.beam_width
                )
                act = int(path[0])
                q_list = [-dist]
                extra = stats
            elif self.planner == "expectimax":
                act, scores, _ = self.model.plan_value_expectimax(z0, depth=self.depth)
                if legal_mask is not None:
                    sc = scores.clone()
                    for i, leg in enumerate(legal_mask):
                        if not leg:
                            sc[i] = -1e9
                    act = int(sc.argmax().item())
                    q_list = sc.float().cpu().tolist()
                else:
                    q_list = scores.float().cpu().tolist()
            else:
                logits = self.model.predict_policy(z0)[0].float()
                if legal_mask is not None:
                    for i, leg in enumerate(legal_mask):
                        if not leg:
                            logits[i] = -1e9
                act = int(logits.argmax().item())
                q_list = logits.cpu().tolist()

        if use_amp:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        name = self.action_names[act] if 0 <= act < len(self.action_names) else f"ACT_{act}"
        return act, ControlTelemetry(act, name, ms, q_list, self.planner, extra)

    def run_episode(
        self,
        env: BaseGameEnv,
        max_steps: int = 200,
        seed: Optional[int] = None,
        on_step: Optional[Callable[[int, GameStepResult, ControlTelemetry], None]] = None,
    ) -> Dict[str, Any]:
        obs = env.reset(seed=seed)
        tot_reward = 0.0
        latencies: List[float] = []
        steps = 0
        for t in range(max_steps):
            act, tel = self.act(obs)
            if act is None:
                break
            res = env.step(act)
            tot_reward += res.reward
            latencies.append(tel.latency_ms)
            steps = t + 1
            if on_step is not None:
                on_step(t, res, tel)
            obs = res.obs_rgb
            if res.done:
                break
        return {
            "env": env.name,
            "steps": steps,
            "total_reward": round(tot_reward, 3),
            "avg_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        }
