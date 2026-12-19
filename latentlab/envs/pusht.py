"""Push-T Non-Prehensile Contact Manipulation Probe (`PushTContactEnv`).

Ported as a lightweight, pure-NumPy 64x64 RGB continuous-control benchmark matching the core
geometric & contact-discontinuity challenges of DINO-WM / LeWM / Diffusion Policy Push-T, plus
optional exogenous moving distractors to test the 2026 CALI distractor-hijacking critique.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class ContinuousStepResult:
    obs_rgb: np.ndarray
    reward: float
    done: bool
    info: Dict


def _wrap_angle(theta: float) -> float:
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


class PushTContactEnv:
    """Continuous 2D (dx, dy) planar T-block pushing with torque, friction & moving distractors."""

    name = "pusht"
    action_dim = 2  # (dx, dy) in [-1, 1]^2

    # Asymmetric T-block in local body coordinates: crossbar + stem
    CROSS_BOUNDS = (-0.12, 0.12, 0.03, 0.10)  # xmin, xmax, ymin, ymax
    STEM_BOUNDS = (-0.04, 0.04, -0.12, 0.03)
    PUSHER_R = 0.042

    def __init__(
        self,
        max_steps: int = 80,
        obs_size: int = 64,
        n_distractors: int = 0,
        camouflage_distractor: bool = False,
        push_gain: float = 1.0,
        wind_xy: Tuple[float, float] = (0.0, 0.0),
        confounder_cue: Optional[Tuple[float, float]] = None,
        seed: int = 0,
    ) -> None:
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.n_distractors = n_distractors
        self.camouflage_distractor = camouflage_distractor
        self.push_gain = float(push_gain)
        self.wind_xy = (float(wind_xy[0]), float(wind_xy[1]))
        self.confounder_cue = confounder_cue
        self.rng = np.random.default_rng(seed)
        self.px = 0.5
        self.py = 0.75
        self.bx = 0.5
        self.by = 0.55
        self.btheta = 0.0
        self.gx = 0.5
        self.gy = 0.35
        self.gtheta = 0.0
        self.dist_pos = np.zeros((0, 2), dtype=np.float32)
        self.dist_vel = np.zeros((0, 2), dtype=np.float32)
        self.dist_col = np.zeros((0, 3), dtype=np.uint8)
        self.steps = 0
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.gx = float(self.rng.uniform(0.32, 0.68))
        self.gy = float(self.rng.uniform(0.28, 0.48))
        self.gtheta = float(self.rng.uniform(-0.75, 0.75))

        # Place initial T-block displaced from target
        for _ in range(20):
            self.bx = float(self.rng.uniform(0.30, 0.70))
            self.by = float(self.rng.uniform(0.50, 0.72))
            if math.hypot(self.bx - self.gx, self.by - self.gy) > 0.14:
                break
        self.btheta = _wrap_angle(self.gtheta + float(self.rng.uniform(-0.85, 0.85)))

        # Start pusher near bottom/side of block
        ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.px = float(np.clip(self.bx + 0.17 * math.cos(ang), 0.12, 0.88))
        self.py = float(np.clip(self.by + 0.17 * math.sin(ang), 0.12, 0.88))

        if self.n_distractors > 0:
            if self.camouflage_distractor:
                # Same-hue distractors matching cobalt T-block & green target ghost to stress color-blob CV!
                palette = np.array(
                    [[30, 118, 228], [42, 142, 72], [36, 38, 42], [249, 171, 0]],
                    dtype=np.uint8,
                )
            else:
                palette = np.array(
                    [[217, 48, 37], [249, 171, 0], [147, 52, 230], [18, 181, 203]],
                    dtype=np.uint8,
                )
            self.dist_pos = self.rng.uniform(0.08, 0.92, size=(self.n_distractors, 2)).astype(np.float32)
            ang_d = self.rng.uniform(0, 2 * math.pi, size=(self.n_distractors,))
            spd_d = self.rng.uniform(0.075, 0.115, size=(self.n_distractors,))
            self.dist_vel = np.stack([spd_d * np.cos(ang_d), spd_d * np.sin(ang_d)], axis=-1).astype(np.float32)
            self.dist_col = palette[np.arange(self.n_distractors) % len(palette)]
        self.steps = 0
        return self.render_rgb(self.obs_size)

    def _step_distractors(self) -> None:
        if self.n_distractors <= 0:
            return
        self.dist_pos += self.dist_vel
        for k in range(self.n_distractors):
            for d in range(2):
                if self.dist_pos[k, d] < 0.07:
                    self.dist_pos[k, d] = 0.07
                    self.dist_vel[k, d] = abs(self.dist_vel[k, d])
                elif self.dist_pos[k, d] > 0.93:
                    self.dist_pos[k, d] = 0.93
                    self.dist_vel[k, d] = -abs(self.dist_vel[k, d])

    def _resolve_contact(self) -> bool:
        """Resolve circle-vs-two-box contact in T-block local coordinates; returns True on contact."""
        c, s = math.cos(self.btheta), math.sin(self.btheta)
        dx, dy = self.px - self.bx, self.py - self.by
        # World -> local
        lx = c * dx + s * dy
        ly = -s * dx + c * dy

        best_pen = 0.0
        best_nl = (0.0, 0.0)
        best_cl = (0.0, 0.0)
        for xmin, xmax, ymin, ymax in (self.CROSS_BOUNDS, self.STEM_BOUNDS):
            cx = min(xmax, max(xmin, lx))
            cy = min(ymax, max(ymin, ly))
            ox, oy = lx - cx, ly - cy
            dist = math.hypot(ox, oy)
            if dist < self.PUSHER_R:
                if dist < 1e-6:
                    # Inside box: push out toward nearest face
                    d_faces = [abs(lx - xmin), abs(xmax - lx), abs(ly - ymin), abs(ymax - ly)]
                    mi = int(np.argmin(d_faces))
                    nx_l, ny_l = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)][mi]
                    pen = self.PUSHER_R + d_faces[mi]
                else:
                    nx_l, ny_l = ox / dist, oy / dist
                    pen = self.PUSHER_R - dist
                if pen > best_pen:
                    best_pen = pen
                    best_nl = (nx_l, ny_l)
                    best_cl = (cx, cy)

        if best_pen <= 0.0:
            return False

        # Force on T-block is -best_nl in local frame
        fx_l, fy_l = -best_nl[0], -best_nl[1]
        fx_w = c * fx_l - s * fy_l
        fy_w = s * fx_l + c * fy_l

        # Translational push + lever-arm torque tau = r x F (modulated by unobserved surface friction/mass `push_gain`)
        gain = self.push_gain
        self.bx = float(np.clip(self.bx + 0.68 * gain * best_pen * fx_w, 0.16, 0.84))
        self.by = float(np.clip(self.by + 0.68 * gain * best_pen * fy_w, 0.16, 0.84))
        torque = best_cl[0] * fy_l - best_cl[1] * fx_l
        self.btheta = _wrap_angle(self.btheta + 4.2 * gain * best_pen * torque)

        # Separate pusher outside surface
        self.px = float(np.clip(self.px - 0.35 * best_pen * fx_w, 0.07, 0.93))
        self.py = float(np.clip(self.py - 0.35 * best_pen * fy_w, 0.07, 0.93))
        return True

    def pose_metrics(self) -> Tuple[float, float, float, bool]:
        pos_err = math.hypot(self.bx - self.gx, self.by - self.gy)
        ang_err = abs(_wrap_angle(self.btheta - self.gtheta))
        score = max(0.0, 1.0 - pos_err / 0.35) * 0.7 + max(0.0, 1.0 - ang_err / 1.4) * 0.3
        success = (pos_err < 0.068) and (ang_err < 0.38)
        return pos_err, ang_err, float(score), success

    def step(self, action: np.ndarray | Tuple[float, float]) -> ContinuousStepResult:
        self.steps += 1
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        ax = float(np.clip(a[0], -1.0, 1.0))
        ay = float(np.clip(a[1], -1.0, 1.0))

        n_sub = 4
        contacted = False
        wx, wy = self.wind_xy
        for _ in range(n_sub):
            self.px = float(np.clip(self.px + (0.072 * ax + wx) / n_sub, 0.07, 0.93))
            self.py = float(np.clip(self.py + (0.072 * ay + wy) / n_sub, 0.07, 0.93))
            if wx != 0.0 or wy != 0.0:
                self.bx = float(np.clip(self.bx + (0.45 * wx) / n_sub, 0.16, 0.84))
                self.by = float(np.clip(self.by + (0.45 * wy) / n_sub, 0.16, 0.84))
            if self._resolve_contact():
                contacted = True

        self._step_distractors()
        pos_err, ang_err, cov_score, success = self.pose_metrics()
        reward = cov_score - 0.15 * math.hypot(self.px - self.bx, self.py - self.by)
        if success:
            reward += 3.0
        done = success or (self.steps >= self.max_steps)
        return ContinuousStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={
                "pos_err": round(pos_err, 4),
                "ang_err": round(ang_err, 4),
                "coverage": round(cov_score, 4),
                "contact": contacted,
                "success": success,
            },
        )

    def heuristic_expert_action(self) -> np.ndarray:
        """Two-phase pushing expert: circle around to back-side push point, then push & torque-correct."""
        to_gx, to_gy = self.gx - self.bx, self.gy - self.by
        dist_g = max(1e-5, math.hypot(to_gx, to_gy))
        ux, uy = to_gx / dist_g, to_gy / dist_g
        ang_diff = _wrap_angle(self.gtheta - self.btheta)
        # Lateral offset on contact point induces corrective torque while pushing!
        lat = float(np.clip(-0.085 * ang_diff, -0.075, 0.075))
        px_perp, py_perp = -uy, ux

        behind_x = self.bx - 0.135 * ux + lat * px_perp
        behind_y = self.by - 0.135 * uy + lat * py_perp

        # Check if pusher is already behind the block relative to goal direction
        rel_x, rel_y = self.px - self.bx, self.py - self.by
        proj = rel_x * ux + rel_y * uy
        side_err = abs((self.px - behind_x) * px_perp + (self.py - behind_y) * py_perp)

        if proj > -0.04 or side_err > 0.085:
            # Detour around block if we are in front of it so we don't push it backward!
            if proj > 0.0:
                side_sign = 1.0 if (rel_x * px_perp + rel_y * py_perp) >= 0.0 else -1.0
                wp_x = self.bx + 0.19 * side_sign * px_perp - 0.08 * ux
                wp_y = self.by + 0.19 * side_sign * py_perp - 0.08 * uy
                tx, ty = wp_x - self.px, wp_y - self.py
            else:
                tx, ty = behind_x - self.px, behind_y - self.py
        else:
            # Aligned behind block: push smoothly through center + torque offset toward goal
            push_x = self.bx + 0.05 * ux + lat * px_perp
            push_y = self.by + 0.05 * uy + lat * py_perp
            tx, ty = push_x - self.px, push_y - self.py

        norm = max(1e-5, math.hypot(tx, ty))
        scale = min(1.0, norm / 0.055)
        return np.array([scale * tx / norm, scale * ty / norm], dtype=np.float32)

    def state_vector(self) -> np.ndarray:
        """Ground-truth physical state for linear readability probes."""
        return np.array(
            [self.px, self.py, self.bx, self.by, math.cos(self.btheta), math.sin(self.btheta)],
            dtype=np.float32,
        )

    @classmethod
    def _draw_t_polygon(
        cls,
        img: np.ndarray,
        cx: float,
        cy: float,
        theta: float,
        color: Tuple[int, int, int],
        alpha: float = 1.0,
    ) -> None:
        h, w, _ = img.shape
        yy, xx = np.mgrid[0:h, 0:w]
        wx = (xx + 0.5) / w - cx
        wy = (yy + 0.5) / h - cy
        c, s = math.cos(theta), math.sin(theta)
        lx = c * wx + s * wy
        ly = -s * wx + c * wy
        c0, c1, c2, c3 = cls.CROSS_BOUNDS
        s0, s1, s2, s3 = cls.STEM_BOUNDS
        mask = ((lx >= c0) & (lx <= c1) & (ly >= c2) & (ly <= c3)) | (
            (lx >= s0) & (lx <= s1) & (ly >= s2) & (ly <= s3)
        )
        col_arr = np.array(color, dtype=np.float32)
        if alpha >= 0.999:
            img[mask] = col_arr.astype(np.uint8)
        else:
            img[mask] = (alpha * col_arr + (1.0 - alpha) * img[mask].astype(np.float32)).astype(np.uint8)

    def render_rgb(self, size: int = 64, draw_target_ghost: bool = True) -> np.ndarray:
        img = np.full((size, size, 3), (248, 249, 250), dtype=np.uint8)
        # Subtle workspace border
        img[2:3, 2:-2] = (218, 220, 224)
        img[-3:-2, 2:-2] = (218, 220, 224)
        img[2:-2, 2:3] = (218, 220, 224)
        img[2:-2, -3:-2] = (218, 220, 224)

        # Exogenous high-energy moving distractors (drawn in background/margins)
        if self.n_distractors > 0:
            for k in range(self.n_distractors):
                dx = int(self.dist_pos[k, 0] * size)
                dy = int(self.dist_pos[k, 1] * size)
                r = max(4, size // 10)
                y0, y1 = max(0, dy - r), min(size, dy + r)
                x0, x1 = max(0, dx - r), min(size, dx + r)
                img[y0:y1, x0:x1] = self.dist_col[k]

        if draw_target_ghost:
            self._draw_t_polygon(img, self.gx, self.gy, self.gtheta, (24, 128, 56), alpha=0.26)

        # Solid Cobalt T-block
        self._draw_t_polygon(img, self.bx, self.by, self.btheta, (26, 115, 232), alpha=1.0)

        # Optional observational confounder cue (e.g., demonstrator turn/brake signal bar along top margin)
        if self.confounder_cue is not None:
            cx_cue = int(np.clip(0.5 + 0.38 * self.confounder_cue[0], 0.08, 0.92) * size)
            cy_cue = int(np.clip(0.5 + 0.38 * self.confounder_cue[1], 0.08, 0.92) * size)
            img[1:5, max(1, cx_cue - 4) : min(size - 1, cx_cue + 4)] = (217, 48, 37)
            img[max(1, cy_cue - 4) : min(size - 1, cy_cue + 4), 1:5] = (249, 171, 0)

        # Pusher end-effector circle (dark charcoal + white center dot)
        yy, xx = np.mgrid[0:size, 0:size]
        dist_p = np.hypot((xx + 0.5) / size - self.px, (yy + 0.5) / size - self.py)
        img[dist_p <= self.PUSHER_R] = (32, 33, 36)
        img[dist_p <= self.PUSHER_R * 0.38] = (255, 255, 255)
        return img

    def render_goal_rgb(self, size: int = 64) -> np.ndarray:
        """Render target goal observation x_goal for DINO-WM / V-JEPA 2-AC zero-shot CEM planning."""
        saved = (self.bx, self.by, self.btheta, self.px, self.py)
        c, s = math.cos(self.gtheta), math.sin(self.gtheta)
        # Park pusher just behind stem at goal pose
        self.bx, self.by, self.btheta = self.gx, self.gy, self.gtheta
        self.px = float(np.clip(self.gx + s * 0.15, 0.08, 0.92))
        self.py = float(np.clip(self.gy - c * 0.15, 0.08, 0.92))
        rgb = self.render_rgb(size=size, draw_target_ghost=True)
        self.bx, self.by, self.btheta, self.px, self.py = saved
        return rgb
