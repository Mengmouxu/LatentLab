"""Traditional Automatic Control & Reinforcement Learning Baselines (`v0.6`).

Provides clean, non-strawman, speed-and-accuracy instrumented implementations of:
1. Traditional Automatic Control (both Privileged True-State & Pixels-Only CV+KF pipelines):
   - Push-T: Linear PD, Two-Stage Geometric Hybrid PD, Vectorized Analytical MPPI,
     and 64x64 RGB Classical CV Pose Tracker (color/centroid + 2D PCA + 3rd-moment orientation).
   - Two-Room: Artificial Potential Field (APF/PID) and 2D Occupancy-Grid A* + Pure-Pursuit PD.
   - Driving + Bridge Occluder: Memoryless CV + IDM/PD vs CV + Constant-Velocity Kalman Filter + MPC.
   - Stateful GUI CUA: Zero-Rule Goal-Diff Servo vs Color-Template FSM + PD Servo.
   - Breakout: Privileged 1D PD + Lead Servo and Vision CV Ball/Paddle Tracker + PD.

2. Reinforcement Learning (matched ConvSpatialEncoder backbone + DrQ random-shift augmentation):
   - Online Continuous RL: Pixel-PPO, GRU-Pixel-PPO (for POMDPs), State-PPO, DrQ-SAC, State-SAC.
   - Offline Continuous RL (exact same 20k static dataset as JEPA): Pixel-IQL & Pixel-TD3+BC.
   - Online Discrete RL: Discrete Pixel-PPO & Dueling Double-DQN (DrQ-DDQN).
"""

from __future__ import annotations

import copy
import heapq
import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.micro_jepa import ConvSpatialEncoder


# ==============================================================================
# PART 1: TRADITIONAL AUTOMATIC CONTROL (PRIVILEGED STATE & PIXELS-ONLY CV+KF)
# ==============================================================================
def _wrap_angle(theta: float) -> float:
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


def _estimate_t_pose_from_mask(mask: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Estimate (cx, cy, theta) in [0,1]^2 x [-pi, pi] from a binary 64x64 T-block mask.

    Uses 2D centroid + covariance PCA + 3rd-moment skewness to disambiguate the heavy crossbar
    (+local y) from the narrow stem (-local y) over the full 360-degree circle.
    """
    ys, xs = np.where(mask)
    if len(xs) < 10:
        return None
    h, w = mask.shape
    xf = (xs.astype(np.float64) + 0.5) / w
    yf = (ys.astype(np.float64) + 0.5) / h
    cx = float(xf.mean())
    cy = float(yf.mean())
    dx = xf - cx
    dy = yf - cy

    # T-block crossbar has wider span along local x (0.24) and stem+crossbar span along local y (0.22),
    # with strong asymmetry along the symmetry axis (local y: crossbar mass > stem mass, stem extends further -y).
    cov = np.array([[np.mean(dx * dx), np.mean(dx * dy)], [np.mean(dx * dy), np.mean(dy * dy)]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Test both eigenvectors: the T-block symmetry axis (local y) has nonzero 3rd central moment
    # while the perpendicular crossbar axis (local x) is mirror-symmetric (skewness ~ 0)!
    u0 = eigvecs[:, 0]
    u1 = eigvecs[:, 1]
    p0 = dx * u0[0] + dy * u0[1]
    p1 = dx * u1[0] + dy * u1[1]
    s0 = float(np.mean(p0**3)) / max(1e-8, float(np.std(p0)) ** 3)
    s1 = float(np.mean(p1**3)) / max(1e-8, float(np.std(p1)) ** 3)

    if abs(s0) >= abs(s1):
        sym_axis = u0
        skew = s0
    else:
        sym_axis = u1
        skew = s1

    # In PushTContactEnv._draw_t_polygon:
    #   lx = cos(theta)*wx + sin(theta)*wy
    #   ly = -sin(theta)*wx + cos(theta)*wy
    # So local +y axis in world coords is (-sin(theta), cos(theta)).
    # Because the narrow stem extends to ly = -0.12 while heavy crossbar sits at ly in [+0.03, +0.10],
    # the distribution along +ly has NEGATIVE skewness (long tail toward -ly stem)!
    if skew > 0.0:
        sym_axis = -sym_axis
    # sym_axis now points along local +y = (-sin(theta), cos(theta))
    theta = math.atan2(-float(sym_axis[0]), float(sym_axis[1]))
    return cx, cy, _wrap_angle(theta)


class PushTClassicalController:
    """Classical automatic controllers for Push-T (Linear PD, Geometric Hybrid PD, Analytical MPPI)."""

    CROSS_BOUNDS = (-0.12, 0.12, 0.03, 0.10)
    STEM_BOUNDS = (-0.04, 0.04, -0.12, 0.03)
    PUSHER_R = 0.042

    @staticmethod
    def extract_pose_cv(rgb: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float]:
        """Pure 64x64 RGB classical CV perception -> (px, py, bx, by, btheta, gx, gy, gtheta)."""
        h, w, _ = rgb.shape
        arr = rgb.astype(np.int32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        # 1. Pusher: dark charcoal ring (32, 33, 36)
        p_mask = (r < 65) & (g < 65) & (b < 70)
        py_i, px_i = np.where(p_mask)
        if len(px_i) >= 3:
            px = float((px_i.mean() + 0.5) / w)
            py = float((py_i.mean() + 0.5) / h)
        else:
            px, py = 0.5, 0.75

        # 2. Cobalt T-block: RGB ~ (26, 115, 232)
        b_mask = (b > 175) & ((b - r) > 110) & (g > 75) & (g < 170)
        b_pose = _estimate_t_pose_from_mask(b_mask)
        bx, by, btheta = b_pose if b_pose is not None else (0.5, 0.55, 0.0)

        # 3. Translucent green target ghost blended over off-white background: RGB ~ (190, 218, 198)
        # or deeper green where unoccluded: G noticeably exceeds R and B.
        g_mask = ((g - r) >= 14) & ((g - b) >= 10) & (~b_mask) & (~p_mask)
        g_pose = _estimate_t_pose_from_mask(g_mask)
        gx, gy, gtheta = g_pose if g_pose is not None else (0.5, 0.35, 0.0)
        return px, py, bx, by, btheta, gx, gy, gtheta

    @staticmethod
    def linear_pd_from_state(px: float, py: float, bx: float, by: float, gx: float, gy: float) -> np.ndarray:
        """Textbook single-stage linear PD: drives pusher to behind-block point without detour/torque."""
        to_gx, to_gy = gx - bx, gy - by
        dist_g = max(1e-5, math.hypot(to_gx, to_gy))
        ux, uy = to_gx / dist_g, to_gy / dist_g
        target_x = bx - 0.06 * ux
        target_y = by - 0.06 * uy
        ex, ey = target_x - px, target_y - py
        return np.clip(np.array([14.0 * ex, 14.0 * ey], dtype=np.float32), -1.0, 1.0)

    @staticmethod
    def hybrid_pd_from_state(
        px: float, py: float, bx: float, by: float, btheta: float, gx: float, gy: float, gtheta: float
    ) -> np.ndarray:
        """Two-phase geometric contact-detour + lever-arm angular torque feedback PD."""
        to_gx, to_gy = gx - bx, gy - by
        dist_g = max(1e-5, math.hypot(to_gx, to_gy))
        ux, uy = to_gx / dist_g, to_gy / dist_g
        ang_diff = _wrap_angle(gtheta - btheta)
        lat = float(np.clip(-0.085 * ang_diff, -0.075, 0.075))
        px_perp, py_perp = -uy, ux

        behind_x = bx - 0.135 * ux + lat * px_perp
        behind_y = by - 0.135 * uy + lat * py_perp
        rel_x, rel_y = px - bx, py - by
        proj = rel_x * ux + rel_y * uy
        side_err = abs((px - behind_x) * px_perp + (py - behind_y) * py_perp)

        if proj > -0.04 or side_err > 0.085:
            if proj > 0.0:
                side_sign = 1.0 if (rel_x * px_perp + rel_y * py_perp) >= 0.0 else -1.0
                wp_x = bx + 0.19 * side_sign * px_perp - 0.08 * ux
                wp_y = by + 0.19 * side_sign * py_perp - 0.08 * uy
                tx, ty = wp_x - px, wp_y - py
            else:
                tx, ty = behind_x - px, behind_y - py
        else:
            push_x = bx + 0.05 * ux + lat * px_perp
            push_y = by + 0.05 * uy + lat * py_perp
            tx, ty = push_x - px, push_y - py

        norm = max(1e-5, math.hypot(tx, ty))
        scale = min(1.0, norm / 0.055)
        return np.array([scale * tx / norm, scale * ty / norm], dtype=np.float32)

    @classmethod
    def mppi_from_state(
        cls,
        px0: float,
        py0: float,
        bx0: float,
        by0: float,
        btheta0: float,
        gx: float,
        gy: float,
        gtheta: float,
        rng: np.random.Generator,
        horizon: int = 7,
        num_samples: int = 72,
    ) -> np.ndarray:
        """Vectorized NumPy Model Predictive Path Integral (MPPI) with analytical rigid-body contact."""
        # Warm-start mean sequence around hybrid PD nominal action
        a_nom = cls.hybrid_pd_from_state(px0, py0, bx0, by0, btheta0, gx, gy, gtheta)
        acts = rng.normal(loc=0.0, scale=0.45, size=(num_samples, horizon, 2)).astype(np.float32)
        acts[:, :] = np.clip(a_nom[None, None, :] + acts, -1.0, 1.0)
        acts[0, :] = a_nom  # Always include nominal PD trajectory

        px = np.full(num_samples, px0, dtype=np.float32)
        py = np.full(num_samples, py0, dtype=np.float32)
        bx = np.full(num_samples, bx0, dtype=np.float32)
        by = np.full(num_samples, by0, dtype=np.float32)
        bt = np.full(num_samples, btheta0, dtype=np.float32)
        cost = np.zeros(num_samples, dtype=np.float32)

        for t in range(horizon):
            ax = acts[:, t, 0]
            ay = acts[:, t, 1]
            for _ in range(2):  # Fast 2-substep vectorized contact integration
                px = np.clip(px + 0.036 * ax, 0.07, 0.93)
                py = np.clip(py + 0.036 * ay, 0.07, 0.93)
                c = np.cos(bt)
                s = np.sin(bt)
                dx, dy = px - bx, py - by
                lx = c * dx + s * dy
                ly = -s * dx + c * dy

                best_pen = np.zeros(num_samples, dtype=np.float32)
                best_nx = np.zeros(num_samples, dtype=np.float32)
                best_ny = np.zeros(num_samples, dtype=np.float32)
                best_cx = np.zeros(num_samples, dtype=np.float32)
                best_cy = np.zeros(num_samples, dtype=np.float32)

                for xmin, xmax, ymin, ymax in (cls.CROSS_BOUNDS, cls.STEM_BOUNDS):
                    cx = np.clip(lx, xmin, xmax)
                    cy = np.clip(ly, ymin, ymax)
                    ox, oy = lx - cx, ly - cy
                    dist = np.hypot(ox, oy)
                    hit = (dist < cls.PUSHER_R) & (dist > 1e-6)
                    pen = np.where(hit, cls.PUSHER_R - dist, 0.0)
                    upd = pen > best_pen
                    inv_d = np.where(hit, 1.0 / np.maximum(dist, 1e-6), 0.0)
                    best_pen = np.where(upd, pen, best_pen)
                    best_nx = np.where(upd, ox * inv_d, best_nx)
                    best_ny = np.where(upd, oy * inv_d, best_ny)
                    best_cx = np.where(upd, cx, best_cx)
                    best_cy = np.where(upd, cy, best_cy)

                m = best_pen > 0.0
                if np.any(m):
                    fx_l, fy_l = -best_nx, -best_ny
                    fx_w = c * fx_l - s * fy_l
                    fy_w = s * fx_l + c * fy_l
                    bx = np.clip(bx + 0.68 * best_pen * fx_w, 0.16, 0.84)
                    by = np.clip(by + 0.68 * best_pen * fy_w, 0.16, 0.84)
                    torq = best_cx * fy_l - best_cy * fx_l
                    bt = (bt + 4.2 * best_pen * torq + np.pi) % (2.0 * np.pi) - np.pi
                    px = np.clip(px - 0.35 * best_pen * fx_w, 0.07, 0.93)
                    py = np.clip(py - 0.35 * best_pen * fy_w, 0.07, 0.93)

            pos_e = np.hypot(bx - gx, by - gy)
            ang_e = np.abs((bt - gtheta + np.pi) % (2.0 * np.pi) - np.pi)
            approach_e = np.hypot(px - bx, py - by)
            w_t = 1.6 if t == horizon - 1 else 0.5
            cost += w_t * (pos_e + 0.22 * ang_e + 0.12 * approach_e)

        c_shift = cost - float(cost.min())
        weights = np.exp(-c_shift / 0.045)
        weights /= max(1e-8, float(weights.sum()))
        a_opt = (weights[:, None] * acts[:, 0, :]).sum(axis=0)
        return np.clip(a_opt.astype(np.float32), -1.0, 1.0)


class TwoRoomClassicalController:
    """Classical APF/PID and 2D Occupancy-Grid A* + PD controllers for TwoRoomWallEnv."""

    @staticmethod
    def apf_from_state(ax: float, ay: float, gx: float, gy: float, wall_y: Tuple[float, float] = (0.47, 0.53)) -> np.ndarray:
        """Artificial Potential Field (Khatib 1986): attractive goal force + repulsive wall force."""
        fx = 6.0 * (gx - ax)
        fy = 6.0 * (gy - ay)
        # Repulsive potential from horizontal wall slab y in [0.47, 0.53]
        wall_cy = 0.5 * (wall_y[0] + wall_y[1])
        dy_w = ay - wall_cy
        dist_w = max(0.02, abs(dy_w) - 0.03)
        if dist_w < 0.13:
            f_rep = 0.045 * (1.0 / dist_w - 1.0 / 0.13) / (dist_w**2)
            fy += math.copysign(min(f_rep, 8.0), dy_w)
        norm = max(1e-5, math.hypot(fx, fy))
        s = min(1.0, norm / 0.5)
        return np.array([s * fx / norm, s * fy / norm], dtype=np.float32)

    @staticmethod
    def vision_grid_astar_pd(rgb: np.ndarray) -> np.ndarray:
        """Segments wall, hazard, blue agent & green goal from 64x64 RGB, runs 32x32 A*, tracks via PD."""
        h, w, _ = rgb.shape
        arr = rgb.astype(np.int32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        # Blue agent (26, 115, 232)
        a_mask = (b > 180) & ((b - r) > 120)
        ay_i, ax_i = np.where(a_mask)
        ax = float((ax_i.mean() + 0.5) / w) if len(ax_i) > 0 else 0.25
        ay = float((ay_i.mean() + 0.5) / h) if len(ay_i) > 0 else 0.78

        # Green goal marker (24, 128, 56) or outer halo (206, 234, 214)
        g_mask = ((g - r) > 20) & ((g - b) > 15)
        gy_i, gx_i = np.where(g_mask)
        gx = float((gx_i.mean() + 0.5) / w) if len(gx_i) > 0 else 0.25
        gy = float((gy_i.mean() + 0.5) / h) if len(gy_i) > 0 else 0.22

        # Obstacles: gray wall (95, 99, 104) OR red runtime hazard ((217, 48, 37) / pink halo)
        wall_mask = (np.abs(r - g) < 12) & (np.abs(g - b) < 12) & (r > 70) & (r < 130)
        haz_mask = ((r - g) > 32) & ((r - b) > 32) & (r > 180)
        obs_64 = wall_mask | haz_mask

        # Downsample & dilate by agent radius onto 32x32 planning grid
        gs = 32
        obs_32 = obs_64.reshape(gs, 2, gs, 2).any(axis=(1, 3))
        dil = obs_32.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                shifted = np.zeros_like(obs_32)
                r0_s, r1_s = max(0, dr), gs + min(0, dr)
                c0_s, c1_s = max(0, dc), gs + min(0, dc)
                shifted[r0_s:r1_s, c0_s:c1_s] = obs_32[max(0, -dr) : gs - max(0, dr), max(0, -dc) : gs - max(0, dc)]
                dil |= shifted

        sr, sc = int(np.clip(ay * gs, 0, gs - 1)), int(np.clip(ax * gs, 0, gs - 1))
        gr, gc = int(np.clip(gy * gs, 0, gs - 1)), int(np.clip(gx * gs, 0, gs - 1))
        dil[sr, sc] = False
        dil[gr, gc] = False

        # 8-connected A* search
        pq: List[Tuple[float, float, int, int]] = [(math.hypot(gr - sr, gc - sc), 0.0, sr, sc)]
        came: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_cost: Dict[Tuple[int, int], float] = {(sr, sc): 0.0}
        found = False
        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while pq:
            _, gc_cur, r_c, c_c = heapq.heappop(pq)
            if (r_c, c_c) == (gr, gc):
                found = True
                break
            if gc_cur > g_cost.get((r_c, c_c), 1e9) + 1e-6:
                continue
            for dr, dc, step_c in nbrs:
                nr, nc = r_c + dr, c_c + dc
                if 0 <= nr < gs and 0 <= nc < gs and not dil[nr, nc]:
                    nc_g = gc_cur + step_c
                    if nc_g < g_cost.get((nr, nc), 1e9):
                        g_cost[(nr, nc)] = nc_g
                        came[(nr, nc)] = (r_c, c_c)
                        heapq.heappush(pq, (nc_g + math.hypot(gr - nr, gc - nc), nc_g, nr, nc))

        if not found:
            return TwoRoomClassicalController.apf_from_state(ax, ay, gx, gy)

        path = [(gr, gc)]
        cur = (gr, gc)
        while cur in came:
            cur = came[cur]
            path.append(cur)
        path.reverse()
        wp = path[min(3, len(path) - 1)]
        wx, wy = (wp[1] + 0.5) / gs, (wp[0] + 0.5) / gs
        tx, ty = wx - ax, wy - ay
        norm = max(1e-5, math.hypot(tx, ty))
        s = min(1.0, norm / 0.082)
        return np.array([s * tx / norm, s * ty / norm], dtype=np.float32)


class DrivingKalmanMPCController:
    """Classical Vision Detector + Constant-Velocity Kalman Filter (KF) + MPC for DrivingOccluderEnv."""

    def __init__(self, use_kalman_memory: bool = True) -> None:
        self.use_kalman_memory = use_kalman_memory
        self.reset()

    def reset(self) -> None:
        # 2D state [car1_x, car1_vx]
        self.x_est = np.array([0.06, 0.055], dtype=np.float64)
        self.cov = np.diag([0.02, 0.005]).astype(np.float64)
        self.initialized = False
        self.prev_ego_y: Optional[float] = None

    def step_from_rgb(self, rgb: np.ndarray) -> np.ndarray:
        h, w, _ = rgb.shape
        arr = rgb.astype(np.int32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        # 1. Detect blue ego car (26, 115, 232)
        e_mask = (b > 175) & ((b - r) > 110)
        ey_i, ex_i = np.where(e_mask)
        ego_x = float((ex_i.mean() + 0.5) / w) if len(ex_i) > 0 else 0.50
        ego_y = float((ey_i.mean() + 0.5) / h) if len(ey_i) > 0 else 0.85
        ego_v = 0.032 if self.prev_ego_y is None else max(0.004, self.prev_ego_y - ego_y)
        self.prev_ego_y = ego_y

        # 2. Detect crimson object blobs (217, 48, 37) and ochre car2 (227, 116, 0)
        c1_mask = (r > 185) & (g < 85) & (b < 75)
        c2_mask = (r > 185) & (g > 90) & (g < 150) & (b < 45)

        c2_y, c2_x = np.where(c2_mask)
        car2_vis = len(c2_x) >= 3
        car2_x = float((c2_x.mean() + 0.5) / w) if car2_vis else -1.0

        # Extract candidate crimson blobs (if roadside clutter exists, naive color threshold sees all crimson pixels!)
        c1_y, c1_x = np.where(c1_mask)
        meas_x: Optional[float] = None
        if len(c1_x) >= 3:
            # Group into left/right or connected vertical clusters by simple 8x8 block peaks
            meas_x = float((c1_x.mean() + 0.5) / w)

        if not self.use_kalman_memory:
            # Memoryless CV + IDM/PD: only reacts to currently visible car pixels!
            steer = float(np.clip((0.50 - ego_x) * 4.0, -0.8, 0.8))
            danger = False
            if ego_y > 0.54 and (ego_y - 0.51) < 0.24:
                if meas_x is not None and 0.37 <= meas_x <= 0.63:
                    danger = True
                if car2_vis and 0.37 <= car2_x <= 0.68:
                    danger = True
            return np.array([steer, -1.0 if danger else 0.9], dtype=np.float32)

        # Kalman Filter Predict: x_{t|t-1} = F x_{t-1}
        f_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
        q_mat = np.diag([1e-4, 2e-5])
        if self.initialized:
            self.x_est = f_mat @ self.x_est
            self.cov = f_mat @ self.cov @ f_mat.T + q_mat
            if self.x_est[0] > 1.08:
                self.x_est[0] -= 1.14

        # Kalman Filter Update if crimson measurement is available
        if meas_x is not None:
            if not self.initialized:
                self.x_est = np.array([meas_x, 0.056], dtype=np.float64)
                self.initialized = True
            else:
                h_mat = np.array([[1.0, 0.0]], dtype=np.float64)
                r_cov = np.array([[0.0015]], dtype=np.float64)
                innov = meas_x - float((h_mat @ self.x_est)[0])
                # Standard 3-sigma gating (~0.25 normalized width)
                if abs(innov) < 0.28:
                    s_cov = h_mat @ self.cov @ h_mat.T + r_cov
                    k_gain = (self.cov @ h_mat.T) / float(s_cov[0, 0])
                    self.x_est = self.x_est + k_gain[:, 0] * innov
                    self.cov = (np.eye(2) - k_gain @ h_mat) @ self.cov

        # 7-step MPC longitudinal acceleration search over candidate accelerations {-1.0, -0.4, 0.2, 0.9}
        steer = float(np.clip((0.50 - ego_x) * 4.0, -0.8, 0.8))
        best_acc = 0.9
        best_cost = 1e9
        c1_x0 = float(self.x_est[0]) if self.initialized else -1.0
        c1_v0 = float(np.clip(self.x_est[1], 0.02, 0.09)) if self.initialized else 0.055
        c2_v0 = -0.050

        for cand_acc in (-1.0, -0.35, 0.3, 0.95):
            ev = ego_v
            ey = ego_y
            c_tot = 0.0
            for h_step in range(1, 8):
                ev = float(np.clip(ev + 0.012 * cand_acc, 0.004, 0.062))
                ey = max(0.06, ey - ev)
                c1_p = c1_x0 + h_step * c1_v0
                c2_p = (car2_x + h_step * c2_v0) if car2_vis else -1.0
                if 0.38 <= ey <= 0.56:
                    if (self.initialized and 0.37 <= c1_p <= 0.63) or (car2_vis and 0.37 <= c2_p <= 0.63):
                        c_tot += 80.0
                c_tot += (ey - 0.12) * 1.2
            if c_tot < best_cost:
                best_cost = c_tot
                best_acc = cand_acc

        return np.array([steer, best_acc], dtype=np.float32)


class GUIClassicalController:
    """Classical GUI controllers: Zero-Rule Pixel-Diff Servo vs Color-Template FSM + PD."""

    @staticmethod
    def zero_rule_goal_diff_servo(rgb: np.ndarray, goal_rgb: np.ndarray) -> np.ndarray:
        """Moves cursor toward centroid of |rgb - goal_rgb| and clicks — fails on causal UI ordering!"""
        h, w, _ = rgb.shape
        arr = rgb.astype(np.int32)
        # Cursor dark center (20, 22, 25)
        c_mask = (arr[:, :, 0] < 45) & (arr[:, :, 1] < 45) & (arr[:, :, 2] < 45)
        cy_i, cx_i = np.where(c_mask)
        cx = float((cx_i.mean() + 0.5) / w) if len(cx_i) > 0 else 0.5
        cy = float((cy_i.mean() + 0.5) / h) if len(cy_i) > 0 else 0.5

        diff = np.abs(arr - goal_rgb.astype(np.int32)).sum(axis=-1)
        # Mask out top header banner
        diff[: int(0.16 * h), :] = 0
        dy_i, dx_i = np.where(diff > 45)
        if len(dx_i) == 0:
            return np.array([0.0, 0.0, 0.9], dtype=np.float32)
        tx = float((dx_i.mean() + 0.5) / w)
        ty = float((dy_i.mean() + 0.5) / h)
        if math.hypot(tx - cx, ty - cy) < 0.06:
            return np.array([0.0, 0.0, 0.95], dtype=np.float32)
        dx, dy = tx - cx, ty - cy
        n = max(1e-5, math.hypot(dx, dy))
        s = min(1.0, n / 0.13)
        return np.array([s * dx / n, s * dy / n, -0.9], dtype=np.float32)

    @staticmethod
    def color_template_fsm_pd(rgb: np.ndarray) -> np.ndarray:
        """Hardcoded color-template detector + 3-stage FSM + PD servo on 64x64 RGB."""
        h, w, _ = rgb.shape
        arr = rgb.astype(np.int32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        hdr = max(5, int(0.11 * h)) + 2

        # Cursor (20, 22, 25)
        c_mask = (r < 45) & (g < 45) & (b < 45)
        cy_i, cx_i = np.where(c_mask)
        cx = float((cx_i.mean() + 0.5) / w) if len(cx_i) > 0 else 0.5
        cy = float((cy_i.mean() + 0.5) / h) if len(cy_i) > 0 else 0.7

        # Detect whether Menu is open (blue (26, 115, 232)) and whether Submit is bright green (19, 115, 51)
        blue_m = (b > 190) & ((b - r) > 130)
        blue_m[:hdr, :] = False
        menu_open = int(blue_m.sum()) >= 12

        green_sub = (g > 95) & ((g - r) > 55) & ((g - b) > 40)
        green_sub[: int(0.60 * h), :] = False
        ready_submit = int(green_sub.sum()) >= 12

        if ready_submit:
            ty_i, tx_i = np.where(green_sub)
        elif menu_open:
            # Find gray unchecked checkbox (189, 193, 198) inside dropdown y in [0.36, 0.62]
            chk = (np.abs(r - 189) < 12) & (np.abs(g - 193) < 12) & (np.abs(b - 198) < 12)
            chk[: int(0.35 * h), :] = False
            chk[int(0.64 * h) :, :] = False
            ty_i, tx_i = np.where(chk)
        else:
            # Closed slate menu button (140, 148, 158)
            mnu = (np.abs(r - 140) < 15) & (np.abs(g - 148) < 15) & (np.abs(b - 158) < 15)
            mnu[:hdr, :] = False
            ty_i, tx_i = np.where(mnu)

        if len(tx_i) == 0:
            return np.array([0.0, 0.0, -0.9], dtype=np.float32)
        tx = float((tx_i.mean() + 0.5) / w)
        ty = float((ty_i.mean() + 0.5) / h)
        if math.hypot(tx - cx, ty - cy) < 0.055:
            return np.array([0.0, 0.0, 0.95], dtype=np.float32)
        dx, dy = tx - cx, ty - cy
        n = max(1e-5, math.hypot(dx, dy))
        s = min(1.0, n / 0.13)
        return np.array([s * dx / n, s * dy / n, -0.9], dtype=np.float32)


class BreakoutClassicalPD:
    """Classical 1D PD + Velocity-Lead Paddle Servo for BreakoutWorldEnv (State & Vision CV)."""

    @staticmethod
    def privileged_pd(env: object) -> int:
        # Predict bounce intercept when ball is descending
        bx, by, vx, vy, px = env.bx, env.by, env.vx, env.vy, env.paddle_x  # type: ignore[attr-defined]
        if vy > 0 and by < 0.88:
            steps_to_pad = (0.86 - by) / max(1e-4, vy)
            pred_x = bx + vx * min(steps_to_pad, 14.0)
            while pred_x < 0.03 or pred_x > 0.97:
                if pred_x < 0.03:
                    pred_x = 0.06 - pred_x
                if pred_x > 0.97:
                    pred_x = 1.94 - pred_x
        else:
            pred_x = bx
        err = pred_x - px
        if err < -0.042:
            return 0  # LEFT
        if err > 0.042:
            return 2  # RIGHT
        return 1  # STAY

    @staticmethod
    def vision_cv_pd(rgb: np.ndarray) -> int:
        h, w, _ = rgb.shape
        arr = rgb.astype(np.int32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        # Cobalt paddle (26, 115, 232) in bottom strip y > 0.84
        pad_m = (b[int(0.84 * h) :, :] > 180) & ((b[int(0.84 * h) :, :] - r[int(0.84 * h) :, :]) > 120)
        _, px_i = np.where(pad_m)
        px = float((px_i.mean() + 0.5) / w) if len(px_i) > 0 else 0.5

        # Dark graphite ball (32, 33, 36) + pale blue echo trail (174, 203, 250)
        ball_m = (r < 65) & (g < 65) & (b < 70)
        by_i, bx_i = np.where(ball_m)
        if len(bx_i) == 0:
            return 1
        bx = float((bx_i.mean() + 0.5) / w)
        by = float((by_i.mean() + 0.5) / h)

        trail_m = (r > 155) & (r < 195) & (g > 185) & (g < 220) & (b > 235)
        ty_i, tx_i = np.where(trail_m)
        pred_x = bx
        if len(tx_i) > 0:
            vx = bx - float((tx_i.mean() + 0.5) / w)
            vy = by - float((ty_i.mean() + 0.5) / h)
            if vy > 0.005 and by < 0.86:
                pred_x = bx + vx * min((0.86 - by) / vy, 14.0)
                while pred_x < 0.03 or pred_x > 0.97:
                    if pred_x < 0.03:
                        pred_x = 0.06 - pred_x
                    if pred_x > 0.97:
                        pred_x = 1.94 - pred_x

        err = pred_x - px
        if err < -0.042:
            return 0
        if err > 0.042:
            return 2
        return 1


# ==============================================================================
# PART 2: REINFORCEMENT LEARNING SUITE (DRQ-SAC, PPO, GRU-PPO, OFFLINE IQL/TD3+BC, DDQN)
# ==============================================================================
def drq_random_shift(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ-v2 vectorized bilinear random-shift augmentation on (B, C, H, W) float tensors."""
    b, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device, dtype=torch.float32)[:h]
    arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2).unsqueeze(0).repeat(b, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, size=(b, 1, 1, 2), device=x.device, dtype=torch.float32)
    shift = shift * (2.0 / (h + 2 * pad))
    grid = base_grid + shift
    return F.grid_sample(xp.float(), grid, padding_mode="zeros", align_corners=False).to(x.dtype)


class SharedVisualBackbone(nn.Module):
    """Exact same ConvSpatialEncoder + 4x4 spatial readout pool as ContinuousActionJEPA."""

    def __init__(self, latent_dim: int = 256, in_channels: int = 3) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = ConvSpatialEncoder(latent_dim=latent_dim)
        if in_channels != 3:
            # Support stacked frames or obs+goal channel concat (e.g. 6 channels)
            old_conv = self.encoder.stem[0]
            self.encoder.stem[0] = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
            )
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(latent_dim, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 16, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        b, _, d = z.shape
        return self.spatial_proj(z.transpose(1, 2).reshape(b, d, 8, 8))


def _ortho_init(layer: nn.Linear, std: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ContinuousPPOAgent(nn.Module):
    """CleanRL-grade Continuous PPO supporting Pixel, Temporal-GRU Pixel (POMDPs), and State inputs."""

    def __init__(
        self,
        action_dim: int,
        obs_mode: str = "pixel",
        state_dim: int = 6,
        latent_dim: int = 256,
        temporal_gru: bool = False,
    ) -> None:
        super().__init__()
        self.obs_mode = obs_mode
        self.action_dim = action_dim
        self.temporal_gru = temporal_gru
        self.latent_dim = latent_dim

        if obs_mode == "pixel":
            self.backbone: nn.Module = SharedVisualBackbone(latent_dim=latent_dim, in_channels=3)
        else:
            self.backbone = nn.Sequential(
                _ortho_init(nn.Linear(state_dim, latent_dim)),
                nn.Tanh(),
                _ortho_init(nn.Linear(latent_dim, latent_dim)),
                nn.Tanh(),
            )
        self.gru = nn.GRUCell(latent_dim, latent_dim) if temporal_gru else None
        self.actor_mean = nn.Sequential(
            _ortho_init(nn.Linear(latent_dim, 256)),
            nn.Tanh(),
            _ortho_init(nn.Linear(256, action_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, action_dim), -0.35))
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(latent_dim, 256)),
            nn.Tanh(),
            _ortho_init(nn.Linear(256, 1), std=1.0),
        )

    def encode_obs(self, obs: torch.Tensor, h_prev: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        feat = self.backbone(obs)
        if self.gru is not None:
            if h_prev is None:
                h_prev = torch.zeros(feat.shape[0], self.latent_dim, device=feat.device, dtype=feat.dtype)
            h_next = self.gru(feat, h_prev)
            return h_next, h_next
        return feat, None

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        h_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        feat, h_next = self.encode_obs(obs, h_prev)
        mean = torch.tanh(self.actor_mean(feat.float()))
        std = torch.exp(self.actor_logstd.clamp(-3.0, 0.5)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        val = self.critic(feat.float()).squeeze(-1)
        return action.clamp(-1.0, 1.0), logprob, entropy, val, h_next

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor, h_prev: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        feat, h_next = self.encode_obs(obs, h_prev)
        return torch.tanh(self.actor_mean(feat.float())), h_next


class SquashedGaussianActor(nn.Module):
    def __init__(self, feat_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.mu = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)

    def sample(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(feat.float())
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        std = log_std.exp()
        normal = torch.distributions.Normal(mu, std)
        u = normal.rsample()
        a = torch.tanh(u)
        log_p = normal.log_prob(u) - torch.log(1.0 - a.pow(2) + 1e-6)
        return a, log_p.sum(dim=-1)

    @torch.no_grad()
    def deterministic(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mu(self.net(feat.float())))


class TwinQCritic(nn.Module):
    def __init__(self, feat_dim: int, action_dim: int) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.LayerNorm(feat_dim + action_dim),
            nn.Linear(feat_dim + action_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        self.q2 = nn.Sequential(
            nn.LayerNorm(feat_dim + action_dim),
            nn.Linear(feat_dim + action_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, feat: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([feat.float(), action.float()], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ContinuousSACAgent(nn.Module):
    """DrQ-SAC (for 64x64 RGB pixels) & State-SAC (for privileged state vectors)."""

    def __init__(
        self,
        action_dim: int,
        obs_mode: str = "pixel",
        state_dim: int = 6,
        latent_dim: int = 256,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.obs_mode = obs_mode
        self.action_dim = action_dim
        if obs_mode == "pixel":
            self.encoder: nn.Module = SharedVisualBackbone(latent_dim=latent_dim, in_channels=in_channels)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(state_dim, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.SiLU(),
                nn.Linear(latent_dim, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.SiLU(),
            )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.actor = SquashedGaussianActor(latent_dim, action_dim)
        self.critic = TwinQCritic(latent_dim, action_dim)
        self.target_critic = copy.deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.15), dtype=torch.float32))

    @torch.no_grad()
    def soft_update(self, tau: float = 0.01) -> None:
        for p, pt in zip(self.critic.parameters(), self.target_critic.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        feat = self.encoder(obs)
        if deterministic:
            return self.actor.deterministic(feat)
        a, _ = self.actor.sample(feat)
        return a


class OfflinePixelIQL(nn.Module):
    """Implicit Q-Learning (Kostrikov et al. 2022) with DrQ augmentation on fixed 20k pixel datasets."""

    def __init__(self, action_dim: int, latent_dim: int = 256, in_channels: int = 6) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.encoder = SharedVisualBackbone(latent_dim=latent_dim, in_channels=in_channels)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.critic = TwinQCritic(latent_dim, action_dim)
        self.target_critic = copy.deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self.v_net = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        self.actor = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, action_dim),
            nn.Tanh(),
        )

    @torch.no_grad()
    def soft_update(self, tau: float = 0.01) -> None:
        for p, pt in zip(self.critic.parameters(), self.target_critic.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    @torch.no_grad()
    def act(self, x_cat: torch.Tensor) -> torch.Tensor:
        return self.actor(self.encoder(x_cat).float())


class OfflinePixelTD3BC(nn.Module):
    """TD3+BC (Fujimoto & Gu 2021) with DrQ augmentation on fixed 20k pixel datasets."""

    def __init__(self, action_dim: int, latent_dim: int = 256, in_channels: int = 6) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.encoder = SharedVisualBackbone(latent_dim=latent_dim, in_channels=in_channels)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.critic = TwinQCritic(latent_dim, action_dim)
        self.target_critic = copy.deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self.actor = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, action_dim),
            nn.Tanh(),
        )
        self.target_actor = copy.deepcopy(self.actor)
        for p in self.target_actor.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def soft_update(self, tau: float = 0.01) -> None:
        for p, pt in zip(self.critic.parameters(), self.target_critic.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, pt in zip(self.actor.parameters(), self.target_actor.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    @torch.no_grad()
    def act(self, x_cat: torch.Tensor) -> torch.Tensor:
        return self.actor(self.encoder(x_cat).float())


class DiscretePPOAgent(nn.Module):
    """Discrete-Action Pixel-PPO (for Breakout, 2048, Sokoban)."""

    def __init__(self, num_actions: int, in_channels: int = 3, latent_dim: int = 256) -> None:
        super().__init__()
        self.backbone = SharedVisualBackbone(latent_dim=latent_dim, in_channels=in_channels)
        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(latent_dim, 256)),
            nn.GELU(),
            _ortho_init(nn.Linear(256, num_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(latent_dim, 256)),
            nn.GELU(),
            _ortho_init(nn.Linear(256, 1), std=1.0),
        )

    def get_action_and_value(
        self, obs: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.backbone(obs).float()
        logits = self.actor(feat)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(feat).squeeze(-1)

    @torch.no_grad()
    def act_greedy(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.backbone(obs).float()).argmax(dim=-1)


class DuelingDoubleDQN(nn.Module):
    """Dueling Double-DQN with DrQ shift augmentation for discrete visual probes."""

    def __init__(self, num_actions: int, in_channels: int = 3, latent_dim: int = 256) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.backbone = SharedVisualBackbone(latent_dim=latent_dim, in_channels=in_channels)
        self.val_stream = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, 128), nn.SiLU(), nn.Linear(128, 1))
        self.adv_stream = nn.Sequential(
            nn.LayerNorm(latent_dim), nn.Linear(latent_dim, 128), nn.SiLU(), nn.Linear(128, num_actions)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(obs).float()
        v = self.val_stream(feat)
        a = self.adv_stream(feat)
        return v + (a - a.mean(dim=-1, keepdim=True))


# ==============================================================================
# PART 3: FAST GPU TRAINING LOOPS FOR ONLINE & OFFLINE RL
# ==============================================================================
def _full_state_obs(env: object) -> np.ndarray:
    """Privileged full state vector INCLUDING goal coordinates so State-RL is 100% Markovian."""
    sv = env.state_vector()  # type: ignore[attr-defined]
    extra: List[float] = []
    if hasattr(env, "gx") and hasattr(env, "gy") and env.name == "pusht":  # type: ignore[attr-defined]
        extra = [float(env.gx), float(env.gy), math.cos(float(env.gtheta)), math.sin(float(env.gtheta))]  # type: ignore[attr-defined]
    elif hasattr(env, "btn_menu"):  # StatefulGUICUAEnv
        extra = [
            float(env.btn_menu[0]), float(env.btn_menu[1]),  # type: ignore[attr-defined]
            float(env.chk_sync[0]), float(env.chk_sync[1]),  # type: ignore[attr-defined]
            float(env.btn_trap[0]), float(env.btn_trap[1]),  # type: ignore[attr-defined]
            float(env.btn_submit[0]), float(env.btn_submit[1]),  # type: ignore[attr-defined]
        ]
    if not extra:
        return sv
    return np.concatenate([sv, np.array(extra, dtype=np.float32)], axis=0)


def train_online_ppo(
    env_fn: Callable[[int], object],
    device: torch.device,
    total_steps: int = 20000,
    obs_mode: str = "pixel",
    temporal_gru: bool = False,
    num_envs: int = 16,
    rollout_len: int = 125,
    lr: float = 3e-4,
    seed: int = 42,
) -> Tuple[ContinuousPPOAgent, Dict]:
    """Trains Continuous PPO (Pixel, GRU-Pixel, or Privileged State) for exact `total_steps` env interactions."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    envs = [env_fn(seed * 1000 + i) for i in range(num_envs)]
    action_dim = int(envs[0].action_dim)  # type: ignore[attr-defined]
    s0_vec = _full_state_obs(envs[0])
    state_dim = int(s0_vec.shape[0])

    agent = ContinuousPPOAgent(
        action_dim=action_dim,
        obs_mode=obs_mode,
        state_dim=state_dim,
        temporal_gru=temporal_gru,
    ).to(device).train()
    opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)

    def _get_batch_obs() -> torch.Tensor:
        if obs_mode == "pixel":
            arr = np.stack([e.render_rgb(64) for e in envs], axis=0)  # type: ignore[attr-defined]
            return torch.from_numpy(arr).permute(0, 3, 1, 2).float().to(device).div_(255.0)
        arr = np.stack([_full_state_obs(e) for e in envs], axis=0)
        return torch.from_numpy(arr).float().to(device)

    obs = _get_batch_obs()
    h_cur = torch.zeros(num_envs, agent.latent_dim, device=device) if temporal_gru else None
    ep_counter = num_envs
    train_traps = 0
    train_episodes = 0

    batch_steps = num_envs * rollout_len
    num_updates = max(1, total_steps // batch_steps)
    obs_shape = (3, 64, 64) if obs_mode == "pixel" else (state_dim,)

    t0 = time.perf_counter()
    for upd in range(num_updates):
        frac = 1.0 - upd / float(num_updates)
        opt.param_groups[0]["lr"] = lr * max(0.1, frac)

        b_obs = torch.zeros((rollout_len, num_envs) + obs_shape, device=device)
        b_act = torch.zeros((rollout_len, num_envs, action_dim), device=device)
        b_logp = torch.zeros((rollout_len, num_envs), device=device)
        b_rew = torch.zeros((rollout_len, num_envs), device=device)
        b_done = torch.zeros((rollout_len, num_envs), device=device)
        b_val = torch.zeros((rollout_len, num_envs), device=device)
        b_hid = torch.zeros((rollout_len, num_envs, agent.latent_dim), device=device) if temporal_gru else None

        for t in range(rollout_len):
            b_obs[t] = obs
            if b_hid is not None and h_cur is not None:
                b_hid[t] = h_cur
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(obs_mode == "pixel")):
                act, logp, _, val, h_next = agent.get_action_and_value(obs, h_prev=h_cur)
            b_act[t] = act
            b_logp[t] = logp
            b_val[t] = val
            h_cur = h_next

            act_np = act.float().cpu().numpy()
            for i, e in enumerate(envs):
                res = e.step(act_np[i])  # type: ignore[attr-defined]
                b_rew[t, i] = float(res.reward)
                b_done[t, i] = 1.0 if res.done else 0.0
                if res.done:
                    train_episodes += 1
                    if res.info.get("trapped", False) or res.info.get("crashed", False):
                        train_traps += 1
                    ep_counter += 1
                    e.reset(seed=seed * 1000 + ep_counter)  # type: ignore[attr-defined]
                    if h_cur is not None:
                        h_cur[i].zero_()
            obs = _get_batch_obs()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(obs_mode == "pixel")):
            _, _, _, next_val, _ = agent.get_action_and_value(obs, h_prev=h_cur)
        adv = torch.zeros_like(b_rew)
        lastgaelam = torch.zeros(num_envs, device=device)
        for t in reversed(range(rollout_len)):
            nonterm = 1.0 - b_done[t]
            nv = next_val if t == rollout_len - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.94 * nv * nonterm - b_val[t]
            lastgaelam = delta + 0.94 * 0.95 * nonterm * lastgaelam
            adv[t] = lastgaelam
        ret = adv + b_val

        f_obs = b_obs.reshape((-1,) + obs_shape)
        f_act = b_act.reshape(-1, action_dim)
        f_logp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)
        f_hid = b_hid.reshape(-1, agent.latent_dim) if b_hid is not None else None

        n_b = f_obs.shape[0]
        for _ in range(4):
            perm = torch.randperm(n_b, device=device)
            for start in range(0, n_b, 256):
                mb = perm[start : start + 256]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(obs_mode == "pixel")):
                    _, newlogp, ent, newval, _ = agent.get_action_and_value(
                        f_obs[mb],
                        action=f_act[mb],
                        h_prev=None if f_hid is None else f_hid[mb],
                    )
                    logratio = (newlogp - f_logp[mb]).clamp(-10.0, 10.0)
                    ratio = logratio.exp()
                    mb_adv = (f_adv[mb] - f_adv[mb].mean()) / (f_adv[mb].std() + 1e-8)
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 0.8, 1.2)
                    pg_loss = torch.max(pg1, pg2).mean()
                    v_loss = 0.5 * F.smooth_l1_loss(newval.float(), f_ret[mb].float())
                    loss = pg_loss + 0.5 * v_loss - 0.005 * ent.mean()
                if torch.isfinite(loss):
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    opt.step()

    agent.eval()
    return agent, {
        "train_time_s": round(time.perf_counter() - t0, 1),
        "env_steps": num_updates * batch_steps,
        "train_episodes": train_episodes,
        "train_trap_or_crash_episodes": train_traps,
    }


def train_online_sac(
    env_fn: Callable[[int], object],
    device: torch.device,
    total_steps: int = 20000,
    obs_mode: str = "pixel",
    num_envs: int = 10,
    batch_size: int = 128,
    lr: float = 3e-4,
    seed: int = 42,
) -> Tuple[ContinuousSACAgent, Dict]:
    """Trains Online DrQ-SAC (pixel) or State-SAC for exact `total_steps` env steps."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    envs = [env_fn(seed * 1000 + i) for i in range(num_envs)]
    action_dim = int(envs[0].action_dim)  # type: ignore[attr-defined]
    state_dim = int(_full_state_obs(envs[0]).shape[0])

    agent = ContinuousSACAgent(action_dim=action_dim, obs_mode=obs_mode, state_dim=state_dim).to(device).train()
    critic_opt = torch.optim.AdamW(
        list(agent.encoder.parameters()) + list(agent.critic.parameters()), lr=lr, weight_decay=1e-4
    )
    actor_opt = torch.optim.AdamW(agent.actor.parameters(), lr=lr, weight_decay=1e-4)
    alpha_opt = torch.optim.Adam([agent.log_alpha], lr=lr)
    target_entropy = -float(action_dim)

    cap = min(total_steps + num_envs, 105000)
    if obs_mode == "pixel":
        buf_s = torch.empty((cap, 3, 64, 64), dtype=torch.uint8, device=device)
        buf_ns = torch.empty((cap, 3, 64, 64), dtype=torch.uint8, device=device)
    else:
        buf_s = torch.empty((cap, state_dim), dtype=torch.float32, device=device)
        buf_ns = torch.empty((cap, state_dim), dtype=torch.float32, device=device)
    buf_a = torch.empty((cap, action_dim), dtype=torch.float32, device=device)
    buf_r = torch.empty((cap,), dtype=torch.float32, device=device)
    buf_d = torch.empty((cap,), dtype=torch.float32, device=device)

    def _snap() -> torch.Tensor:
        if obs_mode == "pixel":
            arr = np.stack([e.render_rgb(64) for e in envs], axis=0)  # type: ignore[attr-defined]
            return torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
        arr = np.stack([_full_state_obs(e) for e in envs], axis=0)
        return torch.from_numpy(arr).float().to(device)

    cur_s = _snap()
    ptr = 0
    size = 0
    warmup = min(1500, total_steps // 6)
    ep_counter = num_envs
    train_traps = 0
    train_episodes = 0

    t0 = time.perf_counter()
    steps_done = 0
    while steps_done < total_steps:
        if steps_done < warmup:
            act_np = rng.uniform(-1.0, 1.0, size=(num_envs, action_dim)).astype(np.float32)
        else:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(obs_mode == "pixel")):
                inp = cur_s.float().div_(255.0) if obs_mode == "pixel" else cur_s
                act_np = agent.act(inp, deterministic=False).float().cpu().numpy()

        rews = np.zeros(num_envs, dtype=np.float32)
        dones = np.zeros(num_envs, dtype=np.float32)
        next_list = []
        for i, e in enumerate(envs):
            res = e.step(act_np[i])  # type: ignore[attr-defined]
            rews[i] = float(res.reward)
            dones[i] = 1.0 if res.done else 0.0
            if obs_mode == "pixel":
                next_list.append(res.obs_rgb)
            else:
                next_list.append(_full_state_obs(e))
            if res.done:
                train_episodes += 1
                if res.info.get("trapped", False) or res.info.get("crashed", False):
                    train_traps += 1
                ep_counter += 1
                e.reset(seed=seed * 1000 + ep_counter)  # type: ignore[attr-defined]

        if obs_mode == "pixel":
            ns_term = torch.from_numpy(np.stack(next_list, axis=0)).permute(0, 3, 1, 2).to(device)
        else:
            ns_term = torch.from_numpy(np.stack(next_list, axis=0)).float().to(device)

        end = ptr + num_envs
        if end <= cap:
            buf_s[ptr:end] = cur_s
            buf_ns[ptr:end] = ns_term
            buf_a[ptr:end] = torch.from_numpy(act_np).to(device)
            buf_r[ptr:end] = torch.from_numpy(rews).to(device)
            buf_d[ptr:end] = torch.from_numpy(dones).to(device)
        ptr = end % cap
        size = min(cap, size + num_envs)
        steps_done += num_envs
        cur_s = _snap()

        if size >= max(warmup, batch_size):
            # 2 gradient updates per 10 env steps -> 4,000 updates for 20k steps, 20,000 for 100k steps
            n_upd = 2
            for _ in range(n_upd):
                idx = torch.randint(0, size, (batch_size,), device=device)
                if obs_mode == "pixel":
                    sb = drq_random_shift(buf_s[idx].float().div_(255.0))
                    nsb = drq_random_shift(buf_ns[idx].float().div_(255.0))
                else:
                    sb = buf_s[idx]
                    nsb = buf_ns[idx]
                ab = buf_a[idx]
                rb = buf_r[idx]
                db = buf_d[idx]

                alpha = agent.log_alpha.exp().detach()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(obs_mode == "pixel")):
                    n_feat_actor = agent.encoder(nsb)
                    na, n_logp = agent.actor.sample(n_feat_actor)
                    n_feat_targ = agent.target_encoder(nsb)
                    tq1, tq2 = agent.target_critic(n_feat_targ, na)
                    tq = torch.min(tq1, tq2) - alpha * n_logp
                    y = rb + 0.94 * (1.0 - db) * tq.float()

                critic_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(obs_mode == "pixel")):
                    feat = agent.encoder(sb)
                    q1, q2 = agent.critic(feat, ab)
                    c_loss = F.smooth_l1_loss(q1.float(), y) + F.smooth_l1_loss(q2.float(), y)
                if torch.isfinite(c_loss):
                    c_loss.backward()
                    nn.utils.clip_grad_norm_(list(agent.encoder.parameters()) + list(agent.critic.parameters()), 2.0)
                    critic_opt.step()

                # Detach encoder features for actor update (DrQ-v2 / SAC+AE rule!)
                feat_det = feat.detach()
                actor_opt.zero_grad(set_to_none=True)
                pi_a, logp_pi = agent.actor.sample(feat_det)
                q1_pi, q2_pi = agent.critic(feat_det, pi_a)
                a_loss = (alpha * logp_pi - torch.min(q1_pi, q2_pi)).mean()
                if torch.isfinite(a_loss):
                    a_loss.backward()
                    nn.utils.clip_grad_norm_(agent.actor.parameters(), 2.0)
                    actor_opt.step()

                alpha_opt.zero_grad(set_to_none=True)
                al_loss = -(agent.log_alpha * (logp_pi.detach() + target_entropy)).mean()
                al_loss.backward()
                alpha_opt.step()
                agent.log_alpha.data.clamp_(-5.0, 0.5)

                agent.soft_update(tau=0.01)

    agent.eval()
    return agent, {
        "train_time_s": round(time.perf_counter() - t0, 1),
        "env_steps": steps_done,
        "train_episodes": train_episodes,
        "train_trap_or_crash_episodes": train_traps,
    }


def train_offline_iql(
    data: Dict[str, torch.Tensor],
    device: torch.device,
    action_dim: int,
    steps: int = 2400,
    expectile: float = 0.70,
    beta: float = 3.0,
    lr: float = 5e-4,
) -> Tuple[OfflinePixelIQL, float]:
    """Trains Offline Goal-Conditioned Pixel-IQL on the exact same 20k dataset as JEPA."""
    torch.manual_seed(42)
    np.random.seed(42)
    model = OfflinePixelIQL(action_dim=action_dim, in_channels=6).to(device).train()
    opt_q = torch.optim.AdamW(list(model.encoder.parameters()) + list(model.critic.parameters()), lr=lr, weight_decay=1e-4)
    opt_v = torch.optim.AdamW(model.v_net.parameters(), lr=lr, weight_decay=1e-4)
    opt_pi = torch.optim.AdamW(model.actor.parameters(), lr=lr, weight_decay=1e-4)

    x_gpu = data["x_u8"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    a_gpu = data["a"][:, 0, :action_dim].to(device)
    r_gpu = data["r"][:, 0].to(device)
    d_gpu = data["done"][:, 0].float().to(device) if "done" in data else torch.zeros_like(r_gpu)
    n = x_gpu.shape[0]

    t0 = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(0, n, (128,), device=device)
        s0 = x_gpu[idx, 0].float().div_(255.0)
        s1 = x_gpu[idx, 1].float().div_(255.0)
        sg = xg_gpu[idx].float().div_(255.0)
        x0_cat = drq_random_shift(torch.cat([s0, sg], dim=1))
        x1_cat = drq_random_shift(torch.cat([s1, sg], dim=1))
        ab = a_gpu[idx]
        rb = r_gpu[idx]
        db = d_gpu[idx]

        # 1. Critic Bellman update using V(s')
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f1 = model.target_encoder(x1_cat)
            v_next = model.v_net(f1.float()).squeeze(-1)
            q_targ = rb + 0.94 * (1.0 - db) * v_next

        opt_q.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f0 = model.encoder(x0_cat)
            q1, q2 = model.critic(f0, ab)
            lq = F.smooth_l1_loss(q1.float(), q_targ) + F.smooth_l1_loss(q2.float(), q_targ)
        lq.backward()
        nn.utils.clip_grad_norm_(list(model.encoder.parameters()) + list(model.critic.parameters()), 1.5)
        opt_q.step()

        # 2. Expectile Value update + Advantage-Weighted Actor update on detached features
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f0_t = model.target_encoder(x0_cat)
            tq1, tq2 = model.target_critic(f0_t, ab)
            q_min = torch.min(tq1.float(), tq2.float())
        f0_det = f0.detach().float()

        opt_v.zero_grad(set_to_none=True)
        v_pred = model.v_net(f0_det).squeeze(-1)
        diff = q_min - v_pred
        weight = torch.where(diff > 0, expectile, 1.0 - expectile)
        lv = (weight * diff.pow(2)).mean()
        lv.backward()
        opt_v.step()

        opt_pi.zero_grad(set_to_none=True)
        adv_w = torch.exp(beta * (q_min - v_pred.detach())).clamp(max=50.0)
        pi_pred = model.actor(f0_det)
        lpi = (adv_w.unsqueeze(-1) * (pi_pred - ab).pow(2)).mean()
        lpi.backward()
        opt_pi.step()

        model.soft_update(tau=0.01)

    model.eval()
    return model, round(time.perf_counter() - t0, 1)


def train_offline_td3bc(
    data: Dict[str, torch.Tensor],
    device: torch.device,
    action_dim: int,
    steps: int = 2400,
    alpha_bc: float = 2.5,
    lr: float = 5e-4,
) -> Tuple[OfflinePixelTD3BC, float]:
    """Trains Offline Goal-Conditioned Pixel-TD3+BC on the exact same 20k dataset as JEPA."""
    torch.manual_seed(42)
    np.random.seed(42)
    model = OfflinePixelTD3BC(action_dim=action_dim, in_channels=6).to(device).train()
    opt_q = torch.optim.AdamW(list(model.encoder.parameters()) + list(model.critic.parameters()), lr=lr, weight_decay=1e-4)
    opt_pi = torch.optim.AdamW(model.actor.parameters(), lr=lr, weight_decay=1e-4)

    x_gpu = data["x_u8"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    a_gpu = data["a"][:, 0, :action_dim].to(device)
    r_gpu = data["r"][:, 0].to(device)
    d_gpu = data["done"][:, 0].float().to(device) if "done" in data else torch.zeros_like(r_gpu)
    n = x_gpu.shape[0]

    t0 = time.perf_counter()
    for step_i in range(steps):
        idx = torch.randint(0, n, (128,), device=device)
        s0 = x_gpu[idx, 0].float().div_(255.0)
        s1 = x_gpu[idx, 1].float().div_(255.0)
        sg = xg_gpu[idx].float().div_(255.0)
        x0_cat = drq_random_shift(torch.cat([s0, sg], dim=1))
        x1_cat = drq_random_shift(torch.cat([s1, sg], dim=1))
        ab = a_gpu[idx]
        rb = r_gpu[idx]
        db = d_gpu[idx]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f1 = model.target_encoder(x1_cat)
            noise = (torch.randn_like(ab) * 0.15).clamp(-0.35, 0.35)
            na = (model.target_actor(f1.float()) + noise).clamp(-1.0, 1.0)
            tq1, tq2 = model.target_critic(f1, na)
            y = rb + 0.94 * (1.0 - db) * torch.min(tq1.float(), tq2.float())

        opt_q.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f0 = model.encoder(x0_cat)
            q1, q2 = model.critic(f0, ab)
            lq = F.smooth_l1_loss(q1.float(), y) + F.smooth_l1_loss(q2.float(), y)
        lq.backward()
        nn.utils.clip_grad_norm_(list(model.encoder.parameters()) + list(model.critic.parameters()), 1.5)
        opt_q.step()

        if step_i % 2 == 0:
            f0_det = f0.detach().float()
            opt_pi.zero_grad(set_to_none=True)
            pi_a = model.actor(f0_det)
            q_pi, _ = model.critic(f0_det, pi_a)
            lmbda = alpha_bc / (q_pi.abs().mean().detach() + 1e-5)
            lpi = -lmbda * q_pi.mean() + F.mse_loss(pi_a, ab)
            lpi.backward()
            opt_pi.step()
            model.soft_update(tau=0.01)

    model.eval()
    return model, round(time.perf_counter() - t0, 1)


def train_discrete_ppo(
    step_env_fn: Callable[[object, int], Tuple[np.ndarray, float, bool, Dict]],
    make_env_fn: Callable[[int], Tuple[object, np.ndarray]],
    num_actions: int,
    device: torch.device,
    total_steps: int = 20000,
    in_channels: int = 3,
    num_envs: int = 16,
    rollout_len: int = 125,
    lr: float = 3e-4,
    seed: int = 42,
) -> Tuple[DiscretePPOAgent, float]:
    """Generic CleanRL-style Discrete Pixel-PPO for Breakout, 2048, and Sokoban."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    envs_and_obs = [make_env_fn(seed * 1000 + i) for i in range(num_envs)]
    envs = [eo[0] for eo in envs_and_obs]
    obs_np = np.stack([eo[1] for eo in envs_and_obs], axis=0)

    agent = DiscretePPOAgent(num_actions=num_actions, in_channels=in_channels).to(device).train()
    opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    obs = torch.from_numpy(obs_np).permute(0, 3, 1, 2).float().to(device).div_(255.0)
    ep_counter = num_envs

    batch_steps = num_envs * rollout_len
    num_updates = max(1, total_steps // batch_steps)
    t0 = time.perf_counter()

    for upd in range(num_updates):
        opt.param_groups[0]["lr"] = lr * max(0.1, 1.0 - upd / float(num_updates))
        b_obs = torch.zeros((rollout_len, num_envs, in_channels, 64, 64), device=device)
        b_act = torch.zeros((rollout_len, num_envs), dtype=torch.long, device=device)
        b_logp = torch.zeros((rollout_len, num_envs), device=device)
        b_rew = torch.zeros((rollout_len, num_envs), device=device)
        b_done = torch.zeros((rollout_len, num_envs), device=device)
        b_val = torch.zeros((rollout_len, num_envs), device=device)

        for t in range(rollout_len):
            b_obs[t] = obs
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act, logp, _, val = agent.get_action_and_value(obs)
            b_act[t] = act
            b_logp[t] = logp
            b_val[t] = val

            act_cpu = act.cpu().numpy()
            next_obs_list = []
            for i in range(num_envs):
                n_rgb, r_i, d_i, _ = step_env_fn(envs[i], int(act_cpu[i]))
                b_rew[t, i] = float(r_i)
                b_done[t, i] = 1.0 if d_i else 0.0
                if d_i:
                    ep_counter += 1
                    envs[i], n_rgb = make_env_fn(seed * 1000 + ep_counter)
                next_obs_list.append(n_rgb)
            obs = torch.from_numpy(np.stack(next_obs_list, axis=0)).permute(0, 3, 1, 2).float().to(device).div_(255.0)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, _, next_val = agent.get_action_and_value(obs)
        adv = torch.zeros_like(b_rew)
        lastgaelam = torch.zeros(num_envs, device=device)
        for t in reversed(range(rollout_len)):
            nonterm = 1.0 - b_done[t]
            nv = next_val if t == rollout_len - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.96 * nv * nonterm - b_val[t]
            lastgaelam = delta + 0.96 * 0.95 * nonterm * lastgaelam
            adv[t] = lastgaelam
        ret = adv + b_val

        f_obs = b_obs.reshape(-1, in_channels, 64, 64)
        f_act = b_act.reshape(-1)
        f_logp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)
        n_b = f_obs.shape[0]
        for _ in range(4):
            perm = torch.randperm(n_b, device=device)
            for start in range(0, n_b, 256):
                mb = perm[start : start + 256]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, newlogp, ent, newval = agent.get_action_and_value(f_obs[mb], f_act[mb])
                    ratio = (newlogp - f_logp[mb]).clamp(-10.0, 10.0).exp()
                    mb_adv = (f_adv[mb] - f_adv[mb].mean()) / (f_adv[mb].std() + 1e-8)
                    pg = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 0.8, 1.2)).mean()
                    vl = 0.5 * F.smooth_l1_loss(newval.float(), f_ret[mb].float())
                    loss = pg + 0.5 * vl - 0.01 * ent.mean()
                if torch.isfinite(loss):
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    opt.step()

    agent.eval()
    return agent, round(time.perf_counter() - t0, 1)


def train_dueling_ddqn(
    step_env_fn: Callable[[object, int], Tuple[np.ndarray, float, bool, Dict]],
    make_env_fn: Callable[[int], Tuple[object, np.ndarray]],
    num_actions: int,
    device: torch.device,
    total_steps: int = 20000,
    in_channels: int = 3,
    num_envs: int = 10,
    batch_size: int = 128,
    lr: float = 3e-4,
    seed: int = 42,
) -> Tuple[DuelingDoubleDQN, float]:
    """Trains Dueling Double-DQN with DrQ augmentation on Breakout, 2048, or Sokoban."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    envs_and_obs = [make_env_fn(seed * 1000 + i) for i in range(num_envs)]
    envs = [eo[0] for eo in envs_and_obs]
    cur_np = np.stack([eo[1] for eo in envs_and_obs], axis=0)

    q_net = DuelingDoubleDQN(num_actions=num_actions, in_channels=in_channels).to(device).train()
    targ_net = copy.deepcopy(q_net)
    for p in targ_net.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(q_net.parameters(), lr=lr, weight_decay=1e-4)

    cap = min(total_steps + num_envs, 105000)
    buf_s = torch.empty((cap, in_channels, 64, 64), dtype=torch.uint8, device=device)
    buf_ns = torch.empty((cap, in_channels, 64, 64), dtype=torch.uint8, device=device)
    buf_a = torch.empty((cap,), dtype=torch.long, device=device)
    buf_r = torch.empty((cap,), dtype=torch.float32, device=device)
    buf_d = torch.empty((cap,), dtype=torch.float32, device=device)

    cur_s = torch.from_numpy(cur_np).permute(0, 3, 1, 2).to(device)
    ptr, size, steps_done, ep_counter = 0, 0, 0, num_envs
    warmup = min(1500, total_steps // 6)
    t0 = time.perf_counter()

    while steps_done < total_steps:
        eps = max(0.05, 1.0 - steps_done / float(max(1, int(total_steps * 0.55))))
        if steps_done < warmup:
            act_np = rng.integers(0, num_actions, size=(num_envs,))
        else:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_vals = q_net(cur_s.float().div_(255.0))
                greedy = q_vals.argmax(dim=-1).cpu().numpy()
            rand_a = rng.integers(0, num_actions, size=(num_envs,))
            mask = rng.random(size=(num_envs,)) < eps
            act_np = np.where(mask, rand_a, greedy)

        rews = np.zeros(num_envs, dtype=np.float32)
        dones = np.zeros(num_envs, dtype=np.float32)
        term_obs_list, reset_obs_list = [], []
        for i in range(num_envs):
            n_rgb, r_i, d_i, _ = step_env_fn(envs[i], int(act_np[i]))
            rews[i] = float(r_i)
            dones[i] = 1.0 if d_i else 0.0
            term_obs_list.append(n_rgb)
            if d_i:
                ep_counter += 1
                envs[i], r_rgb = make_env_fn(seed * 1000 + ep_counter)
                reset_obs_list.append(r_rgb)
            else:
                reset_obs_list.append(n_rgb)

        end = ptr + num_envs
        if end <= cap:
            buf_s[ptr:end] = cur_s
            buf_ns[ptr:end] = torch.from_numpy(np.stack(term_obs_list, axis=0)).permute(0, 3, 1, 2).to(device)
            buf_a[ptr:end] = torch.from_numpy(act_np).long().to(device)
            buf_r[ptr:end] = torch.from_numpy(rews).to(device)
            buf_d[ptr:end] = torch.from_numpy(dones).to(device)
        ptr = end % cap
        size = min(cap, size + num_envs)
        steps_done += num_envs
        cur_s = torch.from_numpy(np.stack(reset_obs_list, axis=0)).permute(0, 3, 1, 2).to(device)

        if size >= max(warmup, batch_size):
            for _ in range(2):
                idx = torch.randint(0, size, (batch_size,), device=device)
                sb = drq_random_shift(buf_s[idx].float().div_(255.0))
                nsb = drq_random_shift(buf_ns[idx].float().div_(255.0))
                ab = buf_a[idx]
                rb = buf_r[idx]
                db = buf_d[idx]

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    next_a = q_net(nsb).argmax(dim=-1, keepdim=True)
                    next_q = targ_net(nsb).gather(1, next_a).squeeze(1).float()
                    y = rb + 0.96 * (1.0 - db) * next_q

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    q_pred = q_net(sb).gather(1, ab.unsqueeze(1)).squeeze(1).float()
                    loss = F.smooth_l1_loss(q_pred, y)
                if torch.isfinite(loss):
                    loss.backward()
                    nn.utils.clip_grad_norm_(q_net.parameters(), 2.0)
                    opt.step()

                for p, pt in zip(q_net.parameters(), targ_net.parameters()):
                    pt.data.mul_(0.99).add_(p.data, alpha=0.01)

    q_net.eval()
    return q_net, round(time.perf_counter() - t0, 1)
