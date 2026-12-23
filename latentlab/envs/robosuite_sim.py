"""Real 3D MuJoCo 7-DoF Franka Emika Panda Manipulation Suite (`Tier 2: Sim-Simple` & `Tier 3: Sim-Hard`).

Wraps `robosuite` + `mujoco` (`OSC_POSITION` 4D continuous control `[dx, dy, dz, gripper]`, hardware
EGL offscreen 3D rendering, optional dual-camera `frontview` + `robot0_eye_in_hand` wrist PiP inset,
and OOD lighting/camera perturbation):

  - Tier 2 (`Sim-Simple` — Single-Stage 3D Rigid/Contact Manipulation):
      1. `PandaLiftSimEnv`          (`Lift`: 3D reach, jaw align, grasp dwell, vertical lift)
      2. `PandaWipeSimEnv`          (`Wipe`: 3D continuous tabletop contact-force surface wiping)
  - Tier 3 (`Sim-Hard` — Multi-Stage 3D Articulated Mechanisms, Stacking & Multi-Bin Sorting):
      3. `PandaDoorHardEnv`         (`Door`: grasp brass handle -> rotate latch >=1.05 rad -> swing door >0.30 rad)
      4. `PandaStackHardEnv`        (`Stack`: 2-stage grasp CubeA -> transport -> SE(3) stack onto CubeB + wrist PiP)
      5. `PandaPickPlaceHardEnv`    (`PickPlaceBread`: cluttered bin grasp -> clear partition wall -> target bin + retract)

Note: Requires `mujoco` and `robosuite` (available in the `libero-mj332-py310` conda env or via
`pip install mujoco robosuite`). Import-guarded so lightweight CPU unit tests run without MuJoCo.
"""

from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from latentlab.envs.pusht import ContinuousStepResult


def has_robosuite() -> bool:
    try:
        import mujoco  # noqa: F401
        import robosuite  # noqa: F401

        return True
    except Exception:
        return False


class RobosuitePandaSimEnv:
    """Unified 3D MuJoCo 7-DoF Franka Panda wrapper for LatentBench-Robo (`Lite` 64px 4D & `Std` 128px Dual-Cam 7D).

    Supports:
      - `protocol="lite"` (default, v1.8 compatible): `64x64` RGB (optional wrist PiP) + `4D OSC_POSITION`
      - `protocol="std"`  (v2.0 Robo-Std): independent `128x128` `agentview` + `wrist` cameras (`dual_cam_obs()`),
        `8D` proprio (`proprio_vector()`), optional `7D OSC_POSE` (`use_osc_pose=True`), and `clutter_distractors=True`
        visual clutter stress testing.
      - Also supports 7-DoF SE(3) rotation (`NutAssemblySquare`) and 14-DoF bimanual (`TwoArmHandover`).
    """

    action_dim = 4  # 4D OSC_POSITION by default; 7D with use_osc_pose=True; 14D for TwoArm tasks
    proprio_dim = 8

    def __init__(
        self,
        task_name: str = "Lift",
        max_steps: int = 75,
        obs_size: int = 64,
        render_hw: int = 128,
        wrist_pip: bool = False,
        ood_lighting_and_cam: bool = False,
        use_osc_pose: bool = False,
        clutter_distractors: bool = False,
        dual_cam_independent: bool = False,
        seed: int = 0,
    ) -> None:
        if not has_robosuite():
            raise RuntimeError(
                "RobosuitePandaSimEnv requires `mujoco` + `robosuite` "
                "(install via `pip install mujoco robosuite` or set `LATENTBENCH_MUJOCO_PYTHON`)."
            )
        import robosuite as suite
        from robosuite.controllers import load_controller_config

        self.task_name = task_name
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.render_hw = max(obs_size, render_hw)
        self.wrist_pip = wrist_pip
        self.ood_lighting_and_cam = ood_lighting_and_cam
        self.use_osc_pose = use_osc_pose
        self.clutter_distractors = clutter_distractors
        self.dual_cam_independent = dual_cam_independent
        self.is_bimanual = task_name.startswith("TwoArm")
        self.action_dim = 14 if self.is_bimanual else (7 if use_osc_pose else 4)
        self.rng = np.random.default_rng(seed)

        need_wrist = bool(wrist_pip or dual_cam_independent) and (not self.is_bimanual)
        cams = ["frontview", "robot0_eye_in_hand"] if need_wrist else ["frontview"]
        if task_name in ("Wipe", "Stack", "PickPlaceBread", "NutAssemblySquare") or self.is_bimanual:
            cams[0] = "agentview"
        self.main_cam = cams[0]

        ctrl_name = "OSC_POSE" if (use_osc_pose or self.is_bimanual) else "OSC_POSITION"
        ctrl = load_controller_config(default_controller=ctrl_name)
        robots = ["Panda", "Panda"] if self.is_bimanual else "Panda"
        self._env = suite.make(
            task_name,
            robots=robots,
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=cams,
            camera_heights=self.render_hw,
            camera_widths=self.render_hw,
            control_freq=20,
            horizon=max_steps + 5,
            reward_shaping=True,
        )
        self._raw_obs: Dict = {}
        self._last_hi_rgb: Optional[np.ndarray] = None
        self._goal_rgb_cache: Optional[np.ndarray] = None
        self.steps = 0
        self._phase = 0
        self._dwell = 0
        self.locked_yanks = 0
        self.jammed_violation = False
        self.reset(seed=seed)

    def close(self) -> None:
        if getattr(self, "_env", None) is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    def __del__(self) -> None:
        self.close()

    def _apply_ood_perturbation(self) -> None:
        if not self.ood_lighting_and_cam:
            return
        sim = self._env.sim
        # Perturb MuJoCo directional lighting & camera slight pose offset (tests visual OOD retention!)
        if sim.model.nlight > 0:
            sim.model.light_diffuse[0] = np.clip(
                np.array([0.65, 0.72, 0.85]) + self.rng.uniform(-0.12, 0.12, size=3), 0.35, 0.98
            )
        cid = sim.model.camera_name2id(self.main_cam)
        sim.model.cam_pos[cid] = sim.model.cam_pos[cid] + self.rng.uniform(-0.025, 0.025, size=3)
        sim.forward()

    def _compose_rgb(self, obs: Dict, size: int) -> np.ndarray:
        main_img = obs[f"{self.main_cam}_image"][::-1].copy()
        if self.clutter_distractors:
            from latentlab.envs.libero_sim import inject_visual_clutter

            main_img = inject_visual_clutter(main_img, self.rng, num_blocks=3)
        if self.wrist_pip and "robot0_eye_in_hand_image" in obs:
            w_img = obs["robot0_eye_in_hand_image"][::-1].copy()
            pip = max(20, main_img.shape[0] // 3)
            w_small = cv2.resize(w_img, (pip, pip), interpolation=cv2.INTER_AREA)
            main_img[3 : 3 + pip, 3 : 3 + pip] = w_small
            cv2.rectangle(main_img, (2, 2), (3 + pip, 3 + pip), (255, 255, 255), 1)
        self._last_hi_rgb = main_img
        if main_img.shape[0] != size:
            return cv2.resize(main_img, (size, size), interpolation=cv2.INTER_AREA)
        return main_img

    def proprio_vector(self) -> np.ndarray:
        """Returns LIBERO-aligned 8D proprio: `[eef_pos (3), eef_axis_angle (3), gripper_qpos (2)]`."""
        from robosuite.utils.transform_utils import quat2axisangle

        obs = self._raw_obs
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        eef_aa = np.asarray(quat2axisangle(obs["robot0_eef_quat"]), dtype=np.float32)
        grip = np.asarray(obs.get("robot0_gripper_qpos", np.zeros(2, dtype=np.float32)), dtype=np.float32).reshape(-1)[:2]
        if grip.shape[0] < 2:
            grip = np.pad(grip, (0, 2 - grip.shape[0]))
        return np.concatenate([eef_pos, eef_aa, grip]).astype(np.float32)

    def dual_cam_obs(self, size: int = 128) -> Dict[str, np.ndarray]:
        """Returns independent `Robo-Std` `128x128` dual-cam + 8D proprio dict (no PiP degradation)."""
        obs = self._raw_obs
        av = obs[f"{self.main_cam}_image"][::-1].copy()
        if self.clutter_distractors:
            from latentlab.envs.libero_sim import inject_visual_clutter

            av = inject_visual_clutter(av, self.rng, num_blocks=3)
        wr = obs["robot0_eye_in_hand_image"][::-1].copy() if "robot0_eye_in_hand_image" in obs else av.copy()
        if av.shape[0] != size:
            av = cv2.resize(av, (size, size), interpolation=cv2.INTER_AREA)
        if wr.shape[0] != size:
            wr = cv2.resize(wr, (size, size), interpolation=cv2.INTER_AREA)
        return {"agentview": av, "wrist": wr, "proprio": self.proprio_vector()}

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            np.random.seed(int(seed) % (2**31 - 1))
        self._raw_obs = self._env.reset()
        self._apply_ood_perturbation()
        self.steps = 0
        self._phase = 0
        self._dwell = 0
        self.locked_yanks = 0
        self.jammed_violation = False
        rgb = self._compose_rgb(self._raw_obs, self.obs_size)
        if self._goal_rgb_cache is None:
            self._goal_rgb_cache = rgb.copy()
        return rgb

    def render_rgb(self, size: Optional[int] = None) -> np.ndarray:
        sz = size or self.obs_size
        if self._last_hi_rgb is None:
            return self._compose_rgb(self._raw_obs, sz)
        if self._last_hi_rgb.shape[0] == sz:
            return self._last_hi_rgb.copy()
        interp = cv2.INTER_AREA if sz < self._last_hi_rgb.shape[0] else cv2.INTER_LINEAR
        return cv2.resize(self._last_hi_rgb, (sz, sz), interpolation=interp)

    def render_goal_rgb(self, size: Optional[int] = None) -> np.ndarray:
        sz = size or self.obs_size
        base = self._goal_rgb_cache if self._goal_rgb_cache is not None else self.render_rgb(sz)
        if base.shape[0] != sz:
            return cv2.resize(base, (sz, sz), interpolation=cv2.INTER_AREA)
        return base.copy()

    def set_goal_snapshot(self, goal_rgb: np.ndarray) -> None:
        self._goal_rgb_cache = goal_rgb.copy()

    def state_vector(self) -> np.ndarray:
        obs = self._raw_obs
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        # Map 3D workspace [-0.35..0.35, -0.35..0.35, 0.80..1.20] to [0, 1] in indices 0..1 for beam projection!
        nx = float(np.clip((eef[1] + 0.35) / 0.70, 0.05, 0.95))
        ny = float(np.clip(1.0 - (eef[2] - 0.80) / 0.40, 0.05, 0.95))
        if self.task_name == "Lift":
            cp = np.asarray(obs["cube_pos"], dtype=np.float32)
            return np.array([nx, ny, eef[0], cp[0], cp[1], cp[2]], dtype=np.float32)
        if self.task_name == "Wipe":
            wc = np.asarray(obs["wipe_centroid"], dtype=np.float32)
            pw = float(obs["proportion_wiped"])
            return np.array([nx, ny, eef[0], wc[0], wc[1], pw], dtype=np.float32)
        if self.task_name == "Door":
            hp = np.asarray(obs["handle_pos"], dtype=np.float32)
            hq = float(np.asarray(obs["handle_qpos"]).reshape(-1)[0])
            hg = float(np.asarray(obs["hinge_qpos"]).reshape(-1)[0])
            return np.array([nx, ny, hp[0], hp[1], hq, hg, float(self.jammed_violation)], dtype=np.float32)
        if self.task_name == "Stack":
            ca = np.asarray(obs["cubeA_pos"], dtype=np.float32)
            cb = np.asarray(obs["cubeB_pos"], dtype=np.float32)
            return np.array([nx, ny, ca[0], ca[1], ca[2], cb[0], cb[1], cb[2]], dtype=np.float32)
        if self.task_name == "PickPlaceBread":
            bp = np.asarray(obs["Bread_pos"], dtype=np.float32)
            tb = np.asarray(self._env.target_bin_placements[self._env.object_to_id["bread"]], dtype=np.float32)
            return np.array([nx, ny, bp[0], bp[1], bp[2], tb[0], tb[1]], dtype=np.float32)
        return np.array([nx, ny, eef[0], eef[1], eef[2]], dtype=np.float32)

    def check_success(self) -> bool:
        if self.task_name == "Wipe":
            return bool(float(self._raw_obs.get("proportion_wiped", 0.0)) >= 0.62)
        return bool(self._env._check_success())

    def step(self, action: np.ndarray) -> ContinuousStepResult:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        if a.shape[0] < self.action_dim:
            a = np.pad(a, (0, self.action_dim - a.shape[0]))

        # Track locked-door yank violation on 3D PandaDoor (`handle_qpos < 0.34` while pulling +Y > 0.35)
        if self.task_name == "Door":
            hq = float(np.asarray(self._raw_obs["handle_qpos"]).reshape(-1)[0])
            eef = self._raw_obs["robot0_eef_pos"]
            hp = self._raw_obs["handle_pos"]
            if hq < 0.34 and np.linalg.norm(eef - hp) < 0.09 and float(a[1]) > 0.35:
                self.locked_yanks += 1
                if self.locked_yanks >= 6:
                    self.jammed_violation = True

        if self.task_name == "Wipe" and not self.use_osc_pose:
            raw_a = a[:3]
        else:
            raw_a = a[: self.action_dim]
        self._raw_obs, rew, env_done, _ = self._env.step(raw_a)
        self.steps += 1
        succ = self.check_success() and (not self.jammed_violation)
        if succ:
            rew = float(rew) + 4.0
        done = bool(succ or env_done or (self.steps >= self.max_steps))
        return ContinuousStepResult(
            obs_rgb=self._compose_rgb(self._raw_obs, self.obs_size),
            reward=float(rew),
            done=done,
            info={
                "success": succ,
                "jammed": bool(self.jammed_violation),
                "trapped": bool(self.jammed_violation),
            },
        )

    def heuristic_expert_action(self) -> np.ndarray:
        obs = self._raw_obs
        eef = obs["robot0_eef_pos"]

        if self.task_name == "Lift":
            c = obs["cube_pos"]
            xy = float(np.linalg.norm(eef[:2] - c[:2]))
            if self._dwell >= 7:
                return np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
            if xy > 0.015:
                d = np.clip((np.array([c[0], c[1], c[2] + 0.065]) - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
            if abs(eef[2] - c[2]) > 0.012:
                d = np.clip((np.array([c[0], c[1], c[2] - 0.003]) - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
            self._dwell += 1
            return np.array([0.0, 0.0, -0.1, 1.0], dtype=np.float32)

        if self.task_name == "Wipe":
            active = [m for m in self._env.model.mujoco_arena.markers if m not in self._env.wiped_markers]
            if active:
                pts = np.array(
                    [self._env.sim.data.body_xpos[self._env.sim.model.body_name2id(m.root_body)] for m in active]
                )
                idx = int(np.argmin(np.linalg.norm(pts[:, :2] - eef[:2], axis=1)))
                mp = pts[idx]
                d = np.clip((np.array([mp[0], mp[1], mp[2] - 0.012]) - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], 0.0], dtype=np.float32)
            return np.zeros(4, dtype=np.float32)

        if self.task_name == "Door":
            hp = obs["handle_pos"]
            hq = float(np.asarray(obs["handle_qpos"]).reshape(-1)[0])
            if self._phase == 0:
                if np.linalg.norm(eef[:2] - hp[:2]) > 0.022:
                    d = np.clip((np.array([hp[0], hp[1], hp[2] + 0.08]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                if abs(eef[2] - hp[2]) > 0.015:
                    d = np.clip((hp - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                self._dwell += 1
                if self._dwell >= 7:
                    self._phase = 1
                return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            if self._phase == 1:
                if hq < 1.02:
                    return np.array([0.10, 0.0, -1.0, 1.0], dtype=np.float32)
                self._phase = 2
            return np.array([0.45, 1.0, -0.22, 1.0], dtype=np.float32)

        if self.task_name == "Stack":
            ca, cb = obs["cubeA_pos"], obs["cubeB_pos"]
            if self._phase == 0:
                if np.linalg.norm(eef[:2] - ca[:2]) > 0.014:
                    d = np.clip((np.array([ca[0], ca[1], ca[2] + 0.07]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                if abs(eef[2] - ca[2]) > 0.011:
                    d = np.clip((np.array([ca[0], ca[1], ca[2] - 0.003]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                self._dwell += 1
                if self._dwell >= 7:
                    self._phase = 1
                    self._dwell = 0
                return np.array([0.0, 0.0, -0.05, 1.0], dtype=np.float32)
            if self._phase == 1:
                if ca[2] < cb[2] + 0.085 and np.linalg.norm(ca[:2] - cb[:2]) > 0.018:
                    tgt = np.array([ca[0], ca[1], cb[2] + 0.11])
                elif np.linalg.norm(eef[:2] - cb[:2]) > 0.014:
                    tgt = np.array([cb[0], cb[1], cb[2] + 0.095])
                else:
                    tgt = np.array([cb[0], cb[1], cb[2] + 0.045])
                    if abs(ca[2] - (cb[2] + 0.042)) < 0.015:
                        self._phase = 2
                        self._dwell = 0
                d = np.clip((tgt - eef) * 15.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], 1.0], dtype=np.float32)
            self._dwell += 1
            return np.array([0.0, 0.0, 0.55 if self._dwell > 4 else 0.0, -1.0], dtype=np.float32)

        if self.task_name == "PickPlaceBread":
            bp = obs["Bread_pos"]
            tb = self._env.target_bin_placements[self._env.object_to_id["bread"]]
            if self._phase == 0:
                if np.linalg.norm(eef[:2] - bp[:2]) > 0.015:
                    d = np.clip((np.array([bp[0], bp[1], bp[2] + 0.09]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                if abs(eef[2] - bp[2]) > 0.013:
                    d = np.clip((np.array([bp[0], bp[1], bp[2] - 0.004]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                self._dwell += 1
                if self._dwell >= 8:
                    self._phase = 1
                    self._dwell = 0
                return np.array([0.0, 0.0, -0.05, 1.0], dtype=np.float32)
            if self._phase == 1:
                if bp[2] < 1.03 and np.linalg.norm(eef[:2] - tb[:2]) > 0.04:
                    tgt = np.array([bp[0], bp[1], 1.12])
                elif np.linalg.norm(eef[:2] - tb[:2]) > 0.022:
                    tgt = np.array([tb[0], tb[1], 1.12])
                else:
                    self._phase = 2
                    self._dwell = 0
                    tgt = np.array([tb[0], tb[1], 0.96])
                d = np.clip((tgt - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], 1.0], dtype=np.float32)
            self._dwell += 1
            return np.array([0.0, 0.0, 0.85 if self._dwell > 4 else -0.2, -1.0], dtype=np.float32)

        return np.zeros(4, dtype=np.float32)


def make_panda_lift_simple(seed: int = 0, obs_size: int = 64, ood: bool = False) -> RobosuitePandaSimEnv:
    return RobosuitePandaSimEnv("Lift", max_steps=60, obs_size=obs_size, wrist_pip=False, ood_lighting_and_cam=ood, seed=seed)


def make_panda_wipe_simple(seed: int = 0, obs_size: int = 64, ood: bool = False) -> RobosuitePandaSimEnv:
    return RobosuitePandaSimEnv("Wipe", max_steps=70, obs_size=obs_size, wrist_pip=False, ood_lighting_and_cam=ood, seed=seed)


def make_panda_door_hard(seed: int = 0, obs_size: int = 64, ood: bool = False) -> RobosuitePandaSimEnv:
    return RobosuitePandaSimEnv("Door", max_steps=118, obs_size=obs_size, wrist_pip=True, ood_lighting_and_cam=ood, seed=seed)


def make_panda_stack_hard(seed: int = 0, obs_size: int = 64, ood: bool = False) -> RobosuitePandaSimEnv:
    return RobosuitePandaSimEnv("Stack", max_steps=95, obs_size=obs_size, wrist_pip=True, ood_lighting_and_cam=ood, seed=seed)


def make_panda_pickplace_hard(seed: int = 0, obs_size: int = 64, ood: bool = False) -> RobosuitePandaSimEnv:
    return RobosuitePandaSimEnv("PickPlaceBread", max_steps=115, obs_size=obs_size, wrist_pip=True, ood_lighting_and_cam=ood, seed=seed)


def make_panda_nut_assembly_7dof(seed: int = 0, obs_size: int = 128, ood: bool = False, clutter: bool = False) -> RobosuitePandaSimEnv:
    """7-DoF SE(3) rotation peg-insertion task (`NutAssemblySquare`, Robo-Std 128px Dual-Cam + 8D Proprio)."""
    return RobosuitePandaSimEnv(
        "NutAssemblySquare",
        max_steps=160,
        obs_size=obs_size,
        render_hw=max(128, obs_size),
        use_osc_pose=True,
        dual_cam_independent=True,
        ood_lighting_and_cam=ood,
        clutter_distractors=clutter,
        seed=seed,
    )


def make_bimanual_handover_14dof(seed: int = 0, obs_size: int = 128, ood: bool = False, clutter: bool = False) -> RobosuitePandaSimEnv:
    """14-DoF dual-arm synchronized handover (`TwoArmHandover`, Robo-Std)."""
    return RobosuitePandaSimEnv(
        "TwoArmHandover",
        max_steps=160,
        obs_size=obs_size,
        render_hw=max(128, obs_size),
        use_osc_pose=True,
        ood_lighting_and_cam=ood,
        clutter_distractors=clutter,
        seed=seed,
    )
