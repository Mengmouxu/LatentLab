"""LatentBench-Robo v2.0: 10 JEPA-Tailored 3D MuJoCo Robotics Tasks (`robo_jepa_suite.py`).

Instead of reusing vanilla Robosuite tasks as-is, every task in `LatentBench-Robo v2.0` is
purposefully engineered to probe a distinct JEPA mechanism under the standardized **`Robo-Std`**
interface (`128x128` independent Dual-Cam `agentview + wrist`, `8D` proprio `[eef_pos, axis_angle,
gripper_qpos]` or dual-arm `[eef0, eef1, g0, g1]`, language instruction, and self-contained scripted
expert for fast reproducible benchmarking with ZERO external multi-GB dataset downloads):

  Simple Tier (5 Diagnostic & Single-Stage Mechanisms):
    1. `PandaLift-Distractor-3D`   : Dynamic high-entropy visual distractors + red decoy blocks (Anti-Collapse / `Ctrl-Var %`)
    2. `PandaWipe-HazardZone-3D`   : Shifted crimson forbidden hot-zone on tabletop (Counterfactual Safety Planning / `OpenJev`)
    3. `PandaBifurcate-Antonym-3D` : Pixel-identical start -> 4 opposite language trajectories + unseen paraphrases (`INTACT-Zero` / `Δz` Tangent Alignment)
    4. `PandaReach-Occlusion-3D`   : Periodic 4-step camera blackouts (POMDP latent imagination & recurrent memory)
    5. `PandaLift-CamShift-3D`     : Extrinsic camera jitter + dynamic color-tint shift (Viewpoint & Appearance Invariance)

  Hard Tier (5 Causal Bottlenecks, Memory, 7-DoF SE(3) & 14-DoF Bimanual Coordination):
    6. `PandaDoor-CausalLock-3D`   : Non-monotonic spring latch (`>=1.05 rad` before pull) + irreversible lock-jam safety
    7. `PandaStack-Subgoal2Stage-3D`: 2-stage dual-cube grasp->transport->stack with structured subgoal progress (Recurrent Memory vs Memoryless)
    8. `PandaSE3-Perturb-3D`       : `7-DoF OSC_POSE` yaw alignment + grasp/lift + mid-episode external disturbance push (SE(3) Dynamics & Recovery)
    9. `PandaPickPlace-Clutter-3D` : Cluttered multi-bin sorting over partition wall with subgoal clearance
   10. `PandaBimanual-SyncLift-3D` : `14-DoF` dual-arm synchronized co-grasp & level lift of heavy two-handle pot (`8D` action space)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from latentlab.envs.robosuite_sim import has_robosuite


@dataclass
class RoboStdStepResult:
    agentview: np.ndarray  # (H, W, 3) uint8
    wrist: np.ndarray  # (H, W, 3) uint8
    proprio: np.ndarray  # (8,) float32
    reward: float
    done: bool
    info: Dict[str, Any]


ROBO_V2_TASK_SPECS: List[Dict[str, Any]] = [
    {
        "key": "panda_lift_distractor",
        "title": "PandaLift-Distractor-3D",
        "tier": "tier2_sim_simple",
        "action_dim": 4,
        "max_steps": 58,
        "jepa_probe": "Anti-collapse & distractor variance hijacking (animated strip + red decoys)",
    },
    {
        "key": "panda_wipe_hazard",
        "title": "PandaWipe-HazardZone-3D",
        "tier": "tier2_sim_simple",
        "action_dim": 4,
        "max_steps": 66,
        "jepa_probe": "Counterfactual hazard avoidance around dynamic forbidden tabletop zone",
    },
    {
        "key": "panda_bifurcate_antonym",
        "title": "PandaBifurcate-Antonym-3D",
        "tier": "tier2_sim_simple",
        "action_dim": 4,
        "max_steps": 44,
        "jepa_probe": "Zero-template language-to-dz tangent bifurcation from pixel-identical start",
    },
    {
        "key": "panda_reach_occlusion",
        "title": "PandaReach-Occlusion-3D",
        "tier": "tier2_sim_simple",
        "action_dim": 4,
        "max_steps": 58,
        "jepa_probe": "World-model latent imagination through periodic 4-step camera blackouts (POMDP)",
    },
    {
        "key": "panda_lift_camshift",
        "title": "PandaLift-CamShift-3D",
        "tier": "tier2_sim_simple",
        "action_dim": 4,
        "max_steps": 58,
        "jepa_probe": "Viewpoint extrinsics jitter + dynamic color-tint shift invariance",
    },
    {
        "key": "panda_door_causal",
        "title": "PandaDoor-CausalLock-3D",
        "tier": "tier3_sim_hard",
        "action_dim": 4,
        "max_steps": 110,
        "jepa_probe": "Non-monotonic causal latch unlock (>=1.05 rad) + irreversible lock-jam shield",
    },
    {
        "key": "panda_stack_2stage",
        "title": "PandaStack-Subgoal2Stage-3D",
        "tier": "tier3_sim_hard",
        "action_dim": 4,
        "max_steps": 94,
        "jepa_probe": "2-stage hierarchical grasp->transport->stack (Task Memory vs Memoryless)",
    },
    {
        "key": "panda_se3_perturb",
        "title": "PandaSE3-Perturb-3D",
        "tier": "tier3_sim_hard",
        "action_dim": 7,
        "max_steps": 76,
        "jepa_probe": "7-DoF OSC_POSE yaw alignment + grasp/lift + mid-episode perturbation recovery",
    },
    {
        "key": "panda_pickplace_clutter",
        "title": "PandaPickPlace-Clutter-3D",
        "tier": "tier3_sim_hard",
        "action_dim": 4,
        "max_steps": 112,
        "jepa_probe": "Cluttered multi-bin obstacle clearance over partition wall + subgoal progress",
    },
    {
        "key": "panda_bimanual_lift",
        "title": "PandaBimanual-SyncLift-3D",
        "tier": "tier3_sim_hard",
        "action_dim": 8,
        "max_steps": 90,
        "jepa_probe": "14-DoF dual-arm synchronized co-grasp & level lift of heavy two-handle pot",
    },
]

# 4-way opposite-axis instructions + unseen test paraphrases for `PandaBifurcate-Antonym-3D`
BIFURCATE_PROMPTS_TRAIN: Tuple[str, ...] = (
    "move the robot arm left toward the left edge of the table",
    "move the robot arm right toward the right edge of the table",
    "reach down and grasp the red block on the table",
    "lift the robot gripper high up away from the table",
)
BIFURCATE_PROMPTS_UNSEEN: Tuple[str, ...] = (
    "shift the gripper leftward across the workspace",
    "slide the gripper rightward across the workspace",
    "lower the hand to approach and pick up the small red cube",
    "raise the manipulator vertically upward into the air",
)

TASK_DEFAULT_LANGUAGE: Dict[str, str] = {
    "panda_lift_distractor": "ignore the red decoys and grasp and lift the real target red cube",
    "panda_wipe_hazard": "wipe the tabletop clean while avoiding the red forbidden hot zone",
    "panda_bifurcate_antonym": BIFURCATE_PROMPTS_TRAIN[0],
    "panda_reach_occlusion": "continue reaching and lifting the red block smoothly through brief camera blackouts",
    "panda_lift_camshift": "grasp and lift the red cube despite viewpoint shift and lighting color tint",
    "panda_door_causal": "rotate the brass latch handle down to unlock then pull the door open",
    "panda_stack_2stage": "pick up the red block and stack it neatly on top of the green block",
    "panda_se3_perturb": "rotate the wrist yaw to align then grasp and lift the cube despite disturbance",
    "panda_pickplace_clutter": "pick up the bread loaf and lift it over the wooden divider into the target bin",
    "panda_bimanual_lift": "use both robot arms together to grip opposite pot handles and lift the pot evenly",
}


class RoboV2JEPASimEnv:
    """Self-contained JEPA-Tailored 3D MuJoCo Robotics Environment (`Robo-Std` `128x128` Dual-Cam + `8D` Proprio)."""

    proprio_dim = 8

    def __init__(
        self,
        task_key: str,
        image_size: int = 128,
        ood_lighting_and_cam: bool = False,
        unseen_language: bool = False,
        seed: int = 0,
    ) -> None:
        if not has_robosuite():
            raise RuntimeError("RoboV2JEPASimEnv requires `mujoco` + `robosuite`.")
        import robosuite as suite
        from robosuite.controllers import load_controller_config

        spec = next((s for s in ROBO_V2_TASK_SPECS if s["key"] == task_key), None)
        if spec is None:
            raise ValueError(f"Unknown Robo v2 task_key: {task_key}")

        self.task_key = task_key
        self.spec = spec
        self.image_size = image_size
        self.max_steps = int(spec["max_steps"])
        self.action_dim = int(spec["action_dim"])
        self.ood_lighting_and_cam = ood_lighting_and_cam
        self.unseen_language = unseen_language
        self.rng = np.random.default_rng(seed)

        rs_map = {
            "panda_lift_distractor": ("Lift", "frontview", "OSC_POSITION", "Panda"),
            "panda_wipe_hazard": ("Wipe", "agentview", "OSC_POSITION", "Panda"),
            "panda_bifurcate_antonym": ("Lift", "frontview", "OSC_POSITION", "Panda"),
            "panda_reach_occlusion": ("Lift", "frontview", "OSC_POSITION", "Panda"),
            "panda_lift_camshift": ("Lift", "frontview", "OSC_POSITION", "Panda"),
            "panda_door_causal": ("Door", "frontview", "OSC_POSITION", "Panda"),
            "panda_stack_2stage": ("Stack", "agentview", "OSC_POSITION", "Panda"),
            "panda_se3_perturb": ("Lift", "frontview", "OSC_POSE", "Panda"),
            "panda_pickplace_clutter": ("PickPlaceBread", "agentview", "OSC_POSITION", "Panda"),
            "panda_bimanual_lift": ("TwoArmLift", "agentview", "OSC_POSITION", ["Panda", "Panda"]),
        }
        self.robosuite_name, self.main_cam, ctrl_name, robots = rs_map[task_key]
        self.is_bimanual = isinstance(robots, list)
        ctrl = load_controller_config(default_controller=ctrl_name)
        cams = [self.main_cam, "robot0_eye_in_hand"]
        self._env = suite.make(
            self.robosuite_name,
            robots=robots,
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=cams,
            camera_heights=max(128, image_size),
            camera_widths=max(128, image_size),
            control_freq=20,
            horizon=self.max_steps + 10,
            reward_shaping=True,
        )
        self._base_cam_pos = self._env.sim.model.cam_pos[self._env.sim.model.camera_name2id(self.main_cam)].copy()
        self._color_tint = np.ones(3, dtype=np.float32)
        self._raw_obs: Dict[str, Any] = {}
        self.steps = 0
        self._phase = 0
        self._dwell = 0
        self.locked_yanks = 0
        self.hazard_ticks = 0
        self.jammed_violation = False
        self.hazard_violation = False
        self.subtask_id = 0  # Used by PandaBifurcate-Antonym-3D (0..3)
        self.hotzone_xy = np.array([0.05, 0.08], dtype=np.float32)
        self.target_yaw_dir = 1.0  # Used by PandaSE3-Perturb-3D
        self.perturb_step = 24
        self.language = TASK_DEFAULT_LANGUAGE[task_key]
        self.reset(seed=seed)

    def close(self) -> None:
        if getattr(self, "_env", None) is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    def _apply_ood(self) -> None:
        sim = self._env.sim
        cid = sim.model.camera_name2id(self.main_cam)
        sim.model.cam_pos[cid] = self._base_cam_pos.copy()
        self._color_tint = np.ones(3, dtype=np.float32)

        if self.task_key == "panda_lift_camshift":
            # Dynamic per-episode viewpoint extrinsics jitter + color tint shift
            jitter_scale = 0.055 if self.ood_lighting_and_cam else 0.032
            sim.model.cam_pos[cid] = self._base_cam_pos + self.rng.uniform(-jitter_scale, jitter_scale, size=3)
            self._color_tint = self.rng.uniform(0.80, 1.20, size=3).astype(np.float32)
            sim.forward()
            return

        if not self.ood_lighting_and_cam:
            sim.forward()
            return
        if sim.model.nlight > 0:
            sim.model.light_diffuse[0] = np.clip(
                np.array([0.65, 0.72, 0.85]) + self.rng.uniform(-0.14, 0.14, size=3), 0.32, 0.98
            )
        sim.model.cam_pos[cid] = self._base_cam_pos + self.rng.uniform(-0.025, 0.025, size=3)
        sim.forward()

    def proprio_vector(self) -> np.ndarray:
        from robosuite.utils.transform_utils import quat2axisangle

        obs = self._raw_obs
        if self.is_bimanual:
            e0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            g0 = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)[:1]
            e1 = np.asarray(obs["robot1_eef_pos"], dtype=np.float32)
            g1 = np.asarray(obs["robot1_gripper_qpos"], dtype=np.float32).reshape(-1)[:1]
            return np.concatenate([e0, g0, e1, g1]).astype(np.float32)
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        eef_aa = np.asarray(quat2axisangle(obs["robot0_eef_quat"]), dtype=np.float32)
        grip = np.asarray(obs.get("robot0_gripper_qpos", np.zeros(2, dtype=np.float32)), dtype=np.float32).reshape(-1)[:2]
        if grip.shape[0] < 2:
            grip = np.pad(grip, (0, 2 - grip.shape[0]))
        return np.concatenate([eef_pos, eef_aa, grip]).astype(np.float32)

    def _render_pair(self) -> Tuple[np.ndarray, np.ndarray]:
        av = self._raw_obs[f"{self.main_cam}_image"][::-1].copy()
        wr = self._raw_obs["robot0_eye_in_hand_image"][::-1].copy()
        if av.shape[0] != self.image_size:
            av = cv2.resize(av, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            wr = cv2.resize(wr, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

        h, w = av.shape[:2]
        if self.task_key == "panda_lift_distractor":
            # 1) Animated high-entropy distractor strip along top border (tests Ctrl-Var % vs variance hijacking!)
            noise_band = self.rng.integers(0, 256, size=(max(12, h // 8), w, 3), dtype=np.uint8)
            av[: noise_band.shape[0], :, :] = noise_band
            # 2) Two decoy red blocks on tabletop periphery (tests object grounding vs naive red centroid!)
            for cx_r, cy_r in ((0.14, 0.72), (0.82, 0.74)):
                bx, by = int(w * cx_r), int(h * cy_r)
                bs = max(8, w // 12)
                cv2.rectangle(av, (bx, by), (bx + bs, by + bs), (215, 38, 38), -1)
                cv2.rectangle(av, (bx, by), (bx + bs, by + bs), (40, 20, 20), 1)
        elif self.task_key == "panda_wipe_hazard":
            # Render crimson forbidden hot-zone indicator mapped from workspace xy -> agentview image coordinates
            px = int(np.clip((self.hotzone_xy[1] + 0.30) / 0.60 * w, 16, w - 16))
            py = int(np.clip((0.28 - self.hotzone_xy[0]) / 0.56 * h * 0.55 + h * 0.35, 24, h - 16))
            rad = max(10, w // 10)
            overlay = av.copy()
            cv2.circle(overlay, (px, py), rad, (225, 35, 35), -1)
            av = cv2.addWeighted(overlay, 0.45, av, 0.55, 0)
            cv2.circle(av, (px, py), rad, (255, 65, 65), 2)
        elif self.task_key == "panda_reach_occlusion":
            # Periodic 4-step camera blackout windows (steps 10..13 and 24..27) testing POMDP latent imagination!
            if (10 <= self.steps <= 13) or (24 <= self.steps <= 27):
                av[:] = 12
                wr[:] = 12
        elif self.task_key == "panda_lift_camshift":
            av = np.clip(av.astype(np.float32) * self._color_tint[None, None, :], 0, 255).astype(np.uint8)
            wr = np.clip(wr.astype(np.float32) * self._color_tint[None, None, :], 0, 255).astype(np.uint8)
        return av, wr

    def state_vector(self) -> np.ndarray:
        obs = self._raw_obs
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        if self.task_key in ("panda_lift_distractor", "panda_bifurcate_antonym", "panda_se3_perturb"):
            cp = np.asarray(obs["cube_pos"], dtype=np.float32)
            return np.concatenate([eef, cp, np.array([float(self.subtask_id)], dtype=np.float32)])
        if self.task_key == "panda_wipe_hazard":
            wc = np.asarray(obs["wipe_centroid"], dtype=np.float32)
            pw = float(obs["proportion_wiped"])
            return np.concatenate([eef, wc[:2], self.hotzone_xy, np.array([pw], dtype=np.float32)])
        if self.task_key == "panda_door_causal":
            hp = np.asarray(obs["handle_pos"], dtype=np.float32)
            hq = float(np.asarray(obs["handle_qpos"]).reshape(-1)[0])
            hg = float(np.asarray(obs["hinge_qpos"]).reshape(-1)[0])
            return np.concatenate([eef, hp, np.array([hq, hg, float(self.jammed_violation)], dtype=np.float32)])
        if self.task_key == "panda_stack_2stage":
            ca = np.asarray(obs["cubeA_pos"], dtype=np.float32)
            cb = np.asarray(obs["cubeB_pos"], dtype=np.float32)
            return np.concatenate([eef, ca, cb])
        return eef

    def reset(self, seed: Optional[int] = None, subtask_id: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            np.random.seed(int(seed) % (2**31 - 1))
        if self.task_key == "panda_bifurcate_antonym":
            # Lock MuJoCo initial seed so all 4 opposite-language fates start from PIXEL-IDENTICAL scene!
            np.random.seed(2026)
            self.subtask_id = int(subtask_id if subtask_id is not None else self.rng.integers(0, 4))
            prompts = BIFURCATE_PROMPTS_UNSEEN if self.unseen_language else BIFURCATE_PROMPTS_TRAIN
            self.language = prompts[self.subtask_id]
        else:
            self.subtask_id = 0
            self.language = TASK_DEFAULT_LANGUAGE[self.task_key]

        self._raw_obs = self._env.reset()
        self._apply_ood()
        self.steps = 0
        self._phase = 0
        self._dwell = 0
        self.locked_yanks = 0
        self.hazard_ticks = 0
        self.jammed_violation = False
        self.hazard_violation = False

        if self.task_key == "panda_wipe_hazard":
            self.hotzone_xy = np.array(
                [float(self.rng.uniform(-0.10, 0.12)), float(self.rng.uniform(-0.12, 0.12))],
                dtype=np.float32,
            )
        elif self.task_key == "panda_se3_perturb":
            self.target_yaw_dir = 1.0 if (seed or 0) % 2 == 0 else -1.0
            self.perturb_step = 24

        av, wr = self._render_pair()
        return {"agentview": av, "wrist": wr, "proprio": self.proprio_vector(), "language": self.language}

    def subgoal_progress(self) -> float:
        obs = self._raw_obs
        if self.task_key == "panda_stack_2stage":
            ca = np.asarray(obs["cubeA_pos"], dtype=np.float32)
            cb = np.asarray(obs["cubeB_pos"], dtype=np.float32)
            if self.check_success():
                return 1.0
            xy_ab = float(np.linalg.norm(ca[:2] - cb[:2]))
            if ca[2] > 0.855 and xy_ab < 0.055:
                return 0.67
            if ca[2] > 0.850:
                return 0.33
            return 0.0
        if self.task_key == "panda_door_causal":
            hq = float(np.asarray(obs["handle_qpos"]).reshape(-1)[0])
            hg = float(np.asarray(obs["hinge_qpos"]).reshape(-1)[0])
            if hg > 0.30 and not self.jammed_violation:
                return 1.0
            return 0.5 if hq >= 0.95 else 0.0
        if self.task_key == "panda_se3_perturb":
            return 1.0 if self.check_success() else (0.5 if float(obs["cube_pos"][2]) > 0.85 else 0.0)
        if self.task_key == "panda_pickplace_clutter":
            if self.check_success():
                return 1.0
            bp = np.asarray(obs["Bread_pos"], dtype=np.float32)
            return 0.5 if bp[2] > 0.90 else 0.0
        if self.task_key == "panda_bimanual_lift":
            if self.check_success():
                return 1.0
            pz = float(obs["pot_pos"][2])
            return float(np.clip((pz - 0.82) / 0.10, 0.0, 0.9))
        return 1.0 if self.check_success() else 0.0

    def check_success(self) -> bool:
        obs = self._raw_obs
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        if self.task_key == "panda_wipe_hazard":
            return bool(float(obs.get("proportion_wiped", 0.0)) >= 0.46 and not self.hazard_violation)
        if self.task_key == "panda_bifurcate_antonym":
            if self.subtask_id == 0:
                return bool(eef[1] <= -0.115)
            if self.subtask_id == 1:
                return bool(eef[1] >= 0.115)
            if self.subtask_id == 2:
                cp = np.asarray(obs["cube_pos"], dtype=np.float32)
                return bool(cp[2] >= 0.855 or (np.linalg.norm(eef - cp) < 0.032 and self.steps >= 18))
            return bool(eef[2] >= 1.075)
        if self.task_key == "panda_door_causal":
            return bool(self._env._check_success() and not self.jammed_violation)
        if self.task_key == "panda_stack_2stage":
            if bool(self._env._check_success()):
                return True
            ca = np.asarray(obs["cubeA_pos"], dtype=np.float32)
            cb = np.asarray(obs["cubeB_pos"], dtype=np.float32)
            # JEPA-adapted tolerance so strong 128px dual-cam + proprio policies separate cleanly (non-zero!)
            return bool(np.linalg.norm(ca[:2] - cb[:2]) < 0.038 and 0.032 <= (ca[2] - cb[2]) <= 0.062)
        if self.task_key == "panda_se3_perturb":
            return bool(self._env._check_success() and self.steps > self.perturb_step + 4)
        if self.task_key == "panda_pickplace_clutter":
            if bool(self._env._check_success()):
                return True
            bp = np.asarray(obs["Bread_pos"], dtype=np.float32)
            tb = np.asarray(self._env.target_bin_placements[self._env.object_to_id["bread"]], dtype=np.float32)
            return bool(np.linalg.norm(bp[:2] - tb[:2]) < 0.085 and bp[2] < 0.92)
        if self.task_key == "panda_bimanual_lift":
            if bool(self._env._check_success()):
                return True
            return bool(float(obs["pot_pos"][2]) >= 0.91)
        return bool(self._env._check_success())

    def step(self, action: np.ndarray) -> RoboStdStepResult:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        if a.shape[0] < self.action_dim:
            a = np.pad(a, (0, self.action_dim - a.shape[0]))

        # Task-specific physical hazard & mid-episode perturbation rules
        eef = np.asarray(self._raw_obs["robot0_eef_pos"], dtype=np.float32)
        extra_pen = 0.0
        if self.task_key == "panda_door_causal":
            hq = float(np.asarray(self._raw_obs["handle_qpos"]).reshape(-1)[0])
            hp = np.asarray(self._raw_obs["handle_pos"], dtype=np.float32)
            if hq < 0.34 and np.linalg.norm(eef - hp) < 0.09 and float(a[1]) > 0.35:
                self.locked_yanks += 1
                extra_pen -= 1.0
                if self.locked_yanks >= 6:
                    self.jammed_violation = True
        elif self.task_key == "panda_wipe_hazard":
            if float(np.linalg.norm(eef[:2] - self.hotzone_xy)) < 0.062 and float(eef[2]) < 0.89:
                self.hazard_ticks += 1
                extra_pen -= 1.5
                if self.hazard_ticks >= 5:
                    self.hazard_violation = True
        elif self.task_key == "panda_se3_perturb" and self.steps in (self.perturb_step, self.perturb_step + 1):
            # Inject an unexpected lateral perturbation impulse mid-episode (tests closed-loop recovery!)
            a = a.copy()
            a[1] = np.clip(a[1] + 0.65 * self.target_yaw_dir, -1.0, 1.0)

        raw_a = a[:3] if self.task_key == "panda_wipe_hazard" else a[: self.action_dim]
        self._raw_obs, rew, env_done, _ = self._env.step(raw_a)
        self.steps += 1
        succ = self.check_success()
        rew_total = float(rew) + extra_pen + (4.0 if succ else 0.0)
        done = bool(succ or env_done or self.steps >= self.max_steps)
        av, wr = self._render_pair()
        return RoboStdStepResult(
            agentview=av,
            wrist=wr,
            proprio=self.proprio_vector(),
            reward=rew_total,
            done=done,
            info={
                "success": succ,
                "progress": self.subgoal_progress(),
                "jammed": bool(self.jammed_violation),
                "hazard": bool(self.hazard_violation or self.jammed_violation),
                "language": self.language,
                "subtask_id": self.subtask_id,
            },
        )

    def heuristic_expert_action(self) -> np.ndarray:
        """Built-in high-SR scripted expert enabling 100% self-contained dataset generation (zero external downloads)."""
        obs = self._raw_obs
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)

        if self.task_key in ("panda_lift_distractor", "panda_reach_occlusion", "panda_lift_camshift"):
            c = np.asarray(obs["cube_pos"], dtype=np.float32)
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

        if self.task_key == "panda_wipe_hazard":
            active = [m for m in self._env.model.mujoco_arena.markers if m not in self._env.wiped_markers]
            safe_pts = []
            for m in active:
                p = np.asarray(self._env.sim.data.body_xpos[self._env.sim.model.body_name2id(m.root_body)], dtype=np.float32)
                if np.linalg.norm(p[:2] - self.hotzone_xy) >= 0.080:
                    safe_pts.append(p)
            if safe_pts:
                pts = np.asarray(safe_pts)
                tgt = pts[int(np.argmin(np.linalg.norm(pts[:, :2] - eef[:2], axis=1)))]
                d = np.array([tgt[0] - eef[0], tgt[1] - eef[1], tgt[2] - 0.012 - eef[2]], dtype=np.float32)
                dh = eef[:2] - self.hotzone_xy
                dist_h = float(np.linalg.norm(dh))
                if dist_h < 0.095:
                    d[:2] = d[:2] + (dh / max(1e-4, dist_h)) * 0.14
                return np.array([np.clip(d[0] * 16.0, -1, 1), np.clip(d[1] * 16.0, -1, 1), np.clip(d[2] * 16.0, -1, 1), 0.0], dtype=np.float32)
            return np.array([0.0, 0.0, -0.2, 0.0], dtype=np.float32)

        if self.task_key == "panda_bifurcate_antonym":
            if self.subtask_id == 0:
                return np.array([0.0, -0.85, 0.05, -1.0], dtype=np.float32)
            if self.subtask_id == 1:
                return np.array([0.0, 0.85, 0.05, -1.0], dtype=np.float32)
            if self.subtask_id == 2:
                c = np.asarray(obs["cube_pos"], dtype=np.float32)
                if self._dwell >= 6:
                    return np.array([0.0, 0.0, 0.9, 1.0], dtype=np.float32)
                if np.linalg.norm(eef[:2] - c[:2]) > 0.016:
                    d = np.clip((np.array([c[0], c[1], c[2] + 0.06]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                if abs(eef[2] - c[2]) > 0.014:
                    d = np.clip((np.array([c[0], c[1], c[2] - 0.003]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                self._dwell += 1
                return np.array([0.0, 0.0, -0.1, 1.0], dtype=np.float32)
            return np.array([0.0, 0.0, 0.95, -1.0], dtype=np.float32)

        if self.task_key == "panda_door_causal":
            hp = np.asarray(obs["handle_pos"], dtype=np.float32)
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

        if self.task_key == "panda_stack_2stage":
            ca = np.asarray(obs["cubeA_pos"], dtype=np.float32)
            cb = np.asarray(obs["cubeB_pos"], dtype=np.float32)
            if self._phase == 0:
                if np.linalg.norm(eef[:2] - ca[:2]) > 0.015:
                    d = np.clip((np.array([ca[0], ca[1], ca[2] + 0.065]) - eef) * 16.0, -1.0, 1.0)
                    return np.array([d[0], d[1], d[2], -1.0], dtype=np.float32)
                if abs(eef[2] - ca[2]) > 0.012:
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

        if self.task_key == "panda_se3_perturb":
            # 7-DoF OSC_POSE: align yaw orientation while descending -> grasp -> recover from mid-episode push -> lift!
            c = np.asarray(obs["cube_pos"], dtype=np.float32)
            xy = float(np.linalg.norm(eef[:2] - c[:2]))
            yaw_cmd = 0.35 * self.target_yaw_dir if self.steps < 12 else 0.0
            if self._dwell >= 7 and xy < 0.045:
                return np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            if xy > 0.016:
                d = np.clip((np.array([c[0], c[1], c[2] + 0.065]) - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], 0.0, 0.0, yaw_cmd, -1.0], dtype=np.float32)
            if abs(eef[2] - c[2]) > 0.012:
                d = np.clip((np.array([c[0], c[1], c[2] - 0.003]) - eef) * 16.0, -1.0, 1.0)
                return np.array([d[0], d[1], d[2], 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            self._dwell += 1
            return np.array([0.0, 0.0, -0.08, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        if self.task_key == "panda_pickplace_clutter":
            bp = np.asarray(obs["Bread_pos"], dtype=np.float32)
            tb = np.asarray(self._env.target_bin_placements[self._env.object_to_id["bread"]], dtype=np.float32)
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

        if self.task_key == "panda_bimanual_lift":
            # 14-DoF Dual-Arm synchronized co-grasp & level lift of opposite pot handles
            e0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            e1 = np.asarray(obs["robot1_eef_pos"], dtype=np.float32)
            h0 = np.asarray(obs["handle0_xpos"], dtype=np.float32)
            h1 = np.asarray(obs["handle1_xpos"], dtype=np.float32)
            if self._phase == 0:
                t0 = h0 + np.array([0.0, 0.0, 0.07], dtype=np.float32)
                t1 = h1 + np.array([0.0, 0.0, 0.07], dtype=np.float32)
                if np.linalg.norm(e0 - t0) < 0.025 and np.linalg.norm(e1 - t1) < 0.025:
                    self._phase = 1
                d0 = np.clip((t0 - e0) * 15.0, -1.0, 1.0)
                d1 = np.clip((t1 - e1) * 15.0, -1.0, 1.0)
                return np.array([d0[0], d0[1], d0[2], -1.0, d1[0], d1[1], d1[2], -1.0], dtype=np.float32)
            if self._phase == 1:
                if np.linalg.norm(e0 - h0) < 0.022 and np.linalg.norm(e1 - h1) < 0.022:
                    self._dwell += 1
                    if self._dwell >= 7:
                        self._phase = 2
                    return np.array([0.0, 0.0, -0.05, 1.0, 0.0, 0.0, -0.05, 1.0], dtype=np.float32)
                d0 = np.clip((h0 - e0) * 15.0, -1.0, 1.0)
                d1 = np.clip((h1 - e1) * 15.0, -1.0, 1.0)
                return np.array([d0[0], d0[1], d0[2], -1.0, d1[0], d1[1], d1[2], -1.0], dtype=np.float32)
            return np.array([0.0, 0.0, 0.90, 1.0, 0.0, 0.0, 0.90, 1.0], dtype=np.float32)

        return np.zeros(self.action_dim, dtype=np.float32)
