"""Official LIBERO-40 Multi-Task Language 3D Manipulation Wrapper (`libero_sim.py`).

Wraps all 40 official LIBERO tasks (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`)
with standardized `LatentBench-Robo v2` (`Robo-Std`) observations:
  - `agentview`: `(128, 128, 3)` uint8 RGB (180-deg rotated to match `libero_lerobot`)
  - `wrist`    : `(128, 128, 3)` uint8 RGB (`robot0_eye_in_hand`, 180-deg rotated)
  - `proprio`  : `(8,)` float32 `[eef_pos (3), eef_axis_angle (3), gripper_qpos (2)]`
  - `action`   : `(7,)` float32 `OSC_POSE` `[dx, dy, dz, drx, dry, drz, gripper]`
  - `language` : natural-language instruction string
  - Optional stress toggles: `ood_lighting_and_cam=True` & `clutter_distractors=True`

Import-guarded so lightweight CPU unit tests run cleanly without `libero` / `mujoco`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

LIBERO_SUITES: Tuple[str, ...] = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)

LIBERO_SUITE_MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 260,
    "libero_10": 400,
}


def has_libero() -> bool:
    try:
        from libero.libero import benchmark  # noqa: F401
        from libero.libero.envs import OffScreenRenderEnv  # noqa: F401

        return True
    except Exception:
        return False


def inject_visual_clutter(
    rgb: np.ndarray,
    rng: np.random.Generator,
    num_blocks: int = 3,
) -> np.ndarray:
    """Adds high-contrast tabletop distractor blocks in the workspace periphery (clutter stress test)."""
    out = rgb.copy()
    h, w = out.shape[:2]
    colors = [(210, 42, 42), (225, 190, 35), (40, 145, 220), (50, 175, 85)]
    for i in range(num_blocks):
        bw = max(6, int(w * rng.uniform(0.07, 0.12)))
        bh = max(6, int(h * rng.uniform(0.07, 0.12)))
        cx = int(rng.uniform(0.12 * w, 0.88 * w - bw))
        cy = int(rng.uniform(0.42 * h, 0.86 * h - bh))
        col = colors[(i + int(rng.integers(0, len(colors)))) % len(colors)]
        cv2.rectangle(out, (cx, cy), (cx + bw, cy + bh), col, -1)
        cv2.rectangle(out, (cx, cy), (cx + bw, cy + bh), (25, 25, 25), 1)
    return out


class LiberoMultiTaskEnv:
    """Standardized `Robo-Std` wrapper around a single LIBERO task (`128x128` dual-cam + 8D proprio + 7D OSC_POSE)."""

    action_dim = 7
    proprio_dim = 8

    def __init__(
        self,
        suite_name: str,
        task_id: int,
        image_size: int = 128,
        ood_lighting_and_cam: bool = False,
        clutter_distractors: bool = False,
        seed: int = 0,
    ) -> None:
        if not has_libero():
            raise RuntimeError(
                "LiberoMultiTaskEnv requires `libero` + `robosuite` + `mujoco` "
                "(set PYTHONPATH to LIBERO repo or install `libero`)."
            )
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.suite_name = suite_name
        self.task_id = task_id
        self.image_size = image_size
        self.ood_lighting_and_cam = ood_lighting_and_cam
        self.clutter_distractors = clutter_distractors
        self.max_steps = LIBERO_SUITE_MAX_STEPS.get(suite_name, 300)
        self.rng = np.random.default_rng(seed)

        suite = benchmark.get_benchmark_dict()[suite_name]()
        task = suite.get_task(task_id)
        self.language: str = str(task.language)
        self.task_name: str = str(task.name)
        self.init_states = suite.get_task_init_states(task_id)

        bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=image_size,
            camera_widths=image_size,
        )
        self._env.seed(seed)
        self._raw_obs: Dict[str, Any] = {}
        self.steps = 0

    def close(self) -> None:
        if getattr(self, "_env", None) is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    def _apply_ood(self) -> None:
        if not self.ood_lighting_and_cam:
            return
        sim = self._env.env.sim
        if sim.model.nlight > 0:
            sim.model.light_diffuse[0] = np.clip(
                np.array([0.65, 0.72, 0.85]) + self.rng.uniform(-0.14, 0.14, size=3), 0.30, 0.98
            )
        try:
            cid = sim.model.camera_name2id("agentview")
            sim.model.cam_pos[cid] = sim.model.cam_pos[cid] + self.rng.uniform(-0.025, 0.025, size=3)
        except Exception:
            pass
        sim.forward()

    def _format_obs(self, raw_obs: Dict[str, Any]) -> Dict[str, Any]:
        from robosuite.utils.transform_utils import quat2axisangle

        # Exact `libero_lerobot` / `OpenPI` 180-deg flip convention
        av = raw_obs["agentview_image"][::-1, ::-1].copy()
        wr = raw_obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        if av.shape[0] != self.image_size:
            av = cv2.resize(av, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            wr = cv2.resize(wr, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        if self.clutter_distractors:
            av = inject_visual_clutter(av, self.rng, num_blocks=3)
        proprio = np.concatenate([
            np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32),
            np.asarray(quat2axisangle(raw_obs["robot0_eef_quat"]), dtype=np.float32),
            np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32),
        ]).astype(np.float32)
        return {
            "agentview": av,
            "wrist": wr,
            "proprio": proprio,
            "language": self.language,
        }

    def reset(self, init_state_idx: int = 0, settle_steps: int = 10) -> Dict[str, Any]:
        self._env.reset()
        idx = int(init_state_idx) % len(self.init_states)
        self._raw_obs = self._env.set_init_state(self.init_states[idx])
        self._apply_ood()
        for _ in range(settle_steps):
            self._raw_obs, _, _, _ = self._env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        self.steps = 0
        return self._format_obs(self._raw_obs)

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        if a.shape[0] < 7:
            a = np.pad(a, (0, 7 - a.shape[0]))
        self._raw_obs, rew, env_done, info = self._env.step(a[:7].tolist())
        self.steps += 1
        success = bool(self._env.check_success())
        done = bool(success or env_done or self.steps >= self.max_steps)
        info = dict(info or {})
        info["success"] = success
        return self._format_obs(self._raw_obs), float(rew), done, info


def load_libero_lerobot_meta(dataset_dir: Optional[str] = None) -> Tuple[Path, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads `meta/tasks.jsonl` and `meta/episodes.jsonl` from a LeRobot-format LIBERO dataset."""
    root = Path(dataset_dir or os.environ.get("LATENTBENCH_LIBERO_DATA", ""))
    if not root.exists():
        raise FileNotFoundError(
            "LIBERO LeRobot dataset directory not found. Pass `dataset_dir` or set `LATENTBENCH_LIBERO_DATA`."
        )
    tasks = [json.loads(line) for line in (root / "meta" / "tasks.jsonl").read_text().splitlines() if line.strip()]
    episodes = [json.loads(line) for line in (root / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
    return root, tasks, episodes
