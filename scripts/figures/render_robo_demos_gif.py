"""Render lightweight low-res GIF demos for LatentBench-Robo (Simple-5T & Hard-5T).

Generates two compact horizontal 1x5 strip GIFs from real 3D MuJoCo `RoboV2JEPASimEnv`
rollouts using the built-in scripted experts (`agentview` + bottom-right `wrist` PiP):
  - `assets/demo_robo_simple_5t.gif`
  - `assets/demo_robo_hard_5t.gif`

Usage:
  MUJOCO_GL=egl "$LATENTBENCH_MUJOCO_PYTHON" scripts/figures/render_robo_demos_gif.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
FONT_PATH = ASSETS / "fonts" / "HankenGrotesk.ttf"

SIMPLE_TASKS: List[Tuple[str, str]] = [
    ("panda_lift_distractor", "Lift-Distractor"),
    ("panda_wipe_hazard", "Wipe-HazardZone"),
    ("panda_bifurcate_antonym", "Bifurc-Antonym"),
    ("panda_reach_occlusion", "Reach-Occlusion"),
    ("panda_lift_camshift", "Lift-CamShift"),
]

HARD_TASKS: List[Tuple[str, str]] = [
    ("panda_door_causal", "Door-CausalLock"),
    ("panda_stack_2stage", "Stack-2Stage"),
    ("panda_se3_perturb", "SE3-7D-Perturb"),
    ("panda_pickplace_clutter", "PickPlace-Clutter"),
    ("panda_bimanual_lift", "Bimanual-14D"),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if FONT_PATH.exists():
        return ImageFont.truetype(str(FONT_PATH), size=size)
    return ImageFont.load_default()


def _rollout_frames(task_key: str, n_frames: int = 20, cell_px: int = 96) -> List[np.ndarray]:
    from latentlab.envs.robo_jepa_suite import RoboV2JEPASimEnv

    env = RoboV2JEPASimEnv(task_key=task_key, image_size=cell_px, seed=42)
    raw_frames: List[Tuple[np.ndarray, np.ndarray, bool]] = []
    try:
        obs0 = env.reset(seed=42)
        raw_frames.append((obs0["agentview"].copy(), obs0["wrist"].copy(), False))
        done_hold = 0
        for _ in range(env.max_steps):
            act = env.heuristic_expert_action()
            step_res = env.step(act)
            ok = bool(step_res.info.get("success", False))
            raw_frames.append((step_res.agentview.copy(), step_res.wrist.copy(), ok))
            if ok:
                done_hold += 1
                if done_hold >= 4:
                    break
    finally:
        env.close()

    # Subsample evenly to n_frames
    idxs = np.linspace(0, len(raw_frames) - 1, n_frames).round().astype(int)
    pip_px = 32
    out: List[np.ndarray] = []
    for idx in idxs:
        av, wr, ok = raw_frames[int(idx)]
        img = Image.fromarray(av).resize((cell_px, cell_px), Image.BILINEAR)
        wr_img = Image.fromarray(wr).resize((pip_px, pip_px), Image.BILINEAR)
        # Paste wrist camera PiP in bottom-right with a 1px light border
        bx = cell_px - pip_px - 3
        by = cell_px - pip_px - 3
        draw = ImageDraw.Draw(img)
        draw.rectangle([bx - 1, by - 1, bx + pip_px, by + pip_px], outline=(240, 244, 248))
        img.paste(wr_img, (bx, by))
        # Subtle green success dot in top-right once solved
        if ok:
            draw.ellipse([cell_px - 12, 4, cell_px - 4, 12], fill=(31, 157, 85), outline=(255, 255, 255))
        out.append(np.asarray(img, dtype=np.uint8))
    return out


def render_strip_gif(
    tasks: List[Tuple[str, str]],
    out_path: Path,
    accent_rgb: Tuple[int, int, int],
    n_frames: int = 20,
    cell_px: int = 96,
    fps: int = 7,
) -> None:
    print(f"[GIF] Rolling out {len(tasks)} tasks -> {out_path.name} ...", flush=True)
    task_frames = [_rollout_frames(k, n_frames=n_frames, cell_px=cell_px) for k, _ in tasks]

    gap = 4
    header_h = 20
    pad = 4
    w = pad * 2 + len(tasks) * cell_px + (len(tasks) - 1) * gap
    h = pad * 2 + header_h + cell_px
    font = _load_font(10)

    pil_frames: List[Image.Image] = []
    for t in range(n_frames):
        canvas = Image.new("RGB", (w, h), (248, 249, 250))
        draw = ImageDraw.Draw(canvas)
        for i, (_, label) in enumerate(tasks):
            x0 = pad + i * (cell_px + gap)
            # Clean header pill bar
            draw.rectangle([x0, pad, x0 + cell_px - 1, pad + header_h - 3], fill=(255, 255, 255), outline=(224, 228, 232))
            draw.rectangle([x0, pad, x0 + 3, pad + header_h - 3], fill=accent_rgb)
            draw.text((x0 + 6, pad + 3), label, fill=(32, 33, 36), font=font)
            canvas.paste(Image.fromarray(task_frames[i][t]), (x0, pad + header_h))
        # Quantize to compact 64-color palette for fast GitHub loading
        pil_frames.append(canvas.quantize(colors=64, method=Image.Quantize.MEDIANCUT))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    kb = out_path.stat().st_size / 1024.0
    print(f"[GIF] Saved {out_path} ({w}x{h}, {n_frames}f @ {fps}fps, {kb:.1f} KB)", flush=True)


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    render_strip_gif(
        SIMPLE_TASKS,
        ASSETS / "demo_robo_simple_5t.gif",
        accent_rgb=(26, 115, 232),
    )
    render_strip_gif(
        HARD_TASKS,
        ASSETS / "demo_robo_hard_5t.gif",
        accent_rgb=(201, 100, 66),
    )


if __name__ == "__main__":
    main()
