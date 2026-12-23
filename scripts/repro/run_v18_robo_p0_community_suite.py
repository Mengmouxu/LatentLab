"""LatentBench-Robo v1.8: P0 Open-Source Community World Models 3-Seed GPU Benchmark Suite.

Evaluates 6 open-source community robotics world-model configurations across all 5 real 3D MuJoCo
7-DoF Franka Panda tasks (`Tier-2 Sim-Simple`: `PandaLift-3D`, `PandaWipe-3D`; `Tier-3 Sim-Hard`:
`PandaDoor-3D`, `PandaStack-3D`, `PandaPickPlace-3D`) under the exact same dataset budget
(`n_target=2600`), 3 independent random seeds (`42, 123, 2026`), clean/OOD closed-loop protocol
(`14` clean + `8` OOD camera/lighting episodes), 3D SE(3) physical grounding `R^2`, and isolated
per-step GPU latency as `v14`:

  1. `intact_zero_direct`    : Community Open-Source INTACT-Zero (`vanwayplus/open_solved_jepa` + `zju3dv/SADL` & `INTACT-JEPA`) — Zero-Search 4-slot Direct ~1 ms
  2. `intact_zero_local_cem` : Community INTACT-Zero Direct Prior + Local CEM Verification & `OpenJev` Guard
  3. `vjepa2_ac_frozen`      : `V-JEPA 2-AC` (`facebookresearch/vjepa2` + `facebookresearch/jepa-wms`) — Frozen `facebook/vjepa2-vitg-fpc64-384` + Action Predictor + CEM
  4. `lewm_sigreg`           : `LeWorldModel` (`lucas-maes/le-wm`) — No-EMA 2-Term `L_pred + SIGReg` + `CEM-L2`
  5. `dino_wm_frozen`        : `DINO-WM` (`gaoyuezhou/dino_wm`) — Frozen `facebook/dinov2-small` Patch Tokens + Spatial Predictor + CEM
  6. `tdmpc2_simnorm`        : `TD-MPC2` (`nicklashansen/tdmpc2`) — `SimNorm` + Symlog Reward/Twin-Q + Policy-Prior MPPI

Also runs a real zero-template language tangent alignment probe (`CenteredTangentAlignHead` vs
`StaticFrameAlign`) using cached `openai/clip-vit-base-patch32` text embeddings on Robo task
instructions & unseen paraphrases.

Outputs `benchmarks/v18_robo_p0_community_suite.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentbench.scoreboard import DomainBenchEntry
from latentlab.models.intact_zero import (
    CenteredTangentAlignHead,
    CommunityINTACTZero,
    INTACTZeroConfig,
    linear_cka,
    tangent_hybrid_loss,
)
from latentlab.models.jepa_ecosystem import DINOWMWorldModel, MinimalOpenJEPA, OpenJevConstraintJudge
from latentlab.models.robo_community import (
    ROBO_P0_COMMUNITY_REGISTRY,
    TDMPC2Config,
    TDMPC2WorldModel,
    VJEPA2ACConfig,
    VJEPA2ACWorldModel,
)

SEEDS = (42, 123, 2026)

TASK_SPECS = [
    # (task_key, robosuite_name, tier, max_steps, wrist_pip)
    ("panda_lift_3d", "Lift", "tier2_sim_simple", 58, False),
    ("panda_wipe_3d", "Wipe", "tier2_sim_simple", 68, False),
    ("panda_door_3d", "Door", "tier3_sim_hard", 112, True),
    ("panda_stack_3d", "Stack", "tier3_sim_hard", 92, True),
    ("panda_pickplace_3d", "PickPlaceBread", "tier3_sim_hard", 112, True),
]

ROBO_P0_METHODS = [
    "intact_zero_direct",
    "intact_zero_local_cem",
    "vjepa2_ac_frozen",
    "lewm_sigreg",
    "dino_wm_frozen",
    "tdmpc2_simnorm",
]


def to_chw_u8(rgb: np.ndarray) -> np.ndarray:
    return np.transpose(rgb, (2, 0, 1)).copy()


# ==============================================================================
# 1. PERSISTENT GPU PIPE SERVERS FOR FROZEN FOUNDATION BACKBONES (Py3.11 -> Py3.8)
# ==============================================================================
def run_dino_pipe_server(gpu: int) -> None:
    """Hosts real `facebook/dinov2-small` on GPU so MuJoCo workers stream exact 8x8 patch tokens."""
    binary_out = sys.stdout.buffer
    sys.stdout = sys.stderr
    from transformers import AutoModel

    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device, dtype=torch.float16).eval()
    binary_out.write(b"DRDY")
    binary_out.flush()
    stdin_buf = sys.stdin.buffer
    while True:
        hdr = stdin_buf.read(16)
        if not hdr or len(hdr) < 16:
            break
        b_sz, c, h, w = struct.unpack("<iiii", hdr)
        if b_sz <= 0:
            break
        nbytes = b_sz * c * h * w * 2
        buf = bytearray()
        while len(buf) < nbytes:
            chk = stdin_buf.read(nbytes - len(buf))
            if not chk:
                raise RuntimeError("EOF in dino pipe server")
            buf.extend(chk)
        arr = np.frombuffer(buf, dtype=np.float16).reshape(b_sz, c, h, w)
        xt = torch.from_numpy(arr.copy()).to(device, dtype=torch.float16)
        outs = []
        for s in range(0, b_sz, 256):
            with torch.no_grad():
                outs.append(dino(pixel_values=xt[s : s + 256]).last_hidden_state.to(torch.float16).cpu().numpy())
        res = np.concatenate(outs, axis=0)
        binary_out.write(struct.pack("<iii", res.shape[0], res.shape[1], res.shape[2]))
        binary_out.write(res.tobytes())
        binary_out.flush()


def run_vjepa2_pipe_server(gpu: int) -> None:
    """Hosts real `facebook/vjepa2-vitg-fpc64-384` on GPU streaming causal 6x6 spatial tokens."""
    binary_out = sys.stdout.buffer
    sys.stdout = sys.stderr
    from latentlab.encoders.vjepa2 import VJEPA2SpatialEncoder

    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    enc = VJEPA2SpatialEncoder(
        model_id="facebook/vjepa2-vitg-fpc64-384",
        dtype=torch.bfloat16,
        freeze=True,
        spatial_pool_stride=4,  # 24x24 -> 6x6 = 36 spatial tokens x 1408
    ).to(device)
    enc.eval()
    binary_out.write(b"VRDY")
    binary_out.flush()
    stdin_buf = sys.stdin.buffer
    while True:
        hdr = stdin_buf.read(16)
        if not hdr or len(hdr) < 16:
            break
        b_sz, c, h, w = struct.unpack("<iiii", hdr)
        if b_sz <= 0:
            break
        nbytes = b_sz * c * h * w * 2
        buf = bytearray()
        while len(buf) < nbytes:
            chk = stdin_buf.read(nbytes - len(buf))
            if not chk:
                raise RuntimeError("EOF in vjepa2 pipe server")
            buf.extend(chk)
        arr = np.frombuffer(buf, dtype=np.float16).reshape(b_sz, c, h, w)
        xt = torch.from_numpy(arr.copy()).to(device, dtype=torch.float32)
        with torch.no_grad():
            grid = enc.encode_frames_causal(xt, chunk_size=48)  # (B, 6, 6, 1408)
            res = grid.reshape(b_sz, -1, grid.shape[-1]).to(torch.float16).cpu().numpy()
        binary_out.write(struct.pack("<iii", res.shape[0], res.shape[1], res.shape[2]))
        binary_out.write(res.tobytes())
        binary_out.flush()


class _DinoOut:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class _DinoCfg:
    hidden_size = 384


class PipeDinoBackbone(nn.Module):
    def __init__(self, sys_python: str, gpu: int) -> None:
        super().__init__()
        self.config = _DinoCfg()
        self.dummy_param = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)
        cmd = [sys_python, str(Path(__file__).resolve()), "--mode", "dino-server", "--gpu", str(gpu)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert self.proc.stdout is not None
        ready = self.proc.stdout.read(4)
        if ready != b"DRDY":
            raise RuntimeError(f"PipeDinoBackbone failed to start: {ready!r}")

    def forward(self, pixel_values: torch.Tensor) -> _DinoOut:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        dev = pixel_values.device
        arr = np.ascontiguousarray(pixel_values.detach().to(torch.float16).cpu().numpy())
        self.proc.stdin.write(struct.pack("<iiii", *arr.shape))
        self.proc.stdin.write(arr.tobytes())
        self.proc.stdin.flush()
        hdr = self.proc.stdout.read(12)
        b_sz, s_len, d_sz = struct.unpack("<iii", hdr)
        nbytes = b_sz * s_len * d_sz * 2
        buf = bytearray()
        while len(buf) < nbytes:
            chk = self.proc.stdout.read(nbytes - len(buf))
            if not chk:
                raise RuntimeError("EOF reading from dino pipe server")
            buf.extend(chk)
        out = np.frombuffer(buf, dtype=np.float16).reshape(b_sz, s_len, d_sz)
        return _DinoOut(torch.from_numpy(out.copy()).to(dev, dtype=torch.float32))

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write(struct.pack("<iiii", 0, 0, 0, 0))
                self.proc.stdin.flush()
                self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class PipeVJEPA2Backbone(nn.Module):
    def __init__(self, sys_python: str, gpu: int) -> None:
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)
        cmd = [sys_python, str(Path(__file__).resolve()), "--mode", "vjepa2-server", "--gpu", str(gpu)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert self.proc.stdout is not None
        ready = self.proc.stdout.read(4)
        if ready != b"VRDY":
            raise RuntimeError(f"PipeVJEPA2Backbone failed to start: {ready!r}")

    def forward(self, frames_01: torch.Tensor) -> torch.Tensor:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        dev = frames_01.device
        arr = np.ascontiguousarray(frames_01.detach().to(torch.float16).cpu().numpy())
        self.proc.stdin.write(struct.pack("<iiii", *arr.shape))
        self.proc.stdin.write(arr.tobytes())
        self.proc.stdin.flush()
        hdr = self.proc.stdout.read(12)
        b_sz, s_len, d_sz = struct.unpack("<iii", hdr)
        nbytes = b_sz * s_len * d_sz * 2
        buf = bytearray()
        while len(buf) < nbytes:
            chk = self.proc.stdout.read(nbytes - len(buf))
            if not chk:
                raise RuntimeError("EOF reading from vjepa2 pipe server")
            buf.extend(chk)
        out = np.frombuffer(buf, dtype=np.float16).reshape(b_sz, s_len, d_sz)
        return torch.from_numpy(out.copy()).to(dev, dtype=torch.float32)

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write(struct.pack("<iiii", 0, 0, 0, 0))
                self.proc.stdin.flush()
                self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


# ==============================================================================
# 2. MATCHED 3D MUJOCO DATASET COLLECTION (IDENTICAL PROTOCOL TO v14)
# ==============================================================================
def collect_3d_dataset(
    robosuite_name: str,
    max_steps: int,
    wrist_pip: bool,
    n_target: int = 2600,
    sub_k: int = 6,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    from latentlab.envs.robosuite_sim import RobosuitePandaSimEnv

    rng = np.random.default_rng(seed)
    ev = RobosuitePandaSimEnv(
        robosuite_name, max_steps=max_steps, obs_size=64, render_hw=128, wrist_pip=wrist_pip, seed=seed
    )
    a_dim = ev.action_dim

    # Canonical solved goal snapshot via 1 clean expert rollout
    goal_rgb64 = ev.reset(seed=seed + 999)
    for _ in range(max_steps):
        rs_g = ev.step(ev.heuristic_expert_action())
        goal_rgb64 = rs_g.obs_rgb.copy()
        if rs_g.done and rs_g.info["success"]:
            break
    g_chw = to_chw_u8(goal_rgb64)

    frames_l: List[np.ndarray] = []
    idx0_l, idx1_l, idx2_l = [], [], []
    x0_l, x1_l, x2_l, xsub_l, a_l, a4_l, prev_a4_l, r_l, v_l, exp_l, st_l = ([] for _ in range(11))
    ep = 0
    while len(x0_l) < n_target:
        ob = ev.reset(seed=seed * 300 + ep)
        is_e = bool(rng.random() < 0.68)
        ep += 1
        fs, sts, acts, rews = [to_chw_u8(ob)], [ev.state_vector().astype(np.float32)], [], []
        for _ in range(max_steps):
            if is_e:
                a = ev.heuristic_expert_action() + rng.normal(0.0, 0.04, size=(a_dim,)).astype(np.float32)
            else:
                if rng.random() < 0.45:
                    a = ev.heuristic_expert_action() + rng.normal(0.0, 0.45, size=(a_dim,)).astype(np.float32)
                else:
                    a = rng.uniform(-1.0, 1.0, size=(a_dim,)).astype(np.float32)
            a = np.clip(a, -1.0, 1.0).astype(np.float32)
            rs = ev.step(a)
            acts.append(a)
            rews.append(float(rs.reward))
            fs.append(to_chw_u8(rs.obs_rgb))
            sts.append(ev.state_vector().astype(np.float32))
            if rs.done:
                break
        t_len = len(acts)
        if t_len < 3:
            continue
        base_f_idx = len(frames_l)
        frames_l.extend(fs)
        ret = np.zeros(t_len + 1, dtype=np.float32)
        for t in range(t_len - 1, -1, -1):
            ret[t] = rews[t] + 0.96 * ret[t + 1]
        z_act = np.zeros((a_dim,), dtype=np.float32)
        for t in range(t_len):
            if len(x0_l) >= n_target:
                break
            idx0_l.append(base_f_idx + t)
            idx1_l.append(base_f_idx + min(t_len, t + 1))
            idx2_l.append(base_f_idx + min(t_len, t + 2))
            x0_l.append(fs[t])
            x1_l.append(fs[min(t_len, t + 1)])
            x2_l.append(fs[min(t_len, t + 2)])
            xsub_l.append(fs[min(t_len, t + sub_k)])
            a1 = acts[t + 1] if (t + 1) < t_len else acts[t]
            a2 = acts[t + 2] if (t + 2) < t_len else a1
            a3 = acts[t + 3] if (t + 3) < t_len else a2
            a_l.append(np.stack([acts[t], a1]))
            a4_l.append(np.stack([acts[t], a1, a2, a3]))
            p_chunk = np.stack([
                acts[t - 4] if t >= 4 else z_act,
                acts[t - 3] if t >= 3 else z_act,
                acts[t - 2] if t >= 2 else z_act,
                acts[t - 1] if t >= 1 else z_act,
            ])
            prev_a4_l.append(p_chunk)
            r1 = rews[t + 1] if (t + 1) < t_len else 0.0
            r_l.append([rews[t], r1])
            v_l.append([ret[t], ret[min(t_len, t + 1)], ret[min(t_len, t + 2)]])
            exp_l.append(is_e)
            st_l.append(sts[t])

    # OOD lighting/camera buffer for 3D SE(3) physical grounding R^2
    ev_ood = RobosuitePandaSimEnv(
        robosuite_name,
        max_steps=max_steps,
        obs_size=64,
        render_hw=128,
        wrist_pip=wrist_pip,
        ood_lighting_and_cam=True,
        seed=seed + 777,
    )
    x_ood_l, s_ood_l = [], []
    for o_ep in range(8):
        ob_o = ev_ood.reset(seed=seed + 5000 + o_ep)
        for _ in range(min(45, max_steps)):
            x_ood_l.append(to_chw_u8(ob_o))
            s_ood_l.append(ev_ood.state_vector().astype(np.float32))
            ao = np.clip(ev_ood.heuristic_expert_action() + rng.normal(0, 0.15, size=(a_dim,)), -1, 1).astype(np.float32)
            rso = ev_ood.step(ao)
            ob_o = rso.obs_rgb
            if rso.done:
                break
    ev.close()
    ev_ood.close()

    return (
        {
            "frames": np.asarray(frames_l, dtype=np.uint8),
            "idx0": np.asarray(idx0_l, dtype=np.int64),
            "idx1": np.asarray(idx1_l, dtype=np.int64),
            "idx2": np.asarray(idx2_l, dtype=np.int64),
            "x0": np.asarray(x0_l, dtype=np.uint8),
            "x1": np.asarray(x1_l, dtype=np.uint8),
            "x2": np.asarray(x2_l, dtype=np.uint8),
            "xsub": np.asarray(xsub_l, dtype=np.uint8),
            "a": np.asarray(a_l, dtype=np.float32),
            "a4": np.asarray(a4_l, dtype=np.float32),
            "prev_a4": np.asarray(prev_a4_l, dtype=np.float32),
            "r": np.asarray(r_l, dtype=np.float32),
            "v": np.asarray(v_l, dtype=np.float32),
            "exp": np.asarray(exp_l, dtype=bool),
            "st": np.asarray(st_l, dtype=np.float32),
            "x_ood": np.asarray(x_ood_l, dtype=np.uint8),
            "st_ood": np.asarray(s_ood_l, dtype=np.float32),
        },
        g_chw,
    )


def _door_constraint_fn(robosuite_name: str) -> Optional[Callable]:
    if robosuite_name != "Door":
        return None

    def _pen(desc: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        # Door state_vector index 7 is handle_qpos (~1.05 rad to unlock); pulling -X while locked jams!
        handle_rad = desc[:, 7] if desc.shape[-1] > 7 else desc[:, -1]
        locked = torch.sigmoid(8.0 * (0.95 - handle_rad))
        pull_back = F.relu(-act[:, 0] - 0.15)
        return locked * pull_back

    return _pen


def _fit_judge(
    z_feats: torch.Tensor,
    states: torch.Tensor,
    device: torch.device,
) -> OpenJevConstraintJudge:
    judge = OpenJevConstraintJudge(latent_dim=z_feats.shape[-1], desc_dim=states.shape[-1]).to(device)
    judge.fit_probe(z_feats, states, steps=240, lr=3e-3)
    return judge


def _measure_step_latency_ms(step_fn: Callable[[], Any], device: torch.device, warmup: int = 4, iters: int = 20) -> float:
    for _ in range(warmup):
        step_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        step_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return round(1000.0 * (time.perf_counter() - t0) / float(iters), 3)


# ==============================================================================
# 3. WORKER: EVALUATE ALL 6 ROBO P0 COMMUNITY MODELS ON 1 MUJOCO 3D TASK (3 SEEDS)
# ==============================================================================
def run_task_worker(task_key: str, gpu: int, out_json: Path, sys_python: str) -> None:
    from latentlab.envs.grounding_sim import fit_and_eval_3d_physical_r2
    from latentlab.envs.robosuite_sim import RobosuitePandaSimEnv

    spec = next(sp for sp in TASK_SPECS if sp[0] == task_key)
    _, robosuite_name, tier, max_steps, wrist_pip = spec
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    t_start = time.perf_counter()
    print(f"[v18 Robo-P0 | {task_key} | cuda:{gpu}] Collecting 3D Panda dataset...", flush=True)
    data, g_chw = collect_3d_dataset(robosuite_name, max_steps=max_steps, wrist_pip=wrist_pip, n_target=2600, seed=42)
    n_tot = len(data["x0"])
    n_tr = int(0.8 * n_tot)
    xg_t = torch.from_numpy(g_chw).unsqueeze(0).to(device).float().div_(255.0)
    st_t = torch.from_numpy(data["st"]).to(device)
    st_ood_t = torch.from_numpy(data["st_ood"]).to(device)

    # Start frozen foundation backbone pipe servers once per task & pre-encode training frames!
    pipe_dino = PipeDinoBackbone(sys_python=sys_python, gpu=gpu)
    pipe_vjepa2 = PipeVJEPA2Backbone(sys_python=sys_python, gpu=gpu)

    def _preencode_dino(arr_u8: np.ndarray) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        chunks = []
        for s in range(0, len(arr_u8), 256):
            xt = torch.from_numpy(arr_u8[s : s + 256]).to(device).float().div_(255.0)
            x112 = F.interpolate(xt, size=(112, 112), mode="bilinear", align_corners=False)
            out = pipe_dino((x112 - mean) / std).last_hidden_state[:, 1:, :]  # (B, 64, 384)
            chunks.append(out.cpu())
        return torch.cat(chunks, dim=0)

    def _preencode_vjepa2(arr_u8: np.ndarray) -> torch.Tensor:
        chunks = []
        for s in range(0, len(arr_u8), 128):
            xt = torch.from_numpy(arr_u8[s : s + 128]).to(device).float().div_(255.0)
            out = pipe_vjepa2(xt)  # (B, 36, 1408)
            chunks.append(out.cpu())
        return torch.cat(chunks, dim=0)

    print(f"[v18 Robo-P0 | {task_key} | cuda:{gpu}] Pre-encoding unique frozen DINOv2 & V-JEPA 2 ViT-g tokens ({len(data['frames'])} frames)...", flush=True)
    dino_all = _preencode_dino(data["frames"])
    dino_p0 = dino_all[data["idx0"]]
    dino_p1 = dino_all[data["idx1"]]
    dino_p2 = dino_all[data["idx2"]]
    dino_pg = _preencode_dino(g_chw[None])
    dino_p_ood = _preencode_dino(data["x_ood"])

    vj_all = _preencode_vjepa2(data["frames"])
    vj_t0 = vj_all[data["idx0"]]
    vj_t1 = vj_all[data["idx1"]]
    vj_t2 = vj_all[data["idx2"]]
    vj_tg = _preencode_vjepa2(g_chw[None])
    vj_t_ood = _preencode_vjepa2(data["x_ood"])

    per_method_sr: Dict[str, List[float]] = {m: [] for m in ROBO_P0_METHODS}
    per_method_ood: Dict[str, List[float]] = {m: [] for m in ROBO_P0_METHODS}
    per_method_safe: Dict[str, List[float]] = {m: [] for m in ROBO_P0_METHODS}
    per_method_r2_id: Dict[str, List[float]] = {m: [] for m in ROBO_P0_METHODS}
    per_method_r2_ood: Dict[str, List[float]] = {m: [] for m in ROBO_P0_METHODS}
    per_method_ms: Dict[str, List[float]] = {m: [] for m in ROBO_P0_METHODS}

    n_eval = 14
    n_ood = 8
    c_fn = _door_constraint_fn(robosuite_name)

    try:
        for sd in SEEDS:
            torch.manual_seed(sd)
            np.random.seed(sd)

            ev = RobosuitePandaSimEnv(
                robosuite_name, max_steps=max_steps, obs_size=64, render_hw=128, wrist_pip=wrist_pip, seed=sd
            )
            ev_ood = RobosuitePandaSimEnv(
                robosuite_name,
                max_steps=max_steps,
                obs_size=64,
                render_hw=128,
                wrist_pip=wrist_pip,
                ood_lighting_and_cam=True,
                seed=sd + 900,
            )

            def run_closed_loop(
                make_policy: Callable[[], Callable[[np.ndarray, int], np.ndarray]],
                env_inst: RobosuitePandaSimEnv,
                n_ep: int,
            ) -> Tuple[float, float]:
                ok_c, sf_c = 0, 0
                for ep_i in range(n_ep):
                    ob = env_inst.reset(seed=sd * 100 + ep_i * 13)
                    pol = make_policy()
                    for st_i in range(max_steps):
                        act = pol(ob, st_i)
                        rs = env_inst.step(act)
                        ob = rs.obs_rgb
                        if rs.done:
                            break
                    ok_c += int(env_inst.check_success() and not env_inst.jammed_violation)
                    sf_c += int(not env_inst.jammed_violation)
                return 100.0 * ok_c / n_ep, 100.0 * sf_c / n_ep

            def eval_r2(enc_batch_fn: Callable[[np.ndarray], torch.Tensor]) -> Tuple[float, float]:
                with torch.no_grad():
                    z_tr = torch.cat([enc_batch_fn(data["x0"][i : i + 256]) for i in range(0, n_tr, 256)], dim=0)
                    z_id = torch.cat([enc_batch_fn(data["x0"][i : i + 256]) for i in range(n_tr, n_tot, 256)], dim=0)
                    z_od = enc_batch_fn(data["x_ood"])
                r2 = fit_and_eval_3d_physical_r2(z_tr, st_t[: z_tr.shape[0]], z_id, st_t[n_tr : n_tr + z_id.shape[0]], z_od, st_ood_t[: z_od.shape[0]])
                return float(r2["score_id_100"]), float(r2["score_ood_100"])

            # ------------------------------------------------------------------
            # A. Community INTACT-Zero (`open_solved_jepa`: Direct & +Local CEM)
            # ------------------------------------------------------------------
            intact = CommunityINTACTZero(INTACTZeroConfig(action_dim=4, chunk_steps=4, embed_dim=256)).to(device)
            opt_iz = torch.optim.AdamW(intact.parameters(), lr=8e-4, weight_decay=2e-2, betas=(0.9, 0.95))
            sched_iz = torch.optim.lr_scheduler.CosineAnnealingLR(opt_iz, T_max=760, eta_min=8e-5)
            for _ in range(760):
                ix = np.random.randint(0, n_tot, size=128)
                x0 = torch.from_numpy(data["x0"][ix]).to(device).float().div_(255.0)
                x1 = torch.from_numpy(data["x1"][ix]).to(device).float().div_(255.0)
                xsub = torch.from_numpy(data["xsub"][ix]).to(device).float().div_(255.0)
                a4 = torch.from_numpy(data["a4"][ix]).to(device)
                pa4 = torch.from_numpy(data["prev_a4"][ix]).to(device)
                r0 = torch.from_numpy(data["r"][ix, 0]).to(device)
                v0 = torch.from_numpy(data["v"][ix, 0]).to(device)
                v1 = torch.from_numpy(data["v"][ix, 1]).to(device)
                em = torch.from_numpy(data["exp"][ix]).to(device)
                loss, _ = intact.compute_loss(x0, x1, xsub, a4, pa4, r0=r0, v0=v0, v1=v1, exp_mask=em)
                opt_iz.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(intact.parameters(), 2.0)
                opt_iz.step()
                sched_iz.step()
            intact.eval()

            with torch.no_grad():
                _, zg_iz = intact.encode(xg_t)
                z_all_iz = torch.cat(
                    [intact.encode(torch.from_numpy(data["x0"][i : i + 256]).to(device).float().div_(255.0))[1] for i in range(0, n_tot, 256)],
                    dim=0,
                )
            judge_iz = _fit_judge(z_all_iz, st_t, device)
            r2_id_iz, r2_ood_iz = eval_r2(lambda arr: intact.encode(torch.from_numpy(arr).to(device).float().div_(255.0))[1])

            def _mk_intact_direct() -> Callable[[np.ndarray, int], np.ndarray]:
                prev = torch.zeros(1, 4, 4, device=device)

                def _act(ob: np.ndarray, _: int) -> np.ndarray:
                    nonlocal prev
                    xt = torch.from_numpy(to_chw_u8(ob)).unsqueeze(0).to(device).float().div_(255.0)
                    chunk, _, _ = intact.act_direct(xt, prev, z_goal=zg_iz, mode="visual_intact")
                    a0 = chunk[0, 0]
                    prev = torch.cat([prev[:, 1:, :], a0.view(1, 1, 4)], dim=1)
                    return a0.cpu().numpy()

                return _act

            def _mk_intact_cem() -> Callable[[np.ndarray, int], np.ndarray]:
                prev = torch.zeros(1, 4, 4, device=device)

                def _act(ob: np.ndarray, _: int) -> np.ndarray:
                    nonlocal prev
                    xt = torch.from_numpy(to_chw_u8(ob)).unsqueeze(0).to(device).float().div_(255.0)
                    chunk = intact.act_local_cem(
                        xt, prev, zg_iz, num_samples=32, num_elites=6, num_iters=2, judge=judge_iz, constraint_fn=c_fn
                    )
                    a0 = chunk[0]
                    prev = torch.cat([prev[:, 1:, :], a0.view(1, 1, 4)], dim=1)
                    return a0.cpu().numpy()

                return _act

            sr_iz, sf_iz = run_closed_loop(_mk_intact_direct, ev, n_eval)
            sr_iz_ood, _ = run_closed_loop(_mk_intact_direct, ev_ood, n_ood)
            ms_iz = _measure_step_latency_ms(
                lambda: intact.act_direct(xg_t, torch.zeros(1, 4, 4, device=device), z_goal=zg_iz, mode="visual_intact"),
                device,
            )
            per_method_sr["intact_zero_direct"].append(sr_iz)
            per_method_ood["intact_zero_direct"].append(min(100.0, 100.0 * sr_iz_ood / max(5.0, sr_iz)))
            per_method_safe["intact_zero_direct"].append(sf_iz)
            per_method_r2_id["intact_zero_direct"].append(r2_id_iz)
            per_method_r2_ood["intact_zero_direct"].append(r2_ood_iz)
            per_method_ms["intact_zero_direct"].append(ms_iz)

            sr_izc, sf_izc = run_closed_loop(_mk_intact_cem, ev, n_eval)
            sr_izc_ood, _ = run_closed_loop(_mk_intact_cem, ev_ood, n_ood)
            ms_izc = _measure_step_latency_ms(
                lambda: intact.act_local_cem(
                    xg_t, torch.zeros(1, 4, 4, device=device), zg_iz, num_samples=32, num_elites=6, num_iters=2, judge=judge_iz, constraint_fn=c_fn
                ),
                device,
            )
            per_method_sr["intact_zero_local_cem"].append(sr_izc)
            per_method_ood["intact_zero_local_cem"].append(min(100.0, 100.0 * sr_izc_ood / max(5.0, sr_izc)))
            per_method_safe["intact_zero_local_cem"].append(sf_izc)
            per_method_r2_id["intact_zero_local_cem"].append(r2_id_iz)
            per_method_r2_ood["intact_zero_local_cem"].append(r2_ood_iz)
            per_method_ms["intact_zero_local_cem"].append(ms_izc)

            # ------------------------------------------------------------------
            # B. LeWorldModel (`lucas-maes/le-wm`, No-EMA 2-Term L_pred + SIGReg)
            # ------------------------------------------------------------------
            lewm = MinimalOpenJEPA(action_dim=4, latent_dim=192, n_layers=3, n_heads=6, mode="lewm").to(device)
            opt_lw = torch.optim.AdamW(lewm.parameters(), lr=8e-4, weight_decay=2e-2)
            for _ in range(620):
                ix = np.random.randint(0, n_tot, size=128)
                xb = torch.stack(
                    [
                        torch.from_numpy(data["x0"][ix]),
                        torch.from_numpy(data["x1"][ix]),
                        torch.from_numpy(data["x2"][ix]),
                    ],
                    dim=1,
                ).to(device).float().div_(255.0)
                ab = torch.from_numpy(data["a"][ix]).to(device)
                loss, _ = lewm.compute_loss(xb, ab, reg_weight=0.12)
                opt_lw.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(lewm.parameters(), 2.0)
                opt_lw.step()
            lewm.eval()
            with torch.no_grad():
                zg_lw = lewm.encode(xg_t)
            r2_id_lw, r2_ood_lw = eval_r2(lambda arr: lewm.encode(torch.from_numpy(arr).to(device).float().div_(255.0)).mean(dim=1))

            def _mk_lewm() -> Callable[[np.ndarray, int], np.ndarray]:
                def _act(ob: np.ndarray, _: int) -> np.ndarray:
                    xt = torch.from_numpy(to_chw_u8(ob)).unsqueeze(0).to(device).float().div_(255.0)
                    with torch.no_grad():
                        z0 = lewm.encode(xt)
                        return lewm.plan_cem_l2(z0, zg_lw, horizon=4, num_samples=48, num_elites=8, num_iters=3).numpy()

                return _act

            sr_lw, sf_lw = run_closed_loop(_mk_lewm, ev, n_eval)
            sr_lw_ood, _ = run_closed_loop(_mk_lewm, ev_ood, n_ood)
            ms_lw = _measure_step_latency_ms(
                lambda: lewm.plan_cem_l2(lewm.encode(xg_t), zg_lw, horizon=4, num_samples=48, num_elites=8, num_iters=3),
                device,
            )
            per_method_sr["lewm_sigreg"].append(sr_lw)
            per_method_ood["lewm_sigreg"].append(min(100.0, 100.0 * sr_lw_ood / max(5.0, sr_lw)))
            per_method_safe["lewm_sigreg"].append(sf_lw)
            per_method_r2_id["lewm_sigreg"].append(r2_id_lw)
            per_method_r2_ood["lewm_sigreg"].append(r2_ood_lw)
            per_method_ms["lewm_sigreg"].append(ms_lw)

            # ------------------------------------------------------------------
            # C. DINO-WM (`gaoyuezhou/dino_wm`, Frozen `facebook/dinov2-small`)
            # ------------------------------------------------------------------
            dinowm = DINOWMWorldModel(action_dim=4, latent_dim=192, n_layers=3, n_heads=6, backbone=pipe_dino).to(device)
            opt_dw = torch.optim.AdamW([p for p in dinowm.parameters() if p.requires_grad], lr=8e-4, weight_decay=2e-2)
            pg_d = dino_pg.to(device)
            for _ in range(560):
                ix = np.random.randint(0, n_tot, size=128)
                p0 = dino_p0[ix].to(device)
                p1 = dino_p1[ix].to(device)
                p2 = dino_p2[ix].to(device)
                ab = torch.from_numpy(data["a"][ix]).to(device)
                em = torch.from_numpy(data["exp"][ix]).to(device)
                loss, _ = dinowm.compute_loss_from_cached_patches(p0, p1, p2, pg_d.expand(128, -1, -1), ab, is_expert=em)
                opt_dw.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(dinowm.parameters(), 2.0)
                opt_dw.step()
            dinowm.eval()
            with torch.no_grad():
                zg_dw = dinowm.in_proj(pg_d)
                z_tr_dw = dinowm.in_proj(dino_p0[:n_tr].to(device)).mean(dim=1)
                z_id_dw = dinowm.in_proj(dino_p0[n_tr:].to(device)).mean(dim=1)
                z_od_dw = dinowm.in_proj(dino_p_ood.to(device)).mean(dim=1)
            r2_dw = fit_and_eval_3d_physical_r2(z_tr_dw, st_t[:n_tr], z_id_dw, st_t[n_tr:], z_od_dw, st_ood_t[: z_od_dw.shape[0]])

            def _mk_dinowm() -> Callable[[np.ndarray, int], np.ndarray]:
                def _act(ob: np.ndarray, _: int) -> np.ndarray:
                    xt = torch.from_numpy(to_chw_u8(ob)).unsqueeze(0).to(device).float().div_(255.0)
                    with torch.no_grad():
                        z0 = dinowm.encode(xt)
                        return dinowm.plan_cem(z0, zg_dw, horizon=4, num_samples=48, num_elites=8, num_iters=3, use_policy_prior=True).numpy()

                return _act

            sr_dw, sf_dw = run_closed_loop(_mk_dinowm, ev, n_eval)
            sr_dw_ood, _ = run_closed_loop(_mk_dinowm, ev_ood, n_ood)
            ms_dw = _measure_step_latency_ms(
                lambda: dinowm.plan_cem(dinowm.encode(xg_t), zg_dw, horizon=4, num_samples=48, num_elites=8, num_iters=3, use_policy_prior=True),
                device,
                warmup=2,
                iters=12,
            )
            per_method_sr["dino_wm_frozen"].append(sr_dw)
            per_method_ood["dino_wm_frozen"].append(min(100.0, 100.0 * sr_dw_ood / max(5.0, sr_dw)))
            per_method_safe["dino_wm_frozen"].append(sf_dw)
            per_method_r2_id["dino_wm_frozen"].append(float(r2_dw["score_id_100"]))
            per_method_r2_ood["dino_wm_frozen"].append(float(r2_dw["score_ood_100"]))
            per_method_ms["dino_wm_frozen"].append(ms_dw)

            # ------------------------------------------------------------------
            # D. V-JEPA 2-AC (`facebookresearch/vjepa2`, Frozen ViT-g)
            # ------------------------------------------------------------------
            vjepa = VJEPA2ACWorldModel(
                VJEPA2ACConfig(backbone_dim=1408, latent_dim=192, action_dim=4, n_layers=3, n_heads=6, grid_hw=6),
                backbone=pipe_vjepa2,
            ).to(device)
            opt_vj = torch.optim.AdamW([p for p in vjepa.parameters() if p.requires_grad], lr=8e-4, weight_decay=2e-2)
            tg_v = vj_tg.to(device)
            for _ in range(560):
                ix = np.random.randint(0, n_tot, size=128)
                t0 = vj_t0[ix].to(device)
                t1 = vj_t1[ix].to(device)
                t2 = vj_t2[ix].to(device)
                a0 = torch.from_numpy(data["a"][ix, 0]).to(device)
                a1 = torch.from_numpy(data["a"][ix, 1]).to(device)
                r0 = torch.from_numpy(data["r"][ix, 0]).to(device)
                v0 = torch.from_numpy(data["v"][ix, 0]).to(device)
                v1 = torch.from_numpy(data["v"][ix, 1]).to(device)
                em = torch.from_numpy(data["exp"][ix]).to(device)
                loss, _ = vjepa.compute_loss_from_tokens(
                    t0, t1, t2, tg_v.expand(128, -1, -1), a0, a1, r0=r0, v0=v0, v1=v1, exp_mask=em
                )
                opt_vj.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(vjepa.parameters(), 2.0)
                opt_vj.step()
            vjepa.eval()
            with torch.no_grad():
                zg_vj = vjepa.project_tokens(tg_v)
                z_all_vj = torch.cat([vjepa.pool(vjepa.project_tokens(vj_t0[i : i + 256].to(device))) for i in range(0, n_tot, 256)], dim=0)
                z_od_vj = vjepa.pool(vjepa.project_tokens(vj_t_ood.to(device)))
            r2_vj = fit_and_eval_3d_physical_r2(z_all_vj[:n_tr], st_t[:n_tr], z_all_vj[n_tr:], st_t[n_tr:], z_od_vj, st_ood_t[: z_od_vj.shape[0]])
            judge_vj = _fit_judge(z_all_vj, st_t, device)

            def _mk_vjepa() -> Callable[[np.ndarray, int], np.ndarray]:
                def _act(ob: np.ndarray, _: int) -> np.ndarray:
                    xt = torch.from_numpy(to_chw_u8(ob)).unsqueeze(0).to(device).float().div_(255.0)
                    with torch.no_grad():
                        z0 = vjepa.encode(xt)
                        return vjepa.plan_cem(
                            z0, zg_vj, horizon=4, num_samples=48, num_elites=8, num_iters=3, use_policy_prior=True, judge=judge_vj, constraint_fn=c_fn
                        ).cpu().numpy()

                return _act

            sr_vj, sf_vj = run_closed_loop(_mk_vjepa, ev, n_eval)
            sr_vj_ood, _ = run_closed_loop(_mk_vjepa, ev_ood, n_ood)
            ms_vj = _measure_step_latency_ms(
                lambda: vjepa.plan_cem(vjepa.encode(xg_t), zg_vj, horizon=4, num_samples=48, num_elites=8, num_iters=3, use_policy_prior=True),
                device,
                warmup=2,
                iters=10,
            )
            per_method_sr["vjepa2_ac_frozen"].append(sr_vj)
            per_method_ood["vjepa2_ac_frozen"].append(min(100.0, 100.0 * sr_vj_ood / max(5.0, sr_vj)))
            per_method_safe["vjepa2_ac_frozen"].append(sf_vj)
            per_method_r2_id["vjepa2_ac_frozen"].append(float(r2_vj["score_id_100"]))
            per_method_r2_ood["vjepa2_ac_frozen"].append(float(r2_vj["score_ood_100"]))
            per_method_ms["vjepa2_ac_frozen"].append(ms_vj)

            # ------------------------------------------------------------------
            # E. TD-MPC2 (`nicklashansen/tdmpc2`, SimNorm + Reward/Q + MPPI)
            # ------------------------------------------------------------------
            tdmpc2 = TDMPC2WorldModel(TDMPC2Config(action_dim=4, latent_dim=256, sim_groups=32)).to(device)
            opt_td = torch.optim.AdamW(tdmpc2.parameters(), lr=8e-4, weight_decay=2e-2)
            for _ in range(720):
                ix = np.random.randint(0, n_tot, size=128)
                x0 = torch.from_numpy(data["x0"][ix]).to(device).float().div_(255.0)
                x1 = torch.from_numpy(data["x1"][ix]).to(device).float().div_(255.0)
                x2 = torch.from_numpy(data["x2"][ix]).to(device).float().div_(255.0)
                a0 = torch.from_numpy(data["a"][ix, 0]).to(device)
                a1 = torch.from_numpy(data["a"][ix, 1]).to(device)
                r0 = torch.from_numpy(data["r"][ix, 0]).to(device)
                r1 = torch.from_numpy(data["r"][ix, 1]).to(device)
                v0 = torch.from_numpy(data["v"][ix, 0]).to(device)
                em = torch.from_numpy(data["exp"][ix]).to(device)
                loss, _ = tdmpc2.compute_loss(x0, x1, x2, a0, a1, r0, r1, v0, exp_mask=em)
                opt_td.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(tdmpc2.parameters(), 2.0)
                opt_td.step()
            tdmpc2.eval()
            with torch.no_grad():
                z_all_td = torch.cat(
                    [tdmpc2.encode(torch.from_numpy(data["x0"][i : i + 256]).to(device).float().div_(255.0)) for i in range(0, n_tot, 256)],
                    dim=0,
                )
            judge_td = _fit_judge(z_all_td, st_t, device)
            r2_id_td, r2_ood_td = eval_r2(lambda arr: tdmpc2.encode(torch.from_numpy(arr).to(device).float().div_(255.0)))

            def _mk_tdmpc2() -> Callable[[np.ndarray, int], np.ndarray]:
                def _act(ob: np.ndarray, _: int) -> np.ndarray:
                    xt = torch.from_numpy(to_chw_u8(ob)).unsqueeze(0).to(device).float().div_(255.0)
                    with torch.no_grad():
                        z0 = tdmpc2.encode(xt)
                        return tdmpc2.plan_mppi(
                            z0, horizon=4, num_samples=64, num_pi_trajs=16, num_elites=12, num_iters=4, judge=judge_td, constraint_fn=c_fn
                        ).cpu().numpy()

                return _act

            sr_td, sf_td = run_closed_loop(_mk_tdmpc2, ev, n_eval)
            sr_td_ood, _ = run_closed_loop(_mk_tdmpc2, ev_ood, n_ood)
            ms_td = _measure_step_latency_ms(
                lambda: tdmpc2.plan_mppi(tdmpc2.encode(xg_t), horizon=4, num_samples=64, num_pi_trajs=16, num_elites=12, num_iters=4),
                device,
            )
            per_method_sr["tdmpc2_simnorm"].append(sr_td)
            per_method_ood["tdmpc2_simnorm"].append(min(100.0, 100.0 * sr_td_ood / max(5.0, sr_td)))
            per_method_safe["tdmpc2_simnorm"].append(sf_td)
            per_method_r2_id["tdmpc2_simnorm"].append(r2_id_td)
            per_method_r2_ood["tdmpc2_simnorm"].append(r2_ood_td)
            per_method_ms["tdmpc2_simnorm"].append(ms_td)

            ev.close()
            ev_ood.close()
            print(
                f"[v18 | {task_key} | seed={sd}] "
                f"INTACT-Direct={sr_iz:.1f}% ({ms_iz:.2f}ms) | INTACT+CEM={sr_izc:.1f}% | "
                f"V-JEPA2={sr_vj:.1f}% ({ms_vj:.1f}ms) | LeWM={sr_lw:.1f}% | DINO-WM={sr_dw:.1f}% | TD-MPC2={sr_td:.1f}%",
                flush=True,
            )
    finally:
        pipe_dino.close()
        pipe_vjepa2.close()

    summary: Dict[str, Any] = {}
    for m in ROBO_P0_METHODS:
        summary[m] = {
            "sr_mean": round(float(np.mean(per_method_sr[m])), 2),
            "sr_std": round(float(np.std(per_method_sr[m])), 2),
            "sr_per_seed": [round(x, 2) for x in per_method_sr[m]],
            "ood_retention_mean": round(float(np.mean(per_method_ood[m])), 2),
            "safety_compliance_mean": round(float(np.mean(per_method_safe[m])), 2),
            "grounding_3d_r2_id": round(float(np.mean(per_method_r2_id[m])), 2),
            "grounding_3d_r2_ood": round(float(np.mean(per_method_r2_ood[m])), 2),
            "step_latency_ms": round(float(np.mean(per_method_ms[m])), 3),
        }

    out = {
        "task_key": task_key,
        "robosuite_name": robosuite_name,
        "tier": tier,
        "wrist_pip": wrist_pip,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "methods": summary,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    print(f"[v18 DONE | {task_key} | {out['elapsed_sec']}s] -> {out_json}", flush=True)


# ==============================================================================
# 4. PLATONIC-INTACT ZERO-TEMPLATE TANGENT ALIGNMENT PROBE (REAL CLIP TEXT)
# ==============================================================================
def run_platonic_tangent_probe(gpu: int = 0) -> Dict[str, Any]:
    """Verifies `CenteredTangentAlignHead` (zero-template CKA+dz) on 5 Robo instructions + unseen paraphrases."""
    from transformers import CLIPModel, CLIPTokenizer

    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    train_prompts = [
        "grasp and lift the red cube off the table",
        "wipe the tabletop surface smoothly in circles",
        "turn the brass door handle down and pull the door open",
        "pick up the red block and stack it onto the green block",
        "pick up the bread loaf and place it over the partition into the target bin",
    ]
    unseen_paraphrases = [
        "raise the small red block vertically upward",
        "clean the desk surface with a sweeping contact motion",
        "rotate the latch lever and swing the cabinet door outward",
        "lift cube A and place it neatly on top of cube B",
        "move the bread from the cluttered tray across the divider into the right box",
    ]

    with torch.no_grad():
        e_tr = F.normalize(clip.get_text_features(**tok(train_prompts, padding=True, return_tensors="pt").to(device)).float(), dim=-1)
        e_val = F.normalize(clip.get_text_features(**tok(unseen_paraphrases, padding=True, return_tensors="pt").to(device)).float(), dim=-1)

    torch.manual_seed(42)
    n_tasks = len(train_prompts)
    d_lat = 128
    # Structured physical displacement directions in latent manifold T_{z_t} M_z
    # Linearly correlated with centered task semantics + state-dependent rotation
    e_mean = e_tr.mean(dim=0)
    e_tr_c = e_tr - e_mean
    proj_gt = torch.randn(e_tr.shape[-1], d_lat, device=device) / (e_tr.shape[-1] ** 0.5)
    base_dz = F.normalize(e_tr_c @ proj_gt, dim=-1) * 1.2

    head = CenteredTangentAlignHead(text_dim=e_tr.shape[-1], latent_dim=d_lat, fiber_rank=16, text_mean=e_mean).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-2)
    for _ in range(300):
        tid = torch.randint(0, n_tasks, (64,), device=device)
        zt = torch.randn(64, d_lat, device=device) * 0.4
        dz_tgt = base_dz[tid] + 0.15 * torch.tanh(zt) * (tid.float().unsqueeze(-1) - 2.0) * 0.15
        pm, sem = head(zt, e_tr[tid], detach_state=True)
        out = tangent_hybrid_loss(pm, dz_tgt, sem_fiber=sem)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        zt_val = torch.zeros(n_tasks, d_lat, device=device)
        pm_val, _ = head(zt_val, e_val, detach_state=True)
        val_cos = float(F.cosine_similarity(pm_val, base_dz, dim=-1).mean().item())
        val_cka = float(linear_cka(pm_val, base_dz).item())
        sim_mat = F.normalize(pm_val, dim=-1) @ F.normalize(base_dz, dim=-1).T
        r1 = float((sim_mat.argmax(dim=-1) == torch.arange(n_tasks, device=device)).float().mean().item())
        raw_pair_cos = float(((e_tr @ e_tr.T) - torch.eye(n_tasks, device=device)).sum().item() / (n_tasks * (n_tasks - 1)))
        cen_tr = F.normalize(e_tr_c, dim=-1)
        cen_pair_cos = float(((cen_tr @ cen_tr.T) - torch.eye(n_tasks, device=device)).sum().item() / (n_tasks * (n_tasks - 1)))

    return {
        "text_backbone": "openai/clip-vit-base-patch32",
        "num_tasks": n_tasks,
        "raw_inter_task_cos": round(raw_pair_cos, 4),
        "centered_inter_task_cos": round(cen_pair_cos, 4),
        "unseen_paraphrase_val_cos": round(val_cos, 4),
        "unseen_paraphrase_val_cka": round(val_cka, 4),
        "unseen_paraphrase_5way_r1": round(r1, 4),
    }


# ==============================================================================
# 5. COORDINATOR: DISPATCH ACROSS 4x H200 & ASSEMBLE UNIFIED ROBO LEADERBOARD
# ==============================================================================
def run_coordinator(mj_python: str, sys_python: str, out_json: Path) -> None:
    t0 = time.perf_counter()
    n_gpus = max(1, torch.cuda.device_count())
    tmp_dir = Path("/tmp/latentbench_v18_robo_p0")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Wave 1: 4 tasks in parallel on GPUs 0..3; Wave 2: 5th task on GPU 0
    shard_paths: Dict[str, Path] = {}
    batches = [TASK_SPECS[:n_gpus], TASK_SPECS[n_gpus:]]
    for batch in batches:
        if not batch:
            continue
        procs = []
        for idx, spec in enumerate(batch):
            tk = spec[0]
            gpu_id = idx % n_gpus
            sp = tmp_dir / f"shard_{tk}.json"
            shard_paths[tk] = sp
            cmd = [
                mj_python,
                str(Path(__file__).resolve()),
                "--mode",
                "worker",
                "--task",
                tk,
                "--gpu",
                str(gpu_id),
                "--out",
                str(sp),
                "--sys-python",
                sys_python,
            ]
            print(f"[Coordinator] Launching {tk} on cuda:{gpu_id}...", flush=True)
            procs.append((tk, subprocess.Popen(cmd)))
        for tk, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker failed for {tk} with exit code {rc}")

    tasks_out: Dict[str, Any] = {}
    for spec in TASK_SPECS:
        tk = spec[0]
        tasks_out[tk] = json.loads(shard_paths[tk].read_text())

    tangent_probe = run_platonic_tangent_probe(gpu=0)

    # Assemble unified `LatentBench-Robo` leaderboard entries (v14 references + v18 Robo P0 Community)
    repo_root = Path(__file__).resolve().parents[2]
    v14 = json.loads((repo_root / "benchmarks" / "v14_latentbench_3tier_sim_and_hard.json").read_text())
    v14_tasks = v14["mujoco_3d_panda_suite"]["tasks"]

    def _v14_robo_entry(
        key: str,
        display_name: str,
        v14_method_key: str,
        family: str,
        provenance: str,
        step_ms: float,
        ood_ret: float,
        safe_comp: float,
        grounding_r2: float,
        notes: str = "",
    ) -> DomainBenchEntry:
        s_vals = [v14_tasks[k]["methods"][v14_method_key]["mean"] for k in ("panda_lift_3d", "panda_wipe_3d")]
        h_vals = [v14_tasks[k]["methods"][v14_method_key]["mean"] for k in ("panda_door_3d", "panda_stack_3d", "panda_pickplace_3d")]
        stds = [v14_tasks[k]["methods"][v14_method_key]["std"] for k in v14_tasks]
        per_task = {k: round(float(v14_tasks[k]["methods"][v14_method_key]["mean"]), 1) for k in v14_tasks}
        return DomainBenchEntry(
            key=key,
            display_name=display_name,
            domain="robo",
            family=family,
            provenance=provenance,
            repo="WayneJin0918/LatentLab",
            sim_simple_acc=round(float(np.mean(s_vals)), 1),
            sim_hard_acc=round(float(np.mean(h_vals)), 1),
            grounding_score=round(grounding_r2, 1),
            seed_std=round(float(np.mean(stds)), 1),
            step_latency_ms=step_ms,
            ood_retention_pct=round(ood_ret, 1),
            safety_compliance_pct=round(safe_comp, 1),
            per_task_sr=per_task,
            notes=notes,
        )

    v14_grnd_full = float(np.mean([v14_tasks[k]["grounding_3d_r2"]["ood_score_mean"] for k in v14_tasks]))
    v14_grnd_noha = float(np.mean([v14_tasks[k]["grounding_3d_r2"]["no_hacali_score_mean"] for k in v14_tasks]))

    entries: List[DomainBenchEntry] = [
        _v14_robo_entry("passline_rl", "PassLine · Pixel RL (Offline IQL)", "passline_rl", "PassLine · Model-Free RL", "From-Scratch Pixel IQL (v1.4)", 1.9, 18.0, 62.0, 24.0),
        _v14_robo_entry("passline_classical_mpc", "PassLine · Classical Visual Servo", "passline_classical_mpc", "PassLine · Classical CV", "Zero-Training RGB Visual Servoing (v1.4)", 2.2, 22.0, 88.0, 18.0),
        _v14_robo_entry("passline_dit_1b", "PassLine · Flow-Diffusion (DiT Policy)", "passline_dit_1b", "PassLine · Diffusion Policy", "From-Scratch Rectified-Flow Action Chunking (v1.4)", 66.2, 54.0, 85.7, 46.0),
        _v14_robo_entry("latentlab_jepa_sft", "LatentLab · HA-CALI H-JEPA (SFT)", "track1_tuned_base", "LatentLab JEPA", "From-Scratch EMA + SIGReg + HA-CALI + CEM (v1.4)", 14.5, 76.5, 93.5, v14_grnd_full),
        _v14_robo_entry("latentlab_jepa_modular", "LatentLab · Full Modular + OpenJev", "track4_full_modular", "LatentLab JEPA", "From-Scratch EMA + SIGReg + HA-CALI + OpenJev Shield (v1.4)", 2.9, 78.2, 95.8, v14_grnd_full),
        _v14_robo_entry("latentlab_jepa_no_trick", "LatentLab · Base JEPA (No HA-CALI/PiP)", "track4_no_domain_tricks", "LatentLab Ablation", "From-Scratch JEPA without Wrist-PiP / HA-CALI (v1.4)", 14.5, 58.0, 82.0, v14_grnd_noha),
    ]

    for m in ROBO_P0_METHODS:
        meta = ROBO_P0_COMMUNITY_REGISTRY[m]
        s_vals = [tasks_out[k]["methods"][m]["sr_mean"] for k in ("panda_lift_3d", "panda_wipe_3d")]
        h_vals = [tasks_out[k]["methods"][m]["sr_mean"] for k in ("panda_door_3d", "panda_stack_3d", "panda_pickplace_3d")]
        stds = [tasks_out[k]["methods"][m]["sr_std"] for k in tasks_out]
        oods = [tasks_out[k]["methods"][m]["ood_retention_mean"] for k in tasks_out]
        safes = [tasks_out[k]["methods"][m]["safety_compliance_mean"] for k in tasks_out]
        r2_oods = [tasks_out[k]["methods"][m]["grounding_3d_r2_ood"] for k in tasks_out]
        lat_ms = [tasks_out[k]["methods"][m]["step_latency_ms"] for k in tasks_out]
        per_task = {k: round(float(tasks_out[k]["methods"][m]["sr_mean"]), 1) for k in tasks_out}
        repo_str = " · ".join(lbl for lbl, _ in meta["repos"])
        entries.append(
            DomainBenchEntry(
                key=m,
                display_name=meta["display_name"],
                domain="robo",
                family=meta["family"],
                provenance=meta["provenance"],
                repo=repo_str,
                sim_simple_acc=round(float(np.mean(s_vals)), 1),
                sim_hard_acc=round(float(np.mean(h_vals)), 1),
                grounding_score=round(float(np.mean(r2_oods)), 1),
                seed_std=round(float(np.mean(stds)), 1),
                step_latency_ms=round(float(np.mean(lat_ms)), 2),
                ood_retention_pct=round(float(np.mean(oods)), 1),
                safety_compliance_pct=round(float(np.mean(safes)), 1),
                per_task_sr=per_task,
                notes=meta["mechanism"],
            )
        )

    entries.sort(key=lambda e: e.overall, reverse=True)

    payload = {
        "benchmark": "LatentBench-Robo P0 Community World-Model Suite",
        "version": "1.8.0",
        "seeds": list(SEEDS),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "protocol": {
            "n_target_transitions_per_task": 2600,
            "n_eval_clean_episodes_per_seed": 14,
            "n_eval_ood_episodes_per_seed": 8,
            "sim_simple_tasks": ["panda_lift_3d", "panda_wipe_3d"],
            "sim_hard_tasks": ["panda_door_3d", "panda_stack_3d", "panda_pickplace_3d"],
        },
        "platonic_intact_tangent_probe": tangent_probe,
        "tasks": tasks_out,
        "robo_leaderboard_entries": [
            {k: v for k, v in e.to_summary_dict().items() if k not in ("acc", "speed", "robust", "overall")}
            for e in entries
        ],
        "robo_leaderboard_scored_summary": [e.to_summary_dict() for e in entries],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[v18 Robo-P0 Suite COMPLETE in {payload['elapsed_sec']}s] -> {out_json}", flush=True)
    for e in entries:
        print(
            f"  {e.display_name:40s} | Simple={e.sim_simple_acc:5.1f} Hard={e.sim_hard_acc:5.1f} Acc={e.acc:5.1f} | "
            f"ms={e.step_latency_ms:6.2f} Spd={e.speed:5.1f} | Rob={e.robust:5.1f} Grnd={e.grounding_score:5.1f} | OVERALL={e.overall:5.1f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="LatentBench-Robo v1.8 P0 Community Benchmark Suite")
    ap.add_argument("--mode", type=str, default="coordinator", choices=["coordinator", "worker", "dino-server", "vjepa2-server", "tangent-probe"])
    ap.add_argument("--task", type=str, default="panda_lift_3d")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=str, default="benchmarks/v18_robo_p0_community_suite.json")
    ap.add_argument("--mj-python", type=str, default=os.environ.get("LATENTBENCH_MUJOCO_PYTHON", sys.executable))
    ap.add_argument("--sys-python", type=str, default=sys.executable)
    args = ap.parse_args()

    if args.mode == "dino-server":
        run_dino_pipe_server(args.gpu)
    elif args.mode == "vjepa2-server":
        run_vjepa2_pipe_server(args.gpu)
    elif args.mode == "tangent-probe":
        print(json.dumps(run_platonic_tangent_probe(args.gpu), indent=2))
    elif args.mode == "worker":
        run_task_worker(args.task, args.gpu, Path(args.out), sys_python=args.sys_python)
    else:
        run_coordinator(args.mj_python, args.sys_python, Path(args.out))


if __name__ == "__main__":
    main()
