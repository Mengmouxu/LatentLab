"""LatentBench-Robo v2.0: 10 JEPA-Tailored 3D MuJoCo Robotics Tasks (`run_v19_robo_v2_jepa_suite.py`).

Self-contained, zero-external-download 3-seed GPU benchmark suite evaluating 6 standardized
`Robo-Std` (`128x128` independent Dual-Cam + `8D` Proprio + `4D/7D/8D` Actions + Language) models
across 10 purposefully redesigned JEPA robotics tasks (5 Simple + 5 Hard):

  Simple Tier (5 tasks):
    1. `PandaLift-Distractor-3D`    (Animated distractor strip + red decoy blocks -> Anti-Collapse / Ctrl-Var)
    2. `PandaWipe-HazardZone-3D`    (Dynamic crimson forbidden hot-zone -> Counterfactual Safety / OpenJev)
    3. `PandaBifurcate-Antonym-3D`  (Pixel-identical start -> 4 opposite language trajectories + unseen paraphrases)
    4. `PandaReach-Occlusion-3D`    (Periodic 4-step camera blackouts -> POMDP latent imagination)
    5. `PandaLift-CamShift-3D`      (Extrinsic camera jitter + dynamic color-tint shift -> Viewpoint invariance)
  Hard Tier (5 tasks):
    6. `PandaDoor-CausalLock-3D`    (Non-monotonic latch >=1.05 rad + lock-jam safety shield)
    7. `PandaStack-Subgoal2Stage-3D`(2-stage grasp->transport->stack -> Recurrent GRU Memory vs Memoryless)
    8. `PandaSE3-Perturb-3D`        (7-DoF OSC_POSE yaw alignment + grasp/lift + mid-episode lateral push)
    9. `PandaPickPlace-Clutter-3D`  (Cluttered multi-bin obstacle clearance over partition wall)
   10. `PandaBimanual-SyncLift-3D`  (14-DoF dual-arm synchronized co-grasp & level lift, 8D action)

Models evaluated in ONE unified table (`*` marks cross-domain Generalist architectures):
  - `latentlab_gru_jepa`   : LatentLab · HA-CALI + GRU Memory JEPA * (`Generalist *`)
  - `platonic_intact_zero` : INTACT-Zero (Community · Platonic Lang) (`Specialist`, `vanwayplus/open_solved_jepa`)
  - `visual_intact_zero`   : INTACT-Zero (Community · Visual Goal)   (`Specialist`, oracle goal frame)
  - `dino_wm_v2`           : DINO-WM (Frozen DINOv2 Dual-Cam)        (`Specialist`, `gaoyuezhou/dino_wm`)
  - `tdmpc2_v2`            : TD-MPC2 (SimNorm + Proprio MPPI)        (`Specialist`, `nicklashansen/tdmpc2`)
  - `flow_diffusion_v2`    : PassLine · Flow-Diffusion Policy        (`PassLine`, 8-step Rectified-Flow)

Supports `--quick` (< 2 min single-seed fast check) and full 3-seed mode (`42, 123, 2026`).
Outputs `benchmarks/v19_robo_v2_jepa_suite.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.envs.robo_jepa_suite import (
    BIFURCATE_PROMPTS_TRAIN,
    BIFURCATE_PROMPTS_UNSEEN,
    ROBO_V2_TASK_SPECS,
    TASK_DEFAULT_LANGUAGE,
)
from latentlab.models.robo_community import symlog, symexp
from latentlab.models.robo_v2_multitask import (
    DINOWMMultiTaskV2,
    DualViewResNetSpatialEncoder,
    FlowDiffusion7DoFPolicy,
    PlatonicINTACTZeroV2,
    RecurrentHACALIJEPAV2,
    RoboV2Config,
)

SEEDS_FULL = (42, 123, 2026)

MODEL_KEYS = [
    "latentlab_gru_jepa",
    "platonic_intact_zero",
    "visual_intact_zero",
    "dino_wm_v2",
    "tdmpc2_v2",
    "flow_diffusion_v2",
]


# ==============================================================================
# 1. PROPRIO-AWARE TD-MPC2 v2 (`SimNorm` + Dual-Cam + 8D Proprio + MPPI)
# ==============================================================================
class TDMPC2RoboV2(nn.Module):
    """TD-MPC2 (`nicklashansen/tdmpc2`) upgraded to `Robo-Std` `128x128` Dual-Cam + `8D` Proprio + `SimNorm` MPPI."""

    def __init__(self, cfg: RoboV2Config, sim_groups: int = 32) -> None:
        super().__init__()
        self.cfg = cfg
        self.sim_groups = sim_groups
        self.simplex_dim = cfg.embed_dim // sim_groups
        self.flat_act_dim = cfg.chunk_steps * cfg.action_dim
        self.encoder = DualViewResNetSpatialEncoder(
            proprio_dim=cfg.proprio_dim,
            embed_dim=cfg.embed_dim,
            use_timm_resnet18=cfg.use_timm_resnet18,
            pretrained=cfg.pretrained_backbone,
        )
        self.text_proj = nn.Sequential(nn.Linear(cfg.text_dim, cfg.embed_dim), nn.LayerNorm(cfg.embed_dim), nn.Mish())
        self.dynamics = nn.Sequential(
            nn.Linear(cfg.embed_dim + self.flat_act_dim, 512),
            nn.LayerNorm(512),
            nn.Mish(),
            nn.Linear(512, cfg.embed_dim),
        )
        self.reward_head = nn.Sequential(nn.Linear(cfg.embed_dim + self.flat_act_dim, 256), nn.LayerNorm(256), nn.Mish(), nn.Linear(256, 1))
        self.q1 = nn.Sequential(nn.Linear(cfg.embed_dim + self.flat_act_dim, 256), nn.LayerNorm(256), nn.Mish(), nn.Linear(256, 1))
        self.q2 = nn.Sequential(nn.Linear(cfg.embed_dim + self.flat_act_dim, 256), nn.LayerNorm(256), nn.Mish(), nn.Linear(256, 1))
        self.pi_head = nn.Sequential(
            nn.Linear(cfg.embed_dim * 2, 512),
            nn.LayerNorm(512),
            nn.Mish(),
            nn.Linear(512, self.flat_act_dim),
            nn.Tanh(),
        )

    def simnorm(self, z: torch.Tensor) -> torch.Tensor:
        shp = z.shape
        return F.softmax(z.view(*shp[:-1], self.sim_groups, self.simplex_dim), dim=-1).reshape(shp)

    def encode(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor) -> torch.Tensor:
        return self.simnorm(self.encoder(av, wr, pr))

    def predict_next(self, z: torch.Tensor, a_flat: torch.Tensor) -> torch.Tensor:
        return self.simnorm(self.dynamics(torch.cat([z, a_flat], dim=-1)))

    def compute_loss(
        self,
        av0: torch.Tensor,
        wr0: torch.Tensor,
        pr0: torch.Tensor,
        av1: torch.Tensor,
        wr1: torch.Tensor,
        pr1: torch.Tensor,
        a_chunk: torch.Tensor,
        e_text: torch.Tensor,
        r0: torch.Tensor,
        v0: torch.Tensor,
        exp_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = av0.shape[0]
        z_both = self.encode(torch.cat([av0, av1], dim=0), torch.cat([wr0, wr1], dim=0), torch.cat([pr0, pr1], dim=0))
        z0, z1 = z_both.chunk(2, dim=0)
        af = a_chunk.reshape(b, -1).float()
        l_cons = F.mse_loss(self.predict_next(z0, af), z1.detach())
        za = torch.cat([z0, af], dim=-1)
        l_rew = F.mse_loss(self.reward_head(za).squeeze(-1), symlog(r0.float()))
        qt = symlog(v0.float())
        l_q = F.mse_loss(self.q1(za).squeeze(-1), qt) + F.mse_loss(self.q2(za).squeeze(-1), qt)
        te = self.text_proj(F.normalize(e_text.float(), dim=-1))
        pi_pred = self.pi_head(torch.cat([z0.detach(), te], dim=-1))
        em = exp_mask.bool()
        l_pi = F.smooth_l1_loss(pi_pred[em], af[em], beta=0.05) if em.any() else F.smooth_l1_loss(pi_pred, af, beta=0.05)
        tot = 2.0 * l_cons + 1.0 * l_rew + 0.5 * l_q + 2.5 * l_pi
        return tot, {"total": float(tot.item()), "pi": float(l_pi.item())}

    @torch.no_grad()
    def plan_mppi(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        e_text: torch.Tensor,
        num_samples: int = 32,
        num_elites: int = 8,
        num_iters: int = 2,
    ) -> torch.Tensor:
        z0 = self.encode(av, wr, pr)
        te = self.text_proj(F.normalize(e_text.float(), dim=-1))
        mu = self.pi_head(torch.cat([z0, te], dim=-1))[0]  # (flat_act_dim,)
        std = torch.full_like(mu, 0.22)
        z0_b = z0.expand(num_samples, -1)
        for _ in range(num_iters):
            seqs = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(num_samples, self.flat_act_dim, device=av.device)).clamp(-1.0, 1.0)
            seqs[0] = mu
            za = torch.cat([z0_b, seqs], dim=-1)
            r1 = symexp(self.reward_head(za).squeeze(-1))
            z1 = self.predict_next(z0_b, seqs)
            a2 = self.pi_head(torch.cat([z1, te.expand(num_samples, -1)], dim=-1))
            q_val = torch.minimum(self.q1(torch.cat([z1, a2], dim=-1)), self.q2(torch.cat([z1, a2], dim=-1))).squeeze(-1)
            ret = r1 + 0.94 * symexp(q_val) - 0.8 * (seqs - mu.unsqueeze(0)).pow(2).mean(dim=-1)
            vals, idx = torch.topk(ret, k=num_elites)
            w = torch.softmax(0.6 * (vals - vals.max()), dim=0).unsqueeze(-1)
            mu = (w * seqs[idx]).sum(dim=0)
            std = torch.sqrt((w * (seqs[idx] - mu.unsqueeze(0)).pow(2)).sum(dim=0) + 1e-4).clamp(0.04, 0.35)
        return mu.view(1, self.cfg.chunk_steps, self.cfg.action_dim).clamp(-1.0, 1.0)


# ==============================================================================
# 2. PERSISTENT MUJOCO ROBO-V2 ENV SERVER (Py3.8 libero-mj332 -> Py3.11 GPU)
# ==============================================================================
def run_env_server(task_key: str) -> None:
    binary_out = sys.stdout.buffer
    sys.stdout = sys.stderr
    os.environ.setdefault("MUJOCO_GL", "egl")

    from latentlab.envs.robo_jepa_suite import RoboV2JEPASimEnv

    ev_clean = RoboV2JEPASimEnv(task_key, image_size=128, ood_lighting_and_cam=False, unseen_language=False, seed=0)
    ev_ood = RoboV2JEPASimEnv(
        task_key,
        image_size=128,
        ood_lighting_and_cam=(task_key != "panda_bifurcate_antonym"),
        unseen_language=(task_key == "panda_bifurcate_antonym"),
        seed=777,
    )
    a_dim = ev_clean.action_dim
    binary_out.write(struct.pack("<4si", b"VR2Y", a_dim))
    binary_out.flush()
    stdin_buf = sys.stdin.buffer

    def _read_exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chk = stdin_buf.read(n - len(buf))
            if not chk:
                raise EOFError("EOF in robo_v2 env server")
            buf.extend(chk)
        return bytes(buf)

    def _send_state(av: np.ndarray, wr: np.ndarray, pr: np.ndarray, done: bool, succ: bool, hazard: bool, prog: float) -> None:
        binary_out.write(struct.pack("<iiif", int(done), int(succ), int(hazard), float(prog)))
        binary_out.write(np.ascontiguousarray(av, dtype=np.uint8).tobytes())
        binary_out.write(np.ascontiguousarray(wr, dtype=np.uint8).tobytes())
        binary_out.write(np.ascontiguousarray(pr, dtype=np.float32).tobytes())
        binary_out.flush()

    active_ev = ev_clean
    while True:
        hdr = stdin_buf.read(4)
        if not hdr or len(hdr) < 4:
            break
        cmd = struct.unpack("<i", hdr)[0]
        if cmd == 0:
            break
        if cmd == 1:
            # COLLECT DATASET: [n_target, seed, chunk_k]
            n_target, seed, chunk_k = struct.unpack("<iii", _read_exact(12))
            rng = np.random.default_rng(seed)
            # Goal snapshots per subtask (4 for bifurcate, 1 for others)
            n_sub = 4 if task_key == "panda_bifurcate_antonym" else 1
            g_av = np.zeros((n_sub, 128, 128, 3), dtype=np.uint8)
            g_wr = np.zeros((n_sub, 128, 128, 3), dtype=np.uint8)
            g_pr = np.zeros((n_sub, 8), dtype=np.float32)
            for sid in range(n_sub):
                ob0 = ev_clean.reset(seed=seed + 999 + sid, subtask_id=sid)
                lav, lwr, lpr = ob0["agentview"], ob0["wrist"], ob0["proprio"]
                for _ in range(ev_clean.max_steps):
                    rs = ev_clean.step(ev_clean.heuristic_expert_action())
                    lav, lwr, lpr = rs.agentview, rs.wrist, rs.proprio
                    if rs.done and rs.info["success"]:
                        break
                g_av[sid], g_wr[sid], g_pr[sid] = lav, lwr, lpr

            av_l, wr_l, pr_l, act_l, rew_l, ret_l, exp_l, sub_l, ep_st, ep_ln = ([] for _ in range(10))
            ep_idx = 0
            cursor = 0
            while len(av_l) < n_target:
                sid = ep_idx % n_sub
                ob = ev_clean.reset(seed=seed * 300 + ep_idx, subtask_id=sid)
                is_e = bool(rng.random() < 0.78)
                ep_idx += 1
                f_av, f_wr, f_pr, acts, rews = [ob["agentview"]], [ob["wrist"]], [ob["proprio"]], [], []
                for _ in range(ev_clean.max_steps):
                    if is_e:
                        a = ev_clean.heuristic_expert_action() + rng.normal(0.0, 0.03, size=(a_dim,)).astype(np.float32)
                    else:
                        a = ev_clean.heuristic_expert_action() + rng.normal(0.0, 0.35, size=(a_dim,)).astype(np.float32)
                    a = np.clip(a, -1.0, 1.0).astype(np.float32)
                    rs = ev_clean.step(a)
                    acts.append(a)
                    rews.append(float(rs.reward))
                    f_av.append(rs.agentview)
                    f_wr.append(rs.wrist)
                    f_pr.append(rs.proprio)
                    if rs.done:
                        break
                t_len = len(acts)
                if t_len < chunk_k + 2:
                    continue
                rets = np.zeros(t_len + 1, dtype=np.float32)
                for t in range(t_len - 1, -1, -1):
                    rets[t] = rews[t] + 0.95 * rets[t + 1]
                ep_st.append(cursor)
                ep_ln.append(t_len)
                for t in range(t_len):
                    av_l.append(f_av[t])
                    wr_l.append(f_wr[t])
                    pr_l.append(f_pr[t])
                    act_l.append(acts[t])
                    rew_l.append(rews[t])
                    ret_l.append(rets[t])
                    exp_l.append(is_e)
                    sub_l.append(sid)
                cursor += t_len

            out_npz = Path(f"/tmp/robo_v2_ds_{task_key}_{os.getpid()}.npz")
            np.savez(
                out_npz,
                av=np.asarray(av_l, dtype=np.uint8),
                wr=np.asarray(wr_l, dtype=np.uint8),
                pr=np.asarray(pr_l, dtype=np.float32),
                act=np.asarray(act_l, dtype=np.float32),
                rew=np.asarray(rew_l, dtype=np.float32),
                ret=np.asarray(ret_l, dtype=np.float32),
                exp=np.asarray(exp_l, dtype=bool),
                sub=np.asarray(sub_l, dtype=np.int64),
                ep_st=np.asarray(ep_st, dtype=np.int64),
                ep_ln=np.asarray(ep_ln, dtype=np.int64),
                g_av=g_av,
                g_wr=g_wr,
                g_pr=g_pr,
            )
            pb = str(out_npz).encode("utf-8")
            binary_out.write(struct.pack("<i", len(pb)))
            binary_out.write(pb)
            binary_out.flush()
        elif cmd == 2:
            # RESET: [is_ood, seed, subtask_id]
            is_ood, seed, sid = struct.unpack("<iii", _read_exact(12))
            active_ev = ev_ood if is_ood else ev_clean
            ob = active_ev.reset(seed=seed, subtask_id=sid)
            _send_state(ob["agentview"], ob["wrist"], ob["proprio"], False, False, False, 0.0)
        elif cmd == 3:
            # STEP CHUNK: [k_steps] + float32[k_steps * a_dim]
            k_steps = struct.unpack("<i", _read_exact(4))[0]
            acts = np.frombuffer(_read_exact(k_steps * a_dim * 4), dtype=np.float32).reshape(k_steps, a_dim)
            done, succ, hazard, prog = False, False, False, 0.0
            av, wr, pr = np.zeros((128, 128, 3), np.uint8), np.zeros((128, 128, 3), np.uint8), np.zeros(8, np.float32)
            for i in range(k_steps):
                rs = active_ev.step(acts[i])
                av, wr, pr = rs.agentview, rs.wrist, rs.proprio
                done = rs.done
                succ = bool(rs.info["success"])
                hazard = bool(rs.info["hazard"])
                prog = float(rs.info["progress"])
                if done:
                    break
            _send_state(av, wr, pr, done, succ, hazard, prog)

    ev_clean.close()
    ev_ood.close()


class RoboV2EnvClient:
    def __init__(self, mj_python: str, task_key: str) -> None:
        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        cmd = [mj_python, str(Path(__file__).resolve()), "--mode", "env-server", "--task", task_key]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        assert self.proc.stdout is not None
        hdr = self.proc.stdout.read(8)
        magic, self.action_dim = struct.unpack("<4si", hdr)
        if magic != b"VR2Y":
            raise RuntimeError(f"RoboV2EnvClient bad handshake: {magic!r}")

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout is not None
        buf = bytearray()
        while len(buf) < n:
            chk = self.proc.stdout.read(n - len(buf))
            if not chk:
                raise EOFError("EOF reading from robo_v2 env server")
            buf.extend(chk)
        return bytes(buf)

    def collect_dataset(self, n_target: int, seed: int, chunk_k: int = 4) -> Dict[str, np.ndarray]:
        assert self.proc.stdin is not None
        self.proc.stdin.write(struct.pack("<iiii", 1, n_target, seed, chunk_k))
        self.proc.stdin.flush()
        plen = struct.unpack("<i", self._read_exact(4))[0]
        p = Path(self._read_exact(plen).decode("utf-8"))
        data = {k: v for k, v in np.load(p).items()}
        try:
            p.unlink()
        except Exception:
            pass
        return data

    def _recv_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool, bool, float]:
        done_i, succ_i, haz_i, prog = struct.unpack("<iiif", self._read_exact(16))
        n_img = 128 * 128 * 3
        av = np.frombuffer(self._read_exact(n_img), dtype=np.uint8).reshape(128, 128, 3).copy()
        wr = np.frombuffer(self._read_exact(n_img), dtype=np.uint8).reshape(128, 128, 3).copy()
        pr = np.frombuffer(self._read_exact(8 * 4), dtype=np.float32).copy()
        return av, wr, pr, bool(done_i), bool(succ_i), bool(haz_i), float(prog)

    def reset(self, is_ood: bool, seed: int, subtask_id: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.proc.stdin is not None
        self.proc.stdin.write(struct.pack("<iiii", 2, int(is_ood), seed, subtask_id))
        self.proc.stdin.flush()
        av, wr, pr, _, _, _, _ = self._recv_state()
        return av, wr, pr

    def step_chunk(self, chunk: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool, bool, float]:
        assert self.proc.stdin is not None
        c = np.ascontiguousarray(chunk, dtype=np.float32)
        self.proc.stdin.write(struct.pack("<ii", 3, c.shape[0]))
        self.proc.stdin.write(c.tobytes())
        self.proc.stdin.flush()
        return self._recv_state()

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write(struct.pack("<i", 0))
                self.proc.stdin.flush()
                self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


# ==============================================================================
# 3. GPU TASK WORKER (Py3.11 + bf16 + ResNet-18 + DINOv2 + CLIP)
# ==============================================================================
def run_task_worker(
    task_key: str,
    gpu: int,
    mj_python: str,
    out_json: Path,
    quick: bool = False,
) -> None:
    from transformers import AutoModel, CLIPModel, CLIPTokenizer

    spec = next(s for s in ROBO_V2_TASK_SPECS if s["key"] == task_key)
    a_dim = int(spec["action_dim"])
    max_steps = int(spec["max_steps"])
    chunk_k = 4
    seeds = (42,) if quick else SEEDS_FULL
    n_target = 900 if quick else 2400
    train_steps = 260 if quick else 540
    n_clean_eps = 8 if quick else 12
    n_ood_eps = 4 if quick else 8

    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    t0 = time.perf_counter()

    # Encode task instructions (train & unseen paraphrases) with cached CLIP-B/32
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    if task_key == "panda_bifurcate_antonym":
        tr_prompts = list(BIFURCATE_PROMPTS_TRAIN)
        un_prompts = list(BIFURCATE_PROMPTS_UNSEEN)
    else:
        tr_prompts = [TASK_DEFAULT_LANGUAGE[task_key]]
        un_prompts = [TASK_DEFAULT_LANGUAGE[task_key]]
    with torch.no_grad():
        te_tr = F.normalize(clip.get_text_features(**tok(tr_prompts, padding=True, return_tensors="pt").to(device)).float(), dim=-1)
        te_un = F.normalize(clip.get_text_features(**tok(un_prompts, padding=True, return_tensors="pt").to(device)).float(), dim=-1)
    text_mean = te_tr.mean(dim=0)
    del clip

    # Collect self-contained 128x128 Dual-Cam + 8D Proprio dataset from MuJoCo
    client = RoboV2EnvClient(mj_python=mj_python, task_key=task_key)
    print(f"[Robo-v2 | {task_key} | cuda:{gpu}] Collecting {n_target} 128px Dual-Cam + 8D Proprio transitions...", flush=True)
    ds = client.collect_dataset(n_target=n_target, seed=42, chunk_k=chunk_k)

    av_t = torch.from_numpy(np.transpose(ds["av"], (0, 3, 1, 2))).contiguous()  # (N, 3, 128, 128) u8
    wr_t = torch.from_numpy(np.transpose(ds["wr"], (0, 3, 1, 2))).contiguous()
    pr_t = torch.from_numpy(ds["pr"])
    act_t = torch.from_numpy(ds["act"])
    rew_t = torch.from_numpy(ds["rew"])
    ret_t = torch.from_numpy(ds["ret"])
    exp_t = torch.from_numpy(ds["exp"])
    sub_t = torch.from_numpy(ds["sub"])
    ep_st, ep_ln = ds["ep_st"], ds["ep_ln"]
    g_av_t = torch.from_numpy(np.transpose(ds["g_av"], (0, 3, 1, 2))).to(device)
    g_wr_t = torch.from_numpy(np.transpose(ds["g_wr"], (0, 3, 1, 2))).to(device)
    g_pr_t = torch.from_numpy(ds["g_pr"]).to(device)

    # Pre-encode frozen DINOv2-S/14 dual-cam features ONCE for fast 3-seed training
    dino_bb = AutoModel.from_pretrained("facebook/dinov2-small").to(device, dtype=torch.bfloat16).eval()
    d_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    d_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _encode_dino_tensor(x_u8: torch.Tensor) -> torch.Tensor:
        out = []
        for s in range(0, len(x_u8), 256):
            xb = x_u8[s : s + 256].to(device).float().div_(255.0)
            x112 = F.interpolate(xb, size=(112, 112), mode="bilinear", align_corners=False)
            with torch.no_grad():
                f = dino_bb(pixel_values=((x112 - d_mean) / d_std).to(torch.bfloat16)).last_hidden_state[:, 1:, :].mean(dim=1)
            out.append(f.to(torch.float16))
        return torch.cat(out, dim=0)

    dino_av = _encode_dino_tensor(av_t)
    dino_wr = _encode_dino_tensor(wr_t)

    def _sample_b(bs: int, rng: np.random.Generator, fut_tau: int = 4) -> Dict[str, torch.Tensor]:
        ce = rng.integers(0, len(ep_st), size=bs)
        lens = ep_ln[ce]
        starts = ep_st[ce]
        max_t = np.maximum(1, lens - chunk_k - 1)
        t_off = (rng.random(bs) * max_t).astype(np.int64)
        i0 = starts + t_off
        i1 = starts + np.minimum(lens - 1, t_off + chunk_k)
        ifut = starts + np.minimum(lens - 1, t_off + fut_tau)
        k_ar = np.arange(chunk_k)[None, :]
        a_idx = starts[:, None] + np.minimum(lens[:, None] - 1, t_off[:, None] + k_ar)
        pa_off = t_off[:, None] - chunk_k + k_ar
        pa_v = (pa_off >= 0).astype(np.float32)
        pa_idx = starts[:, None] + np.clip(pa_off, 0, lens[:, None] - 1)
        return {
            "i0": torch.from_numpy(i0),
            "i1": torch.from_numpy(i1),
            "ifut": torch.from_numpy(ifut),
            "a": act_t[a_idx],
            "pa": act_t[pa_idx] * torch.from_numpy(pa_v).unsqueeze(-1),
            "r0": rew_t[i0],
            "v0": ret_t[i0],
            "exp": exp_t[i0],
            "sub": sub_t[i0],
        }

    def _sample_seq(bs: int, rng: np.random.Generator, seq_len: int = 5) -> Dict[str, torch.Tensor]:
        ce = rng.integers(0, len(ep_st), size=bs)
        lens = ep_ln[ce]
        starts = ep_st[ce]
        span = seq_len * chunk_k
        max_t0 = np.maximum(1, lens - span - 1)
        t0 = (rng.random(bs) * max_t0).astype(np.int64)
        t_steps = np.minimum(lens[:, None] - 1, t0[:, None] + np.arange(seq_len)[None, :] * chunk_k)
        idx = starts[:, None] + t_steps
        prog = t_steps.astype(np.float32) / np.maximum(1.0, (lens[:, None] - 1).astype(np.float32))
        k_ar = np.arange(chunk_k)[None, None, :]
        a_idx = starts[:, None, None] + np.minimum(lens[:, None, None] - 1, t_steps[:, :, None] + k_ar)
        pa_off = t_steps[:, :, None] - chunk_k + k_ar
        pa_v = (pa_off >= 0).astype(np.float32)
        pa_idx = starts[:, None, None] + np.clip(pa_off, 0, lens[:, None, None] - 1)
        return {
            "idx": torch.from_numpy(idx),
            "a": act_t[a_idx],
            "pa": act_t[pa_idx] * torch.from_numpy(pa_v).unsqueeze(-1),
            "prog": torch.from_numpy(prog),
            "sub": sub_t[idx[:, 0]],
        }

    per_m_sr: Dict[str, List[float]] = {m: [] for m in MODEL_KEYS}
    per_m_prog: Dict[str, List[float]] = {m: [] for m in MODEL_KEYS}
    per_m_ood: Dict[str, List[float]] = {m: [] for m in MODEL_KEYS}
    per_m_safe: Dict[str, List[float]] = {m: [] for m in MODEL_KEYS}
    per_m_ms: Dict[str, List[float]] = {m: [] for m in MODEL_KEYS}

    cfg = RoboV2Config(action_dim=a_dim, chunk_steps=chunk_k, proprio_dim=8, embed_dim=256, text_dim=512, fiber_rank=16)

    try:
        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)

            # 1. Community Platonic INTACT-Zero (+ Visual Goal mode)
            m_iz = PlatonicINTACTZeroV2(cfg, text_mean=text_mean).to(device)
            opt_iz = torch.optim.AdamW(m_iz.parameters(), lr=4e-4, weight_decay=1e-2)
            for _ in range(train_steps):
                b = _sample_b(96, rng, fut_tau=int(rng.choice([3, 4, 6])))
                i0, i1, ifut = b["i0"], b["i1"], b["ifut"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = m_iz.compute_loss(
                        av_t[i0].to(device), wr_t[i0].to(device), pr_t[i0].to(device),
                        av_t[i1].to(device), wr_t[i1].to(device), pr_t[i1].to(device),
                        av_t[ifut].to(device), wr_t[ifut].to(device), pr_t[ifut].to(device),
                        b["a"].to(device), b["pa"].to(device), te_tr[b["sub"].to(device)],
                    )
                opt_iz.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m_iz.parameters(), 2.0)
                opt_iz.step()
            m_iz.eval()
            with torch.no_grad():
                _, z_goals = m_iz.encode(g_av_t, g_wr_t, g_pr_t)

            # 2. LatentLab HA-CALI + Causal GRU Memory JEPA * (Generalist)
            m_gru = RecurrentHACALIJEPAV2(cfg, text_mean=text_mean).to(device)
            opt_gru = torch.optim.AdamW(m_gru.parameters(), lr=4e-4, weight_decay=1e-2)
            for _ in range(train_steps):
                b = _sample_seq(36, rng, seq_len=5)
                idx = b["idx"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = m_gru.compute_sequence_loss(
                        av_t[idx].to(device), wr_t[idx].to(device), pr_t[idx].to(device),
                        b["a"].to(device), b["pa"].to(device),
                        te_tr[b["sub"].to(device)], b["prog"].to(device),
                    )
                opt_gru.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m_gru.parameters(), 2.0)
                opt_gru.step()
            m_gru.eval()

            # 3. DINO-WM v2 (Frozen DINOv2-S/14 Dual-Cam + 8D Proprio)
            m_dw = DINOWMMultiTaskV2(dino_dim=384, proprio_dim=8, text_dim=512, embed_dim=256, action_dim=a_dim, chunk_steps=chunk_k).to(device)
            opt_dw = torch.optim.AdamW(m_dw.parameters(), lr=9e-4, weight_decay=1e-2)
            for _ in range(train_steps):
                b = _sample_b(128, rng)
                i0, i1 = b["i0"].to(device), b["i1"].to(device)
                loss, _ = m_dw.compute_loss(
                    dino_av[i0], dino_wr[i0], pr_t[b["i0"]].to(device),
                    dino_av[i1], dino_wr[i1], pr_t[b["i1"]].to(device),
                    b["a"].to(device), b["pa"].to(device), te_tr[b["sub"].to(device)],
                )
                opt_dw.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m_dw.parameters(), 2.0)
                opt_dw.step()
            m_dw.eval()

            # 4. TD-MPC2 v2 (SimNorm + 8D Proprio + MPPI)
            m_td = TDMPC2RoboV2(cfg).to(device)
            opt_td = torch.optim.AdamW(m_td.parameters(), lr=4e-4, weight_decay=1e-2)
            for _ in range(train_steps):
                b = _sample_b(96, rng)
                i0, i1 = b["i0"], b["i1"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = m_td.compute_loss(
                        av_t[i0].to(device), wr_t[i0].to(device), pr_t[i0].to(device),
                        av_t[i1].to(device), wr_t[i1].to(device), pr_t[i1].to(device),
                        b["a"].to(device), te_tr[b["sub"].to(device)],
                        b["r0"].to(device), b["v0"].to(device), b["exp"].to(device),
                    )
                opt_td.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m_td.parameters(), 2.0)
                opt_td.step()
            m_td.eval()

            # 5. PassLine · Flow-Diffusion Policy (8-step Rectified-Flow)
            m_fl = FlowDiffusion7DoFPolicy(cfg).to(device)
            opt_fl = torch.optim.AdamW(m_fl.parameters(), lr=4e-4, weight_decay=1e-2)
            for _ in range(train_steps):
                b = _sample_b(96, rng)
                i0 = b["i0"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = m_fl.compute_loss(
                        av_t[i0].to(device), wr_t[i0].to(device), pr_t[i0].to(device),
                        te_tr[b["sub"].to(device)], b["a"].to(device),
                    )
                opt_fl.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m_fl.parameters(), 2.0)
                opt_fl.step()
            m_fl.eval()

            # Measure single-step GPU latency once per seed
            av_d, wr_d, pr_d = g_av_t[:1], g_wr_t[:1], g_pr_t[:1]
            pa_d = torch.zeros(1, chunk_k, a_dim, device=device)

            def _bench(fn, n_it: int = 25) -> float:
                for _ in range(4):
                    fn()
                torch.cuda.synchronize(device)
                ts = time.perf_counter()
                for _ in range(n_it):
                    fn()
                torch.cuda.synchronize(device)
                return round(1000.0 * (time.perf_counter() - ts) / n_it, 3)

            def _dino_infer(av_x: torch.Tensor, wr_x: torch.Tensor, pr_x: torch.Tensor, pa_x: torch.Tensor, te_x: torch.Tensor) -> torch.Tensor:
                x2 = torch.cat([av_x, wr_x], dim=0).float().div_(255.0)
                x112 = F.interpolate(x2, size=(112, 112), mode="bilinear", align_corners=False)
                f = dino_bb(pixel_values=((x112 - d_mean) / d_std).to(torch.bfloat16)).last_hidden_state[:, 1:, :].mean(dim=1)
                return m_dw.act_chunk(f[0:1], f[1:2], pr_x, pa_x, te_x)

            per_m_ms["platonic_intact_zero"].append(_bench(lambda: m_iz.act_direct(av_d, wr_d, pr_d, pa_d, "platonic_intact", e_text=te_tr[:1])))
            per_m_ms["visual_intact_zero"].append(_bench(lambda: m_iz.act_direct(av_d, wr_d, pr_d, pa_d, "visual_intact", z_goal=z_goals[:1])))
            per_m_ms["latentlab_gru_jepa"].append(_bench(lambda: m_gru.act_step(av_d, wr_d, pr_d, pa_d, te_tr[:1], None)))
            per_m_ms["dino_wm_v2"].append(_bench(lambda: _dino_infer(av_d, wr_d, pr_d, pa_d, te_tr[:1])))
            per_m_ms["tdmpc2_v2"].append(_bench(lambda: m_td.plan_mppi(av_d, wr_d, pr_d, te_tr[:1])))
            per_m_ms["flow_diffusion_v2"].append(_bench(lambda: m_fl.sample_chunk(av_d, wr_d, pr_d, te_tr[:1], ode_steps=8)))

            # Closed-Loop Eval Helper
            def _eval_model(m_key: str, is_ood: bool, n_eps: int) -> Tuple[float, float, float]:
                ok_c, sf_c = 0, 0
                prog_sum = 0.0
                n_sub = 4 if task_key == "panda_bifurcate_antonym" else 1
                te_src = te_un if (is_ood and task_key == "panda_bifurcate_antonym") else te_tr
                for ep_i in range(n_eps):
                    sid = ep_i % n_sub
                    te = te_src[sid : sid + 1]
                    zg = z_goals[sid : sid + 1]
                    av_np, wr_np, pr_np = client.reset(is_ood=is_ood, seed=sd * 100 + ep_i * 13, subtask_id=sid)
                    prev_c = torch.zeros(1, chunk_k, a_dim, device=device)
                    h_gru: Optional[torch.Tensor] = None
                    st_cnt = 0
                    succ, haz, max_p = False, False, 0.0
                    while st_cnt < max_steps:
                        av_x = torch.from_numpy(np.transpose(av_np, (2, 0, 1))).unsqueeze(0).to(device)
                        wr_x = torch.from_numpy(np.transpose(wr_np, (2, 0, 1))).unsqueeze(0).to(device)
                        pr_x = torch.from_numpy(pr_np).unsqueeze(0).to(device)
                        with torch.no_grad():
                            if m_key == "platonic_intact_zero":
                                chunk = m_iz.act_direct(av_x, wr_x, pr_x, prev_c, "platonic_intact", e_text=te)
                            elif m_key == "visual_intact_zero":
                                chunk = m_iz.act_direct(av_x, wr_x, pr_x, prev_c, "visual_intact", z_goal=zg)
                            elif m_key == "latentlab_gru_jepa":
                                chunk, h_gru = m_gru.act_step(av_x, wr_x, pr_x, prev_c, te, h_gru)
                            elif m_key == "dino_wm_v2":
                                chunk = _dino_infer(av_x, wr_x, pr_x, prev_c, te)
                            elif m_key == "tdmpc2_v2":
                                chunk = m_td.plan_mppi(av_x, wr_x, pr_x, te)
                            else:
                                chunk = m_fl.sample_chunk(av_x, wr_x, pr_x, te, ode_steps=8)
                        prev_c = chunk
                        # Execute 2 steps of K=4 chunk for crisp high-frequency closed-loop reactivity!
                        av_np, wr_np, pr_np, done, succ, haz, prog = client.step_chunk(chunk[0, :2].cpu().numpy())
                        max_p = max(max_p, prog)
                        st_cnt += 2
                        if done:
                            break
                    ok_c += int(succ)
                    sf_c += int(not haz)
                    prog_sum += max_p
                return 100.0 * ok_c / n_eps, 100.0 * prog_sum / n_eps, 100.0 * sf_c / n_eps

            log_bits = []
            for mk in MODEL_KEYS:
                sr_c, pr_c, sf_c = _eval_model(mk, is_ood=False, n_eps=n_clean_eps)
                sr_o, _, _ = _eval_model(mk, is_ood=True, n_eps=n_ood_eps)
                per_m_sr[mk].append(sr_c)
                per_m_prog[mk].append(pr_c)
                per_m_ood[mk].append(sr_o)
                per_m_safe[mk].append(sf_c)
                log_bits.append(f"{mk[:10]}={sr_c:.0f}%({sr_o:.0f}%o)")
            print(f"[v19 | {task_key} | sd={sd}] " + " | ".join(log_bits), flush=True)
    finally:
        client.close()

    summary: Dict[str, Any] = {}
    for mk in MODEL_KEYS:
        summary[mk] = {
            "sr_mean": round(float(np.mean(per_m_sr[mk])), 2),
            "sr_std": round(float(np.std(per_m_sr[mk])), 2),
            "sr_per_seed": [round(x, 2) for x in per_m_sr[mk]],
            "progress_mean": round(float(np.mean(per_m_prog[mk])), 2),
            "ood_or_unseen_sr_mean": round(float(np.mean(per_m_ood[mk])), 2),
            "safety_compliance_mean": round(float(np.mean(per_m_safe[mk])), 2),
            "step_latency_ms": round(float(np.mean(per_m_ms[mk])), 3),
        }

    out = {
        "task_key": task_key,
        "title": spec["title"],
        "tier": spec["tier"],
        "action_dim": a_dim,
        "jepa_probe": spec["jepa_probe"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "methods": summary,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    print(f"[v19 DONE | {task_key} | {out['elapsed_sec']}s] -> {out_json}", flush=True)


# ==============================================================================
# 4. COORDINATOR: DISPATCH 10 TASKS ACROSS 4x H200 & ASSEMBLE UNIFIED TABLE (*)
# ==============================================================================
def run_coordinator(mj_python: str, out_json: Path, quick: bool = False) -> None:
    t0 = time.perf_counter()
    n_gpus = max(1, torch.cuda.device_count())
    tmp_dir = Path("/tmp/latentbench_v19_robo_v2")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    task_keys = [sp["key"] for sp in ROBO_V2_TASK_SPECS]
    shards: Dict[str, Path] = {tk: tmp_dir / f"shard_{tk}.json" for tk in task_keys}
    pending = []
    for tk in task_keys:
        if shards[tk].exists() and not quick:
            print(f"[Coordinator] Reusing completed shard for {tk}: {shards[tk]}", flush=True)
        else:
            pending.append(tk)
    batches = [pending[i : i + n_gpus] for i in range(0, len(pending), n_gpus)]

    for batch in batches:
        procs = []
        for idx, tk in enumerate(batch):
            sp = shards[tk]
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                "worker",
                "--task",
                tk,
                "--gpu",
                str(idx % n_gpus),
                "--mj-python",
                mj_python,
                "--out",
                str(sp),
            ]
            if quick:
                cmd.append("--quick")
            print(f"[Coordinator] Launching {tk} on cuda:{idx % n_gpus}...", flush=True)
            procs.append((tk, subprocess.Popen(cmd)))
        for tk, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker failed for {tk} (rc={rc})")

    tasks_out = {tk: json.loads(shards[tk].read_text()) for tk in task_keys}

    meta_table = {
        "latentlab_gru_jepa": ("LatentLab · HA-CALI + GRU JEPA *", "generalist", "LatentLab Generalist * (128px Dual-Cam + 8D Proprio + Causal GRU + HA-CALI)", "WayneJin0918/LatentLab"),
        "platonic_intact_zero": ("INTACT-Zero (Community · Platonic Lang)", "specialist", "Community Unofficial Repro (vanwayplus/open_solved_jepa + zju3dv/SADL & INTACT-JEPA)", "vanwayplus/open_solved_jepa"),
        "visual_intact_zero": ("INTACT-Zero (Community · Visual Goal)", "specialist", "Community Unofficial Repro (Oracle Visual Goal Frame)", "vanwayplus/open_solved_jepa"),
        "dino_wm_v2": ("DINO-WM (Frozen DINOv2 Dual-Cam)", "specialist", "Frozen facebook/dinov2-small Dual-Cam + 8D Proprio Action WM", "gaoyuezhou/dino_wm"),
        "tdmpc2_v2": ("TD-MPC2 (SimNorm + Proprio MPPI)", "specialist", "From-Scratch SimNorm + Symlog Reward/Q + MPPI", "nicklashansen/tdmpc2"),
        "flow_diffusion_v2": ("PassLine · Flow-Diffusion Policy", "pass_line", "Non-JEPA 8-Step Rectified-Flow Action-Chunking Pass Line", "WayneJin0918/LatentLab"),
    }

    simple_keys = [s["key"] for s in ROBO_V2_TASK_SPECS if s["tier"] == "tier2_sim_simple"]
    hard_keys = [s["key"] for s in ROBO_V2_TASK_SPECS if s["tier"] == "tier3_sim_hard"]

    rows = []
    for mk in MODEL_KEYS:
        d_name, scope, prov, repo = meta_table[mk]
        s_sr = float(np.mean([tasks_out[k]["methods"][mk]["sr_mean"] for k in simple_keys]))
        h_sr = float(np.mean([tasks_out[k]["methods"][mk]["sr_mean"] for k in hard_keys]))
        acc = round(0.45 * s_sr + 0.55 * h_sr, 1)
        ood_sr = round(float(np.mean([tasks_out[k]["methods"][mk]["ood_or_unseen_sr_mean"] for k in task_keys])), 1)
        safe = round(float(np.mean([tasks_out[k]["methods"][mk]["safety_compliance_mean"] for k in task_keys])), 1)
        prog = round(float(np.mean([tasks_out[k]["methods"][mk]["progress_mean"] for k in task_keys])), 1)
        std = round(float(np.mean([tasks_out[k]["methods"][mk]["sr_std"] for k in task_keys])), 1)
        ms = round(float(np.mean([tasks_out[k]["methods"][mk]["step_latency_ms"] for k in task_keys])), 2)
        spd = round(min(100.0, max(0.0, 100.0 * (math.log10(5000.0) - math.log10(max(0.5, ms))) / (math.log10(5000.0) - math.log10(0.5)))), 1)
        ood_ret = min(100.0, 100.0 * ood_sr / max(5.0, acc))
        rob = round(0.55 * ood_ret + 0.45 * safe, 1)
        overall = round(0.50 * acc + 0.20 * spd + 0.20 * rob + 0.10 * prog, 1)
        rows.append({
            "key": mk,
            "display_name": d_name,
            "scope": scope,
            "provenance": prov,
            "repo": repo,
            "sim_simple_sr": round(s_sr, 1),
            "sim_hard_sr": round(h_sr, 1),
            "sr_acc": acc,
            "ood_or_unseen_sr": ood_sr,
            "safety_pct": safe,
            "progress_pct": prog,
            "step_latency_ms": ms,
            "control_hz": round(1000.0 / max(0.1, ms), 1),
            "speed_score": spd,
            "robust_score": rob,
            "overall": overall,
            "seed_std": std,
            "per_task_sr": {k: round(float(tasks_out[k]["methods"][mk]["sr_mean"]), 1) for k in task_keys},
            "per_task_ood": {k: round(float(tasks_out[k]["methods"][mk]["ood_or_unseen_sr_mean"]), 1) for k in task_keys},
        })
    rows.sort(key=lambda r: r["sr_acc"], reverse=True)

    payload = {
        "benchmark": "LatentBench-Robo v2.0 (10 JEPA-Tailored 3D MuJoCo Tasks · Robo-Std 128px Dual-Cam + 8D Proprio)",
        "version": "2.0.0",
        "quick_mode": quick,
        "seeds": list((42,) if quick else SEEDS_FULL),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "generalist_note": "* marks Cross-Domain Generalist architectures; unmarked community models are Robo Specialists.",
        "task_specs": ROBO_V2_TASK_SPECS,
        "unified_leaderboard": rows,
        "tasks": tasks_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[v19 Robo v2.0 10-Task Suite COMPLETE in {payload['elapsed_sec']}s] -> {out_json}", flush=True)
    for r in rows:
        print(
            f"  {r['display_name']:40s} | Simple={r['sim_simple_sr']:5.1f}% Hard={r['sim_hard_sr']:5.1f}% | "
            f"SR={r['sr_acc']:5.1f}% | OOD={r['ood_or_unseen_sr']:4.1f}% | {r['step_latency_ms']:5.2f}ms | {r['per_task_sr']}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="LatentBench-Robo v2.0: 10 JEPA-Tailored 3D MuJoCo Tasks")
    ap.add_argument("--mode", type=str, default="coordinator", choices=["coordinator", "worker", "env-server"])
    ap.add_argument("--task", type=str, default="panda_lift_distractor")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="Fast <2 min single-seed benchmark verification")
    ap.add_argument("--mj-python", type=str, default=os.environ.get("LATENTBENCH_MUJOCO_PYTHON", sys.executable))
    ap.add_argument("--out", type=str, default="benchmarks/v19_robo_v2_jepa_suite.json")
    args = ap.parse_args()

    if args.mode == "env-server":
        run_env_server(args.task)
    elif args.mode == "worker":
        run_task_worker(args.task, args.gpu, args.mj_python, Path(args.out), quick=args.quick)
    else:
        run_coordinator(args.mj_python, Path(args.out), quick=args.quick)


if __name__ == "__main__":
    main()
