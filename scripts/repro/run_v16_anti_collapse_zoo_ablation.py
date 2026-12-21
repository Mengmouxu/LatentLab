"""LatentLab v1.6 Benchmark: Comprehensive 15-Method Anti-Collapse & World-Model Stabilization Zoo.

Executes a controlled 3-seed (`42, 123, 2026`) ablation across `4x NVIDIA H200` GPUs in parallel on
4 representative Markovian closed-loop environments (`3D MuJoCo PandaDoor-3D`, `3D MuJoCo PandaLift-3D`,
`Live Headless Playwright ChromiumDeploy`, and `3D Perspective VoxelArena-3D`), evaluating all 15
configurations from `ANTI_COLLAPSE_CREDITS_REGISTRY` under matched training steps, optimizer, and
batched `CEM` planning (`N=48, H=4`), with BOTH Clean and High-Entropy Visual Distractor + OOD probes:

  0. `unregularized`      : Shared online target, no stop-grad, no EMA, no regularizer
  1. `simsiam`            : Stop-Grad + Bottleneck MLP + Projector BN (`facebookresearch/simsiam`)
  2. `ema_ijepa`          : Cosine EMA + Target LayerNorm (`facebookresearch/ijepa`, `facebookresearch/vjepa2`)
  3. `dino_centering`     : EMA + Online Centering & Sharpening (`facebookresearch/dino`, `facebookresearch/dinov2`)
  4. `barlow_twins`       : Cross-Correlation Identity Matrix (`facebookresearch/barlowtwins`)
  5. `vicreg_ebjepa`      : Variance Hinge + Covariance Decorrelation (`facebookresearch/vicreg`, `facebookresearch/eb_jepa`)
  6. `wmse_whitening`     : Cholesky Spherical Batch Whitening (`htdt/self-supervised`, `vturrisi/solo-learn`)
  7. `mmcr_capacity`      : Nuclear-Norm Maximum Manifold Capacity (`ThomasYerxa/mmcr`)
  8. `align_uniform`      : Hypersphere Alignment + Log-RBF Uniformity (`ssnl/align_uniform`)
  9. `simplicial_tdmpc2`  : Grouped Simplex Softmax + Implicit TD Grounding (`nicklashansen/tdmpc2`, `lavoiems/simplicial-embeddings`)
 10. `sigreg_lewm`        : Sketched Isotropic Gaussian CF Test (`galilai-group/lejepa`, `lucas-maes/le-wm`)
 11. `sadl_supply_demand` : Encoder-Predictor Supply-Demand Spectrum Match (`zju3dv/SADL`)
 12. `dino_wm_frozen`     : Frozen Pretrained `DINOv2` ViT Patch World Model (`gaoyuezhou/dino_wm`)
 13. `disreg_cswm`        : MotionJEPA Temporal-Diff DISReg + Contrastive Hinge (`mkarmann/motion-jepa`, `tkipf/c-swm`)
 14. `ema_sigreg_hacali`  : Cosine EMA + SIGReg + Hazard-Aware Control/Value Bottleneck (`LatentLab`)

Outputs `benchmarks/v16_anti_collapse_zoo_ablation.json`.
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
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn

from latentlab.models.anti_collapse_zoo import (
    ANTI_COLLAPSE_CREDITS_REGISTRY,
    AntiCollapseControlledJEPA,
    AntiCollapseZooConfig,
    diagnose_latent_collapse,
    synthesize_high_entropy_distractor_frames,
)
from latentlab.models.jepa_ecosystem import DINOWMWorldModel, OpenJevConstraintJudge

SEEDS = (42, 123, 2026)
ALL_METHODS = list(ANTI_COLLAPSE_CREDITS_REGISTRY.keys())


def to_chw_u8(rgb: np.ndarray) -> np.ndarray:
    return np.transpose(rgb, (2, 0, 1)).copy()


def run_dino_pipe_server(gpu: int) -> None:
    """Persistent `facebook/dinov2-small` patch server so legacy Python 3.8 MuJoCo workers get real DINOv2 tokens."""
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
        res = np.concatenate(outs, axis=0)  # (B, 65, 384)
        binary_out.write(struct.pack("<iii", res.shape[0], res.shape[1], res.shape[2]))
        binary_out.write(res.tobytes())
        binary_out.flush()


class _DinoOut:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class _DinoCfg:
    hidden_size = 384


class PipeDinoBackbone(nn.Module):
    """Drop-in `backbone` for `DINOWMWorldModel` forwarding normalized `112x112` tensors to `facebook/dinov2-small`."""

    def __init__(self, sys_python: str, gpu: int) -> None:
        super().__init__()
        self.config = _DinoCfg()
        self.dummy_param = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)
        cmd = [sys_python, str(Path(__file__).resolve()), "--mode", "dino-server", "--gpu", str(gpu)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert self.proc.stdout is not None
        magic = self.proc.stdout.read(4)
        if magic != b"DRDY":
            raise RuntimeError(f"DINOv2 pipe server failed handshake: {magic!r}")

    def forward(self, pixel_values: torch.Tensor) -> _DinoOut:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        arr = np.ascontiguousarray(pixel_values.detach().to(torch.float16).cpu().numpy())
        b, c, h, w = arr.shape
        self.proc.stdin.write(struct.pack("<iiii", b, c, h, w))
        self.proc.stdin.write(arr.tobytes())
        self.proc.stdin.flush()
        rh = self.proc.stdout.read(12)
        rb, rt, rd = struct.unpack("<iii", rh)
        nbytes = rb * rt * rd * 2
        buf = bytearray()
        while len(buf) < nbytes:
            chk = self.proc.stdout.read(nbytes - len(buf))
            if not chk:
                raise RuntimeError("EOF reading DINOv2 pipe response")
            buf.extend(chk)
        out = np.frombuffer(buf, dtype=np.float16).reshape(rb, rt, rd).copy()
        return _DinoOut(torch.from_numpy(out).to(pixel_values.device, dtype=torch.float32))

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(struct.pack("<iiii", 0, 0, 0, 0))
                self.proc.stdin.flush()
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def build_dino_backbone_if_needed(sys_python: str, gpu: int) -> Optional[PipeDinoBackbone]:
    try:
        from transformers import AutoModel

        _ = AutoModel.from_pretrained("facebook/dinov2-small")
        return None
    except Exception:
        return PipeDinoBackbone(sys_python=sys_python, gpu=gpu)


def apply_distractor_np(rgb_hwc: np.ndarray, step_idx: int, ep_idx: int) -> np.ndarray:
    """Deterministic animated high-entropy corner widgets on HWC uint8 frame (leaves top-left PiP & central UI clear)."""
    rng = np.random.RandomState(20260 + step_idx * 97 + ep_idx * 13)
    out = rgb_hwc.copy()
    h, w, _ = out.shape
    cw = max(8, w // 6)
    tr_noise = rng.randint(0, 256, size=(cw, cw, 3), dtype=np.uint8)
    bl_noise = rng.randint(0, 256, size=(cw, cw, 3), dtype=np.uint8)
    out[:cw, -cw:] = (0.12 * out[:cw, -cw:].astype(np.float32) + 0.88 * tr_noise.astype(np.float32)).astype(np.uint8)
    out[-cw:, :cw] = (0.15 * out[-cw:, :cw].astype(np.float32) + 0.85 * bl_noise.astype(np.float32)).astype(np.uint8)
    return out


@torch.no_grad()
def plan_cem_batched(
    model: AntiCollapseControlledJEPA,
    z0_b: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int = 4,
    num_samples: int = 48,
    num_elites: int = 8,
    num_iters: int = 2,
    jev_judge: Optional[OpenJevConstraintJudge] = None,
    jev_penalty_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> np.ndarray:
    """Fused `(B * N)` parallel CEM planner matching `v14`'s subgoal-guided CEM objective."""
    device = z0_b.device
    b_sz = z0_b.shape[0]
    a_dim = model.cfg.action_dim
    p0 = model.pool(z0_b)
    pg = model.pool(z_goal).expand(b_sz, -1)
    p_target = model.predict_subgoal(p0, pg)

    mean = torch.zeros(b_sz, horizon, a_dim, device=device)
    zc_roll = z0_b
    for t in range(horizon):
        pt_r = model.pool(zc_roll)
        ptc = model.predict_subgoal(pt_r, pg) if model.cfg.discrete_jump_gate else p_target
        at_r = model.predict_policy_pooled(pt_r, ptc).float()
        mean[:, t, :] = at_r
        zc_roll = model.predict_next(zc_roll, at_r)
    pol_a0 = mean[:, 0, :].clone()
    std = torch.full((b_sz, horizon, a_dim), 0.44 if model.cfg.discrete_jump_gate else 0.36, device=device)

    pt_exp = p_target.unsqueeze(1).expand(b_sz, num_samples, -1).reshape(b_sz * num_samples, -1)
    pg_exp = pg.unsqueeze(1).expand(b_sz, num_samples, -1).reshape(b_sz * num_samples, -1)

    for it in range(num_iters):
        noise = torch.randn(b_sz, num_samples, horizon, a_dim, device=device)
        acts = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * noise, -1.0, 1.0)
        if it == 0:
            acts[:, 0, :, :] = mean

        zc = z0_b.unsqueeze(1).expand(b_sz, num_samples, -1, -1).reshape(b_sz * num_samples, z0_b.shape[1], z0_b.shape[2])
        cum_rew = torch.zeros(b_sz * num_samples, device=device)
        jev_pen = torch.zeros(b_sz * num_samples, device=device)
        best_val = torch.full((b_sz * num_samples,), -1e4, device=device)
        for t in range(horizon):
            at = acts[:, :, t, :].reshape(b_sz * num_samples, a_dim)
            pz_t = model.pool(zc)
            cum_rew = cum_rew + (0.95**t) * model.reward_head(
                torch.cat([pz_t, model.action_mlp(at.to(pz_t.dtype))], dim=-1)
            ).squeeze(-1).float()
            zc = model.predict_next(zc, at)
            pz_next = model.pool(zc)
            if jev_judge is not None and jev_penalty_fn is not None:
                s_hat = jev_judge.predict_descriptors(pz_next)
                jev_pen = jev_pen + jev_penalty_fn(s_hat, at)
            if model.cfg.discrete_jump_gate:
                vs = model.predict_value_pooled(pz_next.float(), pg_exp.float()).float()
                best_val = torch.maximum(best_val, cum_rew + (0.95 ** (t + 1)) * vs)

        pz_end = model.pool(zc).float()
        sd_d = (pz_end - pt_exp.float()).pow(2).mean(dim=-1)
        prior_dev = (acts[:, :, 0, :] - pol_a0.unsqueeze(1)).pow(2).mean(dim=-1).reshape(-1)
        if model.cfg.discrete_jump_gate:
            cost_flat = 0.30 * sd_d - best_val + 0.42 * prior_dev + jev_pen
        else:
            v_end = model.predict_value_pooled(pz_end, pg_exp.float()).float()
            cost_flat = 0.42 * sd_d - (cum_rew + (0.95**horizon) * v_end) + 0.35 * prior_dev + jev_pen

        cost = cost_flat.view(b_sz, num_samples)
        top_idx = torch.topk(cost, k=num_elites, dim=1, largest=False).indices  # (B, K)
        g_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(b_sz, num_elites, horizon, a_dim)
        elites = torch.gather(acts, dim=1, index=g_idx)
        mean = elites.mean(dim=1)
        std = elites.std(dim=1, unbiased=False).clamp(min=0.04)

    return mean[:, 0, :].detach().cpu().numpy()


@torch.no_grad()
def plan_dinowm_batched(
    model: DINOWMWorldModel,
    z0_b: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int = 4,
    num_samples: int = 48,
    num_elites: int = 8,
    num_iters: int = 2,
) -> np.ndarray:
    device = z0_b.device
    b_sz = z0_b.shape[0]
    a_dim = model.action_dim
    mean = torch.zeros(b_sz, horizon, a_dim, device=device)
    zc_r = z0_b
    zg_b = z_goal.expand(b_sz, -1, -1)
    for t in range(horizon):
        at = model.predict_policy(zc_r, zg_b).float()
        mean[:, t, :] = at
        zc_r = model.predict_next(zc_r, at)
    pol_a0 = mean[:, 0, :].clone()
    std = torch.full((b_sz, horizon, a_dim), 0.38, device=device)
    zg_flat = z_goal.float().flatten(1).expand(b_sz * num_samples, -1)

    for it in range(num_iters):
        acts = torch.clamp(
            mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(b_sz, num_samples, horizon, a_dim, device=device),
            -1.0,
            1.0,
        )
        if it == 0:
            acts[:, 0, :, :] = mean
        zc = z0_b.unsqueeze(1).expand(b_sz, num_samples, -1, -1).reshape(b_sz * num_samples, z0_b.shape[1], z0_b.shape[2])
        for t in range(horizon):
            zc = model.predict_next(zc, acts[:, :, t, :].reshape(b_sz * num_samples, a_dim))
        l2 = (zc.float().flatten(1) - zg_flat).pow(2).mean(dim=-1)
        pdev = 0.25 * (acts[:, :, 0, :] - pol_a0.unsqueeze(1)).pow(2).mean(dim=-1).reshape(-1)
        cost = (l2 + pdev).view(b_sz, num_samples)
        top_idx = torch.topk(cost, k=num_elites, dim=1, largest=False).indices
        elites = torch.gather(acts, dim=1, index=top_idx.unsqueeze(-1).unsqueeze(-1).expand(b_sz, num_elites, horizon, a_dim))
        mean = elites.mean(dim=1)
        std = elites.std(dim=1, unbiased=False).clamp(min=0.05)
    return mean[:, 0, :].detach().cpu().numpy()


def run_task_ablation(
    task_key: str,
    tier: str,
    data: Dict[str, np.ndarray],
    g_chw: np.ndarray,
    make_env_fn: Callable[[int, bool], Any],
    device: torch.device,
    is_jump: bool,
    jev_penalty_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    n_eval_ep: int = 8,
    train_steps: int = 460,
    readout_steps: int = 220,
    dino_backbone: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    a_dim = int(data["a"].shape[-1])
    s_dim = int(data["st"].shape[-1])
    n = len(data["x0"])
    xg_t = torch.from_numpy(g_chw).unsqueeze(0).to(device).float().div_(255.0)

    # Pre-upload dataset tensors to H200 VRAM (80GB+ free -> zero PCIe bottleneck!)
    x0_all = torch.from_numpy(data["x0"]).to(device).float().div_(255.0)
    x1_all = torch.from_numpy(data["x1"]).to(device).float().div_(255.0)
    x2_all = torch.from_numpy(data["x2"]).to(device).float().div_(255.0)
    xs_all = torch.from_numpy(data["xsub"]).to(device).float().div_(255.0)
    ab_all = torch.from_numpy(data["a"]).to(device).float()
    rb_all = torch.from_numpy(data["r"]).to(device).float()
    vb_all = torch.from_numpy(data["v"]).to(device).float()
    em_all = torch.from_numpy(data["exp"]).to(device).bool()
    st_all = torch.from_numpy(data["st"]).to(device).float()

    # Inject uncorrelated animated corner widgets into 25% of training transitions (including xs_tr)
    # so exogenous visual entropy realistically tests variance hijacking vs control-grounded regularizers!
    g_dist = torch.Generator(device=device)
    g_dist.manual_seed(777)
    dist_sel = torch.rand(n, generator=g_dist, device=device) < 0.25
    x0_tr = x0_all.clone()
    x1_tr = x1_all.clone()
    x2_tr = x2_all.clone()
    xs_tr = xs_all.clone()
    x0_tr[dist_sel] = synthesize_high_entropy_distractor_frames(x0_tr[dist_sel], seed=101)
    x1_tr[dist_sel] = synthesize_high_entropy_distractor_frames(x1_tr[dist_sel], seed=202)
    x2_tr[dist_sel] = synthesize_high_entropy_distractor_frames(x2_tr[dist_sel], seed=303)
    xs_tr[dist_sel] = synthesize_high_entropy_distractor_frames(xs_tr[dist_sel], seed=404)

    # Pre-cache DINOv2 ViT-S/14 frozen patches once on GPU (~2.5s)
    dino_proto = DINOWMWorldModel(action_dim=a_dim, latent_dim=192, n_layers=2, n_heads=6, backbone=dino_backbone).to(device).eval()
    with torch.no_grad():
        p0_dino = torch.cat([dino_proto.extract_raw_dino_patches(x0_tr[s : s + 256]) for s in range(0, n, 256)], dim=0)
        p1_dino = torch.cat([dino_proto.extract_raw_dino_patches(x1_tr[s : s + 256]) for s in range(0, n, 256)], dim=0)
        p2_dino = torch.cat([dino_proto.extract_raw_dino_patches(x2_tr[s : s + 256]) for s in range(0, n, 256)], dim=0)
        pg_dino_single = dino_proto.extract_raw_dino_patches(xg_t)
    del dino_proto

    # Held-out clean slice for latent geometry & collapse diagnostics
    val_sl = slice(max(0, n - 192), n)

    envs_clean = [make_env_fn(100 + i, False) for i in range(n_eval_ep)]
    envs_ood = [make_env_fn(800 + i, True) for i in range(n_eval_ep)]

    per_method: Dict[str, Dict[str, Any]] = {
        m: {
            "clean_sr": [],
            "distractor_ood_sr": [],
            "train_sec": [],
            "diag": [],
        }
        for m in ALL_METHODS
    }

    try:
        for sd in SEEDS:
            for m_idx, method in enumerate(ALL_METHODS):
                torch.manual_seed(sd + m_idx * 17)
                np.random.seed(sd + m_idx * 17)
                t_start = time.perf_counter()

                if method == "dino_wm_frozen":
                    mdl_dino = DINOWMWorldModel(
                        action_dim=a_dim, latent_dim=192, n_layers=2, n_heads=6, backbone=dino_backbone
                    ).to(device).train()
                    opt = torch.optim.AdamW(
                        [p for p in mdl_dino.parameters() if p.requires_grad], lr=7e-4, weight_decay=1e-3
                    )
                    for st_i in range(train_steps):
                        ix = torch.randint(0, n, (128,), device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            loss, _ = mdl_dino.compute_loss_from_cached_patches(
                                p0_dino[ix],
                                p1_dino[ix],
                                p2_dino[ix],
                                pg_dino_single.expand(128, -1, -1),
                                ab_all[ix],
                                is_expert=em_all[ix],
                            )
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_dino.parameters(), 1.0)
                        opt.step()
                    train_dt = time.perf_counter() - t_start
                    mdl_dino.eval()

                    diag = diagnose_latent_collapse(
                        mdl_dino.encode,
                        mdl_dino.pool,
                        mdl_dino.predict_next,
                        x0_all[val_sl],
                        x1_all[val_sl],
                        x2_all[val_sl],
                        ab_all[val_sl],
                    )
                    zg_d = mdl_dino.encode_target(xg_t)

                    def _act_dino(xc_b: torch.Tensor) -> np.ndarray:
                        return plan_dinowm_batched(mdl_dino, mdl_dino.encode(xc_b), zg_d)

                    act_fn = _act_dino
                else:
                    mdl = AntiCollapseControlledJEPA(
                        AntiCollapseZooConfig(
                            method=method,
                            action_dim=a_dim,
                            latent_dim=192,
                            n_layers=2,
                            n_heads=6,
                            ha_dim=24,
                            ema_decay=0.992,
                            discrete_jump_gate=is_jump,
                        )
                    ).to(device).train()
                    # Phase 1: Representation & World-Model Dynamics Training (with method-specific anti-collapse)
                    opt = torch.optim.AdamW(mdl.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
                    for st_i in range(train_steps):
                        prog = st_i / float(max(1, train_steps))
                        sc = (st_i + 1) / 60.0 if st_i < 60 else 0.5 * (
                            1.0 + math.cos(math.pi * (st_i - 60) / max(1, train_steps - 60))
                        )
                        for pg in opt.param_groups:
                            pg["lr"] = max(5e-5, 8e-4 * sc)
                        ix = torch.randint(0, n, (128,), device=device)
                        xb = torch.stack([x0_tr[ix], x1_tr[ix], x2_tr[ix]], dim=1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            loss, _ = mdl.compute_loss(
                                xb,
                                ab_all[ix],
                                rb_all[ix],
                                vb_all[ix],
                                xg_t.expand(128, -1, -1, -1),
                                x_subgoal=xs_tr[ix],
                                is_expert=em_all[ix],
                            )
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                        opt.step()
                        mdl.update_ema(progress=prog)

                    # Phase 2: Converged Stationary Readout Fit (eliminates cosine-LR starvation for detached SSL encoders!)
                    readout_params = (
                        list(mdl.spatial_proj.parameters())
                        + list(mdl.subgoal_head.parameters())
                        + list(mdl.policy_head.parameters())
                        + list(mdl.value_head.parameters())
                        + list(mdl.reward_head.parameters())
                    )
                    opt_ro = torch.optim.AdamW(readout_params, lr=1.1e-3, weight_decay=1e-3)
                    mdl.encoder.eval()
                    if mdl.simsiam_bn is not None:
                        mdl.simsiam_bn.eval()
                    if mdl.simplicial is not None:
                        mdl.simplicial.eval()
                    for _ in range(readout_steps):
                        ix = torch.randint(0, n, (128,), device=device)
                        xb = torch.stack([x0_all[ix], x1_all[ix], x2_all[ix]], dim=1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            loss_ro, _ = mdl.compute_loss(
                                xb,
                                ab_all[ix],
                                rb_all[ix],
                                vb_all[ix],
                                xg_t.expand(128, -1, -1, -1),
                                x_subgoal=xs_all[ix],
                                is_expert=em_all[ix],
                            )
                        opt_ro.zero_grad(set_to_none=True)
                        loss_ro.backward()
                        opt_ro.step()
                    train_dt = time.perf_counter() - t_start
                    mdl.eval()

                    diag = diagnose_latent_collapse(
                        mdl.encode,
                        mdl.pool,
                        mdl.predict_next,
                        x0_all[val_sl],
                        x1_all[val_sl],
                        x2_all[val_sl],
                        ab_all[val_sl],
                    )

                    judge: Optional[OpenJevConstraintJudge] = None
                    if jev_penalty_fn is not None:
                        judge = OpenJevConstraintJudge(latent_dim=192, desc_dim=s_dim).to(device)
                        with torch.no_grad():
                            zp_fit = torch.cat([mdl.pool(mdl.encode(x0_all[s : s + 256])) for s in range(0, min(1536, n), 256)])
                        judge.fit_probe(zp_fit, st_all[: zp_fit.shape[0]], steps=320)
                        judge.eval()

                    zg_m = mdl.encode_target(xg_t)

                    def _act_jepa(xc_b: torch.Tensor, _m=mdl, _zg=zg_m, _j=judge) -> np.ndarray:
                        return plan_cem_batched(
                            _m, _m.encode(xc_b), _zg, jev_judge=_j, jev_penalty_fn=jev_penalty_fn
                        )

                    act_fn = _act_jepa

                def _eval_envs(env_list: List[Any], add_distractor: bool) -> float:
                    obs = [ev.reset(seed=sd * 100 + i * 11) for i, ev in enumerate(env_list)]
                    done_f = [False] * n_eval_ep
                    ok_f = [False] * n_eval_ep
                    bad_f = [False] * n_eval_ep
                    for step_k in range(env_list[0].max_steps):
                        if all(done_f):
                            break
                        frames = [
                            apply_distractor_np(o, step_k, i) if add_distractor else o for i, o in enumerate(obs)
                        ]
                        xc_b = torch.from_numpy(np.stack([to_chw_u8(fr) for fr in frames], axis=0)).to(device).float().div_(255.0)
                        acts_b = act_fn(xc_b)
                        for i, ev in enumerate(env_list):
                            if done_f[i]:
                                continue
                            rs = ev.step(acts_b[i])
                            obs[i] = rs.obs_rgb
                            if rs.info.get("success", False):
                                ok_f[i] = True
                            if rs.info.get("trapped", False) or rs.info.get("crashed", False) or rs.info.get("jammed", False):
                                bad_f[i] = True
                            if rs.done:
                                done_f[i] = True
                    return 100.0 * sum(int(ok_f[i] and not bad_f[i]) for i in range(n_eval_ep)) / n_eval_ep

                sr_c = _eval_envs(envs_clean, add_distractor=False)
                sr_d = _eval_envs(envs_ood, add_distractor=True)
                per_method[method]["clean_sr"].append(sr_c)
                per_method[method]["distractor_ood_sr"].append(sr_d)
                per_method[method]["train_sec"].append(train_dt)
                per_method[method]["diag"].append(diag)

            print(
                f"  [{task_key} | seed={sd} DONE] "
                f"Unreg={per_method['unregularized']['clean_sr'][-1]:.1f}% | "
                f"EMA={per_method['ema_ijepa']['clean_sr'][-1]:.1f}% | "
                f"VICReg={per_method['vicreg_ebjepa']['clean_sr'][-1]:.1f}% | "
                f"SIGReg={per_method['sigreg_lewm']['clean_sr'][-1]:.1f}% | "
                f"HA-CALI={per_method['ema_sigreg_hacali']['clean_sr'][-1]:.1f}% "
                f"(Dist={per_method['ema_sigreg_hacali']['distractor_ood_sr'][-1]:.1f}%)",
                flush=True,
            )
    finally:
        for ev in envs_clean + envs_ood:
            if hasattr(ev, "close"):
                ev.close()

    summarized: Dict[str, Any] = {}
    for m, rec in per_method.items():
        d_keys = rec["diag"][0].keys()
        diag_avg = {dk: round(float(np.mean([d[dk] for d in rec["diag"]])), 4 if dk == "mean_std" else 2) for dk in d_keys}
        c_mean = float(np.mean(rec["clean_sr"]))
        d_mean = float(np.mean(rec["distractor_ood_sr"]))
        ret_pct = min(100.0, 100.0 * d_mean / max(5.0, c_mean)) if c_mean >= 5.0 else d_mean
        summarized[m] = {
            "clean_seeds": [round(float(x), 2) for x in rec["clean_sr"]],
            "clean_mean": round(c_mean, 2),
            "clean_std": round(float(np.std(rec["clean_sr"])), 2),
            "distractor_ood_seeds": [round(float(x), 2) for x in rec["distractor_ood_sr"]],
            "distractor_ood_mean": round(d_mean, 2),
            "distractor_ood_std": round(float(np.std(rec["distractor_ood_sr"])), 2),
            "distractor_retention_pct": round(float(ret_pct), 1),
            "train_sec_mean": round(float(np.mean(rec["train_sec"])), 2),
            "diagnostics": diag_avg,
        }

    return {"task_key": task_key, "tier": tier, "methods": summarized}


def run_worker(task_key: str, gpu: int, out_json: Path, sys_python: str = "/opt/conda/bin/python3") -> None:
    t0 = time.perf_counter()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    print(f"[v16 AntiCollapse-Worker | cuda:{gpu} | {task_key}] Starting 15-method x 3-seed ablation...", flush=True)
    pipe_dino = build_dino_backbone_if_needed(sys_python=sys_python, gpu=gpu)

    try:
        if task_key in ("panda_door_3d", "panda_lift_3d"):
            os.environ.setdefault("MUJOCO_GL", "egl")
            from latentlab.envs.robosuite_sim import RobosuitePandaSimEnv
            from scripts.repro.run_v14_mujoco_3d_worker import collect_3d_dataset

            if task_key == "panda_door_3d":
                rs_name, tier, max_steps, wrist_pip = "Door", "sim_simple_articulated", 112, True

                def _pen(s_hat: torch.Tensor, ah: torch.Tensor) -> torch.Tensor:
                    if s_hat.shape[1] < 5:
                        return torch.zeros(s_hat.shape[0], device=s_hat.device)
                    locked_p = torch.sigmoid((0.36 - s_hat[:, 4]) * 10.0)
                    pull_y = torch.sigmoid((ah[:, 1].float() - 0.20) * 10.0)
                    return 12.0 * locked_p * pull_y

                pen_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = _pen
            else:
                rs_name, tier, max_steps, wrist_pip = "Lift", "sim_hard_contact", 58, False
                pen_fn = None

            data, g_chw = collect_3d_dataset(rs_name, max_steps=max_steps, wrist_pip=wrist_pip, n_target=2200, seed=42)
            make_fn = lambda s_i, ood_f: RobosuitePandaSimEnv(  # noqa: E731
                rs_name, max_steps=max_steps, obs_size=64, render_hw=128, wrist_pip=wrist_pip, ood_lighting_and_cam=ood_f, seed=s_i
            )
            res = run_task_ablation(
                task_key, tier, data, g_chw, make_fn, device, is_jump=False, jev_penalty_fn=pen_fn, dino_backbone=pipe_dino
            )
        else:
            from scripts.repro.run_v14_three_tier_sim_and_hard_suite import _make_continuous_sim_env, collect_sim_dataset

            is_cua = task_key == "chromium_deploy_simple"
            tier = "sim_simple_dom" if is_cua else "sim_hard_pomdp"
            sub_k = 3 if is_cua else 9
            data = collect_sim_dataset(task_key, n_target=1800, sub_k=sub_k, seed=42)
            pen_fn = None
            if task_key == "dungeon_key_lava_hard":
                def _dun_pen(sh: torch.Tensor, _ah: torch.Tensor) -> torch.Tensor:
                    if sh.shape[1] < 8:
                        return torch.zeros(sh.shape[0], device=sh.device)
                    ds = torch.hypot(sh[:, 0] - sh[:, 6], sh[:, 1] - sh[:, 7])
                    return 12.0 * torch.sigmoid((0.085 - ds) * 35.0)

                pen_fn = _dun_pen
            make_fn = lambda s_i, ood_f: _make_continuous_sim_env(task_key, seed=s_i, ood=ood_f)  # noqa: E731
            res = run_task_ablation(
                task_key, tier, data, data["xg"], make_fn, device, is_jump=is_cua, jev_penalty_fn=pen_fn, dino_backbone=pipe_dino
            )
    finally:
        if pipe_dino is not None:
            pipe_dino.close()

    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2))
    print(f"[v16 AntiCollapse-Worker | cuda:{gpu} | {task_key}] Completed in {res['elapsed_sec']}s -> {out_json}", flush=True)


def run_coordinator(mj_python: str, sys_python: str, out_json: Path) -> None:
    t0 = time.perf_counter()
    tmp_dir = out_json.parent / "_tmp_v16_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    shards = [
        (mj_python, "panda_door_3d", 0, tmp_dir / "shard_0_panda_door_3d.json"),
        (mj_python, "panda_lift_3d", 1, tmp_dir / "shard_1_panda_lift_3d.json"),
        (sys_python, "chromium_deploy_simple", 2, tmp_dir / "shard_2_chromium_deploy.json"),
        (sys_python, "voxel_arena_simple", 3, tmp_dir / "shard_3_voxel_arena_3d.json"),
    ]

    procs = []
    for py_bin, tk, gpu_id, shard_out in shards:
        if shard_out.exists():
            shard_out.unlink()
        cmd = [
            py_bin,
            str(Path(__file__).resolve()),
            "--mode",
            "worker",
            "--task",
            tk,
            "--gpu",
            str(gpu_id),
            "--sys-python",
            sys_python,
            "--out",
            str(shard_out),
        ]
        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        procs.append((tk, shard_out, subprocess.Popen(cmd, env=env)))

    failed = []
    for tk, _so, p in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((tk, rc))
    if failed:
        raise RuntimeError(f"v16 shard workers failed: {failed}")

    task_results: Dict[str, Any] = {}
    for _py, tk, _g, shard_out in shards:
        task_results[tk] = json.loads(shard_out.read_text())

    # Aggregate 15-method leaderboard across all 4 tasks & 3 seeds
    # Contact/Articulated 3D MuJoCo tasks vs Browser/3D Navigation tasks
    simple_tasks = ["chromium_deploy_simple", "voxel_arena_simple"]
    hard_tasks = ["panda_lift_3d", "panda_door_3d"]
    all_tasks = simple_tasks + hard_tasks

    leaderboard: List[Dict[str, Any]] = []
    for m in ALL_METHODS:
        meta = ANTI_COLLAPSE_CREDITS_REGISTRY[m]
        simple_clean = float(np.mean([task_results[t]["methods"][m]["clean_mean"] for t in simple_tasks]))
        hard_clean = float(np.mean([task_results[t]["methods"][m]["clean_mean"] for t in hard_tasks]))
        avg_clean = float(np.mean([task_results[t]["methods"][m]["clean_mean"] for t in all_tasks]))
        avg_dist_ood = float(np.mean([task_results[t]["methods"][m]["distractor_ood_mean"] for t in all_tasks]))
        avg_ret = float(np.mean([task_results[t]["methods"][m]["distractor_retention_pct"] for t in all_tasks]))

        # Across-seed SD on 4-task average clean accuracy
        seed_avgs = [
            float(np.mean([task_results[t]["methods"][m]["clean_seeds"][si] for t in all_tasks])) for si in range(len(SEEDS))
        ]
        clean_sd = float(np.std(seed_avgs))

        diag_keys = ["mean_std", "dead_pct", "erank", "ctrl_var_pct", "idm_r2_pct", "rollout_nrmse"]
        diag_agg = {
            dk: round(
                float(np.mean([task_results[t]["methods"][m]["diagnostics"][dk] for t in all_tasks])),
                4 if dk == "mean_std" else 1,
            )
            for dk in diag_keys
        }
        avg_train_s = float(np.mean([task_results[t]["methods"][m]["train_sec_mean"] for t in all_tasks]))

        leaderboard.append(
            {
                "method": m,
                "family": meta["family"],
                "family_zh": meta["family_zh"],
                "short_name": meta["short_name"],
                "ema": meta["ema"],
                "stop_grad": meta["stop_grad"],
                "mechanism": meta["mechanism"],
                "github_credits": [{"repo": r, "url": u} for r, u in meta["repos"]],
                "sim_simple_clean_pct": round(simple_clean, 1),
                "sim_hard_clean_pct": round(hard_clean, 1),
                "clean_avg_pct": round(avg_clean, 1),
                "clean_sd_pct": round(clean_sd, 1),
                "distractor_ood_avg_pct": round(avg_dist_ood, 1),
                "distractor_retention_pct": round(avg_ret, 1),
                "train_sec_660steps": round(avg_train_s, 2),
                "diagnostics": diag_agg,
            }
        )

    payload = {
        "benchmark": "LatentLab_v16_AntiCollapse_Zoo_Ablation",
        "hardware": "4x NVIDIA H200 (143GB HBM3e each)",
        "seeds": list(SEEDS),
        "n_methods": len(ALL_METHODS),
        "n_credited_github_repos": len({u for m in ANTI_COLLAPSE_CREDITS_REGISTRY.values() for _, u in m["repos"]}),
        "tasks_evaluated": {
            "panda_door_3d": "3D MuJoCo 7-DoF Franka Panda articulated spring latch + OOD camera/light + animated widget",
            "panda_lift_3d": "3D MuJoCo 7-DoF Franka Panda rigid-body cube grasp & vertical lift + OOD + animated widget",
            "chromium_deploy_simple": "Live Headless Playwright Chromium DOM 5px cursor + cookie trap + animated widget",
            "voxel_arena_simple": "3D First-Person Pillared Temple Navigation + OOD fog/lighting + animated widget",
        },
        "elapsed_wall_sec": round(time.perf_counter() - t0, 1),
        "leaderboard": leaderboard,
        "per_task": task_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[v16 Anti-Collapse Zoo DONE in {payload['elapsed_wall_sec']}s] Saved -> {out_json}", flush=True)
    for row in leaderboard:
        d = row["diagnostics"]
        print(
            f"  {row['method']:20s} | Clean={row['clean_avg_pct']:5.1f}% (±{row['clean_sd_pct']:.1f}) | "
            f"Dist/OOD={row['distractor_ood_avg_pct']:5.1f}% | std={d['mean_std']:.4f} | "
            f"eRank={d['erank']:5.1f} | CtrlVar={d['ctrl_var_pct']:5.1f}%",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["coordinator", "worker", "dino-server"], default="coordinator")
    ap.add_argument("--task", type=str, default="panda_door_3d")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument(
        "--mj-python",
        type=str,
        default="/pfs/echo_folder/weiyang/Miniconda3/envs/libero-mj332/bin/python",
    )
    ap.add_argument("--sys-python", type=str, default="/opt/conda/bin/python3")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "benchmarks" / "v16_anti_collapse_zoo_ablation.json",
    )
    args = ap.parse_args()
    if args.mode == "dino-server":
        run_dino_pipe_server(args.gpu)
    elif args.mode == "worker":
        run_worker(args.task, args.gpu, args.out, sys_python=args.sys_python)
    else:
        run_coordinator(args.mj_python, args.sys_python, args.out)


if __name__ == "__main__":
    main()
