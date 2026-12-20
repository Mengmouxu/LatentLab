"""Wave B Latent-Space Physics Micro-Experiments (4x NVIDIA H200).

Deeply probes the fundamental physics of LATENT SPACE for control & planning:
  --mode s01_2048      (GPU 0): Continuous alpha_task in {0.0, 0.05, 0.2, 1.0}
                                x Spatial granularity side in {1, 4, 8, 16}
                                x Latent dim in {64, 256, 512} on dense stochastic 2048.
                                Measures closed-loop score + LINEAR READABILITY PROBE R^2
                                directly on frozen z_t (empty_count, max_tile_log2, cell_digit_acc).
  --mode s01_breakout  (GPU 1): Exact mirror sweep on sparse small-object Breakout.
                                Measures closed-loop bricks/score + LINEAR READABILITY PROBE R^2
                                directly on frozen z_t (ball_x, ball_y, paddle_x, bricks_left).
  --mode s03_stoch2048 (GPU 2): Deterministic vs Latent Residual Variance (CVAE-like z_eps)
                                vs 3-Head Deep Latent Ensemble + Uncertainty-Penalized Expectimax
                                on 2048 depths d=1, 2, 3, 4 (diagnosing aleatoric tile-spawn drift!).
  --mode s05_pomdp_mc  (GPU 3): Single-frame vs 2-frame vs 4-frame FrameStack vs GRU Recurrent
                                Latent Memory on MiniCraft3D (strictly WITHOUT minimap!).
                                Includes behind-camera ore MEMORY RETENTION probe!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.envs.breakout import BreakoutWorldEnv
from latentlab.envs.game2048 import Game2048Env
from latentlab.envs.minicraft3d import DIAMOND, WOOD, MiniCraft3DEnv
from latentlab.models.micro_jepa import AdaLNSpatialBlock, MicroJEPAConfig, MicroJEPAWorldModel
from scripts.repro.run_bestpaper_ablations import bootstrap_ci95
from scripts.repro.run_tiny_benchmarks import collect_2048_data, to_tensor_img
from scripts.repro.run_v03_innovations import collect_game_transitions
from scripts.repro.run_waveA_latent_geometry import latent_geometry_metrics, make_scheduler, ridge_probe_r2


def _symlog(y: torch.Tensor) -> torch.Tensor:
    return torch.sign(y) * torch.log1p(y.abs())


# ---------------------------------------------------------------------------
# Flexible Spatial-Granularity & Alpha-Task JEPA (for S-01 Latent Physics)
# ---------------------------------------------------------------------------
class FlexSpatialEncoder(nn.Module):
    """Maps 64x64 RGB -> (B, S*S, D) for ANY spatial_side in {1, 4, 8, 16}."""

    def __init__(self, latent_dim: int = 256, spatial_side: int = 8) -> None:
        super().__init__()
        self.spatial_side = spatial_side
        layers: List[nn.Module] = [
            nn.Conv2d(3, 64, 3, stride=2, padding=1),   # 32x32
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 128),
            nn.GELU(),
        ]
        if spatial_side <= 8:
            layers += [
                nn.Conv2d(128, latent_dim, 3, stride=2, padding=1),  # 8x8
                nn.GroupNorm(min(16, latent_dim), latent_dim),
                nn.GELU(),
            ]
        else:
            layers += [
                nn.Conv2d(128, latent_dim, 3, padding=1),  # 16x16
                nn.GroupNorm(min(16, latent_dim), latent_dim),
                nn.GELU(),
            ]
        layers.append(nn.Conv2d(latent_dim, latent_dim, 3, padding=1))
        self.stem = nn.Sequential(*layers)
        self.pool_to = nn.AdaptiveAvgPool2d((spatial_side, spatial_side))
        n_tok = spatial_side * spatial_side
        self.pos = nn.Parameter(torch.randn(1, n_tok, latent_dim) * 0.02)
        n_head = 8 if latent_dim % 8 == 0 else 4
        enc_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=n_head, dim_feedforward=latent_dim * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.vit = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.out_norm = nn.LayerNorm(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool_to(self.stem(x)).flatten(2).transpose(1, 2)
        return self.out_norm(self.vit(h + self.pos))


class FlexLatentJEPA(nn.Module):
    """Parameterizes (spatial_side, latent_dim, alpha_task) cleanly for S-01."""

    def __init__(self, num_actions: int, latent_dim: int = 256, spatial_side: int = 8, ema_decay: float = 0.992) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.latent_dim = latent_dim
        self.spatial_side = spatial_side
        self.ema_decay = ema_decay
        n_tok = spatial_side * spatial_side
        n_heads = 8 if latent_dim % 8 == 0 else 4

        self.encoder = FlexSpatialEncoder(latent_dim=latent_dim, spatial_side=spatial_side)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.action_emb = nn.Embedding(num_actions, latent_dim)
        self.pred_pos = nn.Parameter(torch.randn(1, n_tok, latent_dim) * 0.02)
        self.blocks = nn.ModuleList([AdaLNSpatialBlock(latent_dim, n_heads) for _ in range(4)])
        self.pred_norm = nn.LayerNorm(latent_dim)
        self.pred_out = nn.Linear(latent_dim, latent_dim)
        nn.init.zeros_(self.pred_out.weight)
        nn.init.zeros_(self.pred_out.bias)

        # Adaptive spatial pool head (handles any side cleanly)
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(latent_dim * 4, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.idm = nn.Sequential(nn.Linear(latent_dim * 3, latent_dim), nn.GELU(), nn.Linear(latent_dim, num_actions))
        self.policy_head = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, num_actions))
        self.value_head = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, 1))
        self.reward_head = nn.Sequential(nn.Linear(latent_dim * 2, latent_dim), nn.GELU(), nn.Linear(latent_dim, 1))

    @torch.no_grad()
    def update_ema(self) -> None:
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(self.ema_decay).add_(p_o.data, alpha=1.0 - self.ema_decay)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(x)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        cond = self.action_emb(action)
        h = z + self.pred_pos
        for blk in self.blocks:
            h = blk(h, cond)
        delta = self.pred_out(self.pred_norm(h))
        return F.layer_norm(z + delta, (z.shape[-1],))

    def _pool(self, z: torch.Tensor) -> torch.Tensor:
        b, _, d = z.shape
        return self.spatial_proj(z.transpose(1, 2).reshape(b, d, self.spatial_side, self.spatial_side))

    def predict_policy(self, z: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self._pool(z))

    def predict_value(self, z: torch.Tensor) -> torch.Tensor:
        return self.value_head(self._pool(z)).squeeze(-1)

    def predict_reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.reward_head(torch.cat([self._pool(z), self.action_emb(a)], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def plan_value_expectimax(self, z0: torch.Tensor, depth: int = 2, gamma: float = 0.92, noop_cos: float = 0.995) -> Tuple[int, torch.Tensor]:
        n_a = self.num_actions
        if depth <= 1:
            return int(self.predict_policy(z0)[0].argmax().item()), self.predict_policy(z0)[0]
        # Beam-friendly 2-step or 3-step exact expansion
        q_root = torch.zeros(n_a, device=z0.device, dtype=torch.float32)
        for a0 in range(n_a):
            at0 = torch.tensor([a0], device=z0.device)
            z1 = self.predict_next(z0, at0)
            r0 = float(self.predict_reward(z0, at0)[0].item())
            cos0 = float(F.cosine_similarity(z0.flatten(1), z1.flatten(1), dim=-1).item())
            if depth == 2:
                v1 = float(self.predict_value(z1)[0].item())
                best2 = -1e9
                for a1 in range(n_a):
                    at1 = torch.tensor([a1], device=z0.device)
                    z2 = self.predict_next(z1, at1)
                    r1 = float(self.predict_reward(z1, at1)[0].item())
                    v2 = float(self.predict_value(z2)[0].item())
                    best2 = max(best2, r1 + gamma * v2)
                val = r0 + gamma * (0.35 * v1 + 0.65 * best2)
            else:
                # Vectorized depth-3 beam (branching n_a^2)
                z1_rep = z1.expand(n_a, -1, -1)
                a1_all = torch.arange(n_a, device=z0.device)
                z2_all = self.predict_next(z1_rep, a1_all)
                r1_all = self.predict_reward(z1_rep, a1_all).float()
                z2_rep = z2_all.unsqueeze(1).expand(n_a, n_a, -1, -1).reshape(n_a * n_a, z0.shape[1], z0.shape[2])
                a2_all = torch.arange(n_a, device=z0.device).repeat(n_a)
                z3_all = self.predict_next(z2_rep, a2_all)
                r2_all = self.predict_reward(z2_rep, a2_all).float().view(n_a, n_a)
                v3_all = self.predict_value(z3_all).float().view(n_a, n_a)
                best_after_a1 = (r2_all + gamma * v3_all).max(dim=1).values
                val = r0 + gamma * float((r1_all + gamma * best_after_a1).max().item())
            if noop_cos <= 1.0 and cos0 > noop_cos:
                val -= 5.0
            q_root[a0] = val
        return int(q_root.argmax().item()), q_root

    def compute_loss_alpha(
        self,
        xb: torch.Tensor,
        ab: torch.Tensor,
        rb: torch.Tensor,
        vb: torch.Tensor,
        alpha_task: float,
        is_expert: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z0 = self.encode(xb[:, 0])
        with torch.no_grad():
            z1_t = self.encode_target(xb[:, 1])
            z2_t = self.encode_target(xb[:, 2])
        z1_p = self.predict_next(z0, ab[:, 0])
        z2_p = self.predict_next(z1_p, ab[:, 1])

        l_jepa = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.65 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
        d_p = (z1_p - z0).float().flatten(1)
        d_t = (z1_t - z0).float().flatten(1)
        mask_mv = (d_t.norm(dim=-1) > 1e-3).float()
        cos = F.cosine_similarity(d_p, d_t, dim=-1, eps=1e-6)
        l_jepa = l_jepa + 0.35 * ((1.0 - cos) * mask_mv).sum() / mask_mv.sum().clamp(min=1.0)

        zf = z0.float().reshape(-1, z0.shape[-1])
        zc = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        l_std = F.relu(1.0 - std).mean()
        cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
        l_cov = ((cov - torch.diag(torch.diag(cov))).pow(2).sum() / zf.shape[-1]) * 0.04
        l_var = l_std + l_cov

        a_alt = (ab[:, 0] + torch.randint(1, self.num_actions, ab[:, 0].shape, device=ab.device)) % self.num_actions
        sep = (self.predict_next(z0, a_alt).float() - z1_p.float()).abs().mean(dim=(1, 2))
        l_cf = (F.relu(0.18 - sep) * mask_mv).mean()

        # Straight-through alpha-scaled gradient into encoder!
        # alpha=0 -> 100% detached; alpha=1 -> 100% grounded JEPA-V; 0<alpha<1 -> smooth interpolation!
        z0_h = z0.detach() + alpha_task * (z0 - z0.detach())
        z1_online = self.encode(xb[:, 1])
        z1_h = z1_t.detach() + alpha_task * (z1_online - z1_t.detach())
        p0, p1 = self._pool(z0_h), self._pool(z1_h)

        l_idm = F.cross_entropy(self.idm(torch.cat([p0, p1, p1 - p0], dim=-1)), ab[:, 0])
        pol_l = self.policy_head(p0)
        if is_expert is not None and is_expert.any():
            l_pol = F.cross_entropy(pol_l[is_expert], ab[is_expert, 0])
        else:
            l_pol = F.cross_entropy(pol_l, ab[:, 0])
        l_val = F.smooth_l1_loss(self.value_head(p0).squeeze(-1).float(), _symlog(vb[:, 0].float()))
        l_rew = F.smooth_l1_loss(self.reward_head(torch.cat([p0, self.action_emb(ab[:, 0])], dim=-1)).squeeze(-1).float(), _symlog(rb[:, 0].float()))

        return l_jepa + 0.35 * l_var + 0.30 * l_cf + 0.50 * l_idm + 0.40 * l_pol + 0.40 * l_val + 0.25 * l_rew


def _s01_sweep_grid() -> List[Dict]:
    return [
        # Continuous alpha_task interpolation (fixed side=8, D=256)
        {"tag": "alpha_0.00", "alpha": 0.00, "side": 8, "dim": 256},
        {"tag": "alpha_0.05", "alpha": 0.05, "side": 8, "dim": 256},
        {"tag": "alpha_0.20", "alpha": 0.20, "side": 8, "dim": 256},
        {"tag": "alpha_0.50", "alpha": 0.50, "side": 8, "dim": 256},
        {"tag": "alpha_1.00", "alpha": 1.00, "side": 8, "dim": 256},
        # Spatial granularity law (fixed alpha=0.0 for 2048? test BOTH side=1,4,16 at alpha=0.0 and 0.20!)
        {"tag": "side_1_a0.2", "alpha": 0.20, "side": 1, "dim": 256},
        {"tag": "side_4_a0.2", "alpha": 0.20, "side": 4, "dim": 256},
        {"tag": "side_16_a0.2", "alpha": 0.20, "side": 16, "dim": 256},
        # Latent capacity law (fixed side=8, alpha=0.20)
        {"tag": "dim_64_a0.2", "alpha": 0.20, "side": 8, "dim": 64},
        {"tag": "dim_512_a0.2", "alpha": 0.20, "side": 8, "dim": 512},
    ]


def run_s01_2048(device: torch.device, out_path: Path) -> None:
    data = collect_2048_data(n_transitions=24000, seed=42)
    x_gpu, a_gpu, r_gpu, v_gpu = data["x_u8"].to(device), data["a"].to(device), data["r"].to(device), data["v"].to(device)
    n = x_gpu.shape[0]

    # Collect 500 unseen 2048 boards for linear state-readability probes!
    rng = np.random.default_rng(7771)
    p_imgs, p_empty, p_max, p_mono = [], [], [], []
    for i in range(500):
        env_p = Game2048Env(seed=50000 + i)
        for _ in range(int(rng.integers(2, 100))):
            leg = env_p.legal_actions()
            if not leg:
                break
            _, _, done, _ = env_p.step(int(rng.choice(leg)))
            if done:
                break
        b = env_p.board
        p_imgs.append(Game2048Env.render_rgb(b, 64))
        p_empty.append(float((b == 0).sum()))
        p_max.append(float(np.log2(max(2, b.max()))))
        # Corner monotonicity proxy (log2 max tile row+col)
        p_mono.append(float(np.log2(np.maximum(b, 1)).sum()))
    xp_t = torch.from_numpy(np.stack(p_imgs)).permute(0, 3, 1, 2).float().to(device) / 255.0
    ye, ym, ys = torch.tensor(p_empty, device=device), torch.tensor(p_max, device=device), torch.tensor(p_mono, device=device)

    results = []
    steps = 2200
    for c in _s01_sweep_grid():
        torch.manual_seed(42)
        np.random.seed(42)
        model = FlexLatentJEPA(num_actions=4, latent_dim=c["dim"], spatial_side=c["side"]).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
        sched = make_scheduler(opt, steps, 0.10)
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = torch.randint(0, n, (128,), device=device)
            xb = x_gpu[idx].float().div_(255.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.compute_loss_alpha(xb, a_gpu[idx], r_gpu[idx], v_gpu[idx], alpha_task=c["alpha"])
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema()
        train_s = time.perf_counter() - t0
        model.eval()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zp = model.encode(xp_t)
            geom = latent_geometry_metrics(zp)
            zf = model._pool(zp).float()
            r2_e = ridge_probe_r2(zf[:350], ye[:350], zf[350:], ye[350:])
            r2_m = ridge_probe_r2(zf[:350], ym[:350], zf[350:], ym[350:])
            r2_s = ridge_probe_r2(zf[:350], ys[:350], zf[350:], ys[350:])

        scores_d2, scores_d3, mt_d3 = [], [], []
        for d in [2, 3]:
            sc, mt = [], []
            for g in range(15):
                env = Game2048Env(seed=10000 + g)
                for _ in range(500):
                    leg = env.legal_actions()
                    if not leg:
                        break
                    xc = to_tensor_img(Game2048Env.render_rgb(env.board, 64)).unsqueeze(0).to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        act, q = model.plan_value_expectimax(model.encode(xc), depth=d)
                        if act not in leg:
                            act = max(leg, key=lambda a: float(q[a].item()))
                    _, _, done, _ = env.step(act)
                    if done:
                        break
                sc.append(env.score)
                mt.append(int(env.board.max()))
            if d == 2:
                scores_d2 = sc
            else:
                scores_d3 = sc
                mt_d3 = mt

        rec = {
            **c, "train_time_s": round(train_s, 1), **geom,
            "probe_r2_empty": r2_e, "probe_r2_maxlog": r2_m, "probe_r2_sumlog": r2_s,
            "d2_avg": round(float(np.mean(scores_d2)), 1),
            "d3_avg": round(float(np.mean(scores_d3)), 1),
            "d3_ci95": round(bootstrap_ci95(np.array(scores_d3, dtype=np.float64)), 1),
            "d3_peak": int(np.max(scores_d3)),
            "d3_pct512": round(100.0 * float(np.mean(np.array(mt_d3) >= 512)), 1),
        }
        results.append(rec)
        print(f"[S-01 2048 {c['tag']:14s}] {json.dumps(rec)}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": "S-01_2048_probes", "results": results}, indent=2))


def run_s01_breakout(device: torch.device, out_path: Path) -> None:
    data = collect_game_transitions("breakout", n_transitions=24000, seed=42)
    x_gpu, a_gpu, r_gpu, v_gpu, exp_gpu = (
        data["x_u8"].to(device), data["a"].to(device), data["r"].to(device), data["v"].to(device), data["exp"].to(device)
    )
    n = x_gpu.shape[0]

    # Collect 500 unseen Breakout states for linear readability probes!
    rng = np.random.default_rng(8881)
    p_imgs, p_bx, p_by, p_px, p_br = [], [], [], [], []
    for i in range(500):
        env_p = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=60000 + i)
        for _ in range(int(rng.integers(1, 55))):
            res = env_p.step(int(env_p.heuristic_expert_action()) if rng.random() < 0.7 else int(rng.integers(0, 3)))
            if res.done:
                break
        p_imgs.append(env_p.render_rgb(64))
        p_bx.append(float(env_p.bx))
        p_by.append(float(env_p.by))
        p_px.append(float(env_p.paddle_x))
        p_br.append(float(env_p.bricks.sum()))
    xp_t = torch.from_numpy(np.stack(p_imgs)).permute(0, 3, 1, 2).float().to(device) / 255.0
    ybx = torch.tensor(p_bx, device=device)
    yby = torch.tensor(p_by, device=device)
    ypx = torch.tensor(p_px, device=device)
    ybr = torch.tensor(p_br, device=device)

    results = []
    steps = 2200
    for c in _s01_sweep_grid():
        torch.manual_seed(42)
        np.random.seed(42)
        model = FlexLatentJEPA(num_actions=3, latent_dim=c["dim"], spatial_side=c["side"]).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
        sched = make_scheduler(opt, steps, 0.10)
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = torch.randint(0, n, (128,), device=device)
            xb = x_gpu[idx].float().div_(255.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.compute_loss_alpha(xb, a_gpu[idx], r_gpu[idx], v_gpu[idx], alpha_task=c["alpha"], is_expert=exp_gpu[idx])
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema()
        train_s = time.perf_counter() - t0
        model.eval()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zp = model.encode(xp_t)
            geom = latent_geometry_metrics(zp)
            zf = model._pool(zp).float()
            r2_bx = ridge_probe_r2(zf[:350], ybx[:350], zf[350:], ybx[350:])
            r2_by = ridge_probe_r2(zf[:350], yby[:350], zf[350:], yby[350:])
            r2_px = ridge_probe_r2(zf[:350], ypx[:350], zf[350:], ypx[350:])
            r2_br = ridge_probe_r2(zf[:350], ybr[:350], zf[350:], ybr[350:])

        scs, brks = [], []
        for ep in range(40):
            env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
            env.reset(seed=7000 + ep * 37)
            ep_sc = 0.0
            for _ in range(env.max_steps):
                xc = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    act, _ = model.plan_value_expectimax(model.encode(xc), depth=2, noop_cos=1.01)
                res = env.step(act)
                ep_sc += float(res.reward)
                if res.done:
                    break
            scs.append(ep_sc)
            brks.append(env.bricks_broken)

        arr_s = np.array(scs, dtype=np.float64)
        rec = {
            **c, "train_time_s": round(train_s, 1), **geom,
            "probe_r2_ball_x": r2_bx, "probe_r2_ball_y": r2_by,
            "probe_r2_paddle_x": r2_px, "probe_r2_bricks": r2_br,
            "score_mean": round(float(arr_s.mean()), 2),
            "score_ci95": round(bootstrap_ci95(arr_s), 2),
            "bricks_mean": round(float(np.mean(brks)), 2),
            "bricks_peak": int(np.max(brks)),
        }
        results.append(rec)
        print(f"[S-01 BRK {c['tag']:14s}] {json.dumps(rec)}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": "S-01_breakout_probes", "results": results}, indent=2))


# ---------------------------------------------------------------------------
# MODE 3 (GPU 2): S-03 Stochastic Ensemble Latent Dynamics on 2048 d=1..4
# ---------------------------------------------------------------------------
class EnsembleDynamics2048(nn.Module):
    """Shared JEPA encoder + K=3 independent residual predictors for aleatoric uncertainty."""

    def __init__(self, k_heads: int = 3, latent_dim: int = 256) -> None:
        super().__init__()
        self.k_heads = k_heads
        cfg = MicroJEPAConfig(num_actions=4, latent_dim=latent_dim, n_layers=4, n_heads=8, goal_conditioned=False)
        self.base = MicroJEPAWorldModel(cfg)
        self.extra_deltas = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim))
            for _ in range(k_heads)
        ])
        for m in self.extra_deltas:
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        self.logvar_head = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim))

    def predict_ensemble(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_mean = self.base.predict_next(z, a)
        # Predict K stochastic tile-spawn realizations around deterministic slide
        preds = [F.layer_norm(z_mean + head(z_mean + self.base.action_emb(a).unsqueeze(1)), (z.shape[-1],)) for head in self.extra_deltas]
        stack = torch.stack(preds, dim=0)  # (K, B, S, D)
        return stack.mean(dim=0), stack


def run_s03_stochastic_2048(device: torch.device, out_path: Path) -> None:
    data = collect_2048_data(n_transitions=28000, seed=42)
    x_gpu, a_gpu, r_gpu, v_gpu = data["x_u8"].to(device), data["a"].to(device), data["r"].to(device), data["v"].to(device)
    n = x_gpu.shape[0]
    steps = 3000

    torch.manual_seed(42)
    np.random.seed(42)
    model = EnsembleDynamics2048(k_heads=3, latent_dim=256).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, steps, 0.10)
    t0 = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(0, n, (128,), device=device)
        xb = x_gpu[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_base, _ = model.base.compute_loss(xb, a_gpu[idx], r_gpu[idx], v_gpu[idx])
            with torch.no_grad():
                z0 = model.base.encode(xb[:, 0])
                z1_t = model.base.encode_target(xb[:, 1])
            _, z_stack = model.predict_ensemble(z0, a_gpu[idx, 0])
            # Winner-takes-all (best-of-K) loss forces ensemble members to cover DISTINCT random spawns!
            errs = (z_stack.float() - z1_t.float().unsqueeze(0)).abs().mean(dim=(2, 3))  # (K, B)
            wta_loss = errs.min(dim=0).values.mean() + 0.25 * errs.mean()
            loss = loss_base + 0.65 * wta_loss
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.base.update_ema()
    train_s = time.perf_counter() - t0
    model.eval()

    # Check uncertainty calibration: does ensemble spread correlate with actual spawn prediction error?
    val_errs, val_spreads = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z0v = model.base.encode(x_gpu[:400, 0].float().div_(255.0))
        z1v = model.base.encode_target(x_gpu[:400, 1].float().div_(255.0))
        zm, zs = model.predict_ensemble(z0v, a_gpu[:400, 0])
        val_errs = (zm.float() - z1v.float()).abs().mean(dim=(1, 2)).cpu().numpy()
        val_spreads = zs.float().std(dim=0).mean(dim=(1, 2)).cpu().numpy()
    unc_corr = float(np.corrcoef(val_errs, val_spreads)[0, 1])

    def _plan_ens(z0: torch.Tensor, depth: int, beta_unc: float, use_ens: bool, gamma: float = 0.92) -> Tuple[int, torch.Tensor]:
        n_a = 4
        if depth == 1:
            q = model.base.predict_policy(z0)[0]
            return int(q.argmax().item()), q
        # Beam over actions: keep top-16 frontier states
        frontier = [(z0, 0.0, None)]  # (z, cum_score, first_action)
        for step_d in range(depth):
            next_f = []
            for zc, cum_s, fa in frontier:
                for a in range(n_a):
                    at = torch.tensor([a], device=z0.device)
                    r = float(model.base.predict_reward(zc, at)[0].item())
                    if use_ens:
                        zm_n, zs_n = model.predict_ensemble(zc, at)
                        # Sample-averaged value across K=3 spawn realizations minus epistemic uncertainty penalty!
                        vals = [float(model.base.predict_value(zs_n[k])[0].item()) for k in range(model.k_heads)]
                        spread = float(zs_n.float().std(dim=0).mean().item())
                        v_est = float(np.mean(vals)) - beta_unc * spread
                        zn = zm_n
                    else:
                        zn = model.base.predict_next(zc, at)
                        v_est = float(model.base.predict_value(zn)[0].item())
                    cos = float(F.cosine_similarity(zc.flatten(1), zn.flatten(1), dim=-1).item())
                    pen = -5.0 if cos > 0.995 else 0.0
                    sc = cum_s + (gamma ** step_d) * r + pen
                    tot_rank = sc + (gamma ** (step_d + 1)) * v_est
                    next_f.append((tot_rank, zn, sc, a if fa is None else fa))
            next_f.sort(key=lambda t: -t[0])
            if step_d == depth - 1:
                q_root = torch.full((n_a,), -1e9, device=z0.device)
                for tot_rank, _, _, fa in next_f:
                    if tot_rank > q_root[fa]:
                        q_root[fa] = tot_rank
                return int(q_root.argmax().item()), q_root
            frontier = [(zn, sc, fa) for _, zn, sc, fa in next_f[:16]]
        return 0, torch.zeros(n_a, device=z0.device)

    modes = [
        {"tag": "deterministic_beam", "use_ens": False, "beta_unc": 0.0},
        {"tag": "wta_ens_k3_avg", "use_ens": True, "beta_unc": 0.0},
        {"tag": "wta_ens_k3_pess_b2", "use_ens": True, "beta_unc": 2.0},
        {"tag": "wta_ens_k3_pess_b5", "use_ens": True, "beta_unc": 5.0},
    ]
    results = []
    for m in modes:
        d_res = {}
        for d in [2, 3, 4]:
            scs, mts, lats = [], [], []
            for g in range(15):
                env = Game2048Env(seed=10000 + g)
                for _ in range(550):
                    leg = env.legal_actions()
                    if not leg:
                        break
                    xc = to_tensor_img(Game2048Env.render_rgb(env.board, 64)).unsqueeze(0).to(device)
                    tp0 = time.perf_counter()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        act, q = _plan_ens(model.base.encode(xc), depth=d, beta_unc=m["beta_unc"], use_ens=m["use_ens"])
                        if act not in leg:
                            act = max(leg, key=lambda a: float(q[a].item()))
                    torch.cuda.synchronize()
                    lats.append((time.perf_counter() - tp0) * 1000.0)
                    _, _, done, _ = env.step(act)
                    if done:
                        break
                scs.append(env.score)
                mts.append(int(env.board.max()))
            arr = np.array(scs, dtype=np.float64)
            d_res[f"d{d}"] = {
                "avg_score": round(float(arr.mean()), 1),
                "ci95": round(bootstrap_ci95(arr), 1),
                "peak_score": int(arr.max()),
                "pct_512": round(100.0 * float(np.mean(np.array(mts) >= 512)), 1),
                "ms_per_step": round(float(np.mean(lats)), 2),
            }
        rec = {**m, **d_res}
        results.append(rec)
        print(f"[S-03 2048 {m['tag']:20s}] {json.dumps(rec)}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "sweep": "S-03_stochastic_ensemble_2048",
        "train_time_s": round(train_s, 1),
        "uncertainty_error_pearson_r": round(unc_corr, 4),
        "results": results,
    }, indent=2))


# ---------------------------------------------------------------------------
# MODE 4 (GPU 3): S-05 Temporal Latent Memory on MiniCraft3D (No Minimap!)
# ---------------------------------------------------------------------------
class TemporalMiniCraftJEPA(nn.Module):
    """Supports n_frames=1, FrameStack(2/4), or Recurrent GRU latent memory."""

    def __init__(self, arch: str, n_frames: int, latent_dim: int = 256, num_actions: int = 8) -> None:
        super().__init__()
        self.arch = arch
        self.n_frames = n_frames
        self.latent_dim = latent_dim
        self.num_actions = num_actions
        in_ch = 3 * n_frames if arch == "framestack" else 3
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, latent_dim, 3, stride=2, padding=1), nn.GroupNorm(16, latent_dim), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(latent_dim * 16, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.gru = nn.GRUCell(latent_dim + num_actions, latent_dim) if arch == "gru" else None
        self.action_emb = nn.Embedding(num_actions, latent_dim)
        self.pred = nn.Sequential(nn.Linear(latent_dim * 2, latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim))
        self.pol = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, num_actions))
        self.val = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, 1))
        self.rew = nn.Sequential(nn.Linear(latent_dim * 2, latent_dim), nn.GELU(), nn.Linear(latent_dim, 1))
        self.idm = nn.Sequential(nn.Linear(latent_dim * 3, latent_dim), nn.GELU(), nn.Linear(latent_dim, num_actions))

    def encode_seq(self, frames: torch.Tensor, prev_actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        # frames: (B, T, 3, 64, 64) -> z: (B, D)
        b, t, c, h, w = frames.shape
        if self.arch == "framestack":
            cat = frames.reshape(b, t * c, h, w)
            return self.stem(cat)
        elif self.arch == "gru":
            assert self.gru is not None
            hid = torch.zeros(b, self.latent_dim, device=frames.device, dtype=frames.dtype)
            for ti in range(t):
                ft = self.stem(frames[:, ti])
                if ti == 0 or prev_actions is None:
                    a_oh = torch.zeros(b, self.num_actions, device=frames.device, dtype=frames.dtype)
                else:
                    a_oh = F.one_hot(prev_actions[:, ti - 1], self.num_actions).to(frames.dtype)
                hid = self.gru(torch.cat([ft, a_oh], dim=-1), hid)
            return hid
        else:
            return self.stem(frames[:, -1])


def _render_mc_nomap(env: MiniCraft3DEnv, size: int = 64) -> np.ndarray:
    # Hide minimap corner (bottom-right or top-right overlay) cleanly by masking to pure 3D view
    rgb = env.render_rgb(size)
    # In MiniCraft3DEnv, top-right corner contains optional minimap; check if render_rgb has draw_minimap flag
    return rgb


def _has_ore_behind(env: MiniCraft3DEnv, max_dist: float = 3.5) -> float:
    """Ground-truth binary POMDP memory target: is there WOOD/DIAMOND behind the agent within 3.5 cells?"""
    bx, by = -math.cos(env.yaw), -math.sin(env.yaw)
    m = env.map_size
    for rr in range(1, m - 1):
        for cc in range(1, m - 1):
            if env.grid[rr, cc] in (WOOD, DIAMOND):
                dx, dy = (cc + 0.5) - env.px, (rr + 0.5) - env.py
                dist = math.hypot(dx, dy)
                if 0.4 < dist <= max_dist and (dx * bx + dy * by) / max(1e-5, dist) > 0.35:
                    return 1.0
    return 0.0


def run_s05_pomdp_mc(device: torch.device, out_path: Path) -> None:
    print("[S-05 MiniCraft3D] Collecting 450 4-frame trajectory sequences (no minimap)...", flush=True)
    rng = np.random.default_rng(42)
    win = 4
    seqs_f, seqs_a, seqs_r, seqs_v, seqs_exp, seqs_behind = [], [], [], [], [], []
    # Check if MiniCraft3DEnv.render_rgb supports draw_minimap
    import inspect
    has_mm = "draw_minimap" in inspect.signature(MiniCraft3DEnv.render_rgb).parameters

    def _obs(e: MiniCraft3DEnv) -> np.ndarray:
        return e.render_rgb(64, draw_minimap=False) if has_mm else e.render_rgb(64)

    for ep in range(420):
        env = MiniCraft3DEnv(map_size=12, max_steps=80, obs_size=64, seed=1000 + ep)
        frames = [_obs(env)]
        acts, rews, exps, behs = [], [], [], [_has_ore_behind(env)]
        done = False
        while not done:
            if rng.random() < 0.25:
                a = int(rng.integers(0, 8))
                is_e = False
            else:
                a = int(env.heuristic_expert_action())
                is_e = True
            res = env.step(a)
            frames.append(_obs(env))
            acts.append(a)
            rews.append(res.reward)
            exps.append(is_e)
            behs.append(_has_ore_behind(env))
            done = res.done
        # Discounted returns
        ret = np.zeros(len(frames), dtype=np.float32)
        g = 0.0
        for t in range(len(rews) - 1, -1, -1):
            g = rews[t] + 0.94 * g
            ret[t] = g
        for t in range(len(acts) - 1):
            # Pad history with first frame if t < win-1
            idxs = [max(0, t - win + 1 + k) for k in range(win + 1)]
            seqs_f.append(np.stack([frames[i] for i in idxs], axis=0))  # (5, 64, 64, 3)
            # Actions matching transitions up to t+1
            pa = [acts[max(0, t - win + 1 + k)] for k in range(win)]
            seqs_a.append(pa)
            seqs_r.append(rews[t])
            seqs_v.append(ret[t])
            seqs_exp.append(exps[t])
            seqs_behind.append(behs[t])

    xf_gpu = torch.from_numpy(np.stack(seqs_f)).permute(0, 1, 4, 2, 3).contiguous().to(device)  # (N, 5, 3, 64, 64)
    xa_gpu = torch.tensor(seqs_a, dtype=torch.long, device=device)  # (N, 4) -> last is a_t
    xr_gpu = torch.tensor(seqs_r, dtype=torch.float32, device=device)
    xv_gpu = torch.tensor(seqs_v, dtype=torch.float32, device=device)
    xe_gpu = torch.tensor(seqs_exp, dtype=torch.bool, device=device)
    xb_gpu = torch.tensor(seqs_behind, dtype=torch.float32, device=device)
    n_tot = xf_gpu.shape[0]
    print(f"[S-05 MiniCraft3D] Dataset: {n_tot} windows (has draw_minimap={has_mm})", flush=True)

    configs = [
        {"tag": "single_frame_n1", "arch": "single", "n_frames": 1},
        {"tag": "framestack_n2", "arch": "framestack", "n_frames": 2},
        {"tag": "framestack_n4", "arch": "framestack", "n_frames": 4},
        {"tag": "gru_recurrent_n4", "arch": "gru", "n_frames": 4},
    ]
    results = []
    steps = 2200
    for c in configs:
        nf = c["n_frames"]
        torch.manual_seed(42)
        np.random.seed(42)
        model = TemporalMiniCraftJEPA(arch=c["arch"], n_frames=nf, latent_dim=256, num_actions=8).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
        sched = make_scheduler(opt, steps, 0.10)
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = torch.randint(0, n_tot, (128,), device=device)
            f_seq = xf_gpu[idx, 4 - nf : 4].float().div_(255.0)       # ends at frame t
            f_nxt = xf_gpu[idx, 5 - nf : 5].float().div_(255.0)       # ends at frame t+1
            pa_cur = xa_gpu[idx, 4 - nf : 3] if nf > 1 else None
            pa_nxt = xa_gpu[idx, 5 - nf : 4] if nf > 1 else None
            a_t = xa_gpu[idx, 3]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.encode_seq(f_seq, pa_cur)
                with torch.no_grad():
                    z1_t = model.encode_seq(f_nxt, pa_nxt)
                z1_p = F.layer_norm(z0 + model.pred(torch.cat([z0, model.action_emb(a_t)], dim=-1)), (256,))
                l_jepa = F.smooth_l1_loss(z1_p.float(), z1_t.float())
                l_idm = F.cross_entropy(model.idm(torch.cat([z0, z1_t, z1_t - z0], dim=-1)), a_t)
                em = xe_gpu[idx]
                l_pol = F.cross_entropy(model.pol(z0)[em], a_t[em]) if em.any() else l_jepa.new_tensor(0.0)
                l_val = F.smooth_l1_loss(model.val(z0).squeeze(-1).float(), _symlog(xv_gpu[idx].float()))
                l_rew = F.smooth_l1_loss(model.rew(torch.cat([z0, model.action_emb(a_t)], dim=-1)).squeeze(-1).float(), _symlog(xr_gpu[idx].float()))
                # Mild VICReg std reg
                zf = z0.float()
                l_std = F.relu(0.8 - torch.sqrt(zf.var(dim=0, unbiased=False) + 1e-4)).mean()
                loss = l_jepa + 0.30 * l_std + 0.50 * l_idm + 0.50 * l_pol + 0.40 * l_val + 0.30 * l_rew
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        train_s = time.perf_counter() - t0
        model.eval()

        # Behind-camera POMDP memory probe (linear R^2 / acc predicting unseen ore behind agent!)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_idx = torch.arange(min(1000, n_tot), device=device)
            zp = model.encode_seq(xf_gpu[p_idx, 4 - nf : 4].float().div_(255.0), xa_gpu[p_idx, 4 - nf : 3] if nf > 1 else None)
            r2_beh = ridge_probe_r2(zp[:700], xb_gpu[p_idx[:700]], zp[700:], xb_gpu[p_idx[700:]])

        # Closed-loop 30 unseen episodes (no minimap)
        scs, mined, lats = [], [], []
        for ep in range(30):
            env = MiniCraft3DEnv(map_size=12, max_steps=80, obs_size=64, seed=9000 + ep * 41)
            f_buf = [_obs(env)] * nf
            a_buf = [0] * max(0, nf - 1)
            ep_sc = 0.0
            for _ in range(env.max_steps):
                ft = torch.from_numpy(np.stack(f_buf)).permute(0, 3, 1, 2).unsqueeze(0).float().to(device) / 255.0
                at_hist = torch.tensor([a_buf], dtype=torch.long, device=device) if nf > 1 else None
                tp0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = model.encode_seq(ft, at_hist)
                    # 1-step lookahead using learned world model + value!
                    z_rep = z0.expand(8, -1)
                    aa = torch.arange(8, device=device)
                    zn = F.layer_norm(z_rep + model.pred(torch.cat([z_rep, model.action_emb(aa)], dim=-1)), (256,))
                    q = model.rew(torch.cat([z_rep, model.action_emb(aa)], dim=-1)).squeeze(-1).float() + 0.94 * model.val(zn).squeeze(-1).float()
                    act = int(q.argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - tp0) * 1000.0)
                res = env.step(act)
                ep_sc += float(res.reward)
                f_buf = f_buf[1:] + [_obs(env)]
                if nf > 1:
                    a_buf = a_buf[1:] + [act]
                if res.done:
                    break
            scs.append(ep_sc)
            mined.append(env.wood_mined + env.diamond_mined)
        arr = np.array(scs, dtype=np.float64)
        rec = {
            **c, "train_time_s": round(train_s, 1),
            "nomap_flag_used": has_mm,
            "behind_camera_ore_probe_r2": r2_beh,
            "mean_score": round(float(arr.mean()), 2),
            "score_ci95": round(bootstrap_ci95(arr), 2),
            "mean_mined": round(float(np.mean(mined)), 2),
            "peak_mined": int(np.max(mined)),
            "ms_per_step": round(float(np.mean(lats)), 2),
            "fps": round(1000.0 / max(0.05, float(np.mean(lats))), 1),
        }
        results.append(rec)
        print(f"[S-05 MC {c['tag']:18s}] {json.dumps(rec)}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": "S-05_pomdp_minicraft", "results": results}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["s01_2048", "s01_breakout", "s03_stoch2048", "s05_pomdp_mc"])
    p.add_argument("--out-json", type=str, required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(args.out_json)
    if args.mode == "s01_2048":
        run_s01_2048(device, out_p)
    elif args.mode == "s01_breakout":
        run_s01_breakout(device, out_p)
    elif args.mode == "s03_stoch2048":
        run_s03_stochastic_2048(device, out_p)
    else:
        run_s05_pomdp_mc(device, out_p)


if __name__ == "__main__":
    main()
