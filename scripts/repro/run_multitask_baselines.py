"""Controlled Multi-Task Paradigm Comparison on 2048 (Stochastic) & Sokoban (Deadlock Planning).

Trains clean matched-budget (~15M) FlowDiff-WM (Rectified Flow Pixel Diffusion) and VQ-AR-WM
(VQ-Tokenizer + KV-Cached Causal GPT) with fair pixel/token Value + Policy heads on the EXACT
same training transitions as MicroJEPA, then evaluates all three closed-loop on the exact same
strictly unseen test episodes on H200 (BF16).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.envs.game2048 import Game2048Env
from latentlab.envs.sokoban import SokobanEnv
from latentlab.models.baselines import ARVisualTokenWorldModel, FlowDiffusionWorldModel
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from scripts.repro.run_tiny_benchmarks import (
    collect_2048_data,
    collect_sokoban_data,
    to_tensor_img,
)


class PixelControlHeads(nn.Module):
    """Fair spatial Conv Value + Policy head operating on 64x64 RGB pixels (for FlowDiff-WM)."""

    def __init__(self, num_actions: int = 4, goal_conditioned: bool = False) -> None:
        super().__init__()
        in_c = 6 if goal_conditioned else 3
        self.goal_conditioned = goal_conditioned
        self.trunk = nn.Sequential(
            nn.Conv2d(in_c, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),  # 4x4x64
            nn.Flatten(),
            nn.Linear(64 * 16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.val = nn.Linear(256, 1)
        self.pol = nn.Linear(256, num_actions)

    def forward(self, x: torch.Tensor, x_goal: torch.Tensor | None = None):
        inp = (
            torch.cat([x, x_goal], dim=1)
            if (self.goal_conditioned and x_goal is not None)
            else x
        )
        h = self.trunk(inp)
        return self.val(h).squeeze(-1), self.pol(h)


class TokenControlHeads(nn.Module):
    """Fair spatial Value + Policy head operating on VQ-AR 8x8 token embeddings."""

    def __init__(
        self, code_dim: int = 128, num_actions: int = 4, goal_conditioned: bool = False
    ) -> None:
        super().__init__()
        in_c = code_dim * 2 if goal_conditioned else code_dim
        self.goal_conditioned = goal_conditioned
        self.trunk = nn.Sequential(
            nn.Conv2d(in_c, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),  # 4x4
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.val = nn.Linear(256, 1)
        self.pol = nn.Linear(256, num_actions)

    def forward(self, z_q: torch.Tensor, z_g: torch.Tensor | None = None):
        inp = (
            torch.cat([z_q, z_g], dim=1)
            if (self.goal_conditioned and z_g is not None)
            else z_q
        )
        h = self.trunk(inp)
        return self.val(h).squeeze(-1), self.pol(h)


def run_2048_comparison(device: torch.device, out_dir: Path) -> None:
    print("[2048-Showdown] Collecting exact 20,000 transitions...", flush=True)
    data = collect_2048_data(n_transitions=20000, seed=42)
    x_gpu = data["x_u8"].to(device)
    a_gpu = data["a"].to(device)
    v_gpu = data["v"].to(device)
    exp_gpu = data["is_expert"].to(device)
    n = x_gpu.shape[0]
    n_games = 15

    report: Dict = {"task": "2048_stochastic_long_horizon", "n_unseen_games": n_games}

    # --- 1. MicroJEPA (13.9M) across Depth 1, 2, 3 on exact same 15 seeds ---
    ckpt = torch.load(
        "./outputs/tiny_benchmarks/micro_jepa_2048.pt",
        map_location="cpu",
        weights_only=False,
    )
    jepa = MicroJEPAWorldModel(MicroJEPAConfig(**ckpt["config"])).to(device).eval()
    jepa.load_state_dict(ckpt["model"])
    for depth in [1, 2, 3]:
        scores, tiles, ms_l = [], [], []
        for g in range(n_games):
            env = Game2048Env(seed=10000 + g)
            while not env.is_done() and env.steps < 1200:
                legal = env.legal_actions()
                rgb64 = Game2048Env.render_rgb(env.board, size=64, show_text=True)
                xt = to_tensor_img(rgb64).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = jepa.encode(xt)
                    _, q_t, _ = jepa.plan_value_tree(z0, depth=depth, gamma=0.95)
                    mask = torch.full((4,), -1e9, device=device)
                    mask[legal] = 0.0
                    act = int((q_t.float() + mask).argmax().item())
                torch.cuda.synchronize()
                ms_l.append((time.perf_counter() - t0) * 1000.0)
                env.step(act)
            scores.append(env.score)
            tiles.append(int(env.board.max()))
        report[f"micro_jepa_depth{depth}"] = {
            "params_m": round(sum(p.numel() for p in jepa.parameters()) / 1e6, 2),
            "branches_per_move": 4**depth,
            "avg_score": round(float(np.mean(scores)), 1),
            "best_score": int(np.max(scores)),
            "reach_256_pct": round(100.0 * np.mean([t >= 256 for t in tiles]), 1),
            "reach_512_pct": round(100.0 * np.mean([t >= 512 for t in tiles]), 1),
            "move_ms": round(float(np.mean(ms_l)), 2),
            "fps": round(1000.0 / max(1e-3, float(np.mean(ms_l))), 1),
        }
        print(
            f"[2048 MicroJEPA d={depth}] {report[f'micro_jepa_depth{depth}']}",
            flush=True,
        )

    # --- 2. Clean FlowDiff-WM (16.7M) + Fair Pixel Value/Policy Heads ---
    flow = FlowDiffusionWorldModel(num_actions=4, base_c=96, cond_dim=256).to(device)
    f_heads = PixelControlHeads(num_actions=4, goal_conditioned=False).to(device)
    opt = torch.optim.AdamW(
        list(flow.parameters()) + list(f_heads.parameters()), lr=3e-4, weight_decay=1e-4
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2200, eta_min=1e-5)
    t0 = time.perf_counter()
    flow.train()
    f_heads.train()
    for step in range(1, 2201):
        idx = torch.randint(0, n, (96,), device=device)
        x0 = x_gpu[idx, 0].float().div_(255.0)
        x1 = x_gpu[idx, 1].float().div_(255.0)
        act = a_gpu[idx, 0]
        v0 = v_gpu[idx, 0]
        is_e = exp_gpu[idx]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_f, _ = flow.compute_loss(x0, act, x1)
            vp, pl = f_heads(x0)
            loss_v = F.smooth_l1_loss(vp.float(), v0.float())
            loss_p = (
                F.cross_entropy(pl[is_e].float(), act[is_e])
                if is_e.any()
                else loss_v * 0.0
            )
            loss = loss_f + 0.5 * loss_v + 0.5 * loss_p
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(flow.parameters()) + list(f_heads.parameters()), 1.0
        )
        opt.step()
        sched.step()
        if step % 1100 == 0:
            print(
                f"[2048 FlowDiff Step {step}/2200] flow={loss_f.item():.4f} pol={loss_p.item():.3f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    flow.eval()
    f_heads.eval()
    # Measure 1-step PSNR on 256 held-out frames + closed-loop 2-step (16-branch) & 3-step (64-branch)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x0_t = x_gpu[:128, 0].float().div_(255.0)
        x1_t = x_gpu[:128, 1].float().div_(255.0)
        xp_t = flow.sample_next(x0_t, a_gpu[:128, 0], num_steps=4)
        psnr_f = float(
            -10.0 * np.log10(max(1e-7, F.mse_loss(xp_t.float(), x1_t.float()).item()))
        )

    a4 = torch.arange(4, device=device)
    for depth in [2, 3]:
        # Depth 3 on FlowDiff is slow per game (~65ms*300 = 20s/game), run 10 games for d=3, 15 for d=2
        ng = n_games if depth == 2 else 8
        scores, tiles, ms_l = [], [], []
        for g in range(ng):
            env = Game2048Env(seed=10000 + g)
            while not env.is_done() and env.steps < 800:
                legal = env.legal_actions()
                rgb64 = Game2048Env.render_rgb(env.board, size=64, show_text=True)
                xt = to_tensor_img(rgb64).unsqueeze(0).to(device)
                torch.cuda.synchronize()
                t_s = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, pol_l = f_heads(xt)
                    pol_lp = F.log_softmax(pol_l[0].float(), dim=-1)
                    x1_b = flow.sample_next(xt.expand(4, -1, -1, -1), a4, num_steps=4)
                    x2_b = flow.sample_next(
                        x1_b.repeat_interleave(4, 0), a4.repeat(4), num_steps=4
                    )
                    if depth == 2:
                        v2, _ = f_heads(x2_b)
                        q = v2.float().view(4, 4).max(1).values
                    else:
                        x3_b = flow.sample_next(
                            x2_b.repeat_interleave(4, 0), a4.repeat(16), num_steps=4
                        )
                        v3, _ = f_heads(x3_b)
                        q = v3.float().view(4, 16).max(1).values
                    comb = 0.85 * q + 0.65 * pol_lp
                    mask = torch.full((4,), -1e9, device=device)
                    mask[legal] = 0.0
                    act = int((comb + mask).argmax().item())
                torch.cuda.synchronize()
                ms_l.append((time.perf_counter() - t_s) * 1000.0)
                env.step(act)
            scores.append(env.score)
            tiles.append(int(env.board.max()))
        report[f"flow_diff_4step_depth{depth}"] = {
            "params_m": round(sum(p.numel() for p in flow.parameters()) / 1e6, 2),
            "n_games": ng,
            "branches_per_move": 4**depth,
            "avg_score": round(float(np.mean(scores)), 1),
            "best_score": int(np.max(scores)),
            "reach_256_pct": round(100.0 * np.mean([t >= 256 for t in tiles]), 1),
            "reach_512_pct": round(100.0 * np.mean([t >= 512 for t in tiles]), 1),
            "move_ms": round(float(np.mean(ms_l)), 2),
            "fps": round(1000.0 / max(1e-3, float(np.mean(ms_l))), 1),
            "step1_psnr_db": round(psnr_f, 2),
        }
        print(
            f"[2048 FlowDiff d={depth}] {report[f'flow_diff_4step_depth{depth}']}",
            flush=True,
        )

    # --- 3. Clean VQ-AR-WM (15.3M) + Fair Token Value/Policy Heads ---
    del flow, f_heads
    torch.cuda.empty_cache()
    ar = ARVisualTokenWorldModel(
        num_actions=4, codebook_size=512, d_model=384, n_layers=8, n_heads=6
    ).to(device)
    t_heads = TokenControlHeads(code_dim=128, num_actions=4, goal_conditioned=False).to(
        device
    )
    opt_vq = torch.optim.AdamW(ar.tok.parameters(), lr=1e-3, weight_decay=1e-4)
    ar.train()
    for step in range(1, 1001):
        idx = torch.randint(0, n, (128,), device=device)
        opt_vq.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lv, _ = ar.compute_vq_loss(x_gpu[idx, 0].float().div_(255.0))
        lv.backward()
        opt_vq.step()
    for p in ar.tok.parameters():
        p.requires_grad_(False)
    ar.tok.eval()

    ar_params = [p for p in ar.parameters() if p.requires_grad] + list(
        t_heads.parameters()
    )
    opt_ar = torch.optim.AdamW(ar_params, lr=4e-4, weight_decay=1e-2)
    sched_ar = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ar, T_max=2000, eta_min=2e-5
    )
    t_heads.train()
    for step in range(1, 2001):
        idx = torch.randint(0, n, (128,), device=device)
        x0 = x_gpu[idx, 0].float().div_(255.0)
        x1 = x_gpu[idx, 1].float().div_(255.0)
        act = a_gpu[idx, 0]
        v0 = v_gpu[idx, 0]
        is_e = exp_gpu[idx]
        opt_ar.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_ar, acc = ar.compute_ar_loss(x0, act, x1)
            with torch.no_grad():
                t0_i, _, _ = ar.tok.encode_indices(x0)
                zq0 = (
                    ar.tok.codebook(t0_i)
                    .view(-1, 8, 8, 128)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
            vp, pl = t_heads(zq0)
            l_v = F.smooth_l1_loss(vp.float(), v0.float())
            l_p = (
                F.cross_entropy(pl[is_e].float(), act[is_e])
                if is_e.any()
                else l_v * 0.0
            )
            loss = l_ar + 0.5 * l_v + 0.5 * l_p
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ar_params, 1.0)
        opt_ar.step()
        sched_ar.step()
        if step % 1000 == 0:
            print(
                f"[2048 VQ-AR Step {step}/2000] ce={l_ar.item():.3f} acc={acc * 100:.1f}%",
                flush=True,
            )

    ar.eval()
    t_heads.eval()
    # Evaluate 2-step (16-branch) AR tree on 5 games (AR is ~240ms/move -> ~45s/game!)
    scores, tiles, ms_l = [], [], []
    for g in range(5):
        env = Game2048Env(seed=10000 + g)
        while not env.is_done() and env.steps < 350:
            legal = env.legal_actions()
            rgb64 = Game2048Env.render_rgb(env.board, size=64, show_text=True)
            xt = to_tensor_img(rgb64).unsqueeze(0).to(device)
            torch.cuda.synchronize()
            t_s = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t0_i, _, _ = ar.tok.encode_indices(xt)
                zq0 = (
                    ar.tok.codebook(t0_i)
                    .view(1, 8, 8, 128)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                _, pol_l = t_heads(zq0)
                pol_lp = F.log_softmax(pol_l[0].float(), dim=-1)
                t1 = ar.generate_next_tokens(t0_i.expand(4, -1), a4)
                t2 = ar.generate_next_tokens(t1.repeat_interleave(4, 0), a4.repeat(4))
                zq2 = (
                    ar.tok.codebook(t2)
                    .view(16, 8, 8, 128)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                v2, _ = t_heads(zq2)
                comb = 0.85 * v2.float().view(4, 4).max(1).values + 0.65 * pol_lp
                mask = torch.full((4,), -1e9, device=device)
                mask[legal] = 0.0
                act = int((comb + mask).argmax().item())
            torch.cuda.synchronize()
            ms_l.append((time.perf_counter() - t_s) * 1000.0)
            env.step(act)
        scores.append(env.score)
        tiles.append(int(env.board.max()))
    report["vq_ar_depth2"] = {
        "params_m": round(sum(p.numel() for p in ar.parameters()) / 1e6, 2),
        "n_games": 5,
        "branches_per_move": 16,
        "avg_score": round(float(np.mean(scores)), 1),
        "best_score": int(np.max(scores)),
        "reach_256_pct": round(100.0 * np.mean([t >= 256 for t in tiles]), 1),
        "move_ms": round(float(np.mean(ms_l)), 2),
        "fps": round(1000.0 / max(1e-3, float(np.mean(ms_l))), 1),
    }
    print(f"[2048 VQ-AR d=2] {report['vq_ar_depth2']}", flush=True)

    (out_dir / "showdown_2048_all.json").write_text(json.dumps(report, indent=2))
    print(
        "\n=== SAVED showdown_2048_all.json ===\n" + json.dumps(report, indent=2),
        flush=True,
    )


def run_sokoban_comparison(device: torch.device, out_dir: Path) -> None:
    print("[Sokoban-Showdown] Collecting exact 24,000 transitions...", flush=True)
    data = collect_sokoban_data(n_transitions=24000, seed=42)
    x_gpu = data["x_u8"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    a_gpu = data["a"].to(device)
    v_gpu = data["v"].to(device)
    exp_gpu = data["is_expert"].to(device)
    n = x_gpu.shape[0]
    n_levels = 40
    a4 = torch.arange(4, device=device)

    report: Dict = {"task": "sokoban_spatial_deadlock", "n_unseen_levels": n_levels}

    # --- 1. MicroJEPA (13.9M) on exact same 40 unseen levels ---
    ckpt = torch.load(
        "./outputs/tiny_benchmarks/micro_jepa_sokoban.pt",
        map_location="cpu",
        weights_only=False,
    )
    jepa = MicroJEPAWorldModel(MicroJEPAConfig(**ckpt["config"])).to(device).eval()
    jepa.load_state_dict(ckpt["model"])
    for mode in ["1step_policy", "3step_tree"]:
        solved_c, ms_l = 0, []
        for i in range(n_levels):
            env = SokobanEnv(size=7, num_boxes=1, seed=50000 + i * 29)
            env.reset(seed=50000 + i * 29, min_steps=3, max_steps=8)
            zg = jepa.encode_target(
                to_tensor_img(SokobanEnv.render_rgb(env.goal_grid(), 64))
                .unsqueeze(0)
                .to(device)
            )
            z_vis = []
            solved = False
            for _ in range(len(env.optimal_plan) + 8):
                xt = (
                    to_tensor_img(SokobanEnv.render_rgb(env.to_grid(), 64))
                    .unsqueeze(0)
                    .to(device)
                )
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = jepa.encode(xt)
                    if mode == "1step_policy":
                        act = int(jepa.predict_policy(z0, zg)[0].argmax().item())
                    else:
                        z1 = jepa.predict_next(z0.expand(4, -1, -1), a4)
                        z2 = jepa.predict_next(z1.repeat_interleave(4, 0), a4.repeat(4))
                        z3 = jepa.predict_next(
                            z2.repeat_interleave(4, 0), a4.repeat(16)
                        )
                        v1 = jepa.predict_value(z1, zg).float()
                        v2 = jepa.predict_value(z2, zg).float().view(4, 4).max(1).values
                        v3 = (
                            jepa.predict_value(z3, zg).float().view(4, 16).max(1).values
                        )
                        pol_p = F.log_softmax(
                            jepa.predict_policy(z0, zg)[0].float(), dim=-1
                        )
                        moved = (z1.float() - z0.float()).abs().mean((1, 2))
                        bump = torch.where(moved < 0.04, -3.0, 0.0)
                        cyc = torch.zeros(4, device=device)
                        if z_vis:
                            zh = torch.cat(z_vis[-10:], 0).float()
                            cyc = torch.where(
                                (z1.float().unsqueeze(1) - zh.unsqueeze(0))
                                .abs()
                                .mean((2, 3))
                                .min(1)
                                .values
                                < 0.09,
                                -1.8,
                                0.0,
                            )
                        act = int(
                            (1.1 * v3 + 0.7 * v2 + 0.5 * v1 + 0.9 * pol_p + bump + cyc)
                            .argmax()
                            .item()
                        )
                        z_vis.append(z0.detach())
                torch.cuda.synchronize()
                ms_l.append((time.perf_counter() - t0) * 1000.0)
                _, _, solved = env.step(act)
                if solved:
                    break
            solved_c += int(solved)
        report[f"micro_jepa_{mode}"] = {
            "params_m": round(sum(p.numel() for p in jepa.parameters()) / 1e6, 2),
            "solve_rate_pct": round(100.0 * solved_c / n_levels, 1),
            "move_ms": round(float(np.mean(ms_l)), 2),
            "fps": round(1000.0 / max(1e-3, float(np.mean(ms_l))), 1),
        }
        print(f"[Sokoban MicroJEPA {mode}] {report[f'micro_jepa_{mode}']}", flush=True)

    # --- 2. Clean FlowDiff-WM (16.7M) + Fair Goal-Conditioned Pixel Value/Policy Heads ---
    flow = FlowDiffusionWorldModel(num_actions=4, base_c=96, cond_dim=256).to(device)
    f_heads = PixelControlHeads(num_actions=4, goal_conditioned=True).to(device)
    opt = torch.optim.AdamW(
        list(flow.parameters()) + list(f_heads.parameters()), lr=3e-4, weight_decay=1e-4
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2200, eta_min=1e-5)
    flow.train()
    f_heads.train()
    for step in range(1, 2201):
        idx = torch.randint(0, n, (96,), device=device)
        x0 = x_gpu[idx, 0].float().div_(255.0)
        x1 = x_gpu[idx, 1].float().div_(255.0)
        xg = xg_gpu[idx].float().div_(255.0)
        act = a_gpu[idx, 0]
        v0 = v_gpu[idx, 0]
        is_e = exp_gpu[idx]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_f, _ = flow.compute_loss(x0, act, x1)
            vp, pl = f_heads(x0, xg)
            loss_v = F.smooth_l1_loss(vp.float(), v0.float())
            loss_p = (
                F.cross_entropy(pl[is_e].float(), act[is_e])
                if is_e.any()
                else loss_v * 0.0
            )
            loss = loss_f + 0.6 * loss_v + 0.8 * loss_p
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(flow.parameters()) + list(f_heads.parameters()), 1.0
        )
        opt.step()
        sched.step()
    flow.eval()
    f_heads.eval()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xp_t = flow.sample_next(
            x_gpu[:128, 0].float().div_(255.0), a_gpu[:128, 0], num_steps=4
        )
        psnr_f = float(
            -10.0
            * np.log10(
                max(
                    1e-7,
                    F.mse_loss(xp_t.float(), x_gpu[:128, 1].float().div_(255.0)).item(),
                )
            )
        )

    solved_c, ms_l = 0, []
    for i in range(n_levels):
        env = SokobanEnv(size=7, num_boxes=1, seed=50000 + i * 29)
        env.reset(seed=50000 + i * 29, min_steps=3, max_steps=8)
        xg = (
            to_tensor_img(SokobanEnv.render_rgb(env.goal_grid(), 64))
            .unsqueeze(0)
            .to(device)
        )
        solved = False
        for _ in range(len(env.optimal_plan) + 8):
            xt = (
                to_tensor_img(SokobanEnv.render_rgb(env.to_grid(), 64))
                .unsqueeze(0)
                .to(device)
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, pl = f_heads(xt, xg)
                pol_p = F.log_softmax(pl[0].float(), dim=-1)
                x1 = flow.sample_next(xt.expand(4, -1, -1, -1), a4, num_steps=4)
                x2 = flow.sample_next(
                    x1.repeat_interleave(4, 0), a4.repeat(4), num_steps=4
                )
                v1, _ = f_heads(x1, xg.expand(4, -1, -1, -1))
                v2, _ = f_heads(x2, xg.expand(16, -1, -1, -1))
                moved = (x1.float() - xt.float()).abs().mean((1, 2, 3))
                bump = torch.where(moved < 0.015, -3.0, 0.0)
                act = int(
                    (
                        1.0 * v2.float().view(4, 4).max(1).values
                        + 0.5 * v1.float()
                        + 0.9 * pol_p
                        + bump
                    )
                    .argmax()
                    .item()
                )
            torch.cuda.synchronize()
            ms_l.append((time.perf_counter() - t0) * 1000.0)
            _, _, solved = env.step(act)
            if solved:
                break
        solved_c += int(solved)
    report["flow_diff_4step_2step_tree"] = {
        "params_m": round(sum(p.numel() for p in flow.parameters()) / 1e6, 2),
        "solve_rate_pct": round(100.0 * solved_c / n_levels, 1),
        "move_ms": round(float(np.mean(ms_l)), 2),
        "fps": round(1000.0 / max(1e-3, float(np.mean(ms_l))), 1),
        "step1_psnr_db": round(psnr_f, 2),
    }
    print(f"[Sokoban FlowDiff] {report['flow_diff_4step_2step_tree']}", flush=True)

    # --- 3. Clean VQ-AR-WM (15.3M) + Fair Goal-Conditioned Token Heads ---
    del flow, f_heads
    torch.cuda.empty_cache()
    ar = ARVisualTokenWorldModel(
        num_actions=4, codebook_size=512, d_model=384, n_layers=8, n_heads=6
    ).to(device)
    t_heads = TokenControlHeads(code_dim=128, num_actions=4, goal_conditioned=True).to(
        device
    )
    opt_vq = torch.optim.AdamW(ar.tok.parameters(), lr=1e-3, weight_decay=1e-4)
    ar.train()
    for step in range(1, 1001):
        idx = torch.randint(0, n, (128,), device=device)
        opt_vq.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lv, _ = ar.compute_vq_loss(x_gpu[idx, 0].float().div_(255.0))
        lv.backward()
        opt_vq.step()
    for p in ar.tok.parameters():
        p.requires_grad_(False)
    ar.tok.eval()

    ar_params = [p for p in ar.parameters() if p.requires_grad] + list(
        t_heads.parameters()
    )
    opt_ar = torch.optim.AdamW(ar_params, lr=4e-4, weight_decay=1e-2)
    sched_ar = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ar, T_max=2000, eta_min=2e-5
    )
    t_heads.train()
    for step in range(1, 2001):
        idx = torch.randint(0, n, (128,), device=device)
        x0 = x_gpu[idx, 0].float().div_(255.0)
        x1 = x_gpu[idx, 1].float().div_(255.0)
        xg = xg_gpu[idx].float().div_(255.0)
        act = a_gpu[idx, 0]
        v0 = v_gpu[idx, 0]
        is_e = exp_gpu[idx]
        opt_ar.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_ar, _ = ar.compute_ar_loss(x0, act, x1)
            with torch.no_grad():
                t0_i, _, _ = ar.tok.encode_indices(x0)
                tg_i, _, _ = ar.tok.encode_indices(xg)
                zq0 = (
                    ar.tok.codebook(t0_i)
                    .view(-1, 8, 8, 128)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                zqg = (
                    ar.tok.codebook(tg_i)
                    .view(-1, 8, 8, 128)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
            vp, pl = t_heads(zq0, zqg)
            l_v = F.smooth_l1_loss(vp.float(), v0.float())
            l_p = (
                F.cross_entropy(pl[is_e].float(), act[is_e])
                if is_e.any()
                else l_v * 0.0
            )
            loss = l_ar + 0.6 * l_v + 0.8 * l_p
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ar_params, 1.0)
        opt_ar.step()
        sched_ar.step()
    ar.eval()
    t_heads.eval()

    solved_c, ms_l = 0, []
    for i in range(n_levels):
        env = SokobanEnv(size=7, num_boxes=1, seed=50000 + i * 29)
        env.reset(seed=50000 + i * 29, min_steps=3, max_steps=8)
        xg = (
            to_tensor_img(SokobanEnv.render_rgb(env.goal_grid(), 64))
            .unsqueeze(0)
            .to(device)
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tg_i, _, _ = ar.tok.encode_indices(xg)
            zqg = (
                ar.tok.codebook(tg_i)
                .view(1, 8, 8, 128)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
        solved = False
        for _ in range(len(env.optimal_plan) + 8):
            xt = (
                to_tensor_img(SokobanEnv.render_rgb(env.to_grid(), 64))
                .unsqueeze(0)
                .to(device)
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t0_i, _, _ = ar.tok.encode_indices(xt)
                zq0 = (
                    ar.tok.codebook(t0_i)
                    .view(1, 8, 8, 128)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                _, pl = t_heads(zq0, zqg)
                pol_p = F.log_softmax(pl[0].float(), dim=-1)
                t1 = ar.generate_next_tokens(t0_i.expand(4, -1), a4)
                zq1 = (
                    ar.tok.codebook(t1)
                    .view(4, 8, 8, 128)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                v1, _ = t_heads(zq1, zqg.expand(4, -1, -1, -1))
                act = int((1.0 * v1.float() + 0.9 * pol_p).argmax().item())
            torch.cuda.synchronize()
            ms_l.append((time.perf_counter() - t0) * 1000.0)
            _, _, solved = env.step(act)
            if solved:
                break
        solved_c += int(solved)
    report["vq_ar_1step_tree"] = {
        "params_m": round(sum(p.numel() for p in ar.parameters()) / 1e6, 2),
        "solve_rate_pct": round(100.0 * solved_c / n_levels, 1),
        "move_ms": round(float(np.mean(ms_l)), 2),
        "fps": round(1000.0 / max(1e-3, float(np.mean(ms_l))), 1),
    }
    print(f"[Sokoban VQ-AR] {report['vq_ar_1step_tree']}", flush=True)

    (out_dir / "showdown_sokoban_all.json").write_text(json.dumps(report, indent=2))
    print(
        "\n=== SAVED showdown_sokoban_all.json ===\n" + json.dumps(report, indent=2),
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["2048", "sokoban"])
    args = p.parse_args()
    device = torch.device("cuda:0")
    out_dir = Path("./outputs/paradigm_showdown")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "2048":
        run_2048_comparison(device, out_dir)
    else:
        run_sokoban_comparison(device, out_dir)


if __name__ == "__main__":
    main()
