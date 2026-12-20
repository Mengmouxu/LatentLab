"""Wave D Fairness & Mechanistic Follow-up Micro-Experiments (GPU 2).

Three crisp, high-signal controlled experiments closing reviewer caveats from Waves A–C:
  1. readout_head_breakout: Isolates the S-01 accidental readout-head discovery on Breakout.
     Compares ONLY spatial_proj on identical FlexLatentJEPA (side=8, dim=256, alpha=1.0):
       - pool_2x2     (AdaptiveAvgPool2d(2,2) + no GroupNorm, exact S-01 FlexLatentJEPA)
       - pool_4x4_gn  (Conv2d stride=2 -> 4x4x64 + GroupNorm, exact MicroJEPA spatial_proj)
       - pool_8x8_gn  (1x1 Conv2d -> 8x8x16 + GroupNorm, full 8x8 spatial layout preserved)
       - micro_jepa_match (exact MicroJEPAWorldModel, eval with both policy-free and policy-guided expectimax)
     Measures linear probe R^2 on BOTH raw encoder tokens (4x4 avg-pool) AND readout_proj(z).

  2. gru_horizon_minicraft: Extends S-05 MiniCraft3D (strictly draw_minimap=False) to longer
     temporal windows (n_frames in {4, 8, 12}) for GRU vs FrameStack(8), testing whether
     behind_camera_ore_probe_r2 recovers once history spans a 180-degree turn.

  3. fair_flowdiff_2048: Apples-to-apples tuned FlowDiff-WM (16.7M) vs tuned MicroJEPA (13.6M)
     on the EXACT S-00-s2 2048 protocol (28,000 transitions seed=42, steps=3200, bs=128,
     15 unseen games seed=10000+g, max_steps=600):
       - flow_old_lr3e4   (lr=3e-4, wu=0.0,  wd=1e-4, betas=(0.9, 0.999))
       - flow_tuned_lr4e4 (lr=4e-4, wu=0.10, wd=1e-2, betas=(0.9, 0.95))
       - flow_tuned_lr8e4 (lr=8e-4, wu=0.10, wd=5e-2, betas=(0.9, 0.95))
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.envs.breakout import BreakoutWorldEnv
from latentlab.envs.game2048 import Game2048Env
from latentlab.envs.minicraft3d import MiniCraft3DEnv
from latentlab.models.baselines import FlowDiffusionWorldModel
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from scripts.repro.run_bestpaper_ablations import bootstrap_ci95
from scripts.repro.run_multitask_baselines import PixelControlHeads
from scripts.repro.run_tiny_benchmarks import collect_2048_data, to_tensor_img
from scripts.repro.run_v03_innovations import collect_game_transitions
from scripts.repro.run_waveA_latent_geometry import latent_geometry_metrics, make_scheduler, ridge_probe_r2
from scripts.repro.run_waveB_latent_physics import (
    FlexLatentJEPA,
    TemporalMiniCraftJEPA,
    _has_ore_behind,
    _symlog,
)


def _save_json(out_path: Path, payload: Dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))


def _build_spatial_proj(kind: str, d: int = 256) -> nn.Module:
    if kind == "pool_2x2":
        return nn.Sequential(
            nn.Conv2d(d, d, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(d * 4, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
    if kind == "pool_4x4_gn":
        return nn.Sequential(
            nn.Conv2d(d, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
    if kind == "pool_8x8_gn":
        return nn.Sequential(
            nn.Conv2d(d, 16, kernel_size=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
    raise ValueError(f"Unknown spatial_proj kind: {kind}")


# ---------------------------------------------------------------------------
# 1. Breakout Readout-Head Bottleneck Ablation
# ---------------------------------------------------------------------------
def run_readout_head_breakout(device: torch.device, out_path: Path, state: Dict) -> None:
    print("[WaveD-1] Breakout readout-head ablation (2x2 vs 4x4+GN vs 8x8+GN vs MicroJEPA)...", flush=True)
    data = collect_game_transitions("breakout", n_transitions=24000, seed=42)
    x_gpu, a_gpu, r_gpu, v_gpu, exp_gpu = (
        data["x_u8"].to(device), data["a"].to(device), data["r"].to(device), data["v"].to(device), data["exp"].to(device),
    )
    n = x_gpu.shape[0]

    # Same unseen linear-probe set as S-01 Breakout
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

    results: List[Dict] = []
    steps = 2200

    for kind in ["pool_2x2", "pool_4x4_gn", "pool_8x8_gn"]:
        torch.manual_seed(42)
        np.random.seed(42)
        model = FlexLatentJEPA(num_actions=3, latent_dim=256, spatial_side=8).to(device)
        model.spatial_proj = _build_spatial_proj(kind, d=256).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
        sched = make_scheduler(opt, steps, 0.10)
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = torch.randint(0, n, (128,), device=device)
            xb = x_gpu[idx].float().div_(255.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.compute_loss_alpha(xb, a_gpu[idx], r_gpu[idx], v_gpu[idx], alpha_task=1.0, is_expert=exp_gpu[idx])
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
            zp = model.encode(xp_t)  # (500, 64, 256)
            geom = latent_geometry_metrics(zp)
            # Raw encoder probe via channel-avg 8x8 -> 64 dims vs flattened 4x4 pooled -> 1024 dims
            z_tok = zp.float().transpose(1, 2).reshape(zp.shape[0], 256, 8, 8)
            z_enc_4x4 = F.adaptive_avg_pool2d(z_tok, (4, 4)).mean(dim=1).flatten(1)
            z_enc_8x8 = z_tok.mean(dim=1).flatten(1)
            z_read = model._pool(zp).float()
            enc_probes = {
                "ball_x": ridge_probe_r2(z_enc_8x8[:350], ybx[:350], z_enc_8x8[350:], ybx[350:]),
                "ball_y": ridge_probe_r2(z_enc_8x8[:350], yby[:350], z_enc_8x8[350:], yby[350:]),
                "paddle_x": ridge_probe_r2(z_enc_8x8[:350], ypx[:350], z_enc_8x8[350:], ypx[350:]),
                "bricks": ridge_probe_r2(z_enc_4x4[:350], ybr[:350], z_enc_4x4[350:], ybr[350:]),
            }
            read_probes = {
                "ball_x": ridge_probe_r2(z_read[:350], ybx[:350], z_read[350:], ybx[350:]),
                "ball_y": ridge_probe_r2(z_read[:350], yby[:350], z_read[350:], yby[350:]),
                "paddle_x": ridge_probe_r2(z_read[:350], ypx[:350], z_read[350:], ypx[350:]),
                "bricks": ridge_probe_r2(z_read[:350], ybr[:350], z_read[350:], ybr[350:]),
            }

        # Evaluate BOTH policy-only (d=1) and expectimax (d=2, no policy prior)
        eval_res = {}
        for mode in ["pol1", "expectimax_d2"]:
            scs, brks = [], []
            for ep in range(40):
                env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
                env.reset(seed=7000 + ep * 37)
                ep_sc = 0.0
                for _ in range(env.max_steps):
                    xc = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z0 = model.encode(xc)
                        if mode == "pol1":
                            act = int(model.predict_policy(z0)[0].argmax().item())
                        else:
                            act, _ = model.plan_value_expectimax(z0, depth=2, noop_cos=1.01)
                    res = env.step(act)
                    ep_sc += float(res.reward)
                    if res.done:
                        break
                scs.append(ep_sc)
                brks.append(env.bricks_broken)
            arr_s = np.array(scs, dtype=np.float64)
            eval_res[mode] = {
                "score_mean": round(float(arr_s.mean()), 2),
                "score_ci95": round(bootstrap_ci95(arr_s), 2),
                "bricks_mean": round(float(np.mean(brks)), 2),
                "bricks_peak": int(np.max(brks)),
            }

        rec = {
            "tag": f"flex_{kind}",
            "train_time_s": round(train_s, 1),
            **geom,
            "enc_channelmean_probes": enc_probes,
            "readout_probes": read_probes,
            **eval_res,
        }
        results.append(rec)
        print(f"[WaveD-1 {rec['tag']:18s}] {json.dumps(rec)}", flush=True)
        state["readout_head_breakout"] = results
        _save_json(out_path, state)

    # Also run exact MicroJEPAWorldModel (2600 steps matched to S-00-s2) evaluated with BOTH pol1 and Flex-style no-pol expectimax_d2
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = MicroJEPAConfig(num_actions=3, latent_dim=256, n_layers=6, n_heads=8, ema_decay=0.992, goal_conditioned=False, task_grounded=True)
    m_jepa = MicroJEPAWorldModel(cfg).to(device).train()
    opt = torch.optim.AdamW(m_jepa.parameters(), lr=8e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = make_scheduler(opt, 2200, 0.10)
    t0 = time.perf_counter()
    for _ in range(2200):
        idx = torch.randint(0, n, (128,), device=device)
        xb = x_gpu[idx].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m_jepa.compute_loss(xb, a_gpu[idx], r_gpu[idx], v_gpu[idx], is_expert=exp_gpu[idx])
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_jepa.parameters(), 1.0)
        opt.step()
        sched.step()
        m_jepa.update_ema()
    train_s = time.perf_counter() - t0
    m_jepa.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        zp = m_jepa.encode(xp_t)
        geom = latent_geometry_metrics(zp)
        z_read = m_jepa._pool(zp).float()
        read_probes = {
            "ball_x": ridge_probe_r2(z_read[:350], ybx[:350], z_read[350:], ybx[350:]),
            "ball_y": ridge_probe_r2(z_read[:350], yby[:350], z_read[350:], yby[350:]),
            "paddle_x": ridge_probe_r2(z_read[:350], ypx[:350], z_read[350:], ypx[350:]),
            "bricks": ridge_probe_r2(z_read[:350], ybr[:350], z_read[350:], ybr[350:]),
        }
    eval_res = {}
    for mode in ["pol1", "expectimax_nopol_d2", "expectimax_with_pol_d2"]:
        scs, brks = [], []
        for ep in range(40):
            env = BreakoutWorldEnv(max_steps=200, obs_size=64, seed=7000 + ep * 37)
            env.reset(seed=7000 + ep * 37)
            ep_sc = 0.0
            for _ in range(env.max_steps):
                xc = to_tensor_img(env.render_rgb(64)).unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = m_jepa.encode(xc)
                    if mode == "pol1":
                        act = int(m_jepa.predict_policy(z0)[0].argmax().item())
                    elif mode == "expectimax_with_pol_d2":
                        act, _, _ = m_jepa.plan_value_expectimax(z0, depth=2)
                    else:
                        q = torch.zeros(3, device=device)
                        for a0 in range(3):
                            at0 = torch.tensor([a0], device=device)
                            z1 = m_jepa.predict_next(z0, at0)
                            r0 = float(m_jepa.predict_reward(z0, at0)[0].item())
                            v1 = float(m_jepa.predict_value(z1)[0].item())
                            b2 = -1e9
                            for a1 in range(3):
                                at1 = torch.tensor([a1], device=device)
                                z2 = m_jepa.predict_next(z1, at1)
                                b2 = max(b2, float(m_jepa.predict_reward(z1, at1)[0].item()) + 0.92 * float(m_jepa.predict_value(z2)[0].item()))
                            q[a0] = r0 + 0.92 * (0.35 * v1 + 0.65 * b2)
                        act = int(q.argmax().item())
                res = env.step(act)
                ep_sc += float(res.reward)
                if res.done:
                    break
            scs.append(ep_sc)
            brks.append(env.bricks_broken)
        arr_s = np.array(scs, dtype=np.float64)
        eval_res[mode] = {
            "score_mean": round(float(arr_s.mean()), 2),
            "score_ci95": round(bootstrap_ci95(arr_s), 2),
            "bricks_mean": round(float(np.mean(brks)), 2),
            "bricks_peak": int(np.max(brks)),
        }
    rec = {"tag": "micro_jepa_4x4_gn", "train_time_s": round(train_s, 1), **geom, "readout_probes": read_probes, **eval_res}
    results.append(rec)
    print(f"[WaveD-1 {rec['tag']:18s}] {json.dumps(rec)}", flush=True)
    state["readout_head_breakout"] = results
    _save_json(out_path, state)


# ---------------------------------------------------------------------------
# 2. MiniCraft3D Long-Window GRU Working-Memory Test (No Minimap!)
# ---------------------------------------------------------------------------
def run_gru_horizon_minicraft(device: torch.device, out_path: Path, state: Dict) -> None:
    print("[WaveD-2] MiniCraft3D long-window GRU POMDP (win=12 max, draw_minimap=False)...", flush=True)
    rng = np.random.default_rng(42)
    max_win = 12
    has_mm = "draw_minimap" in inspect.signature(MiniCraft3DEnv.render_rgb).parameters
    assert has_mm, "MiniCraft3DEnv.render_rgb must support draw_minimap=False"

    seqs_r, seqs_v, seqs_exp, seqs_behind = [], [], [], []
    # Collect 420 episodes into CPU tensors of episode frames to avoid bloating memory
    ep_frames_all, ep_acts_all = [], []
    sample_refs = []  # (ep_i, t)
    for ep in range(420):
        env = MiniCraft3DEnv(map_size=12, max_steps=80, obs_size=64, seed=1000 + ep)
        frames = [env.render_rgb(64, draw_minimap=False)]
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
            frames.append(env.render_rgb(64, draw_minimap=False))
            acts.append(a)
            rews.append(res.reward)
            exps.append(is_e)
            behs.append(_has_ore_behind(env))
            done = res.done
        ret = np.zeros(len(frames), dtype=np.float32)
        g = 0.0
        for t in range(len(rews) - 1, -1, -1):
            g = rews[t] + 0.94 * g
            ret[t] = g
        ep_f = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()  # uint8 (T+1, 3, 64, 64)
        ep_frames_all.append(ep_f)
        ep_acts_all.append(torch.tensor(acts, dtype=torch.long))
        for t in range(len(acts) - 1):
            sample_refs.append((ep, t))
            seqs_r.append(rews[t])
            seqs_v.append(ret[t])
            seqs_exp.append(exps[t])
            seqs_behind.append(behs[t])

    # Pre-stack padded indices onto GPU in one compact table via gather on episodes
    n_tot = len(sample_refs)
    # Concatenate all episode frames with offsets so GPU indexing is instant (~500MB total!)
    offsets = []
    cur = 0
    for ef in ep_frames_all:
        offsets.append(cur)
        cur += ef.shape[0]
    all_f_gpu = torch.cat(ep_frames_all, dim=0).to(device)  # (~34k frames * 12KB ≈ 400 MB)
    act_offsets = []
    acur = 0
    for ea in ep_acts_all:
        act_offsets.append(acur)
        acur += ea.shape[0]
    all_a_gpu = torch.cat(ep_acts_all, dim=0).to(device)

    f_idx_tbl = np.zeros((n_tot, max_win + 1), dtype=np.int64)
    a_idx_tbl = np.zeros((n_tot, max_win), dtype=np.int64)
    for si, (ep, t) in enumerate(sample_refs):
        fo, ao = offsets[ep], act_offsets[ep]
        for k in range(max_win + 1):
            f_idx_tbl[si, k] = fo + max(0, t - max_win + 1 + k)
        for k in range(max_win):
            a_idx_tbl[si, k] = ao + max(0, t - max_win + 1 + k)
    f_idx_gpu = torch.from_numpy(f_idx_tbl).to(device)
    a_idx_gpu = torch.from_numpy(a_idx_tbl).to(device)
    xr_gpu = torch.tensor(seqs_r, dtype=torch.float32, device=device)
    xv_gpu = torch.tensor(seqs_v, dtype=torch.float32, device=device)
    xe_gpu = torch.tensor(seqs_exp, dtype=torch.bool, device=device)
    xb_gpu = torch.tensor(seqs_behind, dtype=torch.float32, device=device)
    print(f"[WaveD-2] {n_tot} windows indexed on GPU ({all_f_gpu.shape[0]} unique frames).", flush=True)

    configs = [
        {"tag": "framestack_n8", "arch": "framestack", "n_frames": 8},
        {"tag": "gru_recurrent_n4", "arch": "gru", "n_frames": 4},
        {"tag": "gru_recurrent_n8", "arch": "gru", "n_frames": 8},
        {"tag": "gru_recurrent_n12", "arch": "gru", "n_frames": 12},
    ]
    results: List[Dict] = []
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
            f_seq = all_f_gpu[f_idx_gpu[idx, max_win - nf : max_win]].float().div_(255.0)
            f_nxt = all_f_gpu[f_idx_gpu[idx, max_win + 1 - nf : max_win + 1]].float().div_(255.0)
            pa_cur = all_a_gpu[a_idx_gpu[idx, max_win - nf : max_win - 1]] if nf > 1 else None
            pa_nxt = all_a_gpu[a_idx_gpu[idx, max_win + 1 - nf : max_win]] if nf > 1 else None
            a_t = all_a_gpu[a_idx_gpu[idx, max_win - 1]]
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

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Shuffle deterministically across episodes so train/test probe aren't adjacent frames
            p_idx = torch.randperm(n_tot, generator=torch.Generator().manual_seed(1234))[:1500].to(device)
            zp = model.encode_seq(
                all_f_gpu[f_idx_gpu[p_idx, max_win - nf : max_win]].float().div_(255.0),
                all_a_gpu[a_idx_gpu[p_idx, max_win - nf : max_win - 1]] if nf > 1 else None,
            )
            r2_beh = ridge_probe_r2(zp[:1050], xb_gpu[p_idx[:1050]], zp[1050:], xb_gpu[p_idx[1050:]])

        scs, mined, lats = [], [], []
        for ep in range(30):
            env = MiniCraft3DEnv(map_size=12, max_steps=80, obs_size=64, seed=9000 + ep * 41)
            f_buf = [env.render_rgb(64, draw_minimap=False)] * nf
            a_buf = [0] * max(0, nf - 1)
            ep_sc = 0.0
            for _ in range(env.max_steps):
                ft = torch.from_numpy(np.stack(f_buf)).permute(0, 3, 1, 2).unsqueeze(0).float().to(device) / 255.0
                at_hist = torch.tensor([a_buf], dtype=torch.long, device=device) if nf > 1 else None
                tp0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z0 = model.encode_seq(ft, at_hist)
                    z_rep = z0.expand(8, -1)
                    aa = torch.arange(8, device=device)
                    zn = F.layer_norm(z_rep + model.pred(torch.cat([z_rep, model.action_emb(aa)], dim=-1)), (256,))
                    q = model.rew(torch.cat([z_rep, model.action_emb(aa)], dim=-1)).squeeze(-1).float() + 0.94 * model.val(zn).squeeze(-1).float()
                    act = int(q.argmax().item())
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - tp0) * 1000.0)
                res = env.step(act)
                ep_sc += float(res.reward)
                f_buf = f_buf[1:] + [env.render_rgb(64, draw_minimap=False)]
                if nf > 1:
                    a_buf = a_buf[1:] + [act]
                if res.done:
                    break
            scs.append(ep_sc)
            mined.append(env.wood_mined + env.diamond_mined)
        arr = np.array(scs, dtype=np.float64)
        rec = {
            **c,
            "train_time_s": round(train_s, 1),
            "behind_camera_ore_probe_r2_shuffled": r2_beh,
            "mean_score": round(float(arr.mean()), 2),
            "score_ci95": round(bootstrap_ci95(arr), 2),
            "mean_mined": round(float(np.mean(mined)), 2),
            "peak_mined": int(np.max(mined)),
            "ms_per_step": round(float(np.mean(lats)), 2),
            "fps": round(1000.0 / max(0.05, float(np.mean(lats))), 1),
        }
        results.append(rec)
        print(f"[WaveD-2 {c['tag']:18s}] {json.dumps(rec)}", flush=True)
        state["gru_horizon_minicraft"] = results
        _save_json(out_path, state)


# ---------------------------------------------------------------------------
# 3. Fair Tuned FlowDiff-WM (16.7M) on Exact S-00-s2 2048 Protocol
# ---------------------------------------------------------------------------
def run_fair_flowdiff_2048(device: torch.device, out_path: Path, state: Dict) -> None:
    print("[WaveD-3] Fair FlowDiff-WM (16.7M) sweep on exact S-00-s2 2048 protocol...", flush=True)
    data = collect_2048_data(n_transitions=28000, seed=42)
    x_gpu = data["x_u8"].to(device)
    a_gpu = data["a"].to(device)
    v_gpu = data["v"].to(device)
    exp_gpu = data["is_expert"].to(device)
    n = x_gpu.shape[0]
    steps = 3200
    a4 = torch.arange(4, device=device)

    configs = [
        {"tag": "flow_old_lr3e4", "lr": 3e-4, "wu": 0.0, "wd": 1e-4, "betas": (0.9, 0.999)},
        {"tag": "flow_tuned_lr4e4", "lr": 4e-4, "wu": 0.10, "wd": 1e-2, "betas": (0.9, 0.95)},
        {"tag": "flow_tuned_lr8e4", "lr": 8e-4, "wu": 0.10, "wd": 5e-2, "betas": (0.9, 0.95)},
    ]
    results: List[Dict] = []
    for c in configs:
        torch.manual_seed(42)
        np.random.seed(42)
        flow = FlowDiffusionWorldModel(num_actions=4, base_c=96, cond_dim=256).to(device).train()
        f_heads = PixelControlHeads(num_actions=4, goal_conditioned=False).to(device).train()
        params = list(flow.parameters()) + list(f_heads.parameters())
        opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["wd"], betas=c["betas"])
        sched = make_scheduler(opt, steps, c["wu"])
        t0 = time.perf_counter()
        nan_flag = False
        for _ in range(steps):
            idx = torch.randint(0, n, (128,), device=device)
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
                loss_p = F.cross_entropy(pl[is_e].float(), act[is_e]) if is_e.any() else loss_v * 0.0
                loss = loss_f + 0.5 * loss_v + 0.5 * loss_p
            if not torch.isfinite(loss):
                nan_flag = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        train_s = time.perf_counter() - t0
        flow.eval()
        f_heads.eval()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x0_t = x_gpu[:128, 0].float().div_(255.0)
            x1_t = x_gpu[:128, 1].float().div_(255.0)
            xp_t = flow.sample_next(x0_t, a_gpu[:128, 0], num_steps=4)
            psnr_f = float(-10.0 * np.log10(max(1e-7, F.mse_loss(xp_t.float(), x1_t.float()).item())))

        depth_scores = {}
        for d in [2, 3]:
            ng = 15 if d == 2 else 10
            scores, tiles, lats = [], [], []
            for g in range(ng):
                env = Game2048Env(seed=10000 + g)
                for _ in range(600):
                    legal = env.legal_actions()
                    if not legal:
                        break
                    xt = to_tensor_img(Game2048Env.render_rgb(env.board, size=64, show_text=True)).unsqueeze(0).to(device)
                    torch.cuda.synchronize()
                    tp0 = time.perf_counter()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, pol_l = f_heads(xt)
                        pol_lp = F.log_softmax(pol_l[0].float(), dim=-1)
                        x1_b = flow.sample_next(xt.expand(4, -1, -1, -1), a4, num_steps=4)
                        x2_b = flow.sample_next(x1_b.repeat_interleave(4, 0), a4.repeat(4), num_steps=4)
                        if d == 2:
                            v2, _ = f_heads(x2_b)
                            q = v2.float().view(4, 4).max(1).values
                        else:
                            x3_b = flow.sample_next(x2_b.repeat_interleave(4, 0), a4.repeat(16), num_steps=4)
                            v3, _ = f_heads(x3_b)
                            q = v3.float().view(4, 16).max(1).values
                        comb = 0.85 * q + 0.65 * pol_lp
                        mask = torch.full((4,), -1e9, device=device)
                        mask[legal] = 0.0
                        act = int((comb + mask).argmax().item())
                    torch.cuda.synchronize()
                    lats.append((time.perf_counter() - tp0) * 1000.0)
                    _, _, done, _ = env.step(act)
                    if done:
                        break
                scores.append(env.score)
                tiles.append(int(env.board.max()))
            arr = np.array(scores, dtype=np.float64)
            depth_scores[f"d{d}"] = {
                "n_games": ng,
                "avg_score": round(float(arr.mean()), 1),
                "ci95": round(bootstrap_ci95(arr), 1),
                "peak_score": int(arr.max()),
                "pct_512": round(100.0 * float(np.mean(np.array(tiles) >= 512)), 1),
                "ms_per_step": round(float(np.mean(lats)), 2),
                "fps": round(1000.0 / max(1e-3, float(np.mean(lats))), 1),
            }

        rec = {
            **c,
            "betas": list(c["betas"]),
            "params_m": round(sum(p.numel() for p in flow.parameters()) / 1e6, 2),
            "train_time_s": round(train_s, 1),
            "nan_diverged": nan_flag,
            "step1_psnr_db": round(psnr_f, 2),
            **depth_scores,
        }
        results.append(rec)
        print(f"[WaveD-3 {c['tag']:18s}] {json.dumps(rec)}", flush=True)
        state["fair_flowdiff_2048"] = results
        _save_json(out_path, state)
        del flow, f_heads
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=str, default="benchmarks/sweep_fair_flowdiff_and_readout.json")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out_json)
    state: Dict = {"sweep": "WaveD_fairness_and_mechanisms"}
    run_readout_head_breakout(device, out_path, state)
    run_gru_horizon_minicraft(device, out_path, state)
    run_fair_flowdiff_2048(device, out_path, state)
    print("[WaveD] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
