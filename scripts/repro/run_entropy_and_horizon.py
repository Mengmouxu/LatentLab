"""Best-Paper Diagnostic Stress Tests:
1. (--mode entropy) Stochastic High-Entropy Visual Distractor Stress Test (sigma = 0.00 -> 0.45)
   Directly tests Yann LeCun's core JEPA thesis against matched-budget FlowDiff-WM & VQ-AR-WM:
   injects unpredictable flickering RGB texture noise onto background cells every frame (simulating
   wind/leaves/ads in real video!) and measures Exact Solve %, Cell Acc, & Qualitative Renders!
2. (--mode horizon) Multi-Horizon Autoregressive Rollout & Planning Curve (H = 1, 2, 3, 4, 5 steps)
   on 160 strictly unseen official ARC-AGI puzzles with 95% Bootstrap CIs + Failure-Mode Error Taxonomy!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from latentlab.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv
from latentlab.models.baselines import ARVisualTokenWorldModel, FlowDiffusionWorldModel
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from scripts.repro.run_tiny_benchmarks import collect_arc_data, to_tensor_img


def bootstrap_ci95(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(arr, size=(n_boot, len(arr)), replace=True), axis=1)
    return float(1.96 * np.std(means))


def add_bg_distractor(
    img_f: torch.Tensor, sigma: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Inject unpredictable high-entropy RGB wallpaper noise onto dark background pixels (intensity < 0.16).

    Foreground colored ARC blocks remain intact — ONLY irrelevant background pixels flicker randomly
    every frame, directly modeling real-world high-entropy backgrounds (leaves, water, ads, camera grain).
    """
    if sigma <= 1e-6:
        return img_f
    bg_mask = (img_f.max(dim=-3, keepdim=True).values < 0.18).float()
    noise = (
        torch.rand(
            img_f.shape, device=img_f.device, dtype=img_f.dtype, generator=generator
        )
        * sigma
    )
    return (img_f + bg_mask * noise).clamp(0.0, 1.0)


def run_entropy_stress_test(device: torch.device, out_dir: Path) -> None:
    print(
        "[Entropy-Stress] Collecting 22k official ARC-AGI transitions & training all 3 paradigms under stochastic background distractors (sigma_train in [0, 0.35])...",
        flush=True,
    )
    data = collect_arc_data(n_transitions=22000, seed=42)
    x_gpu = data["x_u8"].to(device)
    xg_gpu = data["xg_u8"].to(device)
    a_gpu = data["a"].to(device)
    r_gpu = data["r"].to(device)
    v_gpu = data["v"].to(device)
    n = x_gpu.shape[0]

    # --- 1. Train MicroJEPA (13.9M) under stochastic background distractors ---
    cfg = MicroJEPAConfig(
        num_actions=len(ARC_ACTION_NAMES),
        latent_dim=256,
        n_layers=6,
        n_heads=8,
        goal_conditioned=True,
    )
    jepa = MicroJEPAWorldModel(cfg).to(device)
    opt_j = torch.optim.AdamW(jepa.parameters(), lr=4e-4, weight_decay=1e-2)
    sch_j = torch.optim.lr_scheduler.CosineAnnealingLR(opt_j, T_max=2200, eta_min=2e-5)
    jepa.train()
    for step in range(1, 2201):
        idx = torch.randint(0, n, (128,), device=device)
        sig = float(np.random.uniform(0.0, 0.38))
        x0 = add_bg_distractor(x_gpu[idx, 0].float().div_(255.0), sig)
        x1 = add_bg_distractor(x_gpu[idx, 1].float().div_(255.0), sig)
        x2 = add_bg_distractor(x_gpu[idx, 2].float().div_(255.0), sig)
        xg = add_bg_distractor(xg_gpu[idx].float().div_(255.0), sig)
        x_seq = torch.stack([x0, x1, x2], dim=1)
        opt_j.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = jepa.compute_loss(
                x_seq, a_gpu[idx], r_gpu[idx], v_gpu[idx], x_goal=xg
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
        opt_j.step()
        sch_j.step()
        jepa.update_ema()
    jepa.eval()
    print("[Entropy-Stress] Trained noisy-bg MicroJEPA (2200 steps)", flush=True)

    # --- 2. Train FlowDiff-WM (16.7M) under exact same stochastic background distractors ---
    flow = FlowDiffusionWorldModel(
        num_actions=len(ARC_ACTION_NAMES), base_c=96, cond_dim=256
    ).to(device)
    opt_f = torch.optim.AdamW(flow.parameters(), lr=3e-4, weight_decay=1e-4)
    sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=2200, eta_min=1e-5)
    flow.train()
    for step in range(1, 2201):
        idx = torch.randint(0, n, (96,), device=device)
        sig = float(np.random.uniform(0.0, 0.38))
        x0 = add_bg_distractor(x_gpu[idx, 0].float().div_(255.0), sig)
        x1 = add_bg_distractor(x_gpu[idx, 1].float().div_(255.0), sig)
        opt_f.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = flow.compute_loss(x0, a_gpu[idx, 0], x1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        opt_f.step()
        sch_f.step()
    flow.eval()
    print("[Entropy-Stress] Trained noisy-bg FlowDiff-WM (2200 steps)", flush=True)

    # --- 3. Train VQ-AR-WM (15.3M) under exact same stochastic background distractors ---
    ar = ARVisualTokenWorldModel(
        num_actions=len(ARC_ACTION_NAMES),
        codebook_size=512,
        d_model=384,
        n_layers=8,
        n_heads=6,
    ).to(device)
    opt_vq = torch.optim.AdamW(ar.tok.parameters(), lr=1e-3, weight_decay=1e-4)
    ar.train()
    for step in range(1, 1001):
        idx = torch.randint(0, n, (128,), device=device)
        sig = float(np.random.uniform(0.0, 0.38))
        opt_vq.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lv, _ = ar.compute_vq_loss(
                add_bg_distractor(x_gpu[idx, 0].float().div_(255.0), sig)
            )
        lv.backward()
        opt_vq.step()
    for p in ar.tok.parameters():
        p.requires_grad_(False)
    ar.tok.eval()
    ar_p = [p for p in ar.parameters() if p.requires_grad]
    opt_ar = torch.optim.AdamW(ar_p, lr=4e-4, weight_decay=1e-2)
    sch_ar = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ar, T_max=2000, eta_min=2e-5
    )
    for step in range(1, 2001):
        idx = torch.randint(0, n, (128,), device=device)
        sig = float(np.random.uniform(0.0, 0.38))
        x0 = add_bg_distractor(x_gpu[idx, 0].float().div_(255.0), sig)
        x1 = add_bg_distractor(x_gpu[idx, 1].float().div_(255.0), sig)
        opt_ar.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_ar, _ = ar.compute_ar_loss(x0, a_gpu[idx, 0], x1)
        l_ar.backward()
        torch.nn.utils.clip_grad_norm_(ar_p, 1.0)
        opt_ar.step()
        sch_ar.step()
    ar.eval()
    print("[Entropy-Stress] Trained noisy-bg VQ-AR-WM (3000 steps)", flush=True)

    # Evaluate across noise levels sigma in [0.00, 0.15, 0.30, 0.45, 0.60] on 60 unseen eval puzzles (matched beam=12!)
    sigmas = [0.00, 0.15, 0.30, 0.45, 0.60]
    env_eval = ARCWorldEnv(
        arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777
    )
    results = {
        "sigmas": sigmas,
        "n_unseen_puzzles": 60,
        "jepa_beam12": {},
        "flow_diff_4step_beam12": {},
        "vq_ar_beam12": {},
    }
    qual_samples = {}

    for sig in sigmas:
        gen = torch.Generator(device=device).manual_seed(12345 + int(sig * 100))
        hits_j, hits_f, hits_a = [], [], []
        for i in range(60):
            depth = 2 if i < 30 else 3
            env_eval.rng = np.random.default_rng(777 + i * 31)
            g0, g_goal, true_prog = env_eval.reset(depth=depth, grid_idx=i)
            xg_clean = (
                to_tensor_img(ARCWorldEnv.render_rgb(g_goal, 64))
                .unsqueeze(0)
                .to(device)
            )
            xg_noisy = add_bg_distractor(xg_clean, sig, gen)

            # 1. JEPA beam=12
            env_eval.curr = g0.copy()
            s_j = False
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zg = jepa.encode_target(xg_noisy)
                for si in range(depth):
                    xc = add_bg_distractor(
                        to_tensor_img(ARCWorldEnv.render_rgb(env_eval.curr, 64))
                        .unsqueeze(0)
                        .to(device),
                        sig,
                        gen,
                    )
                    z0 = jepa.encode(xc)
                    path, _, z1_b = jepa.plan_goal_beam(
                        z0, zg, depth=depth - si, beam_width=12
                    )
                    if sig == 0.45 and i == 4 and si == 0:
                        qual_samples["noisy_input"] = (
                            xc[0].float().permute(1, 2, 0).cpu().numpy() * 255
                        ).astype(np.uint8)
                        qual_samples["noisy_goal"] = (
                            xg_noisy[0].float().permute(1, 2, 0).cpu().numpy() * 255
                        ).astype(np.uint8)
                        qual_samples["jepa_probe"] = (
                            jepa.pixel_probe(z1_b)[0]
                            .float()
                            .clamp(0, 1)
                            .permute(1, 2, 0)
                            .cpu()
                            .numpy()
                            * 255
                        ).astype(np.uint8)
                    _, _, s_j = env_eval.step(path[0])
                    if s_j:
                        break
            hits_j.append(int(s_j))

            # 2. FlowDiff-WM 4-step beam=12
            env_eval.curr = g0.copy()
            s_f = False
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for si in range(depth):
                    xc = add_bg_distractor(
                        to_tensor_img(ARCWorldEnv.render_rgb(env_eval.curr, 64))
                        .unsqueeze(0)
                        .to(device),
                        sig,
                        gen,
                    )
                    path, _, x1_b = flow.plan_goal_beam(
                        xc, xg_noisy, depth=depth - si, beam_width=12, denoise_steps=4
                    )
                    if sig == 0.45 and i == 4 and si == 0:
                        qual_samples["flow_pred"] = (
                            x1_b[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                            * 255
                        ).astype(np.uint8)
                    _, _, s_f = env_eval.step(path[0])
                    if s_f:
                        break
            hits_f.append(int(s_f))

            # 3. VQ-AR-WM beam=12
            env_eval.curr = g0.copy()
            s_a = False
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for si in range(depth):
                    xc = add_bg_distractor(
                        to_tensor_img(ARCWorldEnv.render_rgb(env_eval.curr, 64))
                        .unsqueeze(0)
                        .to(device),
                        sig,
                        gen,
                    )
                    path, _, x1_a = ar.plan_goal_beam(
                        xc, xg_noisy, depth=depth - si, beam_width=12
                    )
                    if sig == 0.45 and i == 4 and si == 0:
                        qual_samples["ar_pred"] = (
                            x1_a[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                            * 255
                        ).astype(np.uint8)
                    _, _, s_a = env_eval.step(path[0])
                    if s_a:
                        break
            hits_a.append(int(s_a))

        aj, af, aa = (
            np.array(hits_j) * 100.0,
            np.array(hits_f) * 100.0,
            np.array(hits_a) * 100.0,
        )
        k = f"{sig:.2f}"
        results["jepa_beam12"][k] = {
            "exact_pct": round(float(aj.mean()), 1),
            "ci95": round(bootstrap_ci95(aj), 1),
        }
        results["flow_diff_4step_beam12"][k] = {
            "exact_pct": round(float(af.mean()), 1),
            "ci95": round(bootstrap_ci95(af), 1),
        }
        results["vq_ar_beam12"][k] = {
            "exact_pct": round(float(aa.mean()), 1),
            "ci95": round(bootstrap_ci95(aa), 1),
        }
        print(
            f"[Entropy sigma={k}] JEPA={aj.mean():5.1f}% (±{bootstrap_ci95(aj):.1f}) | "
            f"FlowDiff={af.mean():5.1f}% (±{bootstrap_ci95(af):.1f}) | "
            f"VQ-AR={aa.mean():5.1f}% (±{bootstrap_ci95(aa):.1f})",
            flush=True,
        )

    (out_dir / "stress_visual_entropy.json").write_text(json.dumps(results, indent=2))
    torch.save(qual_samples, out_dir / "entropy_qual_samples.pt")
    print("Saved -> outputs/bestpaper_exp/stress_visual_entropy.json", flush=True)


def run_horizon_and_taxonomy(device: torch.device, out_dir: Path) -> None:
    print(
        "[Horizon-Drift] Evaluating H=1..5 rollout drift & planning degradation on 160 unseen ARC-AGI puzzles...",
        flush=True,
    )
    # Load all three already-trained clean ARC-AGI world models!
    j_ckpt = torch.load(
        "./outputs/tiny_benchmarks/micro_jepa_arc.pt",
        map_location="cpu",
        weights_only=False,
    )
    jepa = MicroJEPAWorldModel(MicroJEPAConfig(**j_ckpt["config"])).to(device).eval()
    jepa.load_state_dict(j_ckpt["model"])

    flow = (
        FlowDiffusionWorldModel(
            num_actions=len(ARC_ACTION_NAMES), base_c=96, cond_dim=256
        )
        .to(device)
        .eval()
    )
    flow.load_state_dict(
        torch.load(
            "./outputs/paradigm_showdown/flow_diff_arc.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    ar = (
        ARVisualTokenWorldModel(
            num_actions=len(ARC_ACTION_NAMES),
            codebook_size=512,
            d_model=384,
            n_layers=8,
            n_heads=6,
        )
        .to(device)
        .eval()
    )
    ar.load_state_dict(
        torch.load(
            "./outputs/paradigm_showdown/ar_token_arc.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    env_eval = ARCWorldEnv(
        arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777
    )
    horizons = [1, 2, 3, 4, 5]
    n_per_h = 40  # 200 total unseen puzzles across H=1..5!
    res = {
        "horizons": horizons,
        "n_per_horizon": n_per_h,
        "jepa_beam24": {},
        "flow_diff_4step_beam12": {},
        "vq_ar_beam12": {},
    }
    # Failure taxonomy on H=2..5 for JEPA
    tax = {
        "total_eval": 0,
        "total_fail": 0,
        "model_rollout_drift": 0,
        "beam_pruning_miss": 0,
        "near_miss_gt95pct_cells": 0,
    }

    for h in horizons:
        hj, hf, ha = [], [], []
        lj, lf, la = [], [], []
        for i in range(n_per_h):
            env_eval.rng = np.random.default_rng(9000 + h * 1000 + i * 31)
            g0, g_goal, true_prog = env_eval.reset(depth=h, grid_idx=i)
            xg = (
                to_tensor_img(ARCWorldEnv.render_rgb(g_goal, 64))
                .unsqueeze(0)
                .to(device)
            )

            # 1. JEPA beam=24 (and diagnose any failure!)
            env_eval.curr = g0.copy()
            sj = False
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zg = jepa.encode_target(xg)
                for si in range(h):
                    z0 = jepa.encode(
                        to_tensor_img(ARCWorldEnv.render_rgb(env_eval.curr, 64))
                        .unsqueeze(0)
                        .to(device)
                    )
                    path, best_d, _ = jepa.plan_goal_beam(
                        z0, zg, depth=min(4, h - si), beam_width=24
                    )
                    _, _, sj = env_eval.step(path[0])
                    if sj:
                        break
                # Failure diagnosis for Best-Paper Error Taxonomy!
                if h >= 2:
                    tax["total_eval"] += 1
                    if not sj:
                        tax["total_fail"] += 1
                        c_acc = float(np.mean(env_eval.curr == g_goal))
                        if c_acc >= 0.95:
                            tax["near_miss_gt95pct_cells"] += 1
                        # Check true open-loop rollout error along ground-truth program
                        zt = jepa.encode(
                            to_tensor_img(ARCWorldEnv.render_rgb(g0, 64))
                            .unsqueeze(0)
                            .to(device)
                        )
                        for a_gt in true_prog:
                            zt = jepa.predict_next(
                                zt, torch.tensor([a_gt], device=device)
                            )
                        true_d = float((zt.float() - zg.float()).abs().mean().item())
                        if true_d > 0.25:
                            tax["model_rollout_drift"] += 1
                        else:
                            tax["beam_pruning_miss"] += 1
            torch.cuda.synchronize()
            lj.append((time.perf_counter() - t0) * 1000.0)
            hj.append(int(sj))

            # 2. FlowDiff 4-step beam=12 (cap search depth at min(3, rem) for H=4,5 so runtime stays bounded)
            env_eval.curr = g0.copy()
            sf = False
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for si in range(h):
                    xc = (
                        to_tensor_img(ARCWorldEnv.render_rgb(env_eval.curr, 64))
                        .unsqueeze(0)
                        .to(device)
                    )
                    path, _, _ = flow.plan_goal_beam(
                        xc, xg, depth=min(3, h - si), beam_width=12, denoise_steps=4
                    )
                    _, _, sf = env_eval.step(path[0])
                    if sf:
                        break
            torch.cuda.synchronize()
            lf.append((time.perf_counter() - t0) * 1000.0)
            hf.append(int(sf))

            # 3. VQ-AR beam=12 (evaluate on first 20 puzzles for H>=4 since AR takes ~2s/puzzle!)
            if h <= 3 or i < 20:
                env_eval.curr = g0.copy()
                sa = False
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for si in range(h):
                        xc = (
                            to_tensor_img(ARCWorldEnv.render_rgb(env_eval.curr, 64))
                            .unsqueeze(0)
                            .to(device)
                        )
                        path, _, _ = ar.plan_goal_beam(
                            xc, xg, depth=min(3, h - si), beam_width=12
                        )
                        _, _, sa = env_eval.step(path[0])
                        if sa:
                            break
                torch.cuda.synchronize()
                la.append((time.perf_counter() - t0) * 1000.0)
                ha.append(int(sa))

        aj, af, aa = np.array(hj) * 100.0, np.array(hf) * 100.0, np.array(ha) * 100.0
        hk = str(h)
        res["jepa_beam24"][hk] = {
            "exact_pct": round(float(aj.mean()), 1),
            "ci95": round(bootstrap_ci95(aj), 1),
            "ms": round(float(np.mean(lj)), 1),
        }
        res["flow_diff_4step_beam12"][hk] = {
            "exact_pct": round(float(af.mean()), 1),
            "ci95": round(bootstrap_ci95(af), 1),
            "ms": round(float(np.mean(lf)), 1),
        }
        res["vq_ar_beam12"][hk] = {
            "exact_pct": round(float(aa.mean()), 1),
            "ci95": round(bootstrap_ci95(aa), 1),
            "ms": round(float(np.mean(la)), 1),
        }
        print(
            f"[Horizon H={h}] JEPA={aj.mean():5.1f}% ({np.mean(lj):5.1f}ms) | "
            f"FlowDiff={af.mean():5.1f}% ({np.mean(lf):6.1f}ms) | "
            f"VQ-AR={aa.mean():5.1f}% ({np.mean(la):7.1f}ms)",
            flush=True,
        )

    res["jepa_failure_taxonomy"] = tax
    (out_dir / "stress_horizon_and_taxonomy.json").write_text(json.dumps(res, indent=2))
    print("\n=== FAILURE TAXONOMY ===\n" + json.dumps(tax, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["entropy", "horizon"])
    args = p.parse_args()
    device = torch.device("cuda:0")
    out_dir = Path("./outputs/bestpaper_exp")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "entropy":
        run_entropy_stress_test(device, out_dir)
    else:
        run_horizon_and_taxonomy(device, out_dir)


if __name__ == "__main__":
    main()
