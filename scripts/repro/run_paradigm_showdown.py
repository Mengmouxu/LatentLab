"""Controlled Same-Data Same-Budget (~14M) Paradigm Showdown on Official ARC-AGI:
  - GPU 0: FlowDiffusionWorldModel (~14M Rectified Flow Pixel Diffusion WM)
  - GPU 1: ARVisualTokenWorldModel (~14M VQ-Tokenizer + KV-Cached Causal GPT WM)
  - GPU 2: MicroJEPA (~13.5M Anti-Collapse Latent Predictive WM — Scaling & Latency Sweep)

All three models use the EXACT SAME 22,000 official ARC-AGI training transitions and are
evaluated closed-loop on the EXACT SAME 80 strictly unseen official ARC-AGI evaluation/ grids.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from latentlab.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv
from latentlab.models.baselines import ARVisualTokenWorldModel, FlowDiffusionWorldModel
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from scripts.repro.run_tiny_benchmarks import collect_arc_data, to_tensor_img


def eval_arc_model(model, mode: str, device: torch.device, n_puzzles: int = 80, beam_width: int = 12, denoise_steps: int = 4) -> Dict:
    env_eval = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777)
    solved_cnt = 0
    cell_accs = []
    puzzle_ms = []
    step1_ms = []
    psnr_list = []

    # Warmup GPU kernels
    dummy_x = torch.rand(1, 3, 64, 64, device=device)
    dummy_a = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if mode == "flow":
            _ = model.sample_next(dummy_x, dummy_a, num_steps=denoise_steps)
        elif mode == "ar":
            t0_d, _, _ = model.tok.encode_indices(dummy_x)
            _ = model.generate_next_tokens(t0_d, dummy_a)
        else:
            z0_d = model.encode(dummy_x)
            _ = model.predict_next(z0_d, dummy_a)
    torch.cuda.synchronize()

    for i in range(n_puzzles):
        depth = 2 if i < n_puzzles // 2 else 3
        env_eval.rng = np.random.default_rng(777 + i * 31)
        g0, g_goal, true_prog = env_eval.reset(depth=depth, grid_idx=i)
        goal64 = ARCWorldEnv.render_rgb(g_goal, size=64)
        x_goal = to_tensor_img(goal64).unsqueeze(0).to(device)

        # Measure 1-step imagination latency & visual PSNR on true first action
        cur64_0 = ARCWorldEnv.render_rgb(g0, size=64)
        x0 = to_tensor_img(cur64_0).unsqueeze(0).to(device)
        true_next_g = ARCWorldEnv.render_rgb(
            ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10).step(true_prog[0])[0]
            if False
            else __import__("latentlab.envs.arc_agi", fromlist=["apply_arc_primitive"]).apply_arc_primitive(g0, true_prog[0]),
            size=64,
        )
        x_true1 = to_tensor_img(true_next_g).unsqueeze(0).to(device)
        a_true0 = torch.tensor([true_prog[0]], device=device)

        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode == "flow":
                x_pred1 = model.sample_next(x0, a_true0, num_steps=denoise_steps)
            elif mode == "ar":
                t_c, _, _ = model.tok.encode_indices(x0)
                t_n = model.generate_next_tokens(t_c, a_true0)
                x_pred1 = model.tok.decode_indices(t_n)
            else:
                z0_s = model.encode(x0)
                z1_s = model.predict_next(z0_s, a_true0)
                x_pred1 = model.pixel_probe(z1_s)
        torch.cuda.synchronize()
        step1_ms.append((time.perf_counter() - ts0) * 1000.0)
        mse = F.mse_loss(x_pred1.float(), x_true1.float()).item()
        psnr_list.append(float(-10.0 * np.log10(max(1e-7, mse))))

        # Closed-loop multi-step beam search planning
        torch.cuda.synchronize()
        tp0 = time.perf_counter()
        solved = False
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode == "jepa":
                z_goal = model.encode_target(x_goal)
            for step_i in range(depth):
                cur64 = ARCWorldEnv.render_rgb(env_eval.curr, size=64)
                xc = to_tensor_img(cur64).unsqueeze(0).to(device)
                rem = depth - step_i
                if mode == "flow":
                    path, _, _ = model.plan_goal_beam(xc, x_goal, depth=rem, beam_width=beam_width, denoise_steps=denoise_steps)
                elif mode == "ar":
                    path, _, _ = model.plan_goal_beam(xc, x_goal, depth=rem, beam_width=beam_width)
                else:
                    zc = model.encode(xc)
                    path, _, _ = model.plan_goal_beam(zc, z_goal, depth=rem, beam_width=beam_width)
                _, _, solved = env_eval.step(path[0])
                if solved:
                    break
        torch.cuda.synchronize()
        puzzle_ms.append((time.perf_counter() - tp0) * 1000.0)
        solved_cnt += int(solved)
        cell_accs.append(float(np.mean(env_eval.curr == g_goal)))

    # Measure batch=64 parallel imagination latency (key metric for range search!)
    xb64 = torch.rand(64, 3, 64, 64, device=device)
    ab64 = torch.randint(0, len(ARC_ACTION_NAMES), (64,), device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if mode == "jepa":
            zb64 = model.encode(xb64)
        elif mode == "ar":
            tb64, _, _ = model.tok.encode_indices(xb64)
    torch.cuda.synchronize()
    tb0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            if mode == "flow":
                _ = model.sample_next(xb64, ab64, num_steps=denoise_steps)
            elif mode == "ar":
                _ = model.generate_next_tokens(tb64, ab64)
            else:
                _ = model.predict_next(zb64, ab64)
    torch.cuda.synchronize()
    batch64_ms = (time.perf_counter() - tb0) * 1000.0 / 5.0

    return {
        "exact_solve_pct": round(100.0 * solved_cnt / n_puzzles, 1),
        "avg_cell_acc_pct": round(100.0 * float(np.mean(cell_accs)), 1),
        "step1_imagination_ms": round(float(np.mean(step1_ms)), 3),
        "batch64_parallel_ms": round(batch64_ms, 2),
        "puzzle_plan_ms": round(float(np.mean(puzzle_ms)), 2),
        "imagination_psnr_db": round(float(np.mean(psnr_list)), 2),
        "beam_width": beam_width,
        "denoise_steps": denoise_steps if mode == "flow" else None,
    }


def run_flow_diffusion(device: torch.device, out_dir: Path) -> None:
    data = collect_arc_data(n_transitions=22000, seed=42)
    model = FlowDiffusionWorldModel(num_actions=len(ARC_ACTION_NAMES), base_c=96, cond_dim=256).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[FlowDiff-WM] Params: {n_p:.1f}M | Training 3200 steps on 22k official ARC-AGI transitions...", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3200, eta_min=1e-5)
    x_gpu = data["x_u8"].to(device)
    a_gpu = data["a"].to(device)
    n = x_gpu.shape[0]
    t0 = time.perf_counter()

    model.train()
    for step in range(1, 3201):
        idx = torch.randint(0, n, (128,), device=device)
        x0 = x_gpu[idx, 0].float().div_(255.0)
        x1 = x_gpu[idx, 1].float().div_(255.0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, m = model.compute_loss(x0, a_gpu[idx, 0], x1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 800 == 0 or step == 1:
            print(f"[FlowDiff Step {step:4d}/3200] flow_mse={m['flow']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    model.eval()
    res = {
        "params_m": round(n_p, 2),
        "train_time_s": round(time.perf_counter() - t0, 1),
        "eval_4step_beam12": eval_arc_model(model, "flow", device, n_puzzles=80, beam_width=12, denoise_steps=4),
        "eval_8step_beam12": eval_arc_model(model, "flow", device, n_puzzles=80, beam_width=12, denoise_steps=8),
    }
    torch.save(model.state_dict(), out_dir / "flow_diff_arc.pt")
    (out_dir / "showdown_flow_diffusion.json").write_text(json.dumps(res, indent=2))
    print("\n=== [FLOW-DIFFUSION WM] SHOWDOWN REPORT ===\n" + json.dumps(res, indent=2), flush=True)


def run_ar_token(device: torch.device, out_dir: Path) -> None:
    data = collect_arc_data(n_transitions=22000, seed=42)
    model = ARVisualTokenWorldModel(num_actions=len(ARC_ACTION_NAMES), codebook_size=512, d_model=384, n_layers=8, n_heads=6).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[VQ-AR-WM] Params: {n_p:.1f}M | Stage 1: VQ-Tokenizer (1200 steps), Stage 2: Causal GPT (2800 steps)...", flush=True)

    x_gpu = data["x_u8"].to(device)
    a_gpu = data["a"].to(device)
    n = x_gpu.shape[0]
    t0 = time.perf_counter()

    # Stage 1: Train VQ-Tokenizer cleanly
    opt_vq = torch.optim.AdamW(model.tok.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for step in range(1, 1201):
        idx = torch.randint(0, n, (128,), device=device)
        x0 = x_gpu[idx, 0].float().div_(255.0)
        opt_vq.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, rec = model.compute_vq_loss(x0)
        loss.backward()
        opt_vq.step()
        if step % 600 == 0 or step == 1:
            print(f"[VQ-Tok Step {step:4d}/1200] rec_l1={rec:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Freeze tokenizer and train Causal GPT world model
    for p in model.tok.parameters():
        p.requires_grad_(False)
    model.tok.eval()

    gpt_params = [p for p in model.parameters() if p.requires_grad]
    opt_ar = torch.optim.AdamW(gpt_params, lr=4e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ar, T_max=2800, eta_min=2e-5)
    for step in range(1, 2801):
        idx = torch.randint(0, n, (128,), device=device)
        x0 = x_gpu[idx, 0].float().div_(255.0)
        x1 = x_gpu[idx, 1].float().div_(255.0)
        opt_ar.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, acc = model.compute_ar_loss(x0, a_gpu[idx, 0], x1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gpt_params, 1.0)
        opt_ar.step()
        sched.step()
        if step % 700 == 0 or step == 1:
            print(f"[AR-GPT Step {step:4d}/2800] ce={loss.item():.4f} tok_acc={acc*100:.1f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    model.eval()
    # Evaluate on 80 unseen ARC-AGI puzzles (exact same beam_width=12 for apples-to-apples comparison!)
    res = {
        "params_m": round(n_p, 2),
        "train_time_s": round(time.perf_counter() - t0, 1),
        "eval_beam12": eval_arc_model(model, "ar", device, n_puzzles=80, beam_width=12),
    }
    torch.save(model.state_dict(), out_dir / "ar_token_arc.pt")
    (out_dir / "showdown_ar_token.json").write_text(json.dumps(res, indent=2))
    print("\n=== [AR-VISUAL-TOKEN WM] SHOWDOWN REPORT ===\n" + json.dumps(res, indent=2), flush=True)


def run_jepa_scaling(device: torch.device, out_dir: Path) -> None:
    ckpt = torch.load("./outputs/tiny_benchmarks/micro_jepa_arc.pt", map_location="cpu", weights_only=False)
    cfg = MicroJEPAConfig(**ckpt["config"])
    model = MicroJEPAWorldModel(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    n_p = sum(p.numel() for p in model.parameters()) / 1e6

    res = {
        "params_m": round(n_p, 2),
        "eval_beam1_greedy": eval_arc_model(model, "jepa", device, n_puzzles=80, beam_width=1),
        "eval_beam4": eval_arc_model(model, "jepa", device, n_puzzles=80, beam_width=4),
        "eval_beam12": eval_arc_model(model, "jepa", device, n_puzzles=80, beam_width=12),
        "eval_beam24": eval_arc_model(model, "jepa", device, n_puzzles=80, beam_width=24),
        "eval_beam48": eval_arc_model(model, "jepa", device, n_puzzles=80, beam_width=48),
    }
    (out_dir / "showdown_jepa_scaling.json").write_text(json.dumps(res, indent=2))
    print("\n=== [JEPA SCALING & PARETO REPORT] ===\n" + json.dumps(res, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, choices=["flow_diffusion", "ar_token", "jepa_scaling"])
    p.add_argument("--out-dir", type=str, default="./outputs/paradigm_showdown")
    args = p.parse_args()
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model == "flow_diffusion":
        run_flow_diffusion(device, out_dir)
    elif args.model == "ar_token":
        run_ar_token(device, out_dir)
    else:
        run_jepa_scaling(device, out_dir)


if __name__ == "__main__":
    main()
