"""LatentBench-Robo v2.0 Community SFT Add-On: `LeWAM` (Flow-JEPA + Noise-Steered MPC) & `LeWM + SFT`.

Evaluates two key community JEPA/WAM architectures under the EXACT SAME locked `Robo-Std`
protocol as `benchmarks/v19_robo_v2_jepa_suite.json` (10 JEPA-tailored 3D MuJoCo tasks,
2,400 transitions/task, 128x128 Dual-Cam + 8D Proprio, 540 updates, 3 seeds `42, 123, 2026`):

  1. `lewam_flow_sft` (`Community Specialist · SFT`):
     LeWAM (`MinghaoFu/lewam`, arXiv:2610.12818) — 4-mode bidirectional Transformer
     (forward, backward, inverse dynamics + policy) + SIGReg (No-EMA) + 8-step Action Flow Matching.
  2. `lewam_steer_mpc_sft` (`Community Specialist · SFT`):
     Same trained LeWAM checkpoint with test-time Diffusion-Steering MPC in noise space
     (selecting the flow-matched candidate with minimal forward->inverse dynamics cycle error).
  3. `lewm_sigreg_sft` (`Community Specialist · SFT`):
     LeWorldModel (`lucas-maes/le-wm`) upgraded to `Robo-Std` with fair matched-budget Task SFT.

Merges with `benchmarks/v19_robo_v2_jepa_suite.json` (without modifying `v19`) into
`benchmarks/v20_robo_v2_with_lewam_sft.json` with explicit `Baseline` / `Specialist` / `Generalist *`
tags across all evaluated methods.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from latentlab.models.robo_v2_multitask import (
    LeWAMWorldActionModelV2,
    LeWMWithSFTV2,
    RoboV2Config,
)
from scripts.repro.run_v19_robo_v2_jepa_suite import RoboV2EnvClient, SEEDS_FULL

ADDON_MODELS = ("lewam_flow_sft", "lewam_steer_mpc_sft", "lewm_sigreg_sft")


def run_task_worker(task_key: str, gpu: int, mj_python: str, out_json: Path, quick: bool = False) -> None:
    from transformers import CLIPModel, CLIPTokenizer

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
    del clip

    # Exact deterministic seed=42 dataset matching v19!
    client = RoboV2EnvClient(mj_python=mj_python, task_key=task_key)
    print(f"[v20 LeWAM/LeWM | {task_key} | cuda:{gpu}] Collecting identical {n_target} Robo-Std transitions...", flush=True)
    ds = client.collect_dataset(n_target=n_target, seed=42, chunk_k=chunk_k)

    av_t = torch.from_numpy(np.transpose(ds["av"], (0, 3, 1, 2))).contiguous()
    wr_t = torch.from_numpy(np.transpose(ds["wr"], (0, 3, 1, 2))).contiguous()
    pr_t = torch.from_numpy(ds["pr"])
    act_t = torch.from_numpy(ds["act"])
    sub_t = torch.from_numpy(ds["sub"])
    ep_st, ep_ln = ds["ep_st"], ds["ep_ln"]
    g_av_t = torch.from_numpy(np.transpose(ds["g_av"], (0, 3, 1, 2))).to(device)
    g_wr_t = torch.from_numpy(np.transpose(ds["g_wr"], (0, 3, 1, 2))).to(device)
    g_pr_t = torch.from_numpy(ds["g_pr"]).to(device)

    def _sample_b(bs: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        ce = rng.integers(0, len(ep_st), size=bs)
        lens = ep_ln[ce]
        starts = ep_st[ce]
        max_t = np.maximum(1, lens - chunk_k - 1)
        t_off = (rng.random(bs) * max_t).astype(np.int64)
        i0 = starts + t_off
        i1 = starts + np.minimum(lens - 1, t_off + chunk_k)
        k_ar = np.arange(chunk_k)[None, :]
        a_idx = starts[:, None] + np.minimum(lens[:, None] - 1, t_off[:, None] + k_ar)
        pa_off = t_off[:, None] - chunk_k + k_ar
        pa_v = (pa_off >= 0).astype(np.float32)
        pa_idx = starts[:, None] + np.clip(pa_off, 0, lens[:, None] - 1)
        return {
            "i0": torch.from_numpy(i0),
            "i1": torch.from_numpy(i1),
            "a": act_t[a_idx],
            "pa": act_t[pa_idx] * torch.from_numpy(pa_v).unsqueeze(-1),
            "sub": sub_t[i0],
        }

    per_m_sr: Dict[str, List[float]] = {m: [] for m in ADDON_MODELS}
    per_m_prog: Dict[str, List[float]] = {m: [] for m in ADDON_MODELS}
    per_m_ood: Dict[str, List[float]] = {m: [] for m in ADDON_MODELS}
    per_m_safe: Dict[str, List[float]] = {m: [] for m in ADDON_MODELS}
    per_m_ms: Dict[str, List[float]] = {m: [] for m in ADDON_MODELS}

    cfg = RoboV2Config(action_dim=a_dim, chunk_steps=chunk_k, proprio_dim=8, embed_dim=256, text_dim=512, fiber_rank=16)

    try:
        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)

            # 1. LeWAM (End-to-End 4-Mode Bidirectional JEPA + SIGReg + Action Flow Matching)
            m_wam = LeWAMWorldActionModelV2(cfg).to(device)
            opt_wam = torch.optim.AdamW(m_wam.parameters(), lr=4e-4, weight_decay=1e-2)
            for _ in range(train_steps):
                b = _sample_b(96, rng)
                i0, i1 = b["i0"], b["i1"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = m_wam.compute_loss(
                        av_t[i0].to(device), wr_t[i0].to(device), pr_t[i0].to(device),
                        av_t[i1].to(device), wr_t[i1].to(device), pr_t[i1].to(device),
                        b["a"].to(device), te_tr[b["sub"].to(device)],
                    )
                opt_wam.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m_wam.parameters(), 2.0)
                opt_wam.step()
            m_wam.eval()

            # 2. LeWM + SFT (No-EMA 2-Term L_pred + SIGReg + Task SFT Actor)
            m_lewm = LeWMWithSFTV2(cfg).to(device)
            opt_lw = torch.optim.AdamW(m_lewm.parameters(), lr=4e-4, weight_decay=1e-2)
            for _ in range(train_steps):
                b = _sample_b(96, rng)
                i0, i1 = b["i0"], b["i1"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = m_lewm.compute_loss(
                        av_t[i0].to(device), wr_t[i0].to(device), pr_t[i0].to(device),
                        av_t[i1].to(device), wr_t[i1].to(device), pr_t[i1].to(device),
                        b["a"].to(device), b["pa"].to(device), te_tr[b["sub"].to(device)],
                    )
                opt_lw.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m_lewm.parameters(), 2.0)
                opt_lw.step()
            m_lewm.eval()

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

            per_m_ms["lewam_flow_sft"].append(_bench(lambda: m_wam.sample_chunk(av_d, wr_d, pr_d, te_tr[:1], ode_steps=8, noise_steer_candidates=1)))
            per_m_ms["lewam_steer_mpc_sft"].append(_bench(lambda: m_wam.sample_chunk(av_d, wr_d, pr_d, te_tr[:1], ode_steps=8, noise_steer_candidates=8)))
            per_m_ms["lewm_sigreg_sft"].append(_bench(lambda: m_lewm.act_chunk(av_d, wr_d, pr_d, pa_d, te_tr[:1])))

            def _eval_model(m_key: str, is_ood: bool, n_eps: int) -> Tuple[float, float, float]:
                ok_c, sf_c = 0, 0
                prog_sum = 0.0
                n_sub = 4 if task_key == "panda_bifurcate_antonym" else 1
                te_src = te_un if (is_ood and task_key == "panda_bifurcate_antonym") else te_tr
                for ep_i in range(n_eps):
                    sid = ep_i % n_sub
                    te = te_src[sid : sid + 1]
                    av_np, wr_np, pr_np = client.reset(is_ood=is_ood, seed=sd * 100 + ep_i * 13, subtask_id=sid)
                    prev_c = torch.zeros(1, chunk_k, a_dim, device=device)
                    st_cnt = 0
                    succ, haz, max_p = False, False, 0.0
                    while st_cnt < max_steps:
                        av_x = torch.from_numpy(np.transpose(av_np, (2, 0, 1))).unsqueeze(0).to(device)
                        wr_x = torch.from_numpy(np.transpose(wr_np, (2, 0, 1))).unsqueeze(0).to(device)
                        pr_x = torch.from_numpy(pr_np).unsqueeze(0).to(device)
                        with torch.no_grad():
                            if m_key == "lewam_flow_sft":
                                chunk = m_wam.sample_chunk(av_x, wr_x, pr_x, te, ode_steps=8, noise_steer_candidates=1)
                            elif m_key == "lewam_steer_mpc_sft":
                                chunk = m_wam.sample_chunk(av_x, wr_x, pr_x, te, ode_steps=8, noise_steer_candidates=8)
                            else:
                                chunk = m_lewm.act_chunk(av_x, wr_x, pr_x, prev_c, te)
                        prev_c = chunk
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
            for mk in ADDON_MODELS:
                sr_c, pr_c, sf_c = _eval_model(mk, is_ood=False, n_eps=n_clean_eps)
                sr_o, _, _ = _eval_model(mk, is_ood=True, n_eps=n_ood_eps)
                per_m_sr[mk].append(sr_c)
                per_m_prog[mk].append(pr_c)
                per_m_ood[mk].append(sr_o)
                per_m_safe[mk].append(sf_c)
                log_bits.append(f"{mk}={sr_c:.0f}%({sr_o:.0f}%o)")
            print(f"[v20 | {task_key} | sd={sd}] " + " | ".join(log_bits), flush=True)
    finally:
        client.close()

    summary: Dict[str, Any] = {}
    for mk in ADDON_MODELS:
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
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "methods": summary,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    print(f"[v20 DONE | {task_key} | {out['elapsed_sec']}s] -> {out_json}", flush=True)


def run_coordinator(mj_python: str, v19_json: Path, out_json: Path, quick: bool = False) -> None:
    t0 = time.perf_counter()
    n_gpus = max(1, torch.cuda.device_count())
    tmp_dir = Path("/tmp/latentbench_v20_lewam_addon")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    task_keys = [sp["key"] for sp in ROBO_V2_TASK_SPECS]
    shards: Dict[str, Path] = {tk: tmp_dir / f"shard_{tk}.json" for tk in task_keys}
    pending = [tk for tk in task_keys if quick or not shards[tk].exists()]
    for tk in task_keys:
        if tk not in pending:
            print(f"[v20 Coordinator] Reusing shard for {tk}: {shards[tk]}", flush=True)

    batches = [pending[i : i + n_gpus] for i in range(0, len(pending), n_gpus)]
    for batch in batches:
        procs = []
        for idx, tk in enumerate(batch):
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
                str(shards[tk]),
            ]
            if quick:
                cmd.append("--quick")
            print(f"[v20 Coordinator] Launching {tk} on cuda:{idx % n_gpus}...", flush=True)
            procs.append((tk, subprocess.Popen(cmd)))
        for tk, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"v20 worker failed for {tk} (rc={rc})")

    base_v19 = json.loads(v19_json.read_text())
    merged_tasks: Dict[str, Any] = {}
    for tk in task_keys:
        t_rec = dict(base_v19["tasks"][tk])
        methods = dict(t_rec["methods"])
        addon = json.loads(shards[tk].read_text())["methods"]
        methods.update(addon)
        t_rec["methods"] = methods
        merged_tasks[tk] = t_rec

    meta_table = {
        "flow_diffusion_v2": (
            "Flow-Diffusion (8-Step)",
            "baseline",
            "Baseline",
            "Non-JEPA SFT",
            "Non-JEPA 8-Step Rectified-Flow Action-Chunking Baseline",
            "WayneJin0918/LatentLab",
        ),
        "dino_wm_v2": (
            "DINO-WM * (Frozen DINOv2)",
            "generalist_pretrained",
            "Generalist *",
            "Pretrained ViT + SFT",
            "Generalist Visual WM (gaoyuezhou/dino_wm): Frozen facebook/dinov2-small Dual-Cam + 8D Proprio SFT",
            "gaoyuezhou/dino_wm",
        ),
        "lewam_flow_sft": (
            "LeWAM (Flow-JEPA)",
            "specialist",
            "Robo Specialist",
            "End-to-End JEPA+Flow SFT",
            "Robotics Specialist World-Action Model (MinghaoFu/lewam, arXiv:2610.12818): 4-Mode Bi-Transformer + SIGReg + Action Flow Matching",
            "MinghaoFu/lewam",
        ),
        "lewam_steer_mpc_sft": (
            "LeWAM (+Noise-Steer MPC)",
            "specialist",
            "Robo Specialist",
            "JEPA+Flow SFT + MPC",
            "Robotics Specialist World-Action Model (MinghaoFu/lewam) + Test-Time Noise-Space Diffusion-Steering MPC",
            "MinghaoFu/lewam",
        ),
        "lewm_sigreg_sft": (
            "LeWM * (SIGReg No-EMA)",
            "generalist",
            "Generalist *",
            "Scratch JEPA + SFT",
            "Generalist Pixel JEPA (lucas-maes/le-wm): No-EMA 2-Term L_pred + SIGReg + Matched-Budget SFT",
            "lucas-maes/le-wm",
        ),
        "latentlab_gru_jepa": (
            "LatentLab · HA-CALI + GRU *",
            "generalist",
            "Generalist *",
            "Scratch JEPA + SFT",
            "Generalist Cross-Domain JEPA (Robo/CUA/Gaming): 128px Dual-Cam + 8D Proprio + Causal GRU + HA-CALI",
            "WayneJin0918/LatentLab",
        ),
        "tdmpc2_v2": (
            "TD-MPC2 * (SimNorm MPPI)",
            "generalist",
            "Generalist *",
            "Generalist MBRL + SFT",
            "Generalist Continuous-Control WM (nicklashansen/tdmpc2): SimNorm + Symlog Reward/Q + MPPI",
            "nicklashansen/tdmpc2",
        ),
        "platonic_intact_zero": (
            "INTACT-Zero (Platonic Lang)",
            "specialist",
            "Robo Specialist",
            "Scratch JEPA + SFT",
            "Robotics Specialist Community Repro (vanwayplus/open_solved_jepa + zju3dv/SADL & INTACT-JEPA)",
            "vanwayplus/open_solved_jepa",
        ),
        "visual_intact_zero": (
            "INTACT-Zero (Visual Goal)",
            "specialist",
            "Robo Specialist",
            "Scratch JEPA + SFT",
            "Robotics Specialist Community Repro (Oracle Visual Goal Frame + SFT)",
            "vanwayplus/open_solved_jepa",
        ),
    }

    simple_keys = [s["key"] for s in ROBO_V2_TASK_SPECS if s["tier"] == "tier2_sim_simple"]
    hard_keys = [s["key"] for s in ROBO_V2_TASK_SPECS if s["tier"] == "tier3_sim_hard"]

    rows = []
    for mk, (d_name, scope, role_label, regime, prov, repo) in meta_table.items():
        s_sr = float(np.mean([merged_tasks[k]["methods"][mk]["sr_mean"] for k in simple_keys]))
        h_sr = float(np.mean([merged_tasks[k]["methods"][mk]["sr_mean"] for k in hard_keys]))
        acc = round(0.45 * s_sr + 0.55 * h_sr, 1)
        ood_sr = round(float(np.mean([merged_tasks[k]["methods"][mk]["ood_or_unseen_sr_mean"] for k in task_keys])), 1)
        safe = round(float(np.mean([merged_tasks[k]["methods"][mk]["safety_compliance_mean"] for k in task_keys])), 1)
        prog = round(float(np.mean([merged_tasks[k]["methods"][mk]["progress_mean"] for k in task_keys])), 1)
        std = round(float(np.mean([merged_tasks[k]["methods"][mk]["sr_std"] for k in task_keys])), 1)
        ms = round(float(np.mean([merged_tasks[k]["methods"][mk]["step_latency_ms"] for k in task_keys])), 2)
        spd = round(min(100.0, max(0.0, 100.0 * (math.log10(5000.0) - math.log10(max(0.5, ms))) / (math.log10(5000.0) - math.log10(0.5)))), 1)
        ood_ret = min(100.0, 100.0 * ood_sr / max(5.0, acc))
        rob = round(0.55 * ood_ret + 0.45 * safe, 1)
        overall = round(0.50 * acc + 0.20 * spd + 0.20 * rob + 0.10 * prog, 1)
        rows.append({
            "key": mk,
            "display_name": d_name,
            "scope": scope,
            "role_label": role_label,
            "regime": regime,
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
            "per_task_sr": {k: round(float(merged_tasks[k]["methods"][mk]["sr_mean"]), 1) for k in task_keys},
            "per_task_ood": {k: round(float(merged_tasks[k]["methods"][mk]["ood_or_unseen_sr_mean"]), 1) for k in task_keys},
        })
    rows.sort(key=lambda r: r["sr_acc"], reverse=True)

    payload = {
        "benchmark": "LatentBench-Robo v2.0 (10 JEPA-Tailored 3D MuJoCo Tasks · Unified SFT Comparison incl. LeWAM & LeWM)",
        "version": "2.0.1",
        "quick_mode": quick,
        "seeds": list((42,) if quick else SEEDS_FULL),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "role_legend": {
            "baseline": "Non-JEPA Reference Baseline (SFT)",
            "specialist": "Community Robotics Specialist (Matched-Budget SFT)",
            "generalist": "Cross-Domain Generalist * (Unified Architecture across Robo / CUA / Gaming, SFT)",
        },
        "task_specs": ROBO_V2_TASK_SPECS,
        "unified_leaderboard": rows,
        "tasks": merged_tasks,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[v20 Robo v2.0 + LeWAM/LeWM SFT COMPLETE in {payload['elapsed_sec']}s] -> {out_json}", flush=True)
    for r in rows:
        print(
            f"  [{r['role_label']:20s}] {r['display_name']:36s} | Simple={r['sim_simple_sr']:5.1f}% "
            f"Hard={r['sim_hard_sr']:5.1f}% | SR={r['sr_acc']:5.1f}% | OOD={r['ood_or_unseen_sr']:4.1f}% | {r['step_latency_ms']:5.2f}ms",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="LatentBench-Robo v2.0 Add-On: LeWAM & LeWM (SFT)")
    ap.add_argument("--mode", type=str, default="coordinator", choices=["coordinator", "worker"])
    ap.add_argument("--task", type=str, default="panda_lift_distractor")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mj-python", type=str, default=os.environ.get("LATENTBENCH_MUJOCO_PYTHON", sys.executable))
    ap.add_argument("--v19-json", type=str, default="benchmarks/v19_robo_v2_jepa_suite.json")
    ap.add_argument("--out", type=str, default="benchmarks/v20_robo_v2_with_lewam_sft.json")
    args = ap.parse_args()

    if args.mode == "worker":
        run_task_worker(args.task, args.gpu, args.mj_python, Path(args.out), quick=args.quick)
    else:
        run_coordinator(args.mj_python, Path(args.v19_json), Path(args.out), quick=args.quick)


if __name__ == "__main__":
    main()
