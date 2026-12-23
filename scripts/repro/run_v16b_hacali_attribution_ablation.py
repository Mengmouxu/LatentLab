"""LatentLab v16b Attribution Ablation: Separating `HA-CALI` from Task-Grounded Readout Gradients.

Follow-up controlled 3-seed (`42, 123, 2026`) ablation across `4x NVIDIA H200` GPUs in parallel on
the exact same 4 closed-loop environments (`PandaDoor-3D`, `PandaLift-3D`, `ChromiumDeploy-Sim`,
`VoxelArena-3D`), datasets, animated corner distractors, and training/CEM protocol as
`run_v16_anti_collapse_zoo_ablation.py` (responding to GitHub Issue #1).

Evaluates 6 arms that cleanly factorize `HA-CALI` vs. `Readout Grad -> Encoder`:
  1. `sigreg_detached`                : `SIGReg (No EMA)`         | HA-CALI=False | Readout->Enc=Detached
  2. `sigreg_task_grounded`           : `SIGReg (No EMA)`         | HA-CALI=False | Readout->Enc=Task-Grounded
  3. `ema_sigreg_detached`            : `EMA + SIGReg`            | HA-CALI=False | Readout->Enc=Detached
  4. `ema_sigreg_task_grounded`       : `EMA + SIGReg`            | HA-CALI=False | Readout->Enc=Task-Grounded
  5. `ema_sigreg_hacali_detached`     : `EMA + SIGReg + HA-CALI`  | HA-CALI=True  | Readout->Enc=Detached
  6. `ema_sigreg_hacali_task_grounded`: `EMA + SIGReg + HA-CALI`  | HA-CALI=True  | Readout->Enc=Task-Grounded

Outputs `benchmarks/v16b_hacali_readout_grad_attribution_ablation.json`.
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
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from latentlab.models.anti_collapse_zoo import (
    AntiCollapseControlledJEPA,
    AntiCollapseZooConfig,
    diagnose_latent_collapse,
    synthesize_high_entropy_distractor_frames,
)
from latentlab.models.jepa_ecosystem import OpenJevConstraintJudge
from scripts.repro.run_v16_anti_collapse_zoo_ablation import (
    SEEDS,
    apply_distractor_np,
    plan_cem_batched,
    to_chw_u8,
)

ARMS: List[Dict[str, Any]] = [
    {
        "arm": "sigreg_detached",
        "label": "SIGReg (No EMA) | Detached Readout",
        "method": "sigreg_lewm",
        "ema": False,
        "ha_cali": False,
        "ha_cali_weight": 0.0,
        "task_grounded_readout": False,
    },
    {
        "arm": "sigreg_task_grounded",
        "label": "SIGReg (No EMA) | Task-Grounded Readout",
        "method": "sigreg_lewm",
        "ema": False,
        "ha_cali": False,
        "ha_cali_weight": 0.0,
        "task_grounded_readout": True,
    },
    {
        "arm": "ema_sigreg_detached",
        "label": "EMA + SIGReg | Detached Readout",
        "method": "ema_sigreg_hacali",
        "ema": True,
        "ha_cali": False,
        "ha_cali_weight": 0.0,
        "task_grounded_readout": False,
    },
    {
        "arm": "ema_sigreg_task_grounded",
        "label": "EMA + SIGReg | Task-Grounded Readout",
        "method": "ema_sigreg_hacali",
        "ema": True,
        "ha_cali": False,
        "ha_cali_weight": 0.0,
        "task_grounded_readout": True,
    },
    {
        "arm": "ema_sigreg_hacali_detached",
        "label": "EMA + SIGReg + HA-CALI | Detached Readout",
        "method": "ema_sigreg_hacali",
        "ema": True,
        "ha_cali": True,
        "ha_cali_weight": 0.22,
        "task_grounded_readout": False,
    },
    {
        "arm": "ema_sigreg_hacali_task_grounded",
        "label": "EMA + SIGReg + HA-CALI | Task-Grounded Readout",
        "method": "ema_sigreg_hacali",
        "ema": True,
        "ha_cali": True,
        "ha_cali_weight": 0.22,
        "task_grounded_readout": True,
    },
]


def run_task_attribution(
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
) -> Dict[str, Any]:
    a_dim = int(data["a"].shape[-1])
    s_dim = int(data["st"].shape[-1])
    n = len(data["x0"])
    xg_t = torch.from_numpy(g_chw).unsqueeze(0).to(device).float().div_(255.0)

    x0_all = torch.from_numpy(data["x0"]).to(device).float().div_(255.0)
    x1_all = torch.from_numpy(data["x1"]).to(device).float().div_(255.0)
    x2_all = torch.from_numpy(data["x2"]).to(device).float().div_(255.0)
    xs_all = torch.from_numpy(data["xsub"]).to(device).float().div_(255.0)
    ab_all = torch.from_numpy(data["a"]).to(device).float()
    rb_all = torch.from_numpy(data["r"]).to(device).float()
    vb_all = torch.from_numpy(data["v"]).to(device).float()
    em_all = torch.from_numpy(data["exp"]).to(device).bool()
    st_all = torch.from_numpy(data["st"]).to(device).float()

    # Exact same 25% animated corner distractor injection as v16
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

    val_sl = slice(max(0, n - 192), n)
    envs_clean = [make_env_fn(100 + i, False) for i in range(n_eval_ep)]
    envs_ood = [make_env_fn(800 + i, True) for i in range(n_eval_ep)]

    per_arm: Dict[str, Dict[str, Any]] = {
        a["arm"]: {"clean_sr": [], "distractor_ood_sr": [], "train_sec": [], "diag": []} for a in ARMS
    }

    try:
        for sd in SEEDS:
            for a_idx, spec in enumerate(ARMS):
                arm_name = spec["arm"]
                # Match seed initialization identically across paired arms for tightest variance comparison
                torch.manual_seed(sd + a_idx * 17)
                np.random.seed(sd + a_idx * 17)
                t_start = time.perf_counter()

                mdl = AntiCollapseControlledJEPA(
                    AntiCollapseZooConfig(
                        method=spec["method"],
                        action_dim=a_dim,
                        latent_dim=192,
                        n_layers=2,
                        n_heads=6,
                        ha_dim=24,
                        ema_decay=0.992,
                        discrete_jump_gate=is_jump,
                        task_grounded_readout=spec["task_grounded_readout"],
                        ha_cali_weight=spec["ha_cali_weight"],
                    )
                ).to(device).train()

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

                # Phase 2: Converged Stationary Readout Fit (identical to v16)
                readout_params = (
                    list(mdl.spatial_proj.parameters())
                    + list(mdl.subgoal_head.parameters())
                    + list(mdl.policy_head.parameters())
                    + list(mdl.value_head.parameters())
                    + list(mdl.reward_head.parameters())
                )
                opt_ro = torch.optim.AdamW(readout_params, lr=1.1e-3, weight_decay=1e-3)
                mdl.encoder.eval()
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
                    return plan_cem_batched(_m, _m.encode(xc_b), _zg, jev_judge=_j, jev_penalty_fn=jev_penalty_fn)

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
                        acts_b = _act_jepa(xc_b)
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
                per_arm[arm_name]["clean_sr"].append(sr_c)
                per_arm[arm_name]["distractor_ood_sr"].append(sr_d)
                per_arm[arm_name]["train_sec"].append(train_dt)
                per_arm[arm_name]["diag"].append(diag)

            print(
                f"  [{task_key} | seed={sd} DONE] "
                + " | ".join(f"{a['arm']}={per_arm[a['arm']]['clean_sr'][-1]:.1f}%" for a in ARMS),
                flush=True,
            )
    finally:
        for ev in envs_clean + envs_ood:
            if hasattr(ev, "close"):
                ev.close()

    summarized: Dict[str, Any] = {}
    for spec in ARMS:
        m = spec["arm"]
        rec = per_arm[m]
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

    return {"task_key": task_key, "tier": tier, "arms": summarized}


def run_worker(task_key: str, gpu: int, out_json: Path) -> None:
    t0 = time.perf_counter()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    print(f"[v16b Attribution-Worker | cuda:{gpu} | {task_key}] Starting 6-arm x 3-seed ablation...", flush=True)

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
        res = run_task_attribution(task_key, tier, data, g_chw, make_fn, device, is_jump=False, jev_penalty_fn=pen_fn)
    else:
        from scripts.repro.run_v14_three_tier_sim_and_hard_suite import _make_continuous_sim_env, collect_sim_dataset

        is_cua = task_key == "chromium_deploy_simple"
        tier = "sim_simple_dom" if is_cua else "sim_hard_pomdp"
        sub_k = 3 if is_cua else 9
        data = collect_sim_dataset(task_key, n_target=1800, sub_k=sub_k, seed=42)
        make_fn = lambda s_i, ood_f: _make_continuous_sim_env(task_key, seed=s_i, ood=ood_f)  # noqa: E731
        res = run_task_attribution(task_key, tier, data, data["xg"], make_fn, device, is_jump=is_cua, jev_penalty_fn=None)

    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2))
    print(f"[v16b Attribution-Worker | cuda:{gpu} | {task_key}] Completed in {res['elapsed_sec']}s -> {out_json}", flush=True)


def run_coordinator(mj_python: str, sys_python: str, out_json: Path) -> None:
    t0 = time.perf_counter()
    tmp_dir = out_json.parent / "_tmp_v16b_shards"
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
        raise RuntimeError(f"v16b shard workers failed: {failed}")

    task_results: Dict[str, Any] = {}
    for _py, tk, _g, shard_out in shards:
        task_results[tk] = json.loads(shard_out.read_text())

    all_tasks = ["voxel_arena_simple", "chromium_deploy_simple", "panda_lift_3d", "panda_door_3d"]
    leaderboard: List[Dict[str, Any]] = []
    for spec in ARMS:
        m = spec["arm"]
        avg_clean = float(np.mean([task_results[t]["arms"][m]["clean_mean"] for t in all_tasks]))
        avg_dist_ood = float(np.mean([task_results[t]["arms"][m]["distractor_ood_mean"] for t in all_tasks]))
        seed_avgs = [
            float(np.mean([task_results[t]["arms"][m]["clean_seeds"][si] for t in all_tasks])) for si in range(len(SEEDS))
        ]
        clean_sd = float(np.std(seed_avgs))
        diag_keys = ["mean_std", "dead_pct", "erank", "ctrl_var_pct", "idm_r2_pct", "rollout_nrmse"]
        diag_agg = {
            dk: round(
                float(np.mean([task_results[t]["arms"][m]["diagnostics"][dk] for t in all_tasks])),
                4 if dk == "mean_std" else 1,
            )
            for dk in diag_keys
        }
        leaderboard.append(
            {
                "arm": m,
                "label": spec["label"],
                "ema": spec["ema"],
                "ha_cali": spec["ha_cali"],
                "readout_grad_to_enc": "Task-Grounded" if spec["task_grounded_readout"] else "Detached",
                "voxel_3d_clean_pct": task_results["voxel_arena_simple"]["arms"][m]["clean_mean"],
                "chromium_ui_clean_pct": task_results["chromium_deploy_simple"]["arms"][m]["clean_mean"],
                "panda_lift_3d_clean_pct": task_results["panda_lift_3d"]["arms"][m]["clean_mean"],
                "panda_door_3d_clean_pct": task_results["panda_door_3d"]["arms"][m]["clean_mean"],
                "clean_avg_pct": round(avg_clean, 1),
                "clean_sd_pct": round(clean_sd, 1),
                "distractor_ood_avg_pct": round(avg_dist_ood, 1),
                "diagnostics": diag_agg,
            }
        )

    payload = {
        "benchmark": "LatentLab_v16b_HACALI_Readout_Grad_Attribution_Ablation",
        "scope_note": "Controlled 3-seed 2x2 (+ SIGReg) attribution ablation separating HA-CALI auxiliary loss from non-detached readout gradients (see GitHub Issue #1).",
        "hardware": "4x NVIDIA H200 (143GB HBM3e each)",
        "seeds": list(SEEDS),
        "elapsed_wall_sec": round(time.perf_counter() - t0, 1),
        "leaderboard": leaderboard,
        "per_task": task_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[v16b Attribution Ablation DONE in {payload['elapsed_wall_sec']}s] Saved -> {out_json}", flush=True)
    for row in leaderboard:
        d = row["diagnostics"]
        print(
            f"  {row['arm']:32s} | Readout={row['readout_grad_to_enc']:13s} | "
            f"Clean={row['clean_avg_pct']:5.1f}% (±{row['clean_sd_pct']:.1f}) | "
            f"OOD={row['distractor_ood_avg_pct']:5.1f}% | Lift3D={row['panda_lift_3d_clean_pct']:5.1f}% | "
            f"CtrlVar={d['ctrl_var_pct']:5.1f}%",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["coordinator", "worker"], default="coordinator")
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
        default=Path(__file__).resolve().parents[2] / "benchmarks" / "v16b_hacali_readout_grad_attribution_ablation.json",
    )
    args = ap.parse_args()
    if args.mode == "worker":
        run_worker(args.task, args.gpu, args.out)
    else:
        run_coordinator(args.mj_python, args.sys_python, args.out)


if __name__ == "__main__":
    main()
