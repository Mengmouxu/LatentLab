"""Real Held-Out Tri-Domain Benchmark & Visual Showcase Generator for LatentDive.

Evaluates Robotics (LIBERO), Gaming (ViZDoom), and CUA (Mind2Web + AndroidControl) on:
  - 1-step & 3-step Autoregressive Latent Prediction vs Copy-Last Baseline (L1 & Cosine Sim)
  - Inverse Dynamics (IDM) Action Recovery Accuracy / MAE
  - Goal-Conditioned Reactive Policy Accuracy / MAE & Real-Time FPS
  - GPU-Parallel KV-Cached Latent MPPI Planning Latency & Latent Goal Improvement vs Random
  - Renders `assets/tri_domain_showcase.gif`, `assets/tri_domain_hero.png`, and `assets/training_curves.png`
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
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from latentdive.adapters.actions import Domain
from latentdive.data.dataset import CachedLatentDataset
from latentdive.models.predictor import LatentDiveConfig, LatentDiveWorldModel, normalize_latents
from latentdive.planner.mppi import LatentMPPIPlanner
from latentdive.visualizer.render import render_latent_delta_frame, save_tri_domain_showcase


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate LatentDive on real held-out Robo, Gaming, and CUA val sets.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--val-dir", type=str, default="./data_cache/val")
    p.add_argument("--vis-dir", type=str, default="./data_cache/vis_samples")
    p.add_argument("--history-json", type=str, default=None)
    p.add_argument("--assets-dir", type=str, default="./assets")
    p.add_argument("--output-json", type=str, default="./outputs/tri_domain_real_report.json")
    return p.parse_args()


@torch.no_grad()
def evaluate_real_val(
    model: LatentDiveWorldModel,
    val_dir: Path,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    ds = CachedLatentDataset(val_dir)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    planner = LatentMPPIPlanner(model, num_samples=128, horizon=model.cfg.rollout_horizon, iterations=2)

    acc: Dict[int, Dict[str, list]] = {
        int(d): {
            "l1_1step": [],
            "copy_1step": [],
            "cos_1step": [],
            "copy_cos_1step": [],
            "l1_roll": [],
            "copy_roll": [],
            "cos_roll": [],
            "copy_cos_roll": [],
            "idm_metric": [],
            "pol_metric": [],
            "pol_evt_acc": [],
            "idm_evt_acc": [],
        }
        for d in Domain
    }

    samples_for_mppi: Dict[int, list] = {int(d): [] for d in Domain}

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        z = normalize_latents(batch["latents"].to(torch.bfloat16))
        dom = batch["domain_id"]
        a_cont = batch["action_cont"].to(torch.bfloat16)
        a_d1 = batch["action_disc1"]
        a_d2 = batch["action_disc2"]

        t_ctx = model.cfg.context_frames
        h = z.shape[1] - t_ctx

        z_pred_1 = model.predict_next(z[:, :-1], dom, a_cont, a_d1, a_d2)
        z_roll = model.rollout(z[:, :t_ctx], dom, a_cont, a_d1, a_d2, horizon=h, use_kv_cache=True)
        idm_p = model.predict_idm(z[:, :-1], z[:, 1:])
        pol_p = model.predict_policy(z[:, :-1], z[:, -1:])

        for d in Domain:
            di = int(d)
            m = dom == di
            if not m.any():
                continue

            zp1 = z_pred_1[m].float()
            zt1 = z[m, 1:].float()
            zc1 = z[m, :-1].float()

            zr = z_roll[m].float()
            ztr = z[m, t_ctx:].float()
            zcr = z[m, t_ctx - 1 : t_ctx].expand_as(ztr).float()

            acc[di]["l1_1step"].append(F.l1_loss(zp1, zt1).item())
            acc[di]["copy_1step"].append(F.l1_loss(zc1, zt1).item())
            acc[di]["cos_1step"].append(F.cosine_similarity(zp1, zt1, dim=-1).mean().item())
            acc[di]["copy_cos_1step"].append(F.cosine_similarity(zc1, zt1, dim=-1).mean().item())

            acc[di]["l1_roll"].append(F.l1_loss(zr, ztr).item())
            acc[di]["copy_roll"].append(F.l1_loss(zcr, ztr).item())
            acc[di]["cos_roll"].append(F.cosine_similarity(zr, ztr, dim=-1).mean().item())
            acc[di]["copy_cos_roll"].append(F.cosine_similarity(zcr, ztr, dim=-1).mean().item())

            if d == Domain.ROBO:
                acc[di]["idm_metric"].append(F.l1_loss(idm_p["robo_cont"][m].float(), a_cont[m, :, :7].float()).item())
                acc[di]["pol_metric"].append(F.l1_loss(pol_p["robo_cont"][m].float(), a_cont[m, :, :7].float()).item())
            elif d == Domain.GAMING:
                acc[di]["idm_metric"].append(F.l1_loss(idm_p["game_cont"][m].float(), a_cont[m, :, :9].float()).item())
                acc[di]["pol_metric"].append(F.l1_loss(pol_p["game_cont"][m].float(), a_cont[m, :, :9].float()).item())
                acc[di]["idm_evt_acc"].append((idm_p["game_logits"][m].argmax(-1) == a_d1[m]).float().mean().item())
                acc[di]["pol_evt_acc"].append((pol_p["game_logits"][m].argmax(-1) == a_d1[m]).float().mean().item())
            else:
                # CUA click (x, y) MAE + 6-way Event Accuracy
                acc[di]["idm_metric"].append(F.l1_loss(idm_p["cua_cont"][m, :, :2].float(), a_cont[m, :, :2].float()).item())
                acc[di]["pol_metric"].append(F.l1_loss(pol_p["cua_cont"][m, :, :2].float(), a_cont[m, :, :2].float()).item())
                acc[di]["idm_evt_acc"].append((idm_p["cua_event_logits"][m].argmax(-1) == a_d1[m]).float().mean().item())
                acc[di]["pol_evt_acc"].append((pol_p["cua_event_logits"][m].argmax(-1) == a_d1[m]).float().mean().item())

            if len(samples_for_mppi[di]) < 16:
                for idx in torch.where(m)[0][: 16 - len(samples_for_mppi[di])]:
                    samples_for_mppi[di].append(z[idx : idx + 1].clone())

    # Warmup CUDA kernels before timing
    dummy_z = next(iter(samples_for_mppi[int(Domain.ROBO)]))
    for _ in range(5):
        _ = model.predict_policy(dummy_z[:, :1], dummy_z[:, -1:])
    torch.cuda.synchronize()

    names = {
        int(Domain.ROBO): "Robotics (LIBERO)",
        int(Domain.GAMING): "Gaming (ViZDoom)",
        int(Domain.CUA): "CUA Skydive (Mind2Web+AndroidControl)",
    }

    report: Dict[str, Dict[str, float]] = {}
    for d in Domain:
        di = int(d)
        a = acc[di]
        if not a["l1_1step"]:
            continue

        l1_1 = float(np.mean(a["l1_1step"]))
        cp_1 = float(np.mean(a["copy_1step"]))
        l1_r = float(np.mean(a["l1_roll"]))
        cp_r = float(np.mean(a["copy_roll"]))

        # Benchmark Reactive Policy FPS + KV-Cached MPPI Latency & Goal Reduction
        s_list = samples_for_mppi[di]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model.predict_policy(s_list[0][:, :1], s_list[0][:, -1:])
        torch.cuda.synchronize()
        pol_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

        mppi_times = []
        mppi_gains = []
        for z_s in s_list[:8]:
            z_ctx = z_s[:, : model.cfg.context_frames]
            z_goal = z_s[:, -1:]
            # Random action rollout cost baseline
            rand_cont = torch.zeros(1, z_s.shape[1] - 1, 9, device=device, dtype=torch.bfloat16)
            rand_d1 = torch.zeros(1, z_s.shape[1] - 1, device=device, dtype=torch.long)
            rand_d2 = torch.zeros(1, z_s.shape[1] - 1, device=device, dtype=torch.long)
            if d == Domain.ROBO:
                rand_cont[..., :7].uniform_(-1.0, 1.0)
            elif d == Domain.GAMING:
                rand_d1.random_(0, model.cfg.game_num_actions)
            else:
                rand_cont[..., :2].uniform_(0.0, 1.0)
            z_rand = model.rollout(z_ctx, torch.tensor([di], device=device), rand_cont, rand_d1, rand_d2, horizon=model.cfg.rollout_horizon, use_kv_cache=True)
            rand_cost = F.l1_loss(z_rand[:, -1:].float(), z_goal.float()).item()

            torch.cuda.synchronize()
            tm0 = time.perf_counter()
            if d == Domain.ROBO:
                _, best_cost = planner.plan_continuous(z_ctx, z_goal, d, action_dim=7)
            elif d == Domain.GAMING:
                _, best_cost = planner.plan_discrete(z_ctx, z_goal, d, num_actions=model.cfg.game_num_actions)
            else:
                _, best_cost = planner.plan_continuous(z_ctx, z_goal, d, action_dim=4, action_low=0.0, action_high=1.0)
            torch.cuda.synchronize()
            mppi_times.append((time.perf_counter() - tm0) * 1000.0)
            mppi_gains.append((1.0 - best_cost / max(1e-6, rand_cost)) * 100.0)

        entry = {
            "val_batches": len(a["l1_1step"]),
            "l1_1step": round(l1_1, 4),
            "copy_last_l1_1step": round(cp_1, 4),
            "gain_vs_copy_1step_pct": round((1.0 - l1_1 / max(1e-6, cp_1)) * 100.0, 2),
            "cosine_1step": round(float(np.mean(a["cos_1step"])), 4),
            "copy_cosine_1step": round(float(np.mean(a["copy_cos_1step"])), 4),
            "l1_rollout_3step": round(l1_r, 4),
            "copy_last_l1_rollout": round(cp_r, 4),
            "gain_vs_copy_rollout_pct": round((1.0 - l1_r / max(1e-6, cp_r)) * 100.0, 2),
            "cosine_rollout_3step": round(float(np.mean(a["cos_roll"])), 4),
            "idm_action_mae": round(float(np.mean(a["idm_metric"])), 4),
            "policy_action_mae": round(float(np.mean(a["pol_metric"])), 4),
            "reactive_policy_ms": round(pol_ms, 3),
            "reactive_fps": round(1000.0 / max(1e-3, pol_ms), 1),
            "mppi_k128_kvcache_ms": round(float(np.mean(mppi_times)), 1),
            "mppi_goal_reduction_vs_rand_pct": round(float(np.mean(mppi_gains)), 2),
        }
        if a["idm_evt_acc"]:
            entry["idm_discrete_acc_pct"] = round(float(np.mean(a["idm_evt_acc"])) * 100.0, 2)
            entry["policy_discrete_acc_pct"] = round(float(np.mean(a["pol_evt_acc"])) * 100.0, 2)

        report[names[di]] = entry
    return report


@torch.no_grad()
def generate_visual_assets(
    model: LatentDiveWorldModel,
    vis_dir: Path,
    assets_dir: Path,
    report: Dict[str, Dict[str, float]],
    device: torch.device,
) -> None:
    """Render real-data tri-domain Latent Heatmap showcase GIF & Hero PNG."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    domain_frames = {}
    spec = [
        ("robo", "Robotics", Domain.ROBO, "Robotics (LIBERO)"),
        ("gaming", "Gaming", Domain.GAMING, "Gaming (ViZDoom)"),
        ("cua", "CUA (Skydive)", Domain.CUA, "CUA Skydive (Mind2Web+AndroidControl)"),
    ]
    for folder, label, dom, rep_key in spec:
        dpath = vis_dir / folder
        if not (dpath / "frames.npy").exists():
            continue
        frames_rgb = np.load(dpath / "frames.npy")
        sample = load_file(str(dpath / "sample.safetensors"))
        z = normalize_latents(sample["latents"].unsqueeze(0).to(device, dtype=torch.bfloat16))
        a_cont = sample["action_cont"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        a_d1 = sample["action_disc1"].unsqueeze(0).to(device)
        a_d2 = sample["action_disc2"].unsqueeze(0).to(device)
        dom_t = torch.tensor([int(dom)], device=device)

        z_pred = model.predict_next(z[:, :-1], dom_t, a_cont, a_d1, a_d2)
        fps = report.get(rep_key, {}).get("reactive_fps", 0.0)
        gain = report.get(rep_key, {}).get("gain_vs_copy_1step_pct", 0.0)

        rendered = []
        for t in range(z_pred.shape[1]):
            cxy = None
            if dom == Domain.CUA:
                cxy = (float(a_cont[0, t, 0].item()), float(a_cont[0, t, 1].item()))
            fr = render_latent_delta_frame(
                rgb_frame=frames_rgb[t],
                z_curr=z[0, t],
                z_pred=z_pred[0, t],
                spatial_hw=(model.cfg.spatial_h, model.cfg.spatial_w),
                title=f"{label} (t={t})",
                subtitle=f"| +{gain:.1f}% vs Copy | {fps:.0f} FPS",
                cursor_xy=cxy,
            )
            rendered.append(fr)
        domain_frames[label] = rendered

    if domain_frames:
        save_tri_domain_showcase(
            domain_frames,
            output_gif=assets_dir / "tri_domain_showcase.gif",
            output_png=assets_dir / "tri_domain_hero.png",
            fps=2,
        )
        print(f"[Visualizer] Saved {assets_dir / 'tri_domain_showcase.gif'} & tri_domain_hero.png")


def plot_training_curves(history_json: Path, assets_dir: Path) -> None:
    if not history_json.exists():
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    hist = json.loads(history_json.read_text())
    tr = [h for h in hist if "loss_total" in h]
    vals = [h for h in hist if "val" in h]
    if not tr:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
    steps = [h["step"] for h in tr]
    axes[0].plot(steps, [h["loss_total"] for h in tr], label="Total Loss", lw=2.0, color="#6366f1")
    axes[0].plot(steps, [h["loss_1step"] for h in tr], label="1-Step JEPA", lw=1.6, color="#06b6d4")
    axes[0].plot(steps, [h["loss_rollout"] for h in tr], label="3-Step Rollout", lw=1.6, color="#10b981")
    axes[0].plot(steps, [h["loss_idm"] for h in tr], label="IDM Anti-Collapse", lw=1.4, color="#f59e0b")
    axes[0].set_title("LatentDive 4x H200 Tri-Domain Training Loss")
    axes[0].set_xlabel("Step (Global Batch = 160)")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)

    if vals:
        vsteps = [h["step"] for h in vals]
        for dom, color, label in [
            ("robo", "#ef4444", "Robotics (LIBERO)"),
            ("gaming", "#10b981", "Gaming (ViZDoom)"),
            ("cua", "#3b82f6", "CUA Skydive (Mind2Web+AC)"),
        ]:
            key = f"{dom}_gain_1step_pct"
            if all(key in h["val"] for h in vals):
                axes[1].plot(vsteps, [h["val"][key] for h in vals], marker="o", lw=2.0, color=color, label=label)
        axes[1].set_title("Held-Out Latent Error Reduction vs Copy-Last (%)")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Gain over Copy-Last (%)")
        axes[1].grid(alpha=0.25)
        axes[1].legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out_p = assets_dir / "training_curves.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"[Visualizer] Saved {out_p}")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = LatentDiveConfig(**ckpt["config"])
    model = LatentDiveWorldModel(model_cfg).to(device).to(torch.bfloat16).eval()
    model.load_state_dict(ckpt["model"])

    report = evaluate_real_val(model, Path(args.val_dir), device)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print("\n=== LatentDive REAL Held-Out Tri-Domain Benchmark Report ===")
    print(
        "| Domain | 1-Step Gain vs Copy | 3-Step Rollout Gain | 1-Step CosSim | IDM MAE / Acc | Policy MAE / Acc | Reactive FPS | KV-MPPI (K=128) | MPPI Gain vs Rand |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for dom, r in report.items():
        idm_s = f"{r['idm_action_mae']:.3f}" + (f" / {r['idm_discrete_acc_pct']:.1f}%" if "idm_discrete_acc_pct" in r else "")
        pol_s = f"{r['policy_action_mae']:.3f}" + (f" / {r['policy_discrete_acc_pct']:.1f}%" if "policy_discrete_acc_pct" in r else "")
        print(
            f"| **{dom}** | **+{r['gain_vs_copy_1step_pct']:.1f}%** | **+{r['gain_vs_copy_rollout_pct']:.1f}%** | "
            f"{r['cosine_1step']:.4f} | {idm_s} | {pol_s} | **{r['reactive_fps']:.0f} FPS** | "
            f"{r['mppi_k128_kvcache_ms']:.1f} ms | +{r['mppi_goal_reduction_vs_rand_pct']:.1f}% |"
        )
    print(f"\nSaved JSON report -> {out_path}")

    generate_visual_assets(model, Path(args.vis_dir), Path(args.assets_dir), report, device)
    if args.history_json:
        plot_training_curves(Path(args.history_json), Path(args.assets_dir))


if __name__ == "__main__":
    main()
