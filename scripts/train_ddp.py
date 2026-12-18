"""4x H200 DDP trainer for LatentDive (Unified JEPA Predictor + IDM + Reactive Policy)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from latentdive.adapters.actions import Domain
from latentdive.data.dataset import CachedLatentDataset, SyntheticTriDomainDataset
from latentdive.models.predictor import LatentDiveConfig, LatentDiveWorldModel, normalize_latents


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LatentDive across 4x H200 GPUs with DDP.")
    p.add_argument("--config", type=str, default="configs/h200_4gpu.yaml")
    p.add_argument("--train-dir", type=str, default="./data_cache/train")
    p.add_argument("--val-dir", type=str, default="./data_cache/val")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic tri-domain dataset for smoke test.")
    p.add_argument("--max-steps", type=int, default=None, help="Override max_steps from config.")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile.")
    return p.parse_args()


@torch.no_grad()
def evaluate_per_domain(
    model: LatentDiveWorldModel,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate 1-step & rollout L1 vs copy-last baseline + action accuracy per domain."""
    model.eval()
    stats = {
        d.name: {"n": 0, "l1_1step": 0.0, "copy_1step": 0.0, "l1_roll": 0.0, "copy_roll": 0.0, "idm_loss": 0.0}
        for d in Domain
    }
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        z = normalize_latents(batch["latents"])
        dom = batch["domain_id"]
        a_cont = batch["action_cont"]
        a_d1 = batch["action_disc1"]
        a_d2 = batch["action_disc2"]

        t_total = z.shape[1]
        t_ctx = min(model.cfg.context_frames, t_total - 1)
        horizon = t_total - t_ctx

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_pred_1 = model.predict_next(z[:, :-1], dom, a_cont, a_d1, a_d2)
            z_roll = model.rollout(z[:, :t_ctx], dom, a_cont, a_d1, a_d2, horizon=horizon, use_kv_cache=True)
            idm_preds = model.predict_idm(z[:, :-1], z[:, 1:])

        for d in Domain:
            m = dom == int(d)
            if not m.any():
                continue
            cnt = int(m.sum().item())
            l1_1 = F.l1_loss(z_pred_1[m].float(), z[m, 1:].float()).item()
            cp_1 = F.l1_loss(z[m, :-1].float(), z[m, 1:].float()).item()
            l1_r = F.l1_loss(z_roll[m].float(), z[m, t_ctx:].float()).item()
            cp_r = F.l1_loss(z[m, t_ctx - 1 : t_ctx].expand_as(z_roll[m]).float(), z[m, t_ctx:].float()).item()
            sub_preds = {k: v[m] for k, v in idm_preds.items()}
            idm_l = model.action_adapter.action_loss(sub_preds, dom[m], a_cont[m], a_d1[m], a_d2[m]).item()

            s = stats[d.name]
            s["n"] += cnt
            s["l1_1step"] += l1_1 * cnt
            s["copy_1step"] += cp_1 * cnt
            s["l1_roll"] += l1_r * cnt
            s["copy_roll"] += cp_r * cnt
            s["idm_loss"] += idm_l * cnt

    out: Dict[str, float] = {}
    for dname, s in stats.items():
        if s["n"] == 0:
            continue
        n = s["n"]
        l1_1 = s["l1_1step"] / n
        cp_1 = s["copy_1step"] / n
        l1_r = s["l1_roll"] / n
        cp_r = s["copy_roll"] / n
        out[f"{dname.lower()}_l1_1step"] = round(l1_1, 5)
        out[f"{dname.lower()}_gain_1step_pct"] = round((1.0 - l1_1 / max(1e-6, cp_1)) * 100.0, 2)
        out[f"{dname.lower()}_l1_roll"] = round(l1_r, 5)
        out[f"{dname.lower()}_gain_roll_pct"] = round((1.0 - l1_r / max(1e-6, cp_r)) * 100.0, 2)
        out[f"{dname.lower()}_idm_loss"] = round(s["idm_loss"] / n, 4)

    model.train()
    return out


def main() -> None:
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg["project"]["seed"] + local_rank)

    enc_cfg = cfg["encoder"]
    m_cfg = cfg["model"]
    d_cfg = cfg["domains"]
    t_cfg = cfg["training"]

    stride = m_cfg.get("spatial_pool_stride", 2)
    sp_h = enc_cfg["patch_grid"][0] // stride
    sp_w = enc_cfg["patch_grid"][1] // stride

    model_cfg = LatentDiveConfig(
        latent_dim=enc_cfg["latent_dim"],
        spatial_h=sp_h,
        spatial_w=sp_w,
        d_model=m_cfg["d_model"],
        n_layers=m_cfg["n_layers"],
        n_heads=m_cfg["n_heads"],
        mlp_ratio=m_cfg["mlp_ratio"],
        dropout=m_cfg["dropout"],
        context_frames=m_cfg["context_frames"],
        rollout_horizon=m_cfg["rollout_horizon"],
        robo_action_dim=d_cfg["robo_action_dim"],
        game_num_actions=d_cfg["game_num_actions"],
        cua_num_events=d_cfg["cua_num_events"],
        cua_num_keys=d_cfg["cua_num_keys"],
    )

    model = LatentDiveWorldModel(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    seq_len = m_cfg["context_frames"] + m_cfg["rollout_horizon"]
    if args.synthetic:
        train_ds = SyntheticTriDomainDataset(
            num_samples=4096,
            seq_len=seq_len,
            spatial_tokens=sp_h * sp_w,
            latent_dim=enc_cfg["latent_dim"],
            seed=cfg["project"]["seed"],
        )
        val_ds = SyntheticTriDomainDataset(
            num_samples=256,
            seq_len=seq_len,
            spatial_tokens=sp_h * sp_w,
            latent_dim=enc_cfg["latent_dim"],
            seed=cfg["project"]["seed"] + 9999,
        )
    else:
        train_ds = CachedLatentDataset(args.train_dir)
        val_ds = CachedLatentDataset(args.val_dir) if Path(args.val_dir).exists() else None

    if local_rank == 0:
        v_len = len(val_ds) if val_ds is not None else 0
        print(
            f"[LatentDive] Params: {n_params:.1f}M | GPUs: {world_size} | Spatial: {sp_h}x{sp_w} | "
            f"Train clips: {len(train_ds)} | Val clips: {v_len}",
            flush=True,
        )

    if t_cfg.get("compile", False) and not args.no_compile:
        model = torch.compile(model)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=local_rank, shuffle=True) if is_ddp else None
    loader = DataLoader(
        train_ds,
        batch_size=t_cfg["batch_size_per_gpu"],
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=t_cfg["batch_size_per_gpu"], shuffle=False, num_workers=2, pin_memory=True)
        if (val_ds is not None and local_rank == 0)
        else None
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg["lr"],
        weight_decay=t_cfg["weight_decay"],
        betas=(0.9, 0.95),
    )

    max_steps = args.max_steps or t_cfg["max_steps"]
    warmup_steps = min(t_cfg["warmup_steps"], max(1, max_steps // 10))
    lw = t_cfg["loss_weights"]
    eval_every = t_cfg.get("eval_every", 250)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return t_cfg["lr"] * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        return t_cfg["lr"] * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    out_dir = Path(cfg["project"]["output_dir"])
    if local_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_val_roll = float("inf")

    def unwrap(m: torch.nn.Module) -> LatentDiveWorldModel:
        raw = m.module if is_ddp else m
        return raw._orig_mod if hasattr(raw, "_orig_mod") else raw

    model.train()
    step = 0
    epoch = 0
    t0 = time.perf_counter()

    while step < max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1

        for batch in loader:
            if step >= max_steps:
                break

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            lr = get_lr(step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, metrics = model(
                    batch,
                    w_one_step=lw["one_step"],
                    w_rollout=lw["rollout"],
                    w_idm=lw["idm"],
                    w_policy=lw["policy"],
                    w_delta_cos=lw.get("delta_cos", 0.25),
                    w_var=lw.get("var", 0.20),
                    w_cf=lw.get("cf", 0.15),
                )

            if not torch.isfinite(loss):
                if local_rank == 0:
                    print(f"[WARN] Non-finite loss at step {step}, skipping optimizer step.", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
            if not torch.isfinite(grad_norm):
                if local_rank == 0:
                    print(f"[WARN] Non-finite grad_norm at step {step}, skipping optimizer step.", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            step += 1

            if local_rank == 0 and (step % t_cfg["log_every"] == 0 or step == 1 or step == max_steps):
                dt = time.perf_counter() - t0
                samples_sec = (step * t_cfg["batch_size_per_gpu"] * world_size) / max(1e-6, dt)
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                m_floats = {k: float(v.item()) for k, v in metrics.items()}
                entry = {"step": step, "lr": lr, "samples_sec": round(samples_sec, 1), **m_floats}
                history.append(entry)
                print(
                    f"[Step {step:5d}/{max_steps}] "
                    f"tot={m_floats['loss_total']:.4f} "
                    f"1st={m_floats['loss_1step']:.4f} "
                    f"roll={m_floats['loss_rollout']:.4f} "
                    f"dcos={m_floats['loss_delta_cos']:.4f} "
                    f"var={m_floats['loss_var']:.4f} "
                    f"cf={m_floats['loss_cf']:.4f} "
                    f"idm={m_floats['loss_idm']:.4f} "
                    f"pol={m_floats['loss_policy']:.4f} | "
                    f"lr={lr:.2e} | {samples_sec:.1f} seq/s | VRAM={vram_gb:.1f}GB",
                    flush=True,
                )

            if val_loader is not None and (step % eval_every == 0 or step == max_steps):
                val_metrics = evaluate_per_domain(unwrap(model), val_loader, device)
                print(f"  [VAL @ Step {step}] {json.dumps(val_metrics)}", flush=True)
                history.append({"step": step, "val": val_metrics})
                mean_roll = sum(
                    val_metrics[k] for k in val_metrics if k.endswith("_l1_roll")
                ) / max(1, sum(1 for k in val_metrics if k.endswith("_l1_roll")))
                if mean_roll < best_val_roll:
                    best_val_roll = mean_roll
                    torch.save(
                        {"config": model_cfg.__dict__, "model": unwrap(model).state_dict(), "step": step, "val": val_metrics},
                        out_dir / "best.pt",
                    )

            if is_ddp and (step % eval_every == 0 or step == max_steps):
                dist.barrier()

    if local_rank == 0:
        ckpt_path = out_dir / "latest.pt"
        torch.save({"config": model_cfg.__dict__, "model": unwrap(model).state_dict(), "step": step}, ckpt_path)
        (out_dir / "train_history.json").write_text(json.dumps(history, indent=2))
        print(f"[LatentDive] Saved checkpoints -> {ckpt_path} & {out_dir / 'best.pt'}", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
