"""4x H200 Distributed V-JEPA 2 spatial latent extractor -> .safetensors shards."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from latentdive.adapters.actions import Domain
from latentdive.encoders.vjepa2 import VJEPA2SpatialEncoder, overlay_cua_cursor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract V-JEPA 2 spatial latents across GPUs.")
    p.add_argument("--backbone", type=str, default="facebook/vjepa2-vitg-fpc64-384")
    p.add_argument("--output-dir", type=str, default="./data_cache")
    p.add_argument("--spatial-pool-stride", type=int, default=2)
    p.add_argument("--num-demo-episodes", type=int, default=8)
    p.add_argument("--frames-per-clip", type=int, default=16)
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--domain", type=str, choices=["robo", "gaming", "cua"], default="cua")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if local_rank == 0:
        print(f"[LatentDive] Loading {args.backbone} on {world_size} GPU(s)...")

    encoder = VJEPA2SpatialEncoder(
        model_id=args.backbone,
        dtype=torch.bfloat16,
        freeze=True,
        spatial_pool_stride=args.spatial_pool_stride,
    ).to(device)

    dom_map = {"robo": Domain.ROBO, "gaming": Domain.GAMING, "cua": Domain.CUA}
    dom_id = int(dom_map[args.domain])

    # Demo extraction loop: replace `frames` with your real LIBERO / ViZDoom / OS-Atlas loader
    latents_list = []
    act_cont_list = []
    act_d1_list = []
    act_d2_list = []

    for ep in range(local_rank, args.num_demo_episodes, world_size):
        frames = torch.rand(
            1, args.frames_per_clip, 3, args.resolution, args.resolution, device=device, dtype=torch.bfloat16
        )
        if args.domain == "cua":
            cursor_xy = torch.rand(1, args.frames_per_clip, 2, device=device)
            frames = overlay_cua_cursor(frames, cursor_xy)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = encoder(frames)  # (1, T_lat, H_p, W_p, D)
        b, t_lat, hp, wp, d = z.shape
        latents_list.append(z.view(t_lat, hp * wp, d).cpu())

        t_act = t_lat - 1
        act_cont_list.append(torch.zeros(t_act, 7, dtype=torch.float32))
        act_d1_list.append(torch.zeros(t_act, dtype=torch.long))
        act_d2_list.append(torch.zeros(t_act, dtype=torch.long))

    if latents_list:
        shard = {
            "latents": torch.stack(latents_list, dim=0),
            "domain_id": torch.full((len(latents_list),), dom_id, dtype=torch.long),
            "action_cont": torch.stack(act_cont_list, dim=0),
            "action_disc1": torch.stack(act_d1_list, dim=0),
            "action_disc2": torch.stack(act_d2_list, dim=0),
        }
        shard_path = out_dir / f"{args.domain}_rank{local_rank}.safetensors"
        save_file(shard, str(shard_path))
        print(f"[Rank {local_rank}] Saved {shard_path} | shape={tuple(shard['latents'].shape)}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
