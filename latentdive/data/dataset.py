"""Datasets for cached V-JEPA 2 spatial latents + synthetic tri-domain smoke tests."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset

from latentdive.adapters.actions import Domain


class CachedLatentDataset(Dataset):
    """Loads pre-extracted .safetensors trajectory shards across ROBO, GAMING, and CUA.

    Each .safetensors shard is expected to contain:
      - latents:      (N_ep, T_total, S, D) bf16/fp16/fp32
      - domain_id:    (N_ep,) int64
      - action_cont:  (N_ep, T_total - 1, 7) fp32
      - action_disc1: (N_ep, T_total - 1) int64
      - action_disc2: (N_ep, T_total - 1) int64
    """

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.shards: List[Dict[str, torch.Tensor]] = []
        self.index: List[tuple[int, int]] = []

        for path in sorted(self.cache_dir.glob("*.safetensors")):
            data = load_file(str(path))
            n_ep = data["latents"].shape[0]
            shard_idx = len(self.shards)
            self.shards.append(data)
            for ep in range(n_ep):
                self.index.append((shard_idx, ep))

        if not self.index:
            raise FileNotFoundError(f"No .safetensors shards found in {self.cache_dir}")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        shard_idx, ep = self.index[idx]
        shard = self.shards[shard_idx]
        return {
            "latents": shard["latents"][ep],
            "domain_id": shard["domain_id"][ep],
            "action_cont": shard["action_cont"][ep].float(),
            "action_disc1": shard["action_disc1"][ep].long(),
            "action_disc2": shard["action_disc2"][ep].long(),
        }


class SyntheticTriDomainDataset(Dataset):
    """Deterministic action-conditioned latent dynamics across ROBO, GAMING, and CUA.

    Useful for rapid 4x H200 DDP verification, latency profiling, and sanity-checking
    that Predictor + IDM + Policy + MPPI all converge cleanly before scaling to full data.
    """

    def __init__(
        self,
        num_samples: int = 2048,
        seq_len: int = 8,
        spatial_tokens: int = 144,
        latent_dim: int = 1408,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.spatial_tokens = spatial_tokens
        self.latent_dim = latent_dim
        self.seed = seed

        g = torch.Generator().manual_seed(seed)
        # Fixed linear transition matrices so dynamics are genuinely learnable
        self.robo_W = torch.randn(7, latent_dim, generator=g) * 0.15
        self.game_W = torch.randn(9, latent_dim, generator=g) * 0.15
        self.game_E = torch.randn(18, latent_dim, generator=g) * 0.25
        self.cua_W = torch.randn(4, latent_dim, generator=g) * 0.20
        self.cua_evt_E = torch.randn(6, latent_dim, generator=g) * 0.20

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed + idx)
        # 40% CUA, 30% ROBO, 30% GAMING
        r = idx % 10
        if r < 4:
            dom = int(Domain.CUA)
        elif r < 7:
            dom = int(Domain.ROBO)
        else:
            dom = int(Domain.GAMING)

        t_act = self.seq_len - 1
        action_cont = torch.zeros(t_act, 9, dtype=torch.float32)
        action_disc1 = torch.zeros(t_act, dtype=torch.long)
        action_disc2 = torch.zeros(t_act, dtype=torch.long)

        z0 = torch.randn(self.spatial_tokens, self.latent_dim, generator=g) * 0.2
        latents = [z0]

        for t in range(t_act):
            if dom == int(Domain.ROBO):
                a = torch.empty(7).uniform_(-1.0, 1.0, generator=g)
                action_cont[t, :7] = a
                delta = (a @ self.robo_W).unsqueeze(0)
            elif dom == int(Domain.GAMING):
                a_vec = torch.empty(9).uniform_(-1.0, 1.0, generator=g)
                a = int(torch.randint(0, 18, (1,), generator=g).item())
                action_cont[t, :9] = a_vec
                action_disc1[t] = a
                delta = (a_vec @ self.game_W + self.game_E[a]).unsqueeze(0)
            else:
                xy = torch.empty(4).uniform_(0.0, 1.0, generator=g)
                evt = int(torch.randint(0, 6, (1,), generator=g).item())
                key = int(torch.randint(0, 128, (1,), generator=g).item())
                action_cont[t, :4] = xy
                action_disc1[t] = evt
                action_disc2[t] = key
                delta = (xy @ self.cua_W + self.cua_evt_E[evt]).unsqueeze(0)

            z_next = latents[-1] + delta
            latents.append(z_next)

        return {
            "latents": torch.stack(latents, dim=0),
            "domain_id": torch.tensor(dom, dtype=torch.long),
            "action_cont": action_cont,
            "action_disc1": action_disc1,
            "action_disc2": action_disc2,
        }
