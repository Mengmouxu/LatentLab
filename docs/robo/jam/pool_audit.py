"""Forecast JAM Robo v2 VISReg pool sizes and valid anchors from episode lengths.

Use audit(ds["ep_ln"]) for one task in collection order. The default schedule
uses 540 joint updates on one GPU with 64 clips per update and no gathering.
Each clip has 16 observation slots at stride 2. Policy and motion span 4 ticks.
Counts cover each full batch. The sampler follows JAM ac0b960, one source,
epoch zero, every eligible start, complete labels and no dropped frames.

Duplicate fractions count repeated (episode, tick) keys within an update, before
pool shuffling. The same tick can have different histories in different clips.
These counts describe coverage only. Latent quality requires model outputs.
"""

import argparse
import json
import math

import numpy as np


def _summary(values):
    x = np.asarray(values, dtype=float)
    return {
        key: round(float(value), 3)
        for key, value in zip(
            ("mean", "p10", "p50", "p90"), (x.mean(), *np.percentile(x, [10, 50, 90]))
        )
    }


def _indices(ep_ln, batch, steps, seed, stride=2):
    # Mirrors UniformAnchorBatchSampler._iter_one_source at the pinned commit.
    cumulative = np.cumsum(np.maximum(ep_ln - stride, 0))
    total = int(cumulative[-1])
    order = np.concatenate(
        [
            np.random.default_rng(seed + k * 100003).permutation(total)
            for k in range(math.ceil(batch * steps / total))
        ]
    )[: batch * steps].reshape(steps, batch)
    ep = np.searchsorted(cumulative, order, side="right")
    start = order - np.r_[0, cumulative[:-1]][ep]
    return ep, start


def _stats(mask, keys, cap):
    count = mask.sum(axis=(1, 2))
    pools = np.where(count < 2, 0, (count + cap - 1) // cap)
    if (pools > count // 2).any():
        raise ValueError("Cannot partition the batch into groups of at least two")
    active = pools > 0
    n, p = count[active], pools[active]
    unique = np.array([np.unique(ids[m]).size for ids, m in zip(keys, mask)])
    repeated = (count - unique) / np.maximum(count, 1)
    return {
        "valid_descriptors": _summary(count),
        "unique_episode_tick_pairs": _summary(unique),
        "repeated_fraction_per_nonempty_step": _summary(repeated[count > 0])
        if count.any()
        else None,
        "pools_per_step": _summary(pools),
        "smallest_group_per_active_step": _summary(n // p) if n.size else None,
        "largest_group_per_active_step": _summary((n + p - 1) // p) if n.size else None,
        "inactive_steps": int((~active).sum()),
    }


def audit(
    ep_ln, *, batch=64, length=16, seed=42, steps=540, cap=256, stride=2, horizon=4
):
    """Return a single report. Pass the clip count per update in batch."""
    lens = np.asarray(ep_ln)
    if lens.dtype.kind not in "iu" or (
        lens.dtype.kind == "u" and np.any(lens > np.iinfo(np.int64).max)
    ):
        raise ValueError("Episode lengths must be integers representable in int64")
    lens = lens.astype(np.int64, copy=False)
    if lens.ndim != 1 or not lens.size or np.any(lens < 6):
        raise ValueError("Expected Robo v2 episode lengths, each at least 6")
    if min(batch, steps) < 1 or cap < 2 or length < 2:
        raise ValueError("Invalid batch, steps, pool cap or window length")
    if not 0 < stride <= horizon or horizon % stride or horizon // stride >= length:
        raise ValueError(
            "The horizon must land on a sampled observation inside the window"
        )
    if np.max(lens) <= horizon:
        raise ValueError("No episode contains a complete policy transition")
    lag = horizon // stride
    ep, start = _indices(lens, batch, steps, seed, stride)
    tick = start[..., None] + stride * np.arange(length)
    z = tick < lens[ep, None]
    # Complete contiguous labels and no missing frames within an episode.
    # The difference at tick i needs the observed endpoint i + horizon.
    d = z[..., lag:]
    world = z[..., 1:].sum(axis=(1, 2))
    policy = d.sum(axis=(1, 2))
    absolute = np.r_[0, np.cumsum(lens)[:-1]][ep, None] + tick
    return {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "length": length,
        "stride": stride,
        "policy_and_motion_horizon": horizon,
        "context": length - lag,
        "cap": cap,
        "episodes": len(lens),
        "rows": int(lens.sum()),
        "episodes_per_step": _summary([len(np.unique(row)) for row in ep]),
        "valid_world_anchors_per_step": _summary(world),
        "valid_policy_anchors_per_step": _summary(policy),
        "total_world_anchors": int(world.sum()),
        "total_policy_anchors": int(policy.sum()),
        "state": _stats(z, absolute, cap),
        "difference": _stats(d, absolute[..., :-lag], cap),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    inp = cli.add_mutually_exclusive_group(required=True)
    inp.add_argument("--lengths", help="Path to ep_ln.npy (no images or labels)")
    inp.add_argument(
        "--example", action="store_true", help="75 synthetic episodes of 32 ticks"
    )
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--cap", type=int, default=256)
    args = cli.parse_args()
    lens = [32] * 75 if args.example else np.load(args.lengths, allow_pickle=False)
    report = audit(lens, seed=args.seed, cap=args.cap)
    print(
        json.dumps(
            {
                "synthetic_example": args.example,
                "ranks": 1,
                "clips_per_rank": report["batch"],
                "ddp_gather": False,
                "results": [report],
            },
            indent=2,
        )
    )
