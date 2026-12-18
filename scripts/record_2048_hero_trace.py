"""Hunt & record a high-score full uncut 2048 closed-loop trace from MicroJEPA (raw 64x64 RGB only).

Uses our trained outputs/tiny_benchmarks/micro_jepa_2048.pt with 3-step 64-branch GPU latent tree search.
Tests unseen seeds in parallel / fast loop on H200, then records full 4-future Mind's Eye telemetry
for the single best uncut game to outputs/tiny_benchmarks/trace_2048_hero.pt.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from latentdive.envs.game2048 import Game2048Env, move_board
from latentdive.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel


def to_tensor_img(img_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_u8).permute(2, 0, 1).float().div_(255.0)


@torch.no_grad()
def play_episode(
    model: MicroJEPAWorldModel,
    device: torch.device,
    seed: int,
    record_full: bool = False,
) -> dict:
    env = Game2048Env(seed=seed)
    a_all4 = torch.arange(4, device=device)

    boards = [env.board.copy()]
    scores = [0]
    raw64_list = []
    dreams4_list = []
    q_probs_list = []
    legal_list = []
    acts_list = []
    rewards_list = []
    merged_masks = []
    plan_ms_list = []

    while not env.is_done() and env.steps < 1600:
        legal = env.legal_actions()
        rgb64 = Game2048Env.render_rgb(env.board, size=64, show_text=False)
        xt = to_tensor_img(rgb64).unsqueeze(0).to(device)

        if record_full:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0 = model.encode(xt)
            _, q_t, _ = model.plan_value_tree(z0, depth=3, gamma=0.95)
            mask = torch.full((4,), -1e9, device=device)
            mask[legal] = 0.0
            act = int((q_t.float() + mask).argmax().item())
        if record_full:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        if record_full:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z1_all4 = model.predict_next(z0.expand(4, -1, -1), a_all4)
                d4 = (model.pixel_probe(z1_all4).float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            q_prob = F.softmax((q_t.float() + mask) * 2.0, dim=-1).cpu().numpy().astype(np.float32)
            l_mask = np.array([a in legal for a in range(4)], dtype=bool)

            # Identify cells that increased via merge for visual glow feedback
            pre_board = env.board.copy()
            slid_board, rew, _ = move_board(pre_board, act)
            merged_mask = (slid_board > 0) & (slid_board > pre_board) & (slid_board >= 8)

            raw64_list.append(rgb64)
            dreams4_list.append(d4)
            q_probs_list.append(q_prob)
            legal_list.append(l_mask)
            acts_list.append(act)
            rewards_list.append(int(rew))
            merged_masks.append(merged_mask)
            plan_ms_list.append(float(ms))

        _, _, done, _ = env.step(act)
        if record_full:
            boards.append(env.board.copy())
            scores.append(int(env.score))

    out = {
        "seed": seed,
        "final_score": int(env.score),
        "max_tile": int(env.board.max()),
        "n_moves": int(env.steps),
    }
    if record_full:
        out.update(
            {
                "boards": np.stack(boards, axis=0),             # (T+1, 4, 4)
                "scores": np.array(scores, dtype=np.int32),     # (T+1,)
                "raw64": np.stack(raw64_list, axis=0),          # (T, 64, 64, 3)
                "dreams4": np.stack(dreams4_list, axis=0),      # (T, 4, 64, 64, 3)
                "q_probs": np.stack(q_probs_list, axis=0),      # (T, 4)
                "legal": np.stack(legal_list, axis=0),          # (T, 4)
                "acts": np.array(acts_list, dtype=np.int32),    # (T,)
                "rewards": np.array(rewards_list, dtype=np.int32),
                "merged_masks": np.stack(merged_masks, axis=0), # (T, 4, 4)
                "plan_ms": np.array(plan_ms_list, dtype=np.float32),
                "avg_plan_ms": round(float(np.mean(plan_ms_list)), 2),
            }
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=60)
    p.add_argument("--seed-start", type=int, default=1000)
    args = p.parse_args()

    device = torch.device("cuda:0")
    ckpt = torch.load("./outputs/tiny_benchmarks/micro_jepa_2048.pt", map_location="cpu", weights_only=False)
    model = MicroJEPAWorldModel(MicroJEPAConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])

    # Warmup
    _z = model.encode(torch.zeros(1, 3, 64, 64, device=device))
    _ = model.plan_value_tree(_z, depth=3)
    torch.cuda.synchronize()

    best = {"final_score": -1, "max_tile": 0, "seed": args.seed_start}
    t0 = time.perf_counter()
    for i in range(args.n_seeds):
        sd = args.seed_start + i
        res = play_episode(model, device, seed=sd, record_full=False)
        if (res["max_tile"], res["final_score"]) > (best["max_tile"], best["final_score"]):
            best = res
            print(
                f"[NEW BEST] seed={sd} | max_tile={res['max_tile']} | score={res['final_score']} | moves={res['n_moves']} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        elif (i + 1) % 15 == 0:
            print(f"[Scan {i+1}/{args.n_seeds}] best so far: tile={best['max_tile']}, score={best['final_score']} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"\nRecording FULL 4-future Mind's Eye telemetry for winning seed={best['seed']}...", flush=True)
    hero = play_episode(model, device, seed=best["seed"], record_full=True)
    out_path = Path("./outputs/tiny_benchmarks/trace_2048_hero.pt")
    torch.save(hero, out_path)
    print(
        f"Saved hero 2048 trace -> {out_path} | seed={hero['seed']} | max_tile={hero['max_tile']} | "
        f"final_score={hero['final_score']} | moves={hero['n_moves']} | avg_plan_ms={hero['avg_plan_ms']} ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
