"""S-06: Fair LoRA-SFT Qwen3.5-2B Baseline vs JEPA & Hybrid (Closes D-01!).

Run inside transformers >= 5.x + peft env (e.g. vllm_qwen):
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python scripts/run_qwen35_lora_sft.py \
      --vlm Qwen/Qwen3.5-2B --out-json benchmarks/sweep_S06_qwen35_lora_pareto.json

Trains LoRA (r=16, alpha=32) on matched in-domain demonstrations across:
  - Goal-Conditioned ARC-Ops (side-by-side Curr | Goal RGB -> next primitive op)
  - 2048 (64px upscaled RGB -> expert move UP/DOWN/LEFT/RIGHT)
  - Sokoban (64px upscaled Curr | Goal RGB -> expert move UP/DOWN/LEFT/RIGHT)
Then evaluates strictly held-out unseen puzzles/seeds on BOTH:
  - Accuracy / Score (comparing directly against Zero-Shot Qwen3.5-2B & MicroJEPA!)
  - Real wall-clock inference latency (ms/step, FPS)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from latentlab.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv
from latentlab.envs.game2048 import ACTION_NAMES_2048, Game2048Env
from latentlab.envs.sokoban import SOKOBAN_ACTION_NAMES, SokobanEnv


def _concat_side_by_side(img_a: np.ndarray, img_b: np.ndarray, size: int = 128) -> Image.Image:
    a = Image.fromarray(img_a).resize((size, size), Image.NEAREST)
    b = Image.fromarray(img_b).resize((size, size), Image.NEAREST)
    canvas = Image.new("RGB", (size * 2 + 4, size), (240, 240, 240))
    canvas.paste(a, (0, 0))
    canvas.paste(b, (size + 4, 0))
    return canvas


def _parse_choice(text: str, choices: List[str]) -> int:
    up = text.upper()
    for i, c in enumerate(choices):
        if re.search(rf"\b{re.escape(c.upper())}\b", up):
            return i
    return 0


def build_multitask_sft_samples(n_arc: int = 360, n_2048: int = 240, n_soko: int = 240, seed: int = 42) -> List[Tuple[Image.Image, str, str]]:
    rng = np.random.default_rng(seed)
    samples: List[Tuple[Image.Image, str, str]] = []

    # 1. ARC-Ops (training split ONLY — zero overlap with evaluation/!)
    env_a = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="training", grid_size=10, seed=seed)
    for i in range(n_arc):
        depth = int(rng.choice([1, 2, 3], p=[0.4, 0.35, 0.25]))
        env_a.rng = np.random.default_rng(seed + i * 13)
        g0, g_goal, prog = env_a.reset(depth=depth, grid_idx=i % 400)
        img = _concat_side_by_side(ARCWorldEnv.render_rgb(g0, 64), ARCWorldEnv.render_rgb(g_goal, 64), size=128)
        prompt = f"ARC grid transform. Left=current, Right=goal. Allowed ops: {', '.join(ARC_ACTION_NAMES)}. Output ONLY the next op:"
        samples.append((img, prompt, ARC_ACTION_NAMES[prog[0]]))

    # 2. 2048 (expert heuristic moves on training seeds 1..500)
    from latentlab.envs.game2048 import expert_action_2048
    collected = 0
    ep = 0
    while collected < n_2048:
        ep += 1
        env2 = Game2048Env(seed=100 + ep)
        for _ in range(40):
            leg = env2.legal_actions()
            if not leg:
                break
            a_exp = expert_action_2048(env2.board)
            if rng.random() < 0.35:
                img = Image.fromarray(Game2048Env.render_rgb(env2.board, 64)).resize((192, 192), Image.NEAREST)
                samples.append((img, "2048 game screenshot. Output ONLY the best move: UP, DOWN, LEFT, or RIGHT:", ACTION_NAMES_2048[a_exp]))
                collected += 1
                if collected >= n_2048:
                    break
            _, _, done, _ = env2.step(a_exp)
            if done:
                break

    # 3. Sokoban (training seeds 1..400, strictly disjoint from eval 50000+!)
    env_s = SokobanEnv(size=7, num_boxes=1, seed=seed)
    for i in range(n_soko):
        env_s.reset(seed=seed + i * 17, min_steps=2, max_steps=7)
        if not env_s.optimal_plan:
            continue
        img = _concat_side_by_side(SokobanEnv.render_rgb(env_s.to_grid(), 64), SokobanEnv.render_rgb(env_s.goal_grid(), 64), size=128)
        samples.append((img, "Sokoban. Left=current, Right=goal. Output ONLY the next move: UP, DOWN, LEFT, or RIGHT:", SOKOBAN_ACTION_NAMES[env_s.optimal_plan[0]]))

    rng.shuffle(samples)
    return samples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vlm", type=str, default="Qwen/Qwen3.5-2B")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-lr", type=float, default=1.5e-4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--out-json", type=str, default="benchmarks/sweep_S06_qwen35_lora_pareto.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[S-06] Loading {args.vlm} + LoRA r={args.lora_r} lr={args.lora_lr}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.vlm, trust_remote_code=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.vlm, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)

    samples = build_multitask_sft_samples(n_arc=480, n_2048=320, n_soko=320, seed=42)
    print(f"[S-06] Built {len(samples)} in-domain VLM SFT examples (zero val overlap!)", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    def _encode_example(img: Image.Image, prompt: str, answer: str | None = None) -> Dict[str, torch.Tensor]:
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        if answer is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
            full_txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            p_txt = processor.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
            inp = processor(text=[full_txt], images=[img], return_tensors="pt")
            inp_p = processor(text=[p_txt], images=[img], return_tensors="pt")
            labels = inp["input_ids"].clone()
            p_len = inp_p["input_ids"].shape[1]
            labels[:, :p_len] = -100
            inp["labels"] = labels
            return {k: v.to(device) for k, v in inp.items()}
        else:
            p_txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = processor(text=[p_txt], images=[img], return_tensors="pt")
            return {k: v.to(device) for k, v in inp.items()}

    # Train (grad accum = 8)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lora_lr, weight_decay=0.01)
    t0 = time.perf_counter()
    grad_accum = 8
    total_steps = args.epochs * len(samples)
    losses = []
    opt.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        rng_ep = np.random.default_rng(42 + ep)
        order = rng_ep.permutation(len(samples))
        for si, idx in enumerate(order):
            img, prm, ans = samples[int(idx)]
            batch = _encode_example(img, prm, ans)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / float(grad_accum)
            loss.backward()
            losses.append(float(out.loss.item()))
            if (si + 1) % grad_accum == 0 or (si + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"[S-06 Epoch {ep + 1}/{args.epochs}] mean_loss={np.mean(losses[-len(order):]):.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    train_s = time.perf_counter() - t0
    model.eval()

    @torch.no_grad()
    def _predict(img: Image.Image, prompt: str, choices: List[str], max_new: int = 8) -> Tuple[int, float]:
        inp = _encode_example(img, prompt, answer=None)
        tp0 = time.perf_counter()
        gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - tp0) * 1000.0
        txt = processor.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return _parse_choice(txt, choices), ms

    # --- Eval 1: Goal-Conditioned ARC-Ops (60 unseen evaluation/ puzzles, H=2,3) ---
    env_a = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777)
    arc_hits, arc_ms, arc_step1_hits = [], [], []
    for i in range(60):
        depth = 2 if i < 30 else 3
        env_a.rng = np.random.default_rng(777 + i * 31)
        g0, g_goal, prog = env_a.reset(depth=depth, grid_idx=i)
        env_a.curr = g0.copy()
        solved = False
        for si in range(depth):
            img = _concat_side_by_side(ARCWorldEnv.render_rgb(env_a.curr, 64), ARCWorldEnv.render_rgb(g_goal, 64), size=128)
            a, ms = _predict(img, f"ARC grid transform. Left=current, Right=goal. Allowed ops: {', '.join(ARC_ACTION_NAMES)}. Output ONLY the next op:", ARC_ACTION_NAMES)
            arc_ms.append(ms)
            if si == 0:
                arc_step1_hits.append(int(a == prog[0]))
            _, _, solved = env_a.step(a)
            if solved:
                break
        arc_hits.append(int(solved))

    # --- Eval 2: 2048 (10 unseen seeds 10000..10009, capped 120 moves for latency budget) ---
    s2048_scores, s2048_ms = [], []
    for g in range(10):
        env2 = Game2048Env(seed=10000 + g)
        for _ in range(120):
            leg = env2.legal_actions()
            if not leg:
                break
            img = Image.fromarray(Game2048Env.render_rgb(env2.board, 64)).resize((192, 192), Image.NEAREST)
            a, ms = _predict(img, "2048 game screenshot. Output ONLY the best move: UP, DOWN, LEFT, or RIGHT:", ACTION_NAMES_2048, max_new=4)
            s2048_ms.append(ms)
            if a not in leg:
                a = leg[0]
            _, _, done, _ = env2.step(a)
            if done:
                break
        s2048_scores.append(env2.score)

    # --- Eval 3: Sokoban (40 unseen levels 50000+i*29) ---
    env_s = SokobanEnv(size=7, num_boxes=1, seed=50000)
    sok_hits, sok_ms = [], []
    for i in range(40):
        env_s.reset(seed=50000 + i * 29, min_steps=3, max_steps=8)
        solved = False
        for _ in range(12):
            img = _concat_side_by_side(SokobanEnv.render_rgb(env_s.to_grid(), 64), SokobanEnv.render_rgb(env_s.goal_grid(), 64), size=128)
            a, ms = _predict(img, "Sokoban. Left=current, Right=goal. Output ONLY the next move: UP, DOWN, LEFT, or RIGHT:", SOKOBAN_ACTION_NAMES, max_new=4)
            sok_ms.append(ms)
            _, _, solved = env_s.step(a)
            if solved:
                break
        sok_hits.append(int(solved))

    report = {
        "sweep": "S-06_qwen35_2b_lora_sft",
        "vlm": args.vlm,
        "lora_r": args.lora_r,
        "lora_lr": args.lora_lr,
        "epochs": args.epochs,
        "n_train_samples": len(samples),
        "total_train_steps": total_steps,
        "train_time_s": round(train_s, 1),
        "arc_ops_lora_sft": {
            "n_puzzles": 60,
            "step1_acc_pct": round(100.0 * float(np.mean(arc_step1_hits)), 1),
            "closed_loop_solve_pct": round(100.0 * float(np.mean(arc_hits)), 1),
            "ms_per_step": round(float(np.mean(arc_ms)), 1),
            "fps": round(1000.0 / max(1e-3, float(np.mean(arc_ms))), 2),
        },
        "game2048_lora_sft": {
            "n_seeds": 10,
            "max_moves_cap": 120,
            "avg_score": round(float(np.mean(s2048_scores)), 1),
            "peak_score": int(np.max(s2048_scores)),
            "ms_per_step": round(float(np.mean(s2048_ms)), 1),
            "fps": round(1000.0 / max(1e-3, float(np.mean(s2048_ms))), 2),
        },
        "sokoban_lora_sft": {
            "n_levels": 40,
            "solve_pct": round(100.0 * float(np.mean(sok_hits)), 1),
            "ms_per_step": round(float(np.mean(sok_ms)), 1),
            "fps": round(1000.0 / max(1e-3, float(np.mean(sok_ms))), 2),
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(f"\n=== S-06 DONE ===\n{json.dumps(report, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
