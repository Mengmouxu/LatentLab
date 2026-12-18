"""Evaluate Qwen3.5-2B (Ultra-Small SOTA VLM) Across 2048, Sokoban, and Real-World Held-Out Mind2Web CUA.

Provides an apples-to-apples speed + control comparison against LatentDive MicroJEPA (2048 / Sokoban)
and 321M Macro LatentDive V-JEPA 2 (Real-World Mind2Web Desktop CUA Skydive).

Run with transformers >= 5.x env (e.g. vllm_qwen):
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/run_qwen35_multidomain.py
"""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from latentdive.envs.game2048 import ACTION_NAMES_2048, Game2048Env
from latentdive.envs.sokoban import SOKOBAN_ACTION_NAMES, SokobanEnv


def parse_dir(text: str, names: list[str], fallback: int = 0) -> int:
    u = text.upper()
    for i, nm in enumerate(names):
        if re.search(rf"\b{nm}\b", u):
            return i
    return fallback


def main() -> None:
    device = torch.device("cuda:0")
    out_dir = Path("./outputs/paradigm_showdown")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = "Qwen/Qwen3.5-2B"

    print(f"[Qwen3.5-Multi] Loading {model_id} (BF16) on H200...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    vlm = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    def ask(pil_img: Image.Image, prompt: str, sys_msg: str, max_new: int = 12) -> tuple[str, float]:
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": prompt}]},
        ]
        try:
            chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[chat], images=[pil_img], return_tensors="pt", padding=True).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = vlm.generate(**inp, max_new_tokens=max_new, do_sample=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        txt = processor.batch_decode(out_ids[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()
        return txt, ms

    # Warmup
    _ = ask(Image.fromarray(np.zeros((168, 168, 3), dtype=np.uint8)), "Reply UP", "Output one word only.", 6)

    report = {"vlm_model": model_id}

    # --- 1. 2048 Closed-Loop (5 unseen seeds 10000..10004, crisp 224px board with numbers!) ---
    scores, tiles, ms_2048 = [], [], []
    sys_dir = "You are a terse game controller. Output ONLY one word: UP, DOWN, LEFT, or RIGHT. Never explain."
    for g in range(5):
        env = Game2048Env(seed=10000 + g)
        while not env.is_done() and env.steps < 120:
            legal = env.legal_actions()
            im = Image.fromarray(Game2048Env.render_rgb(env.board, size=224, show_text=True))
            leg_str = ", ".join(ACTION_NAMES_2048[a] for a in legal)
            txt, ms = ask(im, f"Play 2048 to maximize score. Legal moves: [{leg_str}]. Best move (1 word):", sys_dir, 8)
            ms_2048.append(ms)
            a = parse_dir(txt, ACTION_NAMES_2048, fallback=legal[0])
            if a not in legal:
                a = legal[0]
            env.step(a)
        scores.append(env.score)
        tiles.append(int(env.board.max()))
    report["game_2048_zeroshot"] = {
        "n_games": 5,
        "max_steps_cap": 120,
        "avg_score": round(float(np.mean(scores)), 1),
        "best_score": int(np.max(scores)),
        "max_tile_best": int(np.max(tiles)),
        "move_ms": round(float(np.mean(ms_2048)), 1),
        "fps": round(1000.0 / max(1e-3, float(np.mean(ms_2048))), 2),
    }
    print(f"[Qwen3.5-2B 2048] {report['game_2048_zeroshot']}", flush=True)

    # --- 2. Sokoban Closed-Loop (25 strictly unseen 7x7 levels 50000 + i*29) ---
    solved_s, ms_soko = 0, []
    for i in range(25):
        env = SokobanEnv(size=7, num_boxes=1, seed=50000 + i * 29)
        env.reset(seed=50000 + i * 29, min_steps=3, max_steps=8)
        solved = False
        for _ in range(len(env.optimal_plan) + 6):
            im = Image.fromarray(SokobanEnv.render_rgb(env.to_grid(), size=224))
            txt, ms = ask(
                im,
                "Sokoban: blue circle=player, brown square=box, green dot=target. Push box onto target. Next move (UP/DOWN/LEFT/RIGHT only):",
                sys_dir,
                8,
            )
            ms_soko.append(ms)
            a = parse_dir(txt, SOKOBAN_ACTION_NAMES, fallback=0)
            _, _, solved = env.step(a)
            if solved:
                break
        solved_s += int(solved)
    report["sokoban_zeroshot"] = {
        "n_levels": 25,
        "solve_rate_pct": round(100.0 * solved_s / 25.0, 1),
        "move_ms": round(float(np.mean(ms_soko)), 1),
        "fps": round(1000.0 / max(1e-3, float(np.mean(ms_soko))), 2),
    }
    print(f"[Qwen3.5-2B Sokoban] {report['sokoban_zeroshot']}", flush=True)

    # --- 3. Real-World Held-Out Desktop CUA (Multimodal-Mind2Web test_website, 60 real GUI steps!) ---
    import os
    from huggingface_hub import hf_hub_download

    pq_path = os.environ.get("MIND2WEB_PARQUET") or hf_hub_download(
        repo_id="osunlp/Multimodal-Mind2Web",
        filename="data/test_website-00000-of-00004-e0bfff7049abbef8.parquet",
        repo_type="dataset",
    )
    tbl = pq.read_table(pq_path, columns=["screenshot", "operation", "confirmed_task", "target_action_reprs"])
    sys_cua = "You are a desktop GUI controller. Output ONLY one event word: CLICK, TYPE, or SELECT. Never explain."
    cua_ops = ["CLICK", "TYPE", "SELECT"]
    hits_nl, hits_vis, total_cua = 0, 0, 0
    ms_cua_nl, ms_cua_vis = [], []

    for row_i in range(min(90, tbl.num_rows)):
        if total_cua >= 60:
            break
        op_raw = tbl["operation"][row_i].as_py()
        op_d = json.loads(op_raw) if isinstance(op_raw, str) else op_raw
        gt_op = str(op_d.get("op", "")).upper()
        if gt_op not in cua_ops:
            continue
        sc_raw = tbl["screenshot"][row_i].as_py()
        img_bytes = sc_raw["bytes"] if isinstance(sc_raw, dict) else sc_raw
        pil_sc = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((384, 384), Image.LANCZOS)
        task_txt = str(tbl["confirmed_task"][row_i].as_py())[:180]

        # With real Mind2Web English task description (Qwen's home turf!)
        t_nl, m_nl = ask(pil_sc, f"User goal: {task_txt}\nWhat is the next GUI event type? Output ONLY CLICK, TYPE, or SELECT:", sys_cua, 8)
        ms_cua_nl.append(m_nl)
        pred_nl = cua_ops[parse_dir(t_nl, cua_ops, fallback=0)]
        hits_nl += int(pred_nl == gt_op)

        # Pure visual-only (first 30, apples-to-apples speed/no-text check)
        if total_cua < 30:
            t_v, m_v = ask(pil_sc, "Looking only at this webpage screenshot, predict the next GUI event (CLICK, TYPE, or SELECT):", sys_cua, 8)
            ms_cua_vis.append(m_v)
            pred_v = cua_ops[parse_dir(t_v, cua_ops, fallback=0)]
            hits_vis += int(pred_v == gt_op)
        total_cua += 1

    report["real_mind2web_cua_heldout"] = {
        "n_steps": total_cua,
        "event_acc_with_english_task_pct": round(100.0 * hits_nl / max(1, total_cua), 1),
        "event_acc_visual_only_pct": round(100.0 * hits_vis / 30.0, 1),
        "inference_ms_384px": round(float(np.mean(ms_cua_nl)), 1),
        "fps_384px": round(1000.0 / max(1e-3, float(np.mean(ms_cua_nl))), 2),
        "note": "Compare vs LatentDive 321M V-JEPA 2 CUA Skydive: 80.3% IDM / 78.0% Policy @ 0.48 ms (2,097 FPS)!",
    }
    print(f"[Qwen3.5-2B Real Mind2Web CUA] {report['real_mind2web_cua_heldout']}", flush=True)

    (out_dir / "showdown_qwen35_multidomain.json").write_text(json.dumps(report, indent=2))
    print("\n=== SAVED showdown_qwen35_multidomain.json ===\n" + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
