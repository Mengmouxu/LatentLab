"""SOTA Ultra-Small Qwen VLM (Qwen3.5-0.8B / Qwen3.5-2B) vs JEPA + System-2 LLM x System-1 JEPA Hybrid.

Run with transformers >= 5.x env (e.g. vllm_qwen):
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /pfs/echo_folder/weiyang/Miniconda3/envs/vllm_qwen/bin/python \
      scripts/run_vlm_jepa_hybrid.py --vlm Qwen/Qwen3.5-0.8B
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from latentdive.envs.arc_agi import ARC_ACTION_NAMES, ARCWorldEnv
from latentdive.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel


def to_tensor_img(img_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_u8).permute(2, 0, 1).float().div_(255.0)

NATURAL_PHRASES = {
    0: ["rotate the pattern 90 degrees counter-clockwise", "turn the grid sideways by 90 degrees"],
    1: ["flip the whole grid horizontally left-to-right", "mirror the whole image left to right"],
    2: ["flip the grid vertically upside down", "invert the grid top to bottom"],
    3: ["shift all blocks up by one cell", "nudge the pattern upward by one row"],
    4: ["shift all blocks down by one cell", "move the pattern one row down"],
    5: ["shift everything left by one column", "slide the grid one column left"],
    6: ["shift everything right by one column", "slide the grid one column right"],
    7: ["drop all colored blocks down under gravity", "let the tiles fall to the bottom"],
    8: ["pull all blocks to the right edge with gravity", "pack tiles toward the right wall"],
    9: ["cycle all object colors to the next hue", "recolor every colored block"],
    10: ["hollow out solid blocks to leave only their outline", "keep only the border of filled shapes"],
    11: ["mirror the left half symmetrically onto the right half", "reflect the left half onto the right"],
}


def build_nl_instruction(prog: List[int], seed: int) -> str:
    rng = np.random.default_rng(seed)
    # Give high-level natural-language intent (deliberately unordered/conversational so visual spatial order matters!)
    shuffled = list(prog)
    rng.shuffle(shuffled)
    phrases = [NATURAL_PHRASES[a][int(rng.integers(0, 2))] for a in shuffled]
    if len(phrases) == 2:
        return f"To reach the target grid on the right, combine these ideas (pick the right order!): {phrases[0]}; {phrases[1]}."
    return f"To transform the left grid into the right target, use these 3 ideas (determine the exact order from the images!): {phrases[0]}; {phrases[1]}; {phrases[2]}."


def parse_actions_from_vlm(text: str) -> List[int]:
    upper = text.upper()
    matches = []
    for idx, name in enumerate(ARC_ACTION_NAMES):
        for m in re.finditer(re.escape(name), upper):
            matches.append((m.start(), idx))
    matches.sort(key=lambda x: x[0])
    return [idx for _, idx in matches]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vlm", type=str, default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--n-tasks", type=int, default=80)
    p.add_argument("--out-name", type=str, default="showdown_qwen_jepa_hybrid.json")
    args = p.parse_args()

    device = torch.device("cuda:0")
    out_dir = Path("./outputs/paradigm_showdown")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Qwen-Hybrid] Loading {args.vlm} (BF16) on H200...", flush=True)
    processor = AutoProcessor.from_pretrained(args.vlm)
    vlm = AutoModelForImageTextToText.from_pretrained(
        args.vlm, dtype=torch.bfloat16
    ).to(device).eval()

    print("[Qwen-Hybrid] Loading trained MicroJEPA (ARC-AGI)...", flush=True)
    ckpt = torch.load("./outputs/tiny_benchmarks/micro_jepa_arc.pt", map_location="cpu", weights_only=False)
    jepa = MicroJEPAWorldModel(MicroJEPAConfig(**ckpt["config"])).to(device).eval()
    jepa.load_state_dict(ckpt["model"])

    env_eval = ARCWorldEnv(arc_root="./data_cache/arc_agi", split="evaluation", grid_size=10, seed=777)
    actions_str = ", ".join(ARC_ACTION_NAMES)

    vlm_lat_ms = []
    vlm_only_solved = 0
    vlm_only_cell = []
    vlm_vision_only_solved = 0
    vlm_vision_only_n = 0
    vlm_vision_only_ms = []
    hybrid_nofb_solved = 0
    hybrid_nofb_cell = []
    hybrid_nofb_ms = []
    hybrid_solved = 0
    hybrid_cell = []
    hybrid_jepa_ms = []
    fallback_count = 0
    jepa_unconstrained_ms = []
    jepa_unconstrained_solved = 0
    vlm_recall_hits = 0
    vlm_recall_total = 0
    vlm_full_set_hits = 0
    examples = []

    def query_qwen(pil_img: Image.Image, text_prompt: str, max_new: int = 36) -> tuple[str, float]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a terse visual-action planner. Output ONLY comma-separated action tokens "
                    "from the allowed list. Never write explanations, numbering, or markdown."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": text_prompt},
                ],
            },
        ]
        try:
            chat_txt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            chat_txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat_txt], images=[pil_img], return_tensors="pt", padding=True).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = vlm.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        gen = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
        return gen, ms

    # Warmup Qwen3.5 & JEPA
    _w = Image.fromarray(np.zeros((168, 344, 3), dtype=np.uint8))
    _, _ = query_qwen(_w, "Reply ROT90", max_new=8)
    _zx = jepa.encode(torch.zeros(1, 3, 64, 64, device=device))
    _ = jepa.plan_goal_beam(_zx, _zx, depth=2, beam_width=24)
    torch.cuda.synchronize()

    for i in range(args.n_tasks):
        depth = 2 if i < args.n_tasks // 2 else 3
        env_eval.rng = np.random.default_rng(777 + i * 31)
        g0, g_goal, true_prog = env_eval.reset(depth=depth, grid_idx=i)
        nl_instr = build_nl_instruction(true_prog, seed=100 + i)

        im0 = ARCWorldEnv.render_rgb(g0, size=168)
        img_g = ARCWorldEnv.render_rgb(g_goal, size=168)
        divider = np.full((168, 8, 3), 240, dtype=np.uint8)
        pil_pair = Image.fromarray(np.concatenate([im0, divider, img_g], axis=1))
        fmt_ex = "ROT90, SHIFT_U" if depth == 2 else "FLIP_H, ROT90, GRAV_D"

        # A. Pure Visual-Only Qwen3.5 (balanced: 20 depth-2 + 20 depth-3, NO English hint)
        if (i < 20) or (args.n_tasks // 2 <= i < args.n_tasks // 2 + 20):
            vis_prompt = (
                f"Left is the starting ARC grid, right is the goal ARC grid after {depth} operations.\n"
                f"Allowed actions: [{actions_str}].\n"
                f"Format example: {fmt_ex}\n"
                f"Answer ({depth} tokens only):"
            )
            gen_v, ms_v = query_qwen(pil_pair, vis_prompt, max_new=32)
            vlm_vision_only_ms.append(ms_v)
            vlm_vision_only_n += 1
            p_vis = parse_actions_from_vlm(gen_v)
            env_eval.curr = g0.copy()
            sv = False
            for a in p_vis[:depth]:
                _, _, sv = env_eval.step(a)
                if sv:
                    break
            vlm_vision_only_solved += int(sv)

        # B. Language-Guided Qwen3.5 (System 2 receives the English hint + image pair)
        nl_prompt = (
            f"Left is the current ARC grid, right is the target grid.\n"
            f"User request: {nl_instr}\n"
            f"Allowed actions: [{actions_str}].\n"
            f"Format example: {fmt_ex}\n"
            f"Answer (exact ordered {depth} tokens only):"
        )
        gen_nl, ms_nl = query_qwen(pil_pair, nl_prompt, max_new=36)
        vlm_lat_ms.append(ms_nl)
        pred_seq = parse_actions_from_vlm(gen_nl)

        pred_set = set(pred_seq)
        true_set = set(true_prog)
        if true_set.issubset(pred_set):
            vlm_full_set_hits += 1
        for a in true_set:
            vlm_recall_total += 1
            if a in pred_set:
                vlm_recall_hits += 1

        # 1. Pure Qwen3.5 execution (System 2 alone — no JEPA latent verification)
        env_eval.curr = g0.copy()
        solved_vlm = False
        for a in pred_seq[:depth]:
            _, _, solved_vlm = env_eval.step(a)
            if solved_vlm:
                break
        vlm_only_solved += int(solved_vlm)
        vlm_only_cell.append(float(np.mean(env_eval.curr == g_goal)))

        # 2. Pure JEPA unconstrained visual-only 3-step beam search (full 12-action branching)
        goal64 = ARCWorldEnv.render_rgb(g_goal, size=64)
        z_goal = jepa.encode_target(to_tensor_img(goal64).unsqueeze(0).to(device))
        env_eval.curr = g0.copy()
        torch.cuda.synchronize()
        tj0 = time.perf_counter()
        solved_j = False
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for step_i in range(depth):
                cur64 = ARCWorldEnv.render_rgb(env_eval.curr, size=64)
                z0 = jepa.encode(to_tensor_img(cur64).unsqueeze(0).to(device))
                path, _, _ = jepa.plan_goal_beam(z0, z_goal, depth=depth - step_i, beam_width=24)
                _, _, solved_j = env_eval.step(path[0])
                if solved_j:
                    break
        torch.cuda.synchronize()
        jepa_unconstrained_ms.append((time.perf_counter() - tj0) * 1000.0)
        jepa_unconstrained_solved += int(solved_j)

        # 3a. PURE CONSTRAINED HYBRID (NO FALLBACK): Qwen3.5 narrows 12 -> ~2-3 semantic ops,
        #     JEPA searches ONLY Qwen's candidates to determine physical order!
        cand_ops = sorted(set(pred_seq)) if pred_seq else list(range(len(ARC_ACTION_NAMES)))
        cand_t = torch.tensor(cand_ops, device=device, dtype=torch.long)

        def run_constrained_jepa(allow_fallback: bool) -> tuple[bool, float, float, bool, List[int]]:
            env_eval.curr = g0.copy()
            torch.cuda.synchronize()
            t_start = time.perf_counter()
            s_flag = False
            fb_flag = False
            executed = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for step_i in range(depth):
                    cur64 = ARCWorldEnv.render_rgb(env_eval.curr, size=64)
                    z0 = jepa.encode(to_tensor_img(cur64).unsqueeze(0).to(device))
                    rem = depth - step_i
                    beam_z = z0
                    beam_paths = [[]]
                    best_d = float("inf")
                    best_p = [int(cand_ops[0])]
                    for _ in range(rem):
                        b_c = beam_z.shape[0]
                        z_e = beam_z.repeat_interleave(len(cand_ops), dim=0)
                        a_e = cand_t.repeat(b_c)
                        z_n = jepa.predict_next(z_e, a_e)
                        dists = (z_n.float() - z_goal.float().expand_as(z_n)).abs().mean((1, 2))
                        c_paths = [beam_paths[bi] + [int(cand_ops[ai])] for bi in range(b_c) for ai in range(len(cand_ops))]
                        mv, mi = dists.min(dim=0)
                        if float(mv.item()) < best_d:
                            best_d = float(mv.item())
                            best_p = c_paths[int(mi.item())]
                        k_keep = min(16, z_n.shape[0])
                        top_i = torch.topk(dists, k=k_keep, largest=False).indices
                        beam_z = z_n[top_i]
                        beam_paths = [c_paths[int(ti.item())] for ti in top_i]
                    if allow_fallback and best_d > 0.22:
                        fb_flag = True
                        best_p, _, _ = jepa.plan_goal_beam(z0, z_goal, depth=rem, beam_width=24)
                    executed.append(best_p[0])
                    _, _, s_flag = env_eval.step(best_p[0])
                    if s_flag:
                        break
            torch.cuda.synchronize()
            return s_flag, float(np.mean(env_eval.curr == g_goal)), (time.perf_counter() - t_start) * 1000.0, fb_flag, executed

        s_nf, c_nf, ms_nf, _, exec_nf = run_constrained_jepa(allow_fallback=False)
        hybrid_nofb_solved += int(s_nf)
        hybrid_nofb_cell.append(c_nf)
        hybrid_nofb_ms.append(ms_nf)

        s_h, c_h, ms_h, fb_h, exec_h = run_constrained_jepa(allow_fallback=True)
        hybrid_solved += int(s_h)
        hybrid_cell.append(c_h)
        hybrid_jepa_ms.append(ms_h)
        fallback_count += int(fb_h)

        # Save showcase qualitative examples where Qwen parsed semantics right but failed physical order,
        # and JEPA's millisecond latent simulation fixed it WITHOUT fallback!
        if (not solved_vlm) and s_nf and len(examples) < 5:
            examples.append({
                "task_idx": i,
                "depth": depth,
                "english_prompt": nl_instr,
                "ground_truth_order": [ARC_ACTION_NAMES[a] for a in true_prog],
                "qwen_raw_output": gen_nl.strip(),
                "qwen_parsed_order": [ARC_ACTION_NAMES[a] for a in pred_seq[:depth]],
                "qwen_solved": False,
                "hybrid_jepa_executed_order": [ARC_ACTION_NAMES[a] for a in exec_nf],
                "hybrid_jepa_search_ms": round(ms_nf, 2),
                "hybrid_solved": True,
            })

    report = {
        "vlm_model": args.vlm,
        "n_unseen_tasks": args.n_tasks,
        "pure_vlm_vision_only": {
            "n_tasks": vlm_vision_only_n,
            "exact_solve_pct": round(100.0 * vlm_vision_only_solved / max(1, vlm_vision_only_n), 1),
            "avg_inference_ms": round(float(np.mean(vlm_vision_only_ms)), 1),
            "effective_fps": round(1000.0 / max(1e-3, float(np.mean(vlm_vision_only_ms))), 2),
        },
        "pure_vlm_with_english_hint": {
            "exact_solve_pct": round(100.0 * vlm_only_solved / args.n_tasks, 1),
            "avg_cell_acc_pct": round(100.0 * float(np.mean(vlm_only_cell)), 1),
            "avg_inference_ms": round(float(np.mean(vlm_lat_ms)), 1),
            "effective_fps": round(1000.0 / max(1e-3, float(np.mean(vlm_lat_ms))), 2),
            "semantic_primitive_recall_pct": round(100.0 * vlm_recall_hits / max(1, vlm_recall_total), 1),
            "full_action_set_recall_pct": round(100.0 * vlm_full_set_hits / args.n_tasks, 1),
        },
        "pure_jepa_visual_only": {
            "understands_english_alone": False,
            "exact_solve_with_visual_goal_pct": round(100.0 * jepa_unconstrained_solved / args.n_tasks, 1),
            "avg_search_ms": round(float(np.mean(jepa_unconstrained_ms)), 2),
        },
        "hybrid_strict_pruned_no_fallback": {
            "understands_english": True,
            "exact_solve_pct": round(100.0 * hybrid_nofb_solved / args.n_tasks, 1),
            "avg_cell_acc_pct": round(100.0 * float(np.mean(hybrid_nofb_cell)), 1),
            "sys1_jepa_search_ms": round(float(np.mean(hybrid_nofb_ms)), 2),
            "jepa_search_speedup_from_qwen_pruning_x": round(
                float(np.mean(jepa_unconstrained_ms)) / max(1e-3, float(np.mean(hybrid_nofb_ms))), 2
            ),
        },
        "hybrid_qwen_sys2_plus_jepa_sys1_verified": {
            "understands_english": True,
            "exact_solve_pct": round(100.0 * hybrid_solved / args.n_tasks, 1),
            "avg_cell_acc_pct": round(100.0 * float(np.mean(hybrid_cell)), 1),
            "sys1_jepa_search_ms": round(float(np.mean(hybrid_jepa_ms)), 2),
            "sys2_qwen_once_ms": round(float(np.mean(vlm_lat_ms)), 1),
            "energy_verifier_fallback_pct": round(100.0 * fallback_count / args.n_tasks, 1),
            "jepa_search_speedup_from_qwen_pruning_x": round(
                float(np.mean(jepa_unconstrained_ms)) / max(1e-3, float(np.mean(hybrid_jepa_ms))), 2
            ),
        },
        "qualitative_noncommutative_examples": examples,
    }
    (out_dir / args.out_name).write_text(json.dumps(report, indent=2))
    print(f"\n=== [{args.vlm} vs SYSTEM-2 QWEN + SYSTEM-1 JEPA HYBRID] ===\n" + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
