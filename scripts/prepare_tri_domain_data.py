"""Download & extract real V-JEPA 2 spatial latents across LIBERO (Robo), ViZDoom (Gaming), and Mind2Web+AndroidControl (CUA).

Run with:
  torchrun --nproc_per_node=4 scripts/prepare_tri_domain_data.py --output-dir ./data_cache
"""

from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from safetensors.torch import save_file

from latentdive.adapters.actions import Domain, MAX_CONT_DIM
from latentdive.encoders.vjepa2 import VJEPA2SpatialEncoder, overlay_cua_cursor

SEQ_LEN = 6  # context_frames=3 + rollout_horizon=3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare real tri-domain V-JEPA 2 latents on 4x H200.")
    p.add_argument("--backbone", type=str, default="facebook/vjepa2-vitg-fpc64-384")
    p.add_argument("--output-dir", type=str, default="./data_cache")
    p.add_argument("--spatial-pool-stride", type=int, default=2)
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--libero-episodes", type=int, default=80)
    p.add_argument("--vizdoom-episodes", type=int, default=24)
    p.add_argument("--mind2web-train-shards", type=int, default=12)
    p.add_argument("--mind2web-val-shards", type=int, default=3)
    p.add_argument("--android-train-shards", type=int, default=14)
    p.add_argument("--android-val-shards", type=int, default=3)
    p.add_argument("--encode-chunk", type=int, default=48)
    return p.parse_args()


def pil_to_tensor_01(img: Image.Image, res: int) -> torch.Tensor:
    img = img.convert("RGB").resize((res, res), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)


def bgr_to_tensor_01(frame_bgr: np.ndarray, res: int) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (res, res), interpolation=cv2.INTER_LINEAR)
    arr = rgb.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def quantize_vizdoom_action(a9: np.ndarray) -> int:
    """Map 9-dim ViZDoom action vector into 18 clean maneuver buckets (move/strafe/turn/fire)."""
    # Typical ViZDoom APPO vector: binary buttons + continuous turn delta in last dim
    fire = int(a9[0] > 0.5)
    fwd = int(a9[1] > 0.5) if len(a9) > 1 else 0
    strafe = 0
    if len(a9) > 3:
        if a9[2] > 0.5:
            strafe = 1
        elif a9[3] > 0.5:
            strafe = 2
    turn = 1
    if len(a9) >= 9:
        if a9[8] < -0.15:
            turn = 0
        elif a9[8] > 0.15:
            turn = 2
    bucket = (fire * 9) + (fwd * 3) + turn
    if strafe > 0 and fwd == 0:
        bucket = (fire * 9) + 6 + (strafe - 1)
    return int(bucket % 18)


def slice_episode_to_clips(
    frames_lat: torch.Tensor,
    act_cont: torch.Tensor,
    act_d1: torch.Tensor,
    act_d2: torch.Tensor,
    step_stride: int = 2,
    max_clips: int = 40,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Slice an encoded episode (T, S, D) into fixed SEQ_LEN=6 clips."""
    t_len = frames_lat.shape[0]
    if t_len < 4:
        return []
    # Pad short 4-5 frame real GUI trajectories at the beginning with idle frame 0
    if t_len < SEQ_LEN:
        pad_n = SEQ_LEN - t_len
        frames_lat = torch.cat([frames_lat[:1].expand(pad_n, -1, -1), frames_lat], dim=0)
        z_c = torch.zeros(pad_n, MAX_CONT_DIM, dtype=torch.float32)
        z_d = torch.zeros(pad_n, dtype=torch.long)
        act_cont = torch.cat([z_c, act_cont], dim=0)
        act_d1 = torch.cat([z_d, act_d1], dim=0)
        act_d2 = torch.cat([z_d, act_d2], dim=0)
        t_len = SEQ_LEN

    starts = list(range(0, t_len - SEQ_LEN + 1, max(1, step_stride)))
    if len(starts) > max_clips:
        idxs = np.linspace(0, len(starts) - 1, max_clips, dtype=int)
        starts = [starts[i] for i in idxs]

    clips = []
    for s in starts:
        e = s + SEQ_LEN
        clips.append(
            (
                frames_lat[s:e],
                act_cont[s : e - 1],
                act_d1[s : e - 1],
                act_d2[s : e - 1],
            )
        )
    return clips


def save_shard(
    clips: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    domain: Domain,
    out_path: Path,
) -> int:
    if not clips:
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shard = {
        "latents": torch.stack([c[0] for c in clips], dim=0).to(torch.bfloat16).contiguous(),
        "domain_id": torch.full((len(clips),), int(domain), dtype=torch.long),
        "action_cont": torch.stack([c[1] for c in clips], dim=0).to(torch.float32).contiguous(),
        "action_disc1": torch.stack([c[2] for c in clips], dim=0).to(torch.long).contiguous(),
        "action_disc2": torch.stack([c[3] for c in clips], dim=0).to(torch.long).contiguous(),
    }
    save_file(shard, str(out_path))
    return len(clips)


def download_manifest(args: argparse.Namespace) -> Dict[str, Any]:
    """Download all required HF files in parallel on rank 0 and return local paths manifest."""
    api = HfApi()
    manifest: Dict[str, Any] = {
        "libero_train": [],
        "libero_val": [],
        "vizdoom_train": [],
        "vizdoom_val": [],
        "mind2web_train": [],
        "mind2web_val": [],
        "android_train": [],
        "android_val": [],
    }

    def dl(repo: str, filename: str) -> str:
        return hf_hub_download(repo, filename, repo_type="dataset")

    tasks = []
    # 1. LIBERO episodes
    n_lib_train = int(args.libero_episodes * 0.8)
    for i in range(args.libero_episodes):
        split = "libero_train" if i < n_lib_train else "libero_val"
        fname = f"data/chunk-000/episode_{i:06d}.parquet"
        tasks.append((split, "physical-intelligence/libero", fname, None))

    # 2. ViZDoom episodes (parquet + mp4 pair)
    n_viz_train = int(args.vizdoom_episodes * 0.75)
    for i in range(args.vizdoom_episodes):
        split = "vizdoom_train" if i < n_viz_train else "vizdoom_val"
        pq_f = f"battle1/data/chunk-000/episode_{i:06d}.parquet"
        mp4_f = f"battle1/videos/chunk-000/observation.images/episode_{i:06d}.mp4"
        tasks.append((split, "Yunncheng/gamewam-vizdoom", pq_f, mp4_f))

    # 3. Multimodal-Mind2Web (official train + test_website/test_domain splits)
    m2w_files = sorted(api.list_repo_files("osunlp/Multimodal-Mind2Web", repo_type="dataset"))
    m2w_train = [f for f in m2w_files if f.startswith("data/train-")][: args.mind2web_train_shards]
    m2w_val = [f for f in m2w_files if f.startswith("data/test_website-")][: args.mind2web_val_shards]
    if len(m2w_val) < args.mind2web_val_shards:
        m2w_val = [f for f in m2w_files if f.startswith("data/test_domain-")][: args.mind2web_val_shards]
    for f in m2w_train:
        tasks.append(("mind2web_train", "osunlp/Multimodal-Mind2Web", f, None))
    for f in m2w_val:
        tasks.append(("mind2web_val", "osunlp/Multimodal-Mind2Web", f, None))

    # 4. AndroidControl (official train + test splits)
    ac_files = sorted(api.list_repo_files("smolagents/android-control", repo_type="dataset"))
    ac_train = [f for f in ac_files if f.startswith("data/train-")][: args.android_train_shards]
    ac_val = [f for f in ac_files if f.startswith("data/test-")][: args.android_val_shards]
    for f in ac_train:
        tasks.append(("android_train", "smolagents/android-control", f, None))
    for f in ac_val:
        tasks.append(("android_val", "smolagents/android-control", f, None))

    print(f"[Manifest] Downloading {len(tasks)} dataset items in parallel...", flush=True)

    def run_item(item):
        split, repo, f1, f2 = item
        p1 = dl(repo, f1)
        if f2 is not None:
            p2 = dl(repo, f2)
            return split, (p1, p2)
        return split, p1

    with ThreadPoolExecutor(max_workers=12) as ex:
        for split, res in ex.map(run_item, tasks):
            manifest[split].append(res)

    for k, v in manifest.items():
        print(f"  {k}: {len(v)} files ready", flush=True)
    return manifest


def process_libero(
    paths: List[str],
    encoder: VJEPA2SpatialEncoder,
    device: torch.device,
    res: int,
    chunk: int,
    vis_dir: Path | None,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    clips = []
    saved_vis = False
    for p in paths:
        tbl = pq.read_table(p, columns=["image", "actions"])
        imgs_col = tbl["image"].to_pylist()
        acts_col = tbl["actions"].to_pylist()

        # Subsample every 3 frames for crisp motion per step
        idxs = list(range(0, len(imgs_col), 3))
        if len(idxs) < SEQ_LEN:
            continue

        frames = []
        raw_rgb_vis = []
        for idx in idxs:
            im = Image.open(io.BytesIO(imgs_col[idx]["bytes"])).convert("RGB")
            frames.append(pil_to_tensor_01(im, res))
            if vis_dir is not None and not saved_vis and len(raw_rgb_vis) < SEQ_LEN:
                raw_rgb_vis.append(np.asarray(im.resize((res, res), Image.BILINEAR), dtype=np.uint8))

        frames_t = torch.stack(frames, dim=0).to(device)
        z = encoder.encode_frames_causal(frames_t, chunk_size=chunk)  # (T, Hp, Wp, D)
        t_len, hp, wp, d = z.shape
        z_flat = z.view(t_len, hp * wp, d).cpu()

        t_act = t_len - 1
        act_cont = torch.zeros(t_act, MAX_CONT_DIM, dtype=torch.float32)
        for i in range(t_act):
            a = acts_col[idxs[i]]
            act_cont[i, :7] = torch.tensor(a[:7], dtype=torch.float32)
        act_d1 = torch.zeros(t_act, dtype=torch.long)
        act_d2 = torch.zeros(t_act, dtype=torch.long)

        ep_clips = slice_episode_to_clips(z_flat, act_cont, act_d1, act_d2, step_stride=2, max_clips=32)
        clips.extend(ep_clips)

        if vis_dir is not None and not saved_vis and ep_clips and len(raw_rgb_vis) == SEQ_LEN:
            vis_dir.mkdir(parents=True, exist_ok=True)
            np.save(vis_dir / "frames.npy", np.stack(raw_rgb_vis, axis=0))
            save_file(
                {
                    "latents": ep_clips[0][0].to(torch.bfloat16),
                    "action_cont": ep_clips[0][1],
                    "action_disc1": ep_clips[0][2],
                    "action_disc2": ep_clips[0][3],
                },
                str(vis_dir / "sample.safetensors"),
            )
            saved_vis = True
    return clips


def process_vizdoom(
    pairs: List[Tuple[str, str]],
    encoder: VJEPA2SpatialEncoder,
    device: torch.device,
    res: int,
    chunk: int,
    vis_dir: Path | None,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    clips = []
    saved_vis = False
    for pq_path, mp4_path in pairs:
        tbl = pq.read_table(pq_path, columns=["action"])
        acts_all = tbl["action"].to_pylist()
        cap = cv2.VideoCapture(mp4_path)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n_usable = min(total_f, len(acts_all))
        if n_usable < SEQ_LEN * 4:
            cap.release()
            continue

        # Sample 180 frames per episode (stride 10 across 2100 frames, reading 30 segments of 6 frames at stride 4)
        n_segs = 60
        seg_starts = np.linspace(0, n_usable - SEQ_LEN * 4 - 1, n_segs, dtype=int)
        needed = sorted({int(s + k * 4) for s in seg_starts for k in range(SEQ_LEN)})

        frame_map: Dict[int, torch.Tensor] = {}
        vis_rgb_map: Dict[int, np.ndarray] = {}
        cur = 0
        need_ptr = 0
        while need_ptr < len(needed):
            ret, bgr = cap.read()
            if not ret:
                break
            if cur == needed[need_ptr]:
                frame_map[cur] = bgr_to_tensor_01(bgr, res)
                if vis_dir is not None and not saved_vis and need_ptr < SEQ_LEN:
                    rgb = cv2.cvtColor(cv2.resize(bgr, (res, res)), cv2.COLOR_BGR2RGB)
                    vis_rgb_map[cur] = rgb
                need_ptr += 1
            cur += 1
        cap.release()

        valid_keys = sorted(frame_map.keys())
        if not valid_keys:
            continue
        frames_t = torch.stack([frame_map[k] for k in valid_keys], dim=0).to(device)
        z_all = encoder.encode_frames_causal(frames_t, chunk_size=chunk)
        _, hp, wp, d = z_all.shape
        z_all = z_all.view(len(valid_keys), hp * wp, d).cpu()
        key_to_idx = {k: i for i, k in enumerate(valid_keys)}

        for s in seg_starts:
            f_ids = [int(s + k * 4) for k in range(SEQ_LEN)]
            if not all(fid in key_to_idx for fid in f_ids):
                continue
            z_clip = torch.stack([z_all[key_to_idx[fid]] for fid in f_ids], dim=0)
            a_cont = torch.zeros(SEQ_LEN - 1, MAX_CONT_DIM, dtype=torch.float32)
            a_d1 = torch.zeros(SEQ_LEN - 1, dtype=torch.long)
            a_d2 = torch.zeros(SEQ_LEN - 1, dtype=torch.long)
            for k in range(SEQ_LEN - 1):
                a_vec = np.asarray(acts_all[f_ids[k]], dtype=np.float32)
                a_cont[k, : min(9, len(a_vec))] = torch.from_numpy(a_vec[:9])
                a_d1[k] = quantize_vizdoom_action(a_vec)
            clips.append((z_clip, a_cont, a_d1, a_d2))

            if vis_dir is not None and not saved_vis and all(fid in vis_rgb_map for fid in f_ids):
                vis_dir.mkdir(parents=True, exist_ok=True)
                np.save(vis_dir / "frames.npy", np.stack([vis_rgb_map[fid] for fid in f_ids], axis=0))
                save_file(
                    {
                        "latents": z_clip.to(torch.bfloat16),
                        "action_cont": a_cont,
                        "action_disc1": a_d1,
                        "action_disc2": a_d2,
                    },
                    str(vis_dir / "sample.safetensors"),
                )
                saved_vis = True
    return clips


def _parse_mind2web_bbox(pos_cands: List[str], img_w: int, img_h: int) -> Tuple[float, float]:
    if not pos_cands:
        return 0.5, 0.5
    try:
        cand = json.loads(pos_cands[0])
        attrs = cand.get("attributes", "{}")
        if isinstance(attrs, str):
            attrs = json.loads(attrs)
        rect = attrs.get("bounding_box_rect", "")
        parts = [float(x) for x in rect.split(",")]
        if len(parts) == 4:
            x, y, w, h = parts
            cx = (x + 0.5 * w) / max(1.0, float(img_w))
            cy = (y + 0.5 * h) / max(1.0, float(img_h))
            return float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0))
    except Exception:
        pass
    return 0.5, 0.5


def process_mind2web(
    paths: List[str],
    encoder: VJEPA2SpatialEncoder,
    device: torch.device,
    res: int,
    chunk: int,
    vis_dir: Path | None,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Process real desktop browser sequential tasks from osunlp/Multimodal-Mind2Web."""
    clips = []
    saved_vis = False
    op_map = {"CLICK": 1, "TYPE": 3, "SELECT": 4, "HOVER": 0, "ENTER": 3}

    for p in paths:
        tbl = pq.read_table(
            p,
            columns=["annotation_id", "target_action_index", "operation", "pos_candidates", "screenshot"],
        )
        rows = tbl.to_pylist()
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[r["annotation_id"]].append(r)

        for ep_rows in grouped.values():
            ep_rows.sort(key=lambda r: int(r["target_action_index"]))
            if len(ep_rows) < 4:
                continue

            frames = []
            cursors = []
            raw_rgb_vis = []
            act_cont_list = []
            act_d1_list = []
            act_d2_list = []

            valid_ep = True
            for step_i, r in enumerate(ep_rows):
                sc = r["screenshot"]
                if not sc or not sc.get("bytes"):
                    valid_ep = False
                    break
                im = Image.open(io.BytesIO(sc["bytes"])).convert("RGB")
                iw, ih = im.size
                cx_full, cy_full = _parse_mind2web_bbox(r["pos_candidates"], iw, ih)

                # Crop a crisp desktop viewport around target y so UI elements stay readable at 384px
                vp_h = min(ih, max(800, int(iw * 0.75)))
                cy_px = cy_full * ih
                top = int(np.clip(cy_px - vp_h * 0.5, 0, max(0, ih - vp_h)))
                crop = im.crop((0, top, iw, top + vp_h))
                cx_vp = cx_full
                cy_vp = float(np.clip((cy_px - top) / max(1.0, float(vp_h)), 0.0, 1.0))

                frames.append(pil_to_tensor_01(crop, res))
                cursors.append([cx_vp, cy_vp])
                if vis_dir is not None and not saved_vis and len(raw_rgb_vis) < SEQ_LEN:
                    raw_rgb_vis.append(np.asarray(crop.resize((res, res), Image.BILINEAR), dtype=np.uint8))

                if step_i < len(ep_rows) - 1:
                    op_str = "CLICK"
                    val_str = ""
                    try:
                        op_obj = json.loads(r["operation"])
                        op_str = str(op_obj.get("op", "CLICK")).upper()
                        val_str = str(op_obj.get("value", ""))
                    except Exception:
                        pass
                    ev = op_map.get(op_str, 1)
                    key_id = (sum(ord(ch) for ch in val_str) % 127) + 1 if val_str else 0
                    ac = torch.zeros(MAX_CONT_DIM, dtype=torch.float32)
                    ac[0], ac[1] = cx_vp, cy_vp
                    act_cont_list.append(ac)
                    act_d1_list.append(ev)
                    act_d2_list.append(key_id)

            if not valid_ep or len(frames) < 4:
                continue

            frames_t = torch.stack(frames, dim=0).unsqueeze(0).to(device)  # (1, T, 3, H, W)
            cur_t = torch.tensor(cursors, dtype=torch.float32, device=device).unsqueeze(0)
            frames_aug = overlay_cua_cursor(frames_t, cur_t, radius_px=10).squeeze(0)

            z = encoder.encode_frames_causal(frames_aug, chunk_size=chunk)
            t_len, hp, wp, d = z.shape
            z_flat = z.view(t_len, hp * wp, d).cpu()

            ep_clips = slice_episode_to_clips(
                z_flat,
                torch.stack(act_cont_list, dim=0),
                torch.tensor(act_d1_list, dtype=torch.long),
                torch.tensor(act_d2_list, dtype=torch.long),
                step_stride=1,
                max_clips=12,
            )
            clips.extend(ep_clips)

            if vis_dir is not None and not saved_vis and ep_clips and len(raw_rgb_vis) >= 4:
                while len(raw_rgb_vis) < SEQ_LEN:
                    raw_rgb_vis.insert(0, raw_rgb_vis[0])
                vis_dir.mkdir(parents=True, exist_ok=True)
                np.save(vis_dir / "frames.npy", np.stack(raw_rgb_vis[:SEQ_LEN], axis=0))
                save_file(
                    {
                        "latents": ep_clips[0][0].to(torch.bfloat16),
                        "action_cont": ep_clips[0][1],
                        "action_disc1": ep_clips[0][2],
                        "action_disc2": ep_clips[0][3],
                    },
                    str(vis_dir / "sample.safetensors"),
                )
                saved_vis = True
    return clips


def process_android_control(
    paths: List[str],
    encoder: VJEPA2SpatialEncoder,
    device: torch.device,
    res: int,
    chunk: int,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Process real multi-step GUI trajectories from smolagents/android-control."""
    clips = []
    evt_map = {
        "wait": 0,
        "click": 1,
        "long_press": 1,
        "scroll": 2,
        "input_text": 3,
        "open_app": 4,
        "navigate_back": 5,
        "navigate_home": 5,
    }
    dir_map = {"up": (0.0, 1.0), "down": (0.0, -1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}

    for p in paths:
        tbl = pq.read_table(p, columns=["screenshots_b64", "actions"])
        rows = tbl.to_pylist()
        for r in rows:
            shots = r["screenshots_b64"]
            acts = r["actions"]
            n_f = min(len(shots), len(acts) + 1)
            if n_f < 4:
                continue

            frames = []
            cursors = []
            act_cont_list = []
            act_d1_list = []
            act_d2_list = []

            for i in range(n_f):
                im = Image.open(io.BytesIO(base64.b64decode(shots[i]))).convert("RGB")
                iw, ih = im.size
                frames.append(pil_to_tensor_01(im, res))

                cx, cy = 0.5, 0.5
                if i < len(acts):
                    a = acts[i]
                    if a.get("x") is not None and a.get("y") is not None:
                        cx = float(np.clip(float(a["x"]) / max(1.0, float(iw)), 0.0, 1.0))
                        cy = float(np.clip(float(a["y"]) / max(1.0, float(ih)), 0.0, 1.0))
                cursors.append([cx, cy])

                if i < n_f - 1:
                    a = acts[i]
                    atype = str(a.get("action_type", "wait")).lower()
                    ev = evt_map.get(atype, 0)
                    sdx, sdy = dir_map.get(str(a.get("direction") or "").lower(), (0.0, 0.0))
                    txt = str(a.get("text") or a.get("app_name") or "")
                    key_id = (sum(ord(ch) for ch in txt) % 127) + 1 if txt else 0

                    ac = torch.zeros(MAX_CONT_DIM, dtype=torch.float32)
                    ac[0], ac[1], ac[2], ac[3] = cx, cy, sdx, sdy
                    act_cont_list.append(ac)
                    act_d1_list.append(ev)
                    act_d2_list.append(key_id)

            frames_t = torch.stack(frames, dim=0).unsqueeze(0).to(device)
            cur_t = torch.tensor(cursors, dtype=torch.float32, device=device).unsqueeze(0)
            frames_aug = overlay_cua_cursor(frames_t, cur_t, radius_px=10).squeeze(0)

            z = encoder.encode_frames_causal(frames_aug, chunk_size=chunk)
            t_len, hp, wp, d = z.shape
            z_flat = z.view(t_len, hp * wp, d).cpu()

            clips.extend(
                slice_episode_to_clips(
                    z_flat,
                    torch.stack(act_cont_list, dim=0),
                    torch.tensor(act_d1_list, dtype=torch.long),
                    torch.tensor(act_d2_list, dtype=torch.long),
                    step_stride=1,
                    max_clips=12,
                )
            )
    return clips


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    out_dir = Path(args.output_dir)
    manifest_path = out_dir / "manifest.json"
    if local_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = download_manifest(args)
        manifest_path.write_text(json.dumps(manifest))

    if is_ddp:
        dist.barrier()
    manifest = json.loads(manifest_path.read_text())

    if local_rank == 0:
        print(f"[Extract] Loading {args.backbone} on {world_size}x H200...", flush=True)
    encoder = VJEPA2SpatialEncoder(
        model_id=args.backbone,
        dtype=torch.bfloat16,
        freeze=True,
        spatial_pool_stride=args.spatial_pool_stride,
    ).to(device)

    vis_root = out_dir / "vis_samples"

    def shard_list(lst: List[Any]) -> List[Any]:
        return lst[local_rank::world_size]

    # 1. Robotics (LIBERO)
    for split, key in [("train", "libero_train"), ("val", "libero_val")]:
        my_files = shard_list(manifest[key])
        vis_d = (vis_root / "robo") if (split == "val" and local_rank == 0) else None
        clips = process_libero(my_files, encoder, device, args.resolution, args.encode_chunk, vis_d)
        n = save_shard(clips, Domain.ROBO, out_dir / split / f"robo_libero_rank{local_rank}.safetensors")
        print(f"[Rank {local_rank}] LIBERO {split}: {n} clips", flush=True)

    # 2. Gaming (ViZDoom)
    for split, key in [("train", "vizdoom_train"), ("val", "vizdoom_val")]:
        my_pairs = shard_list(manifest[key])
        vis_d = (vis_root / "gaming") if (split == "val" and local_rank == 0) else None
        clips = process_vizdoom(my_pairs, encoder, device, args.resolution, args.encode_chunk, vis_d)
        n = save_shard(clips, Domain.GAMING, out_dir / split / f"gaming_vizdoom_rank{local_rank}.safetensors")
        print(f"[Rank {local_rank}] ViZDoom {split}: {n} clips", flush=True)

    # 3. CUA (Desktop Mind2Web + Sequential AndroidControl)
    for split, m_key, a_key in [
        ("train", "mind2web_train", "android_train"),
        ("val", "mind2web_val", "android_val"),
    ]:
        vis_d = (vis_root / "cua") if (split == "val" and local_rank == 0) else None
        c_m2w = process_mind2web(shard_list(manifest[m_key]), encoder, device, args.resolution, args.encode_chunk, vis_d)
        c_ac = process_android_control(shard_list(manifest[a_key]), encoder, device, args.resolution, args.encode_chunk)
        n = save_shard(c_m2w + c_ac, Domain.CUA, out_dir / split / f"cua_skydive_rank{local_rank}.safetensors")
        print(
            f"[Rank {local_rank}] CUA {split}: {n} clips (Mind2Web={len(c_m2w)}, AndroidControl={len(c_ac)})",
            flush=True,
        )

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    if local_rank == 0:
        print("[Extract] ALL 3 REAL DOMAINS EXTRACTED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
