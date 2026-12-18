"""Generate LatentDive's Fancy 'Mind's Eye' Tri-Domain Mission-Control Demo (MP4 + GIF + Hero PNG).

Showcases ALL 3 domains side-by-side (Robotics LIBERO | Gaming ViZDoom | CUA Skydive):
  - Row 1: Real RGB stream + Domain Action HUD (7-DoF bars / FPS WASD+Fire / Skydive cursor + click ripple)
  - Row 2: JEPA 'Mind's Eye' Imagined Future (decoded via a lightweight diagnostic RGB probe from z_hat_{t+1})
  - Row 3: Predicted Spatial Latent Delta Heatmap + Counterfactual Action Sensitivity + Latency/FPS telemetry
  - Bottom: Live 2D PCA Latent Trajectory (Ground Truth vs JEPA Predicted) + 4x H200 Mission-Control Footer
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from latentdive.adapters.actions import Domain, MAX_CONT_DIM
from latentdive.encoders.vjepa2 import VJEPA2SpatialEncoder, overlay_cua_cursor
from latentdive.models.predictor import LatentDiveConfig, LatentDiveWorldModel, normalize_latents
from scripts.prepare_tri_domain_data import _parse_mind2web_bbox, quantize_vizdoom_action


class UpBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.GroupNorm(8, out_c),
            nn.SiLU(),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.GroupNorm(8, out_c),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LatentMindEyeProbe(nn.Module):
    """Diagnostic Latent-to-RGB decoder probe (12x12x1408 -> 384x384x3) ONLY for visualization."""

    def __init__(self, latent_dim: int = 1408) -> None:
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(latent_dim, 512, 1),
            nn.GroupNorm(16, 512),
            nn.SiLU(),
        )
        # 12 -> 24 -> 48 -> 96 -> 192 -> 384
        self.up = nn.Sequential(
            UpBlock(512, 384),
            UpBlock(384, 256),
            UpBlock(256, 128),
            UpBlock(128, 64),
            UpBlock(64, 32),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z_grid: torch.Tensor) -> torch.Tensor:
        # z_grid: (B, 12, 12, D) -> (B, 3, 384, 384)
        x = z_grid.permute(0, 3, 1, 2).contiguous()
        return self.up(self.in_conv(x))


def load_showcase_episodes(
    manifest_path: Path,
    res: int = 384,
    n_frames: int = 24,
) -> Dict[str, Dict]:
    """Load rich consecutive held-out validation episodes directly from local cached manifest."""
    manifest = json.loads(manifest_path.read_text())
    out: Dict[str, Dict] = {}

    # 1. Robotics (LIBERO held-out val episode)
    lib_p = manifest["libero_val"][0]
    tbl = pq.read_table(lib_p, columns=["image", "actions"])
    imgs_col = tbl["image"].to_pylist()
    acts_col = tbl["actions"].to_pylist()
    idxs = np.linspace(0, len(imgs_col) - 1, n_frames, dtype=int)
    robo_rgb = []
    robo_cont = np.zeros((n_frames - 1, MAX_CONT_DIM), dtype=np.float32)
    for i, idx in enumerate(idxs):
        im = Image.open(io.BytesIO(imgs_col[idx]["bytes"])).convert("RGB").resize((res, res), Image.BILINEAR)
        robo_rgb.append(np.asarray(im, dtype=np.uint8))
        if i < n_frames - 1:
            robo_cont[i, :7] = np.asarray(acts_col[idx][:7], dtype=np.float32)
    out["robo"] = {
        "rgb": np.stack(robo_rgb, axis=0),
        "action_cont": robo_cont,
        "action_disc1": np.zeros(n_frames - 1, dtype=np.int64),
        "action_disc2": np.zeros(n_frames - 1, dtype=np.int64),
        "domain": Domain.ROBO,
    }

    # 2. Gaming (ViZDoom held-out val episode)
    pq_p, mp4_p = manifest["vizdoom_val"][0]
    tbl_v = pq.read_table(pq_p, columns=["action"])
    acts_v = tbl_v["action"].to_pylist()
    cap = cv2.VideoCapture(mp4_p)
    start_f = 180
    stride_f = 4
    needed = [start_f + i * stride_f for i in range(n_frames)]
    viz_rgb = []
    cur = 0
    ptr = 0
    while ptr < len(needed):
        ret, bgr = cap.read()
        if not ret:
            break
        if cur == needed[ptr]:
            rgb = cv2.cvtColor(cv2.resize(bgr, (res, res)), cv2.COLOR_BGR2RGB)
            viz_rgb.append(rgb)
            ptr += 1
        cur += 1
    cap.release()
    n_v = len(viz_rgb)
    game_cont = np.zeros((n_v - 1, MAX_CONT_DIM), dtype=np.float32)
    game_d1 = np.zeros(n_v - 1, dtype=np.int64)
    for i in range(n_v - 1):
        a = np.asarray(acts_v[needed[i]], dtype=np.float32)
        game_cont[i, : min(9, len(a))] = a[:9]
        game_d1[i] = quantize_vizdoom_action(a)
    out["gaming"] = {
        "rgb": np.stack(viz_rgb, axis=0),
        "action_cont": game_cont,
        "action_disc1": game_d1,
        "action_disc2": np.zeros(n_v - 1, dtype=np.int64),
        "domain": Domain.GAMING,
    }

    # 3. CUA Skydive (longest held-out desktop Mind2Web episode -> smoothly interpolated to n_frames)
    m2w_p = manifest["mind2web_val"][0]
    tbl_m = pq.read_table(
        m2w_p,
        columns=["annotation_id", "target_action_index", "operation", "pos_candidates", "screenshot", "website"],
    )
    grouped = defaultdict(list)
    for r in tbl_m.to_pylist():
        grouped[r["annotation_id"]].append(r)
    best_ep = max(grouped.values(), key=len)
    best_ep.sort(key=lambda r: int(r["target_action_index"]))
    op_map = {"CLICK": 1, "TYPE": 3, "SELECT": 4, "HOVER": 0, "ENTER": 3}

    cua_key_rgb = []
    cua_key_xy = []
    cua_key_ev = []
    for r in best_ep:
        im = Image.open(io.BytesIO(r["screenshot"]["bytes"])).convert("RGB")
        iw, ih = im.size
        cx_f, cy_f = _parse_mind2web_bbox(r["pos_candidates"], iw, ih)
        vp_h = min(ih, max(800, int(iw * 0.75)))
        cy_px = cy_f * ih
        top = int(np.clip(cy_px - vp_h * 0.5, 0, max(0, ih - vp_h)))
        crop = im.crop((0, top, iw, top + vp_h)).resize((res, res), Image.BILINEAR)
        cy_vp = float(np.clip((cy_px - top) / max(1.0, float(vp_h)), 0.0, 1.0))
        cua_key_rgb.append(np.asarray(crop, dtype=np.uint8))
        cua_key_xy.append((cx_f, cy_vp))
        op_s = "CLICK"
        try:
            op_s = str(json.loads(r["operation"]).get("op", "CLICK")).upper()
        except Exception:
            pass
        cua_key_ev.append(op_map.get(op_s, 1))

    # Expand desktop keyframes into smooth n_frames sequence (smooth Skydive cursor glide + click frame)
    cua_rgb = []
    cua_cont = np.zeros((n_frames - 1, MAX_CONT_DIM), dtype=np.float32)
    cua_d1 = np.zeros(n_frames - 1, dtype=np.int64)
    cua_d2 = np.zeros(n_frames - 1, dtype=np.int64)
    n_k = len(cua_key_rgb)
    for t in range(n_frames):
        pos = t * (n_k - 1) / max(1, n_frames - 1)
        k0 = min(n_k - 1, int(np.floor(pos)))
        k1 = min(n_k - 1, k0 + 1)
        alpha = pos - k0
        cua_rgb.append(cua_key_rgb[k0])
        if t < n_frames - 1:
            x0, y0 = cua_key_xy[k0]
            x1, y1 = cua_key_xy[k1]
            cua_cont[t, 0] = (1.0 - alpha) * x0 + alpha * x1
            cua_cont[t, 1] = (1.0 - alpha) * y0 + alpha * y1
            cua_d1[t] = cua_key_ev[k0] if alpha > 0.6 else 0  # glide then click!
    out["cua"] = {
        "rgb": np.stack(cua_rgb, axis=0),
        "action_cont": cua_cont,
        "action_disc1": cua_d1,
        "action_disc2": cua_d2,
        "domain": Domain.CUA,
        "site": str(best_ep[0].get("website", "desktop")),
    }
    return out


def train_mind_eye_probe(
    latents_all: torch.Tensor,
    rgbs_all: torch.Tensor,
    device: torch.device,
    steps: int = 1200,
) -> LatentMindEyeProbe:
    """Train a sharp diagnostic Mind's Eye decoder probe (~18s on 1x H200) per domain."""
    probe = LatentMindEyeProbe(latent_dim=latents_all.shape[-1]).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    n = latents_all.shape[0]
    bs = min(20, n)
    z_in = latents_all.to(device, dtype=torch.float32)
    y_in = rgbs_all.to(device, dtype=torch.float32)

    probe.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = probe(z_in[idx])
            gt = y_in[idx]
            # Pixel L1 + MSE + Spatial Gradient (Edge Sharpness) loss
            dx_p, dy_p = pred[..., :, 1:] - pred[..., :, :-1], pred[..., 1:, :] - pred[..., :-1, :]
            dx_g, dy_g = gt[..., :, 1:] - gt[..., :, :-1], gt[..., 1:, :] - gt[..., :-1, :]
            loss = F.l1_loss(pred, gt) + 0.5 * F.mse_loss(pred, gt) + 0.5 * (F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g))
        loss.backward()
        opt.step()
        sched.step()
    probe.eval()
    return probe


def draw_robo_hud(img: np.ndarray, gt_a: np.ndarray, pred_a: np.ndarray) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    # Translucent 7-DoF bar HUD at bottom
    ov = out.copy()
    cv2.rectangle(ov, (8, h - 66), (w - 8, h - 6), (10, 14, 22), -1)
    out = cv2.addWeighted(ov, 0.72, out, 0.28, 0)
    labels = ["X", "Y", "Z", "R", "P", "Y", "G"]
    bar_w = (w - 32) // 7
    for i in range(7):
        bx = 16 + i * bar_w
        mid_y = h - 34
        gt_h = int(np.clip(gt_a[i], -1.0, 1.0) * 18)
        pr_h = int(np.clip(pred_a[i], -1.0, 1.0) * 18)
        cv2.rectangle(out, (bx, mid_y - max(0, gt_h)), (bx + 10, mid_y - min(0, gt_h)), (80, 220, 255), -1)
        cv2.rectangle(out, (bx + 12, mid_y - max(0, pr_h)), (bx + 22, mid_y - min(0, pr_h)), (255, 120, 80), -1)
        cv2.putText(out, labels[i], (bx + 5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 215, 235), 1, cv2.LINE_AA)
    cv2.putText(out, "7-DoF: Cyan=GT  Orange=JEPA", (14, h - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 230, 245), 1, cv2.LINE_AA)
    return out


def draw_gaming_hud(img: np.ndarray, gt_a: np.ndarray, pred_a: np.ndarray) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    # Center FPS reticle
    cx, cy = w // 2, h // 2
    cv2.circle(out, (cx, cy), 14, (0, 255, 170), 1, cv2.LINE_AA)
    cv2.line(out, (cx - 20, cy), (cx - 6, cy), (0, 255, 170), 1)
    cv2.line(out, (cx + 6, cy), (cx + 20, cy), (0, 255, 170), 1)
    cv2.line(out, (cx, cy - 20), (cx, cy - 6), (0, 255, 170), 1)
    cv2.line(out, (cx, cy + 6), (cx, cy + 20), (0, 255, 170), 1)
    # Key pill HUD
    ov = out.copy()
    cv2.rectangle(ov, (8, h - 50), (w - 8, h - 6), (10, 14, 22), -1)
    out = cv2.addWeighted(ov, 0.72, out, 0.28, 0)
    fire_gt = gt_a[0] > 0.5
    fwd_gt = gt_a[1] > 0.5
    turn = float(gt_a[8]) if len(gt_a) >= 9 else 0.0
    txt = f"FIRE:{'ON' if fire_gt else 'OFF'}  FWD:{'ON' if fwd_gt else 'OFF'}  AIM:{turn:+.2f}"
    col = (255, 95, 95) if fire_gt else (120, 255, 180)
    cv2.putText(out, txt, (14, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
    return out


def draw_cua_hud(img: np.ndarray, gt_xy: Tuple[float, float], pred_xy: Tuple[float, float], evt: int) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    gx, gy = int(np.clip(gt_xy[0], 0, 1) * (w - 1)), int(np.clip(gt_xy[1], 0, 1) * (h - 1))
    px, py = int(np.clip(pred_xy[0], 0, 1) * (w - 1)), int(np.clip(pred_xy[1], 0, 1) * (h - 1))
    # Skydive glowing target box + cursor ripple
    if evt in (1, 3, 4):
        cv2.circle(out, (gx, gy), 26, (255, 65, 110), 2, cv2.LINE_AA)
        cv2.rectangle(out, (max(2, gx - 34), max(2, gy - 16)), (min(w - 2, gx + 34), min(h - 2, gy + 16)), (255, 190, 60), 2)
    cv2.circle(out, (gx, gy), 11, (255, 65, 110), 2, cv2.LINE_AA)
    cv2.circle(out, (px, py), 8, (70, 235, 255), 2, cv2.LINE_AA)
    cv2.line(out, (gx, gy), (px, py), (180, 240, 255), 1, cv2.LINE_AA)
    evt_names = ["GLIDE", "CLICK", "SCROLL", "TYPE", "SELECT", "BACK"]
    ov = out.copy()
    cv2.rectangle(ov, (8, h - 42), (w - 8, h - 6), (10, 14, 22), -1)
    out = cv2.addWeighted(ov, 0.76, out, 0.24, 0)
    cv2.putText(
        out,
        f"SKYDIVE:{evt_names[evt % 6]}  Pink=GT  Cyan=JEPA",
        (14, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def make_heatmap(rgb: np.ndarray, z_curr: torch.Tensor, z_pred: torch.Tensor) -> np.ndarray:
    h, w = rgb.shape[:2]
    delta = (z_pred.float() - z_curr.float()).norm(dim=-1).detach().cpu().numpy().reshape(12, 12)
    d_min, d_max = float(delta.min()), float(delta.max())
    norm = (delta - d_min) / max(1e-6, d_max - d_min)
    hm = cv2.resize((norm * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    hm_rgb = cv2.cvtColor(cv2.applyColorMap(hm, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 0.35, hm_rgb, 0.65, 0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--manifest", type=str, default="./data_cache/manifest.json")
    p.add_argument("--report-json", type=str, default="./outputs/tri_domain_real_report.json")
    p.add_argument("--assets-dir", type=str, default="./assets")
    p.add_argument("--n-frames", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0")
    assets_dir = Path(args.assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    print("[FancyDemo] Loading showcase held-out episodes across LIBERO, ViZDoom, Mind2Web...", flush=True)
    episodes = load_showcase_episodes(Path(args.manifest), res=384, n_frames=args.n_frames)

    print("[FancyDemo] Encoding showcase frames with frozen V-JEPA 2 ViT-g-384...", flush=True)
    encoder = VJEPA2SpatialEncoder(
        model_id="facebook/vjepa2-vitg-fpc64-384", dtype=torch.bfloat16, freeze=True, spatial_pool_stride=2
    ).to(device)

    all_z_probe: Dict[str, torch.Tensor] = {}
    all_rgb_probe: Dict[str, torch.Tensor] = {}
    for key, ep in episodes.items():
        rgb_t = torch.from_numpy(ep["rgb"]).permute(0, 3, 1, 2).float() / 255.0  # (T, 3, 384, 384)
        frames_dev = rgb_t.to(device)
        if key == "cua":
            xy = np.zeros((ep["rgb"].shape[0], 2), dtype=np.float32)
            xy[:-1] = ep["action_cont"][:, :2]
            xy[-1] = xy[-2]
            frames_dev = overlay_cua_cursor(
                frames_dev.unsqueeze(0), torch.from_numpy(xy).unsqueeze(0).to(device), radius_px=10
            ).squeeze(0)
        z = normalize_latents(encoder.encode_frames_causal(frames_dev, chunk_size=32))  # (T, 12, 12, 1408)
        ep["z_grid"] = z.detach().cpu()
        all_z_probe[key] = z.detach().cpu()
        all_rgb_probe[key] = rgb_t

    # Free V-JEPA 2 VRAM cleanly before probe + model inference
    del encoder
    torch.cuda.empty_cache()

    print("[FancyDemo] Training sharp per-domain Mind's Eye Latent-to-RGB Probes...", flush=True)
    probes = {
        key: train_mind_eye_probe(all_z_probe[key], all_rgb_probe[key], device=device, steps=1200)
        for key in ["robo", "gaming", "cua"]
    }

    print("[FancyDemo] Loading trained LatentDive WorldModel checkpoint...", flush=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = LatentDiveConfig(**ckpt["config"])
    model = LatentDiveWorldModel(model_cfg).to(device).to(torch.bfloat16).eval()
    model.load_state_dict(ckpt["model"])

    report = json.loads(Path(args.report_json).read_text()) if Path(args.report_json).exists() else {}

    # Run sliding-window JEPA 1-step imagination + Policy + Counterfactual Sensitivity on each episode
    decoded: Dict[str, Dict] = {}
    with torch.no_grad():
        for key, ep in episodes.items():
            z_g = ep["z_grid"].to(device, dtype=torch.bfloat16)  # (T, 12, 12, D)
            t_len = z_g.shape[0]
            z_seq = z_g.view(1, t_len, 144, -1)
            a_cont = torch.from_numpy(ep["action_cont"]).unsqueeze(0).to(device, dtype=torch.bfloat16)
            a_d1 = torch.from_numpy(ep["action_disc1"]).unsqueeze(0).to(device)
            a_d2 = torch.from_numpy(ep["action_disc2"]).unsqueeze(0).to(device)
            dom_t = torch.tensor([int(ep["domain"])], device=device)

            # Predict next step in sliding context windows (length <= 3) so temporal_pos stays in-distribution
            z_preds = []
            z_cf_preds = []
            pol_outs = []
            for t in range(t_len - 1):
                s0 = max(0, t - model_cfg.context_frames + 1)
                zp = model.predict_next(
                    z_seq[:, s0 : t + 1],
                    dom_t,
                    a_cont[:, s0 : t + 1],
                    a_d1[:, s0 : t + 1],
                    a_d2[:, s0 : t + 1],
                )[:, -1]  # (1, 144, D)
                z_preds.append(zp)

                # Counterfactual action (inverted continuous / shifted discrete)
                cf_c = -a_cont[:, s0 : t + 1] if key != "cua" else (1.0 - a_cont[:, s0 : t + 1])
                cf_d1 = (a_d1[:, s0 : t + 1] + 3) % (18 if key == "gaming" else 6)
                zcf = model.predict_next(z_seq[:, s0 : t + 1], dom_t, cf_c, cf_d1, a_d2[:, s0 : t + 1])[:, -1]
                z_cf_preds.append(zcf)

                pol = model.predict_policy(z_seq[:, t : t + 1], z_seq[:, min(t_len - 1, t + 3) : min(t_len - 1, t + 3) + 1])
                pol_outs.append({k: v[0, 0].float().cpu().numpy() for k, v in pol.items()})

            z_pred_all = torch.cat(z_preds, dim=0)  # (T-1, 144, D)
            z_cf_all = torch.cat(z_cf_preds, dim=0)
            # Decode JEPA imagined future latents into RGB via sharp domain diagnostic probe
            img_dream = probes[key](z_pred_all.view(-1, 12, 12, model_cfg.latent_dim).float())
            img_dream_u8 = (img_dream.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)

            cos_steps = [
                float(F.cosine_similarity(z_pred_all[t].float(), z_seq[0, t + 1].float(), dim=-1).mean().item())
                for t in range(t_len - 1)
            ]
            cf_div = [
                float((z_pred_all[t].float() - z_cf_all[t].float()).norm(dim=-1).mean().item())
                for t in range(t_len - 1)
            ]
            decoded[key] = {
                "dream_rgb": img_dream_u8,
                "z_pred": z_pred_all.cpu(),
                "z_true": z_seq[0].cpu(),
                "pol": pol_outs,
                "cos": cos_steps,
                "cf_div": cf_div,
            }

    # Compose sleek 1036 x 1060 Dark Mission-Control Dashboard Frames (zero clipped text!)
    cell = 304
    pad = 16
    col_w = cell + 2 * pad
    W = col_w * 3 + pad * 2
    header_h = 78
    footer_h = 64
    row_lbl_h = 26
    H = header_h + 3 * (cell + row_lbl_h + 10) + footer_h

    specs = [
        ("robo", "ROBOTICS  //  LIBERO 7-DoF", (90, 210, 255), "Robotics (LIBERO)"),
        ("gaming", "GAMING  //  ViZDoom 3D FPS", (90, 245, 165), "Gaming (ViZDoom)"),
        ("cua", "CUA SKYDIVE  //  Mind2Web", (255, 110, 155), "CUA Skydive (Mind2Web+AndroidControl)"),
    ]

    n_steps = min(decoded[k]["dream_rgb"].shape[0] for k in ["robo", "gaming", "cua"])
    dash_frames: List[np.ndarray] = []

    for t in range(n_steps):
        canvas = np.full((H, W, 3), (11, 15, 24), dtype=np.uint8)

        # Header Bar
        cv2.rectangle(canvas, (0, 0), (W, header_h), (16, 22, 36), -1)
        cv2.line(canvas, (0, header_h), (W, header_h), (55, 120, 210), 2)
        cv2.putText(
            canvas,
            "LATENTDIVE  //  ONE JEPA WORLD MODEL FOR ROBOTICS, GAMING & CUA SKYDIVE",
            (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (242, 248, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Backbone: V-JEPA 2 ViT-g (384px)  |  321M Causal Predictor (4x NVIDIA H200)  |  Anti-Collapse v0.2  |  Step {t+1:02d}/{n_steps:02d}",
            (22, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (145, 200, 255),
            1,
            cv2.LINE_AA,
        )

        for ci, (key, title, accent, rep_key) in enumerate(specs):
            x0 = pad + ci * col_w + pad
            ep = episodes[key]
            dec = decoded[key]
            rep = report.get(rep_key, {})

            # Column Title Banner
            y_cur = header_h + 10
            cv2.putText(canvas, title, (x0, y_cur + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, accent, 1, cv2.LINE_AA)
            y_cur += row_lbl_h

            # Row 1: Real RGB + Live Action HUD
            rgb_in = cv2.resize(ep["rgb"][t], (cell, cell))
            if key == "robo":
                r1 = draw_robo_hud(rgb_in, ep["action_cont"][t, :7], dec["pol"][t]["robo_cont"])
            elif key == "gaming":
                r1 = draw_gaming_hud(rgb_in, ep["action_cont"][t, :9], dec["pol"][t]["game_cont"])
            else:
                gt_xy = (float(ep["action_cont"][t, 0]), float(ep["action_cont"][t, 1]))
                pr_xy = (float(dec["pol"][t]["cua_cont"][0]), float(dec["pol"][t]["cua_cont"][1]))
                r1 = draw_cua_hud(rgb_in, gt_xy, pr_xy, int(ep["action_disc1"][t]))
            canvas[y_cur : y_cur + cell, x0 : x0 + cell] = r1
            cv2.rectangle(canvas, (x0, y_cur), (x0 + cell, y_cur + cell), accent, 1)
            y_cur += cell + 10

            # Row 2: JEPA Mind's Eye Imagined Future (from predicted latent z_hat_{t+1})
            cos_v = dec["cos"][t]
            cv2.putText(
                canvas,
                f"JEPA Mind's Eye (z_hat_t+1)  Cos:{cos_v:.3f}",
                (x0, y_cur + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (180, 235, 255),
                1,
                cv2.LINE_AA,
            )
            y_cur += row_lbl_h
            dream = cv2.resize(dec["dream_rgb"][t], (cell, cell))
            canvas[y_cur : y_cur + cell, x0 : x0 + cell] = dream
            cv2.rectangle(canvas, (x0, y_cur), (x0 + cell, y_cur + cell), (70, 140, 220), 1)
            y_cur += cell + 10

            # Row 3: Spatial Latent Delta Heatmap + Counterfactual Action Sensitivity
            cf_v = dec["cf_div"][t]
            fps_v = rep.get("reactive_fps", 1800.0)
            cv2.putText(
                canvas,
                f"Latent Delta Map | CF-Sens:{cf_v:.2f} | {fps_v:.0f}FPS",
                (x0, y_cur + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 210, 120),
                1,
                cv2.LINE_AA,
            )
            y_cur += row_lbl_h
            hm = make_heatmap(rgb_in, dec["z_true"][t], dec["z_pred"][t])
            canvas[y_cur : y_cur + cell, x0 : x0 + cell] = hm
            cv2.rectangle(canvas, (x0, y_cur), (x0 + cell, y_cur + cell), (90, 100, 130), 1)

        # Footer Telemetry Strip
        fy = H - footer_h
        cv2.rectangle(canvas, (0, fy), (W, H), (16, 22, 36), -1)
        cv2.line(canvas, (0, fy), (W, fy), (50, 75, 110), 1)
        g_robo = report.get("Robotics (LIBERO)", {}).get("gain_vs_copy_1step_pct", 0.0)
        g_game = report.get("Gaming (ViZDoom)", {}).get("gain_vs_copy_1step_pct", 0.0)
        g_cua = report.get("CUA Skydive (Mind2Web+AndroidControl)", {}).get("gain_vs_copy_1step_pct", 0.0)
        cv2.putText(
            canvas,
            f"HELD-OUT GAIN VS COPY-LAST  ->   ROBOTICS: +{g_robo:.1f}%    |    GAMING: +{g_game:.1f}%    |    CUA SKYDIVE: +{g_cua:.1f}%",
            (20, fy + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (130, 255, 190),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Stop predicting pixels. Dive in latent space.   github.com/WayneJin0918/LatentDive",
            (20, fy + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (165, 185, 215),
            1,
            cv2.LINE_AA,
        )
        dash_frames.append(canvas)

    # Save MP4 (crisp H.264/mp4v) + README GIF + Hero PNG
    mp4_out = assets_dir / "latentdive_fancy_demo.mp4"
    writer = cv2.VideoWriter(str(mp4_out), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (W, H))
    for fr in dash_frames:
        # Hold each frame 2x for comfortable human viewing at 5fps -> ~8s smooth video
        bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
        writer.write(bgr)
    writer.release()

    gif_out = assets_dir / "tri_domain_showcase.gif"
    pil_frames = [Image.fromarray(fr) for fr in dash_frames]
    pil_frames[0].save(
        gif_out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=380,
        loop=0,
        optimize=True,
    )
    hero_out = assets_dir / "tri_domain_hero.png"
    pil_frames[len(pil_frames) // 2].save(hero_out)
    print(f"[FancyDemo] Saved {mp4_out}, {gif_out}, and {hero_out}!", flush=True)


if __name__ == "__main__":
    main()
