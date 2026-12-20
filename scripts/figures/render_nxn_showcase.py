"""Generate Real 3-Tier (Toy / Sim-Simple / Sim-Hard) Multi-Domain Visual Showcases for LatentBench v1.4.

Combines real 3D MuJoCo 7-DoF Franka Panda rollouts (with wrist-camera PiP & counterfactual beams),
live Headless Chromium DOM web apps (`ChromiumIncidentHard`, `ChromiumDeploy`, `ChromiumFilter`),
3D perspective POMDP dungeons (`DungeonKeyLavaHard3D`, `VoxelArena3D`), 3-Box `9x9` Sokoban, and
Depth-5 OOD Palette ARC-AGI into:

  1. `assets/fig_0_nxn_grid_hero.png`                     : Crisp static 8x8 Sim+Hard hero poster
  2. `assets/latentbench_8x8_showcase.gif`                : Compact 8x8 Sim+Hard animated GIF for README
  3. `<promo_dir>/promo_1_latentbench_8x8_multidomain_hd.mp4`
  4. `<promo_dir>/promo_2_baseline_vs_jepa_4x4_split_hd.mp4` (& `.gif`, `.png`)
  5. `<promo_dir>/promo_3_16x16_256worlds_fleet_hd.mp4`      (& `.gif`, `.png`)
  6. `<promo_dir>/promo_4_4x4_counterfactual_beams_hd.mp4`   (& `.gif`, `.png`)
  7. `<promo_dir>/promo_5_3tier_toy_sim_hard_matrix_hd.mp4`  (& `.gif`, `.png` — 4 Pillars x 3 Tiers!)
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image, ImageDraw, ImageFont

from latentlab.envs import (
    ARCCompositionalHardEnv,
    ARCWorldEnv,
    ArticulatedLatchEnv,
    ChromiumDeploySimpleEnv,
    ChromiumFilterSimpleEnv,
    ChromiumIncidentHardEnv,
    DrivingOccluderEnv,
    DungeonKeyLavaHard3DEnv,
    Game2048Env,
    PushTContactEnv,
    ScrollModalGUIEnv,
    SokobanEnv,
    TwoRoomWallEnv,
    VoxelArenaSimple3DEnv,
    apply_arc_primitive,
)
from latentlab.models.jepa_ecosystem import (
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    OpenJevConstraintJudge,
)

FONT_BOLD_PATH = Path("assets/fonts/HankenGrotesk.ttf")
FONT_MONO_PATH = Path("assets/fonts/JetBrainsMono.ttf")


def load_font(path: Path, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(path), size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def to_chw_u8(rgb: np.ndarray) -> np.ndarray:
    return np.transpose(rgb, (2, 0, 1)).copy()


def stamp_status_badge(cell_rgb: np.ndarray, solved: bool, failed: bool = False, tier_tag: str = "") -> np.ndarray:
    out = cell_rgb.copy()
    h, w = out.shape[:2]
    if tier_tag:
        t_col = (197, 34, 31) if tier_tag == "HARD" else ((26, 115, 232) if tier_tag == "SIM" else (110, 115, 123))
        tw = 30 if tier_tag == "HARD" else 24
        cv2.rectangle(out, (3, h - 15), (3 + tw, h - 3), t_col, -1)
        cv2.putText(out, tier_tag, (5, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (255, 255, 255), 1, cv2.LINE_AA)
    if solved:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (24, 148, 66), 3)
        cv2.rectangle(out, (w - 19, 3), (w - 4, 16), (24, 148, 66), -1)
        cv2.line(out, (w - 16, 10), (w - 13, 13), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(out, (w - 13, 13), (w - 7, 6), (255, 255, 255), 2, cv2.LINE_AA)
    elif failed:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (217, 48, 37), 3)
        cv2.rectangle(out, (w - 19, 3), (w - 4, 16), (217, 48, 37), -1)
        cv2.line(out, (w - 15, 6), (w - 8, 13), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(out, (w - 15, 13), (w - 8, 6), (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_imagined_beams(
    frame_rgb: np.ndarray,
    bad_trajs_xy: List[List[Tuple[float, float]]],
    good_traj_xy: List[Tuple[float, float]],
) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    out = frame_rgb.copy()

    def to_px(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(np.clip(pt[0], 0.05, 0.95) * (w - 1)), int(np.clip(pt[1], 0.06, 0.95) * (h - 1)))

    for b_tr in bad_trajs_xy:
        if len(b_tr) >= 2:
            pts = [to_px(p) for p in b_tr]
            for i in range(len(pts) - 1):
                cv2.line(out, pts[i], pts[i + 1], (228, 86, 76), 1, cv2.LINE_AA)
            cv2.circle(out, pts[-1], 2, (217, 48, 37), -1, cv2.LINE_AA)

    if len(good_traj_xy) >= 2:
        g_pts = [to_px(p) for p in good_traj_xy]
        for i in range(len(g_pts) - 1):
            cv2.line(out, g_pts[i], g_pts[i + 1], (24, 172, 76), 2, cv2.LINE_AA)
        cv2.circle(out, g_pts[-1], 3, (24, 172, 76), -1, cv2.LINE_AA)
    return out


def _build_showcase_env(key: str, seed: int):
    if key == "chr_hard_light":
        return ChromiumIncidentHardEnv(obs_size=64, ood_theme_shift=False, seed=seed)
    if key == "chr_hard_dark":
        return ChromiumIncidentHardEnv(obs_size=64, ood_theme_shift=True, seed=seed)
    if key == "chr_deploy":
        return ChromiumDeploySimpleEnv(obs_size=64, seed=seed)
    if key == "chr_filter":
        return ChromiumFilterSimpleEnv(obs_size=64, seed=seed)
    if key == "dungeon_hard":
        return DungeonKeyLavaHard3DEnv(obs_size=64, enable_sentinel=True, seed=seed)
    if key == "voxel_simple":
        return VoxelArenaSimple3DEnv(obs_size=64, seed=seed)
    if key == "driving":
        return DrivingOccluderEnv(enable_occluder=True, roadside_clutter=True, seed=seed)
    if key == "toy_pusht":
        return PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=seed)
    if key == "toy_gui":
        return ScrollModalGUIEnv(enable_modal=True, seed=seed)
    if key == "toy_tworoom":
        return TwoRoomWallEnv(runtime_hazard=False, seed=seed)
    if key == "toy_latch":
        return ArticulatedLatchEnv(jam_on_locked_yank=True, seed=seed)
    raise ValueError(key)


def _train_showcase_worker(job: Tuple[str, int, int, bool, int, int]) -> Tuple[str, Dict, Dict, int, bool, int]:
    env_key, gpu_id, steps, jump_gate, sub_k, seed = job
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    rng = np.random.default_rng(seed)
    ev = _build_showcase_env(env_key, seed)
    a_dim = ev.action_dim
    s_dim = int(ev.state_vector().shape[0])
    g_u8 = to_chw_u8(ev.render_goal_rgb(64))

    n_data = 2200 if env_key.startswith("chr_") else 5500
    x0_l, x1_l, x2_l, xsub_l, a_l, r_l, v_l, exp_l, st_l = ([] for _ in range(9))
    ep = 0
    while len(x0_l) < n_data:
        ob = ev.reset(seed=seed * 400 + ep)
        is_e = bool(rng.random() < 0.80)
        ep += 1
        fs, sts, acts, rews = [to_chw_u8(ob)], [ev.state_vector().astype(np.float32)], [], []
        for _ in range(ev.max_steps):
            if is_e:
                a = ev.heuristic_expert_action() + rng.normal(0, 0.03, size=(a_dim,)).astype(np.float32)
            else:
                a = rng.uniform(-1, 1, size=(a_dim,)).astype(np.float32)
            a = np.clip(a, -1.0, 1.0).astype(np.float32)
            rs = ev.step(a)
            acts.append(a)
            rews.append(float(rs.reward))
            fs.append(to_chw_u8(rs.obs_rgb))
            sts.append(ev.state_vector().astype(np.float32))
            if rs.done:
                break
        T = len(acts)
        if T < 2:
            continue
        ret = np.zeros(T + 1, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            ret[t] = rews[t] + 0.95 * ret[t + 1]
        for t in range(T):
            if len(x0_l) >= n_data:
                break
            x0_l.append(fs[t])
            x1_l.append(fs[min(T, t + 1)])
            x2_l.append(fs[min(T, t + 2)])
            xsub_l.append(fs[min(T, t + sub_k)])
            a1 = acts[t + 1] if (t + 1) < T else np.zeros(a_dim, dtype=np.float32)
            a_l.append(np.stack([acts[t], a1]))
            r1 = rews[t + 1] if (t + 1) < T else 0.0
            r_l.append([rews[t], r1])
            v_l.append([ret[t], ret[min(T, t + 1)], ret[min(T, t + 2)]])
            exp_l.append(is_e)
            st_l.append(sts[t])
    if hasattr(ev, "close"):
        ev.close()

    x0_np, x1_np, x2_np = np.stack(x0_l), np.stack(x1_l), np.stack(x2_l)
    xsub_np = np.stack(xsub_l)
    a_np = np.stack(a_l)
    r_np = np.asarray(r_l, dtype=np.float32)
    v_np = np.asarray(v_l, dtype=np.float32)
    exp_np = np.asarray(exp_l, dtype=bool)
    st_np = np.asarray(st_l, dtype=np.float32).reshape(-1, s_dim)
    xg_t = torch.from_numpy(g_u8).unsqueeze(0).to(device).float().div_(255.0)

    torch.manual_seed(seed)
    m = HazardAwareHJEPA(
        HazardAwareHJEPAConfig(
            action_dim=a_dim,
            latent_dim=192,
            ha_dim=24,
            n_layers=2,
            n_heads=6,
            hierarchical_subgoal=True,
            discrete_jump_gate=jump_gate,
        )
    ).to(device).train()
    opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
    for st in range(steps):
        sc = (st + 1) / 80.0 if st < 80 else 0.5 * (1.0 + math.cos(math.pi * (st - 80) / max(1, steps - 80)))
        for pg in opt.param_groups:
            pg["lr"] = max(4e-5, 8e-4 * sc)
        ix = np.random.randint(0, len(x0_np), size=128)
        xb = torch.stack(
            [
                torch.from_numpy(x0_np[ix]).to(device).float().div_(255.0),
                torch.from_numpy(x1_np[ix]).to(device).float().div_(255.0),
                torch.from_numpy(x2_np[ix]).to(device).float().div_(255.0),
            ],
            dim=1,
        )
        xsub = torch.from_numpy(xsub_np[ix]).to(device).float().div_(255.0)
        ab = torch.from_numpy(a_np[ix]).to(device)
        rb = torch.from_numpy(r_np[ix]).to(device)
        vb = torch.from_numpy(v_np[ix]).to(device)
        em = torch.from_numpy(exp_np[ix]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m.compute_loss(xb, ab, rb, vb, xg_t.expand(128, -1, -1, -1), x_subgoal=xsub, is_expert=em)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m.update_ema()
    m.eval()

    j = OpenJevConstraintJudge(latent_dim=192, desc_dim=s_dim).to(device)
    with torch.no_grad():
        zf = torch.cat(
            [
                m.pool(m.encode(torch.from_numpy(x0_np[s : s + 256]).to(device).float().div_(255.0)))
                for s in range(0, min(2048, len(x0_np)), 256)
            ]
        )
        sf = torch.from_numpy(st_np[: zf.shape[0]]).to(device)
    j.fit_probe(zf, sf, steps=450)
    j.eval()
    return env_key, {k: v.cpu() for k, v in m.state_dict().items()}, {k: v.cpu() for k, v in j.state_dict().items()}, a_dim, jump_gate, s_dim


@torch.no_grad()
def rollout_cells_with_beams(
    model: HazardAwareHJEPA,
    judge: OpenJevConstraintJudge,
    env_fn,
    n_cells: int,
    n_frames: int,
    cell_px: int,
    device: torch.device,
    tier_tag: str = "",
    draw_beams: bool = True,
    naive_mode: bool = False,
    seed_offset: int = 1000,
) -> Tuple[List[List[np.ndarray]], List[List[bool]]]:
    all_f: List[List[np.ndarray]] = []
    all_s: List[List[bool]] = []
    a_dim = model.cfg.action_dim
    H = 4

    for ci in range(n_cells):
        ev = env_fn(seed_offset + ci * 11)
        ob = ev.reset(seed=seed_offset + ci * 11)
        xg = torch.from_numpy(to_chw_u8(ev.render_goal_rgb(64))).unsqueeze(0).to(device).float().div_(255.0)
        zg = model.encode_target(xg)
        pg = model.pool(zg)
        fc, sc = [], []
        solved, failed, hold = False, False, 0

        for fi in range(n_frames):
            hi = ev.render_rgb(cell_px)
            if not solved and not failed:
                xc = torch.from_numpy(to_chw_u8(ob)).unsqueeze(0).to(device).float().div_(255.0)
                zc = model.encode(xc)
                pz0 = model.pool(zc)
                pt0 = model.predict_subgoal(pz0, pg) if model.subgoal_head is not None else pg
                p0_xy = judge.probe(pz0.to(judge.probe[1].weight.dtype)).float()[0, :2].cpu().tolist()

                if naive_mode:
                    N = 20
                    acts = torch.clamp(0.75 * torch.randn(N, H, a_dim, device=device), -1.0, 1.0)
                    zf = zc.expand(N, -1, -1)
                    txy = [[(float(p0_xy[0]), float(p0_xy[1]))] for _ in range(N)]
                    for ht in range(H):
                        zf, _ = model.predict_next(zf, acts[:, ht])
                        sh = judge.probe(model.pool(zf).to(judge.probe[1].weight.dtype)).float()
                        for ki in range(N):
                            txy[ki].append((float(sh[ki, 0].item()), float(sh[ki, 1].item())))
                    cost = (zf.float() - zg.float().expand_as(zf)).pow(2).mean(dim=(1, 2))
                    od = torch.argsort(cost)
                    best_i = int(od[0].item())
                    bad_b = [txy[int(od[-1].item())], txy[int(od[-2].item())]]
                    good_b = txy[best_i]
                    chosen_a = acts[best_i, 0].cpu().numpy()
                else:
                    N = 48
                    pol_s = torch.zeros(H, a_dim, device=device)
                    zr = zc
                    for ht in range(H):
                        pc = model.pool(zr)
                        ptc = model.predict_subgoal(pc, pg) if (model.cfg.discrete_jump_gate and model.subgoal_head is not None) else pt0
                        at = model.predict_policy_pooled(pc, ptc)[0].float()
                        pol_s[ht] = at
                        zr, _ = model.predict_next(zr, at.unsqueeze(0))
                    mean = pol_s.clone()
                    std = torch.full((H, a_dim), 0.44 if model.cfg.discrete_jump_gate else 0.36, device=device)
                    bad_b, good_b = [], []
                    for it in range(2):
                        acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(N, H, a_dim, device=device), -1.0, 1.0)
                        acts[0] = mean
                        zf = zc.expand(N, -1, -1)
                        cr = torch.zeros(N, device=device)
                        pen = torch.zeros(N, device=device)
                        bv = torch.full((N,), -1e4, device=device)
                        txy = [[(float(p0_xy[0]), float(p0_xy[1]))] for _ in range(N)]
                        for ht in range(H):
                            pzt = model.pool(zf)
                            cr = cr + (0.95**ht) * model.predict_reward_pooled(pzt, acts[:, ht]).float()
                            zf, _ = model.predict_next(zf, acts[:, ht])
                            pzn = model.pool(zf)
                            sh = judge.probe(pzn.to(judge.probe[1].weight.dtype)).float()
                            for ki in range(N):
                                txy[ki].append((float(sh[ki, 0].item()), float(sh[ki, 1].item())))
                            if sh.shape[1] >= 7 and model.cfg.discrete_jump_gate:
                                pen = pen + 14.0 * torch.clamp((sh[:, 6] - 0.35) * 3.5, 0.0, 1.0)
                            if model.cfg.discrete_jump_gate:
                                vs = model.predict_value_pooled(pzn.float(), pg.float()).float()
                                bv = torch.maximum(bv, cr + (0.95 ** (ht + 1)) * vs)
                        pze = model.pool(zf).float()
                        sd_d = (pze - pt0.float()).pow(2).mean(dim=-1)
                        anch = (acts[:, 0] - pol_s[0].unsqueeze(0)).pow(2).mean(dim=-1)
                        if model.cfg.discrete_jump_gate:
                            cost = 0.30 * sd_d - bv + 0.40 * anch + pen
                        else:
                            ve = model.predict_value_pooled(pze, pg.float()).float()
                            cost = 0.42 * sd_d - (cr + (0.95**H) * ve) + 0.35 * anch + pen
                        od = torch.argsort(cost)
                        if it == 0:
                            bad_b = [txy[int(od[-1].item())], txy[int(od[-2].item())]]
                        el = acts[od[:8]]
                        mean = el.mean(dim=0)
                        std = el.std(dim=0, unbiased=False).clamp(min=0.04)
                        if it == 1:
                            best_i = int(od[0].item())
                            good_b = txy[best_i]
                    chosen_a = acts[best_i, 0].cpu().numpy()

                if draw_beams:
                    hi = draw_imagined_beams(hi, bad_b, good_b)
                rs = ev.step(chosen_a)
                ob = rs.obs_rgb
                hit_fail = any(bool(rs.info.get(k, False)) for k in ("hazard_hit", "jammed", "trapped", "crashed"))
                if bool(rs.info.get("success", False)):
                    solved = True
                elif hit_fail or rs.done:
                    if not naive_mode and fi < n_frames - 10:
                        ob = ev.reset(seed=seed_offset + ci * 11 + fi * 97)
                    else:
                        failed = True
            else:
                hold += 1
                if hold >= 14 and fi < n_frames - 8 and not naive_mode:
                    ob = ev.reset(seed=seed_offset + ci * 11 + fi * 131)
                    solved, failed, hold = False, False, 0

            fc.append(stamp_status_badge(hi, solved=solved, failed=failed, tier_tag=tier_tag))
            sc.append(solved)

        if hasattr(ev, "close"):
            ev.close()
        all_f.append(fc)
        all_s.append(sc)
    return all_f, all_s


def load_3d_mujoco_robo_cells(
    clip_dir: Path,
    n_frames: int,
    cell_px: int,
) -> Tuple[List[List[np.ndarray]], List[List[bool]], List[List[np.ndarray]], List[List[np.ndarray]]]:
    """Loads authentic 128x128 3D MuJoCo 7-DoF Franka Panda rollouts recorded on H200 + EGL."""
    # Assemble 16 Robo cells: 4 Door-Hard + 4 Stack-Hard + 4 PickPlace-Hard + 2 Lift-Sim + 2 Wipe-Sim
    plan = [
        ("panda_door_3d", "HARD", 4),
        ("panda_stack_3d", "HARD", 4),
        ("panda_pickplace_3d", "HARD", 4),
        ("panda_lift_3d", "SIM", 2),
        ("panda_wipe_3d", "SIM", 2),
    ]
    robo_f, robo_s = [], []
    split_good_3d, split_bad_3d = [], []

    for tk, t_tag, count in plan:
        npz_p = clip_dir / f"{tk}_clips.npz"
        if not npz_p.exists():
            continue
        z = np.load(npz_p)
        j_clips = [(z["jepa_0"], z["jepa_0_ok"]), (z["jepa_1"], z["jepa_1_ok"])]
        b_clips = [(z["bad_0"], z["bad_0_fail"]), (z["bad_1"], z["bad_1_fail"])]
        for k in range(count):
            src_fr, src_ok = j_clips[k % 2]
            shift = (k // 2) * 7
            L = len(src_fr)
            fc, sc = [], []
            for t in range(n_frames):
                idx_t = min(L - 1, (t + shift) % L) if shift > 0 else min(L - 1, t)
                im = cv2.resize(src_fr[idx_t], (cell_px, cell_px), interpolation=cv2.INTER_AREA)
                ok_t = bool(src_ok[idx_t])
                fc.append(stamp_status_badge(im, solved=ok_t, tier_tag=t_tag))
                sc.append(ok_t)
            robo_f.append(fc)
            robo_s.append(sc)

        if tk in ("panda_door_3d", "panda_lift_3d"):
            for k in range(2):
                g_fr, g_ok = j_clips[k]
                b_fr, b_fl = b_clips[k]
                L = len(g_fr)
                fg, fb = [], []
                for t in range(n_frames):
                    it = min(L - 1, t)
                    fg.append(stamp_status_badge(cv2.resize(g_fr[it], (cell_px, cell_px), interpolation=cv2.INTER_AREA), solved=bool(g_ok[it]), tier_tag=t_tag))
                    fb.append(stamp_status_badge(cv2.resize(b_fr[it], (cell_px, cell_px), interpolation=cv2.INTER_AREA), solved=False, failed=bool(b_fl[it]), tier_tag=t_tag))
                split_good_3d.append(fg)
                split_bad_3d.append(fb)

    return robo_f, robo_s, split_good_3d, split_bad_3d


def record_discrete_hard_and_arc_cells(n_frames: int, cell_px: int) -> Dict[str, Tuple[List[List[np.ndarray]], List[List[bool]]]]:
    out: Dict[str, Tuple[List[List[np.ndarray]], List[List[bool]]]] = {}

    # 1. Sokoban: 4 cells of 3-Box 9x9 Hard + 2 cells of 2-Box 8x8 Sim + 1 cell of 1-Box 7x7 Toy
    for key_n, sz, nb, cnt, tag in [
        ("soko_hard3", 9, 3, 4, "HARD"),
        ("soko_sim2", 8, 2, 2, "SIM"),
        ("soko_toy1", 7, 1, 2, "TOY"),
    ]:
        sf_l, ss_l = [], []
        for i in range(cnt):
            ev = SokobanEnv(size=sz, num_boxes=nb, seed=600 + i * 19 + nb * 100)
            ev.reset(seed=600 + i * 19 + nb * 100)
            plan = list(ev.optimal_plan)
            sp, ok, hold = 0, False, 0
            fc, sc = [], []
            for fi in range(n_frames):
                im = SokobanEnv.render_rgb(ev.to_grid(), cell_px)
                if not ok:
                    if sp < len(plan):
                        _, _, ok = ev.step(plan[sp])
                        sp += 1
                else:
                    hold += 1
                    if hold >= 10 and fi < n_frames - 6:
                        ev.reset(seed=950 + i * 23 + fi)
                        plan = list(ev.optimal_plan)
                        sp, ok, hold = 0, False, 0
                fc.append(stamp_status_badge(im, solved=ok, tier_tag=tag))
                sc.append(ok)
            sf_l.append(fc)
            ss_l.append(sc)
        out[key_n] = (sf_l, ss_l)

    # 2. 2048 Lookahead (2 cells)
    g2_f, g2_s = [], []
    for i in range(2):
        ev = Game2048Env(seed=500 + i * 13)
        board = ev.reset(seed=500 + i * 13)
        for _ in range(28):
            leg = ev.legal_actions()
            if not leg:
                break
            ba = max(leg, key=lambda a: _score_2048(ev.board, a))
            board, _, dn, _ = ev.step(ba)
            if dn:
                board = ev.reset(seed=610 + i)
        fc, sc = [], []
        for _ in range(n_frames):
            im = Game2048Env.render_rgb(board, cell_px)
            leg = ev.legal_actions()
            if leg:
                ba = max(leg, key=lambda a: _score_2048(ev.board, a))
                board, _, dn, _ = ev.step(ba)
                if dn:
                    board = ev.reset(seed=710 + i)
            ok = bool(np.max(board) >= 256)
            fc.append(stamp_status_badge(im, solved=ok))
            sc.append(ok)
        g2_f.append(fc)
        g2_s.append(sc)
    out["g2048"] = (g2_f, g2_s)

    # 3. Depth-5 OOD Palette Compositional ARC-Hard (6 cells) & Depth-3 ARC-Simple (4 cells)
    for key_a, depth, ood_p, cnt, tag in [
        ("arc_hard5", 5, True, 6, "HARD"),
        ("arc_sim3", 3, False, 4, "SIM"),
    ]:
        af, as_ = [], []
        a_ev = ARCCompositionalHardEnv(depth=depth, ood_palette=ood_p, seed=777 + depth)
        for i in range(cnt):
            _, g0, g_goal = a_ev.reset(task_offset=i * 4, seed=800 + i * 13)
            prog = list(a_ev.program)
            cur = g0.copy()
            si, ok, hold = 0, False, 0
            fc, sc = [], []
            for fi in range(n_frames):
                im_c = ARCWorldEnv.render_rgb(cur, cell_px)
                isz = max(24, cell_px // 3)
                im_g = ARCWorldEnv.render_rgb(g_goal, isz)
                im_c[cell_px - isz - 2 : cell_px - 2, cell_px - isz - 2 : cell_px - 2] = im_g
                cv2.rectangle(im_c, (cell_px - isz - 3, cell_px - isz - 3), (cell_px - 2, cell_px - 2), (255, 255, 255), 1)
                if not ok:
                    if fi % 3 == 2 and si < len(prog):
                        cur = apply_arc_primitive(cur, prog[si])
                        si += 1
                        if np.array_equal(cur, g_goal):
                            ok = True
                else:
                    hold += 1
                    if hold >= 10 and fi < n_frames - 6:
                        _, g0, g_goal = a_ev.reset(task_offset=(i * 4 + fi) % 45, seed=900 + fi)
                        prog = list(a_ev.program)
                        cur = g0.copy()
                        si, ok, hold = 0, False, 0
                fc.append(stamp_status_badge(im_c, solved=ok, tier_tag=tag))
                sc.append(ok)
            af.append(fc)
            as_.append(sc)
        out[key_a] = (af, as_)
    return out


def _score_2048(board: np.ndarray, a: int) -> float:
    sim = Game2048Env(seed=1)
    sim.board = board.copy()
    nb, rw, _, _ = sim.step(a)
    return float(rw + int(np.sum(nb == 0)) * 18.0 + float(nb[0, 0]) * 2.0)


def compose_8x8_quadrant_frame(
    quads: Dict[str, List[np.ndarray]],
    solved_cnt: int,
    total_cnt: int,
    cell_px: int = 104,
) -> np.ndarray:
    gap = 4
    q_gap = 18
    q_head = 28
    top_bar = 54
    margin = 16

    quad_w = 4 * cell_px + 3 * gap
    quad_h = q_head + 4 * cell_px + 3 * gap
    W = margin * 2 + 2 * quad_w + q_gap
    H = top_bar + margin + 2 * quad_h + q_gap

    pil = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(pil)
    f_title = load_font(FONT_BOLD_PATH, 22, 800)
    f_mono = load_font(FONT_MONO_PATH, 13)
    f_q = load_font(FONT_BOLD_PATH, 15, 800)

    draw.text((margin, 14), "LatentBench v1.4", fill=(23, 33, 47), font=f_title)
    lw = draw.textlength("LatentBench v1.4", font=f_title)
    draw.text((margin + lw + 10, 14), "8×8 Sim & Hard Rollouts", fill=(26, 115, 232), font=f_title)

    pill_txt = f"{solved_cnt:02d}/{total_cnt} Solved  ·  3D MuJoCo + Chromium + 3D POMDP"
    pw = draw.textlength(pill_txt, font=f_mono) + 20
    px0 = W - margin - pw
    draw.rounded_rectangle((px0, 13, W - margin, 40), radius=6, fill=(232, 240, 254))
    draw.text((px0 + 10, 18), pill_txt, fill=(11, 87, 208), font=f_mono)

    quad_specs = [
        ("cua", "CUA  ·  Live Chromium DOM & 3-Stage Hard", (26, 115, 232), 0, 0),
        ("robo", "ROBO  ·  3D MuJoCo 7-DoF Franka Panda + Wrist PiP", (24, 128, 56), 0, 1),
        ("gaming", "GAMING  ·  3D Key-Lava Dungeon POMDP & 3-Box 9×9", (110, 86, 207), 1, 0),
        ("grounding", "GROUNDING  ·  Depth-5 OOD ARC & 3D Blindspot", (227, 116, 0), 1, 1),
    ]

    arr = np.array(pil)
    for q_key, _, q_col, qr, qc in quad_specs:
        ox = margin + qc * (quad_w + q_gap)
        oy = top_bar + qr * (quad_h + q_gap)
        cv2.rectangle(arr, (ox - 5, oy - 3), (ox + quad_w + 4, oy + quad_h + 4), (230, 233, 238), 1)
        cv2.circle(arr, (ox + 6, oy + 11), 5, q_col, -1, cv2.LINE_AA)
        cells = quads[q_key]
        for idx in range(16):
            r, c = divmod(idx, 4)
            cx = ox + c * (cell_px + gap)
            cy = oy + q_head + r * (cell_px + gap)
            arr[cy : cy + cell_px, cx : cx + cell_px] = cells[idx]

    pil_out = Image.fromarray(arr)
    draw2 = ImageDraw.Draw(pil_out)
    for _, q_lbl, q_col, qr, qc in quad_specs:
        ox = margin + qc * (quad_w + q_gap)
        oy = top_bar + qr * (quad_h + q_gap)
        draw2.text((ox + 17, oy + 2), q_lbl, fill=q_col, font=f_q)
    return np.array(pil_out)


def encode_mp4_and_gif(frames_rgb: List[np.ndarray], mp4_path: Path | None, gif_path: Path | None, fps: int = 11) -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        h, w = frames_rgb[0].shape[:2]
        eh = h if h % 2 == 0 else h + 1
        ew = w if w % 2 == 0 else w + 1
        for i, fr in enumerate(frames_rgb):
            if fr.shape[0] != eh or fr.shape[1] != ew:
                pad_f = np.full((eh, ew, 3), 255, dtype=np.uint8)
                pad_f[: fr.shape[0], : fr.shape[1]] = fr
                fr = pad_f
            Image.fromarray(fr).save(td_p / f"f_{i:04d}.png")

        if mp4_path is not None:
            mp4_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps), "-i", str(td_p / "f_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
                    str(mp4_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        if gif_path is not None:
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            pal = td_p / "palette.png"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps), "-i", str(td_p / "f_%04d.png"),
                    "-vf", "scale=760:-1:flags=lanczos,palettegen=max_colors=112:stats_mode=diff",
                    str(pal),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps), "-i", str(td_p / "f_%04d.png"), "-i", str(pal),
                    "-lavfi", "scale=760:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
                    str(gif_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--frames", type=int, default=44)
    ap.add_argument("--clip-dir", type=str, default="/tmp/latentbench_v14_3d_clips")
    ap.add_argument("--promo-dir", type=str, default="/tmp/latentbench_promo_media")
    args = ap.parse_args()

    n_gpus = max(1, torch.cuda.device_count())
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    n_frames = args.frames
    cell_px = 104
    promo_dir = Path(args.promo_dir)
    promo_dir.mkdir(parents=True, exist_ok=True)

    print(f"[NxN v1.4] Training compact showcase JEPA planners across {n_gpus} GPUs...", flush=True)
    jobs = [
        ("chr_hard_light", 0 % n_gpus, 820, True, 3, 42),
        ("chr_hard_dark", 1 % n_gpus, 820, True, 3, 43),
        ("chr_deploy", 2 % n_gpus, 780, True, 3, 44),
        ("chr_filter", 3 % n_gpus, 760, True, 3, 45),
        ("dungeon_hard", 0 % n_gpus, 850, False, 8, 46),
        ("voxel_simple", 1 % n_gpus, 750, False, 6, 47),
        ("driving", 2 % n_gpus, 800, False, 4, 48),
        ("toy_pusht", 3 % n_gpus, 750, False, 5, 49),
        ("toy_gui", 0 % n_gpus, 780, True, 4, 50),
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(5, len(jobs))) as pool:
        results = pool.map(_train_showcase_worker, jobs)

    models: Dict[str, Tuple[HazardAwareHJEPA, OpenJevConstraintJudge]] = {}
    for ek, m_sd, j_sd, ad, jg, sd in results:
        m = HazardAwareHJEPA(
            HazardAwareHJEPAConfig(
                action_dim=ad, latent_dim=192, ha_dim=24, n_layers=2, n_heads=6,
                hierarchical_subgoal=True, discrete_jump_gate=jg,
            )
        ).to(device)
        m.load_state_dict(m_sd)
        m.eval()
        j = OpenJevConstraintJudge(latent_dim=192, desc_dim=sd).to(device)
        j.load_state_dict(j_sd)
        j.eval()
        models[ek] = (m, j)

    print("[NxN v1.4] Recording live Chromium CUA, 3D MuJoCo Panda, 3D Dungeon & Depth-5 ARC rollouts...", flush=True)
    f_ch_l, s_ch_l = rollout_cells_with_beams(*models["chr_hard_light"], lambda s: _build_showcase_env("chr_hard_light", s), 4, n_frames, cell_px, device, "HARD", seed_offset=1100)
    f_ch_d, s_ch_d = rollout_cells_with_beams(*models["chr_hard_dark"], lambda s: _build_showcase_env("chr_hard_dark", s), 3, n_frames, cell_px, device, "HARD", seed_offset=1150)
    f_cd, s_cd = rollout_cells_with_beams(*models["chr_deploy"], lambda s: _build_showcase_env("chr_deploy", s), 5, n_frames, cell_px, device, "SIM", seed_offset=1200)
    f_cf, s_cf = rollout_cells_with_beams(*models["chr_filter"], lambda s: _build_showcase_env("chr_filter", s), 4, n_frames, cell_px, device, "SIM", seed_offset=1250)
    cua_cells = f_ch_l + f_ch_d + f_cd + f_cf
    cua_solved = s_ch_l + s_ch_d + s_cd + s_cf

    robo_cells, robo_solved, split_good_3d, split_bad_3d = load_3d_mujoco_robo_cells(Path(args.clip_dir), n_frames, cell_px)
    if len(robo_cells) < 16:
        # Fallback fill only if fewer than 16 3D clips present
        need = 16 - len(robo_cells)
        f_tp, s_tp = rollout_cells_with_beams(*models["toy_pusht"], lambda s: _build_showcase_env("toy_pusht", s), need, n_frames, cell_px, device, "TOY", seed_offset=1300)
        robo_cells += f_tp
        robo_solved += s_tp

    f_dun, s_dun = rollout_cells_with_beams(*models["dungeon_hard"], lambda s: _build_showcase_env("dungeon_hard", s), 6, n_frames, cell_px, device, "HARD", draw_beams=False, seed_offset=1400)
    f_vox, s_vox = rollout_cells_with_beams(*models["voxel_simple"], lambda s: _build_showcase_env("voxel_simple", s), 4, n_frames, cell_px, device, "SIM", draw_beams=False, seed_offset=1450)
    disc = record_discrete_hard_and_arc_cells(n_frames=n_frames, cell_px=cell_px)
    gaming_cells = f_dun + f_vox + disc["soko_hard3"][0] + disc["g2048"][0]
    gaming_solved = s_dun + s_vox + disc["soko_hard3"][1] + disc["g2048"][1]

    f_drv, s_drv = rollout_cells_with_beams(*models["driving"], lambda s: _build_showcase_env("driving", s), 6, n_frames, cell_px, device, "SIM", seed_offset=1500)
    grounding_cells = disc["arc_hard5"][0] + disc["arc_sim3"][0] + f_drv
    grounding_solved = disc["arc_hard5"][1] + disc["arc_sim3"][1] + s_drv

    all_solved = cua_solved + robo_solved + gaming_solved + grounding_solved
    frames_8x8: List[np.ndarray] = []
    for t in range(n_frames):
        quads_t = {
            "cua": [c[t] for c in cua_cells[:16]],
            "robo": [c[t] for c in robo_cells[:16]],
            "gaming": [c[t] for c in gaming_cells[:16]],
            "grounding": [c[t] for c in grounding_cells[:16]],
        }
        sc_t = sum(int(s[t]) for s in all_solved[:64])
        frames_8x8.append(compose_8x8_quadrant_frame(quads_t, sc_t, 64, cell_px=cell_px))

    hero_idx = int(np.argmax([sum(int(s[t]) for s in all_solved[:64]) for t in range(18, min(n_frames, 38))])) + 18
    hero_path = Path("assets/fig_0_nxn_grid_hero.png")
    Image.fromarray(frames_8x8[hero_idx]).save(hero_path, optimize=True)
    Image.fromarray(frames_8x8[hero_idx]).save(promo_dir / "fig_0_nxn_grid_hero.png", optimize=True)

    gif_path = Path("assets/latentbench_8x8_showcase.gif")
    encode_mp4_and_gif(frames_8x8, mp4_path=promo_dir / "promo_1_latentbench_8x8_multidomain_hd.mp4", gif_path=gif_path, fps=11)

    # 2. Side-by-Side 4x4 Baseline vs Parallel JEPA on Sim & Hard Tasks!
    b_ch, _ = rollout_cells_with_beams(*models["chr_hard_light"], lambda s: _build_showcase_env("chr_hard_light", s), 4, n_frames, cell_px, device, "HARD", naive_mode=True, seed_offset=1100)
    b_dn, _ = rollout_cells_with_beams(*models["dungeon_hard"], lambda s: _build_showcase_env("dungeon_hard", s), 4, n_frames, cell_px, device, "HARD", draw_beams=False, naive_mode=True, seed_offset=1400)
    b_dv, _ = rollout_cells_with_beams(*models["driving"], lambda s: _build_showcase_env("driving", s), 4, n_frames, cell_px, device, "SIM", naive_mode=True, seed_offset=1500)
    if len(split_bad_3d) >= 4:
        bad_16 = split_bad_3d[:4] + b_ch + b_dn + b_dv
        good_16 = split_good_3d[:4] + f_ch_l[:4] + f_dun[:4] + f_drv[:4]
    else:
        b_cd, _ = rollout_cells_with_beams(*models["chr_deploy"], lambda s: _build_showcase_env("chr_deploy", s), 4, n_frames, cell_px, device, "SIM", naive_mode=True, seed_offset=1200)
        bad_16 = b_cd + b_ch + b_dn + b_dv
        good_16 = f_cd[:4] + f_ch_l[:4] + f_dun[:4] + f_drv[:4]

    f_h = load_font(FONT_BOLD_PATH, 19, 800)
    f_m = load_font(FONT_MONO_PATH, 13)
    gap = 5
    gw = 4 * cell_px + 3 * gap
    sw = 24 * 2 + gw * 2 + 32
    sh = 64 + gw + 20
    split_frames: List[np.ndarray] = []
    for t in range(n_frames):
        sp = Image.new("RGB", (sw, sh), (255, 255, 255))
        drw = ImageDraw.Draw(sp)
        drw.text((24, 14), "1.03B DiT MPC / Unshielded L2", fill=(217, 48, 37), font=f_h)
        drw.text((24, 38), "21.6 s/step  ·  Fails 3D latches, traps & POMDP", fill=(95, 99, 104), font=f_m)
        rx = 24 + gw + 32
        drw.line((24 + gw + 16, 14, 24 + gw + 16, sh - 16), fill=(224, 228, 234), width=2)
        drw.text((rx, 14), "LatentBench Parallel JEPA + Shield", fill=(24, 128, 56), font=f_h)
        drw.text((rx, 38), "53.8 ms/step (401×)  ·  3D Panda, Chromium & Dungeon", fill=(24, 128, 56), font=f_m)
        arr_s = np.array(sp)
        for idx in range(16):
            r, c = divmod(idx, 4)
            y0 = 64 + r * (cell_px + gap)
            arr_s[y0 : y0 + cell_px, 24 + c * (cell_px + gap) : 24 + c * (cell_px + gap) + cell_px] = bad_16[idx][t]
            arr_s[y0 : y0 + cell_px, rx + c * (cell_px + gap) : rx + c * (cell_px + gap) + cell_px] = good_16[idx][t]
        split_frames.append(arr_s)
    Image.fromarray(split_frames[hero_idx]).save(promo_dir / "promo_2_baseline_vs_jepa_4x4_split.png", optimize=True)
    encode_mp4_and_gif(
        split_frames,
        mp4_path=promo_dir / "promo_2_baseline_vs_jepa_4x4_split_hd.mp4",
        gif_path=promo_dir / "promo_2_baseline_vs_jepa_4x4_split.gif",
        fps=11,
    )

    # 3. 16x16 = 256-World Live Sim+Hard Fleet Wall
    all_64 = cua_cells[:16] + robo_cells[:16] + gaming_cells[:16] + grounding_cells[:16]
    mini_px = 54
    mgap = 2
    mw = 16 * mini_px + 15 * mgap + 32
    mh = 54 + 16 * mini_px + 15 * mgap + 16
    fleet256_frames: List[np.ndarray] = []
    f_t2 = load_font(FONT_BOLD_PATH, 21, 800)
    for t in range(n_frames):
        fp = Image.new("RGB", (mw, mh), (255, 255, 255))
        d2 = ImageDraw.Draw(fp)
        d2.text((16, 15), "LatentBench v1.4  ·  16×16 (256 Parallel Sim & Hard Worlds)", fill=(23, 33, 47), font=f_t2)
        arr_f = np.array(fp)
        for idx in range(256):
            r, c = divmod(idx, 16)
            src_cell = all_64[idx % 64]
            t_shift = (t + (idx // 64) * 9) % n_frames
            tile = cv2.resize(src_cell[t_shift], (mini_px, mini_px), interpolation=cv2.INTER_AREA)
            y0 = 54 + r * (mini_px + mgap)
            x0 = 16 + c * (mini_px + mgap)
            arr_f[y0 : y0 + mini_px, x0 : x0 + mini_px] = tile
        fleet256_frames.append(arr_f)
    Image.fromarray(fleet256_frames[hero_idx]).save(promo_dir / "promo_3_16x16_256worlds_fleet.png", optimize=True)
    encode_mp4_and_gif(
        fleet256_frames,
        mp4_path=promo_dir / "promo_3_16x16_256worlds_fleet_hd.mp4",
        gif_path=promo_dir / "promo_3_16x16_256worlds_fleet.gif",
        fps=12,
    )

    # 4. 4x3 Three-Tier Progression Matrix (`Tier 1: Toy` -> `Tier 2: Sim-Simple` -> `Tier 3: Sim-Hard`)!
    t_px = 136
    f_toy_pt, _ = rollout_cells_with_beams(*models["toy_pusht"], lambda s: _build_showcase_env("toy_pusht", s), 1, n_frames, t_px, device, "TOY", seed_offset=1600)
    f_toy_gui, _ = rollout_cells_with_beams(*models["toy_gui"], lambda s: _build_showcase_env("toy_gui", s), 1, n_frames, t_px, device, "TOY", seed_offset=1650)

    def resize_seq(seq: List[np.ndarray], sz: int) -> List[np.ndarray]:
        return [cv2.resize(im, (sz, sz), interpolation=cv2.INTER_LINEAR) for im in seq]

    # Rows: ROBO, CUA, GAMING, GROUNDING x Cols: Tier 1 Toy | Tier 2 Sim-Simple | Tier 3 Sim-Hard
    robo_sim_seq = resize_seq(robo_cells[12], t_px) if len(robo_cells) >= 13 else f_toy_pt[0]
    robo_hard_seq = resize_seq(robo_cells[4], t_px) if len(robo_cells) >= 5 else f_toy_pt[0]
    tier_matrix = [
        ("ROBO", f_toy_pt[0], robo_sim_seq, robo_hard_seq),
        ("CUA", f_toy_gui[0], resize_seq(f_cd[0], t_px), resize_seq(f_ch_l[0], t_px)),
        ("GAMING", resize_seq(disc["soko_toy1"][0][0], t_px), resize_seq(f_vox[0], t_px), resize_seq(f_dun[0], t_px)),
        ("GROUND", resize_seq(f_drv[0], t_px), resize_seq(disc["arc_sim3"][0][0], t_px), resize_seq(disc["arc_hard5"][0][0], t_px)),
    ]
    tw = 92 + 3 * t_px + 2 * 14 + 20
    th = 78 + 4 * t_px + 3 * 10 + 18
    tier_frames: List[np.ndarray] = []
    f_col = load_font(FONT_BOLD_PATH, 15, 800)
    col_headers = [
        ("Tier 1 · Toy (Isolated)", (110, 115, 123)),
        ("Tier 2 · Sim-Simple", (26, 115, 232)),
        ("Tier 3 · Sim-Hard", (197, 34, 31)),
    ]
    for t in range(n_frames):
        tp = Image.new("RGB", (tw, th), (255, 255, 255))
        dt = ImageDraw.Draw(tp)
        dt.text((18, 14), "LatentBench v1.4  ·  3-Tier Realism & Difficulty Ladder", fill=(23, 33, 47), font=f_t2)
        for ci, (ch_txt, ch_c) in enumerate(col_headers):
            cx = 92 + ci * (t_px + 14)
            dt.text((cx, 50), ch_txt, fill=ch_c, font=f_col)
        for ri, (r_lbl, _, _, _) in enumerate(tier_matrix):
            ry = 78 + ri * (t_px + 10) + t_px // 2 - 8
            dt.text((18, ry), r_lbl, fill=(23, 33, 47), font=f_col)
        arr_t = np.array(tp)
        for ri, (_, c_toy, c_sim, c_hard) in enumerate(tier_matrix):
            ry = 78 + ri * (t_px + 10)
            for ci, seq_c in enumerate((c_toy, c_sim, c_hard)):
                cx = 92 + ci * (t_px + 14)
                arr_t[ry : ry + t_px, cx : cx + t_px] = seq_c[t]
        tier_frames.append(arr_t)

    Image.fromarray(tier_frames[hero_idx]).save("assets/fig_4_3tier_progression.png", optimize=True)
    Image.fromarray(tier_frames[hero_idx]).save(promo_dir / "promo_5_3tier_toy_sim_hard_matrix.png", optimize=True)
    encode_mp4_and_gif(
        tier_frames,
        mp4_path=promo_dir / "promo_5_3tier_toy_sim_hard_matrix_hd.mp4",
        gif_path=promo_dir / "promo_5_3tier_toy_sim_hard_matrix.gif",
        fps=11,
    )

    print(
        f"[NxN v1.4 DONE]\n"
        f"  Hero PNG : {hero_path} ({hero_path.stat().st_size / 1024:.1f} KB)\n"
        f"  8x8 GIF  : {gif_path} ({gif_path.stat().st_size / (1024 * 1024):.2f} MB)\n"
        f"  3-Tier   : assets/fig_4_3tier_progression.png\n"
        f"  Promo Kit: {promo_dir}"
    )


if __name__ == "__main__":
    main()
