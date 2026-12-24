# `LatentBench-Robo` — 3D Manipulation Sub-Benchmark

> [Main README](../README.md) · [中文版](README_ZH.md) · [Raw 3-Seed JSON](../benchmarks/v20_robo_v2_with_lewam_sft.json) · [v1 Archive](archive/v1_robo_lite.md)

**`LatentBench-Robo`** evaluates robotics world models, JEPA controllers, and non-JEPA baselines under a **unified matched-budget SFT protocol** across **10 JEPA-tailored 3D MuJoCo tasks (`5 Simple + 5 Hard`)**. Every task is self-contained (built-in `100%` scripted experts, **zero external dataset downloads**, `< 2 min` `--quick` mode).

<p align="center">
  <img src="../assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo Unified SFT Leaderboard" width="98%" />
</p>

---

## 1. Unified Leaderboard (3 Seeds · All Methods SFT)

> **Role Labels (By Architectural Design, Not Task History)**: **`Baseline`** = Non-JEPA control policy (`Flow-Diffusion`) · **`Generalist *`** = Domain-agnostic latent world-model / JEPA architecture whose core formulation is generic `(o_t, a_t) → z_{t+1}` dynamics with no robotics-specific action-chunk flow or manipulation inductive bias (`DINO-WM`, `LeWM`, `LatentLab`, `TD-MPC2`) · **`Specialist`** = Architecture purpose-built for embodied / robotic control, coupling world modeling with continuous action-chunk Flow Matching + noise-space steering MPC (`LeWAM` World-Action Model), manipulation keypoint/tangent JEPA (`INTACT-Zero`), or robotics VLAs (`OpenPI / VLA-JEPA / WorldVLA`).
>
> **Evaluation Scope**: All rows below use **Per-Task SFT** checkpoints (`2,400` offline transitions/task × `3` seeds `42, 123, 2026`, `600` closed-loop episodes/model). **`SR Acc (%) = 0.45 × Simple (5T) + 0.55 × Hard (5T)`**.

| Role | Method (`*` = Domain-General WM) | Backbone / Regime | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / Unseen%` | Latency | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Specialist`** | **LeWAM (`+Noise-Steer MPC`)** | `Embodied WAM (JEPA+Flow)` | 58.3% | 34.4% | **`45.2%`** | **`37.9%`** | `6.32 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) · [arXiv:2610.12818](https://arxiv.org/abs/2610.12818) |
| **`Baseline`** | **Flow-Diffusion (`8-Step`)** | `Non-JEPA Flow` | 52.8% | **36.7%** | **`43.9%`** | 33.3% | `2.92 ms` | Rectified-Flow Action-Chunking Baseline |
| **`Specialist`** | **LeWAM (`Flow-JEPA` Direct)** | `Embodied WAM (JEPA+Flow)` | 60.6% | 28.3% | **`42.8%`** | 32.1% | `4.25 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) |
| **`Generalist *`** | **DINO-WM `*` (`Frozen DINOv2`)** | `Frozen DINOv2-S` | **67.2%** | 18.3% | **`40.3%`** | 33.3% | `6.91 ms` | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) |
| **`Generalist *`** | **LeWM `*` (`SIGReg` No-EMA)** | `Scratch JEPA` | 42.8% | 28.3% | **`34.8%`** | 32.5% | **`2.00 ms`** | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| **`Generalist *`** | **LatentLab · HA-CALI + GRU `*`** | `Scratch JEPA` | 39.4% | 13.9% | **`25.4%`** | 24.6% | `2.53 ms` | Cross-Domain JEPA ([LatentLab](https://github.com/WayneJin0918/LatentLab)) |
| **`Generalist *`** | **TD-MPC2 `*` (`SimNorm` MPPI)** | `Scratch MBRL` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) |
| **`Specialist`** | **INTACT-Zero (`Platonic Lang`)** | `Robo Keypoint JEPA` | 11.7% | 0.0% | **`5.2%`** | 5.8% | `2.84 ms` | Community repro ([open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| `Specialist` | INTACT-Zero (`Visual Goal`) | `Robo Keypoint JEPA` | 8.3% | 0.6% | `4.1%` | 3.3% | `2.28 ms` | Community repro (Oracle goal frame) |

<details>
<summary><b>Per-Task Closed-Loop SR (%) Breakdown across All 10 Tasks</b></summary>

| Role | Method | `LiftDist` | `WipeHaz` | `Bifurc` | `Occl` | `CamShft` | `Door` *(H)* | `Stack` *(H)* | `SE3-7D` *(H)* | `Clutt` *(H)* | `Biman-14D` *(H)* |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Specialist` | **LeWAM (`+Noise-Steer MPC`)** | 61.1 | 75.0 | 88.9 | 13.9 | **52.8** | **83.3** | 16.7 | 25.0 | 33.3 | 13.9 |
| `Baseline` | Flow-Diffusion (`8-Step`) | 50.0 | 58.3 | 88.9 | 36.1 | 30.6 | 41.7 | 25.0 | **69.4** | 19.4 | **27.8** |
| `Specialist` | **LeWAM (`Flow-JEPA`)** | 66.7 | **83.3** | 75.0 | 30.6 | 47.2 | 69.4 | 16.7 | 11.1 | 22.2 | 22.2 |
| `Generalist *` | **DINO-WM `*` (`DINOv2`)** | **69.4** | 58.3 | **100.0** | **66.7** | 41.7 | 41.7 | 0.0 | 38.9 | 2.8 | 8.3 |
| `Generalist *` | **LeWM `*` (`SIGReg` No-EMA)** | 2.8 | 69.4 | **100.0** | 25.0 | 16.7 | 19.4 | **27.8** | 13.9 | **66.7** | 13.9 |
| `Generalist *` | **LatentLab · HA-CALI+GRU `*`** | 8.3 | 72.2 | 75.0 | 41.7 | 0.0 | 44.4 | 0.0 | 0.0 | 25.0 | 0.0 |
| `Generalist *` | TD-MPC2 `*` (`SimNorm`) | 0.0 | 63.9 | 91.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| `Specialist` | INTACT-Zero (`Platonic Lang`) | 0.0 | 8.3 | 50.0 *(50% uns.)* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `Specialist` | INTACT-Zero (`Visual Goal`) | 0.0 | 8.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 |

</details>

---

## 2. Key Findings

- **`LeWAM (+Noise-Steer MPC)` leads overall (`45.2%` SR, `37.9%` OOD)**: Unifying a 4-mode bidirectional JEPA Transformer + `SIGReg` with Action Flow Matching beats the pure Flow-Diffusion baseline (`43.9%` SR, `33.3%` OOD), reaching **`83.3%` on `CausalLock Door`** (`+41.6%` over baseline) and **`52.8%` on `CamShift`**. Test-time noise-space steering adds `+6.1%` on `Hard-5T` and `+5.8%` on OOD over direct `LeWAM`.
- **`DINO-WM` dominates single-stage visual robustness (`67.2%` Simple-5T)**: Leads `Distractor` (`69.4%`), `Antonym Bifurcation` (`100%`), and `Camera Blackout` (`66.7%`), while trailing end-to-end JEPA+Flow on multi-stage `Hard-5T` (`18.3%`).
- **`LeWM` (`SIGReg` No-EMA + SFT) is the fastest (`2.00 ms / 500 Hz`) and wins `Stack` (`27.8%`) & `Clutter` (`66.7%`)**: Achieves `34.8%` SR with `93%` OOD retention under matched-budget SFT.
- **Cross-domain `Generalist *` (`LatentLab HA-CALI + GRU *`) & `INTACT-Zero`**: `HA-CALI + GRU *` keeps `97%` OOD retention (`25.4% → 24.6%`) at `2.53 ms` and outperforms Flow-Diffusion on `HazardZone`, `Occlusion`, `CausalLock`, and `Clutter`; `INTACT-Zero` holds `100%` zero-shot unseen antonym retention (`50% → 50%`).

---

## 3. Benchmark Suite & Protocol (`Robo-Std`)

<p align="center">
  <img src="../assets/demo_robo_simple_5t.gif" alt="LatentBench-Robo Simple-5T Live MuJoCo Demos" width="98%" /><br />
  <img src="../assets/demo_robo_hard_5t.gif" alt="LatentBench-Robo Hard-5T Live MuJoCo Demos" width="98%" /><br />
  <sub><i>Live 3D MuJoCo rollouts (<code>agentview</code> + bottom-right <code>wrist</code> PiP) across all 5 Simple (blue) &amp; 5 Hard (terracotta) JEPA-tailored tasks.</i></sub>
</p>

- **Interface**: `128×128` independent `agentview + wrist` dual cameras + `8D` proprioception + `CLIP-B/32` language embedding + `4D / 7D OSC_POSE / 8D 14-DoF Bimanual` continuous actions (`K=4` chunks, `2`-step replanning).
- **Locked Budget**: `2,400` self-generated transitions/task (`78%` scripted expert + `22%` noisy recovery), `540` training steps, `3` seeds (`42, 123, 2026`).

| Tier | Task | Action | Mechanism Probed |
| :---: | :--- | :---: | :--- |
| `Simple` | `PandaLift-Distractor-3D` | `4D` | Animated visual distractors & decoy blocks (anti-collapse) |
| `Simple` | `PandaWipe-HazardZone-3D` | `4D` | Dynamic forbidden tabletop hot-zone (counterfactual safety) |
| `Simple` | `PandaBifurcate-Antonym-3D` | `4D` | Pixel-identical start → 4 opposite goals + unseen paraphrases |
| `Simple` | `PandaReach-Occlusion-3D` | `4D` | Periodic 4-step camera blackouts (POMDP latent imagination) |
| `Simple` | `PandaLift-CamShift-3D` | `4D` | Extrinsic camera jitter + dynamic color-tint shift |
| **`Hard`** | `PandaDoor-CausalLock-3D` | `4D` | Non-monotonic latch unlock (`≥ 1.05 rad`) + irreversible lock-jam |
| **`Hard`** | `PandaStack-Subgoal2Stage-3D` | `4D` | 2-stage grasp → transport → stack task memory |
| **`Hard`** | `PandaSE3-Perturb-3D` | **`7D`** | `7-DoF OSC_POSE` yaw alignment + mid-episode lateral push recovery |
| **`Hard`** | `PandaPickPlace-Clutter-3D` | `4D` | Cluttered multi-bin obstacle clearance over partition wall |
| **`Hard`** | `PandaBimanual-SyncLift-3D` | **`8D`** | `14-DoF` dual-arm synchronized co-grasp & level pot lift |

---

## 4. Quick Start & Open Community Solvers

```bash
# Fast <2-min single-task check (--quick: 1 seed, 900 transitions, zero downloads)
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py \
  --mode worker --task panda_door_causal --gpu 0 --quick \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out /tmp/robo_quick.json

# Full 10-task 3-seed reproduction + chart rendering
python3 scripts/repro/run_v19_robo_v2_jepa_suite.py --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out benchmarks/v19_robo_v2_jepa_suite.json
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out benchmarks/v20_robo_v2_with_lewam_sft.json
python3 scripts/figures/render_v19_robo_v2_chart.py
```

**Open Community Solver TODOs**: `VLA-JEPA` · `WorldVLA` · `LeRobot (ACT / Diffusion)` · `OpenPI (π0)` · `DreamZero` · `NWM` · Single-weight 10-task multi-task generalist.
