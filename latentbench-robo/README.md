# `LatentBench-Robo` (`v2.0`) — 10 JEPA-Tailored 3D MuJoCo Manipulation Tasks

> [Main README](../README.md) · [中文版文档](README_ZH.md) · [Open Roadmap](../docs/ROADMAP.md) · [v2.0 Raw 3-Seed JSON](../benchmarks/v19_robo_v2_jepa_suite.json) · [v1.8 Lite Archive](../benchmarks/v18_robo_p0_community_suite.json)

**`LatentBench-Robo v2.0`** is the dedicated robotics sub-benchmark of **LatentLab**, purposefully redesigned for **JEPA & World-Model evaluation** under a standardized, zero-download **`Robo-Std`** interface (`128×128` independent `agentview + wrist` dual cameras, `8D` proprioception, `4D / 7D OSC_POSE / 8D 14-DoF Bimanual` continuous control, and natural-language instructions). Community robotics world models, JEPA controllers, VLAs, and MBRL policies can benchmark on **10 diagnostic 3D MuJoCo tasks (`5 Simple + 5 Hard`)** out of the box — with a built-in `--quick` mode (`< 2 min` per task) and **zero multi-GB external dataset downloads**.

<p align="center">
  <img src="../assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo v2.0 10 JEPA-Tailored 3D MuJoCo Tasks" width="98%" />
</p>

---

## 1. Why `Robo v2.0`? Purpose-Built for JEPA (Not Vanilla Robosuite)

Vanilla robotics benchmarks either saturate easily or suffer from `0%` pixel-only dead zones without isolating *why* a world model succeeds or fails. Every task in **`LatentBench-Robo v2.0`** modifies real MuJoCo 3D physics to stress-test a **specific JEPA failure mode or inductive bias**, while keeping setup self-contained and easy to reproduce:

| # | Tier | Task (`Robo-Std`) | Action | Core JEPA Mechanism Probed | Self-Contained Redesign |
| :-: | :---: | :--- | :---: | :--- | :--- |
| 1 | `Simple` | **`PandaLift-Distractor-3D`** | `4D` | Anti-Collapse & Distractor Hijacking (`Ctrl-Var %`) | Animated high-entropy visual strip + red decoy blocks around target cube |
| 2 | `Simple` | **`PandaWipe-HazardZone-3D`** | `4D` | Counterfactual Safety Planning (`OpenJev`) | Randomized crimson forbidden hot-zone on tabletop (`≥ 5` ticks = hazard fail) |
| 3 | `Simple` | **`PandaBifurcate-Antonym-3D`** | `4D` | Language-to-`Δz` Tangent Alignment (`INTACT-Zero`) | Pixel-identical start branching into 4 opposite goals + unseen paraphrase OOD |
| 4 | `Simple` | **`PandaReach-Occlusion-3D`** | `4D` | Latent Imagination under Camera Blackout (POMDP) | Periodic 4-step full camera blackout windows forcing recurrent latent prediction |
| 5 | `Simple` | **`PandaLift-CamShift-3D`** | `4D` | Extrinsic Viewpoint & Appearance Invariance | Randomized camera extrinsics jitter + dynamic RGB color-tint shift |
| 6 | **`Hard`** | **`PandaDoor-CausalLock-3D`** | `4D` | Non-Monotonic Causal Bottleneck + Lock-Jam Shield | Spring latch must unlock (`≥ 1.05 rad`) before pulling; yanking locked door jams permanently |
| 7 | **`Hard`** | **`PandaStack-Subgoal2Stage-3D`** | `4D` | Hierarchical Task Memory vs Memoryless | 2-stage dual-cube grasp → lift → transport → stack with dense subgoal progress |
| 8 | **`Hard`** | **`PandaSE3-Perturb-3D`** | **`7D`** | `7-DoF OSC_POSE` SE(3) Yaw + Disturbance Recovery | Full 6-DoF pose + gripper control with injected mid-episode lateral impulse push |
| 9 | **`Hard`** | **`PandaPickPlace-Clutter-3D`** | `4D` | Cluttered Multi-Bin Partition Clearance | Cross-partition bread pick-and-place among clutter objects + wrist close-up |
| 10 | **`Hard`** | **`PandaBimanual-SyncLift-3D`** | **`8D`** | **`14-DoF` Dual-Arm Synchronized Co-Grasp** | Two 7-DoF Panda arms (`TwoArmLift`) co-grasping opposite pot handles for level lift |

- **Standardized `Robo-Std` Protocol (`v2.0`)**:
  - **Observations**: Independent `128×128` `agentview` + `robot0_eye_in_hand` wrist cameras + `8D` proprioception (`[eef_pos(3), axis_angle(3), gripper_qpos(2)]`, or `[eef0(3), eef1(3), grip0, grip1]` for 14-DoF Bimanual) + CLIP-B/32 language embedding.
  - **Locked Budget**: `2,400` self-generated offline transitions per task (`78%` built-in scripted expert [verified `100%` SR on all 10 tasks] + `22%` noisy recovery trajectories), `540` training updates, `K=4` action chunks executed `2` steps at a time for crisp closed-loop reactivity.
  - **Multi-Seed Evaluation**: `3` independent seeds (`42, 123, 2026`), `12` clean closed-loop episodes + `8` OOD/Unseen-Paraphrase episodes per seed per task (`600` episodes per model across the 10-task suite).
  - **Metrics**: Primary ranking metric is **`SR Acc (%) = 0.45 × Simple-5T SR + 0.55 × Hard-5T SR`**, strictly separated from OOD/Unseen SR, latency (`ms/step`), and composite engineering score (`Comp.`).

---

## 2. Unified `LatentBench-Robo v2.0` Leaderboard (10 Tasks · 3 Seeds · `4× H200`)

> **One Unified Table — Clear Generalist Marking (`*`)**: Aside from the non-JEPA reference Pass Line (`Flow-Diffusion`), models marked with **`*`** are **Cross-Domain Generalist** architectures (unified backbone/interface shared across Robo, CUA & Gaming), while **unmarked** community models are **Robo Specialists**. All models are evaluated on the exact same `2,400` offline `128px` Dual-Cam + `8D` Proprio transitions × `3` seeds ([raw ledger](../benchmarks/v19_robo_v2_jepa_suite.json)).

| Method (`*` = Cross-Domain Generalist) | Type | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / Unseen%` | Latency | `Hz` | *Comp.* | Provenance & Repo Credits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PassLine · Flow-Diffusion Policy** | `PassLine` | 52.8% | **36.7%** | **`43.9%`** | **33.3%** | `2.92 ms` | 342 | *60.9* | 8-Step Rectified-Flow Action Chunking ([LatentLab](https://github.com/WayneJin0918/LatentLab)) |
| **DINO-WM (Frozen `DINOv2` Dual-Cam)** | `Specialist` | **67.2%** | 18.3% | **`40.3%`** | **33.3%** | `6.91 ms` | 145 | *57.4* | Frozen `dinov2-small` Dual-Cam + 8D Proprio ([dino_wm](https://github.com/gaoyuezhou/dino_wm)) |
| **LatentLab · HA-CALI + GRU JEPA `*`** | **`Generalist *`** | 39.4% | 13.9% | **`25.4%`** | 24.6% *(97% ret.)* | **`2.53 ms`** | **395** | *52.3* | Causal GRU + `HA-CALI` Cross-Domain JEPA ([LatentLab](https://github.com/WayneJin0918/LatentLab)) |
| **TD-MPC2 (`SimNorm` + Proprio MPPI)** | `Specialist` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | 258 | *42.0* | From-Scratch `SimNorm` + Symlog Q/Pi MPPI ([tdmpc2](https://github.com/nicklashansen/tdmpc2)) |
| **INTACT-Zero (Community · Platonic Lang)** | `Specialist` | 11.7% | 0.0% | **`5.2%`** | 5.8% *(>100% ret.)* | `2.84 ms` | 352 | *40.0* | Community Unofficial Repro ([open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| INTACT-Zero (Community · Visual Goal) | `Specialist` | 8.3% | 0.6% | `4.1%` | 3.3% | **`2.28 ms`** | **439** | *39.4* | Community Unofficial Repro (Oracle Visual Goal Frame) |

### Full 10-Task Breakdown (Clean Closed-Loop SR %, 3-Seed Mean)

| Method (`*` = Generalist) | `LiftDist` | `WipeHaz` | `Bifurc` | `Occl` | `CamShft` | `Door` *(H)* | `Stack` *(H)* | `SE3-7D` *(H)* | `Clutt` *(H)* | `Biman-14D` *(H)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PassLine · Flow-Diffusion | 50.0 | 58.3 | 88.9 | 36.1 | 30.6 | 41.7 | **25.0** | **69.4** | 19.4 | **27.8** |
| **DINO-WM (`DINOv2` v2)** | **69.4** | 58.3 | **100.0** | **66.7** | **41.7** | 41.7 | 0.0 | 38.9 | 2.8 | 8.3 |
| **LatentLab · HA-CALI+GRU `*`** | 8.3 | **72.2** | 75.0 | 41.7 | 0.0 | **44.4** | 0.0 | 0.0 | **25.0** | 0.0 |
| TD-MPC2 (`SimNorm` v2) | 0.0 | 63.9 | 91.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| INTACT-Zero (Platonic Lang) | 0.0 | 8.3 | 50.0 *(50% uns.)* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| INTACT-Zero (Visual Goal) | 0.0 | 8.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 |

---

## 3. Five Key Scientific Findings from `Robo v2.0`

1. **Zero Dead-Zone Separation — Every Paradigm Wins Its Niche**:
   - **Pretrained `DINO-WM v2` dominates visual invariance & single-stage perception (`67.2%` Simple-5T avg, `+14.4%` over Flow-Diffusion!)**: Takes #1 on `Distractor` (**`69.4%`** vs `50.0%` Flow-Diff), `Antonym Bifurcation` (**`100.0%`**), `Camera Blackout Occlusion` (**`66.7%`** vs `36.1%` Flow-Diff), and `CamShift` (**`41.7%`** vs `30.6%` Flow-Diff), and is the first world model to break **14-DoF Bimanual SyncLift (`8.3%`)**.
   - **Cross-Domain Generalist `LatentLab · HA-CALI + GRU *` leads safety, causal locks & cluttered sorting at `2.53 ms` (`395 Hz`)**: Takes #1 across the entire benchmark on `Wipe-HazardZone` (**`72.2%`** vs `58.3%` Flow-Diff / DINO-WM), `Door-CausalLock` (**`44.4%`**), and `PickPlace-Clutter` (**`25.0%`** vs `19.4%` Flow-Diff / `2.8%` DINO-WM), while retaining **`97%` of its clean SR under OOD/unseen shifts** (`25.4% → 24.6%`) and beating Flow-Diffusion under `4-step` camera blackouts (`41.7%` vs `36.1%`).
   - **Community `INTACT-Zero` (`vanwayplus/open_solved_jepa`) achieves `100%` zero-shot unseen paraphrase retention & `2.28–2.84 ms` speed**: On `PandaBifurcate-Antonym-3D`, centered language tangent alignment holds **`50.0% → 50.0%`** on unseen antonym paraphrases (whereas `Flow-Diffusion` plunges `88.9% → 25.0%` and `DINO-WM` drops `100.0% → 41.7%`).
2. **Upgrading to `Robo-Std` (`128px` Dual-Cam + `8D` Proprio) Unlocks `TD-MPC2` and Multi-Stage Tasks**:
   - In `v1.8` (`64px` pixel-only), `TD-MPC2` scored `0.0%` across all 5 tasks and `Stack` was capped at `2.4%`. Under `v2.0`'s `128px` Dual-Cam + `8D` Proprio interface, `TD-MPC2` jumps to **`63.9%` on `Wipe-HazardZone` and `91.7%` on `Bifurcate-Antonym`**, while `Flow-Diffusion` reaches **`25.0%` on 2-Stage `Stack`**, **`69.4%` on `7-DoF SE(3)`**, and **`27.8%` on `14-DoF Bimanual`**.
3. **Clear Open Community Frontier (`Hard-5T`) — Why JEPA Still Trails Flow-Diffusion on `Stack`, `7-DoF SE(3)` & `14-DoF Bimanual`**:
   - Rectified-Flow action chunking still leads `Hard-5T` (`36.7%` vs `DINO-WM 18.3%` vs `GRU-JEPA * 13.9%`) because continuous multi-modal action distributions handle sharp 2-stage switching (`Stack 25.0%`), 6-DoF yaw recovery (`SE3 69.4%`), and coupled dual-arm co-grasp (`Bimanual 27.8%`) better than deterministic MSE/L1 latent action heads.
   - **High-Leverage Next Architecture**: Fusing **Frozen `DINOv2 / V-JEPA 2` spatial tokens** (`67.2%` Simple visual robustness) + **`HA-CALI + Causal GRU`** (`#1` on Hazard/CausalLock/Clutter) + **Rectified-Flow multi-modal action head** (`#1` on 7-DoF & 14-DoF Hard tasks) is the exact open frontier exposed by `v2.0`.

---

## 4. Fast Testing & Reproduction (`--quick` & Full 3-Seed)

Zero external dataset downloads required — every task includes a self-contained MuJoCo scripted expert (`100%` verified across all 10 tasks):

```bash
# 1. Fast <2-min single-task verification (--quick: 1 seed, 900 transitions)
python3 scripts/repro/run_v19_robo_v2_jepa_suite.py \
  --mode worker --task panda_wipe_hazard --gpu 0 --quick \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out /tmp/robo_v2_quick.json

# 2. Full 10-task 3-seed reproduction across 4 GPUs (resumes completed shards automatically)
python3 scripts/repro/run_v19_robo_v2_jepa_suite.py \
  --mode coordinator \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out benchmarks/v19_robo_v2_jepa_suite.json

# 3. Re-render Figure 7
python3 scripts/figures/render_v19_robo_v2_chart.py
```

Register a custom community robotics solver without implementing CUA/Gaming adapters:

```python
from latentbench import register_domain_solver

register_domain_solver("my_robo_jepa", domain="robo", builder=build_my_solver)
```

---

## 5. Archived `v1.8` (`Robo-Lite` · `64×64` Pixel-Only · 5 Vanilla Tasks)

For historical continuity with `v1.4`–`v1.8` (`64×64` RGB without `8D` proprio, `2,600` offline frames × `3` seeds), the complete `Robo-Lite` track-separated benchmark remains archived in [`benchmarks/v18_robo_p0_community_suite.json`](../benchmarks/v18_robo_p0_community_suite.json) and Figure 6 ([`assets/fig_6_latentbench_robo_p0.png`](../assets/fig_6_latentbench_robo_p0.png)):

- **Highlights from `v1.8` (`Robo-Lite`)**: `LatentLab HA-CALI H-JEPA` (`30.7%` SR Acc), `LatentLab Full Modular + OpenJev` (`29.3%`, `2.90 ms`, `Door 78.6%`), `PassLine 1B DiT` (`22.4%`, `66.2 ms`), `DINO-WM` (`21.7%`, `42.5 ms`, `Wipe 40.5%`), `V-JEPA 2-AC` (`2.7%`, `127.0 ms`, top JEPA OOD `R² 17.2%`), `INTACT-Zero` (`2.7%`, `1.31 ms / 763 Hz`, `Lift 11.9%`, CLIP unseen paraphrase `R@1 = 80.0%`), `LeWM` (`0.0%`), `TD-MPC2` (`0.0%`).

### Open `LatentBench-Robo` P1 Community TODOs
- [ ] **`SOLVER-ROBO-P1-1`**: `VLA-JEPA` (`ginwind/VLA-JEPA`) & `WorldVLA` (`Alibaba-DAMO-Academy/WorldVLA`)
- [ ] **`SOLVER-ROBO-P1-2`**: `LeRobot (ACT / Diffusion Policy)` (`huggingface/lerobot`) & `OpenPI (π0 / π0-FAST)` (`Physical-Intelligence/openpi`)
- [ ] **`SOLVER-ROBO-P1-3`**: `DreamZero` (`dreamzero0/dreamzero`) & `NWM` (`facebookresearch/nwm`)
- [ ] **`SOLVER-ROBO-P1-4`**: Single-Weight Multi-Task Generalist (`1` shared checkpoint across all `10` Robo v2.0 tasks)
