# `LatentBench-Robo` (`v2.0`) — 10 JEPA-Tailored 3D MuJoCo Manipulation Tasks

> [Main README](../README.md) · [中文版文档](README_ZH.md) · [Open Roadmap](../docs/ROADMAP.md) · [v2.0 Unified SFT JSON (`v20`, incl. LeWAM & LeWM)](../benchmarks/v20_robo_v2_with_lewam_sft.json) · [v1.8 Lite Archive](../benchmarks/v18_robo_p0_community_suite.json)

**`LatentBench-Robo v2.0`** is the dedicated robotics sub-benchmark of **LatentLab**, purposefully redesigned for **fair matched-budget SFT comparison of JEPA & World-Action Models** under a standardized, zero-download **`Robo-Std`** interface (`128×128` independent `agentview + wrist` dual cameras, `8D` proprioception, `4D / 7D OSC_POSE / 8D 14-DoF Bimanual` continuous control, and language instructions). Community robotics world models, JEPA controllers, VLAs, and MBRL policies can benchmark on **10 diagnostic 3D MuJoCo tasks (`5 Simple + 5 Hard`)** out of the box — with a built-in `--quick` mode (`< 2 min` per task) and **zero multi-GB external dataset downloads**.

<p align="center">
  <img src="../assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo v2.0 Unified SFT Leaderboard incl. LeWAM & LeWM" width="98%" />
</p>

---

## 1. Why `Robo v2.0`? Purpose-Built for JEPA (Not Vanilla Robosuite)

Vanilla robotics benchmarks either saturate easily or suffer from `0%` pixel-only dead zones without isolating *why* a world model succeeds or fails. Every task in **`LatentBench-Robo v2.0`** modifies real MuJoCo 3D physics to stress-test a **specific JEPA mechanism or boundary**, while keeping setup self-contained and easy to reproduce:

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

- **Standardized `Robo-Std` Protocol (`v2.0` · All Community Models Compared with Matched-Budget SFT)**:
  - **Observations**: Independent `128×128` `agentview` + `robot0_eye_in_hand` wrist cameras + `8D` proprioception + CLIP-B/32 language embedding.
  - **Locked SFT Budget**: `2,400` self-generated offline transitions per task (`78%` built-in scripted expert [verified `100%` SR on all 10 tasks] + `22%` noisy recovery trajectories), `540` training updates, `K=4` action chunks executed `2` steps at a time.
  - **Multi-Seed Evaluation**: `3` independent seeds (`42, 123, 2026`), `12` clean closed-loop episodes + `8` OOD/Unseen-Paraphrase episodes per seed per task (`600` episodes per model across all 10 tasks).
  - **Metrics**: Primary ranking metric is **`SR Acc (%) = 0.45 × Simple-5T SR + 0.55 × Hard-5T SR`**, strictly separated from `OOD / Unseen %`, latency (`ms/step`), and composite score (`Comp.`).

---

## 2. Unified `LatentBench-Robo v2.0` SFT Leaderboard (10 Tasks · 3 Seeds · `4× H200`)

> **Clear 3-Role Taxonomy in ONE Unified SFT Table**:
> - **`Baseline`**: Non-JEPA reference pass line (`Flow-Diffusion`, 8-step Rectified Flow SFT).
> - **`Community Specialist`**: Open-source robotics world models & JEPA/WAM architectures trained with matched-budget Task SFT (`LeWAM`, `DINO-WM`, `LeWM`, `TD-MPC2`, `INTACT-Zero`).
> - **`Generalist *`** (marked with **`*`**): Cross-domain generalist architecture shared across `Robo / CUA / Gaming` (`LatentLab · HA-CALI + GRU *`, SFT).
>
> Raw 3-seed ledger: [`benchmarks/v20_robo_v2_with_lewam_sft.json`](../benchmarks/v20_robo_v2_with_lewam_sft.json).

| Role | Method (`*` = Generalist) | Regime | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / Unseen%` | Latency | *Comp.* | Provenance & Repo Credits |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Specialist`** | **LeWAM (`+Noise-Steer MPC`)** | `JEPA+Flow SFT` | 58.3% | 34.4% | **`45.2%`** | **`37.9%`** | `6.32 ms` | ***61.0*** | 4-Mode Bi-Transformer + SIGReg + Noise-Steer MPC ([MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) · [arXiv:2610.12818](https://arxiv.org/abs/2610.12818)) |
| **`Baseline`** | **Baseline · Flow-Diffusion** | `Rectified-Flow SFT` | 52.8% | **36.7%** | **`43.9%`** | 33.3% | `2.92 ms` | *60.9* | Non-JEPA 8-Step Action-Chunking Baseline ([LatentLab](https://github.com/WayneJin0918/LatentLab)) |
| **`Specialist`** | **LeWAM (`Flow-JEPA` Direct)** | `JEPA+Flow SFT` | 60.6% | 28.3% | **`42.8%`** | 32.1% | `4.25 ms` | *59.6* | End-to-End 4-Mode JEPA + Action Flow Matching ([MinghaoFu/lewam](https://github.com/MinghaoFu/lewam)) |
| **`Specialist`** | **DINO-WM (`Frozen DINOv2`)** | `Frozen+SFT` | **67.2%** | 18.3% | **`40.3%`** | 33.3% | `6.91 ms` | *57.4* | Frozen `dinov2-small` Dual-Cam + 8D Proprio SFT ([gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm)) |
| **`Specialist`** | **LeWM (`SIGReg No-EMA`)** | `Scratch JEPA+SFT` | 42.8% | 28.3% | **`34.8%`** | 32.5% *(93% ret.)* | **`2.00 ms`** | *57.9* | No-EMA 2-Term `L_pred + SIGReg` + SFT ([lucas-maes/le-wm](https://github.com/lucas-maes/le-wm)) |
| **`Generalist *`** | **LatentLab · HA-CALI + GRU `*`** | `Cross-Domain SFT` | 39.4% | 13.9% | **`25.4%`** | 24.6% *(97% ret.)* | `2.53 ms` | *52.3* | Causal GRU + `HA-CALI` Cross-Domain JEPA ([LatentLab](https://github.com/WayneJin0918/LatentLab)) |
| **`Specialist`** | **TD-MPC2 (`SimNorm MPPI`)** | `MBRL+SFT` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | *42.0* | From-Scratch `SimNorm` + Symlog Q/Pi MPPI ([nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2)) |
| **`Specialist`** | **INTACT-Zero (`Platonic Lang`)** | `Scratch JEPA+SFT` | 11.7% | 0.0% | **`5.2%`** | 5.8% *(>100% ret.)* | `2.84 ms` | *40.0* | Community Unofficial Repro ([vanwayplus/open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| `Specialist` | INTACT-Zero (`Visual Goal`) | `Scratch JEPA+SFT` | 8.3% | 0.6% | `4.1%` | 3.3% | `2.28 ms` | *36.0* | Community Unofficial Repro (Oracle Visual Goal Frame + SFT) |

### Full 10-Task Per-Task Breakdown (Clean Closed-Loop SR %, 3-Seed Mean)

| Role | Method | `LiftDist` | `WipeHaz` | `Bifurc` | `Occl` | `CamShft` | `Door` *(H)* | `Stack` *(H)* | `SE3-7D` *(H)* | `Clutt` *(H)* | `Biman-14D` *(H)* |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Specialist` | **LeWAM (`+Noise-Steer MPC`)** | 61.1 | 75.0 | 88.9 | 13.9 | **52.8** | **83.3** | 16.7 | 25.0 | 33.3 | 13.9 |
| `Baseline` | Baseline · Flow-Diffusion | 50.0 | 58.3 | 88.9 | 36.1 | 30.6 | 41.7 | 25.0 | **69.4** | 19.4 | **27.8** |
| `Specialist` | **LeWAM (`Flow-JEPA`)** | 66.7 | **83.3** | 75.0 | 30.6 | 47.2 | 69.4 | 16.7 | 11.1 | 22.2 | 22.2 |
| `Specialist` | **DINO-WM (`DINOv2`)** | **69.4** | 58.3 | **100.0** | **66.7** | 41.7 | 41.7 | 0.0 | 38.9 | 2.8 | 8.3 |
| `Specialist` | **LeWM (`SIGReg + SFT`)** | 2.8 | 69.4 | **100.0** | 25.0 | 16.7 | 19.4 | **27.8** | 13.9 | **66.7** | 13.9 |
| `Generalist *` | **LatentLab · HA-CALI+GRU `*`** | 8.3 | 72.2 | 75.0 | 41.7 | 0.0 | 44.4 | 0.0 | 0.0 | 25.0 | 0.0 |
| `Specialist` | TD-MPC2 (`SimNorm + SFT`) | 0.0 | 63.9 | 91.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| `Specialist` | INTACT-Zero (`Platonic Lang`) | 0.0 | 8.3 | 50.0 *(50% uns.)* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `Specialist` | INTACT-Zero (`Visual Goal`) | 0.0 | 8.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 |

---

## 3. Key Scientific Takeaways (Why Unified SFT + `LeWAM` Changes the Picture)

1. **`LeWAM (+Noise-Steer MPC)` (`MinghaoFu/lewam`) Takes #1 Overall (`45.2%` SR, `37.9%` OOD) — Outperforming Pure Flow-Diffusion Baseline (`43.9%` SR, `33.3%` OOD)**:
   - Unifying a **4-mode bidirectional JEPA Transformer** (forward, backward, inverse dynamics + policy) + **`SIGReg`** with **Action Flow Matching** solves the deterministic action-head bottleneck of earlier JEPAs while beating pure Flow-Diffusion on `Distractor` (`61.1–66.7%` vs `50.0%`), `HazardZone` (`83.3%` vs `58.3%`), `CamShift` (`52.8%` vs `30.6%`), `CausalLock Door` (**`83.3%`** vs `41.7%`, `+41.6%`!), and `Clutter` (`33.3%` vs `19.4%`).
   - **Test-Time Diffusion-Steering MPC Ablation**: Adding noise-space steering (selecting the flow-matched candidate with minimal forward→inverse dynamics cycle error, `4.25 ms → 6.32 ms`) lifts `LeWAM` **`Hard-5T` from `28.3% → 34.4%` (`+6.1%`)** and **`OOD/Unseen` from `32.1% → 37.9%` (`+5.8%`)**, proving test-time JEPA dynamics verification pays real closed-loop dividends!
2. **Matched-Budget SFT Unlocks `LeWM` (`lucas-maes/le-wm`): `0.0% → 34.8%` SR at `2.00 ms` (`500 Hz`)**:
   - In `v1.8` (`No-SFT` pure L2-CEM), `LeWM` scored `0.0%`. Once evaluated fairly **with Task SFT** on `Robo-Std`, EMA-free `L_pred + SIGReg` becomes the **fastest model on the board (`2.00 ms`)**, retains **`93%` OOD SR (`34.8% → 32.5%`)**, and wins **#1 on `PandaStack-Subgoal2Stage-3D` (`27.8%`)** and **#1 on `PandaPickPlace-Clutter-3D` (`66.7%`)** — while also breaking **14-DoF Bimanual (`13.9%`)**!
3. **Pretrained `DINO-WM` Still Rules Visual Invariance (`67.2%` Simple-5T) & Blackout Occlusion (`66.7%`)**:
   - Frozen `DINOv2` features lead `Distractor` (`69.4%`), `Bifurcate` (`100.0%`), and `Camera Blackout` (`66.7%`), yet still lag `LeWAM` (`34.4%`) and `LeWM-SFT` (`28.3%`) on multi-stage `Hard-5T` (`18.3%`).
4. **Cross-Domain Generalist (`LatentLab HA-CALI + GRU *`) & `INTACT-Zero` Niches**:
   - `LatentLab HA-CALI + GRU *` maintains **`97%` OOD retention** (`25.4% → 24.6%`), runs at `2.53 ms`, and beats Flow-Diffusion on `HazardZone` (`72.2%`), `Occlusion` (`41.7%`), `CausalLock` (`44.4%`), and `Clutter` (`25.0%`).
   - Community `INTACT-Zero` (`vanwayplus/open_solved_jepa`) holds **`100%` zero-shot unseen antonym paraphrase retention** (`50.0% → 50.0%`), whereas `Baseline Flow-Diffusion` plunges `88.9% → 25.0%`.
5. **Clear Next Frontier**: Combining **Frozen `DINOv2 / V-JEPA 2` visual tokens** (`67.2%` Simple) + **`LeWAM` 4-mode Flow-JEPA + Noise-Steer MPC** (`83.3%` CausalDoor & `#1` OOD `37.9%`) + **Recurrent GRU history** (`Occlusion` & `2-Stage Stack`) is the highest-leverage next architecture for breaking `7-DoF SE(3)` (`69.4%`) and `14-DoF Bimanual` (`27.8%`).

---

## 4. Fast Testing & Reproduction (`--quick` & Full 3-Seed)

```bash
# 1. Fast <2-min single-task check (--quick: 1 seed, 900 transitions)
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py \
  --mode worker --task panda_door_causal --gpu 0 --quick \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out /tmp/robo_v20_quick.json

# 2. Reproduce full 10-task 3-seed base suite (v19) + LeWAM & LeWM-SFT suite (v20)
python3 scripts/repro/run_v19_robo_v2_jepa_suite.py \
  --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out benchmarks/v19_robo_v2_jepa_suite.json
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py \
  --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --v19-json benchmarks/v19_robo_v2_jepa_suite.json \
  --out benchmarks/v20_robo_v2_with_lewam_sft.json

# 3. Re-render Figure 7
python3 scripts/figures/render_v19_robo_v2_chart.py
```

---

## 5. Archived `v1.8` (`Robo-Lite` · `64×64` Pixel-Only · 5 Vanilla Tasks)

For historical continuity with `v1.4`–`v1.8` (`64×64` RGB without `8D` proprio, `2,600` frames × `3` seeds), the `Robo-Lite` benchmark remains archived in [`benchmarks/v18_robo_p0_community_suite.json`](../benchmarks/v18_robo_p0_community_suite.json) and Figure 6 ([`assets/fig_6_latentbench_robo_p0.png`](../assets/fig_6_latentbench_robo_p0.png)).

### Open `LatentBench-Robo` P1 Community TODOs
- [ ] **`SOLVER-ROBO-P1-1`**: `VLA-JEPA` (`ginwind/VLA-JEPA`) & `WorldVLA` (`Alibaba-DAMO-Academy/WorldVLA`)
- [ ] **`SOLVER-ROBO-P1-2`**: `LeRobot (ACT / Diffusion Policy)` (`huggingface/lerobot`) & `OpenPI (π0 / π0-FAST)` (`Physical-Intelligence/openpi`)
- [ ] **`SOLVER-ROBO-P1-3`**: `DreamZero` (`dreamzero0/dreamzero`) & `NWM` (`facebookresearch/nwm`)
- [ ] **`SOLVER-ROBO-P1-4`**: Single-Weight Multi-Task Generalist (`1` shared checkpoint across all `10` Robo v2.0 tasks)
