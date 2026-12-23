# `LatentBench-Robo` — Embodied 3D Manipulation Sub-Benchmark (`v1.8`)

> [Main README](../README.md) · [中文版文档](README_ZH.md) · [Open Roadmap](../docs/ROADMAP.md) · [Raw 3-Seed JSON](../benchmarks/v18_robo_p0_community_suite.json)

**`LatentBench-Robo`** is the dedicated robotics sub-benchmark of **LatentLab**, enabling community robotics world models, JEPA controllers, VLAs, and MBRL policies to be evaluated fairly on **5 real 3D MuJoCo 7-DoF Franka Panda tasks** without needing to implement browser (`CUA`) or 3D dungeon (`Gaming`) adapters.

<p align="center">
  <img src="../assets/fig_6_latentbench_robo_p0.png" alt="LatentBench-Robo P0 Community World Models & INTACT-Zero" width="98%" />
</p>

---

## 1. Evaluation Protocol (Locked Budget · 3 Seeds)

All models are evaluated under an identical offline budget and closed-loop 3D physics harness (`Robosuite + MuJoCo + Hardware EGL`, `4D OSC_POSITION [dx, dy, dz, gripper]`):

| Tier | Tasks | Core Physical Challenge | Absorbed Grounding / Safety |
| :--- | :--- | :--- | :--- |
| **`Sim-Simple`** | `PandaLift-3D`, `PandaWipe-3D` | Single-stage 3D rigid-body jaw grasp & continuous tabletop contact wiping | `MuJoCo 3D SE(3) Pose R²` (ID & Lighting/Cam OOD) |
| **`Sim-Hard`** | `PandaDoor-3D`, `PandaStack-3D`, `PandaPickPlace-3D` | Articulated spring-latch (`≥ 1.05 rad` unlock before pull + lock-jam safety), 2-stage dual-cube stacking, cluttered multi-bin sorting + wrist PiP | `MuJoCo 3D MultiBody R²` + `Door` Lock-Jam Safety + `LIBERO-384px` Anchor |

- **Locked Data Budget**: `2,600` offline `64×64` RGB transitions per task (`68%` expert + `32%` structured workspace exploration; no online RL environment rollouts during training).
- **Multi-Seed Evaluation**: `3` independent random seeds (`42, 123, 2026`), `14` clean closed-loop episodes + `8` OOD camera/lighting episodes per seed per task.
- **Composite Domain Score (`Overall`, 0–100)**:
  - `Acc = 0.45 × Sim-Simple + 0.55 × Sim-Hard`
  - `Speed`: log-scaled single-step GPU latency (`0.5 ms → 100`, `5000 ms → 0`)
  - `Robust = 0.55 × OOD-Retention + 0.45 × Safety-Compliance`
  - `Overall = 0.45 × Acc + 0.20 × Speed + 0.20 × Robust + 0.15 × OOD-3D-R²`

---

## 2. Official `LatentBench-Robo` P0 Community Leaderboard (`v1.8`)

Raw ledger: [`benchmarks/v18_robo_p0_community_suite.json`](../benchmarks/v18_robo_p0_community_suite.json) (merged with `v1.4` pass lines from [`benchmarks/v14_latentbench_3tier_sim_and_hard.json`](../benchmarks/v14_latentbench_3tier_sim_and_hard.json)).

| Rank | Method (`LatentBench-Robo`) | `Lift` | `Wipe` | `Door` *(Hard)* | `Stack` *(Hard)* | `Pick` *(Hard)* | `Acc` | Latency | `Speed` | `Rob` | OOD `R²` | **Overall** | Provenance & Repo Credits |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **LatentLab · Full Modular + OpenJev** | 50.0 | 14.3 | **78.6** | 0.0 | 2.4 | 29.3 | `2.90 ms` | 80.9 | **86.1** | 12.0 | **48.4** | From-Scratch (`EMA+SIGReg+HA-CALI+OpenJev`) |
| 2 | LatentLab · HA-CALI H-JEPA (SFT) | **59.5** | 16.7 | 73.8 | 0.0 | 0.0 | **30.7** | `14.5 ms` | 63.4 | 84.2 | 12.0 | 45.1 | From-Scratch (`EMA+SIGReg+HA-CALI+CEM`) |
| 3 | PassLine · Flow-Diffusion (DiT Policy) | 28.6 | 26.2 | 54.8 | 0.0 | 0.0 | 22.4 | `66.2 ms` | 47.0 | 68.3 | **46.0** | 40.0 | From-Scratch Rectified-Flow Chunking |
| 4 | LatentLab · Base JEPA (No HA-CALI/PiP) | 61.9 | 9.5 | 40.5 | 0.0 | 2.4 | 23.9 | `14.5 ms` | 63.4 | 68.8 | 10.4 | 38.8 | From-Scratch Ablation (`v1.4`) |
| 5 | **DINO-WM (Frozen `DINOv2-S/14`)** | 0.0 | **40.5** | 57.1 | **2.4** | **9.5** | 21.7 | `42.5 ms` | 51.8 | 71.5 | 14.5 | **36.6** | Frozen `DINOv2` ([dino_wm](https://github.com/gaoyuezhou/dino_wm)) |
| 6 | PassLine · Classical Visual Servo | 0.0 | 9.5 | 0.0 | 0.0 | 0.0 | 2.2 | `2.20 ms` | 83.9 | 51.7 | 18.0 | 30.8 | Zero-Training RGB Servo |
| 7 | **INTACT-Zero (Community · Direct)** | 11.9 | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | **`1.31 ms`** | **89.5** | 51.9 | 5.7 | **30.4** | Community Unofficial Repro ([open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| 8 | PassLine · Pixel RL (Offline IQL) | 0.0 | 4.8 | 7.1 | 0.0 | 0.0 | 2.4 | `1.90 ms` | 85.5 | 37.8 | 24.0 | 29.3 | From-Scratch Offline Pixel IQL |
| 9 | INTACT-Zero (+Local CEM & OpenJev) | 0.0 | 2.4 | 0.0 | 0.0 | 0.0 | 0.5 | `4.17 ms` | 77.0 | 45.0 | 5.7 | 25.5 | Community INTACT-Zero + Local CEM |
| 10 | TD-MPC2 (`SimNorm` + Q/Pi MPPI) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `9.09 ms` | 68.5 | 45.0 | 4.4 | 23.4 | From-Scratch Offline ([tdmpc2](https://github.com/nicklashansen/tdmpc2)) |
| 11 | LeWorldModel (`LeWM · SIGReg`) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `27.0 ms` | 56.7 | 45.0 | 6.3 | 21.3 | From-Scratch No-EMA ([le-wm](https://github.com/lucas-maes/le-wm)) |
| 12 | **V-JEPA 2-AC (Frozen `ViT-g`)** | 7.1 | 4.8 | 0.0 | 0.0 | 0.0 | 2.7 | `127.0 ms` | 39.9 | 47.1 | **17.2** | 21.2 | Frozen `V-JEPA 2` ([vjepa2](https://github.com/facebookresearch/vjepa2) · [jepa-wms](https://github.com/facebookresearch/jepa-wms)) |

---

## 3. Deep Dive: Community Open-Source `INTACT-Zero` (`vanwayplus/open_solved_jepa`)

> **Provenance Notice**: Our [`latentlab/models/intact_zero.py`](../latentlab/models/intact_zero.py) implements the **community unofficial reproduction of `INTACT-Zero` / `Platonic-INTACT`** adapted from [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) (MIT License) on top of [`zju3dv/SADL`](https://github.com/zju3dv/SADL) and [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) primitives.

1. **Zero-Search Speed Champion (`1.31 ms/step` · `763 Hz`)**:
   - The 4-slot `IntentActionActor` (`[z_t, m_t, z_t ⊙ m_t, A(a_{t-1})]`) eliminates online CEM rollouts, running **`2.2×` faster** than CUDAGraph CEM (`2.90 ms`), **`32×` faster** than `DINO-WM` (`42.5 ms`), **`50×` faster** than `1B DiT` (`66.2 ms`), and **`97×` faster** than `V-JEPA 2-AC` (`127.0 ms`).
   - Reaches **`11.9% ± 12.1%`** on `PandaLift-3D` (**`28.6%` peak seed**, matching `1B DiT` at `50×` lower latency) and **`Overall = 30.4`** (above Offline Pixel IQL `29.3`).
2. **Zero-Template Centered Language Tangent Alignment (`CLIP-B/32` Probe)**:
   - On the 5 `LatentBench-Robo` instructions + 5 unseen paraphrases (`openai/clip-vit-base-patch32`), corpus centering (`e_c = e(u) - e_mean`) shifts raw inter-task cosine from **`+0.7145 → -0.2483`** and `CenteredTangentAlignHead` achieves **`val_cos = 0.7507`**, **`val_cka = 0.8596`**, and **`5-way unseen paraphrase R@1 = 80.0%`**.
3. **Honest Structural Boundaries (Confirming `open_solved_jepa`'s Audit)**:
   - Under `64×64` pixel-only `2.6k`-transition offline data without proprioception or task history, memoryless reactive intent mapping scores `0.0%` on multi-stage articulated `PandaDoor-3D`, 2-stage `PandaStack-3D`, and cluttered `PandaPickPlace-3D`.
   - Adding uncalibrated single-step local CEM (`INTACT-Zero + Local CEM`) raises `Wipe` (`0.0% → 2.4%`) but hurts `Lift` (`11.9% → 0.0%`) due to rollout error in a 256-d pooled dynamics head without spatial `HA-CALI`.

---

## 4. Key Takeaways Across the 5 Community P0 Families

1. **Frozen `DINO-WM` breaks `Sim-Hard` frontiers**: Sets the highest scores across the entire benchmark on `PandaWipe-3D` (**`40.5%`**), `PandaStack-3D` (**`2.4%`**), and `PandaPickPlace-3D` (**`9.5%`**) plus `PandaDoor-3D` (`57.1%`), yet stays `0.0%` on fine-grained jaw grasp (`PandaLift-3D`).
2. **Frozen `V-JEPA 2-AC` breaks `DINO-WM`'s grasp wall & leads OOD 3D grounding**: Video-pretrained motion features lift `PandaLift-3D` to `7.1%` (`21.4%` peak seed) and reach the top JEPA/MBRL OOD 3D `R²` (**`17.2%`**, `Wipe OOD R² = 66.7%`), but `127.0 ms/step` `ViT-g` inference and `6×6` pooling bottleneck articulated door contact.
3. **Pure offline `LeWM` (`CEM-L2`) & `TD-MPC2` (`SimNorm` MPPI) need action-grounded subspaces or online replay**: Even though `LeWM` retains `80.5%` ID 3D `R²` on `PandaDoor-3D`, pure pixel-distance `CEM-L2` and offline-only pooled `SimNorm` MPPI fail to close the 7-DoF loop at `2.6k` frames (`0.0%`).
4. **Clear Next Frontier (`Stage-1 Pretrained ViT + Stage-2 HA-CALI LoRA + Fast INTACT-Zero Head`)**: Combining `DINOv2 / V-JEPA 2` open-world grounding, `HA-CALI` millimeter contact precision, and `INTACT-Zero`'s `1.3 ms` amortized action prior is the highest-leverage architecture emerging from `v1.8`.

---

## 5. Reproduce & Submit a Community Robo Solver

```bash
# 1. Inspect the LatentBench-Robo leaderboard via CLI
python3 -m latentbench.cli --leaderboard --track robo

# 2. Reproduce the 3-seed 4x H200 Robo P0 suite
python3 scripts/repro/run_v18_robo_p0_community_suite.py \
  --mode coordinator \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" \
  --out benchmarks/v18_robo_p0_community_suite.json

# 3. Re-render Figure 6
python3 scripts/figures/render_v18_robo_p0_chart.py
```

Register a new robotics solver without implementing CUA/Gaming adapters:

```python
from latentbench import register_domain_solver

register_domain_solver("my_robo_jepa", domain="robo", builder=build_my_solver)
```

### Open `LatentBench-Robo` P1 Community TODOs
- [ ] **`SOLVER-ROBO-P1-1`**: `VLA-JEPA` (`ginwind/VLA-JEPA`) & `WorldVLA` (`Alibaba-DAMO-Academy/WorldVLA`)
- [ ] **`SOLVER-ROBO-P1-2`**: `LeRobot (ACT / Diffusion Policy)` (`huggingface/lerobot`) & `OpenPI (π0 / π0-FAST)` (`Physical-Intelligence/openpi`)
- [ ] **`SOLVER-ROBO-P1-3`**: `DreamZero` (`dreamzero0/dreamzero`) & `NWM` (`facebookresearch/nwm`)
