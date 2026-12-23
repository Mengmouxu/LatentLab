<div align="center">

<img src="assets/logo_latentlab.png" alt="LatentLab" width="360" />

<h3>Why JEPA, What JEPA: an open, reproducible benchmark &amp; toolbox for JEPA</h3>

<p>
  <a href="https://pypi.org/project/latent-lab-native/"><img src="https://img.shields.io/pypi/v/latent-lab-native?style=flat-square&color=1F9D55&logo=pypi&logoColor=white" alt="PyPI" /></a>
  <a href="https://waynejin0918.github.io/LatentLab/?lang=en"><img src="https://img.shields.io/badge/Blog%20%26%20Demo-Live-1A73E8?style=flat-square&logo=googlechrome&logoColor=white" alt="Blog & Demo" /></a>
  <a href="docs/RESULTS.md"><img src="https://img.shields.io/badge/Results-21%20Runs%20×%203%20Seeds-1F9D55?style=flat-square" alt="Results" /></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/Roadmap-Open%20TODOs-C96442?style=flat-square" alt="Roadmap" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-202124?style=flat-square" alt="License" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<p>
  <a href="#news">News</a> ·
  <a href="#latentbench-robo-p0-community-leaderboard">Robo P0</a> ·
  <a href="#key-findings">Key Findings</a> ·
  <a href="#anti-collapse-zoo">Anti-Collapse Zoo</a> ·
  <a href="#scaling-infra--open-todos">Scaling &amp; MoE</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="examples/README.md">Examples</a>
</p>

<br />

<img src="assets/latentlab_10s_hero.gif" alt="LatentLab 10s Hero Demo" width="92%" />

<sub><i>Single 3D POMDP planning rollout → 64×64 parallel Sim-Hard &amp; Sim-Simple worlds (3D MuJoCo Panda, Headless Chromium, Sokoban, ARC-AGI) → LatentLab.</i></sub>

</div>

<br />

## News

<div style="max-height: 210px; overflow-y: auto; border: 1px solid #d0d7de; border-radius: 8px; padding: 12px 16px;">

- **`[2026-12-24 · v1.7b / v1.6b]`** **Community Audit & Fairness Update (per [Issue #1](https://github.com/WayneJin0918/LatentLab/issues/1))**: upgraded [`rl_infra.py`](latentlab/infra/rl_infra.py) to exact closed-form diagonal Gaussian KL + `tanh`-squashed Normal `log_prob` with a 3-seed `KL-Only` vs. `Pessimism-Only` vs. `KL + Pessimism` ablation ([`v17b`](benchmarks/v17b_rl_infra_fixed_kl_and_ablation.json), `429.2k steps/s`, `0.0%` traps, `+29.3%` true return), and added `Readout Grad → Enc` attribution + a 3-seed 2×2 `EMA × HA-CALI × Readout` ablation ([`v16b`](benchmarks/v16b_hacali_readout_grad_attribution_ablation.json)).
- **`[2026-12-23 · v1.8]`** **3 Vertical Sub-Benchmarks (`Robo / CUA / Gaming`) & Dedicated [`latentbench-robo/`](latentbench-robo/README.md) P0 Community Leaderboard!**
  - Added official support & 3-seed `4× H200` evaluations for **Community Open-Source `INTACT-Zero`** (unofficial reproduction adapted from [vanwayplus/open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) + [zju3dv/SADL](https://github.com/zju3dv/SADL) & [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA): fastest **`1.31 ms/step` / `763 Hz`** zero-search controller, `11.9%` `PandaLift-3D`, `80%` unseen paraphrase `5-way R@1` tangent alignment), **`DINO-WM`** (`40.5%` `PandaWipe-3D`, `57.1%` `PandaDoor-3D`, `9.5%` `PandaPickPlace-3D`), **`V-JEPA 2-AC`** (`facebook/vjepa2-vitg-fpc64-384`, highest `17.2%` OOD 3D grounding `R²` & `7.1%` `PandaLift-3D`), **`LeWM`**, and **`TD-MPC2`** ([`latentbench-robo/`](latentbench-robo/README.md) · [`v18_robo_p0_community_suite.json`](benchmarks/v18_robo_p0_community_suite.json)).
  - Split LatentBench into domain tracks (`latentbench --leaderboard --track robo|cua|gaming|all`) with open community P0/P1 TODOs for `CUA` (`GUI-JEPA`, `WebDreamer`, `UI-TARS`) and `Gaming` (`DreamerV3`, `STORM`, `DIAMOND`) in [`docs/ROADMAP.md`](docs/ROADMAP.md).
- **`[2026-12-21 · v1.7]`** Open-sourced runnable PyTorch **Pretrain / Latent-GRPO RL / Sparse MoE-JEPA & `1.1B–3.8B` Scaling Infra** blueprints under [`latentlab/infra/`](latentlab/infra/) (`3.39×` context-only masking, `871.5k` imagined steps/s, `AuxFreeTopKRouter`).
- **`[2026-12-21 · v1.6]`** Released the **15-Method Open-Source Anti-Collapse Zoo** ([`anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py), 24 credited GitHub repos, 3 seeds), isolating distractor variance hijacking (`Ctrl-Var %`) vs. Fake-`eRank`.
- **`[2026-12-21 · v1.5]`** Added **Few-Step Reflow DiT** (`2-Step` speedup `7.9×`, yet `44.4×` slower in MPC) & **`Qwen3.5-2B + JEV Head`** (`43.4 → 63.9`, `9.8×` faster than AR tokens).

<details>
<summary><i>Earlier releases (v0.7 – v1.4)</i></summary>

- **`[2026-12-20 · v1.4]`** Launched 3-Tier Evaluation (`Toy` Training Probe / `Simple` Standard Test / `Hard` Community Frontier) with real 3D MuJoCo 7-DoF Franka Panda, live Headless Chromium DOM, and 3D POMDP dungeons.
- **`[2026-12-20 · v1.2]`** `BatchedFleetJEPAPlanner`: `512` parallel worlds in `53.8 ms` (`401×` faster than `1B DiT` MPC).
- **`[2026-12-19 · v0.7–v1.1]`** Introduced `HA-CALI`, `OpenJevConstraintJudge`, `DualStreamSpatialKeypointJEPA`, `Discrete Jump-Gate`, and sub-3ms `CUDAGraphSpatialCEMPlanner`.

</details>
</div>

<br />

## Overview

**LatentLab** is a clean, reproducible codebase for studying two questions under matched modest budgets (unscaled baselines as a starting point for community scaling), now organized into **3 vertical sub-benchmarks (`LatentBench-Robo`, `LatentBench-CUA`, `LatentBench-Gaming`)** plus a **Generalist All-in-One track** so domain-specialized community world models can plug in cleanly:

- **Why JEPA?** Where does fast multi-step counterfactual rollout in latent space beat `1B DiT` (incl. few-step distillation), `Qwen3.5-2B`, and RL/MPC — and how does it pair with VLMs?
- **What JEPA?** How do we prevent constant collapse and distractor variance hijacking, and what works across `Pretrain → SFT → RL`, search-free `INTACT-Zero`, foundation backbones (`DINO-WM` / `V-JEPA 2-AC`), parallel rollouts, and sparse MoE?

### Three Vertical Sub-Benchmarks & Community Tracks

| Sub-Benchmark | Status | Core `Simple` + `Hard` Tasks | Community Solvers |
| :--- | :---: | :--- | :--- |
| **`LatentBench-Robo`** | **P0 Ready (`v1.8`)** | `PandaLift-3D`, `PandaWipe-3D`, `PandaDoor-3D`, `PandaStack-3D`, `PandaPickPlace-3D` + 3D `SE(3)` `R²` | **P0 Live**: `INTACT-Zero (Community)`, `DINO-WM`, `V-JEPA 2-AC`, `LeWM`, `TD-MPC2` · **P1 Open TODO**: `VLA-JEPA`, `WorldVLA`, `LeRobot/OpenPI`, `DreamZero` |
| **`LatentBench-CUA`** | **P0 Open TODO** | `ChromiumDeploy-Sim`, `ChromiumFilter-Sim`, `ChromiumIncidentConsole-Hard` + NL Safety Shield | **P0 Open TODO**: `GUI-JEPA`, `WebDreamer`, `UI-TARS / OS-Atlas` · **P1**: `WMA-Agents`, `MobileDreamer` |
| **`LatentBench-Gaming`** | **P0 Open TODO** | `VoxelArena3D-Sim`, `Sokoban-2Box`, `DungeonKeyLava3D-Hard`, `Sokoban-3Box` + `ARC-Depth5` | **P0 Open TODO**: `DreamerV3`, `STORM`, `DIAMOND` · **P1**: `IRIS`, `iVideoGPT`, `JEPA-Anything` |

Run any track via CLI: `latentbench --leaderboard --track robo | cua | gaming | all` (or plug in a domain solver with `register_domain_solver`).

---

## `LatentBench-Robo` P0 Community Leaderboard

> Dedicated sub-benchmark folder & full analysis: **[`latentbench-robo/README.md`](latentbench-robo/README.md)** ([中文版](latentbench-robo/README_ZH.md))

<p align="center">
  <img src="assets/fig_6_latentbench_robo_p0.png" alt="LatentBench-Robo P0 Community World Models & INTACT-Zero" width="96%" />
</p>

Under locked `2.6k` offline 3D MuJoCo transitions × `3` seeds (`42, 123, 2026`) across all 5 real 7-DoF Franka Panda tasks ([`v18_robo_p0_community_suite.json`](benchmarks/v18_robo_p0_community_suite.json), [`intact_zero.py`](latentlab/models/intact_zero.py), [`robo_community.py`](latentlab/models/robo_community.py)):

- **Community Open-Source `INTACT-Zero`** *(unofficial community reproduction from [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) + [`zju3dv/SADL`](https://github.com/zju3dv/SADL) & [`INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA))*: fastest controller on the entire leaderboard at **`1.31 ms/step` (`763 Hz`, `Speed = 89.5`)** with zero CEM search, hitting **`11.9% ± 12.1%`** on `PandaLift-3D` (`28.6%` peak seed) and **`Overall = 30.4`** (above Offline Pixel IQL `29.3`), plus **`val_cos = 0.751 / val_cka = 0.860 / 80% 5-way R@1`** on our zero-template `CLIP` tangent alignment probe — while honestly confirming its memoryless single-frame limitation on multi-stage `PandaDoor/Stack/PickPlace (0.0%)`.
- **`DINO-WM` (Frozen `DINOv2-S/14`)**: top community P0 model (**`Overall = 36.6`**), setting new highs on **`PandaWipe-3D` (`40.5%`)**, **`PandaStack-3D` (`2.4%`)**, and **`PandaPickPlace-3D` (`9.5%`)** alongside **`PandaDoor-3D` (`57.1%`)**, while staying `0.0%` on millimeter jaw grasp (`PandaLift-3D`).
- **`V-JEPA 2-AC` (Frozen `ViT-g`)**: breaks `DINO-WM`'s grasp wall (`PandaLift-3D 7.1%`, `PandaWipe-3D 4.8%`) and achieves the **highest OOD 3D grounding `R²` (`17.2%`)** among all JEPA/MBRL models, bottlenecked by `127.0 ms/step` `ViT-g` latency and coarse `6×6` spatial tokens.

| Method (`LatentBench-Robo`) | Lift | Wipe | Door *(Hard)* | Stack *(Hard)* | Pick *(Hard)* | Latency | Speed | OOD `R²` | **Overall** | Provenance / Community Repo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LatentLab · Full Modular + OpenJev** | 50.0 | 14.3 | **78.6** | 0.0 | 2.4 | `2.90 ms` | 80.9 | 12.0 | **48.4** | From-Scratch (`EMA+SIGReg+HA-CALI+OpenJev`) |
| LatentLab · HA-CALI H-JEPA (SFT) | **59.5** | 16.7 | 73.8 | 0.0 | 0.0 | `14.5 ms` | 63.4 | 12.0 | 45.1 | From-Scratch (`EMA+SIGReg+HA-CALI+CEM`) |
| PassLine · Flow-Diffusion (DiT) | 28.6 | 26.2 | 54.8 | 0.0 | 0.0 | `66.2 ms` | 47.0 | **46.0** | 40.0 | From-Scratch Flow Action-Chunking |
| **DINO-WM (Frozen `DINOv2-S/14`)** | 0.0 | **40.5** | 57.1 | **2.4** | **9.5** | `42.5 ms` | 51.8 | 14.5 | **36.6** | Frozen `DINOv2` ([dino_wm](https://github.com/gaoyuezhou/dino_wm)) |
| PassLine · Classical Visual Servo | 0.0 | 9.5 | 0.0 | 0.0 | 0.0 | `2.20 ms` | 83.9 | 18.0 | 30.8 | Zero-Training RGB Servo |
| **INTACT-Zero (Community · Direct)** | 11.9 | 0.0 | 0.0 | 0.0 | 0.0 | **`1.31 ms`** | **89.5** | 5.7 | **30.4** | Community Unofficial Repro ([open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| PassLine · Pixel RL (Offline IQL) | 0.0 | 4.8 | 7.1 | 0.0 | 0.0 | `1.90 ms` | 85.5 | 24.0 | 29.3 | From-Scratch Offline Pixel IQL |
| INTACT-Zero (+Local CEM & OpenJev) | 0.0 | 2.4 | 0.0 | 0.0 | 0.0 | `4.17 ms` | 77.0 | 5.7 | 25.5 | Community INTACT-Zero + Local CEM |
| TD-MPC2 (`SimNorm` + Q/Pi MPPI) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `9.09 ms` | 68.5 | 4.4 | 23.4 | From-Scratch Offline ([tdmpc2](https://github.com/nicklashansen/tdmpc2)) |
| LeWorldModel (`LeWM · SIGReg`) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `27.0 ms` | 56.7 | 6.3 | 21.3 | From-Scratch No-EMA ([le-wm](https://github.com/lucas-maes/le-wm)) |
| **V-JEPA 2-AC (Frozen `ViT-g`)** | 7.1 | 4.8 | 0.0 | 0.0 | 0.0 | `127.0 ms` | 39.9 | **17.2** | 21.2 | Frozen `V-JEPA 2` ([vjepa2](https://github.com/facebookresearch/vjepa2) · [jepa-wms](https://github.com/facebookresearch/jepa-wms)) |

<br />

### Three-Tier Evaluation Design

| Tier | Role | What It Tests |
| :--- | :--- | :--- |
| **Toy** | `Training Probe` | Online `<5s` health monitor ([`run_toy_training_probe`](latentbench/scoreboard.py), excluded from test scores) catching constant collapse, Fake-`eRank`, and variance hijacking. |
| **Simple** | `Standard Test` | Single-stage closed-loop sims (3D Panda lift/wipe, headless Chromium DOM, 3D arena, few-shot rules) against cross-paradigm pass lines. |
| **Hard** | `Open Frontier` | Multi-stage 3D latches/stacking, 3-stage browser flows, 3D POMDP dungeons, and Depth-5 OOD search — open for community scaling. |

---

## Key Findings

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="Why JEPA: Cross-Paradigm Baselines, Few-Step DiT, and Qwen + JEV" width="96%" />
</p>

1. **Fast Multi-Step Planning vs. Few-Step DiT** — `2-Step Reflow` speeds up reactive diffusion `7.9×` (`49.6 → 51.5`), but multi-step MPC still invokes the `1B` backbone at every imagined step (`2.39 s / 512 worlds` even at `1-Step`). Compiled latent JEPA rolls out `512` worlds in **`53.8 ms`** (`44×–441×` faster), leading on deadlocks, 3D POMDPs, and articulated latches.
2. **System 2 VLM × System 1.5 JEPA (`Qwen3.5-2B + JEV`)** — Pairing `Qwen3.5-2B` semantics with a target-decoupled **`JEV` latent planning head** runs **`9.8×` faster** than AR action tokens (`446 ms` vs `4.35 s`) and raises Overall from `43.4` (`53.2` MLP) to **`63.9`** (**`30.6%` on `Sim-Hard`**).
3. **Imagined RL Needs Prior Anchoring** — Pure passive pretraining (`39.2`) lacks action causality; unanchored imagined RL (`48.9`) exploits world-model error within 3 steps. SFT-prior KL anchoring restores stability (`67.3`, `88.2` robustness).

| Method | Simple | Hard | Speed | Robust | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-2B | 28.2 | 18.0 | 34.6 | 62.4 | 43.4 |
| 1.03B DiT (2-Step Reflow) | 37.5 | 13.5 | 69.3 | 65.3 | 51.5 |
| **Qwen3.5-2B (+JEV Head)** | 46.5 | **30.6** | 56.6 | 77.3 | **63.9** |
| JEPA (SFT) | 46.7 | 30.5 | 80.2 | 86.7 | 70.9 |
| **JEPA (512× Parallel)** | **51.5** | 27.3 | **99.0** | **87.6** | **75.1** |

<details>
<summary><b>View full 13-model leaderboard &amp; additional analysis figures</b></summary>

<br />

| Method | Simple | Hard | Acc | Speed | Eff | Robust | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pixel RL | 10.5 | 5.3 | 7.6 | 85.5 | 4.2 | 25.2 | 26.9 |
| Classical MPC | 14.3 | 15.0 | 14.7 | 83.9 | 36.0 | 45.9 | 40.6 |
| Qwen3.5-2B | 28.2 | 18.0 | 22.6 | 34.6 | 64.6 | 62.4 | 43.4 |
| 1.03B DiT (10-Step) | 41.2 | 17.8 | 28.4 | 47.0 | 74.7 | 61.1 | 49.6 |
| 1.03B DiT (2-Step) | 37.5 | 13.5 | 24.3 | 69.3 | 63.9 | 65.3 | 51.5 |
| Qwen3.5-2B (+MLP) | 32.7 | 18.1 | 24.6 | 61.4 | 70.3 | 72.8 | 53.2 |
| **Qwen3.5-2B (+JEV)** | 46.5 | **30.6** | 37.8 | 56.6 | **100.0** | 77.3 | **63.9** |
| JEPA (Untuned) | 28.5 | 7.2 | 16.8 | 80.2 | 44.2 | 79.8 | 50.7 |
| JEPA (Pretrain) | 14.8 | 9.4 | 11.8 | 73.6 | 33.7 | 54.6 | 39.2 |
| JEPA (SFT) | 46.7 | 30.5 | 37.8 | 80.2 | **100.0** | 86.7 | 70.9 |
| JEPA (RL, No KL) | 22.3 | 8.1 | 14.5 | 80.2 | 41.4 | 77.9 | 48.9 |
| JEPA (RL, +KL) | 38.2 | 26.3 | 31.7 | 80.2 | 90.6 | **88.2** | 67.3 |
| **JEPA (512× Parallel)** | **51.5** | 27.3 | **38.2** | **99.0** | **100.0** | 87.6 | **75.1** |

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="Three-Stage Training Dynamics and Latency" width="96%" />
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Where Multi-Step Latent Search Gains and Stalls" width="96%" />
  <img src="assets/fig_4_3tier_progression.png" alt="3-Tier Progression" width="88%" />
</p>

</details>

---

## Anti-Collapse Zoo

Preventing constant collapse (`Std → 0`) is not enough in control: task-agnostic regularizers often suffer **distractor variance hijacking**, spending `90%+` of latent variance on background noise. Across **15 methods** ([`anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py), 3 seeds), **`SIGReg`** leads EMA-free SSL (`29.2%`), **Frozen `DINO-WM`** leads macro navigation (`59.4%`, `0%` 3D grasp), and **`EMA + SIGReg + HA-CALI`** reaches **`71.0%` controllable variance** and **`45.8%` 3D grasp**.

<p align="center">
  <img src="assets/fig_5_anti_collapse_ablation.png" alt="15-Method Anti-Collapse Ablation and Controllable Variance" width="96%" />
</p>

<details>
<summary><b>View full 15-method ablation table &amp; 24 credited open-source repositories</b></summary>

<br />

| Method | Family | Readout Grad → Enc | Std | eRank | Ctrl-Var | Clean (%) | OOD (%) | 3D Grasp (%) | Official Credits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Unregularized | Control | Detached | 0.0002 | 48.8 *(Fake)* | 0.0% | 3.1 ± 2.6 | 4.2 | 0.0 | — |
| SimSiam | Asymmetric / EMA | Detached | 0.7945 | 3.7 | 48.7% | 30.2 ± 17.0 | 15.6 | 0.0 | [simsiam](https://github.com/facebookresearch/simsiam) |
| EMA + Target LN | Asymmetric / EMA | Detached | 0.1333 | 24.8 | 54.5% | 17.7 ± 2.9 | 14.6 | 0.0 | [ijepa](https://github.com/facebookresearch/ijepa) · [vjepa2](https://github.com/facebookresearch/vjepa2) · [spr](https://github.com/mila-iqia/spr) |
| DINO Centering | Asymmetric / EMA | Detached | 0.2036 | 22.5 | 50.8% | 25.0 ± 9.2 | 14.6 | 0.0 | [dino](https://github.com/facebookresearch/dino) · [dinov2](https://github.com/facebookresearch/dinov2) |
| Barlow Twins | Cov / Whitening | Detached | 0.0392 | **147.8** | 32.7% | 12.5 ± 2.6 | 14.6 | 8.3 | [barlowtwins](https://github.com/facebookresearch/barlowtwins) |
| VICReg | Cov / Whitening | Detached | 0.9278 | 59.1 | 9.3% | 20.8 ± 2.9 | 17.7 | 8.3 | [vicreg](https://github.com/facebookresearch/vicreg) · [eb_jepa](https://github.com/facebookresearch/eb_jepa) · [vicregl](https://github.com/facebookresearch/vicregl) |
| W-MSE | Cov / Whitening | Detached | 0.2757 | 5.3 | 14.3% | 5.2 ± 3.9 | 4.2 | 4.2 | [self-supervised](https://github.com/htdt/self-supervised) · [solo-learn](https://github.com/vturrisi/solo-learn) |
| MMCR | Cov / Whitening | Detached | 0.1958 | 28.7 | 10.6% | 3.1 ± 4.4 | 4.2 | 0.0 | [mmcr](https://github.com/ThomasYerxa/mmcr) |
| Align &amp; Uniform | Dist / Simplex | Detached | 0.2367 | 80.1 | 2.8% | 6.2 ± 8.8 | 11.5 | 0.0 | [align_uniform](https://github.com/ssnl/align_uniform) |
| SimNorm | Dist / Simplex | Task-Grounded | 0.1764 | 32.1 | 52.0% | 18.8 ± 11.7 | 10.4 | 4.2 | [tdmpc2](https://github.com/nicklashansen/tdmpc2) · [simplicial-embeddings](https://github.com/lavoiems/simplicial-embeddings) |
| **SIGReg** | Dist / Simplex | Detached | 0.9134 | 19.5 | 16.8% | 29.2 ± 6.4 | 19.8 | 4.2 | [lejepa](https://github.com/galilai-group/lejepa) · [le-wm](https://github.com/lucas-maes/le-wm) |
| SADL | Dist / Simplex | Detached | 0.6133 | 35.3 | 19.8% | 20.8 ± 6.4 | 5.2 | 4.2 | [SADL](https://github.com/zju3dv/SADL) |
| DISReg + C-SWM | Control-Grounded | Detached | 0.7456 | 30.8 | 21.8% | 21.9 ± 0.0 | 9.4 | 0.0 | [motion-jepa](https://github.com/mkarmann/motion-jepa) · [c-swm](https://github.com/tkipf/c-swm) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) |
| **DINO-WM (Frozen)** | Control-Grounded | Frozen Enc | 0.4130 | 18.9 | 23.1% | **59.4 ± 8.8** | **36.5** | 0.0 | [dino_wm](https://github.com/gaoyuezhou/dino_wm) · [dinov2](https://github.com/facebookresearch/dinov2) |
| **EMA + SIGReg + HA-CALI** | Control-Grounded | Task-Grounded | **0.9495** | 10.2 | **71.0%** | **52.1 ± 1.5** | **32.3** | **45.8** | [vjepa2](https://github.com/facebookresearch/vjepa2) · [le-wm](https://github.com/lucas-maes/le-wm) · [dreamerv3](https://github.com/danijar/dreamerv3) |

**Factorized 2×2 Attribution Ablation (`EMA` × `HA-CALI` × `Readout Grad → Enc`, 3 seeds, [`v16b_hacali_readout_grad_attribution_ablation.json`](benchmarks/v16b_hacali_readout_grad_attribution_ablation.json)):**

| Arm | EMA | HA-CALI | Readout Grad → Enc | Ctrl-Var | Clean (%) | OOD (%) | 3D Grasp (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SIGReg` (No EMA) | ✗ | ✗ | Detached | 27.8% | 20.8 ± 5.3 | 10.4 | 12.5 |
| `SIGReg` (No EMA) | ✗ | ✗ | Task-Grounded | 39.2% | 30.2 ± 21.7 | **29.2** | 0.0 |
| `EMA + SIGReg` | ✓ | ✗ | Detached | 67.6% | 31.3 ± 5.1 | 25.0 | 0.0 |
| `EMA + SIGReg` | ✓ | ✗ | Task-Grounded | **72.5%** | 40.6 ± 2.6 | 25.0 | **33.3** |
| `EMA + SIGReg + HA-CALI` | ✓ | ✓ | Detached | 70.3% | 34.4 ± 9.2 | 24.0 | 4.2 |
| **`EMA + SIGReg + HA-CALI`** | ✓ | ✓ | **Task-Grounded** | 66.0% | **44.8 ± 7.8** | 27.1 | 29.2 |

> Attribution takeaway (per Issue #1): `EMA` (`+10.5 pts` Clean, `+39.8 pts` Ctrl-Var), non-detached `Task-Grounded` readout gradients (`+9.3 to +10.4 pts` Clean, unlocking `3D Grasp`), and `HA-CALI` (`+3.1 to +4.2 pts` Clean under matched readout mode) are each cleanly additive.

</details>

---

## Scaling Infra &amp; Open TODOs

Runnable PyTorch reference modules under [`latentlab/infra/`](latentlab/infra/) for community scaling:

| Track | Module | Highlight &amp; Open TODO |
| :--- | :--- | :--- |
| **Pretrain Infra** | [`pretrain_infra.py`](latentlab/infra/pretrain_infra.py) | Context-only block masking (`3.39×` ViT speedup), async EMA stream, cross-rank isotropy, and `FSQ` unlabeled-video bridge. **`TODO-PRE-1..2`**: `FlexAttention` packing &amp; web-video streaming. |
| **Latent RL Infra** | [`rl_infra.py`](latentlab/infra/rl_infra.py) | `429.2k` imagined steps/s (`2,048` GPU worlds, `tanh`-squashed Normal + exact diagonal Gaussian KL): `KL-only` still hacks traps (`99.9%`), `Pessimism-only` cuts traps to `0.5%` (`KL=69.3`), and **`KL + Pessimism`** hits **`0.0%` traps** (`KL=6.2`, `+29.3%` true return over SFT, [`v17b`](benchmarks/v17b_rl_infra_fixed_kl_and_ablation.json)). **`TODO-RL-1..2`**: async Dyna calibration loop. |
| **Sparse MoE-JEPA** | [`moe_jepa.py`](latentlab/infra/moe_jepa.py) | Shared inertial expert + aux-loss-free Top-K routing (`AuxFreeTopKRouter`, `JS/KL=0.167` regime specialization). **`TODO-MOE-1`**: `Grouped-GEMM` &amp; `EP`. |
| **1.1B–3.8B Scale** | [`scale_todo.py`](latentlab/infra/scale_todo.py) | FSDP2 / EP blueprints for `Action-JEPA-1.1B-Dense` and `MoE-Action-JEPA-3.8B-A1.1B`. **`TODO-SCALE-1`**: multi-node `Pretrain → HA-CALI LoRA → Latent-GRPO`. |

---

## Quickstart

```bash
# Install from PyPI (provides `latentlab`, `latentbench`, and the `latentbench` CLI)
pip install latent-lab-native                  # Add `latent-lab-native[sim]` for 3D MuJoCo & Headless Chromium

# Or install from source for examples & development
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

latentbench --tiers --leaderboard              # Inspect 3-tier benchmark, 3 sub-benchmarks & plugin API
latentbench --leaderboard --track robo         # Inspect LatentBench-Robo P0 Community Leaderboard (incl. INTACT-Zero)
python examples/00_fleet512_parallel_anchor.py --quick
python examples/06_anti_collapse_zoo_playground.py
python examples/07_jepa_pretrain_rl_moe_infra_todo.py --dry-run
```

## Project Layout

```text
LatentLab/
├── index.html                  # Interactive research blog & 10s hero demo
├── latentbench-robo/           # Dedicated LatentBench-Robo P0 sub-benchmark docs & INTACT-Zero report
├── latentlab/                  # Core JEPA models, anti-collapse zoo, envs & scaling infra
├── latentbench/                # 3-tier benchmark CLI, scoreboard & plug-in API
├── examples/                   # 8 single-file runnable demos (00..07)
├── benchmarks/                 # Raw JSON experiment logs (3 seeds)
└── docs/                       # Full results (RESULTS.md) & open roadmap (ROADMAP.md)
```

## License

Released under the [Apache-2.0](LICENSE) License.
