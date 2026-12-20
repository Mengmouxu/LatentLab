<div align="center">
  <img src="assets/logo_latentbench.png" alt="LatentBench" width="470" />

  <p><b>3-Tier Stratified (Toy Isolated / Sim-Simple / Sim-Hard) × 4-Pillar × 5-Metric Open Benchmark for JEPA World Models</b></p>

  <p>
    <a href="examples/04_latentbench_leaderboard.py"><b>3-Tier Leaderboard &amp; Plug-In API</b></a> ·
    <a href="demo/index.html"><b>Interactive Board &amp; Sandbox</b></a> ·
    <a href="docs/ROADMAP.md"><b>12 Hard-Track Community Calls</b></a> ·
    <a href="docs/RESULTS.md"><b>v1.4 Results Guide</b></a> ·
    <a href="README_ZH.md"><b>中文首页</b></a>
  </p>
</div>

<p align="center">
  <img src="assets/latentbench_8x8_showcase.gif" alt="LatentBench v1.4 8x8 3D MuJoCo, Chromium & 3D Dungeon Rollouts" width="100%" />
</p>

---

## Why `LatentBench v1.4`? (Strict 3-Tier Separation: No More Toy Inflation)

Most world-model benchmarks conflate **2D geometric toys** with real physical manipulation or browser control. `LatentBench v1.4` enforces an explicit **3-Tier Realism & Difficulty Ladder** across **`CUA` · `Robo` · `Gaming` · `Grounding`**, and **completely excludes `Tier 1 (Toy)` from the primary capability score** (`Primary Acc = 45% × Sim-Simple + 55% × Sim-Hard`):

<p align="center">
  <img src="assets/fig_4_3tier_progression.png" alt="LatentBench v1.4 3-Tier Realism & Difficulty Ladder" width="92%" />
</p>

| Realism Tier | Role & Weight | Engines & Tasks Across `Robo` / `CUA` / `Gaming` / `Grounding` |
| :--- | :---: | :--- |
| **`Tier 1 · Toy`** *(Isolated)* | **`<5s` Unit Diagnostics**<br>*(0% Primary Weight)* | `2D Push-T`, `TwoRoomWall`, `2D Latch`, `2D Canvas GUI`, `7×7 1-Box Sokoban`, `2048` — isolated strictly for debugging fake-`eRank` collapse & distractor variance hijacking. |
| **`Tier 2 · Sim-Simple`** *(Shipped)* | **Standard Simulation**<br>*(45% Primary Weight)* | **3D MuJoCo `7-DoF Franka Panda`** (`PandaLift-3D`, `PandaWipe-3D`) · **Live Headless Chromium DOM** (`ChromiumDeploy-Sim`, `ChromiumFilter-Sim`) · **3D Pillared Arena & `8×8` 2-Box Sokoban** · **3D EEF+Cube `SE(3)` `R²` & 3-Pair ARC**. |
| **`Tier 3 · Sim-Hard`** *(Core Shipped + Open Call)* | **Multi-Stage Contact / Dark-Pattern Web / POMDP**<br>*(55% Primary Weight)* | **Shipped Core Subset**: `PandaDoor-3D` (spring latch rotation `≥1.05 rad` + door swing `>0.30 rad`), `PandaStack-3D` (2-block stack + wrist-cam PiP + lighting OOD), `PandaPickPlace-3D` (multi-bin sorting over partition), `ChromiumIncidentConsole-Hard` (phishing modal → full-DOM tab jump → `[Purge DB]` trap avoidance + Dark-Mode OOD), `DungeonKeyLava3D-Hard` (hidden key → moving patrol sentinel & lava → locked iron gate POMDP), `3-Box 9×9` Sokoban, `Depth-5` OOD-palette ARC + `384px LIBERO/ViZDoom/Mind2Web`.<br>**Open Community Call**: **12 Hard Expansion Suites** (`Bimanual RoboTwin 2.0`, `RoboCasa-GR1`, `OSWorld`, `Crafter` 1k-step tech tree, `IntPhys-2`, etc. in [`docs/ROADMAP.md`](docs/ROADMAP.md)). |

---

## Official 3-Tier × 4-Pillar × 5-Metric Leaderboard (3 Seeds: `42, 123, 2026`)

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="LatentBench v1.4 Anti-Toy Overall Score & 3-Tier Realism Dropoff" width="100%" />
</p>

| Category / Baseline (Primary `Acc` = `Sim-Simple + Sim-Hard` Only) | `Toy` *(Diag)* | `Sim-Simple` | `Sim-Hard` | `CUA` | `Robo` | `Game` | `Grnd` | `Acc` | `Spd` | `Eff` | `Rob` | **`OVERALL` (±SD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PassLine 1 · `Pixel RL`** *(PPO / SAC / Offline IQL)* | `24.3` | `10.5` | `5.3` | `0.0` | `2.4` | `16.9` | `11.3` | `7.6` | `85.5` | `4.2` | `25.2` | **`26.9`** *(±1.7)* |
| **PassLine 2 · `Classical CV + MPC`** *(Visual Servo / A\*)* | `41.5` | `14.3` | `15.0` | `0.0` | `2.1` | `36.0` | `20.6` | `14.7` | `83.9` | `36.0` | `45.9` | **`40.6`** *(±1.2)* |
| **PassLine 3 · `Qwen3.5-2B`** *(2.21B VLM + LoRA)* | `25.1` | `28.2` | `18.0` | **`37.0`** | `4.0` | `13.0` | `36.4` | `22.6` | `34.6` | `64.6` | `62.4` | **`43.4`** *(±2.1)* |
| **PassLine 4 · `1.03B DiT Diffusion`** *(Flow Policy / MPC)* | `46.6` | `41.2` | `17.8` | `20.8` | `22.4` | `27.5` | `42.7` | `28.4` | `47.0` | `74.7` | `61.1` | **`49.6`** *(±9.0, **Pass Gate**)* |
| **Track 1 · Base Search**: Untuned (`50.7`) → **Tuned Base (`8e-4 + SIGReg`)** | `62.1` | `46.7` | **`30.5`** | `9.3` | **`30.7`** | **`70.6`** | `40.5` | `37.8` | `80.2` | **`100.0`** | `86.7` | **`50.7 → 70.9`** *(±5.4)* |
| **Track 2 · 3-Stage Pipeline**: `Pretrain` (`39.2`) → `+SFT` (`70.9`) → **No-KL vs `+KL RL`** | `59.1` | `38.2` | `26.3` | `15.2` | `16.6` | `50.6` | `44.3` | `31.7` | `80.2` | `90.6` | **`88.2`** | **`48.9 (Fail) → 67.3`** *(±5.1)* |
| **Track 3 · Parallel Infra**: Python (`61.7`) → **`512×` Compiled Fleet JEPA** | `58.6` | **`51.5`** | `27.3` | `12.4` | `29.3` | `66.7` | **`44.3`** | **`38.2`** | **`99.0`** | **`100.0`** | `87.6` | **`75.1`** *(±4.2, **401× vs DiT**)* |
| **Track 4 · Trick Variance**: No-EMA (`38.5`) → No-Trick (`64.4`) → **Full Modular** | `58.1` | **`51.5`** | `27.3` | `12.4` | `29.3` | `66.7` | **`44.3`** | **`38.2`** | **`99.0`** | **`100.0`** | `86.7` | **`74.8`** *(±4.2)* |

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="3-Stage JEPA Pipeline & 512-World Parallel Speed" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Sim+Hard Trick Stack & Unsaturated Tier-3 Sim-Hard Frontier" width="100%" />
</p>

### 4 Preliminary Findings Across `Toy → Sim-Simple → Sim-Hard` (See [`docs/RESULTS.md`](docs/RESULTS.md))
1. **Separating Toy Exposes Real 3D & Browser Gaps**: On 3D MuJoCo `PandaLift-3D` (`59.5%` vs Flow-Diffusion `28.6%` / RL `0%`) and `PandaDoor-3D` articulated latch opening (**`78.6%`** vs Diffusion `54.8%`; wrist-cam PiP + `HA-CALI` lifts 3D door opening from `40.5% → 78.6%`, with `94.1%` 3D hinge/latch `R²`), tuned JEPA decisively clears the `49.6` non-JEPA Pass Gate.
2. **LLM-Style `Pretrain → SFT → RL` Holds in 3D Physics — Only With KL Anchoring**: Unlabeled `Pretrain` (`39.2`) and unanchored latent RL (`48.9`, crashing `PandaDoor-3D` from `73.8% → 0.0%`) both fail the Pass Gate; KL-anchored RL (`67.3`, peak `88.2` Robustness) preserves `PandaDoor-3D` (`73.8% ± 6.7%`) and lifts Chromium CUA (`9.3% → 15.2%`), while exposing 3D grasp-dwell scalar reward drift (`TODO-B2: Latent-GRPO/DPO`).
3. **Parallel Planning & Multi-Step Search Shine on 3D POMDPs & Combinatorial Horizons**: `512` concurrent worlds step in **`53.8 ms`** (`401×` faster than `1.03B DiT MPC`), while cracking `DungeonKeyLava3D-Hard` (`55.6%` vs `0%` DiT/RL), `3-Box 9×9 Sokoban` (`98.3%` with `LTT` vs `23.3%` RL), and `Depth-5 OOD ARC` (`72.0%` latent beam vs `30.7%` greedy).
4. **`Tier 3 Sim-Hard` Remains Honestly Unsaturated (`~27%–31%`), Inviting Community PRs**: Under small-sample from-scratch budgets, 3D two-cube stacking (`PandaStack-3D`), multi-bin sorting (`PandaPickPlace-3D`), and 3-stage dark-pattern browser workflows (`ChromiumIncident-Hard`) remain at `2%–10%`, establishing a high-signal benchmark for pretrained `V-JEPA 2 / DINOv2 + SE(3) LoRA` (`TODO-D2`) and the **12 Open Community Hard-Track Tasks**.

---

## 30-Second Quickstart & Claiming a Hard-Track Task

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"   # For 3D MuJoCo & Playwright Chromium sim: pip install -e ".[sim]"

# Inspect all 3 Tiers (Toy / Sim-Simple / Sim-Hard), 12 Open Hard Calls & the 5-Metric Leaderboard
latentbench --tiers --leaderboard
python examples/04_latentbench_leaderboard.py
```

Join the open benchmark effort in **[`docs/ROADMAP.md` (12 Community Hard-Track Calls + 8 Algorithm/Infra TODOs)](docs/ROADMAP.md)**!

## License

Apache-2.0.
