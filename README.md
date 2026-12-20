<div align="center">
  <img src="assets/logo_latentbench.png" alt="LatentBench" width="470" />

  <p><b>Full-Pipeline, 4-Pillar × 5-Metric Open Benchmark &amp; Community Testbed for JEPA World Models</b></p>

  <p>
    <a href="examples/04_latentbench_leaderboard.py"><b>Leaderboard &amp; Plug-In API</b></a> ·
    <a href="demo/index.html"><b>Interactive Board &amp; Blog</b></a> ·
    <a href="docs/ROADMAP.md"><b>12 Open Community TODOs</b></a> ·
    <a href="docs/RESULTS.md"><b>4-Track Results Guide</b></a> ·
    <a href="README_ZH.md"><b>中文首页</b></a>
  </p>
</div>

<p align="center">
  <img src="assets/latentbench_8x8_showcase.gif" alt="LatentBench 8x8 Multi-Domain Parallel JEPA Rollouts" width="100%" />
</p>

---

## Why `LatentBench`?

Most world-model evaluations either test **20-episode single-seed toys** or report 1-step latent L1 / `eRank` (easily gamed by fake-`eRank` collapse). `LatentBench` provides an **anti-toy, large-sample (`1,440` closed-loop episodes/baseline across 3 seeds + `384px` real-dataset foundation anchors on `LIBERO`, `ViZDoom` & `Mind2Web+AndroidControl`)** benchmark across the full JEPA lifecycle:

- **4 Pillars**: **`CUA`** (popup/scroll desktop & web agents) · **`Robo`** (2-stage locks, camouflaged `SE(2)` pushing & multi-particle sweep) · **`Gaming`** (Sokoban deadlocks, stochastic 2048 & 3D POMDP) · **`Grounding`** (3-pair few-shot ARC, `K=6` distractor state `R²`, `SE(2)` pose `R²` & language-to-safety grounding).
- **5 Unified Metrics (`0–100`)**: **`Acc`** (`35%`) · **`Speed`** (`20%`) · **`Efficiency`** (`20%`) · **`Robust`** (`25%`) · **`Overall`** (`0–100`).
- **4 Official Non-JEPA Pass Lines**: **`Qwen3.5-2B` (2.21B VLM)**, **`1.03B DiT Diffusion`**, **`Classical CV + MPC`**, and **`Pixel RL`** establish an objective reference gate (**`59.9 / 100`**).

---

## Official Leaderboard & 4 Preliminary Baseline Conclusions

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="LatentBench Overall Score & 5-Metric Profile" width="100%" />
</p>

| Category / Baseline (Locked 18k Data/Domain, 3 Seeds × 1,440 Eps) | `CUA` | `Robo` | `Game` | `Grnd` | `Acc` | `Spd` | `Eff` | `Rob` | **`OVERALL` (±SD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PassLine 1 · `Pixel RL`** *(PPO-100k / DrQ-SAC / IQL)* | `26.2` | `24.5` | `38.4` | `8.0` | `24.3` | `85.5` | `11.6` | `25.2` | **`34.2`** *(±6.8)* |
| **PassLine 2 · `Qwen3.5-2B`** *(2.21B VLM + LoRA)* | `42.5` | `5.0` | `14.0` | `38.8` | `25.1` | `34.6` | `71.7` | `62.4` | **`45.6`** *(±1.8)* |
| **PassLine 3 · `1.03B DiT Diffusion`** *(Policy / MPC)* | `28.6` | `48.2` | `64.0` | `45.6` | `46.6` | `47.0` | `92.0` | `61.1` | **`59.4`** *(±3.4)* |
| **PassLine 4 · `Classical CV + MPC`** *(PD / MPPI / A\*)* | `35.0` | `68.5` | `44.0` | `18.7` | `41.5` | `83.9` | `85.6` | `45.9` | **`59.9`** *(±0.9, **Pass Gate**)* |
| **Track 1 · Base Search**: Untuned (`3e-4`) → **Tuned Base (`8e-4 + SIGReg + EMA`)** | `100.0` | `64.6` | `21.2` | `62.8` | `62.1` | `80.2` | `100.0` | `86.7` | **`70.6 → 79.5`** *(±5.5)* |
| **Track 2 · 3-Stage Pipeline**: `Pretrain` (`46.7`) → `+SFT` (`79.5`) → **No-KL vs `+KL RL`** | `100.0` | `49.6` | `22.1` | `64.9` | `59.1` | `80.2` | `100.0` | **`88.2`** | **`62.1 (±14.3) → 78.8 (±7.9)`** |
| **Track 3 · Parallel Infra**: Python (`67.7`) → **`512×` Compiled Fleet + LLM Shield** | **`100.0`** | `43.5` | **`26.2`** | **`64.9`** | `58.6` | **`99.0`** | **`100.0`** | `87.6` | **`82.2`** *(±8.8, **401× vs DiT**)* |
| **Track 4 · Trick Variance**: No-EMA (`30.8`) → No-Trick (`72.9 ±11.3`) → **Full Modular** | **`100.0`** | `43.5` | **`26.2`** | `62.7` | `58.1` | **`99.0`** | **`100.0`** | `86.7` | **`81.8`** *(±9.1)* |

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="3-Stage JEPA Pipeline & 512-World Parallel Speed" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Optional Trick Stack & 3-Seed Variance" width="100%" />
</p>

### What Our 4 Baseline Tracks Prove — and What Remains Open (See [`docs/RESULTS.md`](docs/RESULTS.md))
1. **Base Training Hyperparameters Matter Hugely**: Naive defaults (`lr=3e-4, EMA=0.95`) or 2-term no-EMA recipes (`Overall 30.8`) underfit or collapse; `lr=8e-4, 10% warmup, EMA=0.992, SIGReg(0.10) + CollapseGuard` lifts 4-pillar `Acc` from `46.3% → 62.1%` (`Overall 79.5`).
2. **LLM-Style `Pretrain → SFT → RL` Transfers to JEPA — Only With KL Trust-Anchoring**: Unlabeled `Pretrain` alone (`46.7`) fails the `59.9` Pass Gate; `SFT` jumps to `79.5`; **unanchored latent RL (`β=0`) reward-hacks the world model (`62.1`, variance explodes to `±14.3%`)**, whereas **KL-anchored latent RL (`β=0.35`)** hits peak OOD robustness (`88.2`, `86×` faster than `1.03B DiT`) while revealing contact-sensitive Robo RL drift as a prime open problem (`TODO-B2: Latent-GRPO/DPO`).
3. **Parallel Rollout Infra Unlocks JEPA's True Ceiling**: `BatchedFleetJEPAPlanner` (Triton + BF16 `CUDAGraph`s) steps **512 concurrent worlds in `53.8 ms` on `4× H200`** (**`401×` faster** than `1.03B DiT MPC`, **`81×` faster** than `Qwen3.5-2B`), reaching **`99.0` Speed** and **`82.2` Overall**.
4. **Modular Tricks Cut Variance, While Multi-Step Variance Remains Open**: `Jump-Gate`, `Dual-Stream SE(2)`, `HA-CALI`, and `LTT` lift planner score from `72.9 (±11.3)` to `81.8 (±9.1)`, inviting new community ideas to push multi-step variance below `±3%` (`TODO-D1/D2`).

---

## 30-Second Quickstart & Community Plug-In API

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

# Print the 4-Pillar x 5-Metric leaderboard & register a custom task/solver in ~10 lines
python examples/04_latentbench_leaderboard.py

# 5-second smoke run of the 512-world parallel JEPA solver + imagined RL
python examples/00_fleet512_parallel_anchor.py --quick
```

Explore **[`docs/ROADMAP.md` (12 Open Community TODOs & Contribution Protocol)](docs/ROADMAP.md)** to join across **Track A** (`BrowserGym/OSWorld`, `ManiSkill3`, `Crafter/MineRL`, 200+ NL constraints), **Track B** (`>95%` passive video scaling, `Latent-GRPO/DPO`, online calibration), **Track C** (pure-GPU environments, `5Hz VLM × 345Hz JEPA` async runtime), and **Track D** (multi-hypothesis latent flow & `V-JEPA 2 / DINOv2 + HA-CALI LoRA`).

## License

Apache-2.0.
