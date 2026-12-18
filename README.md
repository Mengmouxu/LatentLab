<div align="center">

# LatentDive

### *Stop predicting pixels. Dive in latent space.*

**One 321M JEPA Action-Conditioned World Model for Desktops (CUA / Skydive), 3D FPS Gaming, and Robotics — forged on 4 local NVIDIA H200 GPUs.**

[![Release](https://img.shields.io/badge/Release-v0.2.0--beta-orange.svg)](https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/badge/Tests-7%2F7_pytest_passing-brightgreen.svg)](tests/test_latentdive.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-ee4c2c.svg)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-V--JEPA_2_ViT--g-8A2BE2.svg)](https://huggingface.co/facebook/vjepa2-vitg-fpc64-384)
[![Hardware](https://img.shields.io/badge/Forged_On-4x_NVIDIA_H200-76B900.svg)](#reproduce-on-4-gpus)

<br/>

**[Collaborator Sync Doc (Start Here)](docs/COLLABORATOR_SYNC.md) · [Interactive Defect & Param Board](demo/collaborator_board.html) · [Best-Paper Eval](docs/BESTPAPER_EVALUATION.md) · [Minecraft & Games SDK](docs/MINECRAFT_AND_GAMES_SDK.md) · [Release Blog (EN)](blog/LATENTDIVE_BETA_BLOG_EN.md) · [中文长文 (ZH)](blog/LATENTDIVE_BETA_BLOG_ZH.md) · [Interactive Demo](demo/index.html)**

<br/>

> *"JEPA is the fastest algorithm I've ever seen — with the strongest search capability in latent space. It still has rough edges today, but it's 100% worth pushing forward."*

<br/>

<img src="assets/latentdive_beta_hero.gif" alt="LatentDive v0.2.0-beta 6-Domain Live Showcase" width="95%"/>

*All 6 worlds running simultaneously in JEPA latent space — **Left:** Real-World `321M` V-JEPA 2 (`LIBERO Robotics` · `ViZDoom 3D FPS` · `Mind2Web Desktop CUA Skydive`). **Right:** End-to-End Closed-Loop `13.9M` Pixel MicroJEPA (`2048` · `Official ARC-AGI 96.2%` · `Sokoban`) + Controlled 4-Way Showdown vs Flow-Diffusion, VQ-AR GPT & `Qwen3.5-2B`.*

</div>

---

## Start Here — Collaborator Context Sync & Research Docs

> [!IMPORTANT]
> **合作者先看这里（3 分钟对齐全部进度、口径红线、参数搜索与缺陷）：**
> - **主对齐文档：** [`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md) — 全实验总账本、**From-Scratch vs Frozen vs Zero-Shot（0% Full SFT）** 边界、参数搜索矩阵（`S-01`~`S-06`）、缺陷登记簿（`D-01`~`D-12`）与 `v0.4` TODO。
> - **交互式缺陷 & 参数看板：** [`demo/collaborator_board.html`](demo/collaborator_board.html) — 浏览器直接打开，按两大方向筛选、在线新增缺陷/评论/投票、认领参数搜索并记录最优超参，一键导出 Markdown 或提 [GitHub Issue](.github/ISSUE_TEMPLATE/defect_or_gap.md)。
> - **其余核心文档：** [`docs/BESTPAPER_EVALUATION.md`](docs/BESTPAPER_EVALUATION.md)（顶会消融与公平评测）· [`docs/MINECRAFT_AND_GAMES_SDK.md`](docs/MINECRAFT_AND_GAMES_SDK.md)（通用游戏 & MC 接口）· [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

### Two-Pillar Research Agenda (两大核心研究方向)

Every experiment, ablation, and hyperparameter sweep in this repository serves two concrete questions:
1. **方向一 · 探索 JEPA 的定位 (*"Why JEPA?"*):** Quantify JEPA's irreplaceable niche in millisecond parallel latent search (`B=128` in `3.25 ms` / `40.4 ms`), fair Pareto frontiers against Flow-Diffusion, VQ-AR, and `Qwen3.5` (Zero-Shot & upcoming LoRA-SFT `S-06`), and System-2 × System-1.5 VLM+JEPA complementarity (`32.5% → 92.5%` ARC).
2. **方向二 · 分析 JEPA 现有的问题 (*"How to Build Next-Gen JEPA?"*):** Dissect and systematically sweep solutions for collapse phase boundaries (`S-02`), Dense (`2048`) vs. Sparse (`Breakout`/`Snake`) representation duality (`S-01`), stochastic branching drift at `d=4` (`S-03`), long-horizon deadlocks (`S-04`, `H-JEPA` + MCTS), and single-frame 3D POMDP memory (`S-05`).

---

## Why LatentDive?

OpenAI's **Skydive** proved that real-time computer use requires streaming perception and sub-second reflexes — not 3-to-5 second screenshot-to-VLM loops.  
Yet Skydive is macOS-only, cloud-tethered, and powered by a massive proprietary autoregressive model.

**LatentDive** bets on the opposite thesis (**JEPA — Joint-Embedding Predictive Architecture**): predict future world states directly inside **`V-JEPA 2` spatial latent space** (`12×12×1408`), never waste compute generating pixels, and unify **Desktop CUA**, **Gaming**, and **Robotics** under one cross-embodiment dynamics engine.

| System | Paradigm | Desktop CUA | Gaming | Robotics | Local / Private | Control Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Classic VLM CUA** | Screenshot → Autoregressive LLM | Slow (2–5s/step) | ✗ | ✗ | Cloud / Heavy | ~0.3 FPS |
| **OpenAI Skydive** | Cloud Audio-Visual AR Stream | Fast (macOS only) | ✗ | ✗ | Cloud Only | ~10–20 FPS |
| **Pixel World Models** | Diffusion / Video Generation | Blurry UI text | Slow | Slow | Heavy | ~2–10 FPS |
| **LatentDive (Ours)** | **Causal V-JEPA 2 + Action Predictor** | **✓ (Cross-OS)** | **✓** | **✓** | **100% Local** | **2,000+ FPS (Policy) / 5 Hz (K=128 MPPI)** |

---

## Real Held-Out Tri-Domain Benchmark Results

Trained jointly on **5,883 real 6-step trajectories** (`35,298` frames) and evaluated on **1,454 strictly held-out real test trajectories** (zero episode overlap) using frozen `facebook/vjepa2-vitg-fpc64-384` + 321M `LatentDiveWorldModel` on **4× NVIDIA H200**:

| Domain (Real Held-Out Test Set) | 1-Step Gain vs Copy-Last | 3-Step Rollout Gain | 1-Step CosSim | IDM MAE / Acc | Policy MAE / Acc | Reactive Speed | KV-MPPI (`K=128`) | MPPI Gain vs Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Robotics** (`LIBERO` 16 unseen eps) | **+10.9%** | **+13.5%** | `0.9575` | `0.183` (7-DoF) | `0.162` (7-DoF) | **2,085 FPS** | `606.5 ms` | **+17.1%** |
| **Gaming** (`ViZDoom` 6 unseen eps) | **+19.9%** | **+24.1%** | `0.8523` | `0.197` / **50.4%** | `0.211` / **41.5%** | **2,098 FPS** | **`199.2 ms`** | **+2.8%** |
| **CUA Skydive** (`Mind2Web` + `AndroidControl`) | **+11.1%** | **+18.1%** | `0.8090` | `0.151` / **80.3%** | `0.152` / **78.0%** | **2,097 FPS** | `398.3 ms` | **+17.5%** |

<div align="center">
<img src="assets/card_reply4_anticollapse_v2.png" alt="LatentDive Anti-Collapse Suite & 4x H200 Training Curves" width="92%"/>
</div>

---

## Real Closed-Loop Pixel-to-Latent Benchmarks (`MicroJEPA`: 2048 × ARC-AGI × Sokoban)

To prove our Anti-Collapse JEPA architecture works **end-to-end from raw pixels** (no pretrained vision backbone, zero symbolic grid access!) in **real closed-loop environments**, we trained 13.5M-param `MicroJEPA` world models (`VICReg + EMA + QK-Norm + Spatial ConvPool + Counterfactual Margin + Stop-Grad Mind's Eye Probe`) across **2048**, **official `fchollet/ARC-AGI` (`evaluation/` held-out grids)**, and **Sokoban**:

<div align="center">
<img src="assets/card_2048_60s_climax.png" alt="LatentDive 60-Second Uncut 2048 Live Mind's Eye Demo (10,172 Score / 1024 Tile)" width="94%"/>

*Watch the full **[60-second uncut 2048 live Mind's Eye demo (`assets/latentdive_2048_60s_demo.mp4`)](assets/latentdive_2048_60s_demo.mp4)** — Seed `#1020`, `588` uncut moves from `2 → 1024` (`10,172` score, `14.7 ms/move`), dreaming all 4 directions in parallel via Stop-Grad Probe before acting!*
</div>

| Closed-Loop Benchmark (Raw `64×64` RGB Only) | Random Baseline | JEPA 1-Step Policy | **JEPA Multi-Step Latent Planning** | Closed-Loop Speed |
| :--- | :---: | :---: | :---: | :---: |
| **2048** (30 full unseen games) | `1,084.5` avg (`10%` ≥256) | `2,751.5` avg (Peak `10,064` / **`1024` tile!**) | **`3,672.0` avg (`70%` ≥256, `36.7%` ≥512)** | **53–159 FPS** |
| **ARC-AGI** (80 unseen official `evaluation/` grids) | `1.2%` exact (`70.6%` cell) | **`45.0%` exact (`90.8%` cell)** | **`96.2%` Exact Grid Solve (`99.8%` cell acc)** | **19.7 ms / puzzle** |
| **Sokoban** (60 unseen 7×7 levels) | `3.3%` solved | **`48.3%` solved (14.6× Random)** | `45.0%` solved (3-step tree) | **79–226 FPS** |

---

## Unified 4-World × 4-Paradigm Showdown & Clean Verdict

Benchmarking on a single task isn't enough. We ran a strictly controlled **4-World × 4-Paradigm showdown** on 4 local NVIDIA H200s comparing **JEPA (`LatentDive`)**, cleanly trained **Rectified Flow Pixel/Latent Diffusion (`FlowDiff-WM`)**, **KV-Cached VQ-AR GPT (`VQ-AR-WM`)**, and **Qwen's latest ultra-small SOTA VLM (`Qwen3.5-2B`)** across **Official ARC-AGI**, **2048**, **Sokoban**, and **Real-World 384px Desktop CUA (`Mind2Web`)**:

<div align="center">
<img src="assets/card_multitask_master_comparison.png" alt="LatentDive Unified 4-World x 4-Paradigm Master Comparison" width="96%"/>
</div>

| Benchmark (All Measured on Local H200, BF16) | **JEPA (Ours)** | **Flow-Diffusion (16.7M)** | **VQ-AR GPT (15.3M)** | **`Qwen3.5-2B` VLM** | **`Qwen3.5` × `JEPA` Hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ARC-AGI** (80 unseen grids, 12 ops) | **`96.2%` @ `30.7 ms`** (`33 Hz`) | `91.2%` @ `336 ms` (`11×` slower) | `67.5%` @ `996 ms` (`34×` slower) | `2.5%` vis / `32.5%` +Eng (`2–3 Hz`) | **`92.5%` (+Eng, `99.4%` cell!)** |
| **2048 Stochastic** (15 unseen seeds) | **`3,548` (`40% ≥512`) @ `15.1 ms` (`66 FPS`)** | `5,178` d=2 (`31.8 ms`) → drops `4,436` d=3 (`65.9 ms`) | `2,981` d=2 @ `267 ms` (`3.7 FPS`) | `1,090` @ `191 ms` (`5.2 FPS`) | — |
| **Sokoban Deadlock** (40 unseen 7×7 levels) | **`42.5%` @ `3.7–19.7 ms` (`51–268 FPS`)** | `37.5%` @ `36.0 ms` (`28 FPS`) | `0.0%` @ `154 ms` (`6.5 FPS`) | `0.0%` @ `197 ms` (`5.1 FPS`) | — |
| **Real 384px Desktop CUA** (`Mind2Web`) | **`80.3%` IDM / `78.0%` Pol @ `0.48 ms` (`2,097 FPS`)** | `B=128` 384px Diff: `154–964 ms` (`3.8–24×` slower) | ~`111 ms` / step (`9 FPS`) | **`85.0%` event (+Eng) @ `205 ms` (`4.9 FPS`)** | **430× faster Sys-1 + English Sys-2** |

### Clean Takeaway — Where Each Paradigm Actually Wins
1. **JEPA unlocks Millisecond Test-Time Latent Search Scaling (System 1.5):** On ARC-AGI, scaling JEPA's beam width `1 → 24` jumps exact solve from **`45.0% → 96.2%`** with **zero wall-clock latency tax (`~29 ms` flat!)**; on 2048, scaling depth `1 → 3` monotonically boosts `1,798 → 3,548` (`0% → 40% ≥512`) at `15.1 ms`. At `384×384` (`B=128`), 321M JEPA takes **`40.4 ms`** vs `154–964 ms` for 8/50-step diffusion.
2. **Honest rough edge — where Pixel Diffusion still beats JEPA today:** On low-res `64×64` 4-action 2048 at tiny depth `d=2`, explicit pixel reconstruction lets `FlowDiff-WM` score **`5,178` avg** (crisp digits for its supervised CNN value head), before **blurring & degrading** at `d=3` (`5,178 → 4,436`, `65.9 ms`, `4.4×` slower than JEPA!). And `H3-World (33B)` owns 24fps human video playback.
3. **Why JEPA + LLMs are complementary:** `Qwen3.5-2B` shines at English GUI intent (`85.0%` Mind2Web event acc), yet collapses on physics/control (`0%` Sokoban, `2.5%` vis ARC, `1,090` 2048, `5 FPS`). Pairing **`Qwen3.5-2B` (System 2)** with **`MicroJEPA` (System 1)** jumps English+grid ARC from **`32.5% → 53.8%` (0 fallback) → `92.5%` (energy-verified)**!

### Best-Paper Diagnostic Studies & Fair Evaluation ([Full Report + Vector PDFs](docs/BESTPAPER_EVALUATION.md))

We pushed our evaluation to conference-paper rigor with **95% bootstrap CIs**, a **6-variant leave-one-out anti-collapse ablation**, a **200-puzzle multi-horizon crossover (`H=1..5`) + quantitative failure taxonomy**, and a **stochastic background entropy stress test (`σ=0.00→0.60`)**:

<div align="center">
<img src="assets/card_bestpaper_ablations.png" alt="Controlled 6-Variant Anti-Collapse Ablation and Failure Taxonomy" width="96%"/>
<br/><br/>
<img src="assets/card_fair_regime_scorecard.png" alt="Fair 6-Axis Paradigm Scorecard: Strengths and Weaknesses" width="96%"/>
</div>

- **Leave-One-Out Anti-Collapse Proof:** Removing `VICReg+SIGReg` triggers isotropic scale shrinkage (`-20.0` pts Beam-24, `min_std -3.5×`, `CF-Sens -2×`); removing `EMA Target` causes low-rank subspace collapse (`eRank 14.5 → 4.1`, `-10.0` pts, worst 3-step drift `1.62`); removing `Decoupled GT-IDM` exposes steganographic collusion (`Val GT-IDM 90.0% → 37.5%`); removing `Spatial 2D ConvPool` causes spatial blindness (`Val GT-IDM -26.3` pts). Crucially, both severe collapses *lower* raw Step-1 L1 loss `2×–3×`, proving L1 alone actively hides JEPA collapse!
- **Multi-Horizon Crossover (`H=1..5`) & Failure Taxonomy:** JEPA overtakes pixel diffusion at `H=3, 4` (`90.0%/87.5%` vs `85.0%/75.0%` at `5.1×–7.5×` lower latency). Across `160` unseen `H=2..5` puzzles, **`80%` (`20/25`) of JEPA failures are beam-pruning misses** (`true_rollout_L1 ≤ 0.25`) vs only **`20%` (`5/25`) world-model drift** — pointing directly to `H-JEPA` + MCTS.
- **Balanced, Honest Verdict on Stochastic Static (`σ=0..0.60`) & Weaknesses:** Discrete `VQ-AR` implodes (`67.5% → 1.7%`), while continuous `FlowDiff-WM` unexpectedly matches `JEPA` (`83.3%` vs `81.7%` via Bayesian conditional-mean gray denoising) at `11×` higher cost. And standalone JEPA still trails `FlowDiff-WM` on clean `64px` 2048 `d=2` digits (`3,548` vs `5,178`) & pixel PSNR (`22.8` vs `32.9 dB`), and trails `Qwen3.5-2B` on open-world English (`0%` vs `85.0%` Mind2Web) — which is why **`Qwen3.5 (Sys-2) × JEPA (Sys-1.5)`** (`32.5% → 92.5%`) is the real architecture forward!

```bash
# Reproduce all 3 closed-loop pixel benchmarks + 4-way showdown + Best-Paper ablations & stress tests
CUDA_VISIBLE_DEVICES=0 python scripts/run_tiny_benchmarks.py --task 2048 &
CUDA_VISIBLE_DEVICES=1 python scripts/run_tiny_benchmarks.py --task arc &
CUDA_VISIBLE_DEVICES=2 python scripts/run_tiny_benchmarks.py --task sokoban &
wait
python scripts/run_paradigm_showdown.py --mode flow
python scripts/run_paradigm_showdown.py --mode ar
python scripts/run_paradigm_showdown.py --mode jepa
python scripts/bench_batch_scaling.py
python scripts/run_vlm_jepa_hybrid.py --vlm Qwen/Qwen3.5-2B --n-tasks 80
python scripts/run_bestpaper_ablations.py --group A
python scripts/run_bestpaper_ablations.py --group B
python scripts/run_entropy_and_horizon.py --mode entropy
python scripts/run_entropy_and_horizon.py --mode horizon
python scripts/render_bestpaper_figures.py
```

---

## `v0.3` Innovations & Universal Game / Minecraft (`MC`) SDK

Directly motivated by our `v0.2` failure taxonomy (`80%` beam-pruning bottleneck + small-object blindness in detached JEPA), we introduce two algorithmic upgrades and a plug-and-play **Universal Game & Minecraft SDK** ([`docs/MINECRAFT_AND_GAMES_SDK.md`](docs/MINECRAFT_AND_GAMES_SDK.md)):

<div align="center">
<img src="assets/card_v03_innovations.png" alt="LatentDive v0.3 Innovations: LatentAStar-LTT, Regime Duality & Universal Games" width="96%"/>
<br/><br/>
<img src="assets/card_v03_minecraft_games_showcase.png" alt="One JEPA SDK: 3D MiniCraft, Pixel Snake, and Breakout Physics Live RGB + Mind's Eye" width="96%"/>
</div>

1. **`LatentAStar-LTT` (Zero-Retraining Latent Transposition Table):** Vectorized GPU cosine-similarity deduplication collapses cycles & dihedral symmetries (`14.6%` states pruned at `H=5`), jumping **ARC-AGI `H=5` from `62.5% → 75.0%` (`+12.5 pts`)** at `80.5 ms` — beating `FlowDiff-WM` (`62.5% @ 524 ms`) by `+12.5 pts` at **`6.5×` lower latency** and `VQ-AR` (`35.0% @ 1,411 ms`) by `+40.0 pts` at **`17.5×` lower latency**!
2. **Task-Grounded `JEPA-V` vs. Detached JEPA Regime Duality:** Grounding the online encoder `z0` via DreamerV3-style `symlog` value/reward + uncolluded GT-IDM eliminates small-object blindness in sparse-foreground games — **Breakout jumps `23×` (`0.59 → 13.69` score, `8.93` bricks, peak `28/32`, `67 FPS`)**, **Snake jumps `5.6×` (`2.77 → 11.30` apples, peak `18`, `75×` random, `143 FPS`)**, and **3D `MiniCraft3D` climbs `+65%` over random (`1.58 → 2.61` net score, `61 FPS`)**. Conversely, on dense-state `2048`, pure detached JEPA (`3,772`) outperforms `JEPA-V` (`1,846`) — establishing a crisp architectural rule for when to use each mode!
3. **Production Minecraft (`MC`) & Universal Game Interfaces:**
   - [`latentdive/adapters/minecraft.py`](latentdive/adapters/minecraft.py): Lossless `MinecraftActionCodec` mapping 20 Hz **OpenAI VPT / MineRL / MineDojo** actions (`camera dyaw/dpitch` + 16 keys/mouse) directly into `UnifiedActionAdapter (Domain.GAMING)`, plus `MineRLBridge`, `parse_vpt_jsonl`, and zero-mod `LiveMinecraftOSBridge` with instant human yield.
   - [`latentdive/adapters/game_sdk.py`](latentdive/adapters/game_sdk.py): Drop-in `GymnasiumGameBridge` (Atari ALE, Procgen, ViZDoom) + `UniversalJEPAGameAgent` + built-in zero-JVM 3D DDA-raycasted [`MiniCraft3DEnv`](latentdive/envs/minicraft3d.py), [`SnakeWorldEnv`](latentdive/envs/snake.py), and [`BreakoutWorldEnv`](latentdive/envs/breakout.py).

---

## Solving JEPA Collapse: The 4-Pillar Anti-Collapse Suite (`v0.2`)

Training a multi-domain JEPA world model naively fails in two subtle ways:
1. **Steganographic IDM Collusion & AR Explosion**: Feeding predicted latents `ẑ_{t+1}` into an auxiliary Inverse Dynamics head lets the predictor hide action watermarks inside `ẑ_{t+1}`, spiking rollout activations to `NaN` in BF16 (our `v0.1` run blew up at Step 475!).
2. **Static-Background / Mean-Shrinkage Collapse**: Because 90% of desktop/tabletop pixels stay static between frames, plain L1 regression copies `z_t` and shrinks latent variance.

**LatentDive v0.2** eliminates both with four explicit mechanisms (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):

| Stability / Anti-Collapse Pillar | What It Prevents | Measured Impact (`v0.1` → `v0.2`) |
| :--- | :--- | :--- |
| **1. QK-Norm + `tanh`-Bounded AdaLN + Hypersphere Norm** | BF16 attention explosion & AR drift | `NaN @ Step 475` → **Zero NaN over 900 steps** |
| **2. Decoupled Ground-Truth IDM + Spatial Attn Pool** | Steganographic shortcut collusion | Val IDM Loss cut nearly in half (`2.02 → 1.15` CUA, `0.088 → 0.043` Robo) |
| **3. Delta-Vector Cosine + VICReg Std Matching** | Background-copy & variance collapse | Variance gap stabilized at `0.04`, crisp spatial delta heatmaps locked onto cursors/arms |
| **4. Action-Counterfactual Margin Loss** | Action-ignoring world model | Counterfactual loss `0.0033`, strong action divergence (`CF-Sens: 4.2–7.7`) |

---

## Architecture

```text
RGB Stream x_t ──► CUA Cursor Ring ──► Frozen V-JEPA 2 ViT-g (384px, Causal [x_t, x_t]) ──► z_t (12×12×1408)
                                                                                                    │
Unified Action Adapter (ROBO 7-DoF | GAME 9-DoF+18cls | CUA xy+Event+Key) ──────────────────────────┼─► 321M Causal Predictor (QK-Norm + KV-Cache)
                                                                                                    │         ├──► Multi-Step Latent Rollout (MPPI)
                                                                                                    │         ├──► Decoupled GT-IDM Head
                                                                                                    │         └──► 2,000+ FPS Reactive Policy
```

---

## Quick Start

```bash
git clone https://github.com/WayneJin0918/LatentDive.git
cd LatentDive
pip install -e ".[dev,bench]"

# Verify core predictor, KV-Cache equivalence, MPPI & Skydive human-yield safety
pytest -v tests/
```

### Reproduce on 4 GPUs

```bash
# 1. Download real LIBERO + ViZDoom + Mind2Web + AndroidControl & extract causal V-JEPA 2 latents
OMP_NUM_THREADS=4 torchrun --nproc_per_node=4 scripts/prepare_tri_domain_data.py --output-dir ./data_cache

# 2. Train 321M Anti-Collapse LatentDive across 4 GPUs (BF16 + torch.compile)
OMP_NUM_THREADS=4 torchrun --nproc_per_node=4 scripts/train_ddp.py \
  --config configs/h200_4gpu.yaml \
  --train-dir ./data_cache/train \
  --val-dir ./data_cache/val \
  --max-steps 900

# 3. Evaluate on strictly held-out tri-domain test sets
python benchmarks/eval_tri_domain.py \
  --checkpoint ./outputs/latentdive_tri_domain_h200/best.pt \
  --val-dir ./data_cache/val \
  --history-json ./outputs/latentdive_tri_domain_h200/train_history.json

# 4. Render the 'Mind's Eye' Tri-Domain Mission-Control Demo (MP4 + GIF + Hero PNG)
PYTHONPATH=. python scripts/generate_fancy_demo.py \
  --checkpoint ./outputs/latentdive_tri_domain_h200/best.pt \
  --manifest ./data_cache/manifest.json \
  --report-json ./outputs/tri_domain_real_report.json
```

> **Single-GPU / CPU Smoke Test**: Run `python scripts/train_ddp.py --synthetic --max-steps 20 --no-compile` on any single GPU or open [`demo/index.html`](demo/index.html) locally to explore the interactive telemetry showcase.

---

## Repository Layout

```text
LatentDive/
├── latentdive/
│   ├── encoders/vjepa2.py       # Strictly causal V-JEPA 2 ViT-g encoder + CUA cursor ring
│   ├── adapters/actions.py      # Unified ROBO / GAMING / CUA embodiment action codec
│   ├── models/predictor.py      # 321M AdaLN-Zero QK-Norm Predictor + KV-Cache + 4-Pillar Anti-Collapse
│   ├── models/micro_jepa.py     # 13.5M End-to-End Pixel-to-Latent MicroJEPA (VICReg + EMA + Stop-Grad Probe)
│   ├── envs/                    # Closed-loop 2048, Official ARC-AGI, and Sokoban visual environments
│   ├── planner/mppi.py          # GPU-parallel KV-Cached Latent MPPI planner
│   ├── runtime/skydive.py       # Real-time desktop Skydive runtime with instant human-yield
│   ├── visualizer/render.py     # Spatial latent delta heatmap & showcase composer
│   └── data/dataset.py          # Fast .safetensors latent shard loader + synthetic test suite
├── scripts/
│   ├── prepare_tri_domain_data.py
│   ├── train_ddp.py
│   ├── generate_fancy_demo.py   # 'Mind's Eye' diagnostic RGB probe + HD dashboard renderer
│   ├── run_tiny_benchmarks.py   # End-to-end closed-loop 2048 / ARC-AGI / Sokoban runner
│   └── render_tiny_showcase.py  # 3-column closed-loop tiny showcase composer
├── benchmarks/eval_tri_domain.py
├── blog/                        # Bilingual EN/ZH Beta Release Blog + Launch Copy Kit
├── docs/                        # ARCHITECTURE.md & BENCHMARKS.md
├── demo/index.html              # Interactive project page & benchmark explorer
├── assets/                      # Unified 6-domain GIF, 16:9 Trailer MP4, Banner & Curves
└── tests/test_latentdive.py
```

---

## Roadmap

- [x] Strictly causal `V-JEPA 2 ViT-g (384px)` 4× H200 tri-domain pipeline
- [x] 4-Pillar Anti-Collapse Suite (`QK-Norm`, `Decoupled IDM`, `Delta-Cos + VICReg`, `Counterfactual Margin`)
- [x] KV-Cached GPU-parallel Latent MPPI + 2,000+ FPS Reactive Policy
- [x] "Mind's Eye" Diagnostic RGB Probe & Tri-Domain Mission-Control Demo
- [ ] Live macOS / Linux / Windows OS execution backend + click-through Skydive overlay
- [ ] Closed-loop `LIBERO` & `ViZDoom` simulator online rollouts + `OSWorld` full evaluation
- [ ] Text/Voice Goal Encoder (`SigLIP` / `Whisper-Streaming`) for zero-shot language-to-latent-goal Skydive

---

## Citation & License

Released under the [Apache 2.0 License](LICENSE). Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

```bibtex
@software{jin2026latentdive,
  title   = {LatentDive: One JEPA Action-Conditioned World Model for Desktops, Games, and Robots},
  author  = {Jin, Weiyang},
  year    = {2026},
  url     = {https://github.com/WayneJin0918/LatentDive}
}
```
