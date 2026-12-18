<div align="center">

# LatentDive

### *Stop predicting pixels. Dive in latent space.*

**One 321M JEPA Action-Conditioned World Model for Desktops (CUA / Skydive), 3D FPS Gaming, and Robotics — forged on 4 local NVIDIA H200 GPUs.**

[![Release](https://img.shields.io/badge/Release-v0.2.0--beta-orange.svg)](https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/badge/Tests-5%2F5_pytest_passing-brightgreen.svg)](tests/test_latentdive.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-ee4c2c.svg)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-V--JEPA_2_ViT--g-8A2BE2.svg)](https://huggingface.co/facebook/vjepa2-vitg-fpc64-384)
[![Hardware](https://img.shields.io/badge/Forged_On-4x_NVIDIA_H200-76B900.svg)](#reproduce-on-4-gpus)

<br/>

**[Release Blog (EN)](blog/LATENTDIVE_BETA_BLOG_EN.md) · [中文长文 (ZH)](blog/LATENTDIVE_BETA_BLOG_ZH.md) · [X Thread](blog/TWITTER_THREAD.md) · [Interactive Demo](demo/index.html) · [Architecture](docs/ARCHITECTURE.md)**

<br/>

> *"JEPA is the fastest algorithm I've ever seen — with the strongest search capability in latent space. It still has rough edges today, but it's 100% worth pushing forward."*

<br/>

<img src="assets/latentdive_beta_hero.gif" alt="LatentDive v0.2.0-beta 6-Domain Live Showcase" width="95%"/>

*All 6 worlds running simultaneously in JEPA latent space — **Left:** Real-World `321M` V-JEPA 2 (`LIBERO Robotics` · `ViZDoom 3D FPS` · `Mind2Web Desktop CUA Skydive`). **Right:** End-to-End Closed-Loop `13.9M` Pixel MicroJEPA (`2048` · `Official ARC-AGI 96.2%` · `Sokoban`) + Controlled 4-Way Showdown vs Flow-Diffusion, VQ-AR GPT & `Qwen3.5-2B`.*

</div>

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

## Controlled 4-Way Paradigm Showdown & Why JEPA + LLMs Are Complementary

To chart a genuine future for JEPA (*not* strawmanning baselines!), we ran a strictly controlled **same-data (`22k` transitions), same-budget (`~15M`), same-test-split (`80` unseen official ARC-AGI evaluation grids)** showdown on local H200s against a cleanly trained **Rectified Flow Pixel Diffusion WM (`32.9 dB` PSNR!)**, a **KV-Cached VQ-AR GPT (`99.7%` train tok acc!)**, and **Qwen's latest ultra-small SOTA VLMs (`Qwen3.5-0.8B` & `Qwen3.5-2B`)**:

<div align="center">
<img src="assets/card_reply5_paradigm_pareto.png" alt="Controlled 4-Way Paradigm Showdown & System-2 Qwen3.5 x System-1 JEPA Synergy" width="96%"/>
</div>

| Paradigm (Same 80 Unseen Official ARC-AGI Grids, H200 BF16) | Params | Exact Solve | Puzzle Latency | `B=128` Parallel Rollouts | English Intent? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MicroJEPA` (Ours, `beam=12` / `beam=24`)** | `13.9M` | **`93.8%` / `96.2%`** | **`29.6` / `30.7 ms`** | **`3.25 ms` (`39.4k` rollouts/s!)** | No *(visual goal)* |
| **`FlowDiff-WM` (Rectified Flow, 4-step / 8-step, `beam=12`)** | `16.7M` | `90.0%` / `91.2%` (`32.9 dB`) | `186` / `336 ms` (`6–11×`) | `62.5` / `124.9 ms` (`19–38×`) | No |
| **`VQ-AR-WM` (VQ-Tok + KV-GPT, 64 tok/frame, `beam=12`)** | `15.3M` | `67.5%` | `996 ms` (`34×` slower) | `110.9 ms` (`34×` slower) | No |
| **`Macro LatentDive V-JEPA 2` (`384×384` real video!)** | **`321M`** | *(3 real domains)* | — | **`40.6 ms` (`3.1×` faster than 16M Flow8!)** | No |
| **`Qwen3.5-0.8B` / `Qwen3.5-2B`** (Vis-Only → +English Hint) | `0.8B / 2B` | `0.0–2.5%` → `26.2–32.5%` | `300–496 ms` (`2–3 FPS`) | Sequential token gen | **Yes** |
| **`Qwen3.5-2B (Sys-2)` + `JEPA (Sys-1)` Strict *(0 Fallback)*** | `2B + 13.9M` | **`53.8%` (`+21.3 pts`)** | `+22.1 ms` JEPA | **`3.25 ms` Sys-1** | **Yes** |
| **`Qwen3.5-2B (Sys-2)` × `JEPA (Sys-1)` Energy-Verified** | `2B + 13.9M` | **`92.5%` (`99.4%` cell!)** | `+26.9 ms` Sys-1 | **`3.25 ms` Sys-1** | **Yes** |

* **Not replacing LLMs, and not competing with 33B video generators like `H3-World` on 24fps human rendering:** System-2 LLMs (`Qwen3.5`) parse open-world English (`74.1%` primitive recall) while System-1 JEPA verifies non-commutative physics in milliseconds (e.g. Task #31: `Qwen3.5-2B` guesses `GRAV_D → ROT90` ❌, `+JEPA` simulates both in `15.3 ms` → `ROT90 → GRAV_D` ✅!).

```bash
# Reproduce all 3 closed-loop pixel benchmarks + 4-way paradigm showdown (~5 min/model on 1 GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/run_tiny_benchmarks.py --task 2048 &
CUDA_VISIBLE_DEVICES=1 python scripts/run_tiny_benchmarks.py --task arc &
CUDA_VISIBLE_DEVICES=2 python scripts/run_tiny_benchmarks.py --task sokoban &
wait
python scripts/run_paradigm_showdown.py --mode flow
python scripts/run_paradigm_showdown.py --mode ar
python scripts/run_paradigm_showdown.py --mode jepa
python scripts/bench_batch_scaling.py
python scripts/run_vlm_jepa_hybrid.py --vlm Qwen/Qwen3.5-2B --n-tasks 80
```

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
