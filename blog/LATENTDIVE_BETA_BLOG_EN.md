# LatentDive v0.2.0-beta: Stop Predicting Pixels. Dive in Latent Space.

> **One Anti-Collapse JEPA World Model across 6 Environments — LIBERO Robotics, ViZDoom 3D FPS, Mind2Web Desktop CUA (Skydive), 2048, Official ARC-AGI, and Sokoban — forged on 4 local NVIDIA H200 GPUs.**

**Repo:** [github.com/WayneJin0918/LatentDive](https://github.com/WayneJin0918/LatentDive) · **License:** Apache-2.0

![LatentDive v0.2.0-beta 6-Domain Showcase](../assets/latentdive_beta_banner.png)

---

## 1. The Bet: Why JEPA Instead of Another Cloud VLM?

OpenAI's **Skydive** proved something important about computer use: real-time agents need streaming perception and sub-second reflexes, not 4-second screenshot-to-LLM loops.

Yet today's two dominant approaches to interactive agents hit opposite walls:
1. **Autoregressive Multimodal VLMs** (classic CUA & cloud Skydive): strong semantics, but expensive, cloud-tethered, privacy-hostile, and bottlenecked by token generation latency.
2. **Generative Pixel World Models** (diffusion / video transformers): spend >90% of their FLOPs hallucinating textures, background wallpaper, and crisp fonts — collapsing into blurry text on real desktop GUIs and struggling to break 5–10 FPS.

**LatentDive** bets on Yann LeCun's **JEPA (Joint-Embedding Predictive Architecture)** thesis: **stop predicting pixels**. Predict future state transitions directly inside a compact **spatial latent space**, plan by rolling out dozens or hundreds of candidate action trajectories in parallel on GPU, and unify **Desktop CUA, Gaming, Robotics, and Grid Reasoning** under one clean world-model framework.

---

## 2. Two Engineering Post-Mortems That Almost Broke Everything

Most world-model blog posts skip the failures. Our two biggest leaps came directly from debugging real collapses on our 4× H200 box.

### Post-Mortem #1: The Steganographic IDM Collapse & Step-475 `NaN` (`v0.1` → `v0.2`)

In `v0.1`, we trained a 318M AdaLN-Zero Causal Transformer on top of frozen `facebook/vjepa2-vitg-fpc64-384` latents across LIBERO, ViZDoom, and Mind2Web + AndroidControl. To prevent the predictor from cheating by copying static desktop backgrounds, we attached an auxiliary Inverse Dynamics Model (IDM) on the predicted transition `(z_t, ẑ_{t+1}) -> a_t`.

By Step 450, held-out rollout error was dropping fast across all three domains — **and then at Step 475 the entire run exploded to `NaN`**.

Inspecting the logs exposed a subtle failure mode:
* Train `idm_loss` plummeted to `0.0073`, while validation `idm_loss` on real `(z_t, z_{t+1})` sat at `1.46–2.02`.
* Because the IDM only saw **predicted** latents `ẑ_{t+1}`, the predictor and IDM **colluded**: the predictor injected spiky steganographic "action watermarks" into `ẑ_{t+1}` to satisfy the IDM cheaply. Over 3 autoregressive rollout steps inside 16 unnormalized AdaLN layers, those spikes blew up BF16 attention logits into `NaN`.

**Our 4-Pillar Anti-Collapse Fix (`v0.2`):**
1. **QK-Norm (`RMSNorm`) + `tanh`-Bounded AdaLN + Hypersphere Normalization**: Every latent prediction is projected back onto the unit-variance sphere (`normalize_latents`), guaranteeing zero activation drift during multi-step rollouts.
2. **Decoupled Ground-Truth IDM + Spatial Attention Pooling**: The IDM trains strictly on real `(z_t, z_{t+1}, z_{t+1}-z_t)` transitions — zero collusion possible.
3. **Delta-Vector Cosine + Hybrid VICReg / SIGReg Isotropic Regularization**: Supervising the transition vector $\Delta \hat{z}_t = \hat{z}_{t+1} - z_t$ kills background-copying, while variance + off-diagonal covariance + random-slice Gaussian kurtosis checks prevent representation collapse.
4. **Action-Counterfactual Margin Loss**: Every batch feeds a shuffled wrong action $a_{\text{wrong}}$ into the same context and enforces $\|\hat{z}(a_{\text{true}}) - z_{t+1}\|_1 + m < \|\hat{z}(a_{\text{wrong}}) - z_{t+1}\|_1$.

The result on our exact same 4× H200 dataset: **zero `NaN` across all 900 steps**, validation IDM loss cut by **39%–51%**, and counterfactual loss driven to `0.0033`.

### Post-Mortem #2: Why Global Average Pooling Kills Spatial Control (2048 & Sokoban)

When we built our end-to-end pixel-to-latent `MicroJEPA` (13.8M params, trained from scratch on `64×64` RGB pixels with zero pretrained backbone), our first Sokoban run stalled at `6.7%` solve rate even though the spatial JEPA predictor had `0.010` probe error!

The culprit was a single line: `z.mean(dim=1)` inside the Policy/Value/IDM heads. Averaging the `8×8` spatial patch tokens erased *where* the blue robot, wooden crate, and 2048 corner tile lived on the board! Replacing global pooling with a tiny **Spatial 2D ConvPool (`8×8 → 4×4`) + Goal-Conditioned Value Head `V(z, z_goal)` + Latent Cycle-Avoidance Memory** immediately multiplied closed-loop performance.

---

## 3. Benchmark Results Across All 6 Worlds

### Act I: Real-World Multi-Embodiment (`321M` Causal Predictor + Frozen `V-JEPA 2 ViT-g-384`)

Trained jointly on **5,883 real 6-step trajectories** (`35,298` strictly causal frames) and evaluated on **1,454 strictly unseen test trajectories** on 4× NVIDIA H200 (12m 58s total wall-clock!):

| Domain (Strictly Held-Out Real Test Set) | 1-Step Gain vs Copy | 3-Step Rollout Gain | 1-Step CosSim | IDM MAE / Acc | Policy MAE / Acc | Reactive Speed | KV-MPPI (`K=128`) | MPPI Gain vs Rand |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Robotics** (`LIBERO`, 16 unseen eps) | **+10.9%** | **+13.5%** | `0.9575` | `0.183` | `0.162` | **2,085 FPS** | `606.5 ms` | **+17.1%** |
| **Gaming** (`ViZDoom`, 6 unseen eps) | **+19.9%** | **+24.1%** | `0.8523` | `0.197` / **50.4%** | `0.211` / **41.5%** | **2,098 FPS** | **`199.2 ms`** | **+2.8%** |
| **CUA Skydive** (`Mind2Web` + `AndroidControl`) | **+11.1%** | **+18.1%** | `0.8090` | `0.151` / **80.3%** | `0.152` / **78.0%** | **2,097 FPS** | `398.3 ms` | **+17.5%** |

![Training and Held-Out Validation Curves](../assets/training_curves.png)

### Act II: End-to-End Closed-Loop Pixel-to-Latent Planning (`13.8M MicroJEPA`, Raw `64×64` RGB Only)

No pretrained encoder. No symbolic grid input. Pure pixel-to-latent JEPA trained with EMA + VICReg/SIGReg + Stop-Grad Mind's Eye Probe (zero pixel gradient into JEPA!):

| Closed-Loop Benchmark (Raw `64×64` RGB Only) | Random | JEPA 1-Step Policy | **JEPA Multi-Step Latent Planning** | Speed |
| :--- | :---: | :---: | :---: | :---: |
| **2048** (30 unseen full games) | `1,084.5` avg (`10%` ≥256) | `2,751.5` avg (Peak `10,064` / **`1024` tile!**) | **`3,672.0` avg (`70%` ≥256, `36.7%` ≥512)** | **53–159 FPS** |
| **Official ARC-AGI** (80 unseen `evaluation/` grids) | `1.2%` exact (`70.6%` cell) | `20.0%` exact (`80.2%` cell) | **`95.0%` Exact Grid Solve (`99.9%` cell)** | **20.2 ms / puzzle** |
| **Sokoban** (60 unseen 7×7 levels) | `3.3%` solved | **`48.3%` solved (14.6× Random)** | `45.0%` solved (3-step tree) | **79–226 FPS** |

The headline moment in our visual showcase: on **2048**, when executing `RIGHT` on a board with `4 | 4` in Row 3, the **Stop-Grad Mind's Eye probe** decoding JEPA's pure latent prediction `ẑ_{t+1}` shows the two `4` tiles merging into an orange `8` tile on the right — while keeping the `512` tile locked in the top-left corner. On **Official ARC-AGI**, 3-step latent beam search jumps from `20.0%` (1-step reactive) to **`95.0%` exact pixel-perfect solves** purely in latent space.

---

## 4. Honest Limitations & What Comes Next for `v0.3`

We want LatentDive to be a transparent engineering workbench, not hype:
* **ARC-AGI scope**: Our `v0.2-beta` ARC-AGI environment evaluates compositional multi-step visual transformations on real unseen `fchollet/ARC-AGI` grids (`evaluation/`), not full few-shot rule induction from 3 input/output pairs yet — adding an in-context latent rule encoder is our top priority for `v0.3`.
* **Live OS Skydive backend**: `SkydiveRuntime` currently ships with the streaming latent loop, safety gates, and instant human-yield API; native macOS (`ScreenCaptureKit`), Windows (`DXGI`), and Linux (`PipeWire`) OS drivers are next on the roadmap.
* **Language-to-Latent Goal Conditioning**: Adding a lightweight frozen text/voice goal encoder (`SigLIP` / `Whisper-Streaming`) will unlock zero-shot voice-driven desktop Skydive locally with zero cloud tokens.

---

## 5. Try It Yourself Tonight

```bash
git clone https://github.com/WayneJin0918/LatentDive.git
cd LatentDive
pip install -e ".[dev,bench]"
pytest -v tests/

# Run 2048 / Official ARC-AGI / Sokoban end-to-end closed-loop on a single GPU (~2 min each)
python scripts/run_tiny_benchmarks.py --task arc
python scripts/run_tiny_benchmarks.py --task 2048
python scripts/run_tiny_benchmarks.py --task sokoban
```

If this resonates with you, star the repo, open an issue with a weird environment you want JEPA to dive into, or drop a PR!
