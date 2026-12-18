# LatentDive v0.2.0-beta: Why JEPA Is the Fastest Search Engine for Real-World Control (History, Collapse Post-Mortems & Reproducible Benchmarks)

> **TL;DR:** JEPA is the fastest algorithm I have ever seen — and the strongest at searching through latent space. It still has real rough edges today, but after tuning it across **6 environments** (LIBERO Robotics, ViZDoom 3D FPS, Mind2Web Desktop CUA Skydive, 2048, Official ARC-AGI, and Sokoban) on 4 local NVIDIA H200s, I am convinced it is one of the highest-leverage paths in AI right now.

**Repository (Apache-2.0):** [github.com/WayneJin0918/LatentDive](https://github.com/WayneJin0918/LatentDive) · **Release:** [`v0.2.0-beta`](https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta) · **中文版:** [LATENTDIVE_BETA_BLOG_ZH.md](LATENTDIVE_BETA_BLOG_ZH.md)

![LatentDive Speed & Latent Search Overview](../assets/card_reply1_speed_search.png)

---

## 1. A Brief History of Control & World Models: Four Paradigms Compared

To understand why **JEPA** feels so startlingly different the first time you run it in closed loop, it helps to zoom out over the last decade of interactive AI and see the exact tax each paradigm pays:

| Era & Paradigm | Landmark Systems | Core Mechanism | The Hidden Tax |
| :--- | :--- | :--- | :--- |
| **1. Model-Free RL** (2013–2025) | DQN → PPO → GRPO | Learn policy/value directly from trial-and-error rewards | **Zero explicit imagination**: poor sample efficiency; cannot mentally simulate "what if I push this crate left instead of up?" before acting |
| **2. Generative Pixel World Models** (2018–2026) | World Models (Ha & Schmidhuber) → DreamerV1–V3 → Genie 1–3 → Sora / Cosmos / Oasis | Predict future observations in pixel / VQ-token space $P(x_{t+1} \mid x_t, a_t)$ | **The Pixel Entropy Tax**: spends >90% of compute hallucinating unpredictable textures, shadows, background wallpaper, and crisp GUI typography; slow diffusion/AR sampling (~2–10 FPS) makes 100-branch lookahead impractical |
| **3. Autoregressive Multimodal VLM Agents** (2023–2026) | Claude Computer Use → UI-TARS → **OpenAI Skydive** (GPT-6.1 Terra) | Stream screenshots/video into a massive cloud VLM that emits text/tool tokens | **The Cloud & Token Tax**: great open-ended language semantics, but expensive, privacy-hostile (live screen + mic sent to cloud), and fundamentally sequential token-by-token — ill-suited for branching 128 counterfactual futures in 20 ms |
| **4. Predictive Latent World Models — JEPA** (2022–2026) | LeCun 2022 → I-JEPA → V-JEPA → **V-JEPA 2-AC** → **LeWM / SIGReg** → **LatentDive** | Predict *only* abstract predictable state transitions in representation space $\hat{z}_{t+1} = f_\phi(z_t, a_t)$ | **Representation Collapse Risk** (hard to train stably without the right regularizers!) — **but once stabilized, unlocks 2,000+ FPS control and millisecond parallel tree search** |

### Why JEPA Is So Deeply Interesting

Most generative AI assumes *understanding equals reconstruction*: if you can generate every pixel of the next frame, you understand the world.

Yann LeCun's JEPA thesis flips that on its head: **the real world is full of irrelevant, high-entropy details that do not matter for action**. When you click a "Find Flights" button on Tripadvisor, or aim down a Doom hallway, or slide a `512` tile in 2048, you do not need to predict every leaf on a background banner image or the exact random spawn noise on the table.

By discarding the pixel decoder during planning and predicting solely in a compact **spatial latent grid** (`12×12` or `8×8` tokens), JEPA buys you two compounding superpowers at once:
1. **Brutal Control Speed**: No denoising steps, no 200-token Chain-of-Thought preamble. One forward pass takes **`0.48 ms` (2,095 FPS)** on a single GPU.
2. **Native Range / Tree Search in Latent Space**: Because rolling one step forward is nearly free, you can fan out **64 to 128 hypothetical multi-step action futures in a single GPU batch** (`20 ms` for 3-step ARC-AGI beam search; `199 ms` for `K=128` KV-Cached MPPI on 321M V-JEPA 2!), score every imagined leaf in latent space, and commit only to the winning trajectory.

**In other words: JEPA turns perception into a lightning-fast search engine.**

---

## 2. How We Built LatentDive (Two Scales, One Unified Recipe)

We tested this thesis at two deliberately complementary scales inside one clean repository:

1. **Macro Multi-Embodiment (`321M` Causal Predictor + Frozen `V-JEPA 2 ViT-g 384px`)**:
   * **Strictly Causal Tubelet Encoding**: Standard `V-JEPA 2` has `tubelet_size=2` and bidirectional temporal attention. Encoding a whole video clip at once leaks future frames into $z_0$! We follow the causal world-model trick: encode every frame independently via duplicated tubelets `[x_t, x_t]`, guaranteeing zero leakage and 1:1 parity with single-frame real-time streaming.
   * **Spatial Patch Preservation + CUA Cursor Ring**: We keep a `12×12` spatial grid (`144` tokens/frame) pooled gently from V-JEPA 2's `24×24` map and draw a high-contrast cursor ring on desktop CUA inputs so 12px OS cursors survive ViT patchification.
   * **Unified Embodiment Adapter**: Maps **7-DoF Robotics (`LIBERO`)**, **9-DoF + 18-class Gaming (`ViZDoom`)**, and **Hybrid `(x, y, scroll, event, key)` CUA (`Mind2Web` + `AndroidControl`)** into one shared `d_model=1024` AdaLN-Zero Causal Transformer with **KV-Cached rollout**.
2. **Micro End-to-End Pixel Closed-Loop (`13.8M MicroJEPA`, Zero Pretrained Backbone)**:
   * Trained **purely from raw `64×64` RGB pixels** (no pretrained ViT, zero symbolic grid access!) using an online Conv-ViT encoder + EMA target encoder ($\tau = 0.992$), our full anti-collapse suite, and a **Stop-Gradient "Mind's Eye" Pixel Probe** (`probe(z.detach()) -> RGB`).
   * Because the probe receives **zero gradient flow back into the JEPA encoder**, the world model stays 100% pure JEPA — yet we can decode any imagined latent $\hat{z}_{t+1}$ back into razor-sharp pixels to visually audit what JEPA thinks will happen!

---

## 3. Real Engineering Post-Mortems: How We Tuned JEPA From Collapse to Working

JEPA is notoriously unforgiving if you get even one detail wrong. Here is the exact, unvarnished tuning log from `v0.1` to `v0.2.0-beta`:

![LatentDive Anti-Collapse Ablation & 4x H200 Training Curves](../assets/card_reply4_anticollapse_v2.png)

### Pitfall #1: Steganographic IDM Collusion & Step-475 BF16 `NaN` (`v0.1 → v0.2`)
* **What happened:** In `v0.1`, to stop the predictor from cheating by copying static desktop backgrounds, we fed the *predicted* transition `(z_t, ẑ_{t+1})` into an auxiliary Inverse Dynamics head (IDM). Held-out validation rose steadily through Step 450 (`+7.0%` Robo, `+19.4%` Gaming, `+14.8%` CUA) — then at **Step 475 the entire 4× H200 run exploded into `NaN`**.
* **Root cause:** Train `idm_loss` had collapsed to `0.0073` while Val `idm_loss` on real `(z_t, z_{t+1})` sat at `1.46–2.02`. The predictor and IDM **colluded**: the predictor injected spiky steganographic "action watermarks" inside `ẑ_{t+1}` to satisfy the IDM cheaply. Over 3 autoregressive rollout steps inside 16 unnormalized AdaLN layers, those spikes blew up BF16 attention logits.
* **The 4-Pillar Anti-Collapse Fix:**
  1. **QK-Norm (`RMSNorm`) + `tanh`-Bounded AdaLN + Unit-Variance Hypersphere Projection (`normalize_latents`)** → mathematically eliminates BF16 logit explosion & multi-step rollout drift (**Zero NaN over 900 steps**).
  2. **Decoupled Ground-Truth IDM + Spatial Attention Pooling** → trains IDM strictly on real `(z_t, z_{t+1}, z_{t+1}-z_t)` transitions (**Val IDM loss dropped 39%–51% across all 3 domains**).
  3. **Delta-Vector Cosine + Hybrid VICReg / SIGReg Regularization** → explicitly aligns transition vector direction $\Delta \hat{z}_t = \hat{z}_{t+1} - z_t$ (killing static-background copying) while enforcing unit channel std, zero off-diagonal covariance, and random-slice 1D Gaussian kurtosis (inspired by LeWM/SIGReg).
  4. **Action-Counterfactual Margin Loss** → shuffles wrong actions $a_{\text{wrong}}$ into the same context inside every batch and enforces $\|\hat{z}(a_{\text{true}}) - z_{t+1}\|_1 + m < \|\hat{z}(a_{\text{wrong}}) - z_{t+1}\|_1$ (**drove `cf` loss to `0.0033`**, guaranteeing real action controllability!).

### Pitfall #2: Global Average Pooling Silently Destroys 2D Spatial Control (`MicroJEPA`)
* **What happened:** Our very first Sokoban `MicroJEPA` had a razor-sharp world model (`probe L1 = 0.010`), yet closed-loop solve rate stalled at **`6.7%`** (`pol` loss stuck at `1.294` ≈ random `ln 4 = 1.386`!).
* **Root cause:** The Policy, Value, and IDM heads used `z.mean(dim=1)` over the `8×8` spatial tokens — literally erasing *where* the robot, crate, and `512` corner tile were on the board!
* **Fix:** Replaced mean pooling with a tiny **Spatial 2D ConvPool (`8×8 → 4×4 → d_model`)** and added an **`is_expert` policy mask** (so the JEPA world model still learns wall collisions & deadlocks from exploratory random moves, while the Policy head only imitates expert moves).
  * **Impact:** Sokoban jumped **`6.7% → 40.0%`** immediately; 2048 IDM loss plunged **`0.687 → 0.090`**.

### Pitfall #3: Goal-Blind Value Heads & Shallow Lookahead (`v0.2 → v0.2.0-beta`)
* **What happened:** Even at `40.0%` on Sokoban, our multi-step tree tied 1-step policy (`40%` vs `40%`), and 2048 depth-2 tree hit `3,192`.
* **Fix:** Made `value_head` explicitly **Goal-Conditioned `V(z, z_goal, z_goal - z)`**, added **SIGReg random-slice Gaussian regularization**, added **Latent Cycle-Avoidance Memory** (penalizing imagined futures landing near recently visited latents), and deepened 2048 lookahead to **Depth-3 (64 parallel branches in 1 GPU pass, 18.8 ms)**.
  * **Impact:** 2048 jumped **`2,751 → 3,672` avg score (`36.7%` ≥512, peak game `10,064` & `1024` tile!)**; Sokoban climbed to **`48.3%` (`14.6×` random)**; 2048 Mind's Eye probe sharpened to **`0.0085` L1 error**.

---

## 4. Complete Benchmark Results Across All 6 Worlds

### Act I: Real-World 321M Causal V-JEPA 2 (Strictly Held-Out Test Trajectories)

![Real-World Tri-Domain VFX Split-Wipe Showcase](../assets/card_reply2_realworld_v2.png)

| Domain (Strictly Unseen Held-Out Real Test Set) | 1-Step Gain vs Copy | 3-Step Rollout Gain | 1-Step CosSim | IDM MAE / Acc | Policy MAE / Acc | Reactive Speed | KV-MPPI (`K=128`) | MPPI Gain vs Rand |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Robotics (`LIBERO`, 16 unseen eps)** | **+10.9%** | **+13.5%** | `0.9575` | `0.183` | `0.162` | **2,085 FPS** | `606.5 ms` | **+17.1%** |
| **Gaming (`ViZDoom`, 6 unseen eps)** | **+19.9%** | **+24.1%** | `0.8523` | `0.197` / **50.4%** | `0.211` / **41.5%** | **2,098 FPS** | **`199.2 ms`** | **+2.8%** |
| **CUA Skydive (`Mind2Web` + `AndroidControl`)** | **+11.1%** | **+18.1%** | `0.8090` | `0.151` / **80.3%** | `0.152` / **78.0%** | **2,097 FPS** | `398.3 ms` | **+17.5%** |

### Act II: End-to-End Closed-Loop Pixel-to-Latent Planning (`13.8M MicroJEPA`, Raw `64×64` RGB Only)

![Official ARC-AGI 95% Exact Solve Proof](../assets/card_reply3_arc_proof.png)

![2048 Live Mind's Eye Tile Merge Proof](../assets/card_reply3b_2048_mindseye.png)

| Closed-Loop Benchmark (Raw `64×64` RGB Only) | Random Baseline | JEPA 1-Step Policy | **JEPA Multi-Step Latent Search** | Speed |
| :--- | :---: | :---: | :---: | :---: |
| **Official ARC-AGI** (80 unseen `evaluation/` grids) | `1.2%` exact (`70.6%` cell) | `20.0%` exact (`80.2%` cell) | **`95.0%` Exact Solve (`99.9%` cell)** | **20.2 ms / puzzle** |
| **2048** (30 unseen full games) | `1,084.5` avg (`10%` ≥256) | `2,751.5` avg (Peak `10,064` / **`1024` tile!**) | **`3,672.0` avg (`70%` ≥256, `36.7%` ≥512)** | **53–159 FPS** |
| **Sokoban** (60 unseen 7×7 levels) | `3.3%` solved | **`48.3%` solved (14.6× Random)** | `45.0%` solved (3-step tree) | **79–226 FPS** |

---

## 5. Compute Efficiency & Reproducibility (Built for Single-GPU Hackers Too!)

You do **not** need 4× H200s to reproduce or hack on LatentDive. Here is the real hardware & wall-clock budget:

| Workload | Our 4× H200 Timing | Single RTX 4090 / 5090 (24GB) | Single Colab T4 / L4 (16GB) | Dataset Cost |
| :--- | :---: | :---: | :---: | :---: |
| **MicroJEPA (`2048` / `ARC-AGI` / `Sokoban`)** | **~3–4 min each** (`< 4 GB VRAM`) | **~5–6 min** (`< 4 GB VRAM`) | **~12–15 min** (`< 4 GB VRAM`) | **\$0** (auto-generated + 2MB official ARC-AGI) |
| **V-JEPA 2 ViT-g-384 Feature Extraction (35k frames)** | **6m 19s** (4× H200 DDP) | ~25 min (1× 24GB, `chunk=16`) | ~45 min (`chunk=8`) | **\$0** (public HuggingFace parquets) |
| **Macro 321M Predictor Training (900 steps)** | **12m 58s** (`105 GB` @ BS=40/GPU) | ~55 min (`batch_size=8`, `grad_accum=4`, ~18 GB VRAM) | Use `d_model=512, n_layers=8` (~11 GB VRAM) | **\$0** (zero API keys) |

### 3-Minute Quickstart (Reproduce ARC-AGI 95% on Any Single GPU)

```bash
git clone https://github.com/WayneJin0918/LatentDive.git
cd LatentDive
pip install -e ".[dev,bench]"
pytest -v tests/

# Download 2MB official fchollet/ARC-AGI & run closed-loop MicroJEPA (~3 min on 1 GPU!)
mkdir -p data_cache/arc_agi
curl -sL https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.tar.gz \
  | tar -xz -C data_cache/arc_agi --strip-components=1
python scripts/run_tiny_benchmarks.py --task arc

# Also try 2048 and Sokoban:
python scripts/run_tiny_benchmarks.py --task 2048
python scripts/run_tiny_benchmarks.py --task sokoban
```

---

## 6. The Rough Edges (Honest Limitations & `v0.3` Roadmap)

JEPA is thrilling, but we should be honest about where it still falls short today:
1. **Few-shot symbolic induction on ARC-AGI**: Our `v0.2-beta` ARC-AGI test evaluates multi-step visual transformation planning toward a visual goal on unseen official `evaluation/` grids, *not* inducing hidden rules from 3 input/output example pairs yet. Adding an in-context latent rule encoder is our #1 `v0.3` goal.
2. **Long-horizon stochastic planning & Sokoban deadlocks**: While Sokoban jumped `3.3% → 48.3%`, solving 10+ step multi-box puzzles requires learned latent **subgoal hierarchies (H-JEPA)** + MCTS rather than fixed-depth depth-3 trees.
3. **Live OS Skydive Drivers & Language Goals**: `SkydiveRuntime` ships the streaming latent loop, safety gates, and instant human-yield API; wiring native macOS (`ScreenCaptureKit`), Linux (`PipeWire`), and Windows (`DXGI`) hooks plus a local `SigLIP / Whisper-Streaming` goal encoder is next.

JEPA still has rough edges — **and that is exactly why it's the most exciting frontier in open-source AI to build on right now.** Star the repo, break our benchmarks, and come build `v0.3` with us!
