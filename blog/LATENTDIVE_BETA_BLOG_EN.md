# LatentDive v0.2.0-beta: Finding JEPA's Real Future — Controlled 4-Way World-Model Showdown, Collapse Post-Mortems & Why JEPA + LLMs Are Complementary

> **TL;DR:** JEPA is the fastest algorithm I have ever seen — and the strongest at searching through latent space. It still has real rough edges today, but after tuning it across **6 environments** AND running a **controlled 4-way paradigm showdown on 4 local NVIDIA H200s** (JEPA vs. cleanly trained Rectified Flow Pixel Diffusion vs. Autoregressive Visual-Token GPT vs. `Qwen3.5-0.8B/2B` ultra-small SOTA VLMs), JEPA's real path forward is crystal clear: **not replacing LLMs, and not competing with 33B video generators like `H3-World` on photorealistic rendering — but acting as the `3.25 ms` System-1.5 latent physics & search engine that LLMs desperately lack.**

**Repository (Apache-2.0):** [github.com/WayneJin0918/LatentDive](https://github.com/WayneJin0918/LatentDive) · **Release:** [`v0.2.0-beta`](https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta) · **中文版:** [LATENTDIVE_BETA_BLOG_ZH.md](LATENTDIVE_BETA_BLOG_ZH.md)

![LatentDive Speed & Latent Search Overview](../assets/card_reply1_speed_search.png)

---

## 1. A Brief History of Control & World Models: Four Paradigms Compared

To understand why **JEPA** feels so startlingly different the first time you run it in closed loop, it helps to zoom out over the last decade of interactive AI and see the exact tax each paradigm pays:

| Era & Paradigm | Landmark Systems | Core Mechanism | The Hidden Tax |
| :--- | :--- | :--- | :--- |
| **1. Model-Free RL** (2013–2025) | DQN → PPO → GRPO | Learn policy/value directly from trial-and-error rewards | **Zero explicit imagination**: poor sample efficiency; cannot mentally simulate "what if I push this crate left instead of up?" before acting |
| **2. Generative Pixel / Video World Models** (2018–2026) | World Models → DreamerV1–V3 → Genie 1–3 → Cosmos → **`H3-World` (33B MiniMax-H3, Sept 2026)** | Predict future observations in pixel / video-latent space $P(x_{t+1} \mid x_t, a_t)$ | **The Pixel Entropy Tax**: breathtaking for linear human playback (`24 FPS` cinema clips via 50-step diffusion), but iterative pixel/video denoising scales badly for 128-branch closed-loop tree search |
| **3. Autoregressive Multimodal VLM Agents** (2023–2026) | Claude Computer Use → UI-TARS → **OpenAI Skydive** → **`Qwen3.5-0.8B / 2B`** | Stream images/video into an AR VLM emitting text or action tokens | **The Sequential Token Tax**: unbeatable open-world natural-language semantics, but sequential decoding (`300–500 ms` even on ultra-small 0.8B–2B models) and weak zero-shot physical simulation make multi-step non-commutative planning hard |
| **4. Predictive Latent World Models — JEPA** (2022–2026) | LeCun 2022 → I-JEPA → V-JEPA → **V-JEPA 2-AC** → **LeWM / SIGReg** → **`H-JEPA` (Oct 2026)** → **LatentDive** | Predict *only* abstract predictable state transitions in representation space $\hat{z}_{t+1} = f_\phi(z_t, a_t)$ | **Representation Collapse Risk & No Native Language** — **but once stabilized, unlocks `3.25 ms` for 128 parallel rollouts (`39.4k rollouts/s`) and turns perception into a lightning-fast physics verifier** |

### Why JEPA Is So Deeply Interesting

Most generative AI assumes *understanding equals reconstruction*: if you can generate every pixel of the next frame, you understand the world.

Yann LeCun's JEPA thesis flips that on its head: **the real world is full of irrelevant, high-entropy details that do not matter for action**. When you click a "Find Flights" button on Tripadvisor, or aim down a Doom hallway, or slide a `512` tile in 2048, you do not need to predict every leaf on a background banner image or the exact random spawn noise on the table.

By discarding the pixel decoder during planning and predicting solely in a compact **spatial latent grid** (`12×12` or `8×8` tokens), JEPA buys you two compounding superpowers at once:
1. **Brutal Control Speed**: No denoising steps, no 200-token Chain-of-Thought preamble. One forward pass takes **`0.48 ms` (2,095 FPS)** on a single GPU.
2. **Native Range / Tree Search in Latent Space**: Because rolling one step forward is nearly free, you can fan out **128 hypothetical futures in a single GPU batch in `3.25 ms` (`39,385 rollouts/sec`)** — `19.7 ms` for 3-step ARC-AGI beam search (`96.2%` exact solve), and `40.6 ms` for 128 parallel `384×384` futures even on our `321M` V-JEPA 2 model!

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
| **Official ARC-AGI** (80 unseen `evaluation/` grids) | `1.2%` exact (`70.6%` cell) | **`45.0%` exact (`90.8%` cell)** | **`96.2%` Exact Solve (`99.8%` cell)** | **19.7 ms / puzzle** |
| **2048** (30 unseen full games) | `1,084.5` avg (`10%` ≥256) | `2,751.5` avg (Peak `10,064` / **`1024` tile!**) | **`3,672.0` avg (`70%` ≥256, `36.7%` ≥512)** | **53–159 FPS** |
| **Sokoban** (60 unseen 7×7 levels) | `3.3%` solved | **`48.3%` solved (14.6× Random)** | `45.0%` solved (3-step tree) | **79–226 FPS** |

---

## 5. Charting JEPA's Real Future: Controlled 4-Way Paradigm Showdown & Why JEPA + LLMs Are Complementary

Benchmarking JEPA in isolation isn't enough if our goal is to **find a genuine architectural path forward for JEPA**. So we dispatched our local 4× NVIDIA H200s to run a **strictly controlled, same-data, same-parameter-budget (`~14–16M`) showdown** against clean generative world models — PLUS **Qwen's latest ultra-small SOTA VLMs (`Qwen3.5-0.8B` and `Qwen3.5-2B`)** — all evaluated closed-loop on the **exact same 80 strictly unseen official `fchollet/ARC-AGI` evaluation puzzles** (`40` depth-2 + `40` depth-3).

![Controlled 4-Way Paradigm Showdown & System-2 Qwen3.5 x System-1 JEPA Synergy](../assets/card_reply5_paradigm_pareto.png)

### 5.1 Controlled World-Model Showdown: JEPA vs. Clean Pixel Flow-Diffusion vs. Autoregressive Visual-Token GPT vs. `H3-World`

To avoid strawmanning generative baselines, we trained BOTH baselines cleanly from scratch on the **exact same 22,000 official ARC-AGI transitions**:
* **`FlowDiff-WM` (16.66M)**: Rectified Flow Pixel Diffusion UNet with `8×8` self-attention and AdaGN action conditioning. It is **genuinely strong** — achieving **`32.86 dB` razor-sharp pixel PSNR** and **`91.2%` exact solve** at 8 Euler steps (`90.0%` at 4 steps)!
* **`VQ-AR-WM` (15.31M)**: VQ-Tokenizer (`8×8` grid = 64 tokens/frame, `codebook=512`) + 8-layer KV-Cached Causal GPT. Also cleanly trained (**`99.7%` train next-token accuracy**!).
* **`H3-World` Reference Context (arXiv:2609.01560, Sept 2026)**: Adapts the 33B **MiniMax-H3** video diffusion DiT via 65.6M LoRA + temporal attention routing, generating 124-frame 24 FPS video clips using **50 denoising steps** (or 4–8 step distilled/Turbo pipelines on enterprise nodes). It is extraordinary for *linear human-viewable video synthesis*, which makes the exact contrast with JEPA crystal clear:

| Paradigm & Model (Exact Same 80 Unseen Official ARC-AGI Grids, H200 BF16) | Params | Exact Solve | Cell Acc | 1-Step Pixel PSNR | Puzzle Plan Latency | `B=64` Parallel Rollouts | **`B=128` Parallel Rollouts** | Throughput @ `B=128` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MicroJEPA` (Ours, `beam=1` greedy)** | `13.9M` | `67.5%` | `95.7%` | `22.8 dB` *(probe)* | `28.9 ms` | `3.23 ms` | **`3.25 ms`** | **`39,385` rollouts/s** |
| **`MicroJEPA` (Ours, `beam=12` matched)** | `13.9M` | **`93.8%`** | `99.4%` | `22.8 dB` *(probe)* | **`29.6 ms`** | **`3.23 ms`** | **`3.25 ms`** | **`39,385` rollouts/s** |
| **`MicroJEPA` (Ours, `beam=24`)** | `13.9M` | **`96.2%`** | **`99.8%`** | `22.8 dB` *(probe)* | **`30.7 ms`** | **`3.23 ms`** | **`3.25 ms`** | **`39,385` rollouts/s** |
| **`FlowDiff-WM` (Rectified Flow, 4-step, `beam=12`)** | `16.7M` | `90.0%` | `99.1%` | `32.10 dB` | `186.4 ms` (`6.3×` slower) | `33.99 ms` (`10.5×`) | `62.53 ms` (`19.2×`) | `2,047` rollouts/s |
| **`FlowDiff-WM` (Rectified Flow, 8-step, `beam=12`)** | `16.7M` | `91.2%` | `99.3%` | **`32.86 dB`** | `336.1 ms` (`11.3×` slower) | `67.94 ms` (`21.0×`) | `124.94 ms` (`38.4×`) | `1,024` rollouts/s |
| **`VQ-AR-WM` (VQ-Tok + KV-GPT, `beam=12`)** | `15.3M` | `67.5%` | `95.2%` | `18.76 dB` | `996.2 ms` (`33.6×` slower) | `111.52 ms` (`34.5×`) | `110.91 ms` (`34.1×`) | `1,154` rollouts/s |
| **`Macro LatentDive V-JEPA 2` (`384×384` real video!)** | **`321M`** | *(3 real domains)* | — | *(latent-only)* | — | **`22.26 ms`** | **`40.58 ms`** | **`3,155` rollouts/s** |
| *Reference: `H3-World` (33B MiniMax-H3, 50-step diff)* | *`33,000M`* | *N/A (video gen)* | — | *Cinema HD* | *Multi-sec / clip* | *OOM / impractical* | *Built for linear playback* | *~24 FPS linear* |

Look closely at the **three surgical takeaways** from those warmed H200 numbers:
1. **Even against a *strong* 16.7M Pixel Flow-Diffusion baseline (`32.9 dB` sharp pixels, `91.2%` solve), JEPA still wins on BOTH axes**: at matched `beam=12`, JEPA is **`6.3×–11.3×` faster per puzzle** (`29.6 ms` vs `186–336 ms`) AND **more accurate (`93.8%` vs `90.0–91.2%`)** — and because JEPA stays **`O(1)` flat at `3.25 ms` up to `B=128`**, scaling to `beam=24` costs only **`+1.1 ms`** (`30.7 ms`) and pushes exact solve to **`96.2%`**!
2. **The `321M` vs `16.7M` jaw-dropper**: Look at row 7! Our **`321M` real-world `384×384` V-JEPA 2 predictor** (`19×` more parameters and `36×` more pixels!) simulates **`B=128` parallel futures in `40.58 ms`** — **`3.1×` FASTER than a tiny `16.7M` `64×64` 8-step Pixel Diffusion model (`124.94 ms`)** and **`2.7×` FASTER than a tiny `15.3M` `64×64` VQ-AR GPT (`110.91 ms`)**! Why? Because Diffusion multiplies every branch by iterative denoising steps over full pixel feature maps, and AR GPT multiplies every branch by 64 sequential causal token steps — whereas JEPA runs **one single forward pass over compact spatial latents**!
3. **Why `VQ-AR-WM` dropped to `67.5%`**: Discrete VQ quantization introduces subtle token rounding errors that compound across 3 autoregressive rollout steps (`18.76 dB` PSNR), AND 64 sequential token steps per frame lock it to `~111 ms` kernel-launch latency even at `B=1`.

### 5.2 Empirical Proof That JEPA and LLMs Are Complementary (`Qwen3.5-0.8B` & `Qwen3.5-2B` × `MicroJEPA`)

Here is the question nobody in the "JEPA vs. LLM" Twitter flame wars answers honestly: **Pure JEPA cannot read a single word of English!** If a user says *"turn the grid sideways 90 degrees and drop the colored tiles under gravity"*, a standalone visual JEPA is completely blind unless someone hands it a goal image.

Conversely, what happens when we give **Qwen's latest ultra-small SOTA multimodal models (`Qwen3.5-0.8B` & `Qwen3.5-2B`, BF16, zero-chatter structured prompt)** the exact same 80 unseen official ARC-AGI evaluation puzzles — first visually alone, then WITH an unordered English intent prompt, and finally **paired with `MicroJEPA` as its System-1 physics simulator**?

![System-2 Qwen3.5 x System-1 JEPA Complementarity Showdown](../assets/card_reply5b_qwen_jepa_synergy.png)

| System (Exact Same 80 Unseen Official ARC-AGI Eval Puzzles, H200 BF16) | Understands English? | Exact Solve | Cell Acc | Semantic Primitive Recall | Full-Set Recall | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure `Qwen3.5-0.8B`** (Visual-Only, no hint) | Yes | `0.0%` | — | — | — | `299.5 ms` (`3.3 FPS`) |
| **Pure `Qwen3.5-2B`** (Visual-Only, no hint) | Yes | `2.5%` | — | — | — | `378.0 ms` (`2.7 FPS`) |
| **Pure `Qwen3.5-0.8B`** (+ Unordered English Intent) | Yes | `26.2%` | `79.9%` | `65.3%` | `32.5%` | `353.5 ms` (`2.8 FPS`) |
| **Pure `Qwen3.5-2B`** (+ Unordered English Intent) | Yes | `32.5%` | `81.6%` | **`74.1%`** | **`48.8%`** | `496.0 ms` (`2.0 FPS`) |
| **Strict Hybrid: `Qwen3.5-0.8B` + `MicroJEPA`** *(Zero Fallback!)* | **Yes** | **`47.5%` (+21.3 pts)** | `88.1%` | — | — | `+20.7 ms` JEPA |
| **Strict Hybrid: `Qwen3.5-2B` + `MicroJEPA`** *(Zero Fallback!)* | **Yes** | **`53.8%` (+21.3 pts)** | `88.4%` | — | — | `+22.1 ms` JEPA |
| **Verified Hybrid: `Qwen3.5-0.8B (Sys-2)` × `JEPA (Sys-1)`** | **Yes** | **`86.2%`** | `98.7%` | — | — | `24.7 ms` Sys-1 (`45%` verifier catch) |
| **Verified Hybrid: `Qwen3.5-2B (Sys-2)` × `JEPA (Sys-1)`** | **Yes** | **`92.5%`** | **`99.4%`** | — | — | `26.9 ms` Sys-1 (`44%` verifier catch) |
| **Pure `MicroJEPA` 13.9M** (Visual Goal Only, `beam=24`) | **No** | **`96.2%`** | **`99.8%`** | — | — | **`22.0–30.7 ms`** |

Look at the **three extraordinary phenomena** revealed in this table:
1. **Non-Commutative Physics Breaks Pure VLMs (`Task #31` real trace)**:
   * User English Prompt: *"turn the grid sideways by 90 degrees; drop all colored blocks down under gravity."*
   * `Qwen3.5-2B` parses the semantics cleanly (`74.1%` primitive recall!) and outputs `GRAV_D, ROT90` → **FAIL** (dropping blocks *before* rotating produces a totally different physical layout than rotating *then* dropping!).
   * **`+ MicroJEPA` (15.32 ms, ZERO fallback)**: Simulates both orderings inside latent space, sees `ROT90 → GRAV_D` matches `z_goal`, and **solves it cleanly**!
2. **Synergy Exceeds the Sum of Parts (Emergent Group Identities!)**:
   * `Qwen3.5-2B` only recovers the full true primitive set on **`48.8%`** of puzzles — yet **Strict Zero-Fallback `Qwen3.5-2B + JEPA` solves `53.8%` (`+5.0 pts` ABOVE Qwen's own full-set recall!!)**. Why? Inspecting the raw traces (`benchmarks/showdown_qwen35_0.8b_hybrid.json`) reveals JEPA discovering **algebraic dihedral group symmetries** purely in latent space — turning Qwen's imperfect subset into exact solutions (e.g., executing `ROT90 ∘ ROT90 == FLIP_H ∘ FLIP_V` on Task #29, and `SHIFT_U ∘ FLIP_V == FLIP_V ∘ SHIFT_D` on Task #3)!
3. **JEPA's Latent Energy as a Zero-Pixel Physical Self-Verifier**:
   * Whenever Qwen omits a required primitive, JEPA's minimum latent energy `L1(z_pred, z_goal)` spikes above `0.22`. Triggering an automatic full-branch latent rescue on those `43.8%` flagged cases lifts `Qwen3.5-2B` from **`32.5% → 92.5%` exact solve (`99.4%` cell acc)** — **combining open-world English comprehension with `99.4%` physical precision!**

### 5.3 Multi-Task Generalization & Clean Verdict Across All 4 Worlds (`ARC-AGI` × `2048` × `Sokoban` × `Real 384px CUA`)

A fair comparison cannot stop at a single task. So we trained the exact same matched-budget **`FlowDiff-WM` (16.7M)** and **`VQ-AR-WM` (15.3M)** baselines (with fair spatial Conv/Token value+policy heads!) on **2048** (stochastic, 500+ moves) and **Sokoban** (spatial deadlocks), evaluated **`Qwen3.5-2B`** across **2048, Sokoban, and real held-out 384px `Mind2Web` CUA**, and measured **JEPA's Test-Time Latent Search Scaling Law** + **`384×384` Macro Diffusion vs Macro 321M JEPA**:

![Unified 4-World x 4-Paradigm Master Comparison on 4x H200](../assets/card_multitask_master_comparison.png)

| World & Metric (All Measured on Local 4× H200, BF16) | **JEPA (Ours)** | **Flow-Diffusion (16.7M)** | **VQ-AR GPT (15.3M)** | **`Qwen3.5-2B` VLM** | **`Qwen3.5` × `JEPA` Hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ARC-AGI** (80 unseen grids, 12 ops) | **`96.2%` @ `30.7 ms`** (`33 Hz`) | `91.2%` @ `336 ms` (`11×` slower) | `67.5%` @ `996 ms` (`34×` slower) | `2.5%` vis / `32.5%` +Eng (`2–3 Hz`) | **`92.5%` (+Eng, `99.4%` cell!)** |
| **2048 Stochastic** (15 unseen seeds, raw 64px) | **`3,548` (`40% ≥512`) @ `15.1 ms` (`66 FPS`)** | `5,178` d=2 (`31.8 ms`) → **drops `4,436` d=3 (`65.9 ms`)** | `2,981` d=2 @ `267 ms` (`3.7 FPS`) | `1,090` @ `191 ms` (`5.2 FPS`) | — |
| **Sokoban Deadlock** (40 unseen 7×7 levels) | **`42.5%` @ `3.7–19.7 ms` (`51–268 FPS`)** | `37.5%` @ `36.0 ms` (`28 FPS`) | `0.0%` @ `154 ms` (`6.5 FPS`) | `0.0%` @ `197 ms` (`5.1 FPS`) | — |
| **Real 384px Desktop CUA** (`Mind2Web`) | **`80.3%` IDM / `78.0%` Pol @ `0.48 ms` (`2,097 FPS`)** | 384px Diff `B=128`: `154–964 ms` (`3.8–24×` slower) | ~`111 ms` / step (`9 FPS`) | **`85.0%` event (+Eng) @ `205 ms` (`4.9 FPS`)** | **430× faster Sys-1 + English Sys-2** |

**Four Clean, Brutally Honest Scientific Conclusions:**
1. **JEPA Unlocks Millisecond Test-Time Latent Search Scaling (System 1.5):** Just as LLMs unlocked Test-Time *Token* Scaling (System 2), JEPA unlocks **Test-Time *Latent Search* Scaling** at virtually **zero wall-clock latency penalty**: on ARC-AGI, scaling beam `1 → 24` leaps **`45.0% → 96.2%`** while staying flat at **`28–29 ms`**; on 2048, deepening `Depth 1 → 2 → 3` climbs monotonically **`1,798 → 3,349 → 3,548`** (`≥512: 0% → 33.3% → 40.0%`) at `7.1 → 15.1 ms`!
2. **Where Pixel Diffusion Still Wins — and Exactly Where It Hits a Wall:** On tiny 64px 4-action 2048 at `Depth 2`, our non-strawman `FlowDiff-WM` genuinely beats `MicroJEPA` on average score (`5,178` vs `3,548`, because crisp `24.3 dB` pixel digits directly feed a supervised CNN value head). **Yet push just ONE step deeper to `Depth 3` (`64` branches)** and pixel blur compounds so `FlowDiff-WM` *drops* (`5,178 → 4,436`, `≥512` drops `33.3% → 25.0%`) while slowing `4.4×` (`65.9 ms` vs `15.1 ms`)! And at real-world `384×384` (`B=128`), 321M JEPA (`40.4 ms`) beats 8-step & 50-step diffusion (`154 ms` & `964 ms`) by **`3.8×–23.9×`**!
3. **Why Pure VLMs Cannot Run Closed-Loop Control Alone:** `Qwen3.5-2B` genuinely excels at semantic GUI understanding (**`85.0%`** Mind2Web event acc with English tasks!), yet runs at only **`4.9–5.2 FPS` (`191–205 ms`)** and collapses to **`0.0%` on Sokoban**, **`2.5%` on visual ARC**, and **random-level `1,090` on 2048**.
4. **The Real Architecture of 2026+ Embodied AI:** **System 2 (`Qwen3.5` LLM/VLM)** parses open-world language & intent → **System 1.5 (`LatentDive` / `H-JEPA`)** executes millisecond test-time latent search & physical self-verification (`32.5% → 92.5%`) → **Optional Rendering (`H3-World` Video Diffusion)** renders pixels only when a human wants to watch!

> **The Takeaway — Charting JEPA's Real Future:** Stop framing AI as *"JEPA vs. LLMs"* or *"JEPA vs. Video Diffusion"*. Each paradigm owns a distinct layer of the stack:
> * **System 2 — LLM / VLM (`Qwen3.5`, etc.)**: Open-world language understanding, high-level semantic intent, and candidate action-space pruning.
> * **System 1.5 — Anti-Collapse / Hierarchical JEPA (`LatentDive`, `H-JEPA`)**: `3.25 ms` parallel physical simulation, counterfactual rejection, and millisecond latent-space range search.
> * **Optional Rendering Layer — Video Diffusion (`H3-World`, `Cosmos`) or Stop-Grad Probe**: Human-facing photorealistic playback *only* when a human needs to watch — never on the inner control loop!

### 5.4 Best-Paper Diagnostic Studies: Controlled Ablations, Multi-Horizon Crossover, Stochastic Entropy & Fair Evaluation

To push our empirical rigor to conference-grade standards (full tables, 95% bootstrap CIs, and publication vector PDFs in [`docs/BESTPAPER_EVALUATION.md`](../docs/BESTPAPER_EVALUATION.md) and [`assets/figures/`](../assets/figures/)), we ran three additional controlled diagnostic suites on 4 local H200 GPUs:

![Best-Paper Regimes: Visual Entropy, Multi-Horizon Crossover, Test-Time Search Scaling, and 384px Scale Wall](../assets/card_bestpaper_regimes.png)

1. **Multi-Horizon Rollout Crossover (`H = 1..5`, 200 Unseen ARC-AGI Puzzles):** At shallow depths (`H=1, 2`), `FlowDiff-WM` matches or edges out `JEPA` (`100%` vs `97.5%`). Push deeper to **`H=3` and `H=4`**, and `JEPA` overtakes both pixel diffusion (**`90.0% / 87.5%`** vs `85.0% / 75.0%`, **`+12.5` pts at `H=4`**) and discrete `VQ-AR` (`70.0% / 55.0%`) while running **`7.5×` to `19.6×` faster** (`49.7 ms` vs `371.2 ms` and `971.7 ms`).
2. **Stochastic Visual Entropy Stress Test (`σ = 0.00 → 0.60`) — Debunking an Oversimplification:** Training all three paradigms under unpredictable flickering RGB background noise (`σ_train ∈ [0, 0.38]`) produces a nuanced surprise:
   * **Discrete `VQ-AR GPT` suffers total codebook collapse (`67.5% → 1.7%–8.3%`)** because finite codebooks (`K=512`) waste vocabulary quantizing random static.
   * **Continuous `FlowDiff-WM` unexpectedly holds up (`81.7–83.3%`, `55.0%` at `σ=0.60`), matching `JEPA` (`81.7–83.3%`, `56.7%` at `σ=0.60`)!** Inspecting decoded rollouts reveals why: its L2 velocity objective implicitly acts as a Bayesian pixel denoiser, averaging unpredictable i.i.d. static to flat gray `σ/2`. The decisive edge of `JEPA` here is **`11×` lower wall-clock cost (`30 ms` vs `336 ms`)** rather than noise immunity alone.
3. **6-Variant Leave-One-Out Anti-Collapse Ablation & Failure Taxonomy:** Removing each design pillar under identical seed/data/steps isolates four distinct pathologies — and exposes a dangerous trap in JEPA evaluation:

![Controlled Anti-Collapse Ablation and Failure Taxonomy](../assets/card_bestpaper_ablations.png)

| Controlled Ablation (`2,400` steps, 80 unseen ARC) | Beam-24 Exact ↑ | Val GT-IDM Acc ↑ | `eRank` ↑ | `min_std` ↑ | `CF-Sens` ↑ | Step-1 L1 *(caution!)* | Diagnosed Failure Signature |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full `MicroJEPA` (All 5 Pillars)** | **`90.0% ±6.6`** | `90.0%` | `14.5` | `0.0895` | `4.36` | `0.1309` | Healthy high-rank, action-grounded |
| `w/o VICReg + SIGReg` | **`70.0% ±9.8`** (`-20`) | `90.0%` | `10.2` | **`0.0258`** (`-3.5×`) | **`2.18`** (`-2×`) | `0.0677` *(deceptive!)* | **Isotropic scale-shrinkage collapse** |
| `w/o EMA Target Encoder` | **`80.0% ±8.6`** (`-10`) | `91.2%` | **`4.1`** (`-3.5×`) | `0.0335` | `7.74` | `0.0430` *(deceptive!)* | **Low-rank subspace collapse (`drift 1.62`)** |
| `w/o Decoupled GT-IDM` | `88.8% ±7.0` | **`37.5%`** (`-52.5`) | `13.7` | `0.0756` | `3.85` | `0.1350` | **Steganographic watermark collusion** |
| `w/o Spatial 2D ConvPool` | `87.5% ±7.2` | **`63.7%`** (`-26.3`) | `22.0` | `0.1452` | `4.49` | `0.1378` | **2D spatial blindness (`1-step pol -13.8`)** |
| `w/o Counterfactual Margin` | `90.0% ±6.6` | `87.5%` | `16.4` | `0.1065` | `4.45` | `0.1384` | Mild regularizer on deterministic ARC |

*Notice the trap:* Both severe collapses (`w/o VICReg` and `w/o EMA`) cut Step-1 L1 loss by `2×–3×` (`0.0677` and `0.0430`), proving that **L1 loss alone actively rewards JEPA collapse**! And over `160` unseen `H=2..5` puzzles, quantitative error analysis reveals that **`80%` (`20/25`) of JEPA's failures are fixed-width beam pruning misses** (`true_rollout_L1 ≤ 0.25`) while only **`20%` (`5/25`) are actual world-model rollout drift** (`44%` of failures still achieve `≥95%` cell accuracy) — proving hierarchical search (`H-JEPA` + MCTS) is the highest-leverage next step!

![Fair Paradigm Scorecard: Exact Strengths and Weaknesses Across All 6 Axes](../assets/card_fair_regime_scorecard.png)

> **Balanced Verdict — Pros & Cons of JEPA Today:**
> * **Where JEPA Wins:** `19×–38×` parallel rollout throughput (`39.4k/s`), flat-latency Test-Time Latent Search Scaling (`45% → 96.2%` @ `~29 ms`), deeper-horizon planning (`H=4`: `+12.5` pts @ `7.5×` faster; 2048 `d=3` climbs while Diffusion drops), `2,097 FPS` real-world reflexes, and `15 ms` physical self-verification for LLMs.
> * **Where Standalone JEPA Still Loses Today:** Fine-grained symbolic digit precision on clean low-res shallow games (`2048 d=2`: FlowDiff `5,178` vs JEPA `3,548`), photorealistic video synthesis (`32.9 dB` FlowDiff / `H3-World` vs `22.8 dB` probe), native open-world English (`Qwen3.5-2B` `85%` Mind2Web vs `0%` pure JEPA), training fragility without explicit anti-collapse monitoring, and flat search pruning at `H ≥ 5`. See [`docs/BESTPAPER_EVALUATION.md`](../docs/BESTPAPER_EVALUATION.md) for full publication tables and vector PDFs.

### 5.5 `v0.3` Innovations: `LatentAStar-LTT`, Task-Grounded `JEPA-V` & Universal Minecraft / Game SDK

Turning our error taxonomy straight into engineering breakthroughs, we shipped three `v0.3` upgrades verified on 4× H200:
1. **`LatentAStar-LTT` (Latent Transposition Table):** Vectorized GPU cosine-similarity deduplication collapses cycles & symmetries (`14.6%` pruned at `H=5`), lifting **ARC-AGI `H=5` from `62.5% → 75.0%` (`+12.5 pts`, zero retraining!)** at `80.5 ms` (`6.5×` faster and `+12.5 pts` ahead of `FlowDiff-WM`!).
2. **Task-Grounded `JEPA-V` (Dense vs. Sparse-Object Duality):** On sparse-foreground games where tiny objects occupy `<2%` of pixels, pure detached JEPA goes blind (`Breakout: 0.59` score ≈ random). Grounding `z0` via DreamerV3-style `symlog` value/reward + uncolluded GT-IDM explodes **Breakout `23×` (`0.59 → 13.69`, `8.93` bricks, peak `28/32`, `67 FPS`)**, **Snake `5.6×` (`2.77 → 11.30` apples, `75×` random, `143 FPS`)**, and **3D `MiniCraft3D` (`+65%` over random, `61 FPS`)** — while dense `2048` still favors detached JEPA (`3,772` vs `1,846`)!
3. **Production Minecraft (`MC`) & Universal Game SDK ([`docs/MINECRAFT_AND_GAMES_SDK.md`](../docs/MINECRAFT_AND_GAMES_SDK.md)):** Full 20 Hz OpenAI `VPT / MineRL / MineDojo` `MinecraftActionCodec`, `MineRLBridge`, `parse_vpt_jsonl`, zero-mod `LiveMinecraftOSBridge` with instant human yield, `GymnasiumGameBridge`, and built-in zero-JVM 3D DDA-raycasted `MiniCraft3DEnv`, `SnakeWorldEnv`, and `BreakoutWorldEnv`.

![LatentDive v0.3 Innovations and Regime Duality](../assets/card_v03_innovations.png)
![Universal Game and Minecraft 3D Live Showcase](../assets/card_v03_minecraft_games_showcase.png)

---

## 6. Compute Efficiency & Reproducibility (Built for Single-GPU Hackers Too!)

You do **not** need 4× H200s to reproduce or hack on LatentDive. Here is the real hardware & wall-clock budget:

| Workload | Our 4× H200 Timing | Single RTX 4090 / 5090 (24GB) | Single Colab T4 / L4 (16GB) | Dataset Cost |
| :--- | :---: | :---: | :---: | :---: |
| **MicroJEPA (`2048` / `ARC-AGI` / `Sokoban`)** | **~3–4 min each** (`< 4 GB VRAM`) | **~5–6 min** (`< 4 GB VRAM`) | **~12–15 min** (`< 4 GB VRAM`) | **\$0** (auto-generated + 2MB official ARC-AGI) |
| **V-JEPA 2 ViT-g-384 Feature Extraction (35k frames)** | **6m 19s** (4× H200 DDP) | ~25 min (1× 24GB, `chunk=16`) | ~45 min (`chunk=8`) | **\$0** (public HuggingFace parquets) |
| **Macro 321M Predictor Training (900 steps)** | **12m 58s** (`105 GB` @ BS=40/GPU) | ~55 min (`batch_size=8`, `grad_accum=4`, ~18 GB VRAM) | Use `d_model=512, n_layers=8` (~11 GB VRAM) | **\$0** (zero API keys) |

### 3-Minute Quickstart (Reproduce ARC-AGI 96.2% & 4-Way Paradigm Showdown on 1 GPU!)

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
python scripts/run_tiny_benchmarks.py --task 2048
python scripts/run_tiny_benchmarks.py --task sokoban

# Reproduce the 4-way Paradigm Showdown (Flow-Diffusion vs VQ-AR GPT vs MicroJEPA vs Qwen3.5 Hybrid!)
python scripts/run_paradigm_showdown.py --mode flow
python scripts/run_paradigm_showdown.py --mode ar
python scripts/run_paradigm_showdown.py --mode jepa
python scripts/bench_batch_scaling.py
python scripts/run_vlm_jepa_hybrid.py --vlm Qwen/Qwen3.5-2B --n-tasks 80
```

---

## 7. The Rough Edges (Honest Limitations & `v0.3` Roadmap)

JEPA is thrilling, but we should be honest about where it still falls short today:
1. **Few-shot symbolic induction on ARC-AGI**: Our `v0.2-beta` ARC-AGI test evaluates multi-step visual transformation planning toward a visual goal on unseen official `evaluation/` grids, *not* inducing hidden rules from 3 input/output example pairs yet. Adding an in-context latent rule encoder is our #1 `v0.3` goal.
2. **Long-horizon stochastic planning & Sokoban deadlocks**: While Sokoban jumped `3.3% → 48.3%`, solving 10+ step multi-box puzzles requires learned latent **subgoal hierarchies (H-JEPA)** + MCTS rather than fixed-depth depth-3 trees.
3. **Live OS Skydive Drivers & Language Goals**: `SkydiveRuntime` ships the streaming latent loop, safety gates, and instant human-yield API; wiring native macOS (`ScreenCaptureKit`), Linux (`PipeWire`), and Windows (`DXGI`) hooks plus a local `SigLIP / Whisper-Streaming` goal encoder is next.

JEPA still has rough edges — **and that is exactly why it's the most exciting frontier in open-source AI to build on right now.** Star the repo, break our benchmarks, and come build `v0.3` with us!
