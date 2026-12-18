# LatentDive Architecture (`v0.3.0`)

**LatentDive** is a **reproducible, honest JEPA-for-Control science bench & millisecond latent search engine** — designed to answer two questions empirically:
1. **Pillar 1 — Why JEPA?** *(Where does JEPA win on speed, search scaling, and VLM complementarity?)*
2. **Pillar 2 — How to Build Next-Gen JEPA?** *(What causes collapse, dense-vs-sparse duality, stochastic drift, POMDP blindness, and deadlocks — and which fixes work?)*

## Two-Scale System Overview

LatentDive ships two clean, action-conditioned JEPA architectures sharing the same anti-collapse principles:

```mermaid
flowchart LR
    subgraph Macro["Macro 321.1M (Real 384px Probe Suites)"]
        A["RGB Stream x_t (384px)<br/>LIBERO / ViZDoom / Mind2Web+AC"] --> B["CUA Cursor Ring<br/>(Desktop/Mobile only)"]
        B --> C["Frozen V-JEPA 2 ViT-g<br/>Causal [x_t, x_t] Tubelet"]
        C --> D["Spatial Grid z_t<br/>(12×12×1408)"]
        E["Unified Action Adapter<br/>ROBO 7-DoF | GAME 9-DoF+18cls | CUA"] --> F["321.1M Causal Predictor<br/>QK-Norm + tanh AdaLN + KV-Cache"]
        D --> F
        F --> G["KV-Cached Latent MPPI<br/>(K=128 Parallel Rollouts)"]
        D --> H["Decoupled GT-IDM Head<br/>(z_t, z_{t+1}) → â_t"]
        D --> I["Reactive Policy Head<br/>~2,090 FPS (0.48 ms)"]
    end
```

```mermaid
flowchart LR
    subgraph Micro["Micro 13.9M (100% From-Scratch 64px Closed-Loop Probes)"]
        M1["Raw 64×64 RGB"] --> M2["2D ConvPool Encoder<br/>(No Pretrained Weights)"]
        M2 --> M3["Spatial Latent z_t<br/>+ EMA Target z_t^tgt"]
        M3 --> M4["Action Predictor<br/>(VICReg + SIGReg + CF-Margin)"]
        M4 --> M5["Zero-Sync GPU Search<br/>LatentAStar-LTT / Expectimax"]
        M3 --> M6["Optional Task-Grounded<br/>symlog V/R Heads (JEPA-V)"]
    end
```

> [!NOTE]
> **Training Provenance (`0% Full SFT`):** Micro models (`MicroJEPA`, `JEPA-V`, `FlowDiff-WM`, `VQ-AR`) are **100% from scratch**. Macro `321.1M` uses a **frozen** `facebook/vjepa2-vitg-fpc64-384` encoder (`0` params tuned) with a **from-scratch** predictor. `Qwen3.5-0.8B/2B` baselines are currently **pretrained zero-shot** (`S-06` LoRA-SFT is queued).

## Core Engineering Mechanisms (`v0.2` → `v0.3`)

### 1. Strictly Causal Per-Frame Encoding (Zero Future Leakage)
Standard video ViTs (`tubelet_size=2`) leak future frames via bidirectional temporal attention if fed full clips. `VJEPA2SpatialEncoder.encode_frames_causal()` encodes each frame independently as `[x_t, x_t]`, guaranteeing **zero future leakage** and **1:1 parity with real-time streaming**.

### 2. Spatial Patch Preservation + CUA Cursor-Ring Augmentation
Global average pooling erases small moving objects (buttons, cursors, Snake apples, Breakout ball). Both Macro (`12×12` tokens) and Micro (`8×8` spatial ConvPool) preserve spatial structure. Removing `Spatial 2D ConvPool` collapses `Val GT-IDM` by **`-26.3 pts`** (`90.0% → 63.7%`).

### 3. The 4-Pillar Anti-Collapse Suite (`v0.2` — Replacing Naive Coupled IDM)
Earlier `v0.1` experiments fed **predicted** latents `ẑ_{t+1}` into an IDM head, allowing steganographic action-watermark collusion and causing BF16 rollout explosion (`NaN` at Step 475). **Current `v0.2/v0.3` decouples IDM strictly onto ground-truth `(z_t, z_{t+1})` pairs**:

1. **Stability Bounds:** `QK-Norm` + `tanh`-bounded `AdaLN` + hypersphere normalization → zero `NaN` over 900+ steps.
2. **Decoupled Ground-Truth IDM:** Trained on `(z_t, sg(z_{t+1})) → â_t`, preventing watermark shortcuts. Removing decoupling collapses `Val GT-IDM` from **`90.0% → 37.5%` (`-52.5 pts`)**.
3. **Variance & Subspace Regularizers (`VICReg + SIGReg + EMA Target`):** Removing `VICReg+SIGReg` drops ARC-Ops Beam-24 by **`-20.0 pts`** (`min_std -3.5×`); removing `EMA Target` drops effective rank from **`14.5 → 4.1` (`-3.5×`)**. Crucially, *both collapses lower Step-1 L1 loss `2×–3×`*, proving L1 alone hides collapse!
4. **Delta-Vector Cosine + Counterfactual Action Margin:** Penalizes copying `z_t` on static-background tasks and forces divergent predictions for `a_actual` vs. `a_counterfactual`.

### 4. `v0.3` Upgrades: `LatentAStar-LTT` & Task-Grounded `JEPA-V`
- **`LatentAStar-LTT`** (`latentdive/models/micro_jepa.py`): Zero-retraining, zero-sync vectorized GPU transposition table (`torch.triu(sim_mat > dedup_cos, diagonal=1).any(dim=0)`). Collapses duplicate latent states (`14.6%` pruned at `H=5`), lifting **Goal-Conditioned ARC-Ops `H=5` from `62.5% → 75.0%` (`+12.5 pts`)** and speeding up `H=1` by `5.4×`.
- **Task-Grounded `JEPA-V` vs. Detached JEPA Regime Duality:**
  - *Detached (`task_grounded=False`)* excels on **dense-state** worlds (`2048`: `3,772` vs `1,846`; `ARC-Ops`: `96.2%`).
  - *Task-Grounded `JEPA-V` (`task_grounded=True`, DreamerV3 `symlog` V/R + uncolluded GT-IDM)* fixes small-object blindness in **sparse-foreground** games (`Breakout`: `0.59 → 13.69` [`23×`], `Snake`: `6.52 → 36.26` [`5.6×`], `MiniCraft3D`: `-0.40 → 2.61`).

## Probe Suites vs. Downstream Community Tracks

| Layer | Examples | Implementation Status |
| :--- | :--- | :--- |
| **Core Science Bench (Verified)** | `Goal-Conditioned ARC-Ops`, `2048`, `Sokoban`, `Snake`, `Breakout`, `MiniCraft3D`, offline held-out `LIBERO`/`ViZDoom`/`Mind2Web+AC` | Reproducible closed-loop pixel probes & offline held-out 384px evaluations (`benchmarks/*.json`) |
| **Downstream Plugin Tracks (Community)** | `LiveMinecraftOSBridge` / `MineRLBridge` / `SkydiveRuntime` (OS screen capture & input injection) | Protocol codecs & dry-run human-yield safety hooks implemented & unit-tested; **real OS / JVM loops are NOT shipped yet** |
