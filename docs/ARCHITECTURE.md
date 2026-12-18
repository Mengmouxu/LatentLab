# LatentDive Architecture Deep Dive

**LatentDive** asks a simple question: *Instead of throwing a giant cloud autoregressive VLM at raw video pixels to build Skydive-style real-time control, what happens if we do action-conditioned planning and control directly inside **V-JEPA 2 spatial latent space**?*

## System Overview

```mermaid
flowchart LR
    A["Raw RGB Stream<br/>(Desktop / Game / Robot)"] --> B["CUA Cursor-Ring<br/>Augmentation"]
    B --> C["Frozen V-JEPA 2 ViT-g (384px)<br/>Strictly Causal [x_t, x_t] Tubelet"]
    C --> D["Spatial Latent Grid<br/>z_t ∈ R^(12×12×1408)"]
    E["Unified Embodiment Adapter<br/>ROBO 7-DoF | GAME 9-DoF+Cls | CUA (x,y)+Event+Key"] --> F["LatentDive Predictor<br/>316M AdaLN-Zero Causal Transformer<br/>(with KV-Cache)"]
    D --> F
    F --> G["Multi-Step Rollout ẑ_(t+1..t+H)<br/>GPU-Parallel Latent MPPI"]
    F --> H["Anti-Collapse IDM Head<br/>(z_t, ẑ_(t+1)) → â_t"]
    D --> I["Reactive Policy Head<br/>1000+ FPS Real-Time Control"]
```

## Four Engineering Choices That Make JEPA Actually Work on CUA, Gaming & Robotics

### 1. Strictly Causal Per-Frame V-JEPA 2 Encoding (Zero Future Leakage)
Standard video ViTs (`tubelet_size=2`) use bidirectional temporal attention across an entire video clip, which leaks future frame information into earlier tokens if you encode an episode all at once.  
Following the causal world-modeling principle of V-JEPA 2-AC, `VJEPA2SpatialEncoder.encode_frames_causal()` encodes each frame independently as a `[x_t, x_t]` tubelet. This guarantees **zero future leakage during training** and **1:1 parity with real-time single-frame streaming inference**.

### 2. Spatial Patch Preservation + CUA Cursor-Ring Augmentation
Global average pooling destroys fine-grained desktop interactions (a 12px close button or moving cursor vanishes). LatentDive preserves a `12×12` spatial grid (`144` patch tokens per frame) pooled gently from V-JEPA 2's `24×24` 384px feature map, and draws a high-contrast cursor ring on CUA inputs before encoding so the ViT patch grid locks cleanly onto cursor movement and UI state transitions.

### 3. Anti-Collapse Inverse Dynamics (IDM) Auxiliary Objective
In desktop GUIs and tabletop robotics, 85–95% of pixels remain static between consecutive frames. A pure L1 latent predictor can cheat by copying `z_t`. LatentDive trains jointly with four losses:

$$\mathcal{L} = \mathcal{L}_{\text{1-step}}(\hat{z}_{t+1}, \text{sg}(z_{t+1})) + 0.5 \mathcal{L}_{\text{rollout}}(\hat{z}_{t+1:t+H}^{\text{ar}}, \text{sg}(z_{t+1:t+H})) + 0.35 \mathcal{L}_{\text{IDM}}(a_t, \hat{a}_t) + 0.5 \mathcal{L}_{\text{policy}}(a_t, \pi(z_t, z_{\text{goal}}))$$

Backpropagating $\mathcal{L}_{\text{IDM}}$ through the predicted latent $\hat{z}_{t+1}$ forces the world model to encode **actionable state changes** (button highlights, menu popups, crosshair aim, end-effector pose).

### 4. KV-Cached Latent MPPI + Dual-Speed Execution
- **Reactive Policy Mode (`< 1 ms` on H200)**: Goal-conditioned policy head operating on cached spatial latents for ultra-high-FPS Gaming and continuous cursor tracking.
- **Latent MPPI Planning Mode (KV-Cache)**: Prefills the context frames `z_{0:T_ctx}` **once**, then evaluates $K=128$ parallel candidate action trajectories over horizon $H$ with $O(1)$ incremental KV decoding.
