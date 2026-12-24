# Living Blueprint: *Explore RL in Latent Space* — How to Build It Step-by-Step, Hidden Traps & Techniques Worth Mining

> **Document Status:** Living Research & Blog Plan (`v0.3`, 2026-12-24).  
> **Core Editorial Angle:** A practical, mathematically honest **step-by-step build guide** showing how to build Latent RL from a broken 4% prototype to a verified multi-domain system—cataloging every silent trap encountered along the way (including [LatentLab Issue #1](https://github.com/WayneJin0918/LatentLab/issues/1)), how to audit whether latent space is actually reasoning, and which high-leverage techniques are worth mining next.  
> **Operating Rule:** Living document—updated continuously as Phase 0–4 datasets, ablations, and the upcoming **Robotics (`robo`)** experiments produce new evidence (including refutations).

---

## 1. The 7-Step Build Arc (Blog Spine)

Instead of an abstract taxonomy, the blog follows the **exact chronological & engineering ladder** of building Latent RL from scratch—each step introducing **(A) what looks obvious on paper**, **(B) the exact silent trap in real logs**, **(C) the mathematical/systems fix**, and **(D) the ablation proof**:

### Step 0 · Starting From Scratch: Why Naive Latent-GRPO Fails Silently at 4%
- **Naive attempt:** Take a pretrained continuous-embedding model (`LeT-1.4B` with native `DINOv3` + `32k` vMF head), roll out $K$ continuous thought vectors $z_k = \text{norm}(h_{k-1} + \sigma \epsilon)$, plug into standard GRPO.
- **Silent failure in real logs (`ab1–ab6`, 15.4k rollouts):** `Pass@8` jumps `+8%–10%` (`13% → 22%`) in 30 steps while greedy `Pass@1` stays flat at **`2.5%–5.8%`** across all 6 arms.
- **Takeaway:** In Latent RL, **you can get healthy-looking reward/Pass@8 curves while the latent thoughts themselves are completely dead.**

### Step 1 · Cold-Start Initialization: You Can't RL-Bootstrap a Blank Continuous Manifold
- **Trap 1A (Detached answer-only SFT):** Detaching `thought_embeds` during SFT forces 1-step mental guessing (`Step 0 P@1 = 4–5%`, `act_grp = 2–5/16` dead groups).
- **Fix (2-Phase CoT-to-Latent + CODI Self-Distillation):**
  - Phase 1: Explicit CoT SFT activates base reasoning priors;
  - Phase 2: Differentiable KV-cached $K$-step latent unrolling + cosine alignment of student `\nAnswer:` hidden state to teacher-CoT hidden state (`Step 0` jumps `5.0% → 18.7%–26.2%`, active groups `25% → 95%`).
- **Trap 1B (Exposure-Bias Overfit in Token-CoT Phase 2 — Self-Audit Catch!):** Running Phase 2 teacher-forcing on full gold CoT drove `mm_token_grpo_cot24`'s `ans_ce` to `0.0000`, overfitting to gold CoT prefixes and hurting test-time self-generated CoT. *(Directly fixed in Phase 0 fairness audit!)*

### Step 2 · Policy Geometry & Exact KL in $\mathbb{R}^D$ (The Issue #1 Deep Dive)
Why continuous policy gradients break in 3 subtle ways that discrete categorical RL never sees:
- **Trap 2A ($1/D$ Gradient Starvation):** Averaging Gaussian MSE over $D=2048$ shrinks latent gradients by `20×–50×` relative to text readout (`ab4`: `kl_lat = 0.0295` vs `kl_txt = 0.7058`, a **24× gap**). RL only tweaks the answer head!
  - *Fix:* Scale concentration to effective degrees of freedom ($\kappa_{\text{eff}} = 128$ on `rms_unit_norm` sphere) → `kl_lat / kl_txt` immediately locks to `0.035 / 0.036` (`1:1`).
- **Trap 2B (Boundary / Projection Bias — Issue #1 #2):** Clamping `raw_a.clamp(-1, 1)` (`LatentLab`) or radially projecting `rms_unit_norm(mu + sigma * eps)` (`LeT`) while scoring under an unclamped Euclidean Gaussian corrupts PPO importance ratios $\exp(\text{new\_lp} - \text{old\_lp})$.
  - *Fix:* `tanh`-squashed Normal with $-\log(1 - a^2)$ Jacobian (`LatentLab` `8755583`); **Orthogonal Tangent-Plane Gaussian + Spherical Exponential Map $\exp_\mu(v)$** (`LeT` Phase 1).
- **Trap 2C (Variance-Blind "Fake KL" — Issue #1 #1):** Penalizing `(mean_cur - mean_ref)^2` gives `KL = 0` even when `log_std` or $\kappa_\theta(h)$ collapses exploration to zero or explodes variance.
  - *Fix:* Exact closed-form diagonal Gaussian KL $\frac{1}{2}\sum\left(\frac{\sigma^2}{\sigma_{\text{ref}}^2} + \frac{(\mu-\mu_{\text{ref}})^2}{\sigma_{\text{ref}}^2} - 1 - \log\frac{\sigma^2}{\sigma_{\text{ref}}^2}\right)$ — verified head-to-head against deliberate `Mean-Only KL` failure mode (`A3` vs `A4`).

### Step 3 · Systems Throughput & Gradient Density (5.4× Speedup + Zero Dead-Group Dilution)
- **Trap 3A (Memory-Bandwidth Starvation):** Serial `B=1 × G=8` loop uses only `8 GB / 143 GB` H200 VRAM (`307s` for 15k rollouts).
- **Trap 3B (Dead-Group Gradient Dilution):** Skipping zero-variance groups while dividing loss by `batch_prompts` shrinks effective step size by **8×** whenever `act_grp = 2/16`.
- **Fix:** Left-padded batched rollout `[B*G, L]` + **KV-cache prefix sharing (`pkv.batch_repeat_interleave(G)`, 8× faster multimodal prefill)** + **DAPO dynamic oversampling** normalized strictly by `tot_active_global` + **2-epoch Clip-Higher (`0.20 / 0.28`)** + `ans_mask` stopping at `\n`.
- **Measured Result:** `250k` text rollouts in `17 min` (5.4× faster), `80k` multimodal `DINOv3` rollouts in `9.5 min` (`100%` 4× H200 util).

### Step 4 · Trust Regions & Grounding: Preventing Collapse (RLVR) vs. Preventing Hallucination (World Models / Robotics)
- **Exact-Verifier RLVR (`LeT`):** Full-param `1.21B` RL (`v2_soft_latent_k8_full`, FP32 master weights) suffered classic **exploration entropy shrinkage** (`kl_lat=0.753`, `Val P@8: 38.0% → 33.7%`, `OOD: 2.9%`). All-24-layer `LoRA r=32` acted as a natural **low-rank trust region** (`Val P@1: 27.0%`, `Val P@8: 37.3% → 48.7%`, `OOD: 6.2% / 18.8%`).
- **Learned World-Model RL (`LatentLab` & `robo` — Issue #1 #4):** With a learned predictor, `KL-Only` still suffers **`99.87%` hallucination trap exploit** (`v17b`), while `Pessimism + Exact KL` drops traps to `0.00%` (`69.27 → 6.21` KL). Remaining trap: **shared-trunk common-mode OOD bias** → closed in Phase 4 via **Independent Multi-Trunk Ensemble + Online `HallucinationCalibrationBuffer` (Dyna loop)**.

### Step 5 · Auditing Latent Space Like a Skeptic (Proving It's Not a Placebo — Issue #1 #3 Spirit)
Because latent vectors are unreadable, every Latent RL result must pass **6 concrete audits**:
1. `K=0` Direct RLVR baseline (proving $K>0$ latent compute buys real accuracy);
2. Un-handicapped `cot_fair` baseline (no Phase-2 overfit, early-stop mask, token-level DAPO, LR sweep);
3. 2×2 Gradient Attribution (`Answer-Only PG` vs `Latent-Only PG` vs `No-CODI-Distill` vs `Full`, mirroring Issue #1 `v16b`);
4. Causal Interventions (`K=0..8` step truncation + `Zero / Random / Cross-Image Swap` placebo tests);
5. Opening the Black Box: **Logit Lens** (is $z_k$ secretly English?) vs **Step-wise Ridge Linear Probes** ($R^2$ for `#circles`, `#squares`, `BFS_dist` across $k=1..8$);
6. **`16×16 DINOv3` Spatial Attention Rollout Heatmaps**: visually watching $z_1 \to z_3 \to z_5 \to z_8$ route around walls on a `5×5 / 6×6` visual maze.

### Step 6 · Where Latent RL Wins vs. Loses (Empirical Modality Boundary Across Text, Vision & Robotics)
- **Pure Symbolic Arithmetic (`LeT-1.4B`):** Explicit `cot32` (`64.3%`, `arith_2step 91.7%`) dominates `soft_k8` (`27.0%`) — discrete ASCII digits are noiseless carry-over registers.
- **Combinatorial Search & Bounded OOD:** `soft_k16` (`30.0%`) and `vmf_k8` (`27.5%`) beat `cot32` (`22.5%`) on `Countdown`; at matched `K=8`, `soft_k8` beats `token_k8` on OOD (`6.2%` vs `3.8%`) & `GSM8K` (`8.0%` vs `4.0%`).
- **Continuous Visual Reasoning (`DINOv3` 2D Diagnostic + Real/3D `CLEVR-Math` & `ChartQA`/`TallyQA`):** Initial 2D run showed complete reversal (`mm_soft_k8 50.0% > mm_vmf_k8 42.9% > mm_token_k8 40.0% > mm_token_cot24 33.8%`, `vis_weighted_sum 81.7%`, `5×5` maze `41.7%`). Phase 0 + Phase 3 will stress-test this against `cot24_fair`, `K=0`, real 3D/natural images, and `LeT-7B`.
- **Embodied Robotics (`robo` — User Track R):** Closed-loop continuous visual obs + continuous 7-DoF motor actions + physical contact — unifying perceptual latent grounding and world-model safety.

### Step 7 · High-Leverage Techniques Worth Mining Next
1. **On-Manifold Subspace Exploration (Killing the 99% Off-Manifold Isotropic Noise Tax):**
   - `vmf_simplex_latent` (continuous convex combinations of Top-$M$ `LeT` vMF codes — 100% on the pretrained manifold);
   - Controllable-subspace exploration (`HA-CALI` in robotics ↔ reasoning-active subspace in LLMs/VLMs).
2. **Depth-Scaled Noise Law ($\sigma \propto 1/\sqrt{K}$)** & **Learnable Per-Step Exploration Scale ($\sigma_\theta(h)$)** (fixing `K=16` drift).
3. **Hybrid Latent-then-Token (`K_lat + K_tok`)**: continuous latent steps for visual/spatial perception & branching, followed by a short discrete register for exact carry-over arithmetic.
4. **Online Dyna World-Model Calibration + Multi-Trunk Uncertainty** for safe embodied Latent RL (`robo` + `LatentLab`).

---

## 2. Dataset Inventory & Construction Plan (CPU-Only, Ready to Build Now)

| Dataset Directory | Domain & Provenance | Splits (Zero-Leakage) | Key Metadata / Purpose | Status |
| :--- | :--- | :--- | :--- | :---: |
| `outputs/latent_rl_data_v2` | Text Math + Countdown + real `openai/gsm8k` | `38,473` train / `300` val / `240` ood | Track 1 & 2 scaled text RLVR | `[x]` Ready |
| `outputs/latent_rl_mm_data` | 2D visual spatial/maze (v1) | `12,000` train / `240` val / `180` ood | Track 3 initial 4-run suite | `[x]` Ready |
| **`outputs/latent_rl_mm_data_v2`** | **2D diagnostic visual + rich probing `meta`** | **`12,000` train / `480` val / `300` ood** | Tighter error bars (`±1.8%`) + exact intermediate ground truth (`n_circles, n_squares, start, goal, walls, bfs_dist, path`) for **Step 5 linear probes & maze attention overlays** | `[x]` Ready |
| **`outputs/latent_rl_mm_real`** | **Real/3D Visual Reasoning (`CLEVR-Math` 3D + `ChartQA` real charts, aspect-preserving 256px letterbox)** | **`12,863` train / `500` val / `400` ood** | Proves Latent RLVR generalizes beyond synthetic 2D PIL scenes to 3D occlusion/shadows (`clevr_3d_multihop_ood`) & real human-authored charts (`chartqa_human_ood`) | `[x]` Ready |
| **`robo` dataset / sim** | Embodied robotics (User Track R) | TBD once user locks `robo` setting | Type III closed-loop embodied anchor | `[~]` User setting up |

---

## 3. Staged Experimental TODO (GPU Runs Held Until User Go-Ahead)

- [ ] **Phase 0 (Fairness Hardening):** `K=0` direct baselines (`text_direct_k0`, `mm_direct_k0`) + un-handicapped `mm_token_grpo_cot24_fair` (no Phase-2 overfit, CoT early-stop mask, token-level DAPO, LR sweep).
- [ ] **Phase 1 (Step 2 Geometry & Issue #1 #1–#2):** `euc_mse` vs `fixed_sphere` vs `tangent_learnable_exact_kl` vs `tangent_learnable_mean_kl` (repro variance drift!) vs `vmf_simplex_latent` (all saving LoRA checkpoints).
- [ ] **Phase 2 (Step 5 Attribution & Black-Box Probing):** 2×2 gradient attribution (`Answer-Only` / `Latent-Only` / `No-Distill` / `No-KL` / `No-DAPO`) + `K=0..8` truncation + Placebo swap + Logit Lens vs Linear Probe $R^2$ + `16×16 DINOv3` maze attention rollout heatmaps.
- [ ] **Phase 3 (Step 6–7 Real Images, Hybrid, $\sigma/\sqrt{K}$ & `LeT-7B`):** `CLEVR-Math / TallyQA / ChartQA` comparison + `Hybrid (K_lat=4 + K_tok=8)` + `text K=16 σ=0.127` + `LeT-7B` multimodal scaling + 3-seed error bars on headline arms.
- [x] **Phase 4 (Step 4 Issue #1 #4 World-Model Closure — Completed on CPU, 3 seeds):** `benchmarks/v18_common_mode_dyna_ablation.json` (`scripts/repro/run_v18_common_mode_dyna_ablation.py`): under an adversarial shared-trunk common-mode OOD trap, `shared_trunk_pessimism` suffers **`82.55% ± 6.00%`** trap exploit (`ret = -55.21`), `independent_multi_trunk` cuts it to **`52.47% ± 12.93%`** (`ret = -36.79`), and **`multi_trunk_online_dyna`** (`HallucinationCalibrationBuffer` Dyna loop) drives it to **`0.00% ± 0.00%`** across all 3 seeds (`ret = -8.35 ± 0.34`).
- [ ] **Track R (Robotics Pillar):** Integrate user's `robo` setting & experimental results into Steps 4, 6, and 7.

---

## 4. Change Log
- **`v0.1` (2026-12-24 01:30):** Initial 4-suite ablation plan combining Issue #1 and `LeT-1.4B` 10-run results.
- **`v0.2` (2026-12-24 02:05):** Unified narrative into 3 Regimes + 4 Laws; added 7-point Red-Team Audit.
- **`v0.3` (2026-12-24 02:10):** Reframed around the user's preferred **7-Step Build Guide ("How to Build Latent RL Step-by-Step: Traps, Fixes & Techniques Worth Mining")**; locked CPU-only dataset construction (`latent_rl_mm_data_v2` with probing metadata + `latent_rl_mm_real` with 3D `CLEVR-Math` / natural `TallyQA` / `ChartQA`) while keeping GPUs idle for user's `robo` work.
