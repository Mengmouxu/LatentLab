# LatentLab `v0.5` — Community JEPA Probes, Real-Application Scenarios & Data-Mix Laws

> **Date:** `2026-12-19` · **Hardware:** `4× NVIDIA H200 (BF16)` · **Companion to:** [`docs/LATENT_SPACE_SCIENCE_REPORT.md`](LATENT_SPACE_SCIENCE_REPORT.md)  
> **Why This Study Exists:** We cannot (and do not need to) replicate 10,000-GPU internet video pretraining to uncover the fundamental bottlenecks of JEPA for control. Instead, **lightweight, physics-faithful downstream application micro-worlds** combined with **systematic Data-Mix experiments** expose the exact structural failures that toy 2D dots hide — and that real robotics, computer-use agents (CUA), and autonomous driving hit on day one.

---

## 1. Survey Tally: Which JEPA Probes Does the 2025–2026 Community Care About Most?

Synthesizing `DINO-WM`, `V-JEPA 2-AC`, `LeWM / LeJEPA`, `PLDM`, `CALI`, `C-JEPA`, `IntPhys 2`, `CUWM / WebWorld`, and `TD-MPC2` (2025–2026), community scrutiny converges on **5 canonical probe classes** — exposing 4 blind spots in our earlier `v0.4` discrete-game suite:

| Rank | Community Probe Family | Canonical Literature | What `v0.4` Missed | New `LatentLab v0.5` Probe (`latentlab/envs/`) |
| :---: | :--- | :--- | :--- | :--- |
| **#1** | **Continuous Contact Manipulation (`Push-T`)** | `DINO-WM`, `V-JEPA 2-AC`, `LeWM`, `Diffusion Policy` | All `v0.4` closed-loop probes were discrete-button games | **[`PushTContactEnv`](../../latentlab/envs/pusht.py)** (`(dx,dy)` rigid T-block torque + friction + `CEM-L2`) |
| **#2** | **Exogenous Moving Distractors (`CALI` Hijack)** | `CALI` (2026), `C-JEPA`, `Distracting Control` | `v0.4` only tested white Gaussian noise (`σ=0.35`) | **`PushTContactEnv(n_distractors=3)`** + **`StatefulGUICUAEnv(ad_distractor=True)`** |
| **#3** | **`Linear Probe R²` vs. `Plan-Ranking τ` & Wall Traps** | `PLDM`, `DINO-WM Wall/Door`, OpenReview 2026 critiques | Only checked linear `R²`, not cost-landscape ranking `Kendall τ` | **[`TwoRoomWallEnv`](../../latentlab/envs/tworoom.py)** + `Push-T` 8-trajectory **`Kendall τ`** |
| **#4** | **Occlusion Permanence & `IntPhys 2` Surprise (`VoE`)** | `V-JEPA 2`, `IntPhys 2`, `LeWM` VoE tests | `MiniCraft3D` had no deterministic physical surprise pair | **[`DrivingOccluderEnv`](../../latentlab/envs/driving.py)** (concrete highway bridge + **`generate_voe_pair()`**) |
| **#5** | **Closed-Loop GUI CUA (`Identity Shortcut` & Safety Traps)** | `CUWM`, `WebWorld`, `WildAWM` | `Mind2Web+AC` was offline held-out IDM/Pol only | **[`StatefulGUICUAEnv`](../../latentlab/envs/gui_cua.py)** (`96%` static + `3×3` cursor + `[Delete]` trap) |

---

## 2. Empirical Findings on the 4 Real-Scenario Probes (`P-01`, `P-02`)

<div align="center">
<img src="../../assets/card_v05_community_probes.png" alt="Real-Scenario JEPA Probes: Push-T CALI, GUI Identity Shortcut, and Driving Bridge Occlusion VoE" width="96%"/>
</div>

### 2.1 `Push-T` + Moving Distractors & Zero-Privilege `CALI` (`P-01`, [`v05_P01_pusht_tworoom_cali.json`](../../benchmarks/v05_P01_pusht_tworoom_cali.json))
- **Reproducing the 2026 Distractor Hijack:** Adding `3` uncontrollable bouncing sprites *artificially bloats* standard `SIGReg+EMA`'s `eRank` from `23.0 → 49.4` while **crushing `block_xy R²` (`0.629 → 0.226`)**, **halving `Plan-Ranking Kendall τ` (`0.451 → 0.284`)**, and dropping `BC` (`35.0% → 10.0%`) and `Policy-CEM` (`45.0% → 25.0%`).
- **Zero-Privilege `CALI` Control-Subspace Regularizer ([`continuous_jepa.py`](../../latentlab/models/continuous_jepa.py)):** Without *any* privileged clean-view pairs, adding an auxiliary low-dimensional inverse-dynamics bottleneck `P_ctrl(z)`:
  - Lifts `pusher_xy R²` to **`0.962`** (`0.930` clean) and **doubles `block_xy R²` under distractors (`0.226 → 0.464`)**;
  - **Doubles `Plan-Ranking Kendall τ` under distractors (`0.284 → 0.549`, matching clean `0.542`!)**;
  - **Triples `BC` (`10.0% → 30.0%`; clean `35.0% → 57.5%`)** and boosts `Policy-CEM` (`25.0% → 35.0%`, coverage `0.519 → 0.608`).
- **Two Honest Bottlenecks Exposed:**
  1. *Don't plan exclusively inside `P_ctrl(z)` (`0.0%` SR, `cali_block_xy R² = 0.113`):* 1-step `IDM` only needs the directly actuated pusher `(px, py)` to predict `(dx, dy)` and discards the indirectly pushed T-block! Use `CALI` to shape full `z`, not to throw away passive object tokens (motivating object-centric `C-JEPA`).
  2. *Coarse `8×8 → 4×4` spatial pooling is rotationally blind (`block_sincos R² < 0`):* fine `<20°` T-block orientation requires higher spatial token resolution (`16×16`) or SE(2)-equivariant patch heads.

### 2.2 Closed-Loop `Stateful GUI CUA` & `Two-Room` Cost Misalignment (`P-01`, `P-02`, [`v05_P02_gui_cua_and_driving_voe.json`](../../benchmarks/v05_P02_gui_cua_and_driving_voe.json))
- **The GUI "Identity Shortcut" Smoking Gun:** On a `96%`-static desktop window where a `3×3` cursor occupies `0.2%` of pixels, **pure self-supervised `Detached JEPA` is 100% blind to the cursor (`cursor_xy R² = -14.82` clean / `-5.59` w/ ad; `0.0%` SR; `10%–12%` irreversible `[Delete]` trap rate; `18–19` stagnant action-loop clicks!)**.
- **`Task-Grounded + CALI` Rescues Cursor & Widget State:** `cursor_xy R²` jumps to **`0.944` (clean) / `0.902` (even with a high-energy animated ad banner!)**, `ui_toggle R²` holds at **`0.901 → 0.896`** (vs detached's drop `0.843 → 0.574`), and clean closed-loop SR jumps **`0.0% → 82.0% ± 10.4%` (`0.0%` Delete-trap!)**.
- **Where Terminal-Image `CEM-L2` Fails (`0%–4%` on GUI & `0.0%` on `Two-Room`):**
  - On `Stateful GUI`, `x_goal` only displays the final `[Submitted]` screen, giving zero Euclidean gradient to visit `[Menu]` → `[Sync Check]` first (`9–19` stagnant clicks), and animated ads still degrade multi-step closed-loop execution (`82.0% → 32.0%`).
  - On `Two-Room`, `Pure CEM-L2` (`0.0%`) and unanchored `Value-CEM` (`0.0%`) get trapped against the horizontal wall, while **`Policy-Anchored CEM` (`64.0%`) / `BC` (`68.0%`)** route cleanly through the offset doorway.

### 2.3 `Driving + Overhead Bridge Occluder` (`Object Permanence` & `IntPhys 2 VoE`, `P-02`)
- A memoryless visible-only driver crashes **`100.0%` (`0.0%` SR)** into cross-traffic emerging from the opaque concrete overpass.
- **`Temporal GRU-JEPA (W=6)` vs. `Single-Frame JEPA (W=1)`:**
  - **100%-Occluded Vehicle Position `R²` (strictly while hidden under bridge):** `0.424` (`W=1` elapsed-time correlation) → **`0.515` (`W=6`, `+9.1 pts`)**.
  - **Closed-Loop Safe Intersection SR:** `66.0%` (`34.0%` crash) → **`72.0%` (`28.0%` crash, `-18%` relative collisions)**.
  - **`IntPhys 2` Violation-of-Expectation (`VoE`) Surprise Test (`100` matched pairs):** When a car hidden under the bridge impossibly *vanishes* instead of emerging, JEPA's latent prediction error spikes **`1.36×–1.65×` (`AUROC = 0.911–1.000`)** — confirming genuine physical permanence expectation.

---

## 3. Data-Mix Science: Three Laws for Downstream JEPA Without Web-Scale Pretraining

### 3.1 Law I — Behavioral Quality Mix (`Expert : Random Play` Ratio, `DM-01`, [`v05_DM01_behavioral_and_passive_mix.json`](../../benchmarks/v05_DM01_behavioral_and_passive_mix.json))

<div align="center">
<img src="../../assets/card_v05_behavioral_datamix.png" alt="Expert:Play Ratio Curve, Narrow-Expert Off-Manifold Hallucination Cliff, and Action-Free Passive Video Mixing" width="96%"/>
</div>

| `Expert : Random Play` (`20,000` total) | Unseen Exploratory 2-Step Dynamics Gain | `ood_norm_l1` | `Pure BC` SR | Zero-Shot `CEM-L2` SR | **`Policy-Anchored CEM` SR** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0% : 100%`** (Pure Play / `DINO-WM` regime) | **`+36.65%` (Best physics!)** | `0.0600` | `0.0%` | **`17.1%`** (`cov 0.527`) | `0.0%` (no expert prior) |
| **`10% : 90%`** | `+34.75%` | **`0.0578`** | `22.9%` | `11.4%` | `28.6%` (`cov 0.559`) |
| **`30% : 70%`** (**Golden Zone**) | `+32.84%` | `0.0607` | `37.1%` | `14.3%` | **`42.9%` (`+5.8` over BC, `cov 0.701`)** |
| **`70% : 30%`** (**Golden Zone**) | `+29.58%` | `0.0697` | **`57.1%`** | `5.7%` | **`51.4%` (`cov 0.712`)** |
| **`100% : 0%`** (Narrow Expert, `σ=0.015`) | **`-98.21%` (Hallucination cliff!)** | **`0.1566` (`2.6×` worse!)** | `42.9%` (`-14.2`!) | `5.7%` | `45.7%` (`cov 0.720`) |

**Takeaway:** Never train a JEPA world model on `100%` narrow demonstrations — dynamics collapses `-98.2%` off-manifold and even `BC` drops `-14.2 pts` from covariate shift. Conversely, `100%` random play builds the most accurate global physics manifold (`+36.7%`) and unlocks non-trivial zero-shot `CEM-L2` (`17.1%`), **while mixing `30%–70%` Play with `30%–70%` Expert captures the best of both worlds**.

### 3.2 Law II — Action-Free Passive Video Mix (`10% Labeled + 90% Action-Free Video`, `DM-01` & `DM-01b`)
From [`v05_DM01_behavioral_and_passive_mix.json`](../../benchmarks/v05_DM01_behavioral_and_passive_mix.json) & [`v05_DM01b_staged_passive_video_fix.json`](../../benchmarks/v05_DM01b_staged_passive_video_fix.json) (`2,000` action-labeled transitions + `18,000` action-free passive video transitions on `Push-T`):

| Semi-Supervised Regime | Unseen IDM Action MAE ↓ | Zero-Shot `CEM-L2` SR (`cov`) | `Policy-Anchored CEM` SR (`cov`) | Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| **`10% Labeled Only` (`2k`)** | `0.1621` | `0.0%` (`0.477`) | `8.6%` (`0.369`) | Underfits global dynamics manifold |
| **`Naive Cold-Start 10:90 IDM Pseudo`** | **`0.5168` (`3.2×` drift!)** | `2.9%` (`0.474`) | `2.9%` (`0.377`) | Untrained step-0 IDM poisons `90%` of batch! |
| **`Staged 50:50 Warm-IDM Fix` (`DM-01b`)** | **`0.1829` (`2.8×` cleaner!)** | **`11.4%` (`0.537`)** | **`11.4%` (`0.516`, `+40%` cov!)** | **Recovers `80%` of oracle zero-shot `CEM-L2`!** |
| **`100% Oracle Labeled` (`20k`)** | **`0.0884`** | **`14.3%` (`0.556`)** | **`42.9%` (`0.592`)** | Full action + expert-flag supervision |

**Nuance:** Passive action-free video (when paired with `600`-step IDM warmup + `50:50` stratified batching) **strongly boosts world-model physics (`Zero-Shot CEM-L2`: `0.0% → 11.4%`, coverage `0.369 → 0.516`)**, whereas reaching `42.9%` `Policy-CEM` also requires *reward / expert-quality labels* (`is_expert`) that passive video lacks.

### 3.3 Law III — Multi-Domain Generalist Data Mix & Visual-Scale Dominance (`DM-02`, `DM-02b`)

<div align="center">
<img src="../../assets/card_v05_multidomain_datamix.png" alt="Multi-Domain Generalist Data Mix, Action-Grounding vs Scale Dominance, and v0.5 Probe Gallery" width="96%"/>
</div>

From [`v05_DM02_multidomain_generalist_mix.json`](../../benchmarks/v05_DM02_multidomain_generalist_mix.json) and [`v05_DM02b_perdomain_action_heads.json`](../../benchmarks/v05_DM02b_perdomain_action_heads.json) (`Push-T+Dist` + `Stateful GUI` + `Driving` in ONE shared encoder/predictor):
1. **Skewed Uncurated Mixes Cause `-47%` Negative Transfer:** `15% Push-T : 15% GUI : 70% Driving` with global `SIGReg` drops 3-domain average SR from `28.6%` (3 specialists) → **`15.2%`** (`Push-T 11.4%→5.7%`, `GUI 14.3%→0.0%`, `Driving 60.0%→40.0%`).
2. **Equalizing Domain Sampling (`Uniform 33:33:33`) Unlocks Genuine Positive Transfer on Continuous Physics:** Average SR rises to **`31.4%` (`> 28.6%` specialists!)** — **`Push-T` more than doubles (`11.4% → 25.7%`, `cov 0.304 → 0.486`)** and **`Driving` improves (`60.0% → 62.9%`)**! Under raw `15:15:70` skew, adding **`DomainNorm + DomainToken + Per-Domain SIGReg + τ=0.5` temperature sampling** recovers `15.2% → 23.8%` (`Driving 62.9%`) and lifts shared-encoder `Push-T` readability to **`R² = 0.975`**!
3. **Critical Discovery (`DM-02` vs `DM-02b`): `IDM + CALI` Prevents Visual-Scale Dominance in Multi-Domain Encoders!**
   When we removed `IDM + CALI` in `DM-02b` (even *with* separate per-domain action & policy heads!), large high-contrast `Driving` cars (`90.0%` SR, `R² = 0.88`) monopolized the shared visual encoder, crushing `Push-T` readability to **`R² = 0.09`** and `GUI 3×3 cursor` readability to **`R² = 0.50`**. Keeping **`IDM + CALI`** (`DM-02`) forced the shared encoder to preserve fine controllable state across **all 3 visual scales simultaneously (`Push-T R² = 0.975`, `GUI R² = 0.946`, `Driving R² = 0.975`)**!

---

## 4. Practical Data-Mix & Probe Checklist for Practitioners (`v0.5`)

1. **Behavioral Mix:** Target **`30%–50%` goal-directed / expert + `50%–70%` exploratory play**; never use `100%` narrow expert (`-98%` off-manifold hallucination).
2. **Action-Free Video Mix:** Never cold-start `90%` unlabeled pseudo-actions at step 0 (`3.2×` IDM drift); **warm up IDM on labeled data first + use `50:50` stratified labeled:passive batches**.
3. **Multi-Domain Generalist Mix:** Use **`τ ≤ 0.5` temperature resampling (or `1:1:1` uniform)** + **`Per-Domain SIGReg`** + **mandatory `IDM + CALI` action-grounding** (so high-motion domains cannot erase `3×3` GUI cursors or small manipulated blocks), and avoid terminal-image `L2` on multi-stage causal UIs.

---

## Raw Reproducibility Artifacts (`v0.5`)
- Environments & Core Model: [`pusht.py`](../../latentlab/envs/pusht.py) · [`gui_cua.py`](../../latentlab/envs/gui_cua.py) · [`driving.py`](../../latentlab/envs/driving.py) · [`tworoom.py`](../../latentlab/envs/tworoom.py) · [`continuous_jepa.py`](../../latentlab/models/continuous_jepa.py)
- Verified JSONs: [`v05_P01_pusht_tworoom_cali.json`](../../benchmarks/v05_P01_pusht_tworoom_cali.json) · [`v05_P02_gui_cua_and_driving_voe.json`](../../benchmarks/v05_P02_gui_cua_and_driving_voe.json) · [`v05_DM01_behavioral_and_passive_mix.json`](../../benchmarks/v05_DM01_behavioral_and_passive_mix.json) · [`v05_DM01b_staged_passive_video_fix.json`](../../benchmarks/v05_DM01b_staged_passive_video_fix.json) · [`v05_DM02_multidomain_generalist_mix.json`](../../benchmarks/v05_DM02_multidomain_generalist_mix.json) · [`v05_DM02b_perdomain_action_heads.json`](../../benchmarks/v05_DM02b_perdomain_action_heads.json)
- Print PDFs: [`fig10`](../../assets/figures/fig10_v05_community_probes.pdf) · [`fig11`](../../assets/figures/fig11_v05_behavioral_and_passive_datamix.pdf) · [`fig12`](../../assets/figures/fig12_v05_multidomain_datamix.pdf)
