# Latent Journey: Why JEPA, and What JEPA?

### *Merged 7-Family Baselines, 3-Seed Placebo-Controlled Foundational Laws & Next-Gen JEPA Roadmap (`v0.9.0`)*

> **One-Line Premise:** We do **not** chase SOTA leaderboards with private datasets or mismatched compute. Across **14 fixed-budget closed-loop diagnostic tasks** (plus 3 real-world `384×384` held-out suites) and **69 raw JSON logs** in [`benchmarks/`](../benchmarks/), we compare **20 merged baselines across 7 paradigm families** (`latent_journey.list_baselines()`) to answer two questions that divide the control, RL, and world-model communities today:
> 1. **`Why JEPA?`** — When `>1 kHz` Classical Control, `500 Hz` Model-Free RL, Pixel Diffusion/AR, and Multimodal VLMs already exist, where is a latent world model genuinely irreplaceable (and where is it overkill)?
> 2. **`What JEPA?`** — Why do minimalist open-source JEPAs (`LeWM`, `EB-JEPA`, vanilla `DINO-WM`, unanchored Dyna-RL) collapse to `0%` on non-convex tasks? Across our non-convex probe failures, roughly **three-quarters (`~75%`, 6 of 8 failure regimes)** stem from **unanchored optimization/usage** while **one-quarter (`~25%`)** reflect **hard architectural limits** that define our **Next-Gen JEPA Roadmap (`NEXT-01`–`NEXT-05`)**.

![Latent Journey Unified Synthesis: Why JEPA and What JEPA](../assets/card_hero_why_and_what_jepa.png)

---

## 1. Merged 7-Family Baseline Scorecard (Locked Budgets, Same Seeds, Full Latency & Safety)

Every method below is registered in [`latentlab/models/unified_baselines.py`](../latentlab/models/unified_baselines.py) (`python scripts/run_latent_journey.py --list`). Offline methods share **identical `18k–20k` mixed transition buffers** (`0` online crashes); online RL runs `50k–100k` live steps.

| Diagnostic Task (What It Tests) | **1. Classical Control** *(0 Data, CV/State)* | **2–3. Model-Free RL** *(`PPO` / `DrQ-SAC` / `IQL`)* | **4. Pixel Gen-WM & VLM** *(`FlowDiff` / `Qwen3.5-2B`)* | **5. Minimal Open-JEPA** *(`LeWM` / `EB-JEPA` `CEM-L2`)* | **6. Frozen `DINO-WM`** *(`Pure L2` → `+Policy-CEM`)* | **7. Next-Gen `JEPA + Open-Jev`** *(`HA-CALI` / `H-JEPA` / `LTT`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean `Breakout` & Clean `Push-T`** *(High-speed reflex & clean geometry)* | **`12.28 @ 0.09 ms`**<br>**`70.0% @ 3.7 ms`** | **`12.43 @ 1.9 ms`** (`PPO-100k`)<br>`7.5%` (`SAC-80k`) | — | — | — | `8.47` (`20k` `JEPA-TG`)<br>`45.0–57.5%` (`2.2–65 ms`) |
| **`Push-T` Same-Hue Camouflage** *(Controllable object vs same-color clutter)* | `2.5%` (`-67.5 pts` CV collapse!) | `0.0%` (`SAC-80k`, `IQL-20k`)<br>`2.5%` (`PPO-100k`) | — | — | — | **`52.5% @ 64 ms`** (`HA-CALI`, **`21×` CV**, `0` crashes) |
| **`GranularSweep + 4 Debris`** *(Multi-body deformable pile + clutter)* | `0.0%` SR / `5.3%` bin (`-35 pts` from clean `35%`) | `0.0%` SR / `3.1%` bin (`SAC-50k`, `IQL-18k`) | — | `0.0%` SR / `2.5%` bin *(non-collapsed `eRank 19–63`!)* | `0.0%` → `0.0%` SR<br>(`4.1%` → `17.2%` bin) | **`7.5%` SR / `39.4%` bin** (**`0%` clutter drop, `2.3×` DINO**) |
| **`ArticulatedLatch`** *(2-stage deadbolt → door + jam trap)* | `0.0%` (`27.5%` lock jam, direct PD) | `0.0%` (`18` live train jams in `SAC-50k`) | — | `0.0%` (`2.5%` jam, `LeWM` & `EB-JEPA`) | `27.5%` (`15%` jam) → **`100.0%` (`0%` jam)** | **`100.0%` (`0%` jam)** (`H-JEPA + Open-Jev`) |
| **`4D ScrollModalGUI`** *(Off-screen scroll + adware popup trap)* | `0.0% @ 0.14 ms` (target off-screen) | `0.0%` (`23–90` live adware clicks in `PPO`/`SAC`!) | — | `0.0%` (`5.0%` adware trap, `LeWM`) | `0.0%` → **`95.0% @ 60.8 ms`** (`0%` trap) | **`72.5% @ 2.36 ms (423 Hz)`** (`25.7×` faster, `0` traps) |
| **`Driving` Bridge Occluder + Clutter** *(Occluded POMDP + exogenous lethal traffic)* | `62.0% @ 0.27 ms` (`CV+KF+MPC`, `-38 pts` clutter drop) | `6.0%` (`SAC-80k`, **`7,800` train crashes!**) | — | — | — | `16.0%` (Spatial CEM) → **`100.0% @ 9.1 ms` (`0%` crash, `Open-Jev Belief-CEM`)** |
| **`Two-Room` 0-Shot Runtime Hazard** *(Unseen obstacle blocking sole corridor)* | **`100.0% @ 0.65 ms`** (`CV + Global Grid A*`) | `0.0%` (`90%` crash, `SAC-80k`)<br>*`JEPA+IQL` clean: **`57.5%`*** | — | `0.0%` (`0%` crash w/ `Open-Jev`) | `0.0%` (`72%` crash w/o `Open-Jev`) | **`0.0%` crash (`0.13 ms Open-Jev`)**, `4.0%` detour SR *(needs global `A*`)* |
| **Hard 2-Box `7×7 Sokoban`** *(50 unseen combinatorial deadlock puzzles)* | `100%` *(privileged symbolic BFS sim only)* | `0.0%` (`PPO-80k` & `DDQN-60k` from pixels) | `37.5%` (`FlowDiff` 1-box) / `0%` (`VQ-AR`, `Qwen3.5`) | — | — | **`78.0% @ 14.5 ms`** (`20k` `Tree+LTT`) / **`72.0% @ 11.6 ms`** (`H-JEPA`) |
| **3-Pair Few-Shot `ARC-AGI`** *(0 access to `test_output`, 12-op DSL)* | `18.7% @ 0.51 ms` (Pixel-L1 symmetry) | — | `0.0% @ 3,058 ms` (`Qwen3.5-2B` 0-shot) | — | — | **`94.7% @ 27.5 ms`** (`3-Pair JEPA`, **`111×` faster**; `H=3` `Qwen3.5×JEPA` **`88.0%`**) |
| **`2048` Stochastic Strategy** *(Fair tuned `lr` & `WTA K=3` ensemble)* | — *(privileged sim 2-ply: `8,846`)* | `2,509` (`DDQN-80k`)<br>`931` (`PPO-100k`) | **`5,532 @ 66.2 ms`** (`FlowDiff` tuned) · `724` (`Qwen` LoRA) | — | — | **`5,243 @ 15.1 ms`** (`4.4×` faster, CI-tied; `d=4` `4,909`, peak `10,856`) |

---

## 2. Part I — `Why JEPA?` (Four Preliminary Conclusions)

![Speed-Accuracy Pareto and RL Representation Starvation](../assets/card_v06_speed_accuracy_pareto.png)

### Thesis 1: Stop Using World Models Where `<1 ms` Classical Control or Cheap-Sim `PPO` Wins
When visual features are cleanly separable and dynamics require pure high-frequency reflex (`Breakout`, Clean `Push-T`, Clean `Driving`), **Classical Control (`0.09–3.7 ms`) and `100k`-step on-policy `PPO` (`1.9 ms`) outperform `64×64` JEPA**. Replacing a `10 kHz` PID loop with a `60 ms` spatial Transformer CEM is negative engineering.

### Thesis 2: JEPA's First Moat Is Zero-Crash Offline Learning Under Visual Camouflage & Clutter
Real robots, vehicles, and desktop agents cannot afford `7,800` training collisions (`DrQ-SAC` in `Driving`) or `135` `[Delete]` / `90` `[Adware]` clicks (`PPO`/`SAC` in `GUI`), and classical color/contour trackers shatter under same-hue clutter (`70.0% → 2.5%` on `Push-T`; `35.0% → 0.0%` on `GranularSweep`). From **`18k–20k` offline mixed trajectories with zero live training crashes**, action-grounded JEPA (`HA-CALI`) retains **`52.5%` (`21×` CV)** and **`39.4%` zero-degradation particle bin coverage (`7.4×` CV)**.

### Thesis 3: JEPA's Second Moat Is Millisecond Parallel Search Over Deadlocks & Few-Shot Rules
Because JEPA skips pixel reconstruction, a single H200 GPU rolls out **`B=128` latent futures in `3.25 ms` (`64px`) / `40.4 ms` (`384px`, `4.4×–34×` faster than `FlowDiff` / `VQ-AR`)**. That speed unlocks test-time search where reactive policies hit `0%`:
- **Unseen 2-Box `Sokoban`:** `78.0% @ 14.5 ms` (`20k` offline samples) vs. `0.0%` for `80k` `Pixel-PPO` and `60k` `Dueling-DDQN`.
- **Official-Format 3-Pair Few-Shot `ARC-AGI` (`12-op DSL`, `0` access to `test_output`):** Batched 3-pair cross-consistency search solves **`94.7%` in `27.5 ms/task`** (`+16 pts` over 1-pair at `H=3` by eliminating program aliasing for just `+3.8 ms`), while `Qwen3.5-2B` (`0%` alone at `3,058 ms`) + `MicroJEPA` lifts `H=3` compositional solve rate to **`88.0%`**.

![Few-Shot 3-Pair ARC-AGI Rule Induction and 2-Box Sokoban](../assets/card_v07_fewshot_arc_and_2box.png)

### Thesis 4: JEPA's Third Moat Is Serving as RL's Eyes and VLM's Physics Verifier
Pure pixel Offline RL (`IQL` / `TD3+BC`) scores **`0.0%` at `20k` samples** because scalar TD backups starve visual encoders. **Freezing a 20k-sample JEPA encoder and training `Latent-IQL` for `10.3 seconds` jumps `Two-Room` from `0.0% → 57.5% @ 2.13 ms (470 Hz)`** — giving RL speed with JEPA sample efficiency.

---

## 3. Part II — `What JEPA?` (Five Preliminary Conclusions & The `75% / 25%` Split)

![Open-Source JEPA Ecosystem and Open-Jev Constraint Plane](../assets/card_v07_open_jepa_ecosystem.png)

### Thesis 5: Non-Collapsed ≠ Plannable — Why Minimalist 2-Term Open-Source JEPAs (`LeWM`, `EB-JEPA`) Score `0%`
Using `CollapseGuard`, we verified that `LeWM` (`SIGReg`, `eRank=22.7`) and `EB-JEPA` (`VICReg`, `eRank=147.5`) **do not collapse** without EMA. Yet under their native `||z_pred - z_goal||_2` `CEM-L2` planner, **both score `0.0%` across `GranularSweep`, `ArticulatedLatch`, `Two-Room`, and `4D ScrollModalGUI`**. Any task with a non-monotonic causal bottleneck (flanking behind pucks, sliding an upward latch before pulling a door down, closing a modal before scrolling) temporarily *increases* Euclidean distance to `z_goal`.

### Thesis 6: `~75%` of "JEPA Control Failures" Are Usage Errors (The LLM RLHF Trust-Region Parallel)
![Pretrain to SFT to Anchored RL vs Unanchored Reward Hacking](../assets/card_latent_pretrain_rl.png)
When people report that JEPA fails in control or Dyna-RL hacks rewards (`H=3` imagined return rises to `0.942` while real Breakout score crashes `3.8×` to `4.11`), **the world model itself is usually fine — the unconstrained optimizer is attacking out-of-manifold holes**, identical to running LLM RLHF without a `KL(π || π_ref)` penalty:
- On the **exact same `MicroJEPA` checkpoint**, adding a BC/Policy trust-region anchor reverses `H=1 → 2 → 3 → 5` imagined RL from collapse (`4.11`) into **monotonic real-world improvement (`13.16 → 14.74 → 15.73 → 15.91`)**!
- On the **exact same Frozen `DINO-WM` checkpoint**, switching from unanchored `Pure CEM-L2` to `Policy-CEM` flips **`4D ScrollModalGUI` from `0.0% → 95.0%`** and **`ArticulatedLatch` from `27.5% → 100.0%`**!

### Thesis 7: Frozen Foundation `DINOv2` vs. Action-Grounded Scratch JEPA Is a Split Verdict
- **Structured High-Semantics UIs (`ScrollModalGUI`):** Frozen `DINO-WM + Policy-CEM` wins accuracy (**`95.0% @ 60.8 ms`** vs. `H-JEPA 0-Step` `72.5% @ 2.36 ms`) because pretrained ViT patches cleanly separate modal popups from document text.
- **Multi-Body Contact Physics + Clutter (`GranularSweep + 4 Debris`):** Frozen ImageNet `DINOv2` patches blur 8 colliding pucks together (`17.2%` bin coverage, `0%` SR), whereas scratch action-grounded **`H-JEPA + HA-CALI` achieves `39.4%` coverage (`2.3×`)** and runs **`25.7×` faster (`423 Hz`)** in reactive mode.

### Thesis 8: System-1 `Open-Jev / LeJudge` (`0.13 ms / 576` States) Enforces Hard Safety, Not Global Rerouting
![Open-Jev Constraint Plane and HA-CALI Belief-CEM](../assets/card_v07_open_jev_and_hacali.png)
- **In-Manifold Temporal Yielding (`Driving + Bridge Occluder`):** Multi-step spatial-token `CEM` fails (`16.0%` SR, `84%` crash) because deterministic `8×8` spatial prediction blurs occluded cross-traffic into asphalt. Decoding occluded traffic belief `h_0` via **`Open-Jev` (`HA-CALI + GRU + Open-Jev Belief-CEM`) jumps SR to `100.0%` (`0.0%` crash @ `9.09 ms / 110 Hz`)**!
- **Out-of-Manifold Corridor Blockage (`Two-Room 0-Shot Red Hazard`):** `Open-Jev` cuts crashes **`88.0% → 0.0%`** in `0.13 ms`, **but** detour SR stays `4.0%` (`CV + Global Grid A*` = `100.0% @ 0.65 ms`) because the clean-world value manifold `V(z, z_g)` pulls local `CEM` back into the blocked corridor.

### Thesis 9: Three Hidden Training Cliffs & The `~25%` Hard Architectural Bottlenecks
- **Three Training Cliffs We Mapped:** (i) **Fake-`eRank`** (`eRank=57–69` on dead `0.0002`-std encoders) & **`EMA=0.90` Death Valley** → fixed by `SIGReg(0.10) + EMA(0.992) + CollapseGuard`; (ii) **`100%` Narrow-Expert `-98.2%` Hallucination Cliff** → fixed by `30:70–70:30` Expert:Play + staged `50:50` warm-IDM for passive video; (iii) **IDM-only `CALI` Exogenous Hazard Paradox** → fixed by joint `IDM + Hazard V/R` (`HA-CALI`).

---

## 4. Part III — Four 3-Seed, Placebo-Controlled Foundational Laws of Latent World Models (`Wave H`)

To push beyond engineering leaderboards into falsifiable science, we subjected our world-model claims to **lobotomized Placebo World Models** and **controlled counterfactual variance/confounding interventions** across **3 independent training seeds (`seeds = {42, 123, 2026}`, `mean ± 1 SD`)**:

![Foundational Laws I and II: Placebo World Model Guillotine and Nonlinear Variance Hijacking](../assets/card_v09_placebo_and_metric_hijacking.png)

1. **Law I — The Placebo-Predictor Guillotine (*Is the World Model Actually Thinking?* `H-01`):**
   - *Critique:* When `Policy-CEM` succeeds, is `predict_next(z, a)` actually doing multi-step reasoning, or is `π_prior` doing 100% of the work?
   - *3-Seed Falsification:* On noisy `25:75` `ArticulatedLatch`, at zero policy prior (`λ_prior = 0`), **all three lobotomized Placebo World Models** — `Identity` ($z'=z$), `Action-Deaf` ($f_\theta(z, 0)$), and `Shuffled-Action` ($f_\theta(z, a_{\text{perm}})$) — collapse to **`0.0% ± 0.0%`**, while `Pure Reactive BC` (`λ = ∞`) stalls at **`63.3% ± 14.4%`**. The **Causal Learned Predictor achieves `92.2% ± 5.7%` (`0.0%` jams, `+28.9 pts` genuine trajectory-stitching gain over Pure BC)**. Under an unseen central runtime obstacle on `Push-T Camouflage`, `Pure BC` (`46.7% ± 10.9%`) and `Identity/Action-Deaf Placebos` (`47.8%–52.2%`) crash blindly, whereas **5-step Causal Foresight + `Open-Jev` cuts runtime violations to `0.0% ± 0.0%` across all 3 seeds**.

2. **Law II — Nonlinear Variance Hijacking & Post-Hoc Mahalanobis Impossibility (`H-02`):**
   - *Why `LeWM`, `EB-JEPA`, and `Frozen DINOv2` fail under camouflaged clutter:* Using exact counterfactual twin frames (`K = 0 → 6` same-hue distractors), we prove that `LeWM` (`SIGReg`), `EB-JEPA` (`VICReg`), and `Frozen DINOv2` suffer **nonlinear convolutional/attention entanglement**: controllable state `R²` collapses to **`0.04 / -0.08 / -0.24`** (`71%–74%` of Euclidean distance energy hijacked by distractors!). Fitting a post-hoc self-supervised linear Mahalanobis metric $W z$ *on top of frozen encoders* lifts `K=0` clean task energy (`DINOv2`: `50.2% → 70.9%`) **but fails at `K=6` (`22.7%`)** because task and distractor tokens are already nonlinearly mixed — **proving causal grounding (`HA-CALI`) must backpropagate into the encoder (`R² = 0.54 ± 0.02`, `80.5% ± 4.3%` task energy at `K=6`)**. Moreover, zero-policy distance `CEM` still stalls at `0.5%–3.6%` on `GranularSweep` across *all* metrics because $\partial z_{\text{obj}} / \partial a \equiv 0$ prior to contact.

![Foundational Laws III and IV: Pearl's Causal Ladder and The Representation Triad](../assets/card_v09_causal_ladder_and_object_slots.png)

3. **Law III — Pearl's Causal Ladder in Latent Space: Encoder Cue Leakage & The Spatial-Residual Trap (`H-03` & `H-03b`):**
   - *Level 1 → 2 (Observational Confounding `ρ = 0 → 0.97`):* When visual cues correlate with demonstrator actions (`ρ = 0.97`), standard factual JEPA loses **`-38%` of its interventional `do(a)` dynamics sensitivity** (`49.3 → 30.5 ± 2.5`), whereas our **Interventional `Do-JEPA` Jacobian regularizer preserves `78.9 ± 3.1` (`2.59×`)**. Yet closed-loop anti-habitual SR still drops (`28.0% → 2.7%`) when supervised `V/π` heads read the visual confounder out of $z_t$ — exposing **Encoder-Policy Confounder Leakage**.
   - *Level 2 → 3 (Unseen `3×` Drag & Crosswind):* Under unseen crosswind + slope drift, **`H=5` Receding-Horizon JEPA CEM beats `H=0` Pure BC by `2.65×` (`50.0% ± 7.2%` vs. `18.9% ± 8.8%`)**. Crucially, **naive spatial-token residual reuse (`z' = f(z,a) + e_z`) hurts performance (`38.9%`, identical to Shuffled-Residual Placebo `38.9%`!)** because `8×8` token prediction errors are dipoles anchored to the object's *old* `(row, col)` pixel cell, and 1-step `IDM` residuals alias discontinuous contact impulses with external wind.

4. **Law IV — The Representation No-Free-Lunch Triad: Dense Spatial Grids vs. Unsupervised Slots vs. 2nd-Moment Keypoints (`H-04` & `H-04b`):**
   - **`8×8` Dense SpatialGrid `H-JEPA`** wins dense boundary contact (`Push-T Camouflage` 3-Seed SR **`67.8% ± 8.8%`**, Zero-Shot `N=12` OOD `GranularSweep` `32.1% ± 3.0%` bin coverage), **but** pooled spatial features erase second moments, making it linearly blind to rigid-body orientation **`(cos θ, sin θ)` (`R² = -0.37 ± 0.11`)**.
   - **From-Scratch Unsupervised `ObjectSlotJEPA` (`18k` samples)** separates task vs. debris slots by **`25.8×`** via causal gating, yet collapses on dense contact (`4.4% ± 4.2%`, `θ R² = -0.68 ± 0.27`) due to small-sample pixel-slot starvation and 90-step recurrent carryover drift.
   - **`16×16` `SpatialKeypointMomentJEPA`** (explicit 2D Spatial-Softmax Keypoints + Covariance Moments $\sigma_{xx}, \sigma_{yy}, \sigma_{xy}$) **flips orientation `θ R²` positive across all 3 seeds (`-0.37 → +0.32 ± 0.17`, peak `+0.49`)** and leads `GranularSweep N=12` OOD (`33.8% ± 2.1%`, `N=8` peak `16.7%` SR), while compressing patches into 24 point-moments trades off dense T-block edge contact (`30.0% ± 5.4%`) — **proving `NEXT-01` must fuse dense spatial tokens with a parallel 2nd-moment keypoint/slot branch!**

---

## 5. Streamlined Next-Gen JEPA Roadmap & Community Challenges

All 69 baseline JSONs were produced on a **single `4× NVIDIA H200` node** — sufficient to isolate paradigm and representation laws cleanly, **not** to run 1M-hour video pretraining, multi-robot `ManiSkill3` fleets, or 500-VM `BrowserGym` clusters alone. Every `25%` architectural bottleneck above maps directly to one claimable track under our **4-Lock Fair Protocol** ([`docs/DEVELOPER_GUIDE.md`](DEVELOPER_GUIDE.md)):

### A. Five Core Next-Gen JEPA Tracks (`1 Consumer GPU`, `<15 min/run`)

| Track ID | Bottleneck Addressed (`What JEPA?`) | Target Module | Locked Acceptance Gate (`18k–20k` Transitions) |
| :--- | :--- | :--- | :--- |
| **`NEXT-01`** | **Dual-Stream Dense-Spatial + 2nd-Moment Keypoint / DINO-Slot JEPA** *(resolves Law IV's contact-vs-orientation trade-off)* | `latentlab/models/foundational_laws.py` | Achieve **both** `Push-T` `θ R² > +0.45` with `>70%` Camouflage SR **and** `GranularSweep (+4 Debris)` full-pile SR `>40%`. |
| **`NEXT-02`** | **Discrete / Mixture Stochastic Residual Predictor** *(fixes spatial occlusion mean-blurring)* | `latentlab/models/jepa_ecosystem.py` | Lift spatial-token `CEM` on `DrivingOccluder` from `16.0% → >75%` *without* privileged kinematic belief formulas, and improve `2048 d=4`. |
| **`NEXT-03`** | **Hybrid Discrete-Continuous Mode-Switch Rollout (`Jump-JEPA`)** *(fixes binary UI modal jump drift)* | `latentlab/models/jepa_ecosystem.py` | Lift 4-step `CEM` on `4D ScrollModalGUI` (`G-02c`) from `0% → >80%`, matching or beating 0-step reactive `H-JEPA` (`72.5%`). |
| **`NEXT-04`** | **Explicit 3D Spatial Memory (`SLAM-JEPA`) + Topological Waypoints** *(fixes rear blindspot & blocked-corridor saddle)* | `latentlab/models/`, `{minicraft3d,tworoom}.py` | Lift behind-camera ore `R²` from `-0.016 → >+0.35`, and couple `Open-Jev` (`0%` crash) with latent waypoint search (`Two-Room Hazard` `4% → >80%`). |
| **`NEXT-05`** | **`<3 ms` (`>330 Hz`) CUDA-Graph / Triton Spatial-CEM Kernel** *(closes the `60 ms` vs `<3 ms` control gap)* | `latentlab/planner/`, `jepa_ecosystem.py` | Compress `N=96, H=6` `HazardAwareHJEPA.plan_cem + OpenJev` from `60 ms → <3.0 ms/step` with bit-verified SR parity. |

### B. Community Co-Scaling & Plugin Relays (`1–16 GPUs`)

| Track ID | Scaling / Plugin Scope | Tier | Fixed-Setting Deliverable |
| :--- | :--- | :---: | :--- |
| **`PLUGIN-01`** | **Natural-Language → `Open-Jev` Constraint Compiler** | `1× GPU` | Compile English safety rules once per episode into `<0.3 ms` batched `CEM` predicates. |
| **`SCALE-01`** | **Foundation LoRA + `HA-CALI` (`DINOv2/v3` / `V-JEPA 2.1`)** | `4–16 GPUs` | Test if top-2-block LoRA + `HA-CALI` gives both `95%` 4D UI SR and `>40%` particle clutter bin coverage. |
| **`SCALE-02`** | **Closed-Loop `ManiSkill3` / `LIBERO` 3D Manipulation** | `4–8 GPUs` | Compare `Diffusion Policy`, `DrQ-SAC`, `DINO-WM`, and `H-JEPA + Open-Jev` under locked offline demos. |
| **`SCALE-03`** | **1080p `BrowserGym` / `OSWorld-Lite` Foveated CUA** | `2–8 GPUs` | Coarse screen tokens + cursor crop + `Qwen3.5` subgoals + `Open-Jev` destructive-action shield. |
| **`SCALE-04`** | **Interactive Multi-Agent Traffic (`Waymax` / `nuPlan-Mini`) & Open `ARC-AGI-2`** | `2–8 GPUs` | Stress-test `NEXT-02` stochastic rollouts in 32-car traffic and `Qwen3.5 × 3-Pair JEPA` beyond the 12-op DSL. |

> **Want to challenge a conclusion or add a 40-line `"JEPA-Breaker"` probe?** Follow the 60-second setup and 4-Lock protocol in **[`docs/DEVELOPER_GUIDE.md`](DEVELOPER_GUIDE.md)** or open a [New Diagnostic Probe Issue](../.github/ISSUE_TEMPLATE/new_diagnostic_probe.md).

---

## 6. Technical Deep-Dives & 69-Experiment Reproducibility Ledger (`docs/deep_dives/`)

- [`EXPERIMENT_LEDGER.md`](deep_dives/EXPERIMENT_LEDGER.md) — Complete 69-JSON experiment ledger (`E-01`–`H-04b`) with exact provenance tags, raw JSON links, and 1-line CLI commands.
- [`JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md`](deep_dives/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md) — `Wave G`: `LeWM`, `EB-JEPA`, `DINO-WM`, `Open-Jev`, 3-Pair Few-Shot `ARC-AGI` & 2-Box `Sokoban` (`fig16`–`fig18`).
- [`CONTROL_VS_RL_VS_JEPA.md`](deep_dives/CONTROL_VS_RL_VS_JEPA.md) — `Wave F`: Classical Control (`PD`, `MPPI`, `KF+MPC`, `Grid A*`) vs. Online/Offline RL speed, accuracy & safety (`fig13`–`fig15`).
- [`COMMUNITY_PROBES_AND_DATAMIX.md`](deep_dives/COMMUNITY_PROBES_AND_DATAMIX.md) — `Wave E`: Camouflaged probes, `IntPhys 2 VoE`, and the 3 Data-Mix scaling laws (`fig10`–`fig12`).
- [`LATENT_SPACE_SCIENCE_REPORT.md`](deep_dives/LATENT_SPACE_SCIENCE_REPORT.md) — `Waves A–D`: Collapse phase map, Fake-`eRank`, `EMA=0.90` Death Valley, `36×` policy anchoring, `WTA K=3`, and `Pretrain → SFT → RL` (`fig5`–`fig9`).
