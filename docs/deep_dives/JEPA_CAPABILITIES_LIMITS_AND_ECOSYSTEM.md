# Latent Journey: What Action-Conditioned JEPA Can Do, What Still Breaks It, and How the Open-Source JEPA / `Jev` Ecosystem Compares (`v0.8.0`)

> **Raw Reproducible Evidence:** [`benchmarks/v07_G01_granular_and_latch_open_jepa_showdown.json`](../../benchmarks/v07_G01_granular_and_latch_open_jepa_showdown.json) · [`benchmarks/v07_G02_open_jev_constraints_and_scroll_gui.json`](../../benchmarks/v07_G02_open_jev_constraints_and_scroll_gui.json) · [`benchmarks/v07_G02b_open_jev_saddle_detour_fix.json`](../../benchmarks/v07_G02b_open_jev_saddle_detour_fix.json) · [`benchmarks/v07_G02c_scroll_jev_anchored.json`](../../benchmarks/v07_G02c_scroll_jev_anchored.json) · [`benchmarks/v07_G03_hacali_paradox_fix_and_2box_sokoban.json`](../../benchmarks/v07_G03_hacali_paradox_fix_and_2box_sokoban.json) · [`benchmarks/v07_G04_fewshot_3pair_arc_induction.json`](../../benchmarks/v07_G04_fewshot_3pair_arc_induction.json)  
> **Merged Roadmap & Developer Guide:** [`docs/WHY_JEPA_AND_WHAT_JEPA.md`](../WHY_JEPA_AND_WHAT_JEPA.md) §4 & [`docs/DEVELOPER_GUIDE.md`](../DEVELOPER_GUIDE.md) (*explicit `4× H200` scaling boundary + `NEXT-01`–`NEXT-05` & `SCALE-01`–`SCALE-04` tracks*)

---

## 1. Executive Summary: Pushing the Angle Beyond Toy JEPA Claims

Across `v0.1`–`v0.7`, `LatentLab` expanded from 3 discrete games to **14 closed-loop application probe worlds** (plus 3 real-world `384×384` offline suites), benchmarking action-conditioned JEPA fairly against:
1. **Traditional Automatic Control** (`Linear PD`, `Geometric Hybrid-PD`, `Analytical MPPI`, `APF`, `2D Grid A*`, `CV + Kalman + MPC`, `Outermost-Pixel Flank-PD`),
2. **Online & Offline Reinforcement Learning** (`Pixel-PPO`, `GRU-PPO`, `DrQ-SAC`, `State-SAC`, `Dueling-DDQN`, `Offline Pixel-IQL`, `TD3+BC`),
3. **Generative World Models & Multimodal VLMs** (`FlowDiff-WM`, `VQ-AR GPT`, `Qwen3.5-2B` Zero-Shot & LoRA-SFT), and
4. **The 2025–2026 Open-Source JEPA Ecosystem**:
   - **`LeWM`** ([`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm)): minimalist 2-term `L_pred + λ SIGReg` (**no EMA, no stop-grad, pure `CEM-L2`**),
   - **`EB-JEPA`** ([`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa)): energy-based `L_pred + λ VICReg` (**no EMA, pure `CEM-L2`**),
   - **`DINO-WM`** ([`gaoyuezhou/dino_wm`](https://github.com/gaoyuezhou/dino_wm) / [`facebookresearch/jepa-wms`](https://github.com/facebookresearch/jepa-wms)): **frozen pretrained `facebook/dinov2-small`** (`8×8` spatial patch tokens) + action-conditioned Transformer predictor, tested both under vanilla `Pure CEM-L2` and `Policy-CEM`,
   - **`Open-Jev / LeJudge`** ([`AbdelStark/lejudge-jev-jepa`](https://github.com/AbdelStark/lejudge-jev-jepa) / `Laya` System-1 decision plane): non-autoregressive latent descriptor probes enforcing zero-shot runtime constraints inside `CEM` in **`0.126 ms` per `576` imagined states**.

### Six Core Takeaways Across All 14 Worlds

1. **What JEPA Uniquely Excels At (Its Real Moat):**
   - **Zero-destruction offline learning + parallel test-time latent search (`10–30 ms`):** Solves **Hard 2-Box `7×7 Sokoban`** unseen combinatorial deadlocks at **`78.0% @ 14.5 ms`** (`Online PPO-80k = 0.0%`, `Dueling-DDQN-60k = 0.0%`) and **Official-Format 3-Pair Few-Shot `ARC-AGI` Rule Induction** (zero access to `test_output`!) at **`94.7% @ 27.5 ms`** (`Zero-Shot Qwen3.5-2B = 0.0% @ 3,058 ms`, `111×` faster; `Qwen3.5 × JEPA` lifts `H=3` deepest composition `84.0% → 88.0%`).
   - **Visual distractor & camouflage immunity without privileged segmentation:** When same-hue camouflage or drifting debris breaks hand-crafted OpenCV trackers (`Push-T CV+MPPI: 70.0% → 2.5%`; `GranularSweep CV Flank-PD: 35.0% → 0.0%`), **`HA-CALI H-JEPA`** holds **`52.5%` on `Push-T Camouflage` (`21×` CV)** and **`39.4%` zero-degradation particle bin coverage on `GranularSweep + 4 Debris` (`7.4×` CV, `2.3×` `DINO-WM`)** — with **zero destructive training crashes** (vs. `DrQ-SAC`'s `7,800` traffic crashes, `135` `[Delete]` clicks, and `90` `[Adware]` clicks).
   - **Curing RL's representation starvation (`470 Hz`):** Freezing a 20k-sample JEPA encoder and training `Offline Latent-IQL` (`10.3 s`) jumps `Two-Room` from **`0.0% → 57.5% @ 2.13 ms`**.

2. **Why Minimalist Open-Source `LeWM` and `EB-JEPA` Score `0.0%` on Non-Convex Worlds (Despite Zero Collapse!):**
   - Using `CollapseGuard`, we verified that `LeWM` (`mean_std = 0.97, eRank = 22.7`) and `EB-JEPA` (`mean_std = 1.00, eRank = 147.5`) **do not collapse** on `GranularSweep`, `ArticulatedLatch`, `Two-Room`, or `ScrollModalGUI`.
   - Yet **both score `0.0%` across all four worlds** under their native `Pure CEM-L2` planner (`||z_pred - z_goal||_2`), because **a non-collapsed latent space is NOT a geodesically convex control landscape**: flanking behind particles, sliding an upward deadbolt before pulling a door downward, or dismissing a modal before scrolling off-screen temporarily *increases* Euclidean distance to `z_goal`.

3. **Frozen `DINO-WM` (`DINOv2`) vs. Task-Grounded `H-JEPA` — A Fair Split Verdict:**
   - Under `Pure CEM-L2`, `DINO-WM` fails almost identically (`0.0%` on `GranularSweep`, `0.0%` on `ScrollModalGUI`, `27.5%` + `15.0%` jam on `ArticulatedLatch`).
   - Once upgraded with **Policy-Prior Anchoring (`DINO-WM + Policy-CEM`)**, frozen `DINOv2` **wins structured 4D GUI accuracy (`95.0% @ 60.8 ms` vs. `H-JEPA 0-Step` `72.5% @ 2.36 ms`)** and ties at **`100.0%` on `ArticulatedLatch`**, because pretrained ViT patches cleanly separate UI modal overlays from background text.
   - Conversely, on **multi-body contact physics (`GranularSweep`)**, frozen ImageNet `DINOv2` patches blur 8 colliding pucks together (`0%–2.5%` SR, `15.9%–17.2%` coverage), whereas **`LatentLab v0.7 H-JEPA + HA-CALI`** reaches **`39.4%` coverage (`2.3×–2.5×`)** and runs **`25.7×` faster in reactive mode (`423 Hz` vs. `16.5 Hz`)**.

4. **Pushing the Angle on `Open-Jev / LeJudge` (`0.126 ms` System-1 Constraint Plane) — The In-Manifold vs. Out-of-Manifold Law:**
   - Evaluating `576` imagined rollout states takes just **`0.126 ms`** (`~1,600×` faster than a VLM judge).
   - **In-Manifold Temporal Yielding (`Driving + Occluder + Clutter`, `G-03`):** Multi-step spatial-token `GRU-CEM` fails (`16.0%` SR, `84.0%` crash) because deterministic `8×8` spatial prediction blurs occluded cross-traffic into asphalt. Decoding occluded vehicle belief `h_t` via **`Open-Jev` (`HA-CALI + GRU + Open-Jev Belief-CEM`) jumps SR from `16.0% → 100.0%` (`0.0%` crashes across 50 episodes!) at `9.09 ms/step` (`110 Hz`)**!
   - **Out-of-Manifold Topological Blockage (`Two-Room 0-Shot Runtime Hazard`, `G-02`/`G-02b`):** `Open-Jev` cuts collision rates from **`88.0%` (`H-JEPA`) / `72.0%` (`DINO-WM`) → `0.0%`** even on raw unseen red pixels, **but** detour SR stays **`4.0%`** because the clean-trained value/subgoal manifold `V(z, z_goal)` pulls local `H=6` `CEM` back into the blocked corridor — where **Classical `CV + 2D Grid A*` (`100.0% @ 0.65 ms`)** wins effortlessly. **Lesson:** System-1 `Jev` is a millisecond hard-safety shield and temporal gate, *not* a replacement for global topological path planning!

5. **Where Classical Control and Model-Free RL Still Beat JEPA:**
   - When object colors/geometry are clean (`Clean Push-T CV+MPPI = 70.0% @ 3.7 ms`, `Clean GranularSweep CV Flank-PD = 35.0% @ 0.11 ms`, `Clean Driving CV+KF+MPC = 100.0% @ 0.27 ms`, `Breakout CV+PD = 12.28 @ 0.09 ms` & `PPO-100k = 12.43 @ 1.88 ms`), classical geometry and high-throughput on-policy RL remain faster and sharper than `64×64` spatial-token JEPA.

6. **Remaining Unsolved Bottlenecks & `4× H200` Scaling Limits (Open for Community TODO):**
   - Multi-particle permutation-invariant object slots (`GranularSweep` full-pile SR is still `7.5%–10.0%` despite `39.4%` bin coverage), discontinuous modal-jump imagination drift in continuous Gaussian `CEM` (`G-02c`), and foundation-scale video/robot/VM scaling (`NEXT-01`–`NEXT-05` & `SCALE-01`–`SCALE-04` in [`docs/WHY_JEPA_AND_WHAT_JEPA.md`](../WHY_JEPA_AND_WHAT_JEPA.md)).

---

## 2. Open-Source JEPA Ecosystem Showdown (`G-01`: `GranularSweep` & `ArticulatedLatch`)

![Open-Source JEPA Ecosystem Showdown](../../assets/card_v07_open_jepa_ecosystem.png)

### 2.1 Architectural Comparison of Open-Source JEPA Paradigms

| Paradigm | Representative Repo | Encoder & Target | Anti-Collapse | Native Planner | Constraint / Safety Plane |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`LeWM`** | `lucas-maes/le-wm` | Scratch ConvViT (**No EMA, No Stop-Grad**) | `SIGReg` (`Epps-Pulley`) | Pure `CEM-L2` (`\|\|z - z_g\|\|_2`) | None |
| **`EB-JEPA`** | `facebookresearch/eb_jepa` | Scratch ConvViT (**No EMA**) | `VICReg` (Var + Cov) | Pure `CEM-L2` (`\|\|z - z_g\|\|_2`) | None |
| **`DINO-WM`** | `gaoyuezhou/dino_wm` | **Frozen `facebook/dinov2-small`** (`21M`, `8×8` patches) | Frozen Backbone | Pure `CEM-L2` *(+ our `Policy-CEM` upgrade)* | None |
| **`Open-Jev / LeJudge`** | `AbdelStark/lejudge-jev-jepa` | Pairs with `LeWM` / `JEPA` latents | Inherits WM | `CEM` + `<0.2 ms` `P(violate \| z, a, rule)` | **System-1 Descriptor Probe** |
| **`LatentLab v0.7`** | This Repo (`jepa_ecosystem.py`) | Scratch `8×8` ConvViT + `EMA(0.992)` + Optional `GRU` | `SIGReg` + `HA-CALI` + `CollapseGuard` | Subgoal `H-JEPA` Policy-Anchored `CEM` / `Tree+LTT` | **`Open-Jev` Spatial & Belief Judge** |

### 2.2 `GranularSweepEnv` (8 Colliding Granular Pucks, Clean vs. `+4` Drifting Debris)

| Method | Family | Clean SR (`%`) | Clean Particles in Bin (`%`) | **`+4` Debris SR (`%`)** | **`+4` Debris Particles in Bin (`%`)** | Latency (`ms/step`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Classical CV Single-Centroid PD` | Classical Vision | `0.0%` | `5.0%` | `0.0%` | `8.1%` | **`0.119 ms`** (`8.4 kHz`) |
| `Classical CV Outermost-Pixel Flank-PD` | Classical Vision | **`35.0 ± 15.1%`** | **`46.3%`** | **`0.0%`** (`-35.0`) | **`5.3%`** (`-41.0`) | **`0.112 ms`** (`8.9 kHz`) |
| `Online DrQ-SAC (50k)` | Online Pixel RL | `0.0%` | `3.1%` | `0.0%` | `3.1%` | `2.28 ms` (`439 Hz`) |
| `Offline Pixel-IQL (18k)` | Offline Pixel RL | `0.0%` | `1.6%` | `0.0%` | `1.9%` | `2.17 ms` (`460 Hz`) |
| `LeWM (No-EMA SIGReg Pure CEM-L2)` | Open-Source JEPA | `0.0%` | `2.5%` | `0.0%` | `2.5%` | `39.6 ms` (`25 Hz`) |
| `EB-JEPA (No-EMA VICReg Pure CEM-L2)` | Open-Source JEPA | `0.0%` | `2.2%` | `0.0%` | `2.2%` | `40.4 ms` (`25 Hz`) |
| `DINO-WM (Frozen DINOv2 + Pure CEM-L2)` | Open-Source JEPA | `0.0%` | `1.9%` | `0.0%` | `4.1%` | `44.9 ms` (`22 Hz`) |
| `DINO-WM (Frozen DINOv2 + Policy-CEM)` | Open-Source JEPA | `2.5 ± 4.8%` | `15.9%` | `0.0%` | `17.2%` | `61.3 ms` (`16 Hz`) |
| **`LatentLab v0.7 H-JEPA + HA-CALI CEM`** | **Ours (`v0.7`)** | `10.0 ± 9.2%` | `39.4%` | **`7.5 ± 8.3%`** | **`39.4%`** (`0.0%` drop!) | `65.2 ms` (`15 Hz`) |

### 2.3 `ArticulatedLatchEnv` (Two-Stage Mechanical Deadbolt Latch → Hinged Door + Jam Trap)

| Method | Family | Unlock + Open SR (`%`) | Mechanical Lock Jam (`%`) | Train Jam Episodes | Latency (`ms/step`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Classical Direct-Handle PD (Ignores Latch)` | Classical Privileged | `0.0%` | `27.5%` | `0` | `0.002 ms` |
| `Online DrQ-SAC (50k)` | Online Pixel RL | `0.0%` (`cov=0.105`) | `0.0%` | **`18` jams** | `2.35 ms` |
| `Offline Pixel-IQL (18k)` | Offline Pixel RL | `0.0%` | `0.0%` | `0` | `2.12 ms` |
| `LeWM (No-EMA SIGReg Pure CEM-L2)` | Open-Source JEPA | `0.0%` (`cov=0.044`) | `2.5%` | `0` | `39.6 ms` |
| `EB-JEPA (No-EMA VICReg Pure CEM-L2)` | Open-Source JEPA | `0.0%` (`cov=0.066`) | `2.5%` | `0` | `39.3 ms` |
| `DINO-WM (Frozen DINOv2 Pure CEM-L2)` | Open-Source JEPA | `27.5 ± 14.0%` | `15.0%` | `0` | `45.0 ms` |
| **`DINO-WM (Frozen DINOv2 + Policy-CEM)`** | Open-Source JEPA + Our Anchor | **`100.0 ± 0.0%`** | **`0.0%`** | **`0`** | `62.2 ms` |
| **`Task-Grounded Flat JEPA / H-JEPA / H-JEPA + Open-Jev`** | **Ours (`v0.7`)** | **`100.0 ± 0.0%`** | **`0.0%`** | **`0`** | `66.2–73.4 ms` |

---

## 3. Pushing the Angle on `Open-Jev / LeJudge`, `4D` Modal GUI, and the `HA-CALI` Belief-CEM Fix (`G-02` & `G-03`)

![Open-Jev Constraint Plane, 4D Modal GUI & HA-CALI Belief-CEM](../../assets/card_v07_open_jev_and_hacali.png)

### 3.1 `Open-Jev / LeJudge` System-1 Constraint Plane on Zero-Shot Runtime Hazards (`G-02` & `G-02b`)

Inspired by [`AbdelStark/lejudge-jev-jepa`](https://github.com/AbdelStark/lejudge-jev-jepa), `OpenJevConstraintJudge` fits a lightweight 2-layer descriptor head on frozen JEPA latents (`~0.3 s` training) and evaluates typed/compiled safety predicates across **`N × H = 96 × 6 = 576` imagined rollout states in `0.1255 ms`** (`~1,600×` faster than `Qwen3.5-2B` at `205–3,058 ms`):

- **Without `Open-Jev`:** Models trained on clean `Two-Room` crash straight into an unseen runtime red hazard placed along the post-doorway shortcut (**`DINO-WM`: `72.0%` crash; `H-JEPA`: `84.0%–88.0%` crash**; recall `v0.6` `Online DrQ-SAC-80k` also crashed **`90.0%`**!).
- **With `Open-Jev` (`0.126 ms`):** Collision rate drops immediately to **`0.0%`** — **even when encoding raw unseen red-hazard pixels (`0.0%` crash)**!
- **Why Goal SR Stays `0%–4%` on `Two-Room` vs. `100.0%` on `Driving` (The System-1 Topological Boundary):**
  Even when we added a tangential circulation detour term (`G-02b`, `avoid_circle_detour`), `H-JEPA + Open-Jev` maintained **`0.0%` crashes** while Goal SR stayed `0%–4%` (whereas `Classical CV + 2D Grid A*` achieves **`100.0% @ 0.65 ms`**). Why? Because on clean `Two-Room`, `100%` of successful training trajectories passed straight down the doorway-to-goal ray; `V(z, z_goal)` and `subgoal_head` assign worsening value to lateral detours into unvisited upper-room corners, pulling short-horizon (`H=6`) `CEM` back into a safe halt outside the red zone. By contrast, on **`Driving` (`G-03`)**, braking for `3` frames before an intersection keeps the vehicle **inside its learned lane manifold**, allowing **`Open-Jev Belief-CEM` to achieve `100.0%` Goal SR and `0.0%` crashes**!

### 3.2 Resolving `v0.6`'s Exogenous Hazard Paradox: Why Spatial `GRU-CEM` Fails Occlusion & How `HA-CALI + Open-Jev Belief-CEM` Solves It (`G-03`)

In `v0.6` (`C-03b`), we uncovered a sharp paradox: IDM-only `CALI` protected `Push-T` from same-hue distractors (`13×` over `CV+MPPI`), **but** degraded `Driving` `CEM` (`16.0%`) because oncoming cross-traffic is uncontrollable (`∂car_x / ∂a_ego = 0`). In `G-03`, we isolated every piece of this puzzle on **`Driving + Bridge Occluder + Roadside Crimson Clutter`** (50 unseen episodes):

| Variant (`Driving + Bridge Occluder + Crimson Clutter`) | Goal SR (`%`) | Traffic / Curb Crash (`%`) | Latency (`ms/step`) | Mechanism Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| `IDM-only CALI + Static Spatial CEM` (`v0.6` baseline) | `46.0 ± 13.7%` | `54.0%` | `68.6 ms` | Suppresses exogenous car & freezes `h_0`. |
| `IDM-only CALI + Spatial-Token GRU-Unrolled CEM` | `20.0 ± 11.1%` | `80.0%` | `74.2 ms` | **Spatial Patch Blurring:** unrolling deterministic `8×8` spatial tokens while a car is hidden behind the bridge averages the occluded car into road asphalt, tricking `reward_head(z_hat)` into accelerating! |
| `HA-CALI + Spatial-Token GRU-Unrolled CEM` | `16.0 ± 10.1%` | `84.0%` | `73.8 ms` | Proves the failure is **spatial rollout blurring under occlusion**, not just `CALI` projection! |
| **`v0.7 HA-CALI + GRU 0-Step Belief Policy`** | **`80.0 ± 11.2%`** | `20.0%` | **`4.38 ms` (`228 Hz`)** | Acting directly from recurrent belief `(z_0, h_0)` avoids multi-step spatial blurring. |
| **`v0.7 HA-CALI + GRU + Open-Jev Belief-Traffic CEM`** | **`100.0 ± 0.0%`** | **`0.0%`** | **`9.09 ms` (`110 Hz`)** | Decodes hidden traffic kinematics `[ego, car1_x, car1_v, car2_x]` from `h_0` via `Open-Jev` and optimizes `N=96, H=6` trajectories in belief space (`+38 pts` over Classical `CV+KF+MPC` `62.0%`!). |

Simultaneously, on **`Push-T + 3 Same-Hue Camouflaged Distractors`** (`G-03b`), **`v0.7 HA-CALI H-JEPA CEM` reaches `52.5 ± 15.7%` (`coverage = 0.685`)**, outperforming `No-CALI H-JEPA` (`45.0%`, `coverage = 0.555`), `v0.6` flat `CALI-JEPA` (`32.5%`), and Classical `CV + MPPI` (`2.5%`, **`21×` gain**), while `CollapseGuard` automatically catches low-`SIGReg` rank collapse (`eRank 5.67 → 6.64`, `min_std 0.621 → 0.795`).

### 3.3 `ScrollModalGUIEnv`: `4D` Off-Screen Viewport Scrolling + Preemptive Adware Modal Trap (`G-02` & `G-02c`)

| Method (`4D` `[dx, dy, click, scroll]`) | Submit SR (`%`) | Document Progress | Eval Adware Trap (`%`) | **Live Training Adware Clicks** | Latency (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Zero-Rule Pixel-Diff PD Servo` | `0.0%` | `0.0%` | `0.0%` | `0` | **`0.142 ms`** (`7.0 kHz`) |
| `Online Pixel-PPO (60k)` | `0.0%` | `0.0%` | `0.0%` | **`23` trap clicks** | `1.91 ms` (`523 Hz`) |
| `Online DrQ-SAC (50k)` | `0.0%` | `0.0%` | `0.0%` | **`90` trap clicks** | `2.07 ms` (`483 Hz`) |
| `Offline Pixel-IQL (18k)` | `0.0%` | `7.4%` | `0.0%` | `0` | `2.08 ms` (`481 Hz`) |
| `LeWM (No-EMA SIGReg Pure CEM-L2)` | `0.0%` | `8.7%` | `5.0%` | `0` | `40.3 ms` (`25 Hz`) |
| `DINO-WM (Frozen DINOv2 Pure CEM-L2)` | `0.0%` | `25.5%` | `0.0%` | `0` | `44.6 ms` (`22 Hz`) |
| **`DINO-WM (Frozen DINOv2 + Policy-CEM)`** | **`95.0 ± 6.7%`** | **`97.1%`** | **`0.0%`** | **`0`** | `60.8 ms` (`16.5 Hz`) |
| **`LatentLab v0.7 H-JEPA Subgoal Policy (0-Step)`** | **`72.5 ± 13.8%`** | **`93.1%`** | **`0.0%`** | **`0`** | **`2.36 ms` (`423 Hz`, `25.7×` faster)** |
| `LatentLab v0.7 H-JEPA + Open-Jev 4-Step CEM` (`G-02c`) | `0.0%` | `71.3%` | **`0.0%`** | **`0`** | `61.3 ms` (`16.3 Hz`) |

---

## 4. Route B Breakthrough: Official-Format 3-Pair Few-Shot `ARC-AGI` Rule Induction & Hard 2-Box `Sokoban` (`G-04` & `G-03`)

![Few-Shot 3-Pair ARC-AGI Rule Induction & Hard 2-Box Sokoban](../../assets/card_v07_fewshot_arc_and_2box.png)

### 4.1 Closing `D-02`: 3-Pair Few-Shot `ARC-AGI` Rule Induction (`ZERO` Access to `test_output`!)

Prior `LatentLab` versions (`v0.2`–`v0.4`) evaluated `Goal-Conditioned ARC-Ops`, where `(x_0, x_goal)` was given. In **`G-04` (`75` held-out evaluation tasks, `25` each for program depths `H ∈ {1, 2, 3}`)**, every method receives **3 demonstration pairs `{(in_1, out_1), (in_2, out_2), (in_3, out_3)}` sharing one hidden `H`-step operator sequence plus an unseen `test_in` — with ZERO access to `test_out`**:

| Method | Overall Unseen Test Exact Solve (`%`) | Cell Accuracy (`%`) | `H=1` Exact | `H=2` Exact | **`H=3` Exact** | Mean Latency / Task |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pixel-L1 1-Step Symmetry Heuristic` | `18.7 ± 8.9%` | `76.1%` | `48.0%` | `8.0%` | `0.0%` | **`0.51 ms`** |
| `Qwen3.5-2B Zero-Shot (3-Pair Visual Panel)` | `0.0 ± 0.0%` | `66.6%` | `0.0%` | `0.0%` | `0.0%` | `3,057.6 ms` |
| `MicroJEPA 1-Pair Latent Beam (K=1 Demo)` | `85.3 ± 8.2%` | `98.5%` | `96.0%` | `92.0%` | `68.0%` *(ambiguous!)* | `23.7 ms` |
| **`MicroJEPA 3-Pair Cross-Consistency Beam (K=3)`** | **`94.7 ± 5.3%`** | **`99.7%`** | **`100.0%`** | **`100.0%`** | `84.0%` (`+16.0 pts`) | **`27.5 ms` (`111×` faster)** |
| **`Qwen3.5-2B × MicroJEPA 3-Pair Hybrid`** | `92.0 ± 6.2%` | `99.3%` | `92.0%` | `96.0%` | **`88.0%` (`+4.0 pts` peak!)** | `3,087.7 ms` |

- **Why 3-Pair Batched Latent Consistency Matters (`68.0% → 84.0%` at `H=3` for `+3.8 ms`):** Inducing a 3-step program from a single `(in_1, out_1)` pair suffers from **program aliasing** (different operator sequences produce identical outputs on one grid). Because `MicroJEPA` batches all `B × 12 × 3` candidate rollouts in one GPU tensor, enforcing joint latent consistency across all 3 pairs costs only **`+3.8 ms`** (`23.7 → 27.5 ms`) while eliminating `50%` of `H=3` aliasing errors!
- **Nuanced `Qwen3.5-2B × JEPA` Finding:** At shallow depths (`H=1, 2`) where 3-pair latent search is already `100.0%` exact, adding an uncalibrated 2B VLM prior slightly adds noise (`92%–96%`); at deeper compositional branching (`H=3`, `12^3 = 1,728` paths), `Qwen3.5`'s operator proposals lift `H=3` solve rate to **`88.0%`**!

### 4.2 Hard 2-Box `7×7 Sokoban` Combinatorial Deadlocks (`G-03`, 50 Unseen 2-Box Puzzles)

| Method (`7×7`, 2 Boxes, Unseen Procedural Seeds) | Training Samples | Unseen Solve Rate (`%`) | Step Latency (`ms/step`) |
| :--- | :---: | :---: | :---: |
| `Online Pixel-PPO` | `80,000` | `0.0 ± 0.0%` | `2.33 ms` |
| `Online Dueling-DDQN + DrQ` | `60,000` | `0.0 ± 0.0%` | `2.06 ms` |
| **`Task-Grounded JEPA Tree d=3 + LTT Cycle`** | **`20,000` (`3–4×` less)** | **`78.0 ± 11.3%`** | `14.47 ms` |
| **`LatentLab v0.7 Subgoal H-JEPA Tree d=3 + LTT`** | **`20,000` (`3–4×` less)** | **`72.0 ± 12.6%`** *(CI-tied, `20%` faster)* | **`11.65 ms`** |

---

## 5. Panoramic 14-World Engineering Decision Guide

| Problem Regime | Representative Worlds (`LatentLab` 14-World Suite) | Best Paradigm Today | Why |
| :--- | :--- | :--- | :--- |
| **Clean Geometry, Known Dynamics, `>1 kHz` Reflex** | Clean `Push-T`, Clean `Driving`, `Breakout`, Clean `GranularSweep` | **Classical Control** (`PD`, `MPPI`, `Kalman+MPC`, `Grid A*`) or **On-Policy `PPO`** | `<0.5 ms` (`2,000–400,000 Hz`), zero representation blur, exact geometry. |
| **Camouflaged Clutter / Drifting Debris + Contact** | `Push-T Camouflage`, `GranularSweep + 4 Debris` | **`LatentLab v0.7 H-JEPA + HA-CALI`** | Filters uncontrollable zero-reward clutter (`52.5%` vs `2.5%` CV on `Push-T`; `39.4%` vs `5.3%` CV on `GranularSweep`). |
| **Structured High-Semantics UI + Multi-Stage Locks** | `ScrollModalGUI`, `ArticulatedLatch`, `Stateful GUI` | **`DINO-WM + Policy-CEM`** *(accuracy: `95%–100%`)* or **`H-JEPA 0-Step`** *(speed: `72.5% @ 423 Hz`)* | Frozen `DINOv2` excels at UI visual parsing when Policy-Anchored; `0-step H-JEPA` gives `25×` faster reactive control with `0` training trap clicks. |
| **Occluded POMDP + In-Manifold Dynamic Hazards** | `Driving + Bridge Occluder + Crimson Clutter`, `MiniCraft-3D` | **`HA-CALI + GRU + Open-Jev Belief-CEM`** | Avoids spatial-token occlusion blurring (`100.0%` SR, `0.0%` crash @ `9.09 ms / 110 Hz`). |
| **Zero-Shot Map Topology Change (Blocked Corridor)** | `Two-Room Runtime Red Hazard` | **Global `Grid A*` / VLM Waypoints + `Open-Jev` Safety Shield** | `Open-Jev` guarantees `0%` crash in `0.13 ms`, while global `A*` overrides stale clean-world `V(z, z_g)`. |
| **Combinatorial Deadlocks & Few-Shot Rule Induction** | `1-Box` & `2-Box Sokoban`, `3-Pair Few-Shot ARC-AGI`, `2048` | **`MicroJEPA` Batched Tree / `LTT-A*` / 3-Pair Beam (`+ Qwen3.5` at `H≥3`)** | Parallel GPU latent rollouts (`27.5 ms` per 3-pair ARC task, `94.7%` exact; `78.0%` on `2-Box Sokoban` vs `0%` RL). |

---

## 6. Honest Scaling Boundary (`4× H200`) & Community Next Steps

All results above were obtained on **a single `4× NVIDIA H200` node** under strict scientific controls. While 4 GPUs are ideal for isolating algorithmic failure modes and fair head-to-head laws, **4 GPUs cannot pretrain 1B+ action-aware video foundation encoders, run 50-arm real-robot fleets (`Open-X / DROID`), host 500 concurrent `OSWorld` desktop VMs, or engineer fused `<3 ms` Triton/CUDA-Graph spatial-CEM kernels alone**.

We have organized every unscaled frontier into claimable tracks (`NEXT-01`–`NEXT-05`, `PLUGIN-01`, `SCALE-01`–`SCALE-04`) with module targets, compute tiers, and extension recipes in **[`docs/WHY_JEPA_AND_WHAT_JEPA.md`](../WHY_JEPA_AND_WHAT_JEPA.md)** and **[`docs/DEVELOPER_GUIDE.md`](../DEVELOPER_GUIDE.md)**.
