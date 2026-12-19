# Latent Journey: Why JEPA, and What JEPA?

### *Merged 7-Family Baselines, Fixed-Setting Preliminary Conclusions & Open Community Debates (`v0.8.0`)*

> **One-Line Premise:** We do **not** chase SOTA leaderboards with private datasets or mismatched compute. Across **14 fixed-budget closed-loop diagnostic tasks** (plus 3 real-world `384×384` held-out suites) and **65 raw JSON logs** in [`benchmarks/`](../benchmarks/), we compare **18 merged baselines across 7 paradigm families** (`latent_journey.list_baselines()`) to answer two questions that divide the control, RL, and world-model communities today:
> 1. **`Why JEPA?`** — When `>1 kHz` Classical Control, `500 Hz` Model-Free RL, Pixel Diffusion/AR, and Multimodal VLMs already exist, where is a latent world model genuinely irreplaceable (and where is it overkill)?
> 2. **`What JEPA?`** — Why do minimalist open-source JEPAs (`LeWM`, `EB-JEPA`, vanilla `DINO-WM`, unanchored Dyna-RL) collapse to `0%` on non-convex tasks? Which failures are simply **wrong optimization/usage (`~75%`)** vs. **hard architectural limits (`~25%`)** that next-gen JEPA must build?

---

## 1. Merged 7-Family Baseline Scorecard (Locked Budgets, Same Seeds, Full Latency & Safety)

Every method below is registered in [`latentlab/models/unified_baselines.py`](../latentlab/models/unified_baselines.py) (`python scripts/run_latent_journey.py --list`). Offline methods share **identical `18k–20k` mixed transition buffers** (`0` online crashes); online RL runs `50k–100k` live steps.

| Diagnostic Task (What It Tests) | **1. Classical Control** *(0 Data, CV/State)* | **2–3. Model-Free RL** *(`PPO` / `DrQ-SAC` / `IQL`)* | **4. Pixel Gen-WM & VLM** *(`FlowDiff` / `Qwen3.5-2B`)* | **5. Minimal Open-JEPA** *(`LeWM` / `EB-JEPA` `CEM-L2`)* | **6. Frozen `DINO-WM`** *(`Pure L2` → `+Policy-CEM`)* | **7. Next-Gen `JEPA + Open-Jev`** *(`HA-CALI` / `H-JEPA` / `LTT`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean `Breakout` & Clean `Push-T`** *(High-speed reflex & clean geometry)* | **`12.28 @ 0.09 ms`**<br>**`70.0% @ 3.7 ms`** | **`12.43 @ 1.9 ms`** (`PPO-100k`)<br>`7.5%` (`SAC-80k`) | — | — | — | `8.47` (`20k` `JEPA-TG`)<br>`45.0–57.5%` (`2.2–65 ms`) |
| **`Push-T` Same-Hue Camouflage** *(Controllable object vs same-color clutter)* | `2.5%` (`-67.5 pts` CV collapse!) | `5.0%` (`SAC-80k`)<br>`0.0%` (`IQL-20k`) | — | — | — | **`52.5% @ 64 ms`** (`HA-CALI`, **`21×` CV**, `0` crashes) |
| **`GranularSweep + 4 Debris`** *(Multi-body deformable pile + clutter)* | `0.0%` SR / `5.3%` bin (`-35 pts` from clean `35%`) | `0.0%` SR / `3.1%` bin (`SAC-50k`, `IQL-18k`) | — | `0.0%` SR / `2.5%` bin *(non-collapsed `eRank 19–63`!)* | `0.0%` → `0.0%` SR<br>(`4.1%` → `17.2%` bin) | **`7.5%` SR / `39.4%` bin** (**`0%` clutter drop, `2.3×` DINO**) |
| **`ArticulatedLatch`** *(2-stage deadbolt → door + jam trap)* | `0.0%` (`27.5%` lock jam, direct PD) | `0.0%` (`18` live train jams in `SAC-50k`) | — | `0.0%` (`2.5%` jam, `LeWM` & `EB-JEPA`) | `27.5%` (`15%` jam) → **`100.0%` (`0%` jam)** | **`100.0%` (`0%` jam)** (`H-JEPA + Open-Jev`) |
| **`4D ScrollModalGUI`** *(Off-screen scroll + adware popup trap)* | `0.0% @ 0.14 ms` (target off-screen) | `0.0%` (`23–90` live adware clicks in `PPO`/`SAC`!) | — | `0.0%` (`5.0%` adware trap, `LeWM`) | `0.0%` → **`95.0% @ 60.8 ms`** (`0%` trap) | **`72.5% @ 2.36 ms (423 Hz)`** (`25.7×` faster, `0` traps) |
| **`Driving` Bridge Occluder + Clutter** *(Occluded POMDP + exogenous lethal traffic)* | `62.0% @ 0.27 ms` (`CV+KF+MPC`, `-38 pts` clutter drop) | `6.0%` (`SAC-80k`, **`7,800` train crashes!**) | — | — | — | `16.0%` (Spatial CEM) → **`100.0% @ 9.1 ms` (`0%` crash, `Open-Jev Belief-CEM`)** |
| **`Two-Room` 0-Shot Runtime Hazard** *(Unseen obstacle blocking sole corridor)* | **`100.0% @ 0.65 ms`** (`CV + Global Grid A*`) | `10.0%` (`90%` crash, `SAC-80k`)<br>*`JEPA+IQL` clean: **`57.5%`*** | — | `0.0%` (`0%` crash w/ `Open-Jev`) | `0.0%` (`72%` crash w/o `Open-Jev`) | **`0.0%` crash (`0.13 ms Open-Jev`)**, `4.0%` detour SR *(needs global `A*`)* |
| **Hard 2-Box `7×7 Sokoban`** *(50 unseen combinatorial deadlock puzzles)* | `100%` *(privileged symbolic BFS sim only)* | `0.0%` (`PPO-80k` & `DDQN-60k` from pixels) | `37.5%` (`FlowDiff` 1-box) / `0%` (`VQ-AR`, `Qwen3.5`) | — | — | **`78.0% @ 14.5 ms`** (`20k` `Tree+LTT`) / **`72.0% @ 11.6 ms`** (`H-JEPA`) |
| **3-Pair Few-Shot `ARC-AGI`** *(0 access to `test_output`, 12-op DSL)* | `18.7% @ 0.51 ms` (Pixel-L1 symmetry) | — | `0.0% @ 3,058 ms` (`Qwen3.5-2B` 0-shot) | — | — | **`94.7% @ 27.5 ms`** (`3-Pair JEPA`, **`111×` faster**; `H=3` `Qwen3.5×JEPA` **`88.0%`**) |
| **`2048` Stochastic Strategy** *(Fair tuned `lr` & `WTA K=3` ensemble)* | — *(privileged sim 2-ply: `8,260`)* | `2,509` (`DDQN-80k`)<br>`931` (`PPO-100k`) | **`5,532 @ 66.2 ms`** (`FlowDiff` tuned) · `724` (`Qwen` LoRA) | — | — | **`5,243 @ 15.1 ms`** (`4.4×` faster, CI-tied; `d=4` `4,909`, peak `10,856`) |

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
- **Official-Format 3-Pair Few-Shot `ARC-AGI` (`0` access to `test_output`):** Batched 3-pair cross-consistency search solves **`94.7%` in `27.5 ms/task`** (`+16 pts` over 1-pair at `H=3` by eliminating program aliasing for just `+3.8 ms`), while `Qwen3.5-2B` (`0%` alone at `3,058 ms`) + `MicroJEPA` lifts `H=3` compositional solve rate to **`88.0%`**.

![Few-Shot 3-Pair ARC-AGI Rule Induction and 2-Box Sokoban](../assets/card_v07_fewshot_arc_and_2box.png)

### Thesis 4: JEPA's Third Moat Is Serving as RL's Eyes and VLM's Physics Verifier
Pure pixel Offline RL (`IQL` / `TD3+BC`) scores **`0.0%` at `20k` samples** because scalar TD backups starve visual encoders. **Freezing a 20k-sample JEPA encoder and training `Latent-IQL` for `10.3 seconds` jumps `Two-Room` from `0.0% → 57.5% @ 2.13 ms (470 Hz)`** — giving RL speed with JEPA sample efficiency.

---

## 3. Part II — `What JEPA?` (Five Preliminary Conclusions & The `75% / 25%` Split)

![Open-Source JEPA Ecosystem and Open-Jev Constraint Plane](../assets/card_v07_open_jepa_ecosystem.png)

### Thesis 5: Non-Collapsed ≠ Plannable — Why Minimalist 2-Term Open-Source JEPAs (`LeWM`, `EB-JEPA`) Score `0%`
Using `CollapseGuard`, we verified that `LeWM` (`SIGReg`, `eRank=22.7`) and `EB-JEPA` (`VICReg`, `eRank=147.5`) **do not collapse** without EMA. Yet under their native `||z_pred - z_goal||_2` `CEM-L2` planner, **both score `0.0%` across `GranularSweep`, `ArticulatedLatch`, `Two-Room`, and `4D ScrollModalGUI`**. Any task with a non-monotonic causal bottleneck (flanking behind pucks, sliding an upward latch before pulling a door down, closing a modal before scrolling) temporarily *increases* Euclidean distance to `z_goal`.

### Thesis 6: `~75%` of "JEPA Control Failures" Are Usage Errors (The LLM RLHF Trust-Region Parallel)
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

### Thesis 9: Three Hidden Training Cliffs & The `~25%` Hard Architectural Bottlenecks Next-Gen JEPA Must Solve
- **Three Training Cliffs We Mapped:** (i) **Fake-`eRank`** (`eRank=57–69` on dead `0.0002`-std encoders) & **`EMA=0.90` Death Valley** → fixed by `SIGReg(0.10) + EMA(0.992) + CollapseGuard`; (ii) **`100%` Narrow-Expert `-98.2%` Hallucination Cliff** → fixed by `30:70–70:30` Expert:Play + staged `50:50` warm-IDM for passive video; (iii) **IDM-only `CALI` Exogenous Hazard Paradox** → fixed by joint `IDM + Hazard V/R` (`HA-CALI`).
- **The `~25%` True Next-Gen Architecture Frontier (`NEXT-01`–`NEXT-05`):** Even with optimal anchoring, current `8×8` deterministic pooled JEPAs cannot see sub-patch `SE(2)` rotation (`Push-T` angle `R² = -14.7`), blur permutation-invariant particle sets (`NEXT-01` Object-Slots), mean-blur occluded multi-modal traffic in spatial tokens (`NEXT-02` Stochastic Residuals), drift across binary UI modal jumps (`NEXT-03` Jump-JEPA), forget rear-camera 3D objects (`NEXT-04` `SLAM-JEPA`), and spend `40–65 ms` in eager PyTorch `CEM` (`NEXT-05` `<3 ms` CUDA-Graph/Triton kernels).

---

## 4. Five Open Community Discussion & "Prove Us Wrong" Challenges

We invite researchers working on JEPA, RL, Diffusion Policy, VLM agents, and Classical Control to challenge or extend these findings under our **4-Lock Fixed-Setting Protocol** ([`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)):

1. **Challenge 1 (`What JEPA` — Object-Slots vs. High-Res Patches):** Can an Object-Slot / Particle-Graph JEPA (`NEXT-01`) or unpooled `16×16` `SE(2)`-equivariant latent lift `GranularSweep (+4 Debris)` from `7.5% → >50%` and `Push-T Camouflage` from `52.5% → >80%` under the exact locked `18k` transition budget?
2. **Challenge 2 (`What JEPA` — Stochastic Spatial Rollouts):** Can discrete VQ or flow-matching latent residuals (`NEXT-02`) stop spatial patch blurring behind the `DrivingOccluder` bridge (`16% → >80%`) *without* needing an explicit `Open-Jev` belief-kinematic head?
3. **Challenge 3 (`What JEPA` — Foundation LoRA + `HA-CALI`):** Does fine-tuning only the top 2 blocks of `DINOv2` / `V-JEPA 2.1` with `HA-CALI` (`SCALE-01`) give the best of both worlds (`95%` 4D UI + `>40%` colliding particle clutter)?
4. **Challenge 4 (`Why JEPA` — `<3 ms` Systems Barrier):** Can `torch.compile` + CUDA Graphs / Triton (`NEXT-05`) compress `N=96, H=6` spatial `CEM + Open-Jev` below **`3.0 ms/step` (`>330 Hz`)** on a single GPU?
5. **Challenge 5 (`Why JEPA` — New "JEPA-Breaker" Probes):** Can you design a 40-line CPU-fast task ([Issue Template](../.github/ISSUE_TEMPLATE/new_diagnostic_probe.md)) that breaks `H-JEPA + HA-CALI + Open-Jev` where humans or simple heuristics succeed easily?

---

## 5. Deep-Dive Technical Appendices (`docs/deep_dives/`)

- [`JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md`](deep_dives/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md) — Full `Wave G` (`LeWM`, `EB-JEPA`, `DINO-WM`, `Open-Jev`, 3-Pair Few-Shot ARC & 2-Box Sokoban) tables.
- [`CONTROL_VS_RL_VS_JEPA.md`](deep_dives/CONTROL_VS_RL_VS_JEPA.md) — Full `Wave F` Classical Control (`PD`, `MPPI`, `KF+MPC`, `Grid A*`) vs. Online/Offline RL latency & accuracy study.
- [`COMMUNITY_PROBES_AND_DATAMIX.md`](deep_dives/COMMUNITY_PROBES_AND_DATAMIX.md) — Full `Wave E` real-scenario probes, `IntPhys 2 VoE`, and the 3 Data-Mix scaling laws.
- [`LATENT_SPACE_SCIENCE_REPORT.md`](deep_dives/LATENT_SPACE_SCIENCE_REPORT.md) — Full `Waves A–D` collapse phase map, Fake-`eRank`, `EMA=0.90` Death Valley, `36×` policy anchoring, `WTA K=3`, and `Pretrain → SFT → RL`.
- [`BESTPAPER_EVALUATION.md`](deep_dives/BESTPAPER_EVALUATION.md) · [`JEPA_LINEAGE_AND_PARADIGM.md`](deep_dives/JEPA_LINEAGE_AND_PARADIGM.md) · [`ARCHITECTURE.md`](deep_dives/ARCHITECTURE.md) · [`MINECRAFT_AND_GAMES_SDK.md`](deep_dives/MINECRAFT_AND_GAMES_SDK.md).
