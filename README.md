<div align="center">

# Latent Journey

### *Charting How Future Action-Conditioned JEPA Should Be Built — Through Fixed-Budget, Fair Multi-Paradigm Probes Across 14 Meaningful Control and Reasoning Tasks*

**Not a SOTA leaderboard: locking data budgets, evaluation seeds, latency accounting, and safety violations to compare JEPA, Open-Jev, Classical Control, RL, Diffusion/AR, and VLMs fairly — so wins and failures alike tell us how next-gen latent world models must be built.**

[![Tests](https://img.shields.io/badge/Local_Checks-ruff_0_%7C_pytest_11%2F11-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v0.8.0-1A73E8.svg)](pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-Fixed_Budget_%26_Fair_Comparison-0B57D0.svg)](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Backbone](https://img.shields.io/badge/Encoders-Scratch_%7C_DINOv2_%7C_V--JEPA_2-6E56CF.svg)](https://huggingface.co/facebook/vjepa2-vitg-fpc64-384)

<br/>

**[中文版 (README_ZH)](README_ZH.md) · [14-Task Panorama & Open-JEPA/Jev Ecosystem](docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md) · [Developer Guide, Next TODOs & Community Protocol](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md) · [Classical Control vs RL vs JEPA](docs/CONTROL_VS_RL_VS_JEPA.md) · [Probes & Data-Mix Laws](docs/COMMUNITY_PROBES_AND_DATAMIX.md) · [Latent Space Science](docs/LATENT_SPACE_SCIENCE_REPORT.md) · [Collaborator Sync](docs/COLLABORATOR_SYNC.md) · [Interactive Board](demo/collaborator_board.html) · [Interactive Demo](demo/index.html)**

<br/>

> *"We do not chase SOTA numbers with hidden data or mismatched budgets. Under fixed settings, a clean failure mode of JEPA teaches us more about what future latent world models need than another cherry-picked benchmark win."*

<br/>

<img src="assets/card_fair_regime_scorecard.png" alt="LatentLab Fair 6-Axis Paradigm Scorecard" width="94%"/>

*Controlled 4-paradigm comparison on 4× local NVIDIA H200 GPUs (BF16): `JEPA` vs. cleanly trained `FlowDiff-WM`, `VQ-AR GPT`, zero-shot `Qwen3.5-2B`, and `Qwen3.5 × JEPA` hybrid.*

</div>

---

## Start Here — Collaborator, Developer & Code-Agent Docs

- **[`docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md`](docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md)** — **`v0.7` What JEPA Can Do, What Breaks It & Open-Source JEPA / `Jev` Showdown (`4× H200`, 14 closed-loop worlds):** Head-to-head comparison of `LeWM` (`lucas-maes/le-wm`), `EB-JEPA` (`facebookresearch/eb_jepa`), Frozen `DINO-WM` (`facebook/dinov2-small`), `Open-Jev / LeJudge` (`AbdelStark/lejudge-jev-jepa`, **`0.126 ms` per `576` states**), Classical Control, and RL across 3 new downstream worlds (`GranularSweep`, `ArticulatedLatch`, `ScrollModalGUI`), plus **`HA-CALI + GRU + Open-Jev Belief-CEM` (`100.0%` SR, `0.0%` crashes @ `9.09 ms`)**, **Hard 2-Box `Sokoban` (`78.0%` vs `0.0%` RL)**, and **Official-Format 3-Pair Few-Shot `ARC-AGI` Rule Induction (`94.7% @ 27.5 ms`, `H=3` `Qwen3.5×JEPA = 88.0%`, zero access to `test_output`)**.
- **[`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)** — **Honest `4× H200` Scaling Boundary, Developer Extension Recipes & Claimable Community TODOs (`SCALE-01`–`SCALE-06` & `PLUGIN-01`–`PLUGIN-04`):** Explicitly separates what a single `4× H200` node can prove (controlled mechanism & data-mix laws) from what requires community co-scaling (`V-JEPA 2.1`/`DINOv3` backbone tuning, `LIBERO`/`ManiSkill3`/`Open-X` robot farms, live `BrowserGym`/`OSWorld` VMs, `Waymax` multi-agent traffic, and `<3 ms` compiled CUDA-Graph/Triton spatial-CEM kernels).
- **[`docs/CONTROL_VS_RL_VS_JEPA.md`](docs/CONTROL_VS_RL_VS_JEPA.md)** — **`v0.6` Traditional Automatic Control vs. RL vs. JEPA Speed & Accuracy Showdown (`4× H200`, 7 probes):** Privileged & Pixels-Only Classical Control (`PD`, `Hybrid-PD`, `MPPI`, `APF`, `Grid A*`, `Kalman+MPC`, `Template FSM`) vs. Online/Offline RL (`PPO`, `GRU-PPO`, `DrQ-SAC`, `State-SAC`, `IQL`, `TD3+BC`, `Dueling-DDQN`) vs. `JEPA` — covering the `0.001 ms → 242 ms` (`10^6 Hz → 4 Hz`) latency spectrum, `-67.5 pts` CV camouflage collapse, `C-01b` Scalar-TD Representation Starvation proof (`JEPA + Latent-IQL: 0.0% → 57.5% @ 2.13 ms / 470 Hz`), live destructive RL exploration (`135` `[Delete]` clicks, `7,800` crashes), and `C-03b` `CALI` Exogenous Hazard Paradox.
- **[`docs/COMMUNITY_PROBES_AND_DATAMIX.md`](docs/COMMUNITY_PROBES_AND_DATAMIX.md)** — **`v0.5` Community Real-Scenario Probes & Data-Mix Laws (`4× H200`):** 4 new continuous/hybrid application worlds (`Push-T + Distractors`, `Stateful GUI CUA`, `Driving + Bridge Occluder VoE`, `Two-Room Wall`) + zero-privilege `CALI` + **3 Data-Mix Laws** (`Expert:Play` `-98.2%` narrow-expert hallucination cliff, staged `50:50` warm-IDM action-free passive video mixing, and multi-domain `IDM+CALI` preventing visual-scale dominance).
- **[`docs/LATENT_SPACE_SCIENCE_REPORT.md`](docs/LATENT_SPACE_SCIENCE_REPORT.md)** — **`v0.4` Research Synthesis (`15+` controlled experiments):** optimization reversal (`Micro +74.5%` on `2048 d=3`, `Macro LIBERO gain3 +38.7%`), fair tuned `FlowDiff-WM` check, `EMA=0.90` Death Valley, Fake `eRank`/Isotropy trap, `SIGReg+EMA`, `36×` policy-prior anchoring law, `WTA K=3` (`r=0.962`), `MiniCraft3D` GRU POMDP, `Pretrain → SFT → RL` reward hacking, and `Qwen3.5-2B` LoRA-SFT Pareto.
- **[`AGENTS.md`](AGENTS.md)** — Fast onboarding contract for coding agents (repo identity, invariants, exact verified commands, file-scope rules).
- **[`docs/JEPA_LINEAGE_AND_PARADIGM.md`](docs/JEPA_LINEAGE_AND_PARADIGM.md)** — `2023–2026` JEPA lineage (`I-JEPA` → `V-JEPA 2-AC` → `LeJEPA/SIGReg` → `LeWM` → `V-JEPA 2.1`): what's solved, what's still broken, and **whether LLM's `Pretrain → SFT → RL` transfers to JEPA**.
- **[`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md)** — Agent-ready Master Experiment State Ledger (`DONE` / `IN_PROGRESS` / `QUEUED` / `BLOCKED` / `OUT_OF_SCOPE`), **LR & Hyperparameter Sweeps (`S-00`, `S-00b`, `S-01`–`S-08`)**, Defect Registry (`D-01`–`D-12`), and **From-Scratch vs. Frozen vs. Zero-Shot (`0% Full SFT`)** provenance rules.
- **[`demo/collaborator_board.html`](demo/collaborator_board.html)** — Local static interactive board (no backend; filter by Research Pillar, log new defects/sweeps, export Markdown/JSON, or open pre-filled [GitHub Issues](.github/ISSUE_TEMPLATE/defect_or_gap.md)).
- **[`docs/BESTPAPER_EVALUATION.md`](docs/BESTPAPER_EVALUATION.md)** — Bootstrap 95% CIs, 6-variant leave-one-out anti-collapse ablation, multi-horizon crossover (`H=1..5`), failure taxonomy, and visual entropy stress tests.
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** & **[`docs/MINECRAFT_AND_GAMES_SDK.md`](docs/MINECRAFT_AND_GAMES_SDK.md)** — Exact `v0.3.0` architecture (`321.1M` macro + `13.9M` micro `JEPA-V` / `LatentAStar-LTT`) and game/MC protocol codecs.

### Two Research Pillars (Everything in This Repo Maps Here)

| Pillar | Core Question | What We Already Measured (`v0.1` → `v0.3`) | Next Priority (`v0.4` + Sweeps) |
| :--- | :--- | :--- | :--- |
| **Track 1 · Positioning** | **Why JEPA?** | • Parallel latent rollout moat: `B=128` in **`3.25 ms`** (64px) / **`40.4 ms`** (384px, `3.8×–23.9×` faster than 8/50-step diffusion).<br>• Zero-latency-tax search scaling: `Goal-Conditioned ARC-Ops` beam `1→24` jumps **`45.0% → 96.2%`** flat at `~29 ms`.<br>• **System 2 × System 1.5 synergy:** `Qwen3.5-2B × MicroJEPA` jumps English+grid ARC-Ops **`32.5% → 92.5%`**. | • **`S-06` / `D-01`:** LoRA-SFT `Qwen3.5-2B` fair Pareto frontier.<br>• **`D-02`:** Few-Shot 3-Pair ARC rule induction hybrid.<br>• **`D-08`:** 3-seed `mean ± std` statistical hardening. |
| **Track 2 · Diagnosis & Evolution** | **How to Build Next-Gen JEPA?** | • **L1 hides collapse:** removing `VICReg+SIGReg` (`-20 pts`) or `EMA` (`eRank 14.5→4.1`) *lowers* Step-1 L1 `2×–3×`; decoupled GT-IDM fixes `-52.5 pts` steganographic collusion.<br>• **Dense vs. Sparse duality:** detached JEPA wins `2048` (`3,772 > 1,846`); task-grounded `JEPA-V` wins sparse small-object games (`Breakout 23×`, `Snake 5.6×`, `MiniCraft3D +65%`).<br>• **80% search bottleneck:** `LTT-A*` lifts `H=5` **`62.5% → 75.0%`** with zero retraining; `2048 d=4` & `Sokoban` expose stochastic/deadlock limits. | • **`S-01`:** `α_task × grid (8×8→16×16)` sweep to bridge duality.<br>• **`S-02`:** Anti-collapse phase-transition map (`CollapseGuard`).<br>• **`S-03`:** Stochastic `z_eps` rollouts for `2048 d=4`.<br>• **`S-04`:** `H-JEPA` + Latent MCTS for `Sokoban` deadlocks.<br>• **`S-05`:** Multi-frame temporal memory for 3D POMDP. |

---

## Honest Scope: Probe Suites vs. Downstream Community Tracks

Most prior JEPA control evaluations stop at overly toy settings (simple 2D reachers or synthetic dots) that hide static-background collapse, small-object blindness, stochastic branching drift, and multi-step deadlocks. **LatentLab probes JEPA across realistic, application-driven control suites** — Desktop CUA (`Mind2Web+AC`), Robotics (`LIBERO`), 3D FPS (`ViZDoom`), 3D voxel exploration (`MiniCraft3D`), strategy/physics games (`2048`, `Sokoban`, `Snake`, `Breakout`), and visual operator search (`Goal-Conditioned ARC-Ops`).

| Component | Role | Status Today |
| :--- | :--- | :--- |
| **`3-Pair Few-Shot ARC Rule Induction`** (`G-04`, 12-op DSL) | `v0.7` Few-Shot Induction Probe | **Verified (`94.7% @ 27.5 ms`)** — Given 3 `(in_k, out_k)` pairs + unseen `test_in`, **zero access to `test_out`** |
| **`GranularSweep` / `ArticulatedLatch` / `ScrollModalGUI`** | `v0.7` Deformable, Kinematic & 4D CUA Probes | **Verified** — Benchmarked vs `LeWM`, `EB-JEPA`, Frozen `DINO-WM`, `Open-Jev`, Classical CV & RL (`latentlab/envs/{granular_sweep,articulated_latch,scroll_modal_gui}.py`) |
| **`Goal-Conditioned ARC-Ops`** (official `fchollet/ARC-AGI` grids, 12 ops) | Core Closed-Loop Probe | **Verified** — *Note: given `z_goal` for latent operator search (distinct from `G-04` 3-pair few-shot induction)* |
| **`Push-T` / `Stateful GUI CUA` / `Driving + Occluder` / `Two-Room`** | `v0.5` Continuous Real-Scenario Probes | **Verified** — Continuous `CEM-L2`, `CALI`, `IntPhys 2 VoE`, & 3-axis Data-Mix suite (`latentlab/envs/{pusht,gui_cua,driving,tworoom}.py`) |
| **`2048` / `Sokoban` / `Snake` / `Breakout` / `MiniCraft3D`** | Core Closed-Loop Probes | **Verified** — Raw `64×64` RGB closed-loop eval (`benchmarks/*.json`) |
| **`LIBERO` / `ViZDoom` / `Mind2Web+AC`** (`321.1M`, 384px) | Offline Held-Out Probes | **Verified (Offline)** — 1-step/3-step latent, IDM, Policy & KV-MPPI metrics (*not yet closed-loop simulator SR*) |
| **`Live Desktop CUA OS Drivers`** (`latentlab/runtime/skydive.py`) | Downstream Community Track | **Interface / Dry-Run Ready** — human-yield safety hooks unit-tested; **no live OS screen capture/injection yet** |
| **`Real MineRL / VPT` & `OSWorld` / `LIBERO` Sim Rollouts** | Downstream Community Track | **Codec / Bridge Ready** — `MinecraftActionCodec`, `MineRLBridge`, `parse_vpt_jsonl` unit-tested; **no real JVM/OS run yet** |

> **Training Provenance (`0% Full SFT`):** Micro models (`MicroJEPA`, `JEPA-V`, `FlowDiff-WM`, `VQ-AR`) are **100% from scratch**. Macro `321.1M` freezes `facebook/vjepa2-vitg-fpc64-384` (`0` params tuned) and trains the predictor from scratch. `Qwen3.5-2B` is tested both **zero-shot** and **`S-06` LoRA-SFT** (`r=16`, `1,120` samples, `2` epochs, `0.067%` trainable params).

---

## Core Experimental Results (All Raw JSON in [`benchmarks/`](benchmarks/))

### 1. Unified 4-World × 4-Paradigm Showdown (`4× H200`, BF16)

<div align="center">
<img src="assets/card_multitask_master_comparison.png" alt="Unified 4-World x 4-Paradigm Comparison" width="95%"/>
</div>

| Probe Benchmark | **JEPA (`LatentLab`)** | **`FlowDiff-WM` (16.7M)** | **`VQ-AR GPT` (15.3M)** | **`Qwen3.5-2B` (Zero-Shot)** | **`Qwen3.5 × JEPA` Hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Goal-Conditioned ARC-Ops`** (80 unseen) | **`96.2%` @ `30.7 ms`** (`B=128`: `3.25 ms`) | `91.2%` @ `336 ms` (`11×` slower, `32.9 dB`) | `67.5%` @ `996 ms` (`34×` slower) | `2.5%` vis / `32.5%` +Eng (`496 ms`) | **`92.5%`** (`53.8%` 0-fallback, `99.4%` cell) |
| **`2048` Stochastic** (15 unseen seeds) | `3,548–3,772` `d=3` (`14.2–15.1 ms`, peak `10,172`) | **`5,178` `d=2`** (`31.8 ms`) → drops `4,436` `d=3` (`65.9 ms`) | `2,981` `d=2` (`267 ms`) | `1,090` (`191 ms`) | — |
| **`Sokoban` Deadlock** (40–60 unseen 7×7) | **`42.5%–48.3%`** (`3.7–19.7 ms`) | `37.5%` (`36.0 ms`) | `0.0%` (`154 ms`) | `0.0%` (`197 ms`) | — |
| **`Mind2Web+AC` 384px** (Offline Held-Out) | `80.3%` IDM / `78.0%` Pol @ **`0.48 ms`** (`B=128`: `40.4 ms`) | `B=128` 384px UNet: `154–964 ms` (`3.8–23.9×` slower) | `~111 ms` / step | **`85.0%`** (+Eng) @ `205 ms` (`430×` slower) | Sys-2 semantics + Sys-1.5 control |

### 2. Anti-Collapse Ablation, Horizon Crossover & Honest Failure Taxonomy

<div align="center">
<img src="assets/card_bestpaper_ablations.png" alt="6-Variant Anti-Collapse Ablation and Failure Taxonomy" width="95%"/>
</div>

- **Leave-One-Out Anti-Collapse (`ablations_group_A/B.json`):** Removing `VICReg+SIGReg` drops Beam-24 **`90.0% → 70.0%` (`-20 pts`)**; removing `EMA Target` collapses `eRank` **`14.5 → 4.1`** (`-10 pts`); removing `Decoupled GT-IDM` exposes steganographic collusion (`Val GT-IDM` **`90.0% → 37.5%`**); removing `Spatial 2D ConvPool` costs **`-26.3 pts`** GT-IDM. Both severe collapses *reduce* Step-1 L1 `2×–3×`.
- **Multi-Horizon Crossover & Failure Modes (`stress_horizon_and_taxonomy.json`):** JEPA overtakes `FlowDiff-WM` at `H=3, 4` (`90.0%/87.5%` vs `85.0%/75.0%`, `5.1×–7.5×` faster). Across 160 unseen `H=2..5` puzzles, **`80%` (`20/25`) of failures are flat beam-pruning misses** vs. `20%` (`5/25`) world-model drift.
- **Stochastic Background Stress (`stress_visual_entropy.json`):** Discrete `VQ-AR` collapses (`67.5% → 1.7%–8.3%`), whereas continuous `FlowDiff-WM` unexpectedly *matches* JEPA (`81.7–83.3%`) via L2 conditional-mean denoising — at `11×` higher latency.

### 3. `v0.3.0` Search Innovations & Representation Duality

<div align="center">
<img src="assets/card_v03_innovations.png" alt="v0.3 Innovations: LatentAStar-LTT and Dense vs Sparse Duality" width="95%"/>
</div>

- **`LatentAStar-LTT` (`v03_search_innovations.json`):** Zero-retraining vectorized GPU transposition table prunes `14.6%` duplicate latent states at `H=5`, boosting **Goal-Conditioned ARC-Ops `H=5` from `62.5% → 75.0%` (`+12.5 pts`)** and speeding up `H=1` by `5.4×`.
- **Dense vs. Sparse Duality (`JEPA-V`):** Grounding the online encoder via DreamerV3 `symlog` V/R + uncolluded GT-IDM rescues sparse small-object games (**Breakout `0.59 → 13.69` [`23×`]**, **Snake `6.52 → 36.26` [`5.6×`]**, **MiniCraft3D `-0.40 → 2.61` [`+65%` vs. random]**), while hurting dense `2048` (`3,772 → 1,846`).

### 4. Real 384px Offline Held-Out Tri-Domain (`321.1M` Causal Predictor + Frozen `V-JEPA 2`)

| Domain (5,883 train / 1,454 held-out clips) | 1-Step Gain vs. Copy | 3-Step Rollout Gain | IDM Acc / MAE | Policy Acc / MAE | Reactive Speed | KV-MPPI (`K=128`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Robotics (`LIBERO`)** | `+10.9%` | `+13.5%` | `0.183` MAE | `0.162` MAE | `2,085 FPS` | `606.5 ms` (`+17.1%`) |
| **3D FPS (`ViZDoom`)** | `+19.9%` | `+24.1%` | `50.4%` (`0.197`) | `41.5%` (`0.211`) | `2,098 FPS` | `199.2 ms` (`+2.8%`) |
| **Desktop CUA (`Mind2Web+AC`)** | `+11.1%` | `+18.1%` | **`80.3%`** (`0.151`) | **`78.0%`** (`0.152`) | **`2,097 FPS`** (`0.48 ms`) | `398.3 ms` (`+17.5%`) |

### 5. `v0.4` Latent Space Science Highlights ([Full Report](docs/LATENT_SPACE_SCIENCE_REPORT.md))

<div align="center">
<img src="assets/card_latent_sigreg_phase.png" alt="SIGReg vs VICReg, EMA Death Valley, and Fake eRank Trap" width="95%"/>
<br/><br/>
<img src="assets/card_latent_pretrain_rl.png" alt="Pretrain-SFT-RL, Dyna Reward Hacking, and Optimization Reversal" width="95%"/>
</div>

### 6. `v0.6`–`v0.7` Classical Control, RL & Open-Source JEPA / `Open-Jev` Ecosystem Showdown ([Full `v0.7` Report](docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md))

<div align="center">
<img src="assets/card_v07_open_jepa_ecosystem.png" alt="Open-Source JEPA Ecosystem vs Classical Control and RL" width="95%"/>
<br/><br/>
<img src="assets/card_v07_open_jev_and_hacali.png" alt="Open-Jev Constraint Plane, 4D Modal GUI, and HA-CALI Belief-CEM" width="95%"/>
<br/><br/>
<img src="assets/card_v07_fewshot_arc_and_2box.png" alt="Few-Shot 3-Pair ARC-AGI Rule Induction and Hard 2-Box Sokoban" width="95%"/>
</div>

- **Non-Collapsed ≠ Convex `L2` Control (`G-01`):** Open-source 2-term `LeWM` (`SIGReg`) and `EB-JEPA` (`VICReg`) pass `CollapseGuard` (`eRank = 22.7–147.5`) yet score **`0.0%`** across `GranularSweep`, `ArticulatedLatch`, `Two-Room`, and `ScrollModalGUI` under `Pure CEM-L2`. Adding Policy-Prior Anchoring lifts Frozen `DINO-WM` from `0.0% → 95.0%` on `ScrollModalGUI` and `27.5% → 100.0%` on `ArticulatedLatch`, while `LatentLab v0.7 H-JEPA + HA-CALI` holds **`39.4%` zero-degradation particle bin coverage** under `+4` drifting debris (`CV Flank-PD` collapses `35.0% → 0.0%`) and runs **`25.7×` faster (`2.36 ms / 423 Hz`)** in reactive mode.
- **`Open-Jev / LeJudge` (`0.126 ms / 576` states) & Resolving the Occlusion Paradox (`G-02`, `G-03`):** Spatial-token `GRU-CEM` blurs occluded cross-traffic into road asphalt (`16.0%` SR, `84.0%` crash); **`HA-CALI + GRU + Open-Jev Belief-CEM` jumps to `100.0%` SR (`0.0%` crashes) @ `9.09 ms` (`110 Hz`)** while retaining **`52.5%` SR on `Push-T Camouflage` (`21×` CV)**. On `Two-Room` zero-shot runtime hazards, `Open-Jev` cuts crashes `88.0% → 0.0%` while exposing why topological corridor blockage requires global `Grid A*` (`100% @ 0.65 ms`).
- **3-Pair Few-Shot `ARC-AGI` Induction & Hard 2-Box `Sokoban` (`G-04`, `G-03`):** With zero access to `test_output`, `3-Pair MicroJEPA` achieves **`94.7%` exact solve in `27.5 ms` (`111×` faster than `Qwen3.5-2B`, `+16 pts` over 1-pair at `H=3`)**, and `Qwen3.5 × JEPA` lifts `H=3` to **`88.0%`**. On unseen `2-Box Sokoban`, `JEPA Tree+LTT` (`20k`) hits **`78.0% @ 14.5 ms`** vs. `0.0%` for `PPO-80k` & `Dueling-DDQN-60k`.
- **Honest `4× H200` Scaling Boundary:** Foundation video encoder pretraining, multi-robot `Open-X`/`ManiSkill3` farms, live 1080p `OSWorld`/`BrowserGym` VM clusters, `Waymax` traffic, and `<3 ms` compiled CUDA-Graph/Triton spatial-CEM kernels are open for community co-development — see **[`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)**.

- **Optimization Reversal (`S-00`, `S-00-s2`, `S-00b-norm`, `WaveD-3`):** Switching MicroJEPA to `lr=8e-4, wu=0.10, wd=5e-2, β=(0.9,0.95)` lifted **`2048 d=3` `3,004 → 5,242.9` (`66.7% ≥512`, `15.1 ms`)**, **`Breakout` `13.69 → 18.51` (`peak 27`)**, **`Snake` `min_std 8.5×` (`13.12` apples)**, and **`Sokoban Pol-1` `48.3% → 60.0%`**. Macro `321M` at `lr=7.2e-4` lifted **`LIBERO gain3` `+9.08% → +12.59%`**, **`ViZDoom` `+21.65% → +23.58%`**, and **`Mind2Web+AC IDM` `79.79% → 82.28%`**. Fairly tuning `FlowDiff-WM` (`lr=4e-4, wu=0.10, β₂=0.95`) lifted `2048 d=3` `3,978 → 5,532.4 @ 66.2 ms` (`40.0% ≥512`) — leaving **tuned `MicroJEPA` statistically tied on score at `4.4×` lower latency**.
- **Collapse Traps & `SIGReg+EMA` (`S-02`, `S-08`, `T-03`):** Discovered the **`EMA=0.90` Death Valley** (`0%–3.3%` across all `λ_vicreg`) and the **Fake `eRank`/Isotropy trap** (`eRank=57–69, iso=0.92–0.97` while `mean_std=0.0002`, solve `0%–3.8%`). **`SIGReg(0.10) + EMA(0.992)`** is the strongest balanced regularizer (`95.0%` clean, `92.5%` noisy, `15.99` Breakout).
- **Unifying Anchoring Law (`WaveD-1`, `S-03`, `S-04`, `S-07`):** Unanchored imagined value search collapses on sparse tasks (`Breakout`: `18.06` w/ policy prior vs **`0.50`** without — **`36×` drop**; `Dyna H=3`: imag `0.942↑` vs real **`4.11↓`** vs BC-anchored **`15.73`**). On `2048`, `WTA K=3` calibrates at `Pearson r=0.962`, and policy-anchored `d=4` reaches **`4,909.3` (`peak 10,856`, `19.6 ms`)**.
- **LoRA-SFT `Qwen3.5-2B` (`S-06`):** `r=16`, `1,120` in-domain samples → `5.0%` ARC-Ops (`241.5 ms`), `724.4` 2048 (`206.8 ms`), `7.5%` Sokoban (`206.4 ms`).
- **3D POMDP Memory (`S-05`, `WaveD-2`):** Strictly no-minimap `MiniCraft3D` improves from `-1.69` (`FrameStack`) to **`+2.16` (`GRU n=4`, `20×` ore mined, `263 FPS`)**.

### 6. `v0.5` Real-Scenario Community Probes & Data-Mix Laws ([Full Report](docs/COMMUNITY_PROBES_AND_DATAMIX.md))

<div align="center">
<img src="assets/card_v05_community_probes.png" alt="v0.5 Community Probes: Push-T CALI, GUI Identity Shortcut, and Driving Bridge Occlusion VoE" width="95%"/>
<br/><br/>
<img src="assets/card_v05_behavioral_datamix.png" alt="Data-Mix Science I: Expert:Play Ratio, Narrow-Expert Hallucination Cliff, and Passive Video Mixing" width="95%"/>
<br/><br/>
<img src="assets/card_v05_multidomain_datamix.png" alt="Data-Mix Science II: Multi-Domain Generalist Transfer, Action-Grounding, and Probe Gallery" width="95%"/>
</div>

- **4 Canonical Real-Scenario Probes (`P-01`, `P-02`):**
  - **`Push-T` + Moving Distractors (`CALI`):** 3 bouncing distractors crash standard `SIGReg` `block_xy R²` (`0.629 → 0.226`) and `Plan-Ranking Kendall τ` (`0.451 → 0.284`); zero-privilege **`CALI` control-subspace** doubles `block_xy R²` (`0.464`), restores `Kendall τ` (`0.549`), and triples `BC` (`10% → 30%`).
  - **Closed-Loop `Stateful GUI CUA` ("Identity Shortcut"):** Pure self-supervised `Detached JEPA` is blind to a `3×3` cursor on a `96%`-static screen (`cursor R² = -14.8`, `0%` SR, `10%–12%` `[Delete]` trap); **`Task-Grounded + CALI`** lifts `cursor R²` to **`0.944` (`0.902` w/ animated ad)** and clean SR to **`82.0%` (`0%` trap)**.
  - **`Driving + Bridge Occluder` (`IntPhys 2 VoE`):** Memoryless visible-only driving crashes `100%` (`0%` SR); `W=6 GRU-JEPA` reaches **`72.0%` SR**, lifts 100%-occluded car `R²` (`0.424 → 0.515`), and detects impossible vanish violations at **`AUROC = 0.911–1.000` (`1.36×–1.65×` surprise)**.
- **3 Data-Mix Laws Without Web-Scale Pretraining (`DM-01`, `DM-01b`, `DM-02`, `DM-02b`):**
  1. **`Expert : Random Play` Law:** `100%` narrow expert causes **`-98.2%` off-manifold world-model hallucination** (`BC` drops `57.1% → 42.9%`); `100%` random play yields best global physics (`+36.7%` OOD gain, `17.1%` zero-shot `CEM-L2`); **`30%–70%` Expert + `30%–70%` Play** is the golden zone (`51.4%–57.1%` SR).
  2. **Action-Free Passive Video Law:** Naive step-0 `10:90` pseudo-labeling drifts `IDM MAE` `3.2×` (`0.162 → 0.517`); **600-step IDM warmup + `50:50` stratified batches** cut `IDM MAE` to `0.183` and lift zero-shot `CEM-L2` **`0.0% → 11.4%` (`80%` of 100%-labeled oracle!)**.
  3. **Multi-Domain Generalist Law:** Skewed `15:15:70` causes **`-47%` negative transfer** (`28.6% → 15.2%`), while `33:33:33` unlocks **positive physics transfer** (`Push-T` **`11.4% → 25.7%`**, `Driving` **`60.0% → 62.9%`**, `31.4%` avg), and **`IDM + CALI` is mandatory** to stop high-motion `Driving` from erasing `GUI` cursors (`R² 0.50 → 0.95`) and `Push-T` blocks (`R² 0.09 → 0.97`).

### Visual Demos (Luminous Editorial Suite)
- **[Interactive Demo Page (`demo/index.html`)](demo/index.html)** · **[60s Uncut `2048` Mind's Eye (`10,172` score / `1024` tile)](assets/latentlab_2048_60s_demo.mp4)** · **[26s Multi-Domain Hook](assets/latentlab_x_demo.mp4)** · **[`v0.3` Games & MiniCraft3D](assets/latentlab_v03_games_demo.mp4)**

---

## Current Known Limitations (Transparent List)

- **Limited `S-06` LoRA budget** (`D-01`): `Qwen3.5-2B` LoRA-SFT used `1,120` samples (`0.067%` params, `2` epochs, `2048 cap=120`); accuracy can rise further with larger SFT/RLVR, though autoregressive latency remains `~207 ms/step`.
- **No official ARC Prize few-shot induction yet** (`D-02`): current ARC-Ops gives `z_goal`.
- **Behind-camera 3D memory still weak** (`D-05` partial): `GRU n=4..12` rescues short-term no-minimap navigation (`+2.16`, `20×` mined), yet shuffled behind-camera ore `R²` only climbs `-0.148 → -0.016` (needs explicit spatial SLAM-JEPA memory).
- **`Sokoban` pure-L1 planning vs policy prior** (`D-06` partial): tuned `Pol-1` hits **`60.0%`**, while pure-`L1(z, z_g)` beam stalls at `0–1.7%` (needs hierarchical `H-JEPA` subgoals).
- **Checkpoints not yet hosted on HuggingFace Hub** (`I-01`; currently local).

Full registry + sweep grids: **[`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md)**.

---

## Quick Start & Verification

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab
pip install -e ".[dev,bench]"

# Runs the same lint & test checks defined in docs/ci-template.yml
ruff check latentlab/ tests/
pytest -v tests/

# Single-GPU micro probes (<4 GB VRAM)
python scripts/run_tiny_benchmarks.py --task arc
python scripts/run_paradigm_showdown.py --mode flow
python scripts/run_bestpaper_ablations.py --group A
python scripts/run_bestpaper_ablations.py --group B
python scripts/run_v03_innovations.py --mode innovations
python scripts/run_v03_innovations.py --mode minicraft
python scripts/run_v03_innovations.py --mode snake
python scripts/run_v03_innovations.py --mode breakout
```

### Real 384px Tri-Domain Training (`4× GPUs`)

```bash
OMP_NUM_THREADS=4 torchrun --nproc_per_node=4 scripts/prepare_tri_domain_data.py --output-dir ./data_cache
OMP_NUM_THREADS=4 torchrun --nproc_per_node=4 scripts/train_ddp.py --config configs/h200_4gpu.yaml --max-steps 900
python benchmarks/eval_tri_domain.py \
  --checkpoint ./outputs/latentlab_tri_domain_h200/best.pt \
  --val-dir ./data_cache/val \
  --history-json ./outputs/latentlab_tri_domain_h200/train_history.json
```

> **Note:** `scripts/run_qwen35_multidomain.py` and `scripts/run_vlm_jepa_hybrid.py` require `transformers >= 5.x` (for `Qwen3.5`). Mind2Web parquet is fetched automatically via `huggingface_hub.hf_hub_download` (or override via `MIND2WEB_PARQUET`).

---

## Clean Repository Layout (`v0.8.0` — Pruned & Consolidated)

```text
Latent-Journey/
├── latent_journey/              # Top-level `import latent_journey` Python entry point
├── latentlab/                   # Core engine (`import latentlab` preserved for 100% script compatibility)
│   ├── envs/                    # 14 Fixed-Setting Probe Tasks (Push-T, GranularSweep, ArticulatedLatch,
│   │                            #   Two-Room, DrivingOccluder, StatefulGUI, ScrollModalGUI, 1/2-Box Sokoban,
│   │                            #   Goal-ARC & 3-Pair Few-Shot ARC, MiniCraft3D, 2048, Snake, Breakout)
│   ├── models/                  # jepa_ecosystem.py (LeWM, EB-JEPA, Frozen DINO-WM, Open-Jev, H-JEPA, CollapseGuard),
│   │                            #   classical_and_rl.py (PD/MPPI/KF-MPC/A*, PPO/DrQ-SAC/DDQN/IQL/TD3+BC),
│   │                            #   continuous_jepa.py, micro_jepa.py, baselines.py (FlowDiff, VQ-AR), predictor.py (321M)
│   ├── encoders/ & adapters/    # Frozen V-JEPA 2 / DINOv2 wrappers + unified action / Game / Minecraft codecs
│   ├── planner/ & runtime/      # Parallel CEM / KV-MPPI planners & human-yield CUA runtime interface
│   └── data/ & visualizer/      # .safetensors loader & latent spatial delta heatmaps
├── benchmarks/                  # 65 immutable raw JSON evaluation logs (every claim traces to a JSON here)
├── configs/                     # Fixed 4x H200 budgets & S-00..S-08 hyperparameter sweep definitions
├── scripts/                     # Reproducible Wave A–G benchmark runners & Epoch-AI figure renderers
├── docs/                        # Focused technical reports, 4x H200 scaling boundary & collaborator ledger
├── demo/                        # index.html & collaborator_board.html (light editorial interactive pages)
├── .github/                     # Standardized Issue templates (new diagnostic probe / fixed-setting PR)
└── tests/test_latentlab.py      # Fast CPU unit test suite (<6s via pytest)
```

---

## Citation & License

Released under the full [Apache License 2.0](LICENSE). Contributions are warmly welcome — especially **new diagnostic failure probes**, **fixed-budget next-gen JEPA modules**, and **community scaling relays**! Start with **[`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)** and [CONTRIBUTING.md](CONTRIBUTING.md).

```bibtex
@software{jin2026latentjourney,
  title   = {Latent Journey: Charting How Future Action-Conditioned JEPA Should Be Built Through Fixed-Budget, Fair Multi-Paradigm Probes},
  author  = {Jin, Weiyang},
  year    = {2026},
  url     = {https://github.com/WayneJin0918/LatentLab}
}
```
