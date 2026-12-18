# JEPA Lineage Analysis & The `Pretrain → SFT → RL` Question

> **Purpose:** Before launching our next GPU wave (`S-00`–`S-08`), this doc locks down two intellectual foundations so `LatentDive` builds on — rather than repeats — prior JEPA work:
> 1. **What landmark JEPA papers (`2023–2026`) actually solved vs. what remains broken** — mapped directly onto our application-driven probe suites.
> 2. **Whether the LLM training recipe (`Pretrain → SFT → RL`) transfers to JEPA world models** — honestly separating where the analogy holds, where it breaks, and how to test it experimentally (`S-07`).

---

## 1. JEPA Lineage: Solved Problems vs. Remaining Open Gaps (`2023 → 2026`)

| Work (Year) | Core Problem Solved | Key Mechanism | What Still Remains Unsolved (Where `LatentDive` Probes It) |
| :--- | :--- | :--- | :--- |
| **`I-JEPA` (2023)** & **`V-JEPA` (2024)** *(Meta FAIR)* | Avoided pixel-reconstruction bloat and texture hallucination in passive image/video SSL | Masked abstract latent prediction + stop-grad EMA target encoder | **Action-free observation only**; heuristic collapse defenses are fragile; coarse final-layer semantics drop fine spatial/boundary details needed for control. |
| **`DINO-WM` (2024)** & **`PLDM` (2024)** | Proved frozen spatial patch features (`DINOv2`) + offline reward-free dynamics enable zero-shot goal-conditioned planning | Predict future spatial patch tokens instead of pixels; optimize action sequences via latent MPC | Frozen visual backbones miss `<2%` task-critical moving objects & reward-relevant state; brittle under out-of-distribution states and stochastic dynamics. **→ Directly probed by `S-01` & `E-08` (`JEPA-V`).** |
| **`TD-MPC2` (2023–2024)** *(MBRL baseline)* | Showed implicit latent world models grounded by Q/value/reward scale reliably across continuous control | Dreamer-style `symlog` value/reward grounding + local latent MPPI/CEM with online RL | Not a general passive-video foundation model; relies heavily on task reward shaping rather than reusable visual physics. **→ Inspiration for our `JEPA-V` (`v0.3`) & Stage-3 RL (`S-07`).** |
| **`V-JEPA 2` & `V-JEPA 2-AC` (2025)** *(Meta FAIR)* | Bridged internet-scale passive video pretraining with small robot trajectory sets (`DROID`) for zero-shot manipulation | Causal action-conditioned predictor on top of frozen `V-JEPA 2 ViT-g` + latent MPC | **(1) Short-horizon planning wall** (~5–10 steps vs. real 16–53 step tasks); **(2) Subtle rollout collapse / info filtering** (discarding unpredictable details blinds the planner); **(3) Correlation ≠ physics** (weak on rare counterfactuals); **(4) Visual-goal & proposal dependence**. **→ Probed by `E-01`, `E-06`, `E-07`, `S-03`, `S-04`, `S-06`.** |
| **`LeJEPA` & `SIGReg` (Nov 2025)** *(Balestriero & LeCun)* | Replaced brittle collapse hacks (EMA, stop-grad, multi-term VICReg juggling) with a principled mathematical target | Sketched Isotropic Gaussian Regularization via 1D random projections (Cramér–Wold, ~50 LOC, linear complexity, 1 `λ`) | Needs stress-testing in **messy, action-conditioned, static-background, sparse-object, and stochastic control** — does 1-term `SIGReg` beat `VICReg+EMA+CF-Margin` once actions enter? **→ Directly queued in `S-02` & `S-08`.** |
| **`LeWorldModel` / `LeWM` (Mar 2026)** *(Maes, Le Lidec, Scieur, LeCun, Balestriero)* | Made end-to-end pixel-to-latent action-conditioned JEPA trainable on modest single-GPU budgets without heavy heuristics | Stripped objective to **2 terms**: `prediction + λ · SIGReg` | Primarily validated on cleaner single-task control; unclear how it behaves under **real GUI/tabletop static backgrounds**, **`<2%` small objects (`Breakout`/`Snake`)**, **stochastic tile spawns (`2048 d=4`)**, **3D POMDP (`MiniCraft3D`)**, and **multi-box deadlocks (`Sokoban`)**. **→ Directly queued in `S-08`.** |
| **`V-JEPA 2.1` (Mar 2026)** *(Mur-Labadia et al., Meta FAIR)* | Unlocked sharper, dense spatial geometry for depth, navigation, and real-world grasping | **Dense Predictive Loss** (masked + visible tokens, boundary-weighted against copying) + **Deep Self-Supervision** across intermediate ViT layers + unified image/video tokenizers | Open question for control: **Does swapping `V-JEPA 2` → `V-JEPA 2.1` break the dense-vs-sparse duality and extend the short-horizon wall**, or does planning still bottleneck on flat search (`80%` pruning misses) & offline distribution shift? **→ Directly queued in `S-08`.** |

### Why Previous Settings Missed Key Failures (Our Application-Angle Thesis)
Prior JEPA control benchmarks often stayed too toy (clean 2D point-mass/reacher worlds, single deterministic task, evaluated mainly on short-horizon latent MSE or one-step probing). Moving into **application-driven probes** immediately exposes **five structural failure modes**:

1. **The L1 Deception & Action-Conditioned Collusion:** Naive coupled IDM hides action watermarks (`-52.5 pts` `Val GT-IDM`), and dropping `VICReg` or `EMA` *lowers* Step-1 L1 loss `2×–3×` while wrecking closed-loop accuracy (`-20 pts`) and effective rank (`14.5 → 4.1`).
2. **Dense vs. Sparse Representation Duality:** Detached SSL (`v0.2`) excels on dense full-frame states (`2048: 3,772`, `ARC-Ops: 96.2%`), while losing small `<2%` moving objects (`Breakout: 0.59`, `Snake: 6.52`). Grounding the encoder (`JEPA-V`) fixes sparse games (`23×` / `5.6×`) but **hurts dense `2048`** (`3,772 → 1,846`).
3. **The Short-Horizon & Stochastic Branching Wall:** Consistent with `V-JEPA 2-AC` literature, deterministic rollouts degrade once aleatoric branching accumulates (`2048 d=3: 3,772 → d=4: 3,461`).
4. **Search Bottleneck (`80%` of Failures Are Pruning, Not Drift):** On `ARC-Ops H=2..5`, `20/25` failures are flat beam misses — motivating transposition tables (`LatentAStar-LTT`, `+12.5 pts` at `H=5`) and hierarchical `H-JEPA` + MCTS for `Sokoban` deadlocks (`45%` ceiling).
5. **Single-Frame POMDP Blindness & Missing Language Interface:** `MiniCraft3D` without minimap (`2.55`) forgets behind-camera ore/paths without multi-frame temporal state, and raw JEPA lacks open-world English semantics (`Mind2Web`: `Qwen3.5-2B 85.0%` vs. standalone JEPA visual-only).

---

## 2. Does LLM's `Pretrain → SFT → RL` Pipeline Transfer to JEPA?

Short answer: **The skeleton transfers surprisingly well — and Stage 3 (on-policy RL + verified test-time compute) is arguably the single biggest missing piece in JEPA today. But two crucial differences break naive copy-pasting from LLMs.**

### Stage-by-Stage Mapping (Honest Verdict)

| Stage | LLM Recipe | JEPA World-Model Analogue | Transfer Verdict | Key Differences & Traps Unique to JEPA |
| :--- | :--- | :--- | :---: | :--- |
| **Stage 1: Pretrain** | Self-supervised next-token prediction over trillions of discrete web tokens | Action-free passive video SSL (`V-JEPA 2`, `V-JEPA 2.1`, `LeJEPA/SIGReg`) — learn reusable visual geometry & intuitive physics | **Strong Match**<br>*(with 2 caveats)* | 1. **No natural loss floor:** Token cross-entropy cannot collapse to 0 trivially; continuous JEPA *collapses while L1 drops*. Need `SIGReg` / `VICReg` / `eRank` monitoring.<br>2. **Correlation ≠ action physics:** Passive video teaches "what usually moves", not rare counterfactual action effects. |
| **Stage 2: SFT / Mid-Training** | Curated `(prompt, response)` instruction tuning — unlocks alignment & task format | **Action-Conditioned Post-Training:** `(obs, a, next_obs, [r])` offline trajectories + decoupled GT-IDM + Policy(BC) / Value(MC) heads (`V-JEPA 2-AC`, `LatentDive`) | **Partial Match**<br>*(major trap!)* | 1. **Gradient Conflict (Duality):** In LLMs, SFT mostly reshapes output distribution without breaking semantics. In JEPA, pushing task/value gradients into the encoder *helps* sparse `<2%` objects (`23×`) but *corrupts* dense-state latents (`2048: 3,772 → 1,846`). Requires `α_task` scaling (`S-01`) or dual-branch encoders!<br>2. **Steganographic Collusion:** Jointly training predictor + coupled IDM creates shortcuts; IDM must stay strictly on ground-truth `(z_t, z_{t+1})`.<br>3. **Un-tuned Optimization:** Micro scripts still hardcode `lr=4e-4, warmup=0` (`S-00`). |
| **Stage 3: RL + Test-Time Compute** | RLVR / GRPO / PPO + CoT search (`o1` / `R1`) — optimizes outcomes past imitation data | **On-Policy World-Model Refinement + Latent Search:**<br>*(a) Online Env RL / DAgger:* collect states where the planner drifts or deadlocks → retrain predictor + value/policy (like `TD-MPC2`).<br>*(b) Test-Time Compute:* `LatentAStar-LTT`, MCTS, `K`-sample stochastic rollouts. | **High-Upside Missing Piece**<br>*(major danger!)* | 1. **Why JEPA desperately needs it:** Pure offline SFT hits the **distribution-shift & short-horizon wall** (`Sokoban 45%`, `2048 d=4`). Online on-policy data fixes deadlocks & OOD drift.<br>2. **Reward-Hacking Danger (unlike RLVR!):** Math/code verifiers in LLM RLVR are *exact*; a learned JEPA world model is *imperfect*. Running RL purely inside imagined rollouts exploits model drift unless grounded regularly by **real env feedback** (short imagination horizon + high real-env ratio, i.e., `Dyna`/`TD-MPC2` style). |

### Proposed Canonical JEPA Pipeline (`v0.4+` Hypothesis to Test in `S-07`)

```text
Stage 1 (Pretrain)          Stage 2 (Action-SFT / Mid-train)        Stage 3 (On-Policy RL + Search)
──────────────────          ────────────────────────────────        ───────────────────────────────
Passive video / pixel SSL   Offline (x_t, a_t, x_{t+1}, r)          Interactive env loop (DAgger / TD-MPC2)
  • V-JEPA 2 / 2.1 / LeJEPA   • Frozen or α_task-scaled encoder       • Collect real deadlock & drift states
  • Monitor: eRank, min_std   • Decoupled GT-IDM + Policy/Value       • Refresh predictor + V/Q on real data
  • Regularizer: SIGReg/VIC   • LR warmup + CollapseGuard (S-00/02)   • Inference: LTT-A* / MCTS / K-sample
                                                                      • Safety: short H to prevent drift hacking
```

**Bonus System-2 Bridge:** For open-world language tasks (where pure vision JEPA has zero text semantics), keep **LLM/VLM (`Qwen3.5`) as System 2** proposing high-level subgoals/rules, and run the **Stage 1–3 JEPA pipeline as System 1.5** verifying feasibility and executing millisecond control.

---

## 3. Turning This Analysis Into Concrete `LatentDive` Experiments

Every item below maps straight into [`docs/COLLABORATOR_SYNC.md`](COLLABORATOR_SYNC.md) so coding agents and collaborators can execute cleanly:

| Experiment ID | Question Directly Answered from §§1–2 | Concrete Controlled Comparison |
| :---: | :--- | :--- |
| **`S-00` / `S-00b`** | Are current JEPA gaps (`2048` / `321M`) partly just untuned optimization (`warmup=0`)? | `lr × warmup × wd → bs × clip × ema` on Micro (`ARC-Ops`, `2048`, `Breakout`) and Macro (`321.1M`). |
| **`S-01`** | Can `α_task` scaling + higher spatial grid (`8→16`) resolve the **Stage-2 SFT duality** (`DINO-WM` / `JEPA-V`)? | `α_task ∈ {0.0, 0.05, 0.1, 0.25, 0.5, 1.0} × spatial_side ∈ {8, 12, 16}` on `2048` + `Breakout`. |
| **`S-02`** | Where is the exact collapse phase boundary vs. `VICReg+EMA`? | `λ_vicreg × λ_cf × ema_decay` phase heatmap (`eRank`, `min_std`, `GT-IDM`). |
| **`S-06`** | Fair `P1_WHY` Pareto: **Stage-2 SFT VLM** vs. **Action-SFT JEPA** vs. **Hybrid** | `Qwen3.5-2B` LoRA-SFT (`r ∈ {0,8,16,32}`) vs. `MicroJEPA` vs. routed hybrid across 4 domains. |
| **`S-07` *(NEW)*** | **Does `Pretrain → Action-SFT → Online RL` beat single-stage training on JEPA?** | Same `2048` / `Sokoban` / `Breakout` budget across 4 rungs: **(A)** Scratch BC/Dynamics only · **(B)** Passive-Pretrain → Action-SFT (`α_task` tuned) · **(C)** + On-Policy DAgger / `TD-MPC2`-style Value-RL refinement · **(D)** + Test-Time `LTT-A*` / MCTS. Also measure **model reward-hacking rate** as imagination horizon `H` grows! |
| **`S-08` *(NEW)*** | **Do 2026 breakthroughs (`LeWM` 2-term `SIGReg`, `V-JEPA 2.1` dense features) solve our application-angle failures?** | **(1) Micro 64px:** `LeWM (pred + λ·SIGReg, no EMA)` vs. `LatentDive v0.2/v0.3 (VICReg+EMA+CF)` on `ARC-Ops`, `2048`, `Breakout`, `Mind2Web`-style static noise. **(2) Macro 384px:** swap frozen `V-JEPA 2` → `V-JEPA 2.1` (if public weights available) on held-out `LIBERO`/`ViZDoom`/`Mind2Web+AC`. |
| **`S-03` / `S-04` / `S-05`** | Breaking the `V-JEPA 2-AC` **horizon wall**, **deadlocks**, and **POMDP blindness** | Stochastic `z_eps` (`2048 d=4`), `H-JEPA` + Latent MCTS (`Sokoban`), 4-frame temporal stack (`MiniCraft3D`). |

---

## References
- Assran et al. (2023), *I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*.
- Bardes et al. (2024), *V-JEPA: Revisiting Feature Prediction for Learning Visual Representations from Video*.
- Zhou et al. (2024), *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*.
- Sobal et al. (2024/2025), *Learning from Reward-Free Offline Data: PLDM*.
- Hansen et al. (2023/2024), *TD-MPC2: Scalable, Robust World Models for Continuous Control*.
- Assran et al. (2025), *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* (`V-JEPA 2-AC`).
- Balestriero & LeCun (Nov 2025), *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* (`SIGReg`).
- Maes, Le Lidec, Scieur, LeCun & Balestriero (Mar 2026), *LeWorldModel (LeWM): Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*.
- Mur-Labadia et al. (Mar 2026), *V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning*.
