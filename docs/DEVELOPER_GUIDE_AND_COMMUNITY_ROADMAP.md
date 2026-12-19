# Latent Journey — Developer Guide, Next-Gen JEPA TODOs & Community Participation Protocol (`v0.8.0`)

> **Full Title:** *Latent Journey: Charting How Future Action-Conditioned JEPA Should Be Built — Through Fixed-Budget, Fair Multi-Paradigm Probes Across 14 Meaningful Control and Reasoning Tasks*
>
> **Core Rule — We Do Not Chase SOTA:** Most world-model repositories compete by changing backbones, scaling private data mixes, or picking convex tasks where Euclidean `||z - z_goal||_2` happens to work. **Latent Journey** does the opposite: we **lock the setting** (same data transitions, matched parameter/step budgets, locked evaluation seeds, and full latency + destructive-crash accounting) and run **Classical Control, Online/Offline RL, Flow-Diffusion, VQ-AR, VLMs (`Qwen3.5`), Open-Source JEPA (`LeWM`, `EB-JEPA`, `DINO-WM`), `Open-Jev / LeJudge`, and our `H-JEPA + HA-CALI`** side by side. Here, **cleanly exposing where JEPA fails is a first-class contribution**, because every clean failure defines what next-gen JEPA needs to build.

---

## 1. Why Each of the 14 Tasks Exists (Diagnostic Meaning -> Next-Gen JEPA Requirement)

Every task in `latentlab/envs/` is designed around **one concrete physical, perceptual, or causal question** — never arbitrary game collecting:

| Task Group | Tasks in Suite (`14` Closed-Loop) | Diagnostic Meaning (What It Tests) | What Fair Comparison Revealed -> **What Future JEPA Must Build** |
| :--- | :--- | :--- | :--- |
| **1. High-Speed Reflex & Clean Geometry** | `Breakout`, Clean `Push-T`, Clean `Driving`, Clean `GranularSweep` | When vision is clean and dynamics are fast, does latent abstraction pay an unnecessary tax? | **Classical Control (`<0.5 ms`) & `PPO-100k` (`1.9 ms`) win.** Future JEPA needs **`<3 ms` compiled latent-search kernels (`NEXT-05`)**, not blind replacement of `1 kHz` PID. |
| **2. Camouflaged Clutter & Multi-Body Piles** | `Push-T Camouflage`, `GranularSweep (+4 Debris)` | Can the representation ignore same-hue moving clutter while tracking deformable multi-object contact? | `CV` drops `-67.5 pts` / `-35 pts`; `HA-CALI` keeps `52.5%` (`Push-T`) & `39.4%` bin coverage (`GranularSweep`), **but `8×8` spatial grids blur particle sets (`7.5%` full SR)** -> Needs **Object-Slot / Particle-Graph JEPA (`NEXT-01`)**. |
| **3. Non-Monotonic Locks & 4D Modal UIs** | `ArticulatedLatch`, `Two-Room`, `Stateful GUI`, `4D ScrollModalGUI` | Why do non-collapsed `LeWM` & `EB-JEPA` score `0.0%` when a task requires an intermediate causal step? | **Non-collapsed ≠ convex `L2` landscape.** Policy-anchoring + subgoals (`H-JEPA` / `DINO-WM + Policy-CEM`) hit `95%–100%`, **but continuous Gaussian `CEM` drifts across binary UI modal jumps (`G-02c`)** -> Needs **Hybrid Discrete-Continuous Mode-Switch Rollouts (`NEXT-03`)**. |
| **4. Occluded POMDPs & Zero-Shot Runtime Safety** | `Driving + Bridge Occluder`, `MiniCraft-3D`, `Two-Room Runtime Red Hazard` | What happens when lethal hazards disappear behind occluders or appear zero-shot at test time? | Spatial-token `CEM` blurs occluded cars into asphalt (`16%` SR); **Belief-space `Open-Jev` hits `100%` SR (`0%` crash @ `9.1 ms`)**. Yet corridor-blocking hazards (`Two-Room` `4%` SR vs `Grid A*` `100%`) prove **`Open-Jev` needs coupling with Explicit Spatial Memory (`SLAM-JEPA`) & Global Topological Planners (`NEXT-02`, `NEXT-04`)**. |
| **5. Combinatorial Deadlocks & Few-Shot Rule Induction** | `1-Box` & `2-Box Sokoban`, `Goal-ARC`, `3-Pair Few-Shot ARC-AGI`, `2048` | Can parallel GPU latent rollouts solve irreversible deadlocks and induce unseen programs without `test_output`? | **`2-Box Sokoban`: `JEPA Tree+LTT` `78%` vs `RL` `0%`**; **`3-Pair Few-Shot ARC`: `94.7% @ 27.5 ms` (`111×` faster than `Qwen3.5-2B`, `H=3` hybrid `88%`)** -> Needs **Open-Vocabulary Compositional Latent Routines (`NEXT-01`/`SCALE-05`)**. |

---

## 2. Honest `4× H200` Scaling Boundary & Prioritized Next TODOs

All baseline waves (`Waves A–G`, 65 raw JSONs in `benchmarks/`) were executed on **a single `4× NVIDIA H200` node**. A 4-GPU node can isolate mechanism laws cleanly, **but cannot scale foundation video pretraining, real multi-robot fleets, or 500-VM desktop clusters alone**. Below is the complete roadmap split into **Single-GPU Algorithmic TODOs (`NEXT-01`–`NEXT-05`)** and **Multi-GPU / Ecosystem Community Scaling Tracks (`SCALE-01`–`SCALE-06` & `PLUGIN-01`–`PLUGIN-04`)**:

### A. Next-Gen JEPA Algorithmic & Systems TODOs (`1 GPU` Friendly — Core Research!)

| ID | What Future JEPA Needs | Compute | Target Files | Fixed-Setting Acceptance Benchmark |
| :--- | :--- | :---: | :--- | :--- |
| **`NEXT-01`** | **Object-Slot / Particle-Graph Latent JEPA** *(fix multi-body set blurring)* | `1× GPU` | `latentlab/models/`, `latentlab/envs/granular_sweep.py` | Under locked `18k` transitions on `GranularSweep (+4 Debris)`, lift full-pile SR from `7.5% → >40%` (while keeping `0%` clutter drop) vs `8×8` spatial `H-JEPA` and `DINO-WM`. |
| **`NEXT-02`** | **Discrete / Mixture Stochastic Residual Predictor** *(fix occlusion & branching mean-blur)* | `1× GPU` | `latentlab/models/jepa_ecosystem.py` | Stop deterministic spatial patch blurring of occluded cars on `DrivingOccluder` (`Spatial CEM` `16% → >75%` without privileged kinematic formulas) and improve `2048 d=4`. |
| **`NEXT-03`** | **Hybrid Discrete-Continuous Mode-Switch Rollout (`Jump-JEPA`)** | `1× GPU` | `latentlab/models/jepa_ecosystem.py` | Fix multi-step `CEM` drift across binary modal-close jumps on `4D ScrollModalGUI` (`G-02c` `4-step CEM` `0% → >80%`, matching/beating `0-step`'s `72.5%`). |
| **`NEXT-04`** | **Explicit 3D Spatial Memory (`SLAM-JEPA`) + Topological Waypoint Coupling** | `1× GPU` | `latentlab/models/`, `latentlab/envs/{minicraft3d,tworoom}.py` | Lift `MiniCraft-3D` behind-camera ore `R²` from `-0.016 → >+0.35`, and couple `Open-Jev` (`0%` crash) with a latent topological graph planner on `Two-Room Runtime Hazard` (`4% → >80%` SR). |
| **`NEXT-05` (`SCALE-06`)** | **`<3 ms` (`>330 Hz`) Compiled CUDA-Graph / Triton Spatial-CEM Kernel** | `1× GPU` | `latentlab/planner/`, `latentlab/models/jepa_ecosystem.py` | Cut `N=96, H=6` `HazardAwareHJEPA.plan_cem + OpenJev` latency from `60 ms → <3.0 ms/step` with bit-verified SR parity. |

### B. Community Co-Scaling & Ecosystem Plugin Tracks (`SCALE-01`–`SCALE-05`, `PLUGIN-01`–`PLUGIN-04`)

| ID | Track Title | Compute Tier | Deliverable Under Fixed-Setting Protocol |
| :--- | :--- | :---: | :--- |
| **`PLUGIN-01`** | **Natural-Language → `Open-Jev / LeJudge` Constraint Compiler (`Laya` style)** | `1× GPU` | Compile English safety rules (*"never click Accept Adware"*, *"yield to occluded left lane"*) once per episode into `<0.3 ms` batched tensor predicates inside `CEM`. |
| **`SCALE-01`** | **Pretrained Backbone + `HA-CALI` LoRA (`V-JEPA 2.1` / `DINOv3` / `SigLIP-2`)** | `4–16 GPUs` | Test whether top-2-block LoRA + `HA-CALI` fixes Frozen `DINO-WM`'s particle blur on `GranularSweep` while preserving its `95%` UI accuracy on `ScrollModalGUI`. |
| **`SCALE-02`** | **Closed-Loop `ManiSkill3` / `LIBERO` Robotics Harness** | `4–8 GPUs` | Bring GPU-vectorized `ManiSkill3` / `LIBERO` (`128×128`) into our fixed-data harness comparing `Diffusion Policy`, `DrQ-SAC`, `DINO-WM`, and `H-JEPA + Open-Jev`. |
| **`SCALE-03`** | **1080p `BrowserGym` / `OSWorld-Lite` Foveated CUA** | `2–8 GPUs` + Docker | Coarse full-screen tokens + high-res cursor crop + `Qwen3.5` high-level subgoals + `Open-Jev` destructive-click shield. |
| **`SCALE-04`** | **Multi-Agent Interactive Traffic (`Waymax` / `nuPlan-Mini`)** | `4–8 GPUs` | Stress-test `NEXT-02` stochastic belief rollouts + `Open-Jev` in 32-vehicle reactive traffic. |
| **`SCALE-05`** | **Open-Vocabulary Latent Program Synthesis on Full `ARC-AGI-2`** | `1–4 GPUs` | Replace the 12-operator DSL in `G-04` with compositional object-level routines proposed by `Qwen3.5` and verified by 3-pair latent consistency. |
| **`PLUGIN-02/03/04`** | **Live Desktop CUA Drivers / `Craftium` 3D Bridge / `latent-journey-eval` CLI** | `Laptop / 1 GPU` | Modular optional plugins (`pip install latent-journey[cua]`) & standardized HuggingFace JSON leaderboard validator. |

---

## 3. How the Community Gets Involved (`4` Low-Barrier Ways + The 4-Lock Fair Protocol)

You do **not** need a multi-node H200 cluster to make a core contribution to **Latent Journey**. Most probes run at **`1,500–12,000 FPS` on CPU** and train in **`1–3 minutes` on a single `<8 GB` consumer GPU**.

### The 4-Lock Fair Comparison Protocol (Required for Every PR)
1. **Lock 1 — Data & Interaction Parity:** Never give JEPA extra transitions or privileged state. Offline comparisons lock the exact same transition buffer (`18k` or `20k`); online RL baselines report exact environment step budgets (`20k / 50k / 100k`).
2. **Lock 2 — Explicit Provenance Tagging:** Tag every row as `classical_privileged`, `classical_vision`, `rl_online_pixel`, `rl_offline_pixel`, `open_jepa_scratch` (`LeWM`/`EB-JEPA`), `open_jepa_frozen_backbone` (`DINO-WM`/`V-JEPA 2`), `vlm_zeroshot`/`vlm_lora`, or `nextgen_jepa`.
3. **Lock 3 — Full Speed + Safety + Collapse Accounting:** Report `SR (% ± 95% Bootstrap CI)`, `ms/step & Hz`, `training & eval destructive crashes/traps`, and `CollapseGuard` (`mean_std`, `min_std`, `eRank`, `fake_erank_trap`).
4. **Lock 4 — Negative Results Are First-Class Citizens:** If you test a popular idea under our locked budget and it *fails* or *adds 10× latency for +1% SR*, **submit the raw `benchmarks/*.json` anyway** — clean negative findings are merged into the main tables and credited in the repository report!

### Four Plug-and-Play Contribution Paths

#### Path 1: Propose a 40-Line "JEPA-Breaker" Diagnostic Probe (`CPU / 1 GPU`, *Easiest & Highest Signal!*)
Open a [New Diagnostic Probe Issue](../.github/ISSUE_TEMPLATE/new_diagnostic_probe.md) or PR adding a fast, pure-NumPy `64×64` closed-loop world in `latentlab/envs/` that isolates a real-world failure mode (e.g., deformable cable wrapping, tool leverage, rhythmic timing, multi-tab memory):

```python
import numpy as np
from latentlab.envs.pusht import ContinuousStepResult

class MyDiagnosticProbeEnv:
    action_dim = 2

    def __init__(self, seed: int = 0):
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> np.ndarray: ...
    def state_vector(self) -> np.ndarray: ...          # Used ONLY by privileged baselines & optional Open-Jev probe
    def render_rgb(self, size: int = 64) -> np.ndarray: ...
    def render_goal_rgb(self, size: int = 64) -> np.ndarray: ...
    def heuristic_expert_action(self) -> np.ndarray: ...
    def step(self, action: np.ndarray) -> ContinuousStepResult: ...
```

#### Path 2: Test a Next-Gen JEPA Fix Under Locked Budget (`NEXT-01`–`NEXT-05`, `1 GPU`)
Pick one of `NEXT-01`–`NEXT-05` above, guard training with `CollapseGuard`, and compare against our locked baselines:

```python
from latent_journey import CollapseGuard, OpenJevConstraintJudge

guard = CollapseGuard(min_mean_std=0.05, min_channel_std=0.01)
report = guard.inspect(model.encode(x_batch[:, 0]))
if not report.healthy:
    print(f"[CollapseGuard] fake_erank={report.fake_erank_trap} | mult={report.recommended_sigreg_mult}")
    sigreg_weight *= report.recommended_sigreg_mult
```

#### Path 3: Add an Open-Source World Model Adapter or `Open-Jev` Rule Compiler (`1 GPU`)
Plug a community world model (`PLDM`, `DreamerV3`, `Diffusion Policy`, `DINOv3-WM`) or natural-language `Open-Jev` compiler (`PLUGIN-01`) into `latentlab/models/jepa_ecosystem.py`:

```python
judge = OpenJevConstraintJudge(latent_dim=256, desc_dim=6).to(device)
judge.fit_probe(z_pooled_train, state_descriptors_train, steps=500)

action = hjepa.plan_cem(
    z0, z_goal,
    horizon=6, num_samples=96, num_elites=16, num_iters=3,
    use_subgoal=True,
    jev_judge=judge,
    jev_rule={"type": "avoid_circle", "hx": 0.50, "hy": 0.42, "hr": 0.072, "margin": 0.065},
)
```

#### Path 4: Multi-GPU Scaling Relay (`SCALE-01`–`SCALE-05`, `4+ GPUs`)
Claim an open `SCALE-*` track in [`docs/COLLABORATOR_SYNC.md`](COLLABORATOR_SYNC.md), run the locked protocol on `ManiSkill3`, `LIBERO`, `BrowserGym`, or `V-JEPA 2.1`/`DINOv3`, and commit the raw JSON output to `benchmarks/` (never `.pt` weights or `data_cache/`).

---

## 4. Local Setup & Verification (`<6 seconds` on CPU)

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab
pip install -e ".[dev]"

# Verify code style & all 11 unit tests on CPU
ruff check latent_journey/ latentlab/ tests/ scripts/
pytest -v tests/
```
