# LatentLab Developer Guide & Community Scaling Roadmap (`v0.7.0`)

> **TL;DR:** `LatentLab` was built on **a single `4× NVIDIA H200` node** as a controlled, 100%-reproducible **scientific probe bench** for action-conditioned JEPA and latent-space control.
> A 4-GPU node **can** cleanly isolate representation collapse laws, data-mix scaling thresholds, search deadlocks, and fair head-to-head trade-offs against Classical Control, Online/Offline RL, VLMs (`Qwen3.5-2B`), and open-source JEPA variants (`LeWM`, `EB-JEPA`, `DINO-WM`, `Open-Jev / LeJudge`).
> A 4-GPU node **cannot** pretrain 1B-parameter video encoders on `10^6` hours of Internet video, train multi-embodiment robot policies across 50 physical arms, or run 500 concurrent live OS virtual machines. **Those scaling frontiers are explicitly scoped below as open Community TODO Tracks (`SCALE-01`–`SCALE-06` & `PLUGIN-01`–`PLUGIN-04`).**

---

## 1. Honest Scaling Boundary: What `4× H200` Proved vs. What Requires Community Scale

Many world-model repositories blur the line between **controlled mechanism probes** and **foundation-scale deployment claims**. `LatentLab` enforces a strict, transparent boundary:

| Dimension | What `LatentLab` (`v0.1`–`v0.7`, `4× H200`) Proves Cleanly | What `4× H200` **Cannot** Scale Alone (Needs Community TODO) |
| :--- | :--- | :--- |
| **Visual Pretraining** | Compares **100% from-scratch domain encoders** (`LeWM`, `EB-JEPA`, `CALI-JEPA`, `H-JEPA`) against **frozen foundation backbones** (`facebook/dinov2-small` in `DINO-WM`, `facebook/vjepa2-vitg-fpc64-384` in Macro `321M`) with from-scratch predictors. | **Large-scale action-aware encoder pretraining** (`10^5–10^6` hours of egocentric/robotics video) where representation invariance and controllability (`HA-CALI`) co-evolve at scale (`SCALE-01`). |
| **Robotics & Contact Physics** | **Closed-loop `64×64` physics probes** isolating sliding contact + camouflage (`Push-T`), multi-particle deformable pile splitting (`GranularSweep`), and two-stage kinematic deadbolts (`ArticulatedLatch`), plus **offline held-out metrics** on `LIBERO`. | **Multi-embodiment real-robot & high-DoF 3D scaling** (`Open-X Embodiment`, `DROID`, closed-loop `LIBERO-90` / `RoboCasa` MuJoCo farms at `224×224` wrist + third-person views) (`SCALE-02`). |
| **Desktop / Web CUA** | **Closed-loop GUI probes** isolating sub-pixel cursor targeting (`DesktopGUI`), `4D` off-screen viewport scrolling + preemptive adware modal traps (`ScrollModalGUI`), and `<0.3 ms` `Open-Jev` constraint filtering, plus **offline** `Mind2Web+AC`. | **1080p live OS & browser VM clusters** (`OSWorld`, `WindowsAgentArena`, `BrowserGym`) with hierarchical multi-scale patch tokens + VLM semantic grounding (`SCALE-03`, `PLUGIN-01`). |
| **Autonomous Driving & POMDP** | **Closed-loop occluded cross-traffic + crimson clutter** (`DrivingOccluder`) proving temporal `GRU` memory (`56% → 82%`) and resolving the `CALI` exogenous-hazard paradox via `HA-CALI + GRU-Unrolled CEM`. | **Multi-agent interactive traffic** (`nuPlan`, `Waymax`) with 32–64 reactive vehicles, lane graphs, and stochastic multi-modal futures (`SCALE-04`). |
| **3D Open-World & Games** | **Closed-loop 3D raycast & discrete/arcade probes** (`MiniCraft-3D`, `1-Box` & `2-Box Sokoban`, `2048`, `Snake`, `Breakout`) + **offline** `ViZDoom`. | **70k-hour open-world gameplay** (`MineRL / VPT` full tech-tree crafting, closed-loop `ViZDoom` deathmatch) (`PLUGIN-02`). |
| **Abstract Rule Induction** | **Goal-Conditioned `ARC-Ops`** (`v0.2`–`v0.4`) AND **Official-Format 3-Pair Few-Shot `ARC-AGI` Rule Induction** (`v0.7` `G-04`, zero access to `test_output`, `Qwen3.5-2B × MicroJEPA` cross-pair latent verification) over a 12-operator DSL. | **Open-ended program synthesis on the full 400-task `ARC-AGI-1/2` public evaluation set** without a fixed 12-primitive operator vocabulary (`SCALE-05`). |
| **Control Frequency (`Hz`)** | `0-step` latent policy heads run at **`1.3–2.2 ms` (`450–750 Hz`)**; `Open-Jev / LeJudge` scores `576` imagined states in **`<0.3 ms`**; eager PyTorch `8×8` spatial CEM runs at **`11–35 ms` (`30–90 Hz`)**. | **Sub-`3 ms` (`>300 Hz`) compiled spatial-token CEM/MPPI** via `torch.compile`, CUDA Graphs, FP8, and fused Triton rollout kernels (`SCALE-06`). |

---

## 2. Prioritized Community TODO Roadmap (Claimable Tracks)

Check [`docs/COLLABORATOR_SYNC.md`](COLLABORATOR_SYNC.md) before starting a track and open an Issue or draft PR referencing the Track ID so collaborators and coding agents do not duplicate GPU runs.

### A. Scaling & Systems Tracks (`SCALE-01` – `SCALE-06`)

| ID | Track Title | Compute Tier | Target Modules | Concrete Deliverable & Acceptance Bar |
| :--- | :--- | :--- | :--- | :--- |
| **`SCALE-01`** | **Pretrained Backbone Scaling (`V-JEPA 2.1` / `DINOv3` / `SigLIP-2` + LoRA vs Frozen)** | `4–32 GPUs` | `latentlab/encoders/`, `latentlab/models/jepa_ecosystem.py` | Benchmark frozen vs top-2-block LoRA fine-tuning with `HA-CALI` across `GranularSweep`, `ArticulatedLatch`, and `Push-T Camouflage`; measure whether `HA-CALI` fixes `DINO-WM`'s fine-pose blindness without catastrophic forgetting. |
| **`SCALE-02`** | **Closed-Loop `LIBERO` / `ManiSkill3` / `Open-X` Robotics Adapter** | `4–8 GPUs` | `latentlab/envs/`, `scripts/` | Wrap vectorized GPU `ManiSkill3` or `LIBERO-Spatial/Object/Goal` (`128×128` + proprioception) into `LatentLab`'s closed-loop harness; compare `DrQ-SAC`, `Diffusion Policy`, `DINO-WM`, and `H-JEPA + Open-Jev`. |
| **`SCALE-03`** | **High-Res `BrowserGym` / `OSWorld-Lite` Closed-Loop CUA** | `2–8 GPUs` + Docker | `latentlab/runtime/`, `latentlab/envs/scroll_modal_gui.py` | Foveated multi-scale encoder (coarse full-screen tokens + high-res cursor crop) paired with `Qwen3.5` high-level subgoals and `Open-Jev` destructive-click safety gating inside Dockerized `BrowserGym`. |
| **`SCALE-04`** | **Stochastic Multi-Modal Predictor for `Waymax` / `nuPlan-Mini`** | `4–8 GPUs` | `latentlab/models/jepa_ecosystem.py` | Add discrete latent residual codes (`VQ` or Gaussian mixture `z_stoch`) on top of `HA-CALI + GRU-Unrolled CEM` to stop deterministic mean-blurring at multi-agent intersections (`D-04`). |
| **`SCALE-05`** | **Open-Vocabulary Latent Operator Library for `ARC-AGI-2`** | `1–4 GPUs` | `latentlab/envs/arc_agi.py` | Replace fixed 12-op DSL with compositional object-centric latent routines proposed by `Qwen3.5` / `Coder-LLM` and pruned by `MicroJEPA` 3-pair latent consistency energy. |
| **`SCALE-06`** | **`<3 ms` Compiled CUDA-Graph / Triton Spatial-CEM Kernel** | `1 GPU` *(Good First Systems PR!)* | `latentlab/planner/`, `latentlab/models/jepa_ecosystem.py` | Wrap `HazardAwareHJEPA.plan_cem` + `OpenJevConstraintJudge` in static-shape `torch.cuda.CUDAGraph` / `torch.compile(mode="reduce-overhead")`; hit `<3.0 ms/step` (`>330 Hz`) for `N=96, H=6` with bit-verified SR parity. |

### B. Downstream Plugin & Ecosystem Tracks (`PLUGIN-01` – `PLUGIN-04`)

| ID | Plugin Title | Compute Tier | Target Modules | Concrete Deliverable & Acceptance Bar |
| :--- | :--- | :--- | :--- | :--- |
| **`PLUGIN-01`** | **Natural-Language → `Open-Jev / LeJudge` Constraint Compiler** | `1 GPU` *(High-Impact PR!)* | `latentlab/models/jepa_ecosystem.py` | Following [`AbdelStark/lejudge-jev-jepa`](https://github.com/AbdelStark/lejudge-jev-jepa) (`Laya`), compile arbitrary user safety strings (*"never click Accept Adware"*, *"keep 8 cm from red hazard"*) via an LLM once at episode start into batched tensor predicates running at `<0.3 ms` inside `CEM`. |
| **`PLUGIN-02`** | **Cross-Platform Desktop CUA Runtime (`ScreenCaptureKit` / `PipeWire` / `DXGI`)** | `Laptop / 1 GPU` | `latentlab/runtime/desktop.py` | Optional extras (`pip install latentlab[cua]`) with hardware cursor-movement emergency yield (`<15 ms` human override). |
| **`PLUGIN-03`** | **Closed-Loop `MineRL` / `Craftium` / `ViZDoom` Bridge** | `1–2 GPUs` | `latentlab/adapters/minecraft.py` | Lightweight `Craftium` (Minetest C++/Lua, no slow JVM) or `ViZDoom` closed-loop wrapper for `H-JEPA` 3D POMDP memory testing. |
| **`PLUGIN-04`** | **HuggingFace Hub Benchmark Dataset & Leaderboard CLI** | `CPU / 1 GPU` *(Good First Issue!)* | `latentlab/data/`, `scripts/` | `latentlab-eval --model my_jepa --suite core14` CLI exporting standardized `benchmarks/*.json` + schema validation. |

---

## 3. Codebase Architecture & 14-World Map (`v0.7.0`)

```text
LatentLab/
├── latentlab/
│   ├── envs/                        # 14 Closed-Loop Probe Worlds (CPU-fast, zero proprietary sim license)
│   │   ├── pusht_contact.py         # [Contact Manipulation] Sliding T-block + 3 distractors / same-hue camouflage
│   │   ├── granular_sweep.py        # [Deformable Pile, v0.7] 8 colliding granular pucks + drifting debris
│   │   ├── articulated_latch.py     # [Kinematic Constraint, v0.7] 2-stage deadbolt latch -> hinged door + jam trap
│   │   ├── tworoom_wall.py          # [Navigation + Safety] Wall doorway + 0-shot runtime red hazard zone
│   │   ├── driving_occluder.py      # [POMDP Autonomous Driving] Occluded cross-traffic + crimson bridge clutter
│   │   ├── desktop_gui.py           # [Desktop CUA] Sub-pixel button target + destructive red trap button
│   │   ├── scroll_modal_gui.py      # [4D CUA, v0.7] Off-screen viewport scrolling + preemptive adware modal popup
│   │   ├── sokoban.py               # [Combinatorial Planning] Procedural 1-Box & Hard 2-Box Sokoban + BFS oracle
│   │   ├── arc_agi.py               # [Visual Reasoning] Goal-Conditioned ARC-Ops & 3-Pair Few-Shot Rule Induction
│   │   ├── minicraft3d.py           # [3D Ego-Voxel] First-person 3D raycast navigation & obstacle avoidance
│   │   ├── game2048.py              # [Stochastic Strategy] 4x4 2048 with adversarial/random tile spawns
│   │   ├── snake.py                 # [Long-Horizon Arcade] Self-trapping grid survival
│   │   └── breakout.py              # [High-Speed Reflex] Deterministic/ballistic paddle-ball physics
│   ├── models/
│   │   ├── jepa_ecosystem.py        # [v0.7] MinimalOpenJEPA (LeWM & EB-JEPA), DINOWMWorldModel (Frozen DINOv2),
│   │   │                            #        OpenJevConstraintJudge (<0.3ms System-1 safety plane),
│   │   │                            #        HazardAwareHJEPA (HA-CALI + GRU-Unrolled CEM + Subgoal H-JEPA), CollapseGuard
│   │   ├── continuous_jepa.py       # [v0.5] ContinuousControlJEPA (8x8 spatial tokens, CALI, Temporal GRU, SIGReg)
│   │   ├── classical_and_rl.py      # [v0.6] Classical PD/MPPI/Kalman-MPC/A* + Online PPO, DrQ-SAC, Dueling-DDQN, Offline IQL/TD3+BC
│   │   ├── micro_jepa.py            # [v0.2-v0.4] Discrete MicroJEPA + LTT cycle-penalized latent search
│   │   ├── baselines.py             # Flow-Diffusion World Model & VQ-Autoregressive World Model
│   │   └── predictor.py             # Macro 321M V-JEPA-2 action-conditioned world model
│   ├── encoders/                    # Frozen foundation vision wrappers (V-JEPA 2, DINOv2)
│   ├── planner/                     # Batched CEM / MPPI latent trajectory optimizers
│   └── runtime/                     # Real-time control loop & safety hooks
├── configs/                         # 4x H200 configs & S-00..S-06 hyperparameter sweep matrices
├── scripts/                         # Wave A–G reproducible experiment runners & Epoch-AI figure renderers
├── benchmarks/                      # Immutable raw JSON outputs (every number in docs traces to a JSON here!)
├── docs/                            # Deep-dive reports & collaborator/agent sync ledger
└── tests/                           # Fast CPU unit test suite (<6s via pytest)
```

---

## 4. Developer Extension Recipes

### Recipe A: Add a New Closed-Loop Downstream Probe (`~40 LOC`)

Every continuous probe in `latentlab/envs/` implements a lightweight, dependency-free interface so Classical Control, Online/Offline RL (`PPO`, `DrQ-SAC`, `IQL`), `LeWM`, `EB-JEPA`, `DINO-WM`, and `H-JEPA + Open-Jev` can benchmark on it immediately:

```python
import numpy as np
from dataclasses import dataclass

@dataclass
class StepOut:
    obs_rgb: np.ndarray   # uint8 (64, 64, 3)
    reward: float
    done: bool
    info: dict            # Must include {"success": bool, "crashed": bool}

class MyCustomProbeEnv:
    action_dim = 2

    def __init__(self, seed: int = 0):
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        ...
        return self.render_rgb(64)

    def state_vector(self) -> np.ndarray:
        """Low-D physical descriptor used ONLY by privileged baselines & optional Open-Jev probe fitting."""
        return np.zeros(6, dtype=np.float32)

    def render_rgb(self, size: int = 64) -> np.ndarray: ...
    def render_goal_rgb(self, size: int = 64) -> np.ndarray: ...
    def heuristic_expert_action(self) -> np.ndarray: ...
    def step(self, action: np.ndarray) -> StepOut: ...
```

### Recipe B: Monitor Any Custom JEPA with `CollapseGuard` (Avoid the Fake-`eRank` Trap!)

In `v0.4` (`Wave A`), we proved that a completely dead encoder (`mean_std = 0.0002`, `0%` control success) can exhibit **high `eRank = 69` and `isotropy = 0.97`** from isotropic float16 numerical noise. Always wrap training loops with `CollapseGuard`:

```python
from latentlab.models.jepa_ecosystem import CollapseGuard

guard = CollapseGuard(min_mean_std=0.05, min_channel_std=0.01)

# Every 200 steps during training:
report = guard.inspect(model.encode(x_batch[:, 0]))
if not report.healthy:
    print(f"[CollapseGuard] Warning: fake_erank={report.fake_erank_trap} | mult={report.recommended_sigreg_mult}")
    sigreg_weight *= report.recommended_sigreg_mult
```

### Recipe C: Attach an `Open-Jev / LeJudge` System-1 Constraint Plane to Any JEPA

Inspired by [`AbdelStark/lejudge-jev-jepa`](https://github.com/AbdelStark/lejudge-jev-jepa), you do **not** need to retrain a world model when runtime safety rules change—fit a tiny descriptor probe on frozen latents (`<0.5 s`) and score `N × H = 576` imagined states inside `CEM` in **`<0.3 ms`**:

```python
from latentlab.models.jepa_ecosystem import OpenJevConstraintJudge

judge = OpenJevConstraintJudge(latent_dim=256, desc_dim=6).to(device)
judge.fit_probe(z_pooled_train, state_descriptors_train, steps=500)

# At test time, inject a zero-shot geofence or UI modal constraint directly into CEM:
action = hjepa.plan_cem(
    z0, z_goal,
    horizon=6, num_samples=96, num_elites=16, num_iters=3,
    use_subgoal=True,
    jev_judge=judge,
    jev_rule={"type": "avoid_circle", "hx": 0.50, "hy": 0.42, "hr": 0.072, "margin": 0.065},
)
```

---

## 5. Development Workflow & PR Standards

1. **Install & Verify Locally (CPU-only, `<6 seconds`):**
   ```bash
   pip install -e ".[dev]"
   ruff check latentlab/ tests/ scripts/
   pytest -v tests/
   ```
2. **Strict Provenance Tags in Every Benchmark JSON & Table:**
   - Tag every row with its exact regime: `classical_privileged`, `classical_vision`, `rl_online_pixel`, `rl_offline_pixel`, `open_jepa` (`LeWM` / `EB-JEPA` / `Frozen DINOv2 DINO-WM`), `vlm_zeroshot` / `vlm_lora_sft`, or `latentlab_v07`.
   - Report **Success Rate (`% ± 95% CI`)**, **Inference Latency (`ms/step` & `Hz`)**, **Training Env Steps / Wall-Clock Seconds**, and **Safety Violations (`train` & `eval` crash/trap episodes)**.
3. **Immutable Evidence Policy:**
   - Never edit historical `benchmarks/*.json` files; write new experiments to new timestamped/versioned JSON filenames.
   - Never commit `.pt` / `.safetensors` weights, `data_cache/`, or hardcoded local paths (`/pfs/`, `/home/`).
4. **Coordinate via [`docs/COLLABORATOR_SYNC.md`](COLLABORATOR_SYNC.md) & [`AGENTS.md`](../AGENTS.md):**
   - Both human contributors and autonomous coding agents share the same Experiment State Ledger in `docs/COLLABORATOR_SYNC.md` §2. Claim a `QUEUED` item before running multi-hour sweeps, and link the resulting `benchmarks/*.json` in your PR.
