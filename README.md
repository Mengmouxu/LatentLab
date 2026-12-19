<div align="center">

# Latent Journey

### *Charting How Future Action-Conditioned JEPA Should Be Built — Through Fixed-Budget, Fair Multi-Paradigm Probes*

**Not a SOTA leaderboard. Under locked data budgets, seeds, and latency/safety accounting across 14 diagnostic tasks, we merge 19 baselines across 7 families to debate two questions: *Why JEPA?* and *What JEPA?***

[![Tests](https://img.shields.io/badge/Checks-ruff_0_%7C_pytest_11%2F11-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v0.8.0-1A73E8.svg)](pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-Fixed_Setting_%26_Fair_Baselines-0B57D0.svg)](docs/DEVELOPER_GUIDE.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

<br/>

**[中文版 (README_ZH)](README_ZH.md) · [Conclusions & Next-Gen Roadmap](docs/WHY_JEPA_AND_WHAT_JEPA.md) · [Developer & Fair Protocol Guide](docs/DEVELOPER_GUIDE.md) · [64-Experiment Ledger](docs/deep_dives/EXPERIMENT_LEDGER.md) · [Visual Showcase](demo/index.html) · [Roadmap Board](demo/collaborator_board.html)**

<br/>

<img src="assets/card_hero_why_and_what_jepa.png" alt="Latent Journey: Why JEPA and What JEPA Unified Scorecard" width="98%"/>

</div>

---

## Two Core Questions & Nine Preliminary Conclusions (Open for Community Debate)

> Full merged baseline tables and 64 raw JSON proofs: **[`docs/WHY_JEPA_AND_WHAT_JEPA.md`](docs/WHY_JEPA_AND_WHAT_JEPA.md)**

### Question 1 — `Why JEPA?` *(Where is JEPA irreplaceable vs. where is it overkill?)*

<div align="center">
<img src="assets/card_v06_speed_accuracy_pareto.png" alt="Classical Control vs RL vs JEPA Speed and Accuracy Pareto" width="95%"/>
</div>

1. **Don't use JEPA on `<1 ms` clean-geometry reflex loops:** On Clean `Push-T` (`70.0% @ 3.7 ms`), Clean `Driving` (`100.0% @ 0.27 ms`), and `Breakout` (`CV+PD 12.28 @ 0.09 ms`, `PPO-100k 12.43 @ 1.9 ms`), Classical Control and cheap-sim RL beat `64×64` world models cleanly.
2. **Moat A — Zero-crash offline learning under camouflaged clutter:** Online RL triggers `7,800` traffic crashes and `90–135` `[Adware]`/`[Delete]` GUI clicks during training; Classical CV collapses under same-hue camouflage (`70.0% → 2.5%` on `Push-T`; `35.0% → 0.0%` on `GranularSweep`). From **`18k–20k` offline mixed transitions (`0` training crashes)**, `HA-CALI JEPA` retains **`52.5%` (`21×` CV)** and **`39.4%` zero-degradation particle bin coverage (`7.4×` CV)**.
3. **Moat B — Millisecond parallel search over deadlocks & 3-pair few-shot rules:** Rolling out `B=128` futures in **`3.25 ms`** (`4.4×–34×` faster than `FlowDiff`/`VQ-AR`) solves **unseen 2-Box `Sokoban` at `78.0% @ 14.5 ms`** (`PPO-80k` & `DDQN-60k` = `0.0%`) and **3-Pair Few-Shot `ARC-AGI` (`12-op DSL`, `0` access to `test_output`) at `94.7% @ 27.5 ms`** (`111×` faster than `Qwen3.5-2B`; `Qwen3.5 × JEPA` lifts `H=3` deepest composition to **`88.0%`**).
4. **Moat C — Curing RL's representation starvation & grounding VLMs:** Scratch 20k Offline `IQL` gets `0.0%` on `Two-Room`; **freezing a 20k JEPA encoder lifts `Latent-IQL` to `57.5% @ 2.13 ms (470 Hz)` in `10.3 s`**.

---

### Question 2 — `What JEPA?` *(75% Usage Error vs. 25% True Next-Gen Architecture Frontier)*

<div align="center">
<img src="assets/card_v07_open_jepa_ecosystem.png" alt="Open-Source JEPA Ecosystem Showdown" width="95%"/>
<br/><br/>
<img src="assets/card_v07_open_jev_and_hacali.png" alt="Open-Jev Constraint Plane and Belief-CEM" width="95%"/>
</div>

5. **Non-collapsed ≠ plannable (`LeWM` & `EB-JEPA` = `0.0%` on non-convex tasks):** Minimalist 2-term open-source JEPAs (`SIGReg` / `VICReg`, no EMA) have healthy rank (`eRank = 22.7–147.5` via `CollapseGuard`), yet score **`0.0%`** across `GranularSweep`, `ArticulatedLatch`, `Two-Room`, and `4D ScrollModalGUI` under Euclidean `||z - z_goal||_2` `CEM-L2`.
6. **`~75%` of "JEPA control failures" are unanchored usage errors (the LLM RLHF `KL` parallel):** Unconstrained Dyna-RL / `CEM` exploits out-of-manifold holes (`H=3` real Breakout crashes `3.8×` to `4.11`). Adding a **Policy-Prior Trust Region** turns the *exact same* `MicroJEPA` into monotonic `H=1→5` gains (`13.16 → 15.91`) and flips the *exact same* Frozen `DINO-WM` from **`0.0% → 95.0%`** on `4D ScrollModalGUI` and **`27.5% → 100.0%`** on `ArticulatedLatch`!
7. **Frozen `DINOv2` vs. Scratch Action-Grounded JEPA is a split verdict:** `DINO-WM + Policy-CEM` wins structured UIs (`95.0%` vs `72.5%`), **but loses `2.3×` on colliding particle debris** (`17.2%` vs `39.4%` bin coverage) and runs **`25.7×` slower** than 0-step reactive `H-JEPA` (`16.5 Hz` vs `423 Hz`).
8. **System-1 `Open-Jev / LeJudge` (`0.13 ms / 576` states) dichotomy:** Decoding occluded traffic belief `h_0` via `Open-Jev` fixes spatial-token occlusion blurring on `Driving + Clutter` (**`16.0% → 100.0%` SR, `0.0%` crash @ `9.1 ms`**). On `Two-Room` corridor-blocking runtime hazards, `Open-Jev` cuts crashes **`88% → 0%`**, while `4.0%` detour SR proves corridor topology changes still require global `Grid A*` (`100% @ 0.65 ms`).
9. **The `~25%` True Next-Gen Architecture TODOs (`NEXT-01`–`NEXT-05`):** Fixing sub-patch `SE(2)` angle blindness (`Push-T` `θ R² = -14.7`) & multi-particle set blur (**`NEXT-01` Object-Slots**), spatial occlusion mean-blur (**`NEXT-02` Stochastic Residuals**), binary UI modal-switch drift (**`NEXT-03` Jump-JEPA**), rear-camera 3D memory (**`NEXT-04` `SLAM-JEPA`**), and **`NEXT-05` `<3 ms` (`>330 Hz`) CUDA-Graph/Triton CEM kernels**.

---

## Merged Baseline Zoo & 1-Command Quickstart

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

# Inspect all 19 merged baselines (7 families), 14 probes & preliminary conclusions
python scripts/run_latent_journey.py --list --summary
python scripts/run_latent_journey.py --smoke-all

# Run CPU lint & 11/11 unit tests (<5s)
ruff check latent_journey/ latentlab/ tests/ scripts/
pytest -v tests/
```

```python
import latent_journey as lj

# Unified programmatic access to all 7 baseline families & 14 fixed-setting probes
print([b.key for b in lj.list_baselines("what_jepa")])
env = lj.build_probe("articulated_latch", seed=0)
model = lj.build_baseline("hjepa_hacali_open_jev", action_dim=2)
```

---

## Honest `4× H200` Boundary & How the Community Gets Involved

All 64 raw JSON benchmarks in [`benchmarks/`](benchmarks/) were run on a single `4× NVIDIA H200` node — enough to isolate mechanism, data-mix, and paradigm laws cleanly, **not** enough to scale 1M-hour video pretraining, multi-robot `Open-X / ManiSkill3` fleets, or 500-VM `OSWorld / BrowserGym` clusters alone.

Join under our **4-Lock Fixed-Setting Protocol** (negative results are first-class citizens — see **[`docs/WHY_JEPA_AND_WHAT_JEPA.md` §4](docs/WHY_JEPA_AND_WHAT_JEPA.md)** & **[`docs/DEVELOPER_GUIDE.md`](docs/DEVELOPER_GUIDE.md)**):
- **Path 1 (`CPU / Laptop`, ~40 LOC):** Propose a ["JEPA-Breaker" Diagnostic Probe](.github/ISSUE_TEMPLATE/new_diagnostic_probe.md) exposing a new physical/causal failure mode.
- **Path 2 (`1 Consumer GPU`, `<15 min`):** Tackle `NEXT-01` (Object-Slots), `NEXT-02` (Stochastic Residuals), `NEXT-03` (Jump-JEPA), `NEXT-04` (`SLAM-JEPA`), or `NEXT-05` (`<3 ms` Compiled CEM) under locked `18k–20k` transitions.
- **Path 3 (`1 GPU`):** Add fair adapters (`PLDM`, `DreamerV3`, `Diffusion Policy`, `DINOv3`) or `PLUGIN-01` (Natural-Language → `Open-Jev` `<0.3 ms` compiler).
- **Path 4 (`4+ GPUs` Relay):** Validate our probe laws at scale on `ManiSkill3 / LIBERO` (`SCALE-02`), `BrowserGym` (`SCALE-03`), or `Waymax` (`SCALE-04`).

---

## Lean Repository Structure

```text
LatentLab/
├── latent_journey/              # Unified `import latent_journey` API (merged 19 baselines & 14 probes)
├── latentlab/                   # Core engine (`envs/`, `models/unified_baselines.py`, `jepa_ecosystem.py`, `classical_and_rl.py`)
├── docs/
│   ├── WHY_JEPA_AND_WHAT_JEPA.md   # Merged 7-family baselines, 9 conclusions & NEXT-01..05 / SCALE-01..04 roadmap
│   ├── DEVELOPER_GUIDE.md          # 60-second setup, 4-Lock fair protocol, wave repro map & 3 plug-in recipes
│   └── deep_dives/                 # EXPERIMENT_LEDGER.md (64 JSONs) + 4 wave technical appendices
├── assets/                      # Lean 4.2 MB Epoch-AI light-editorial figures (15 PNG cards + 15 PDFs)
├── scripts/                     # `run_latent_journey.py` unified CLI, wave runners, `figures/` & `patches/`
├── benchmarks/                  # 64 immutable raw JSON evaluation logs + `eval_tri_domain.py`
├── demo/                        # Light editorial interactive pages (`index.html`, `collaborator_board.html`)
└── tests/test_latentlab.py      # Fast CPU unit test suite (11/11 passing in <5s)
```

Released under [Apache License 2.0](LICENSE).
