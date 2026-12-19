<div align="center">

# Latent Journey

### *Charting How Future Action-Conditioned JEPA Should Be Built — Through Fixed-Budget, Fair Multi-Paradigm Probes*

**Not a SOTA leaderboard. Under locked data budgets, seeds, and latency/safety accounting across 14 diagnostic tasks, we merge 20 baselines across 7 families (plus 3-seed placebo-controlled mechanistic probes) to debate two questions: *Why JEPA?* and *What JEPA?***

[![Tests](https://img.shields.io/badge/Checks-ruff_0_%7C_pytest_12%2F12-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v0.9.0-1A73E8.svg)](pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-Fixed_Setting_%26_Fair_Baselines-0B57D0.svg)](docs/DEVELOPER_GUIDE.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

<br/>

**[中文版 (README_ZH)](README_ZH.md) · [Conclusions, 4 Foundational Laws & Roadmap](docs/WHY_JEPA_AND_WHAT_JEPA.md) · [Developer & Fair Protocol Guide](docs/DEVELOPER_GUIDE.md) · [69-Experiment Ledger](docs/deep_dives/EXPERIMENT_LEDGER.md) · [Visual Showcase](demo/index.html) · [Roadmap Board](demo/collaborator_board.html)**

<br/>

<img src="assets/card_hero_why_and_what_jepa.png" alt="Latent Journey: Why JEPA and What JEPA Unified Scorecard" width="98%"/>

</div>

---

## Two Core Questions & Nine Preliminary Conclusions (Open for Community Debate)

> Full merged baseline tables, 3-seed placebo-controlled proofs, and 69 raw JSON logs: **[`docs/WHY_JEPA_AND_WHAT_JEPA.md`](docs/WHY_JEPA_AND_WHAT_JEPA.md)**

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
9. **Four 3-Seed, Placebo-Controlled Foundational Laws (`Wave H`, `fig19`–`fig20`):**
   - **Law I (Placebo-Predictor Guillotine):** Replacing `predict_next(z, a)` with `Identity` ($z'=z$), `Action-Deaf` ($f(z, 0)$), or `Shuffled-Action` placebos collapses zero-prior planning from **`92.2% ± 5.7%` → `0.0% ± 0.0%`** (`+28.9 pts` genuine stitching gain over Pure BC `63.3%`), and jumps runtime obstacle crashes from **`0.0%` → `47.8%–52.2%`**.
   - **Law II (Nonlinear Variance Hijacking):** Under `K=6` same-hue distractors, `LeWM`, `EB-JEPA`, and `Frozen DINOv2` entangle task and distractor features (`R² = 0.04 / -0.08 / -0.24`; `71–74%` distance energy hijacked) so post-hoc linear Mahalanobis projections fail — **`HA-CALI` must backprop into the encoder (`R² = 0.54 ± 0.02`, `80.5%` task energy)**.
   - **Law III (Causal Confounding & Spatial-Residual Trap):** `Do-JEPA` preserves **`2.59×` `do(a)` dynamics sensitivity** under `ρ=0.97` observational confounding (exposing encoder-policy cue leakage), and `H=5` receding-horizon `CEM` beats `H=0` BC by **`2.65×` (`50.0%` vs `18.9%`)** under unseen crosswind — while naive spatial-token residual reuse (`z' = f(z,a) + e_z`) stamps phantom dipoles at old pixel cells (`38.9%`).
   - **Law IV (The Representation No-Free-Lunch Triad):** `8×8` dense spatial grids win boundary contact (`Push-T` **`67.8% ± 8.8%`**) but erase rotation (`θ R² = -0.37`); 18k unsupervised Slot-Attention collapses on contact (`4.4%`); **`16×16` 2nd-Moment Keypoints flip `θ R²` positive (`+0.32 ± 0.17`, peak `+0.49`) & lead `N=12` OOD particle coverage (`33.8%`)** while trading off edge contact (`30.0%`) — motivating **Dual-Stream Spatial + Moment JEPAs (`NEXT-01`)** alongside `NEXT-02`–`NEXT-05`.

<div align="center">
<img src="assets/card_v09_placebo_and_metric_hijacking.png" alt="Foundational Laws I & II: Placebo Predictors & Nonlinear Variance Hijacking" width="95%"/>
<br/><br/>
<img src="assets/card_v09_causal_ladder_and_object_slots.png" alt="Foundational Laws III & IV: Causal Confounding & Representation Triad" width="95%"/>
</div>

---

## Merged Baseline Zoo & 1-Command Quickstart

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

# Inspect all 20 merged baselines (7 families), 14 probes & preliminary conclusions
python scripts/run_latent_journey.py --list --summary
python scripts/run_latent_journey.py --smoke-all

# Run CPU lint & 12/12 unit tests (<7s)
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

All 69 raw JSON benchmarks in [`benchmarks/`](benchmarks/) were run on a single `4× NVIDIA H200` node — enough to isolate mechanism, data-mix, and paradigm laws cleanly, **not** enough to scale 1M-hour video pretraining, multi-robot `Open-X / ManiSkill3` fleets, or 500-VM `OSWorld / BrowserGym` clusters alone.

Join under our **4-Lock Fixed-Setting Protocol** (negative results are first-class citizens — see **[`docs/WHY_JEPA_AND_WHAT_JEPA.md` §4](docs/WHY_JEPA_AND_WHAT_JEPA.md)** & **[`docs/DEVELOPER_GUIDE.md`](docs/DEVELOPER_GUIDE.md)**):
- **Path 1 (`CPU / Laptop`, ~40 LOC):** Propose a ["JEPA-Breaker" Diagnostic Probe](.github/ISSUE_TEMPLATE/new_diagnostic_probe.md) exposing a new physical/causal failure mode.
- **Path 2 (`1 Consumer GPU`, `<15 min`):** Tackle `NEXT-01` (Object-Slots), `NEXT-02` (Stochastic Residuals), `NEXT-03` (Jump-JEPA), `NEXT-04` (`SLAM-JEPA`), or `NEXT-05` (`<3 ms` Compiled CEM) under locked `18k–20k` transitions.
- **Path 3 (`1 GPU`):** Add fair adapters (`PLDM`, `DreamerV3`, `Diffusion Policy`, `DINOv3`) or `PLUGIN-01` (Natural-Language → `Open-Jev` `<0.3 ms` compiler).
- **Path 4 (`4+ GPUs` Relay):** Validate our probe laws at scale on `ManiSkill3 / LIBERO` (`SCALE-02`), `BrowserGym` (`SCALE-03`), or `Waymax` (`SCALE-04`).

---

## Lean Repository Structure

```text
LatentLab/
├── latent_journey/              # Unified `import latent_journey` API (merged 20 baselines & 14 probes)
├── latentlab/                   # Core engine (`envs/`, `models/foundational_laws.py`, `jepa_ecosystem.py`, `classical_and_rl.py`)
├── docs/
│   ├── WHY_JEPA_AND_WHAT_JEPA.md   # Merged 7-family baselines, 4 foundational 3-seed laws & NEXT-01..05 roadmap
│   ├── DEVELOPER_GUIDE.md          # 60-second setup, 4-Lock fair protocol, wave repro map & 3 plug-in recipes
│   └── deep_dives/                 # EXPERIMENT_LEDGER.md (69 JSONs) + 4 wave technical appendices
├── assets/                      # Lean 5.1 MB Epoch-AI light-editorial figures (17 PNG cards + 17 PDFs)
├── scripts/                     # `run_latent_journey.py` unified CLI, wave A–H runners, `figures/` & `patches/`
├── benchmarks/                  # 69 immutable raw JSON evaluation logs + `eval_tri_domain.py`
├── demo/                        # Light editorial interactive pages (`index.html`, `collaborator_board.html`)
└── tests/test_latentlab.py      # Fast CPU unit test suite (12/12 passing in <7s)
```

Released under [Apache License 2.0](LICENSE).
