# Latent Journey — Developer & Community Guide (`v0.9.0`)

> **Two-Doc Architecture:** Scientific conclusions, merged 7-family baseline tables, and the `NEXT-01`–`NEXT-05` / `SCALE-01`–`SCALE-04` roadmap live in **[`docs/WHY_JEPA_AND_WHAT_JEPA.md`](WHY_JEPA_AND_WHAT_JEPA.md)**. This guide covers **how to run, extend, and contribute** under our fixed-setting fair protocol.

---

## 1. 60-Second Setup & Unified CLI

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab
pip install -e ".[dev]"

# List all 20 merged baselines (7 paradigm families), 14 diagnostic probes & headline findings
python scripts/run_latent_journey.py --list --summary

# Smoke-test any diagnostic probe or all 14 probes on CPU (<2 seconds, zero dataset download required)
python scripts/run_latent_journey.py --smoke-probe articulated_latch
python scripts/run_latent_journey.py --smoke-all

# Optional: clone official Chollet ARC-AGI grids for full 400-task ARC benchmark reproduction
# (ARCWorldEnv automatically uses 16 built-in canonical 10x10 grids when data_cache/arc_agi is absent)
# git clone https://github.com/fchollet/ARC-AGI.git data_cache/arc_agi

# Verify lint (0 errors) and unit test suite (12/12 passing on CPU)
ruff check latent_journey/ latentlab/ tests/ scripts/
pytest -v tests/
```

Programmatic Python API (`import latent_journey`):

```python
import latent_journey as lj

print([b.key for b in lj.list_baselines("what_jepa")])
env = lj.build_probe("granular_sweep", seed=0)
model = lj.build_baseline("hjepa_hacali_open_jev", action_dim=2)
```

---

## 2. Repository & Wave-to-Script Reproducibility Map

All 69 verified JSON artifacts live in [`benchmarks/`](../benchmarks/) and are indexed row-by-row in [`docs/deep_dives/EXPERIMENT_LEDGER.md`](deep_dives/EXPERIMENT_LEDGER.md):

| Wave | Scientific Focus | Repro Entrypoint (`scripts/`) | Output JSONs (`benchmarks/`) | Figures (`scripts/figures/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Unified** | Merged 7-family Synthesis (`Why` & `What`) | `scripts/run_latent_journey.py` | Reads `v05_*`, `v06_*`, `v07_*`, `sweep_*` | `render_hero_why_what.py` (`fig0`) |
| **Waves A–D** | LR tuning (`S-00`), Fake-`eRank`, `EMA=0.90`, `WTA K=3`, Anchored Dyna-RL (`S-07`), Fair `FlowDiff` | `run_waveA_latent_geometry.py`, `run_waveB_latent_physics.py`, `run_waveC_paradigms.py`, `run_waveD_fairness.py` | `sweep_S00*.json` – `sweep_S08*.json`, `sweep_fair_*.json` | `render_latent_space_figures.py` (`fig5`–`fig9`) |
| **Wave E** | Camouflaged `Push-T`, `Two-Room`, `GUI`, `Driving VoE` & 3 Data-Mix Laws | `run_waveE_probes_and_datamix.py`, `run_dm01b_staged_passive.py`, `run_dm02b_perdomain_heads.py` | `v05_P01*.json`, `v05_P02*.json`, `v05_DM01*.json`, `v05_DM02*.json` | `render_v05_probes_datamix.py` (`fig10`–`fig12`) |
| **Wave F** | Classical Control (`PD`, `MPPI`, `KF+MPC`, `Grid A*`) vs Online/Offline RL vs JEPA | `run_waveF_control_vs_rl_vs_jepa.py` | `v06_C01*.json` – `v06_C04*.json` | `render_v06_control_vs_rl_vs_jepa.py` (`fig13`–`fig15`) |
| **Wave G** | Open-Source `LeWM`, `EB-JEPA`, `DINO-WM`, `Open-Jev`, 2-Box `Sokoban` & 3-Pair Few-Shot `ARC-AGI` | `run_waveG_ecosystem_hjepa_and_fewshot.py` | `v07_G01*.json` – `v07_G04*.json` | `render_v07_ecosystem_and_hjepa.py` (`fig16`–`fig18`) |
| **Wave H** | **3-Seed Placebo-Controlled Foundational Laws** (Placebo Predictors, Variance Hijacking, Causal Ladder, Representation Triad) | `run_waveH_foundational_laws.py`, `run_waveH_mechanistic_discoveries.py` | `v09_H01*.json` – `v09_H04*.json`, `v09_H03b_H04b*.json` | `render_v09_foundational_laws.py` (`fig19`–`fig20`) |

---

## 3. The 4-Lock Fixed-Setting Fair Comparison Protocol (Required for All PRs)

1. **Lock 1 — Data & Interaction Parity:** Never give JEPA extra transitions or privileged state. Offline comparisons lock the exact same transition buffer (`18k` or `20k` mixed steps); online RL baselines report exact live step budgets (`20k / 50k / 100k`).
2. **Lock 2 — Explicit Provenance Tag:** Label every row as `classical_privileged`, `classical_vision`, `rl_online_pixel`, `rl_offline_pixel`, `open_jepa_scratch` (`LeWM`/`EB-JEPA`), `open_jepa_frozen_backbone` (`DINO-WM`/`V-JEPA 2`), `vlm_zeroshot`/`vlm_lora`, or `nextgen_jepa`.
3. **Lock 3 — Speed + Safety + Collapse Accounting:** Report `SR (% ± 95% CI)`, `ms/step & Hz`, `train & eval destructive crashes/traps`, and `CollapseGuard` (`mean_std`, `min_std`, `eRank`, `fake_erank_trap`).
4. **Lock 4 — Negative Results Are First-Class Citizens:** If a popular architecture or regularizer fails under locked budgets (or adds `10×` latency for `+1%` SR), commit its raw `benchmarks/*.json` anyway — clean negative evidence directly shapes `What JEPA?`.

---

## 4. Three Copy-Paste Contribution Recipes

### Recipe A: Add a 40-Line `"JEPA-Breaker"` Diagnostic Probe (`CPU / Laptop`)
Add a pure-NumPy `64×64` closed-loop world in `latentlab/envs/` (see [Issue Template](../.github/ISSUE_TEMPLATE/new_diagnostic_probe.md)) and register it in `PROBE_REGISTRY` (`latentlab/models/unified_baselines.py`):

```python
import numpy as np
from latentlab.envs.pusht import ContinuousStepResult

class MyDiagnosticProbeEnv:
    action_dim = 2
    def __init__(self, seed: int = 0): self.reset(seed=seed)
    def reset(self, seed: int | None = None) -> np.ndarray: ...
    def state_vector(self) -> np.ndarray: ...          # Privileged baselines & optional Open-Jev probe only
    def render_rgb(self, size: int = 64) -> np.ndarray: ...
    def render_goal_rgb(self, size: int = 64) -> np.ndarray: ...
    def heuristic_expert_action(self) -> np.ndarray: ...
    def step(self, action: np.ndarray) -> ContinuousStepResult: ...
```

### Recipe B: Guard Any `NEXT-01`–`NEXT-05` Training Run Against Fake-`eRank` Collapse (`1 GPU`)

```python
from latent_journey import CollapseGuard

guard = CollapseGuard(min_mean_std=0.08, min_channel_std=0.02)
report = guard.inspect(model.encode(x_batch[:, 0]))
if not report.healthy:
    print(f"[CollapseGuard] fake_erank={report.fake_erank_trap} | mult={report.recommended_sigreg_mult}")
    sigreg_weight *= report.recommended_sigreg_mult
```

### Recipe C: Plug In Zero-Shot `Open-Jev / LeJudge` (`<0.3 ms`) Runtime Safety Constraints (`1 GPU`)

```python
from latent_journey import OpenJevConstraintJudge

judge = OpenJevConstraintJudge(latent_dim=256, desc_dim=6).to(device)
judge.fit_probe(z_pooled_train, state_descriptors_train, steps=500)

action = hjepa.plan_cem(
    z0, z_goal, horizon=6, num_samples=96, num_elites=16, num_iters=3,
    use_subgoal=True, jev_judge=judge,
    jev_rule={"type": "avoid_circle", "hx": 0.50, "hy": 0.42, "hr": 0.072, "margin": 0.065},
)
```

> **Git Hygiene:** Commit raw JSON outputs to `benchmarks/` (`v08_<track>_<name>.json`); never commit `.pt`/`.safetensors` weights, `data_cache/`, large videos, or personal paths.
