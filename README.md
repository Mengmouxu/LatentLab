<div align="center">

# Latent Journey

**Not a SOTA leaderboard: under locked data budgets and matched seeds across 14 control and reasoning tasks, we fairly benchmark action-conditioned JEPA against Classical Control, RL, and VLMs to map what works and what to build next.**

[![Tests](https://img.shields.io/badge/Tests-ruff_0_%7C_pytest_13%2F13-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v1.0.0-1A73E8.svg)](pyproject.toml)
[![Assets](https://img.shields.io/badge/Assets-1.2_MB-188038.svg)](assets/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**[中文版](README_ZH.md) · [3 Single-File Examples](examples/README.md) · [What's Done & Next TODOs (ROADMAP)](docs/ROADMAP.md) · [Results & Collapsible Tables (RESULTS)](docs/RESULTS.md) · [Web Viewer](demo/index.html)**

<br/>

<img src="assets/fig_1_when_to_use_jepa.png" alt="When Should You Use JEPA?" width="94%"/>

</div>

---

## 30-Second Quickstart

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

latent-journey --list --summary                         # List all 22 baselines, 14 tasks & plain-English takeaways
latent-journey --smoke-all                              # Smoke-test all 14 environments on CPU in <2s (zero downloads)
python examples/01_compare_when_to_use_jepa.py --quick  # 5s single-file demo: Classical Control vs. Grounded JEPA
pytest -v tests/                                        # Run CPU unit test suite (13/13 passing)
```

---

## Core Findings at a Glance

See **[`docs/RESULTS.md`](docs/RESULTS.md)** for the 3 single-question charts and collapsible `<details>` ablation tables:

| Regime / Question | Verified Finding (Locked Budgets & 3 Seeds) | Plain-English Takeaway |
| :--- | :--- | :--- |
| **Clean High-Speed Reflex** *(Clean Push-T, Breakout)* | **Classical Control (`70% @ <4 ms`) / PPO win** | Don't force a world model onto clean geometry — classical PD/MPPI and cheap-sim RL are faster and sharper. |
| **Clutter, Deadlocks & Few-Shot Rules** *(Clutter Push-T, 2-Box Sokoban, 3-Pair ARC)* | **Grounded JEPA wins (`68%` / `78%` / `95% @ 28ms`)** | Color CV drops to `2.5%` and online RL crashes thousands of times; JEPA filters clutter and searches `111×` faster than a 2B VLM. |
| **Why Do Minimal Open-Source JEPAs Score `0%`?** | **Policy Trust-Region + `0.13 ms` Shield (`0% → 95%+`)** | `~75%` of failures aren't encoder collapse — naive `||z - z_goal||` gets trapped on non-monotonic bottlenecks. |
| **Dual-Stream, UI Jump-Gate & `< 3 ms` Planning (`v1.0`)** | **8-Particle `8.9% → 44.4%` · Popup GUI `0% → 97.5%` · `2.90 ms`** | Dual-Stream lifts full-pile clear `5×`; discrete jump gating cuts UI jump error `-28%`; BF16 `CUDAGraph` runs at **`345 Hz` (`24×` faster)**. |
| **Open Community TODOs** | **2 Single-GPU + 2 Multi-GPU Tasks → [`docs/ROADMAP.md`](docs/ROADMAP.md)** | Stochastic occlusion + 3D rear spatial memory + topological detours, and natural-language safety rule compilation. |

---

## Repository Map

```text
LatentLab/
├── examples/               # [Start Here] 3 CleanRL-style ~100-line runnable scripts (compare / dual-stream / <3ms planner)
├── docs/
│   ├── ROADMAP.md          # [Maintenance Doc] [x] Built modules + [ ] Open community tasks & target files
│   ├── RESULTS.md          # [Results Summary] 3 single-question charts + short tables + 4 collapsible ablation tables
│   └── deep_dives/         # Full 72-JSON reproducibility ledger (EXPERIMENT_LEDGER.md)
├── latent_journey/         # Top-level Python API (`import latent_journey`) & `latent-journey` CLI
├── latentlab/              # Core library: envs/ (14 tasks), models/ (22 baselines, Dual-Stream, Jump-Gate & CUDAGraph)
├── scripts/                # figures/ (3-chart renderer) + repro/ (historical wave benchmark archive)
├── benchmarks/             # 72 immutable raw JSON logs backing every reported number
└── tests/test_latentlab.py # Fast CPU regression tests (13/13 passing)
```

Released under [Apache License 2.0](LICENSE).
