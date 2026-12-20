<div align="center">

# Latent Journey

**Not a SOTA leaderboard: under locked data budgets and matched seeds across 14 control and reasoning tasks, we fairly benchmark action-conditioned JEPA against Classical Control, RL, and VLMs to map what works and what to build next.**

[![Tests](https://img.shields.io/badge/Tests-ruff_0_%7C_pytest_12%2F12-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v0.9.0-1A73E8.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**[中文版](README_ZH.md) · [What's Done & Next TODOs (ROADMAP)](docs/ROADMAP.md) · [Results & Collapsible Ablations (RESULTS)](docs/RESULTS.md) · [Web Viewer](demo/index.html)**

<br/>

<img src="assets/fig_1_when_to_use_jepa.png" alt="When Should You Use JEPA?" width="94%"/>

</div>

---

## 30-Second Quickstart

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

latent-journey --list --summary   # List all 20 baselines, 14 tasks & plain-English takeaways
latent-journey --smoke-all        # Smoke-test all 14 environments on CPU in <2s (zero downloads)
pytest -v tests/                  # Run CPU unit test suite (12/12 passing)
```

---

## Core Findings at a Glance

See **[`docs/RESULTS.md`](docs/RESULTS.md)** for the 3 single-question charts and collapsible `<details>` ablations:

| Regime | Winner | Plain-English Takeaway |
| :--- | :--- | :--- |
| **Clean High-Speed Reflex** *(Clean Push-T, Breakout)* | **Classical Control (`<4 ms`) / PPO** | Don't force a world model onto clean geometry — classical PD/MPPI and cheap-sim RL are faster and sharper. |
| **Camouflaged Clutter & Zero Crashes** *(Clutter Push-T)* | **Action-Grounded JEPA (`68%` vs `2.5%`)** | Online RL crashes thousands of times in training and color CV shatters under clutter; 18k offline JEPA stays safe. |
| **Deadlocks & Few-Shot Rules** *(2-Box Sokoban, 3-Pair ARC)* | **JEPA Parallel Search (`78%` / `95% @ 28ms`)** | `B=128` latent rollouts take `3.3 ms`, solving puzzles where pixel RL gets `0%` (`111×` faster than a 2B VLM). |
| **Why Do Minimal Open-Source JEPAs Score `0%`?** | **Add Policy Trust-Region + Safety Shield** | `~75%` of failures aren't encoder collapse — naive `||z - z_goal||` gets stuck; trust-anchoring lifts the same model `0% → 95%+`. |
| **Unsolved Hard Gaps (Our Next TODOs)** | *Open → see [`docs/ROADMAP.md`](docs/ROADMAP.md)* | ① 8-particle full clear is only `9%`; ② spatial pooling blurs object rotation; ③ Python CEM takes `40–60 ms`. |

---

## Repository Map

```text
LatentLab/
├── docs/
│   ├── ROADMAP.md          # [Maintenance Doc] [x] What is already built + [ ] Concrete next tasks & target files
│   ├── RESULTS.md          # [Visual Summary] 3 single-question charts + short tables + collapsible ablations
│   └── deep_dives/         # Full 69-JSON experiment ledger & wave-by-wave archival reports
├── latent_journey/         # Clean Python API (`import latent_journey`) & `latent-journey` CLI
├── latentlab/              # Core library: envs/ (14 tasks), models/ (JEPA, classical, RL, open baselines)
├── scripts/                # Reproducible benchmark runners & scripts/figures/ chart scripts
├── benchmarks/             # 69 immutable raw JSON logs backing every number
└── tests/test_latentlab.py # Fast CPU regression tests
```

Released under [Apache License 2.0](LICENSE).
