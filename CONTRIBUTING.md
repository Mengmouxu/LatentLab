# Contributing to LatentLab (`v0.7.0`)

Thanks for joining! **LatentLab** is a **reproducible, honest JEPA-for-Control science bench & millisecond latent search engine** probing action-conditioned JEPA across **14 closed-loop worlds** against Classical Control, Online/Offline RL, VLMs (`Qwen3.5-2B`), and open-source JEPA architectures (`LeWM`, `EB-JEPA`, `DINO-WM`, `Open-Jev / LeJudge`).

> **Start Here:** Read [`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md) for our **honest `4× H200` scaling boundary**, step-by-step extension recipes, and claimable **Community Scaling & Plugin Tracks (`SCALE-01`–`SCALE-06` & `PLUGIN-01`–`PLUGIN-04`)**, then check [`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md) to avoid duplicate GPU runs.

## Two Core Research Pillars + Community Scaling Tracks

1. **Track 1 — Positioning JEPA (*"What Can JEPA Do?"*):** Fair speed-accuracy-safety Pareto comparisons against Classical Control (`PD`, `MPPI`, `Kalman+MPC`, `A*`), Online/Offline RL (`PPO`, `DrQ-SAC`, `Dueling-DDQN`, `IQL`, `TD3+BC`), Flow-Diffusion, VQ-AR, VLMs (`Qwen3.5` Zero-Shot & LoRA-SFT), and open-source JEPA paradigms (`LeWM`, `EB-JEPA`, `DINO-WM`, `Open-Jev / LeJudge`).
2. **Track 2 — Diagnosing & Fixing JEPA's Limits (*"What Breaks JEPA & How to Fix It?"*):** Collapse phase maps & `CollapseGuard`, dense vs. sparse duality, behavioral data-mix laws, `HA-CALI + GRU-Unrolled CEM` for exogenous POMDP hazards, `Hierarchical Subgoal H-JEPA` for non-monotonic multi-stage locks/deadlocks, and `<0.3 ms` `Open-Jev` runtime constraint planes.
3. **Track 3 — Community Scaling & Ecosystem Plugins (`SCALE-01`–`SCALE-06`, `PLUGIN-01`–`PLUGIN-04`):** Because `LatentLab` core experiments run on a single `4× H200` node, foundation-scale encoder pretraining, closed-loop `LIBERO`/`ManiSkill3`/`Open-X` robot scaling, live `BrowserGym`/`OSWorld` VM clusters, `nuPlan`/`Waymax` multi-agent traffic, and `<3 ms` compiled CUDA-Graph/Triton spatial-CEM kernels are open for community co-development!

## Development Setup

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab
pip install -e ".[dev]"
ruff check latentlab/ tests/ scripts/
pytest -v tests/
```

## Pull Request Checklist

- **Scientific Honesty & Provenance:** State exact training provenance (*100% From-Scratch* vs. *Frozen Backbone (`DINOv2` / `V-JEPA 2`) + Scratch Predictor* vs. *Zero-Shot / LoRA-SFT VLM* vs. *Privileged / Vision Classical Control*), report both **latency (`ms/step` & `Hz`)** and **success/safety rates**, and never conflate offline held-out metrics with closed-loop rollouts.
- **Collapse Hygiene:** Never judge encoder health by Step-1 L1, `eRank`, or `isotropy` alone — always log `CollapseGuard` (`mean_std`, `min_std`, Fake-`eRank` check) alongside closed-loop task success.
- **Reproducibility:** No hardcoded personal filesystem paths; commit raw evaluation JSON under `benchmarks/` (never `.pt`/`.safetensors` weights or `data_cache/`).
- **Verification:** `ruff check latentlab/ tests/` and `pytest -v tests/` must pass on CPU.
