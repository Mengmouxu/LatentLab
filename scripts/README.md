# Latent Journey — Scripts Index

- **`run_latent_journey.py`** — **Primary Unified CLI**: lists all 20 merged baselines across 7 families, all 14 fixed-setting diagnostic probes, prints the `Why JEPA?` & `What JEPA?` empirical theses, and runs fast probe smoke checks (`--smoke-all`).
- **`run_waveH_foundational_laws.py` & `run_waveH_mechanistic_discoveries.py`** — **3-Seed Placebo-Controlled Foundational Laws (`v0.9`)**: Placebo-Predictor Guillotine (`H-01`), Nonlinear Variance Hijacking vs Mahalanobis (`H-02`), Pearl's Causal Ladder & Spatial Residual Trap (`H-03`/`H-03b`), and SpatialGrid vs Object-Slots vs 2nd-Moment Keypoints (`H-04`/`H-04b`).
- **`run_sweep.py`** — Config-driven hyperparameter sweep launcher (`configs/sweeps_lr_hparam.yaml`).
- **`run_waveG_ecosystem_hjepa_and_fewshot.py`** — Open-source JEPA ecosystem (`LeWM`, `EB-JEPA`, `DINO-WM`), `Open-Jev / LeJudge`, `HA-CALI + Belief-CEM`, 2-Box `Sokoban`, and 3-Pair Few-Shot `ARC-AGI`.
- **`run_waveF_control_vs_rl_vs_jepa.py`** — Classical Control (`PD`, `MPPI`, `KF+MPC`, `Grid A*`) vs. Online/Offline RL (`PPO`, `DrQ-SAC`, `DDQN`, `IQL`, `TD3+BC`) vs. JEPA.
- **`run_waveE_probes_and_datamix.py`** — Continuous real-scenario probes (`Push-T`, `Stateful GUI`, `Driving VoE`, `Two-Room`) & 3 Data-Mix laws.
- **`run_waveA_latent_geometry.py` .. `run_waveD_fairness.py`** — Collapse phase maps, Fake-`eRank`, `SIGReg` vs `VICReg`, `WTA K=3`, `GRU` 3D POMDP, `Pretrain -> SFT -> RL` reward hacking, and tuned `FlowDiff-WM` fairness checks.
- **`run_tiny_benchmarks.py` / `run_paradigm_showdown.py` / `run_vlm_jepa_hybrid.py` / `run_qwen35_*.py` / `train_ddp.py`** — Core discrete probes, `Qwen3.5-2B` Zero-Shot & LoRA-SFT, and `4x H200` 384px macro `V-JEPA 2` training.
- **`figures/`** — Publication vector PDF & web PNG figure renderers (`fig0` & `fig5`–`fig20`).
- **`patches/`** — Targeted mechanistic follow-up micro-verifications (`DM-01b`, `DM-02b`, `S-00b`, `S-03`).
