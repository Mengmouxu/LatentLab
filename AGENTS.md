# AGENTS.md — Coding Agent Onboarding for Latent Journey (`v0.8.0`)

> Read this file first, then read:
> 1. [`docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md`](docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md) (14-probe panoramic synthesis + open-source `LeWM`, `EB-JEPA`, `DINO-WM`, `Open-Jev / LeJudge`, `H-JEPA`, RL & Classical Control)
> 2. [`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md) (`4× H200` scaling boundary, `NEXT-01`–`NEXT-05` single-GPU algorithmic TODOs, `SCALE-01`–`SCALE-06` & `PLUGIN-01`–`PLUGIN-04` community tracks, and the 4-Lock Fair Comparison Protocol)
> 3. [`docs/CONTROL_VS_RL_VS_JEPA.md`](docs/CONTROL_VS_RL_VS_JEPA.md) (speed & accuracy showdown) and [`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md) (live Experiment State Ledger).

## 1. Repository Identity (Locked)
- **Project Name:** **Latent Journey** (`v0.8.0`, Apache-2.0; Python packages `latent_journey` and backward-compatible `latentlab`).
- **Full Title:** *Latent Journey: Charting How Future Action-Conditioned JEPA Should Be Built — Through Fixed-Budget, Fair Multi-Paradigm Probes Across 14 Meaningful Control and Reasoning Tasks*.
- **Single Primary Mission (Not SOTA-Chasing):** *Evaluate action-conditioned JEPA under locked data, compute, seed, and latency settings across 14 meaningful diagnostic worlds against Classical Control, RL, Diffusion/AR, VLMs, and open-source JEPA/Open-Jev variants — treating clean failure modes as first-class signals for how next-gen JEPA must be built.*

## 2. Hard Invariants (Never Break or Misstate)
1. **Scientific Honesty, Provenance & Scaling Boundary:**
   - Clearly label training provenance: **100% from-scratch** (`MicroJEPA`, `ContinuousControlJEPA`, `MinimalOpenJEPA` [`LeWM` / `EB-JEPA`], `HazardAwareHJEPA`, `FlowDiff-WM`, `VQ-AR`, `PPO`, `DrQ-SAC`, `IQL`), **frozen pretrained vision backbone + scratch predictor** (`DINOWMWorldModel` [`facebook/dinov2-small`], Macro `321.1M` [`facebook/vjepa2-vitg-fpc64-384`]), **VLM** (`Qwen3.5-2B` zero-shot & `S-06` LoRA-SFT), and **Classical Control** (privileged state vs zero-training RGB CV).
   - Distinguish the two ARC protocols clearly: **`Goal-Conditioned ARC-Ops`** (`v0.2`–`v0.4`, given `(x_0, x_goal)`) vs **`3-Pair Few-Shot ARC Rule Induction`** (`v0.7` `G-04`, given 3 `(input_k, output_k)` demo pairs + unseen `test_input`, zero access to `test_output`, over the 12-operator DSL).
   - Always label `LIBERO` / `ViZDoom` / `Mind2Web+AC` numbers as **offline held-out metrics**, and explicitly state the **`4× H200` scaling boundary** (why multi-node pretraining, `Open-X`/`ManiSkill3`, live `OSWorld`/`BrowserGym` VMs, `Waymax`, and `<3 ms` compiled spatial-CEM kernels are open `SCALE-01`–`SCALE-06` community tracks).
2. **Never evaluate JEPA health by Step-1 L1, `eRank`, OR `isotropy` alone:**
   - Dead encoders (`mean_std = 0.0002`) can fake `eRank = 57–69` and `isotropy = 0.92–0.97`. Use `CollapseGuard` (`latentlab/models/jepa_ecosystem.py`) and closed-loop control SR.
3. **Never commit secrets, `.pt`/`.safetensors` checkpoints, `data_cache/`, large videos, or hardcoded personal paths** (`/pfs/`, `/root/.cache/`, `/home/`).
4. **Never overwrite historical `benchmarks/*.json` files** — write new runs to new versioned JSON files.
5. **Verified `v0.7` Algorithmic Defaults:**
   - Optimizer & anti-collapse: AdamW `lr=8e-4, wu=0.10, wd=5e-2, β=(0.9,0.95)`, `SIGReg(0.10) + EMA(0.992)` + `CollapseGuard`.
   - Distractor + POMDP hazard control: **`HA-CALI` (joint `IDM + Hazard V/R` subspace) + `GRU-Unrolled CEM`** (never IDM-only `CALI` when exogenous uncontrollable traffic/hazards determine survival!).
   - Multi-stage non-monotonic bottlenecks: **`Hierarchical Subgoal H-JEPA`** (`predict_subgoal(z_t, z_goal) -> z_{t+K}`).
   - Runtime zero-shot safety constraints: **`Open-Jev / LeJudge`** (`OpenJevConstraintJudge`, `<0.3 ms` per `576` imagined states).

## 3. Verified Local Checks & Commands
```bash
# Mandatory before every commit (CPU-fast, <6s)
ruff check latentlab/ tests/ scripts/
pytest -v tests/

# Inspect configured LR & hyperparameter sweeps (CPU-safe)
python scripts/run_sweep.py --sweep ALL --dry-run

# Run Wave G (v0.7) open-source JEPA ecosystem, H-JEPA, Open-Jev & 3-pair few-shot ARC benchmarks
python scripts/run_waveG_ecosystem_hjepa_and_fewshot.py --mode g01_downstream_open_jepa --gpu 0 --out benchmarks/v07_G01_granular_and_latch_open_jepa_showdown.json
python scripts/run_waveG_ecosystem_hjepa_and_fewshot.py --mode g02_open_jev_and_scroll_gui --gpu 1 --out benchmarks/v07_G02_open_jev_constraints_and_scroll_gui.json
python scripts/run_waveG_ecosystem_hjepa_and_fewshot.py --mode g03_hacali_driving_and_2box_sokoban --gpu 2 --out benchmarks/v07_G03_hacali_paradox_fix_and_2box_sokoban.json
python scripts/run_waveG_ecosystem_hjepa_and_fewshot.py --mode g04_fewshot_arc_induction --gpu 3 --out benchmarks/v07_G04_fewshot_3pair_arc_induction.json
```

## 4. Multi-Agent Workflow Contract
1. Check `docs/COLLABORATOR_SYNC.md` §2 (**Experiment State Ledger**) and `docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md` §2 (`SCALE-01`–`SCALE-06`, `PLUGIN-01`–`PLUGIN-04`), and claim **one** `QUEUED` track before launching GPU jobs.
2. Save raw JSON results to `benchmarks/`, update `docs/COLLABORATOR_SYNC.md`, and run `ruff` + `pytest` before committing.
