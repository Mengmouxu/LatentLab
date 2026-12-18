# LatentLab — Collaborator & Code-Agent Sync Ledger (`v0.3.0`)

> **Last Synced:** `2026-12-19` · **Repo Identity (Locked):** `LatentLab` — *Reproducible, honest JEPA-for-Control science bench & millisecond latent search engine*  
> **Code Agents Start Here:** Also read [`AGENTS.md`](../AGENTS.md) and [`docs/JEPA_LINEAGE_AND_PARADIGM.md`](JEPA_LINEAGE_AND_PARADIGM.md) (`2023–2026` JEPA lineage + `Pretrain → SFT → RL` analysis) before launching experiments.  
> **Interactive Human Board (localStorage preview):** [`demo/collaborator_board.html`](../demo/collaborator_board.html) · **Real-Time Team Source of Truth:** GitHub Issues / PRs + this file.  
> **Hardware Snapshot (`2026-12-19`):** `4× NVIDIA H200 (143 GB each)` — **currently ALL 4 GPUs idle (`0%` util; GPU 3 uses ~7.4 GB)**.  
> **Checks:** `ruff check latentlab/ tests/` (**0 errors**) · `pytest -v tests/` (**7/7 passing**) · CI template in [`docs/ci-template.yml`](ci-template.yml).

---

## 0. Scope & Research Pillars (清晰边界，防跑偏)

| Pillar | Answers | What Lives Here |
| :--- | :--- | :--- |
| **`P1_WHY` · 方向一：探索 JEPA 的定位** | **Why JEPA?** | Parallel latent search moat, fair Pareto vs. `FlowDiff` / `VQ-AR` / `Qwen3.5` (Zero-Shot & LoRA-SFT), System 2 × System 1.5 hybrid, 3-seed stats. |
| **`P2_HOW` · 方向二：分析 JEPA 现有的问题** | **How to build next-gen JEPA?** | **LR/optimizer tuning (`S-00`/`S-00b`)**, anti-collapse phase map (`S-02`), dense vs. sparse duality (`S-01`), stochastic rollouts (`S-03`), long-horizon deadlocks (`S-04`), 3D POMDP memory (`S-05`), `CollapseGuard`. |
| **`OUT_OF_SCOPE` · 下游社区插件 Track** | *Community PRs later* | Live OS desktop CUA screen capture/injection (`latentlab/runtime/skydive.py`), real JVM `MineRL / VPT` training (`latentlab/adapters/minecraft.py`), full `OSWorld` harness. **Do not divert core GPU sprint here.** |

**Strict Training Provenance (`0% Full SFT`):**
- `MicroJEPA` / `JEPA-V` / `FlowDiff-WM` / `VQ-AR`: **100% From Scratch** (random init; ARC-Ops uses pure self-sup dynamics + search, no policy head; games use offline BC/MC-return heads).
- Macro `321.1M`: **Frozen `facebook/vjepa2-vitg-fpc64-384`** (`0` params tuned) + **From-Scratch Predictor** on 5,883 real clips.
- `Qwen3.5-0.8B / 2B`: **Pretrained Zero-Shot** (`S-06` LoRA-SFT is `QUEUED`).
- **Naming Redlines:** Always write **`Goal-Conditioned ARC-Ops`** (NOT official ARC Prize few-shot induction), and mark `LIBERO`/`ViZDoom`/`Mind2Web+AC` as **offline held-out metrics** (NOT closed-loop sim SR).

---

## 1. Agent-Ready Master Experiment Status Ledger（一眼看清：干了什么 / 正在干什么 / 还可以干什么）

Status definitions: **`DONE`** (verified raw JSON in `benchmarks/` — do not overwrite) · **`IN_PROGRESS`** (claimed; avoid collision) · **`QUEUED`** (ready for any code agent/human to claim now) · **`BLOCKED`** (explicit prerequisite listed) · **`OUT_OF_SCOPE`** (community plugin track).

### 1.1 `DONE` — Completed & Verified Experiments（已完成，原始 JSON 不可覆盖）

| ID | Pillar | Experiment / Baseline | Provenance & Mode | Key Verified Result | Artifact (`benchmarks/`) | Repro Script |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **`E-01`** | `P1_WHY` | Real 384px Tri-Domain (`321.1M` Causal Predictor) | Frozen V-JEPA 2 + Scratch · **Offline** | Robo `+13.5%` 3-step / `+17.1%` MPPI · Doom `+24.1%` / `50.4%` IDM · CUA **`80.3%` IDM / `78.0%` Pol @ `0.48 ms`** | [`results_4xh200.json`](../benchmarks/results_4xh200.json) | `scripts/train_ddp.py`, `benchmarks/eval_tri_domain.py` |
| **`E-02`** | `P1_WHY` | `MicroJEPA` 64px Closed-Loop Suite (3 worlds) | From Scratch · **Closed-Loop** | `2048` avg `3,672` (peak `10,172`) · `ARC-Ops` **`96.2% @ 30.7 ms`** · `Sokoban` `48.3%` | [`results_tiny_2048.json`](../benchmarks/results_tiny_2048.json), [`results_tiny_arc_agi.json`](../benchmarks/results_tiny_arc_agi.json), [`results_tiny_sokoban.json`](../benchmarks/results_tiny_sokoban.json) | `scripts/run_tiny_benchmarks.py --task {2048,arc,sokoban}` |
| **`E-03`** | `P1_WHY` | Controlled `FlowDiff-WM` (16.7M) & `VQ-AR` (15.3M) Showdown | From Scratch · **Closed-Loop** | ARC-Ops: Diff `91.2% @ 336ms` (`11×`慢), AR `67.5% @ 996ms` (`34×`慢) · 2048: **Diff `d=2` `5,178`** → `d=3` `4,436` · Sokoban: Diff `37.5%`, AR `0%` | [`showdown_flow_diffusion.json`](../benchmarks/showdown_flow_diffusion.json), [`showdown_ar_token.json`](../benchmarks/showdown_ar_token.json), [`showdown_2048_all.json`](../benchmarks/showdown_2048_all.json), [`showdown_sokoban_all.json`](../benchmarks/showdown_sokoban_all.json) | `scripts/run_paradigm_showdown.py`, `scripts/run_multitask_baselines.py` |
| **`E-04`** | `P1_WHY` | `Qwen3.5-0.8B/2B` Zero-Shot & `Qwen3.5 × JEPA` Hybrid | Pretrained **Zero-Shot** | ARC-Ops `2.5%` vis / `32.5%` +Eng → **`92.5%` Hybrid** · 2048 `1,090` · Sokoban `0%` · Mind2Web **`85.0%` @ `205ms`** | [`showdown_qwen35_2b_hybrid.json`](../benchmarks/showdown_qwen35_2b_hybrid.json), [`showdown_qwen35_multidomain.json`](../benchmarks/showdown_qwen35_multidomain.json) | `scripts/run_vlm_jepa_hybrid.py`, `scripts/run_qwen35_multidomain.py` |
| **`E-05`** | `P1_WHY` | Batch/Resolution Speed Wall & Beam Scaling | Inference Sweep | `64px B=128`: **`3.25 ms`** · `384px B=128`: **`40.4 ms`** vs Diff `154–964 ms` · ARC beam `1→24`: `45.0%→96.2%` (`~29 ms` flat) | [`showdown_batch_scaling.json`](../benchmarks/showdown_batch_scaling.json), [`showdown_scaling_and_384px.json`](../benchmarks/showdown_scaling_and_384px.json), [`showdown_jepa_scaling.json`](../benchmarks/showdown_jepa_scaling.json) | `scripts/bench_batch_scaling.py`, `scripts/run_scaling_law_and_384px.py` |
| **`E-06`** | `P2_HOW` | 6-Variant Leave-One-Out Anti-Collapse Ablation | From Scratch · 1-seed (`40/grp`) | Full `90.0%` (`eRank=14.5`, `GT-IDM=90.0%`) · `-VICReg`: `70.0%` (`-20`) · `-EMA`: `eRank 4.1` · `-Decoupled IDM`: `GT-IDM 37.5%` (`-52.5`) · L1 drops `2–3×` on collapse! | [`ablations_group_A.json`](../benchmarks/ablations_group_A.json), [`ablations_group_B.json`](../benchmarks/ablations_group_B.json) | `scripts/run_bestpaper_ablations.py --group {A,B}` |
| **`E-07`** | `P2_HOW` | Multi-Horizon (`H=1..5`), Failure Taxonomy & BG Noise (`σ=0..0.6`) | From Scratch · **Closed-Loop** | `H=4`: JEPA `87.5%` > Diff `75%` > AR `55%` · **`80%` (`20/25`) fails = beam pruning** · Noise: AR dies (`1.7%`), Diff ties JEPA (`81.7–83.3%`, `11×`慢) | [`stress_horizon_and_taxonomy.json`](../benchmarks/stress_horizon_and_taxonomy.json), [`stress_visual_entropy.json`](../benchmarks/stress_visual_entropy.json) | `scripts/run_entropy_and_horizon.py --mode {horizon,entropy}` |
| **`E-08`** | `P2_HOW` | `v0.3` `LatentAStar-LTT` & `JEPA-V` Duality (`MiniCraft3D` / `Snake` / `Breakout`) | From Scratch · **Closed-Loop** | `LTT-A*`: ARC-Ops **`H=5: 62.5% → 75.0%` (`+12.5`)** · `JEPA-V`: Breakout **`23×`** (`0.59→13.69`), Snake **`5.6×`** (`6.52→36.26`), MiniCraft3D **`2.61`** (`nomap 2.55`), **2048 drops `3,772→1,846`** | [`v03_search_innovations.json`](../benchmarks/v03_search_innovations.json), [`v03_game_breakout.json`](../benchmarks/v03_game_breakout.json), [`v03_game_snake.json`](../benchmarks/v03_game_snake.json), [`v03_game_minicraft.json`](../benchmarks/v03_game_minicraft.json), [`v03_jepa_v_2048.json`](../benchmarks/v03_jepa_v_2048.json) | `scripts/run_v03_innovations.py --mode {innovations,minicraft,snake,breakout}` |
| **`T-03`** | `P1_WHY` | **3-Seed Leave-One-Out Anti-Collapse Ablations (`seeds 42/123/2026`)** | From Scratch · **3-Seed** | `full`: **`89.2±0.7%`** Beam-24, `90.8±0.7%` GT-IDM, `eRank=16.0±2.1` · `-VICReg`: **`70.9±2.6%` (`-18.3`)**, `L1₁=0.0763` · `-Decoupled IDM`: **`GT-IDM 32.9±4.0%` (`-57.9`)** · `-EMA`: **`eRank 4.2±0.2` (`-3.8×`)**, `Pol1` *jumps* `39.6→53.3%` while `Beam-24` drops `82.9±2.6%` (`drift=1.65`) · `-CF`: `90.4±0.7%` on det. ARC-Ops | [`stats_3seed_ablations.json`](../benchmarks/stats_3seed_ablations.json) | `scripts/run_bestpaper_ablations.py --group AB --seed {123,2026}` |
| **`S-00`** | `P2_HOW` | **18-Trial MicroJEPA LR / Warmup / WD / BS / Clip / EMA Screen (`ARC-Ops`, `2,400` steps)** | From Scratch · **Closed-Loop** | **Best `lr8e4_wu10`**: **`96.2%` Beam-24, `93.8%` GT-IDM, `eRank=40.9`** (`minStd=0.1743`, `drift=1.36`) · Adding `10%` warmup at `8e-4` adds **`+5.0 pts` (`91.2→96.2%`) & `+10.6 eRank`** · `lr=1e-4` underfits (`71.2%`) · `lr=1.2e-3` stays stable (`95.0%`, `eRank=45.6`) · `bs=64` peaks `Pol1=51.2%`, `wd=5e-2` hits `50.0%` | [`sweep_S00_micro_lr_optim.json`](../benchmarks/sweep_S00_micro_lr_optim.json) | `scripts/run_sweep.py --sweep S-00_micro_lr_optim --run-s00 --screen` |

### 1.2 `IN_PROGRESS` — Active Work（正在干什么 — 防撞车锁）

| ID | Scope | Owner / Agent | Started | Status Note |
| :---: | :--- | :---: | :---: | :--- |
| *— none currently running —* | **All 4× H200 GPUs are free.** Wave 1 (`S-00` screen18 + `T-03` 3-seed) finished cleanly. Next high-ROI targets: **`S-06`** (LoRA-SFT `Qwen3.5-2B`), **`S-00b`** (Macro 321M LR sweep), or **`S-00 Stage-2`** (`lr=8e-4, wu=0.10` transfer check on `2048` & `Breakout`). | — | — | Wave 1 merged into `benchmarks/` |

### 1.3 `QUEUED` — Next Experiments & Parameter Sweeps（还可以干什么 — Code Agent 直接认领）

> **Why `S-00` / `S-00b` (LR & Optimizer Tuning) MUST run early:** Inspection showed EVERY micro script currently hardcodes **`lr=4e-4, wd=1e-2, warmup=0, clip=1.0, ema=0.992, batch=128`** with **zero LR warmup and zero sweep**, and Macro 321M (`configs/h200_4gpu.yaml`) uses a single untested point **`lr=1.8e-4, wd=0.05, warmup=100, clip=0.8`**. Until we tune LR/warmup/WD/EMA, part of JEPA's gap (e.g., `2048` vs `FlowDiff d=2`) may simply be under-tuned optimization!

| ID | Status | Prio | Pillar | Experiment / Search Grid | Exact Entry / File Scope | Output JSON | GPU Budget | Acceptance Gate / Metric |
| :---: | :---: | :---: | :---: | :--- | :--- | :--- | :---: | :--- |
| **`S-00-s2`** | `QUEUED` | **`P0`** | `P2_HOW` | **验证 `S-00` 最优优化配方 (`lr=8e-4, wu=0.10, betas=(0.9,0.95)`) 在 `2048` & `Breakout` 的迁移收益**<br>对比旧默认 `lr=4e-4, wu=0` vs 新冠军 `lr=8e-4, wu=0.10` + `wd=5e-2` / `bs=64` | `scripts/run_sweep.py` / `scripts/run_tiny_benchmarks.py` | `benchmarks/sweep_S00_stage2_transfer.json` | `2× H200` ~25m | Confirm whether tuned LR lifts `2048 d=3` above `3,772` & `Breakout` above `13.69`! |
| **`S-00b`** | `QUEUED` | **`P0`** | `P2_HOW` | **Macro 321M LR / Warmup / WD / Grad-Clip 调优**<br>`lr ∈ {9e-5, 1.8e-4, 3.6e-4}`, `wd ∈ {0.01, 0.05, 0.10}`, `warmup ∈ {50, 100, 200}`, `clip ∈ {0.5, 0.8, 1.2}` (9–12 screen points) | `configs/h200_4gpu.yaml` + `scripts/train_ddp.py` + `benchmarks/eval_tri_domain.py` | `benchmarks/sweep_S00b_macro_lr_optim.json` | `4× H200` ~2h | Zero `NaN`; beat baseline 3-step gain (`+13.5%` Robo / `+24.1%` Doom / `80.3%` CUA IDM). |
| **`S-06`** | `QUEUED` | **`P0`** | `P1_WHY` | **`Qwen3.5-2B` LoRA-SFT × Hybrid 路由前沿**<br>`lora_r ∈ {0, 8, 16, 32}`, `lora_lr ∈ {5e-5, 1e-4, 2e-4}`, `top_k ∈ {1, 3, 5, 10}`, `τ_verify ∈ {0.05..0.30}` | New script `scripts/run_qwen35_lora_sft.py` (keep `run_qwen35_multidomain.py` untouched) | `benchmarks/sweep_S06_qwen35_lora_pareto.json` | `4× H200` ~8h | Fair 4-domain `SFT VLM` vs `JEPA` vs `Hybrid` accuracy-latency Pareto curves (closes **`D-01`**). |
| **`T-03`** | `DONE` | **`P0`** | `P1_WHY` | **3-Seed 统计稳健性补跑（已闭环 `D-08`）** | `scripts/run_bestpaper_ablations.py --group AB` | [`stats_3seed_ablations.json`](../benchmarks/stats_3seed_ablations.json) | Done (`4×` ~16m) | `full`: `89.2±0.7%`; `-VICReg`: `70.9±2.6%`; `-IDM`: `32.9±4.0%`; `-EMA`: `eRank 4.2±0.2` (1-step `53.3%`, Beam-24 `82.9%`) |
| **`T-02`** | `QUEUED` | **`P0`** | `P1_WHY` | **Few-Shot 3-Pair ARC Hybrid**<br>`Qwen3.5` proposes candidate rule ops from 3 demo pairs; `MicroJEPA` verifies latent consistency | New script `scripts/run_arc_fewshot_hybrid.py` + `latentlab/envs/arc_agi.py` | `benchmarks/v04_arc_fewshot_hybrid.json` | `1× H200` ~4h | Upgrades `Goal-Conditioned ARC-Ops` toward true ARC few-shot induction (closes **`D-02`**). |
| **`S-01`** | `BLOCKED` | **`P1`** | `P2_HOW` | **`α_task` × 空间分辨率 (`8×8 → 16×16`) 打破二象性**<br>`α_task ∈ {0.0, 0.05, 0.1, 0.25, 0.5, 1.0}`, `spatial_side ∈ {8, 12, 16}`, `latent_dim ∈ {256, 512, 768}` | **Prereq:** Generalize hardcoded `64` tokens in `ConvSpatialEncoder` (`latentlab/models/micro_jepa.py:53`) first! | `benchmarks/sweep_S01_task_grad_and_grid.json` | `2× H200` ~6h | Single setting hits `2048 d=3 ≥ 4,800` **AND** `Breakout ≥ 13.5` (closes **`D-03`**, **`D-11`**). |
| **`S-02`** | `QUEUED` | **`P1`** | `P2_HOW` | **反坍塌正则相变边界热力图**<br>`λ_vicreg ∈ {0.1, 0.5, 1.0, 2.5, 5.0}` × `λ_cf ∈ {0, 0.2, 0.5, 1.5}` × `ema_decay ∈ {0.95, 0.99, 0.996, 0.999}` | `scripts/run_bestpaper_ablations.py` or extend `scripts/run_sweep.py` | `benchmarks/sweep_S02_anticollapse_phase_map.json` | `4× H200` ~4h | Cross-domain safe region map (`eRank`, `min_std`, `GT-IDM`) feeding `CollapseGuard` (closes **`D-09`**, **`D-12`**). |
| **`S-03`** | `QUEUED` | **`P1`** | `P2_HOW` | **随机潜空间动力学 (`z_eps` / Ensemble) 修 `2048 d=4`**<br>`K_samples ∈ {1, 2, 4, 8}`, `stoch_dim ∈ {0, 16, 32, 64}`, `beta_kl ∈ {1e-3, 1e-2, 5e-2}` | `latentlab/models/micro_jepa.py` (opt-in flag) + new `scripts/run_stochastic_jepa.py` | `benchmarks/sweep_S03_stochastic_2048.json` | `1× H200` ~5h | `2048 d=4 > d=3` (`≥ 4,500–5,000+`) at `< 35 ms` (closes **`D-04`**). |
| **`S-04`** | `QUEUED` | **`P1`** | `P2_HOW` | **`H-JEPA` + Latent MCTS (PUCT) 长程搜索扫描**<br>`dedup_cos ∈ {0.980..0.999}`, `beam ∈ {24,48,96}`, `c_puct ∈ {0.5,1,2}`, `n_sim ∈ {64,128,256}` | `latentlab/models/micro_jepa.py` + `scripts/run_v04_mcts.py` | `benchmarks/sweep_S04_mcts_hjepa.json` | `2× H200` ~4h | `ARC-Ops H=5 ≥ 85%` and `Sokoban ≥ 70%` (closes **`D-06`**). |
| **`S-05`** | `QUEUED` | **`P1`** | `P2_HOW` | **3D POMDP 时序记忆长度与结构扫描**<br>`n_frames ∈ {1, 2, 4, 8}` × `{FrameStack, CausalAttn, GRU}` | `latentlab/models/micro_jepa.py` + `scripts/run_v03_innovations.py` | `benchmarks/sweep_S05_pomdp_temporal.json` | `1× H200` ~4h | `MiniCraft3D nomap` `2.55 → 6.0+` @ `> 50 FPS` (closes **`D-05`**). |
| **`S-07`** | `QUEUED` | **`P0`** | `P2_HOW` | **`Pretrain → Action-SFT → Online RL` 三阶段迁移消融**<br>Compare (A) Scratch BC/Dyn · (B) Passive Pretrain → Action-SFT · (C) + On-Policy DAgger / `TD-MPC2`-style Value-RL · (D) + Test-Time `LTT-A*` / MCTS; track model reward-hacking rate vs. imagination `H` | New script `scripts/run_jepa_stage_pipeline.py` (uses `micro_jepa.py` + `envs/{game2048,sokoban,breakout}.py`) | `benchmarks/sweep_S07_pretrain_sft_rl.json` | `2× H200` ~6h | Quantifies gain of each LLM-analogous stage + real-env ratio needed to prevent world-model reward hacking. |
| **`S-08`** | `QUEUED` | **`P1`** | `P1_WHY` / `P2_HOW` | **2026 前沿对比：`LeWM` (2-term `SIGReg`, no EMA) & `V-JEPA 2.1` 替换**<br>(1) Micro 64px: `pred + λ·SIGReg` vs. `v0.2/v0.3 (VICReg+EMA+CF)` on `ARC-Ops`/`2048`/`Breakout`/static noise<br>(2) Macro 384px: frozen `V-JEPA 2` → `V-JEPA 2.1` (if public weights available) | `scripts/run_sweep.py` + `latentlab/encoders/vjepa2.py` | `benchmarks/sweep_S08_lewm_vjepa21.json` | `4× H200` ~6h | Tests whether 2026 breakthroughs fix dense/sparse duality, static collapse, and short-horizon wall. |
| **`T-12`** | `BLOCKED` | **`P2`** | `P2_HOW` | **`CollapseGuard` 自动熔断与自适应正则回调** | **Prereq:** Use safe thresholds from **`S-02`**. Scope: `latentlab/models/micro_jepa.py`, `scripts/train_ddp.py` | Unit test in `tests/` + log | `1× GPU` ~1d | Auto-detects `eRank`/`min_std`/`GT-IDM` drop in synthetic collapse test. |
| **`T-04`** | `QUEUED` | **`P2`** | `P1_WHY` | **自然语言 → `V-JEPA 2 z_goal` 轻量投影层** (`SigLIP`/`Qwen`) | New module `latentlab/adapters/goal_encoder.py` | `benchmarks/v04_lang_zgoal_cua.json` | `2× H200` ~2d | Language-driven 384px Mind2Web MPPI (closes **`D-10`**). |
| **`I-01`** | `QUEUED` | **`P1`** | Infra | **HuggingFace Hub 权重发布 + 单命令复现脚本** | Upload `outputs/tiny_benchmarks/*.pt`, `outputs/v03_games/*.pt`, `best.pt`; add `scripts/download_checkpoints.py` | HF Repo URL in `README.md` | CPU / Network | Fresh clone downloads weights & evaluates in `< 5 min`. |
| **`I-02`** | `QUEUED` | **`P2`** | Infra | **扩展 CPU 单测覆盖率 + 归档冗余渲染脚本** | Add tests for `baselines.py`, `dataset.py`, anti-collapse losses, `run_sweep.py`; move legacy `build_*/render_*` to `scripts/legacy/` | `tests/test_*.py` | CPU | `pytest` covers losses/metrics/dataset, `ruff` stays `0`. |

### 1.4 `OUT_OF_SCOPE` — Downstream Community Plugin Tracks（不占核心算力）

| ID | Track | Current State | Wait Condition |
| :---: | :--- | :--- | :--- |
| **`C-01`** | **Live Desktop CUA OS Drivers** (`ScreenCaptureKit`/`PipeWire`/`DXGI`) | Protocol + human-yield dry-run ready (`latentlab/runtime/skydive.py`) | Community PR / after `S-00`, `S-06`, `I-01` land |
| **`C-02`** | **Real `MineRL / VPT` & `LIBERO` / `OSWorld` Closed-Loop Sim** | Codec/bridge ready (`latentlab/adapters/minecraft.py`) | Community PR / dedicated real-loop milestone (`v0.5`) |

---

## 2. 推荐的下一步实验排期（按 4× H200 利用率最大化排兵）

既然现在 **4 张 H200 全空**，建议按这 3 波直接并行推：

1. **Wave 1（半天内，最先跑，止血 + 找真最优 LR）：**
   - **GPU 0–1：** **`S-00` Stage-1** — 用 `scripts/run_sweep.py --sweep S-00_micro_lr_optim --run-s00` 先把 `lr × warmup × wd` 扫清（可按 trial 切分并行），确认到底 `lr=4e-4, warmup=0` 是不是欠调优。
   - **GPU 2–3：** **`T-03` 3-Seed 补跑** — 顺手把 6-Variant 消融和 `LTT-A*` 的 3-seed `mean ± std` + paired p-value 补齐，直接加固顶会可信度。
   - **CPU（同步做）：** **`I-01`**（上传 `.pt` 到 HuggingFace Hub）+ GitHub 网页把 `docs/ci-template.yml` 挪到 `.github/workflows/ci.yml`。
2. **Wave 2（1–2 天，打穿两大核心科学问题）：**
   - **GPU 0–3（并行或 4 卡 DDP）：** **`S-06`（`Qwen3.5-2B` LoRA-SFT 公平 Pareto）** — 彻底堵死 `P1_WHY` 最大审稿质疑；用完再跑 **`S-00b`（Macro 321M LR/WD/Warmup）** 与 **`S-08`（`LeWM` 2-term `SIGReg` / `V-JEPA 2.1` 对比）**。
   - **先改 15 行代码解锁 `S-01`：** 泛化 `ConvSpatialEncoder` 支持 `spatial_side ∈ {8, 12, 16}`，然后与 **`S-02`（反坍塌相图）** 并行起飞。
3. **Wave 3（2–3 天，架构升级 + `Pretrain → SFT → RL` 验证）：**
   - **`S-07`**（`Pretrain → Action-SFT → Online RL` 四阶消融 + reward hacking 曲线）+ **`S-03`**（Stochastic `z_eps` 修 `2048 d=4`）+ **`S-05`**（`4-frame` 时序记忆破 `MiniCraft3D` POMDP）+ **`S-04`**（`H-JEPA + MCTS` 破 `Sokoban 45%` 天花板）+ **`T-02`**（ARC Few-Shot 3-Pair Hybrid）。

---

## 3. 已知缺陷登记簿（`D-01` ~ `D-12` → 全部已映射到对应实验 ID）

| ID | Pillar | Sev | Defect Summary | Mapped Experiment | Status |
| :---: | :---: | :---: | :--- | :---: | :---: |
| **`D-01`** | `P1_WHY` | `P0` | 缺少 LoRA-SFT `Qwen3.5-2B` 公平基线（目前纯 Zero-Shot） | `S-06` | `Open` |
| **`D-02`** | `P1_WHY` | `P0` | `ARC-Ops` 暂非官方 Few-Shot 3-Pair 规则归纳 | `T-02` | `Open` |
| **`D-03`** | `P2_HOW` | `P0` | `2048` 落后 `FlowDiff d=2 (5,178)` 且 `JEPA-V` 反降 (`1,846`) | `S-00`, `S-01` | `Open` |
| **`D-04`** | `P2_HOW` | `P1` | `2048 d=4` 随机刷块退化 (`3,772 → 3,461`) | `S-03` | `Open` |
| **`D-05`** | `P2_HOW` | `P1` | `MiniCraft3D` 单帧无小地图 POMDP 盲区 (`2.55`) | `S-05` | `Open` |
| **`D-06`** | `P2_HOW` | `P1` | `Sokoban` 卡死在 `45%`（10+ 步多箱死锁） | `S-04` | `Open` |
| **`D-07`** | `OUT_OF_SCOPE` | `P1` | 桌面 CUA 实机驱动 / 真实 MineRL-VPT 未端到端闭环 | `C-01`, `C-02` | `Deferred (Community)` |
| **`D-08`** | `P1_WHY` | `P2` | 6-Variant 消融原为单随机种子（已补齐 `42/123/2026` 3-seed，见 `stats_3seed_ablations.json`） | `T-03` | `Fixed` |
| **`D-09`** | `P2_HOW` | `P2` | 反坍塌超参需人工盯盘，缺少 `CollapseGuard` | `S-02`, `T-12` | `Open` |
| **`D-10`** | `P1_WHY` | `P1` | 缺少自然语言 → `V-JEPA 2 z_goal` 投影层 | `T-04` | `Open` |
| **`D-11`** | `P2_HOW` | `P1` | 缺少 `α_task` × 空间网格 (`8→16`) 参数搜索 | `S-01` | `Open` |
| **`D-12`** | `P2_HOW` | `P2` | 缺少 `lr`/`warmup`/`wd`/`λ_vicreg`/`λ_cf`/`ema` 系统调优图谱 | `S-00`, `S-00b`, `S-02` | `Open` |

---

## 4. Minimal Verified Commands（零失效命令）

```bash
# Install & CI-equivalent checks
pip install -e ".[dev,bench]"
ruff check latentlab/ tests/
pytest -v tests/

# Inspect ALL planned LR / hparam sweeps (CPU-safe)
python scripts/run_sweep.py --sweep ALL --dry-run

# Launch Wave-1 S-00 Stage-1 LR / Warmup / WD screen (GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/run_sweep.py --sweep S-00_micro_lr_optim --run-s00 --steps 2400

# Reproduce existing v0.3 runs (NOTE: valid modes are individual, NO --mode all)
python scripts/run_v03_innovations.py --mode innovations
python scripts/run_v03_innovations.py --mode minicraft
python scripts/run_v03_innovations.py --mode snake
python scripts/run_v03_innovations.py --mode breakout
```

> **If you are a human collaborator:** Open [`demo/collaborator_board.html`](../demo/collaborator_board.html) to filter/comment interactively, then sync back via GitHub Issue ([template](../.github/ISSUE_TEMPLATE/defect_or_gap.md)) or PR updating this ledger.
