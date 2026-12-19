# LatentLab — Collaborator & Code-Agent Sync Ledger (`v0.6.0`)

> **Last Synced:** `2026-12-19` · **Repo Identity (Locked):** `LatentLab` — *Reproducible, honest JEPA-for-Control science bench & millisecond latent search engine*  
> **Definitive Reports:** **[`docs/CONTROL_VS_RL_VS_JEPA.md`](CONTROL_VS_RL_VS_JEPA.md)** (`v0.6` Classical Control vs RL vs JEPA speed & accuracy, `fig13`–`fig15`) · **[`docs/COMMUNITY_PROBES_AND_DATAMIX.md`](COMMUNITY_PROBES_AND_DATAMIX.md)** (`v0.5` probes & 3 Data-Mix laws, `fig10`–`fig12`) · **[`docs/LATENT_SPACE_SCIENCE_REPORT.md`](LATENT_SPACE_SCIENCE_REPORT.md)** (`v0.4` Waves 1–D, `fig5`–`fig9`).  
> **Code Agents Start Here:** Also read [`AGENTS.md`](../AGENTS.md) and [`docs/JEPA_LINEAGE_AND_PARADIGM.md`](JEPA_LINEAGE_AND_PARADIGM.md) (`2023–2026` JEPA lineage + `Pretrain → SFT → RL` analysis) before launching experiments.  
> **Interactive Human Board (localStorage preview):** [`demo/collaborator_board.html`](../demo/collaborator_board.html) · **Real-Time Team Source of Truth:** GitHub Issues / PRs + this file.  
> **Hardware Snapshot (`2026-12-19`):** `4× NVIDIA H200 (143 GB each)` — **currently ALL 4 GPUs idle (Waves 1–F complete!)**.  
> **Checks:** `ruff check` (**0 errors**) · `pytest -v tests/` (**9/9 passing**) · CI template in [`docs/ci-template.yml`](ci-template.yml).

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
- `Qwen3.5-2B`: tested both **Pretrained Zero-Shot** and **`S-06` LoRA-SFT** (`r=16`, `1,120` in-domain samples, `2` epochs, `0.067%` trainable params).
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
| **`S-00`** | `P2_HOW` | **18-Trial MicroJEPA LR / Warmup / WD / BS / Clip / EMA Screen (`ARC-Ops`, `2,400` steps)** | From Scratch · **Closed-Loop** | **Best `lr8e4_wu10`**: **`96.2%` Beam-24, `93.8%` GT-IDM, `eRank=40.9`** (`minStd=0.1743`, `drift=1.36`) · Adding `10%` warmup at `8e-4` adds **`+5.0 pts` & `+10.6 eRank`** | [`sweep_S00_micro_lr_optim.json`](../benchmarks/sweep_S00_micro_lr_optim.json) | `scripts/run_sweep.py --sweep S-00_micro_lr_optim --run-s00 --screen` |
| **`S-00-s2`** | `P2_HOW` | **Stage-2 Optimization Transfer (`2048`, `Breakout`, `Snake`, `Sokoban`)** | From Scratch · **Closed-Loop** | **`2048 d=3`: `3,004 → 5,242.9` (`66.7% ≥512`, `15.1 ms`, `maxlog R² 0.879→0.947`)** · **`Breakout`: `18.51` (`peak 27`)** · **`Snake`: `min_std 8.5×` (`13.12` apples)** · **`Sokoban Pol-1`: `48.3→60.0%`** | [`sweep_S00_s2_2048.json`](../benchmarks/sweep_S00_s2_2048.json), [`sweep_S00_s2_games.json`](../benchmarks/sweep_S00_s2_games.json) | `scripts/run_waveA_latent_geometry.py` |
| **`S-00b`** | `P2_HOW` | **Macro `321.1M` LR/WD/Warmup + Full 1,454-Clip Normalized Verify** | Frozen V-JEPA 2 · **Offline** | **`lr=7.2e-4` (`4×` old `1.8e-4`, 450 steps):** `LIBERO g3` **`+9.08%→+12.59%`** (`+38.7%` rel.) · `ViZDoom g3` **`+21.65%→+23.58%`** · `Mind2Web+AC IDM` **`79.79%→82.28%`** (zero NaN up to `2.4e-3`) | [`sweep_S00b_macro_lr_optim.json`](../benchmarks/sweep_S00b_macro_lr_optim.json), [`sweep_S00b_macro_upper_lr.json`](../benchmarks/sweep_S00b_macro_upper_lr.json), [`sweep_S00b_macro_normalized_verify.json`](../benchmarks/sweep_S00b_macro_normalized_verify.json) | `scripts/run_s00b_upper_lr.py`, `scripts/run_s00b_normalized_verify.py` |
| **`S-01`** | `P2_HOW` | **`α_task × spatial_side × latent_dim` + Linear Readability Probes (`2048` & `Breakout`)** | From Scratch · **Closed-Loop** | `α_task: 0→1` inflates `eRank` `58→87` while eroding **`maxlog R² 0.779→0.630`** · `2048` peaks at **`side=4×4` (`eRank=92.7, maxlog=0.779`)**; `dim=64` chokes (`0.618`) vs `dim=512` (`0.746, eRank=138.5`) · `Breakout side=1` kills coords (`ball_x 0.56`), `side=16` peaks `ball_y 0.706` | [`sweep_S01_2048_probes.json`](../benchmarks/sweep_S01_2048_probes.json), [`sweep_S01_breakout_probes.json`](../benchmarks/sweep_S01_breakout_probes.json) | `scripts/run_waveB_latent_physics.py --mode {s01_2048,s01_breakout}` |
| **`S-02`** | `P2_HOW` | **`4×4` `λ_VICReg × EMA` Collapse Phase Map (`ARC-Ops`, 60 unseen)** | From Scratch · **Closed-Loop** | **Discovered `EMA=0.90` Death Valley** (`0%–3.3%` across all `λ_vicreg`!). Safe zone: `EMA ≥ 0.985 & λ ≥ 0.25` (peak `λ=1.0, EMA=0.996`: `91.7%`, `eRank=39.8`, `drift=1.18`) | [`sweep_S02_phase_map.json`](../benchmarks/sweep_S02_phase_map.json) | `scripts/run_waveA_latent_geometry.py --mode s02_phase` |
| **`S-03`** | `P2_HOW` | **Batched `WTA K=3` Stochastic Latent Ensemble (`2048 d=2,3,4`)** | From Scratch · **Closed-Loop** | **Calibrated `Pearson r=0.9619`** (`det 0.1851 → ens 0.1704 → oracle 0.1637`) · `WTA avg` beats `det` at `d=2/3` (`+44%/+27%`) · **Policy-anchored `d=4`: `4,909.3` (`peak 10,856`, `53.3% ≥512`, `19.6 ms`)** | [`sweep_S03_stochastic_2048.json`](../benchmarks/sweep_S03_stochastic_2048.json) | `scripts/run_s03_batched.py` |
| **`S-04` + `L-02`** | `P2_HOW` | **Latent Metric Geometry, LTT Dedup PR & `LTT-A*` vs. `MCTS`** | Zero-Retrain · **Closed-Loop** | `L2`/`Cos` (`85.0% @ 52ms`) > `L1` (`83.3% @ 86ms`) · **`dedup_cos=0.992`**: `100% R / 0.35% FP` · `ARC H=5`: `LTT-A*` **`70.0% @ 160ms`** >> seq. `MCTS` `45.0% @ 1,709ms` · `Sokoban`: `Pol-1` `46.7%` >> pure-L1 `beam24` `1.7%` | [`sweep_S04_L02_mcts_metrics.json`](../benchmarks/sweep_S04_L02_mcts_metrics.json) | `scripts/run_waveC_paradigms.py --mode s04_metrics` |
| **`S-05`** | `P2_HOW` | **No-Minimap `MiniCraft3D` 3D POMDP Temporal Memory** | From Scratch · **Closed-Loop** | `single` `-1.03` / `FrameStack n=2..8` `-1.06..-1.69` (`0.1` mined) vs **`GRU n=4` `+2.16` (`2.0` mined [`20×`], `263 FPS`)** · `GRU n=8`: `+1.81` (`peak 8`) | [`sweep_S05_pomdp_minicraft.json`](../benchmarks/sweep_S05_pomdp_minicraft.json) | `scripts/run_waveB_latent_physics.py --mode s05_pomdp_mc` |
| **`S-06`** | `P1_WHY` | **`Qwen3.5-2B` LoRA-SFT (`r=16`, `1,120` samples, `2` ep)** | Pretrained + **LoRA-SFT** | `ARC-Ops` **`5.0% @ 241.5 ms`** · `2048 (cap 120)` **`724.4 @ 206.8 ms`** (`peak 1,136`) · `Sokoban` **`7.5% @ 206.4 ms`** (`4–5 FPS`) | [`sweep_S06_qwen35_lora_pareto.json`](../benchmarks/sweep_S06_qwen35_lora_pareto.json) | `scripts/run_qwen35_lora_sft.py` |
| **`S-07`** | `P2_HOW` | **LLM `Pretrain → Action-SFT → Online DAgger` & Dyna Reward-Hacking** | From Scratch · **Closed-Loop** | `Scratch BC` `12.33` → **`Pretrain+SFT` `16.04` (`+30%`)** · Unfiltered `DAgger` hurts (`13.85`) · **Unanchored `H=3` hacks (`imag 0.942↑ / real 4.11↓`)** vs **BC-anchored `15.73–15.91` (`2.0×–3.8×`)** · `Sokoban Pol-1` **`60.0%`** | [`sweep_S07_pretrain_sft_rl.json`](../benchmarks/sweep_S07_pretrain_sft_rl.json) | `scripts/run_waveC_paradigms.py --mode s07_pipeline` |
| **`S-08`** | `P1_WHY` / `P2_HOW` | **Exact Cramér–Wold `SIGReg` (`LeWM`) vs. `VICReg+EMA+CF`** | From Scratch · **Closed-Loop** | **`SIGReg(0.10)+EMA`** best all-rounder: Clean **`95.0%`**, Noisy **`92.5%`**, Breakout **`15.99` (`peak 27`)**, genuine `eRank=55.8, drift=1.24` · Exposed **Fake `eRank=57–69` / `std=0.0002`** trap | [`sweep_S08_latent_regularizers.json`](../benchmarks/sweep_S08_latent_regularizers.json) | `scripts/run_waveA_latent_geometry.py --mode s08_regs` |
| **`WaveD`** | `P1_WHY` / `P2_HOW` | **Fairness & Mechanism Isolation (`Readout Pool`, `GRU n=4..12`, Tuned `FlowDiff-WM`)** | From Scratch · **Closed-Loop** | **36× Policy-Anchoring Smoking Gun:** same Breakout ckpt `pol1=18.45` / `exp+pol=18.06` vs pure imagine **`0.50`** · **`FlowDiff-WM` tuned (`4e-4, wu=0.10`)**: `2048 d=3` **`5,532.4 @ 66.2 ms` (`40% ≥512`)** vs JEPA **`5,242.9 @ 15.1 ms` (`66.7% ≥512`, `4.4×` faster!)** | [`sweep_fair_flowdiff_and_readout.json`](../benchmarks/sweep_fair_flowdiff_and_readout.json) | `scripts/run_waveD_fairness.py` |
| **`P-01`** | `P2_HOW` | **`Push-T` Moving Distractors + Zero-Privilege `CALI` & `Two-Room` Wall Trap** | From Scratch · **Closed-Loop** | 3 moving distractors crash `block_xy R²` `0.629→0.226`, `Kendall τ` `0.451→0.284`; **`CALI` doubles `block_xy R²` (`0.464`), restores `τ=0.549`, triples `BC` (`10→30%`), lifts `Policy-CEM` (`35%`)** · `Two-Room`: `Pure CEM-L2 0.0%` vs **`Policy-CEM 64.0% / BC 68.0%`** | [`v05_P01_pusht_tworoom_cali.json`](../benchmarks/v05_P01_pusht_tworoom_cali.json) | `scripts/run_waveE_probes_and_datamix.py --mode p01_pusht_tworoom` |
| **`P-02`** | `P1_WHY` / `P2_HOW` | **Closed-Loop `Stateful GUI CUA` & `Driving + Bridge Occluder (IntPhys 2 VoE)`** | From Scratch · **Closed-Loop** | GUI `Detached` blind to `3×3` cursor (**`R²=-14.8, 0% SR, 10–12% Delete-Trap`**) → **`Task-Grounded+CALI`: `cursor R²=0.944` (`0.902` w/ ad), `82.0% SR` (`0%` trap)** · Driving `W=6 GRU`: **`72.0% SR`**, 100%-occluded car `R² 0.424→0.515`, **`IntPhys 2 VoE AUROC=0.911–1.000` (`1.65×` surprise)** | [`v05_P02_gui_cua_and_driving_voe.json`](../benchmarks/v05_P02_gui_cua_and_driving_voe.json) | `scripts/run_waveE_probes_and_datamix.py --mode p02_gui_driving` |
| **`DM-01` + `01b`** | `P2_HOW` | **Data-Mix Law I & II: `Expert:Play` Curve + `10% Labeled + 90% Passive Video`** | From Scratch · **Closed-Loop** | **`100:0` narrow expert causes `-98.21%` OOD hallucination** (`BC 57.1→42.9%`) · `0:100` pure play best physics (`+36.65%`, `CEM-L2 17.1%`) · **`30:70–70:30` golden zone (`51.4–57.1%`)** · Naive `10:90` passive video drifts `IDM MAE 3.2×` (`0.517`) → **Staged `50:50` Warm-IDM cuts `MAE` to `0.183` & lifts zero-shot `CEM-L2` `0.0% → 11.4%` (`80%` of oracle!)** | [`v05_DM01_behavioral_and_passive_mix.json`](../benchmarks/v05_DM01_behavioral_and_passive_mix.json), [`v05_DM01b_staged_passive_video_fix.json`](../benchmarks/v05_DM01b_staged_passive_video_fix.json) | `scripts/run_waveE_probes_and_datamix.py --mode dm01_behavioral_mix`, `scripts/run_dm01b_staged_passive.py` |
| **`DM-02` + `02b`** | `P2_HOW` | **Data-Mix Law III: Multi-Domain Generalist (`Push-T + GUI + Driving`)** | From Scratch · **Closed-Loop** | Skewed `15:15:70` causes **`-47%` negative transfer** (`28.6→15.2%`) · **`Uniform 33:33:33` unlocks positive transfer (`31.4%` avg: `Push-T 11.4→25.7%`, `Driving 60.0→62.9%`)** · **`DM-02b` proves `IDM+CALI` prevents visual-scale dominance** (`Push-T R² 0.09→0.975`, `GUI cursor R² 0.50→0.946`) | [`v05_DM02_multidomain_generalist_mix.json`](../benchmarks/v05_DM02_multidomain_generalist_mix.json), [`v05_DM02b_perdomain_action_heads.json`](../benchmarks/v05_DM02b_perdomain_action_heads.json) | `scripts/run_waveE_probes_and_datamix.py --mode dm02_multidomain_mix`, `scripts/run_dm02b_perdomain_heads.py` |
| **`C-01` + `01b`** | `P1_WHY` / `P2_HOW` | **`Push-T` Classical Control (`PD`, `MPPI`) vs RL (`PPO`, `DrQ-SAC`, `IQL`, `TD3+BC`) vs `CALI-JEPA`** | Classical & From Scratch · **Closed-Loop** | Clean: `CV+MPPI 70.0% @ 3.7ms` > `JEPA 42.5% @ 2.2ms` > `DrQ-SAC-80k 7.5%` · **Same-Hue Camouflage crashes `CV+MPPI` `-67.5 pts` (`70→2.5%`) while `CALI-JEPA CEM` holds `32.5%` (`13×`)** · **`C-01b` proves RL Scalar-TD Representation Starvation (`Frozen JEPA + IQL`: `Two-Room 0% → 57.5% @ 2.13ms / 470Hz`)** | [`v06_C01_pusht_control_rl_jepa.json`](../benchmarks/v06_C01_pusht_control_rl_jepa.json), [`v06_C01b_jepa_pretrained_iql_isolation.json`](../benchmarks/v06_C01b_jepa_pretrained_iql_isolation.json) | `scripts/run_waveF_control_vs_rl_vs_jepa.py --mode c01_pusht` |
| **`C-02`** | `P1_WHY` / `P2_HOW` | **`Two-Room` 0-Shot Runtime Hazard & `Stateful GUI` Destructive RL vs `JEPA`** | Classical & From Scratch · **Closed-Loop** | `Two-Room`: `CV+Grid A* 100% @ 0.65ms`; `DrQ-SAC-80k` (`100%` normal) **crashes `90%` into 0-shot runtime hazard** vs **`JEPA + z_avoid` `20%` crash (`4.1×` safer)** · `GUI`: `PPO/SAC` `0%` SR + **`61–135` live `[Delete]` clicks in training** vs **`Grounded JEPA` `70%` clean / `42%` ad (`0` traps @ `2.19ms`)** | [`v06_C02_tworoom_hazard_and_gui.json`](../benchmarks/v06_C02_tworoom_hazard_and_gui.json) | `scripts/run_waveF_control_vs_rl_vs_jepa.py --mode c02_tworoom_gui` |
| **`C-03` + `03b`** | `P1_WHY` / `P2_HOW` | **`Driving` Occlusion: `CV + Kalman + MPC` vs `GRU-PPO` / `DrQ-SAC` vs `GRU-JEPA`** | Classical & From Scratch · **Closed-Loop** | Clean Bridge: **`CV+KF+MPC 100% @ 0.27ms`**; **Roadside Crimson Clutter drops `CV+KF+MPC` `100→62%` & `DrQ-SAC` `82→6%` (`7,800` train crashes!) while `GRU-JEPA Reactive` leads at `82.0% @ 3.82ms` (`0` train crashes!)** · `C-03b` uncovers **`CALI` Exogenous Hazard Paradox** (`CEM 16% → 38%` w/o `CALI`) | [`v06_C03_driving_occlusion_control_rl_jepa.json`](../benchmarks/v06_C03_driving_occlusion_control_rl_jepa.json), [`v06_C03b_driving_no_cali_ablation.json`](../benchmarks/v06_C03b_driving_no_cali_ablation.json) | `scripts/run_waveF_control_vs_rl_vs_jepa.py --mode c03_driving_pomdp` |
| **`C-04` + `04c`** | `P1_WHY` | **Discrete Reflex / Tactical / Combinatorial (`Breakout`, `2048`, `Sokoban`): Classical vs RL vs JEPA** | Classical & From Scratch · **Closed-Loop** | **`Breakout`: `CV+PD` (`12.28 @ 0.09ms`) & `PPO-100k` (`12.43 @ 1.88ms`) beat `20k` `JEPA-TG` (`8.47`)** · **`2048`: `JEPA-TG d=3` (`3,110`) > `DDQN-80k` (`2,509`) > `PPO-100k` (`931`)** · **Unseen `Sokoban`: `PPO-100k` `0%` & `DDQN-80k` `2%` vs `JEPA-TG Tree+LTT` `66.0% @ 15.9ms` (`33×` DDQN!)** | [`v06_C04_discrete_arcade_and_latency_matrix.json`](../benchmarks/v06_C04_discrete_arcade_and_latency_matrix.json), [`v06_C04c_discrete_task_grounded_jepa.json`](../benchmarks/v06_C04c_discrete_task_grounded_jepa.json) | `scripts/run_waveF_control_vs_rl_vs_jepa.py --mode c04_discrete_pareto` |

### 1.2 `IN_PROGRESS` — Active Work（正在干什么 — 防撞车锁）

| ID | Scope | Owner / Agent | Started | Status Note |
| :---: | :--- | :---: | :---: | :--- |
| *— none currently running —* | **All 4× H200 GPUs are free.** Waves 1–D (`S-00`, `S-00-s2`, `S-00b`, `S-01..S-08`, `T-03`, `L-02`, `WaveD`) completed cleanly and synthesized in [`docs/LATENT_SPACE_SCIENCE_REPORT.md`](LATENT_SPACE_SCIENCE_REPORT.md). | — | — | Waves 1–D merged |

### 1.3 `QUEUED` — Next Frontier Experiments（`v0.5` 候选 — Code Agent 直接认领）

| ID | Status | Prio | Pillar | Experiment / Search Grid | Exact Entry / File Scope | Output JSON | GPU Budget | Acceptance Gate / Metric |
| :---: | :---: | :---: | :---: | :--- | :--- | :--- | :---: | :--- |
| **`T-02`** | `QUEUED` | **`P0`** | `P1_WHY` | **Few-Shot 3-Pair ARC Hybrid** | New script `scripts/run_arc_fewshot_hybrid.py` + `latentlab/envs/arc_agi.py` | `benchmarks/v04_arc_fewshot_hybrid.json` | `1× H200` ~4h | Upgrades `Goal-Conditioned ARC-Ops` toward true ARC few-shot induction (`D-02`). |
| **`S-06b`** | `QUEUED` | **`P1`** | `P1_WHY` | **Scaled `Qwen3.5-2B` LoRA-SFT (`r=32`, 5× data) + `Hybrid` Routing Frontier** | Extend `scripts/run_qwen35_lora_sft.py` | `benchmarks/sweep_S06b_scaled_vlm.json` | `4× H200` ~6h | Closes larger-budget VLM fairness note from `S-06` (`D-01`). |
| **`S-05b`** | `QUEUED` | **`P1`** | `P2_HOW` | **Explicit Spatial Latent Map (`SLAM-JEPA`) for Rear-Hemisphere 3D Memory** | New temporal spatial module | `benchmarks/sweep_S05b_slam_jepa.json` | `1× H200` ~4h | Turns shuffled behind-camera ore `R²` from `-0.016` to `> +0.30` (`D-05`). |
| **`S-04b`** | `QUEUED` | **`P1`** | `P2_HOW` | **True Hierarchical `H-JEPA` Subgoal Planning for `Sokoban` 2-Box Deadlocks** | `latentlab/models/micro_jepa.py` + `scripts/run_v04_mcts.py` | `benchmarks/sweep_S04b_hjepa_sokoban.json` | `2× H200` ~4h | Lifts `Sokoban` planning solve rate `60% → 80%+` (`D-06`). |
| **`T-12`** | `QUEUED` | **`P1`** | `P2_HOW` | **`CollapseGuard` Callback** (now unblocked by `S-02`/`S-08`!) | Gate on `mean_std≥0.05 & min_std≥0.01 & GT-IDM≥0.80` | Unit test in `tests/` + log | `1× GPU` ~0.5d | Detects Fake-eRank & `EMA=0.90` collapse automatically (`D-09`). |
| **`T-04`** | `QUEUED` | **`P2`** | `P1_WHY` | **Natural Language → `V-JEPA 2 z_goal` Adapter** (`SigLIP`/`Qwen`) | New module `latentlab/adapters/goal_encoder.py` | `benchmarks/v04_lang_zgoal_cua.json` | `2× H200` ~2d | Language-driven 384px Mind2Web MPPI (`D-10`). |
| **`I-01`** | `QUEUED` | **`P1`** | Infra | **HuggingFace Hub Checkpoint Hosting + 1-Cmd Repro** | Upload `outputs/**/*.pt`; add `scripts/download_checkpoints.py` | HF Repo URL in `README.md` | CPU / Net | Fresh clone reproduces in `< 5 min`. |
| **`I-02`** | `QUEUED` | **`P2`** | Infra | **Expand CPU Unit Tests + Archive Legacy Renderers** | Add tests for `baselines.py`, `SIGReg`, `CollapseGuard` | `tests/test_*.py` | CPU | Expanded `pytest`, `ruff` stays `0`. |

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
| **`D-01`** | `P1_WHY` | `P0` | LoRA-SFT `Qwen3.5-2B` 基线已完成首轮（`r=16, 1,120` 样本；更大预算待 `S-06b`） | `S-06` | `Mitigated` |
| **`D-02`** | `P1_WHY` | `P0` | `ARC-Ops` 暂非官方 Few-Shot 3-Pair 规则归纳 | `T-02` | `Open` |
| **`D-03`** | `P2_HOW` | `P0` | 调优后 `MicroJEPA 2048 d=3` 达 `5,242.9`（`66.7% ≥512`, `15.1 ms`），与公平调优 `FlowDiff` (`5,532.4 @ 66.2 ms`) CI 内打平且快 **`4.4×`**；`Breakout` 达 **`18.51`**（并揭示 `36×` policy 锚定根因） | `S-00-s2`, `S-01`, `WaveD` | `Fixed` |
| **`D-04`** | `P2_HOW` | `P1` | `WTA K=3` 校准 `r=0.962` + policy 锚定使 **`2048 d=4` 升至 `4,909.3`（峰值 `10,856`, `53.3% ≥512`）** | `S-03` | `Fixed` |
| **`D-05`** | `P2_HOW` | `P1` | 无小地图 `MiniCraft3D` 上 `GRU n=4` 挖矿升 `20×`（`+2.16` vs `-1.69`），但身后矿石探针 `R²` 仍为负 (`-0.016`)，待显式空间记忆 `SLAM-JEPA` | `S-05`, `WaveD-2`, `S-05b` | `Partial` |
| **`D-06`** | `P2_HOW` | `P1` | `Sokoban Pol-1` 调优升至 **`60.0%`**，但纯 `L1(z,z_g)` 规划仍 `0–1.7%`，待分层 `H-JEPA` | `S-04`, `S-07`, `S-04b` | `Partial` |
| **`D-07`** | `OUT_OF_SCOPE` | `P1` | 桌面 CUA 实机驱动 / 真实 MineRL-VPT 未端到端闭环 | `C-01`, `C-02` | `Deferred (Community)` |
| **`D-08`** | `P1_WHY` | `P2` | 6-Variant 消融已补齐 `42/123/2026` 3-seed（`stats_3seed_ablations.json`） | `T-03` | `Fixed` |
| **`D-09`** | `P2_HOW` | `P2` | 已完成 `S-02`/`S-08` 相图与假 `eRank` 边界测量，待代码内置 `CollapseGuard` 回调 | `S-02`, `S-08`, `T-12` | `Unblocked` |
| **`D-10`** | `P1_WHY` | `P1` | 缺少自然语言 → `V-JEPA 2 z_goal` 投影层 | `T-04` | `Open` |
| **`D-11`** | `P2_HOW` | `P1` | 已完成 `α_task × spatial_side × latent_dim` 双域线性可读性扫描（`S-01`） | `S-01` | `Fixed` |
| **`D-12`** | `P2_HOW` | `P2` | 已完成 Micro `S-00`/`S-00-s2`、Macro `S-00b`（`lr=7.2e-4`）及 `S-02` 相变图谱 | `S-00`, `S-00b`, `S-02` | `Fixed` |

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
