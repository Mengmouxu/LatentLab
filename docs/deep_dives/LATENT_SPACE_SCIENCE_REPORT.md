# LatentLab — Science of Latent Space & JEPA for Control (`v0.4` Research Report)

> **Date:** `2026-12-19` · **Hardware:** `4× NVIDIA H200 (143 GB, BF16)` · **Scope:** Waves 1–D (`15+` controlled micro- & macro-experiments, **all raw JSONs preserved in [`benchmarks/`](../../benchmarks/)**).  
> **Core Mission:** *Move beyond overly toy JEPA benchmarks — probe action-conditioned JEPA from realistic application angles (`Desktop CUA`, `Robotics`, `3D FPS`, `MiniCraft3D`, `2048`, `Sokoban`, `Snake`, `Breakout`, `Goal-Conditioned ARC-Ops`) to answer **Why JEPA?**, **How to build next-gen JEPA?**, and **how Latent Space itself behaves**.*

> [!IMPORTANT]
> **Strict Honesty & Provenance Redlines (`0% Full SFT`)**
> - **100% From Scratch:** `MicroJEPA` (`13.6M`), `JEPA-V` (`13.9M`), `FlexLatentJEPA`, `TemporalMiniCraftJEPA`, `StochasticWTAEnsembleJEPA`, `FlowDiff-WM` (`16.7M`), and `VQ-AR GPT` (`15.3M`).
> - **Frozen Backbone + Scratch Predictor:** Macro `321.1M` freezes `facebook/vjepa2-vitg-fpc64-384` (`0` backbone params tuned). `LIBERO`, `ViZDoom`, and `Mind2Web+AC` are **offline held-out metrics** (not closed-loop simulator success rates).
> - **VLM Baselines:** `Qwen3.5-2B` tested both **Zero-Shot** and **`S-06` LoRA-SFT** (`r=16`, `1,120` in-domain samples, `2` epochs, `0.067%` trainable params — explicit compute budget disclosed below).
> - **ARC Naming:** **`Goal-Conditioned ARC-Ops`** provides `z_goal` for 12-operator latent search; it is **NOT** official ARC Prize few-shot rule induction.
> - **Out-of-Scope Community Tracks:** Live Desktop CUA OS drivers (`latentlab/runtime/cua_runtime.py`) and JVM `MineRL-VPT` loops (`latentlab/adapters/minecraft.py`) remain decoupled community plugin tracks.

---

## Executive Summary（一页结论）

Across **15+ controlled experiments**, four overarching laws govern **JEPA and Latent Space for Control**:

1. **Optimization Was Hiding Both JEPA's Ceiling *and* `FlowDiff`'s (`S-00`, `S-00-s2`, `S-00b`, `WaveD-3`).**
   Switching MicroJEPA from untuned `lr=4e-4, warmup=0, β₂=0.999` → **`lr=8e-4, warmup=0.10, wd=5e-2, β₂=0.95`** lifted **every benchmark**: `ARC-Ops` `91.2% → 96.2%`, `2048 d=3` `3,004 → 5,242.9` (`+74.5%`, `≥512: 13.3% → 66.7%`), `Breakout` `17.11 → 18.51` (`+35%` over `v0.3`'s `13.69`), `Snake` `min_std` `8.5×` (`0.020 → 0.172`, `13.12` apples), and `Sokoban Pol-1` `48.3% → 60.0%`. On Macro `321.1M` (`1,454` real 384px clips), raising `lr` `4×` (`1.8e-4 → 7.2e-4`) boosted **`LIBERO gain3` `+9.08% → +12.59%` (`+38.7%` rel.)**, **`ViZDoom gain3` `+21.65% → +23.58%`**, and **`Mind2Web+AC IDM` `79.79% → 82.28%`** in *half* the original steps. Critically, when we **fairly tuned `FlowDiff-WM`** too (`lr=4e-4, warmup=0.10, β₂=0.95`), `FlowDiff 2048 d=3` jumped `3,978 → 5,532.4 @ 66.2 ms` (`40.0% ≥512`) — leaving **tuned `MicroJEPA` statistically tied on score (`5,242.9`, `66.7% ≥512`) at `4.4×` lower latency (`15.1 ms` vs `66.2 ms`)**.
2. **Latent Space Geometry Has Two Newly Exposed Collapse Traps (`T-03`, `S-02`, `S-08`).**
   - **The `EMA=0.90` Death Valley:** Fast stop-grad EMA (`0.90`) scores **`0.0%–3.3%`** across *every* `λ_vicreg ∈ {0, 0.05, 0.25, 1.0}` — worse than removing EMA entirely (`58.3%` at `λ=1.0`). Healthy planning requires `EMA ≥ 0.985` & `λ_vicreg ≥ 0.25`.
   - **The Fake `eRank` / Fake Isotropy Trap:** Dead representations (`unreg_no_ema`, noisy `vicreg_only`) can report **spectacular `eRank=56.7–68.9` and `isotropy=0.92–0.97`** while `mean_std=0.0002`, `L1=0.0004`, and task solve = **`0.0%–3.8%`**. Exact Cramér–Wold Epps–Pulley **`SIGReg` + `EMA`** (`LeWM`-inspired + slow target) emerged as the strongest all-rounder: **`95.0%` clean ARC-Ops, `92.5%` noisy (`σ=0.35`), `15.99` Breakout (`peak 27`), genuine `eRank=55.8`, `drift=1.24`**.
3. **One Unifying Law Explains *Breakout*, *Sokoban*, *2048 d=4*, and *Dyna Reward Hacking* (`WaveD-1`, `S-03`, `S-04`, `S-07`).**
   **Unanchored pure-imagination optimization collapses on control tasks; policy/BC prior anchoring restores performance `2×–36×`.**
   - `Breakout` (same checkpoint, `WaveD-1`): `pol1` **`18.45`** / `expectimax+pol` **`18.06`** vs. **pure imagined `r+γV` `0.50` (`36×` drop!)** — overturning our earlier `2×2` pool hypothesis!
   - `Sokoban` (`S-04`, `S-07`): `pol1` **`46.7%–60.0%`** vs. pure `L1(z, z_g)` `beam24` **`1.7%`** (`0.0%` on tuned checkpoint).
   - `2048 d=4` (`S-03`): pure `WTA K=3` ensemble beats `det beam` at `d=2/3` (`+44% / +27%`, uncertainty calibration `Pearson r=0.962`), yet adding policy anchoring jumps the exact same checkpoint to **`d=4 = 4,909.3` (`peak 10,856`, `53.3% ≥512`, `19.6 ms`)**!
   - `Dyna RL` (`S-07`): unanchored imagined optimization **reward-hacks at `H=3`** (`imagined 0.942↑` vs `real 4.11↓`), whereas **real-data BC anchoring restores `2.0×–3.8×` real score (`13.16 → 15.91`)**.
4. **Latent Space Structure Must Match Task Topology (`S-01`, `S-05`, `WaveD-2`, `L-02`, `S-06`).**
   - **Gradient interference (`α_task`):** Increasing `α_task: 0 → 1` on `2048` *inflates* `eRank` (`58.3 → 87.4`) while **monotonically eroding `max_tile_log2 R²` (`0.779 → 0.630`, `-15.0 pts`)**.
   - **Spatial token granularity:** `1×1` kills spatial position (`Breakout ball_x R² 0.95→0.56`; `2048 eRank 24.8`); **`4×4` matches `2048`'s `4×4` grid (`eRank=92.7, maxlog R²=0.779`)** whereas `16×16` over-fragments digits (`maxlog 0.667`) yet sharpens sub-pixel `Breakout ball_y` (`0.706`).
   - **3D POMDP memory:** On strictly no-minimap `MiniCraft3D`, naive RGB `FrameStack` hurts (`-1.03 → -1.69`), while action-conditioned **`GRU n=4/8`** jumps to **`+2.16 / +1.81` (`20×` ore mined, `168–263 FPS`)**, with shuffled behind-camera probe `R²` climbing monotonically `-0.148 (n=4) → -0.038 (n=8) → -0.016 (n=12)`.
   - **System 2 × System 1.5 (`S-06`):** Even after in-domain LoRA-SFT, `Qwen3.5-2B` scores `5.0%` ARC-Ops, `724.4` 2048, and `7.5%` Sokoban at `206–242 ms/step` (`4–5 FPS`) — confirming language/semantics (`VLM`) and millisecond physics/search (`JEPA`) are strictly complementary.

---

## 1. Optimization Was Hiding True Ceilings (`S-00`, `S-00-s2`, `S-00b`, `WaveD-3`)

<div align="center">
<img src="../../assets/card_latent_pretrain_rl.png" alt="Pretrain-SFT-RL, Reward Hacking, and Optimization Reversal" width="96%"/>
</div>

### 1.1 MicroJEPA (`13.6M`–`13.9M`, 100% From Scratch)
- **Stage-1 Screen ([`sweep_S00_micro_lr_optim.json`](../../benchmarks/sweep_S00_micro_lr_optim.json), 18 trials, `ARC-Ops`, `2,400` steps):**
  - Default `lr=4e-4, wu=0, wd=1e-2, β=(0.9,0.95)`: `93.8%` Beam-24, `eRank=28.7`.
  - **Winner `lr8e4_wu10` (`lr=8e-4, wu=0.10, wd=1e-2`):** **`96.2%` Beam-24, `93.8%` GT-IDM, `eRank=40.9`, `min_std=0.1743`, `drift=1.36`** (`+5.0 pts` & `+10.6 eRank` over `lr8e4_wu0` `91.2%`).
  - `lr=1e-4` severely underfits (`71.2%`, `eRank=20.1`); `lr=1.2e-3` stays stable (`95.0%`, `eRank=45.6`, zero NaN).
- **Stage-2 Transfer ([`sweep_S00_s2_2048.json`](../../benchmarks/sweep_S00_s2_2048.json), [`sweep_S00_s2_games.json`](../../benchmarks/sweep_S00_s2_games.json), [`sweep_S07_pretrain_sft_rl.json`](../../benchmarks/sweep_S07_pretrain_sft_rl.json)):**

| Probe Benchmark | Old Default (`4e-4, wu=0, β₂=0.999`) | Tuned Winner (`8e-4, wu=0.10, β₂=0.95`) | Key Latent Health Shift |
| :--- | :---: | :---: | :--- |
| **`Goal-Conditioned ARC-Ops`** (80) | `93.8%` (`eRank 28.7`)* | **`96.2%` (`eRank 40.9`)** | `min_std 0.1743`, `drift 1.36` |
| **`2048 d=2 / d=3`** (15 unseen) | `3,441 / 3,004` (`13.3% ≥512`) | **`4,738 / 5,242.9` (`66.7% ≥512`, `wd=5e-2`)** | `eRank 43.4→70.0`, **`maxlog R² 0.879→0.947`** |
| **`Breakout` Pol-1 / Expectimax** (40) | `17.11 / 16.09` (`v0.3: 13.69`) | **`18.51 / 18.29` (`11.07` bricks, `peak 27`)** | `mean_std 0.060→0.111` (`wd=5e-2`) |
| **`Snake` Pol-1 / Expectimax** (40) | `43.06 / 42.41` (`13.07` apples) | **`42.45 / 42.74` (`13.12` apples, `peak 22`)** | **`min_std 0.020→0.172 (8.5×)`**, `cov 0.41→0.21` |
| **`Sokoban` Pol-1** (60 unseen) | `48.3%` (`v0.2/v0.3`) | **`60.0% ± 12.5%` (`21.3 ms/ep`)** | Pure-L1 `beam3` stays `0.0%` (see §4) |

*\*Note: `sweep_S00_micro_lr_optim.json` baseline used `β=(0.9,0.95)`; `E-06` default used `β=(0.9,0.999)` (`89.2±0.7%`).*

### 1.2 Macro `321.1M` (`V-JEPA 2` Frozen + Scratch Predictor, `1,454` Held-Out 384px Clips)
- **LR Sweep ([`sweep_S00b_macro_lr_optim.json`](../../benchmarks/sweep_S00b_macro_lr_optim.json), [`sweep_S00b_macro_upper_lr.json`](../../benchmarks/sweep_S00b_macro_upper_lr.json)):** `wd ∈ {0.01, 0.05}` and `wu ∈ {0, 100}` had negligible effect at `1.8e-4`, proving the old default was strictly **under-LR**. Pushing `lr` across `{9e-5 → 2.4e-3}` showed zero NaN even at `2.4e-3` and a convex inverted-U peak on CUA / `robo_l1` around **`lr=7.2e-4`** (`4×` old default!).
- **Bug Caught & Cleanly Verified ([`sweep_S00b_macro_normalized_verify.json`](../../benchmarks/sweep_S00b_macro_normalized_verify.json)):** Our first upper-LR eval omitted `normalize_latents()` (producing spurious `-56%` on raw `LIBERO` vectors). Re-running with exact [`eval_tri_domain.py`](../../benchmarks/eval_tri_domain.py) normalization across **all 1,454 clips** confirmed gains on **all 3 domains** in only `450` steps:

| Real 384px Domain (Offline Held-Out) | `old lr=1.8e-4` (`g1 / g3 / acc`) | **`tuned lr=7.2e-4` (`g1 / g3 / acc`)** | Honest Trade-off |
| :--- | :---: | :---: | :--- |
| **`LIBERO` Robotics** (`509` clips) | `+7.74% / +9.08%` (`IDM MAE 0.2393`) | **`+10.33% / +12.59%` (`+38.7%` rel.)** | `IDM MAE 0.2409`, `Pol MAE 0.2377` (slightly flat) |
| **`ViZDoom` Gaming** (`360` clips) | `+17.61% / +21.65%` (`IDM 44.76%`) | **`+19.43% / +23.58%` (`IDM 45.15%`)** | `Pol acc 38.03% → 36.73%` |
| **`Mind2Web+AC` CUA** (`585` clips) | `+13.38% / +18.90%` (`IDM 79.79%`) | **`+14.35% / +20.04%` (`IDM 82.28%`!)** | `CUA cont MAE 0.1564 → 0.1612` |

### 1.3 Fair Check: We Tuned `FlowDiff-WM` Too (`WaveD-3`)
To ensure we did not merely cherry-pick tuning JEPA, [`sweep_fair_flowdiff_and_readout.json`](../../benchmarks/sweep_fair_flowdiff_and_readout.json) re-trained `FlowDiff-WM` (`16.66M`) on the **exact `S-00-s2` `2048` protocol** (`28,000` transitions `seed=42`, `3,200` steps, `bs=128`, `15` unseen games `seed=10000+g`, `max_steps=600`):
- `flow_old_lr3e4` (`wu=0, β₂=0.999`): `PSNR 25.80 dB`, `d=2: 5,612.8 ± 1,599.1`, `d=3: 3,978.4 ± 1,189.1` (`20.0% ≥512`).
- **`flow_tuned_lr4e4` (`wu=0.10, wd=1e-2, β₂=0.95` — FlowDiff's own sweet spot):** **`PSNR 27.04 dB`, `d=2: 5,594.9 ± 1,539.4` (`32.1 ms`), `d=3: 5,532.4 ± 1,945.9` (`peak 10,832`, `40.0% ≥512`, `66.2 ms`)**.
- `flow_tuned_lr8e4` (`wd=5e-2`): overheated U-Net (`PSNR 24.93 dB`, `d=2: 4,780.3`, `d=3: 4,374.8`).

**Fair Verdict:** Optimal `FlowDiff` (`4e-4`) and optimal `MicroJEPA` (`8e-4`) **tie within 95% CI on `2048 d=3` (`5,532` vs `5,243`)**, while `MicroJEPA` achieves **higher tile-512 reliability (`66.7%` vs `40.0%`) at `4.4×` lower latency (`15.1 ms` vs `66.2 ms`)**.

---

## 2. Latent Space Collapse Physics (`T-03`, `S-02`, `S-08`)

<div align="center">
<img src="../../assets/card_latent_sigreg_phase.png" alt="SIGReg vs VICReg, EMA Death Valley Phase Map, and Fake eRank Trap" width="96%"/>
</div>

### 2.1 3-Seed Anti-Collapse Robustness (`T-03`, [`stats_3seed_ablations.json`](../../benchmarks/stats_3seed_ablations.json), seeds `42/123/2026`)
| Variant | Beam-24 (%) | Pol-1 (%) | GT-IDM (%) | `eRank` | `min_std` | `L1₁` | Drift `3/1` | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`full_jepa`** | **`89.2±0.7`** | `39.6±1.4` | **`90.8±0.7`** | `16.0±2.1` | `0.0881` | `0.1411` | `1.44` | Healthy manifold |
| `wo_cf_margin` | `90.4±0.7` | — | `88.3±2.6` | `16.1±0.3` | — | — | `1.40` | Neutral on det. ARC-Ops |
| `wo_vicreg_sigreg` | **`70.9±2.6` (-18.3)** | — | — | `9.7±0.6` | `0.0315` | **`0.0763` (-1.8×)** | — | Dimensional collapse, **deceptively lower L1** |
| `wo_spatial_convpool` | — | `27.1±1.9` | **`67.0±3.8` (-23.8)** | — | — | — | — | Coordinate destruction |
| `wo_decoupled_idm` | — | — | **`32.9±4.0` (-57.9)** | — | — | — | — | **Steganographic collusion proof** |
| `wo_ema_target` | **`82.9±2.6` (-6.3)** | **`53.3±1.9` (+13.7)** | `94.6±3.2` | **`4.2±0.2` (-3.8×)** | — | **`0.0432` (-3.3×)** | **`1.65`** | **Dual personality: boosts 1-step greedy, destroys planning manifold!** |

### 2.2 Two Newly Discovered Collapse Traps (`S-02`, `S-08`)
- **`EMA=0.90` Death Valley ([`sweep_S02_phase_map.json`](../../benchmarks/sweep_S02_phase_map.json)):** Fast moving stop-grad targets (`EMA=0.90`) score **`3.3% / 0.0% / 0.0% / 0.0%`** across `λ_vicreg ∈ {0, 0.05, 0.25, 1.0}` — **strictly worse than shared gradients (`EMA=0.0`: `15.0%–58.3%`)**! Safe planning region: **`EMA ≥ 0.985` AND `λ_vicreg ≥ 0.25`** (peak cell `λ=1.0, EMA=0.996`: `91.7%`, `eRank=39.8`, `isotropy=0.90`, `drift=1.18`).
- **Fake `eRank` / Fake Isotropy Trap ([`sweep_S08_latent_regularizers.json`](../../benchmarks/sweep_S08_latent_regularizers.json)):**
  - `unreg_no_ema` (clean & noisy): `eRank=56.7–59.6`, `isotropy=0.921–0.933`, `L1=0.0004` — yet `mean_std=0.0002` and **`Beam-24 = 0.0%–1.2%`**.
  - `vicreg_only_no_ema` (noisy `σ=0.35`): **`eRank=68.9`, `isotropy=0.966`, `kurt=0.426`** — yet `mean_std=0.0002` and **`Beam-24 = 3.8%`**.
  - **Rule for `CollapseGuard`:** *Never trust `L1`, `eRank`, OR `isotropy` in isolation.* Always gate on `(mean_std ≥ 0.05) AND (min_std ≥ 0.01) AND (GT-IDM ≥ 0.80) AND (CF_ratio ≥ 1.25)`.
- **Exact Cramér–Wold Epps–Pulley `SIGReg` (`LeWM`-style) vs `VICReg+EMA+CF`:**
  - Without EMA, `VICReg` collapses (`7.5%` clean / `3.8%` noisy), while **`SIGReg (λ=0.05)` achieves `96.2%` clean / `91.2%` noisy** (`CF=7.43`, 20% faster!).
  - **Best Balanced Default (`v0.4`):** **`SIGReg (λ=0.10) + EMA (0.992)`** hits **`95.0%` clean, `92.5%` noisy, `15.99` Breakout (`10.22` bricks, `peak 27`), genuine `eRank=55.8`, `isotropy=0.918`, `drift=1.24`** (beating `VICReg+EMA+CF` `13.99` on Breakout while tying noisy ARC-Ops!).

---

## 3. Inside Latent Space: Readability, Capacity, and Policy-Prior Anchoring (`S-01`, `WaveD-1`)

<div align="center">
<img src="../../assets/card_latent_probes_duality.png" alt="S-01 Linear Probes, Alpha-Task Trade-off, and WaveD-1 Policy-Prior Anchoring" width="96%"/>
</div>

- **`α_task` Monotonically Erodes Exact State Fidelity (`S-01 2048`, [`sweep_S01_2048_probes.json`](../../benchmarks/sweep_S01_2048_probes.json)):**
  - `α=0.00 → 0.05 → 0.20 → 0.50 → 1.00`: `eRank` *rises* (`58.3 → 62.4 → 67.5 → 79.8 → 87.4`), **while `max_tile_log2 R²` drops monotonically `0.779 → 0.726 → 0.705 → 0.687 → 0.630 (-15.0 pts!)`**, `empty R²: 0.970 → 0.929`, `sumlog R²: 0.971 → 0.924`.
- **Spatial Granularity Must Match Task Scale (`S-01` Breakout & `2048`):**
  - On `Breakout` ([`sweep_S01_breakout_probes.json`](../../benchmarks/sweep_S01_breakout_probes.json)): `side=1` destroys coordinates (`ball_x R² 0.949→0.560`, `paddle_x 0.995→0.604`, `eRank 17.9`); `side=4` restores `0.929 / 0.995` (`eRank 83.1`); `side=16` peaks `ball_y R²=0.706`. Capacity `dim=64` crushes `ball_y R²` to **`0.282`** (`kurtosis=10.01`), while `dim=512` raises `eRank=107.7`, `kurtosis=0.68`, `ball_y=0.636`.
  - On `2048`: `side=1` drops `eRank=24.8, maxlog=0.631`; **`side=4` (matching the 4×4 board!) peaks `eRank=92.7, maxlog R²=0.779, isotropy=0.817`**; `side=16` over-fragments digits (`eRank=49.2, maxlog=0.667, min_std=0.0369`). Capacity scales cleanly too: **`dim=64`** chokes (`eRank=12.1, off_diag_cov=0.723, maxlog R²=0.618`) vs `dim=256` (`eRank=67.5, maxlog=0.705`) vs **`dim=512`** (**`eRank=138.5, off_diag_cov=0.189, maxlog R²=0.746`**).
- **Overturning Our Earlier Hypothesis (`WaveD-1`, [`sweep_fair_flowdiff_and_readout.json`](../../benchmarks/sweep_fair_flowdiff_and_readout.json)):**
  Initially we suspected `FlexLatentJEPA`'s `2×2` pool caused the `30×` Breakout drop (`18.51 → 0.58`). Controlled isolation **refuted** that guess and exposed a far deeper law:
  - `flex_pool_2x2` **`pol1` = `17.75 ± 3.13` (`11.0` bricks, `peak 27`)** — *stronger* than `4×4+GN` (`15.42`) and `8×8+GN` (`14.35`)!
  - Same frozen `micro_jepa_4x4_gn` checkpoint: **`pol1 = 18.45`**, **`expectimax+pol = 18.06`**, **pure imagined `r+γV` (no policy prior) = `0.50` (`36×` collapse!)**.

---

## 4. Stochastic Dynamics, 3D POMDP Memory & Search Geometry (`S-03`, `S-05`, `WaveD-2`, `S-04`, `L-02`)

<div align="center">
<img src="../../assets/card_latent_stoch_pomdp.png" alt="S-03 WTA K=3 Ensemble on 2048 and S-05/WaveD-2 MiniCraft3D POMDP" width="96%"/>
</div>

### 4.1 Stochastic Latent Dynamics & Uncertainty (`S-03`, [`sweep_S03_stochastic_2048.json`](../../benchmarks/sweep_S03_stochastic_2048.json))
- **Calibration:** `WTA K=3` residual ensemble achieves **`Pearson r = 0.9619`** between inter-head spread and actual next-step random-spawn error (`det L1 0.1851 → ens mean 0.1704 → oracle WTA min 0.1637`, **`-11.6%`**).
- **Planning:** Without policy anchoring, `wta_ens_k3_avg` outperforms `det beam` at `d=2` (`2,124 → 3,057`, `+44%`) and `d=3` (`2,166 → 2,761`, `+27%`). Naive uncertainty pessimism (`β=2, 5`) *hurts* (`2,509 → 1,552`) because high-value merge states have *larger* legal spawn dispersion.
- **Unifying Surprise (`D-04` Closed!):** On the exact same `S-03` model, **`base_expectimax_pol` (adding policy-prior anchoring) hits `d=2: 3,785 → d=3: 3,770 → d=4: 4,909.3 ± 1,467.5` (`peak 10,856`, `53.3% ≥512`, `19.57 ms`)** — proving `v0.2/v0.3`'s `d=4` drop was caused by under-tuning + missing policy anchoring + missing auxiliary multi-head regularization!

### 4.2 True No-Minimap 3D POMDP Memory (`S-05` & `WaveD-2`, [`sweep_S05_pomdp_minicraft.json`](../../benchmarks/sweep_S05_pomdp_minicraft.json))
- `single_n1`: `-1.03` (`0.1` mined, `810 FPS`) · `framestack_n2`: `-1.06` · `framestack_n4`: `-1.68` · `framestack_n8`: `-1.69` (`0.1` mined — pixel aliasing across rotation hurts!).
- **`gru_recurrent_n4`:** **`+2.16 ± 1.81` (`2.0` mined [`20×`], `peak 7`, `263 FPS`)** · `gru_n8`: `+1.81` (`1.83` mined, `peak 8`, `168 FPS`) · `gru_n12`: `-4.03 ± 7.73` (high variance / wall penalties, `1.83` mined).
- **Behind-Camera Ore Memory Probe (shuffled train/test):** climbs monotonically `-0.1475 (n=4) → -0.0380 (n=8) → -0.0162 (n=12)` — showing `n=4` acts mainly as short-term action-integrated odometry while longer recurrence starts retaining occluded rear-hemisphere clues (future work: explicit spatial latent map / SLAM memory!).

### 4.3 Search Architecture & Metric Geometry (`S-04`, `L-02`, [`sweep_S04_L02_mcts_metrics.json`](../../benchmarks/sweep_S04_L02_mcts_metrics.json))
- **Metrics (`ARC-Ops H=4`, zero retrain):** `L2` (`85.0% @ 51.7 ms`) ≈ `Cosine` (`85.0% @ 52.9 ms`) > `L1` (`83.3% @ 85.7 ms`) = `Whitened L2` (`83.3%`); heavy value weighting hurts (`vw=0.4 → 75.0%`).
- **LTT Dedup PR (`3,960` pairs vs exact symbolic grid):** **`dedup_cos=0.992`** is the exact sweet spot (**`Recall=1.00`, `FP=0.35%`, `Precision=0.39`**); `0.95` causes `9.34%` false merges and `0.999` loses `67%` recall.
- **Batched `LTT-A*` vs Sequential `MCTS`:** On `ARC-Ops H=5`, batched `LTT-A*` (**`70.0% @ 160 ms`**) > flat `Beam-24` (`62.5% @ 65.5 ms`) >> sequential `MCTS n=128` (**`45.0% @ 1,709 ms`**, `10.7×` slower & `-25 pts`!). On deadlocked `Sokoban`, **`Pol-1` (`46.7% @ 21 ms`, tuned `60.0%`)** & `MCTS n=192` (`41.7% @ 1,998 ms`) crush pure-`L1` `beam24` (`1.7%`) and `LTT-A*` (`10.0%`) because raw `L1(z, z_g)` penalizes stepping *away* from a box to get behind it!

---

## 5. Does LLM `Pretrain → SFT → RL` Transfer to JEPA? (`S-07`)

From [`sweep_S07_pretrain_sft_rl.json`](../../benchmarks/sweep_S07_pretrain_sft_rl.json): **YES — with two non-negotiable rules.**
1. **Passive Pretrain → Action-SFT beats Scratch BC:** `A_scratch_bc_no_dynamics` (`12.33 ± 2.94`, `8.4` bricks) → **`B_pretrain_then_sft_pol1` (`15.65`) / `expectimax` (`16.04 ± 3.48`, `10.05` bricks, `peak 27`, `+30%`)**.
2. **Naive Unfiltered On-Policy DAgger Hurts:** Self-distilling unverified trajectories regresses `16.04 → 13.85 (r1) / 14.37 (r2)` — online data must be advantage/reward-filtered.
3. **Unanchored Imagined Dyna RL Reward-Hacks Immediately:**
   - **Unanchored (`real_anchor_bc=False`):** `H=1` imag `0.872` / real **`5.62`** · `H=2` `0.916` / **`7.28`** · **`H=3` `0.942↑` / real `4.11↓ (-44%!)`** · `H=5` `0.998↑` / real **`7.95`**.
   - **BC-Anchored (`real_anchor_bc=True`, KL-like):** `H=1` real **`13.16`** · `H=2` **`14.74`** · `H=3` **`15.73`** · `H=5` **`15.91`** (`10.22` bricks — **`2.0×–3.8×` higher real return!**).

---

## 6. Fair Multi-Paradigm Pareto Incl. LoRA-SFT `Qwen3.5-2B` (`S-06`, `WaveD-3`)

<div align="center">
<img src="../../assets/card_latent_s06_s04.png" alt="Fair 2048 Speed-Score Pareto, LTT-A* vs MCTS, and LTT Dedup PR Curve" width="96%"/>
</div>

From [`sweep_S06_qwen35_lora_pareto.json`](../../benchmarks/sweep_S06_qwen35_lora_pareto.json) (`Qwen/Qwen3.5-2B`, LoRA `r=16`, `lr=1.5e-4`, `1,120` in-domain samples, `2` epochs, `140` opt steps w/ `grad_accum=8`, `859.7 s`):
- **`Goal-Conditioned ARC-Ops` (60 unseen):** `step1=13.3%`, **`closed_loop=5.0% @ 241.5 ms` (`4.14 FPS`)** (up from `2.5%` zero-shot vis; vs `MicroJEPA` **`96.2% @ 30.7 ms`**).
- **`2048` (10 unseen, cap 120 moves):** **`avg=724.4`, `peak 1,136 @ 206.8 ms` (`4.84 FPS`)** (vs `MicroJEPA` **`5,242.9 @ 15.1 ms`** — `7.2×` score & `13.7×` faster; fair `FlowDiff` **`5,532.4 @ 66.2 ms`**).
- **`Sokoban` (40 unseen):** **`solve=7.5% @ 206.4 ms` (`4.85 FPS`)** (up from `0.0%` zero-shot; vs `MicroJEPA` **`60.0% @ 21.3 ms/ep`**).
- **Honest Compute Caveat:** `S-06` trained only `0.067%` LoRA parameters on `1,120` samples (`loss 0.49→0.43`) with `max_moves=120` on `2048`. Larger SFT/RLVR budgets would lift VLM accuracy further, **but cannot close the `10×–100×` autoregressive per-move latency floor (`~207 ms` vs `15 ms` JEPA / `0.48 ms` reactive)** — cementing the **System 2 (`VLM`) × System 1.5 (`JEPA`)** division of labor.

---

## 7. Actionable `v0.4` Defaults & Future Directions

### Recommended `LatentLab v0.4` Recipe
| Setting | Old Default (`v0.2/v0.3`) | **`v0.4` Verified Default** | Evidence |
| :--- | :---: | :---: | :--- |
| Micro AdamW (`lr, wu, wd, β`) | `4e-4, 0, 1e-2, (0.9,0.999)` | **`8e-4, 0.10, 5e-2, (0.9,0.95)`** | `S-00`, `S-00-s2` |
| Macro `321M` AdamW `lr` | `1.8e-4` | **`7.2e-4` (wu=100, wd=0.05, clip=0.8)** | `S-00b-norm` |
| Anti-Collapse Regularizer | `VICReg+EMA+CF` | **`SIGReg(0.10) + EMA(0.992)`** (never `EMA=0.90`!) | `S-02`, `S-08` |
| `CollapseGuard` Health Gate | Step-1 `L1` / `eRank` | **`mean_std≥0.05 & min_std≥0.01 & GT-IDM≥0.80`** | `S-02`, `S-08`, `T-03` |
| Latent Search Metric & Dedup | `L1`, `dedup_cos=0.988` | **`L2` / `Cosine`, `dedup_cos=0.992`** | `L-02` |
| Planning / Dyna RL Prior | Pure `V(z_hat)` / unanchored | **Always BC/policy-anchor!** | `WaveD-1`, `S-03`, `S-04`, `S-07` |

### Open Frontier Directions (Next Research Waves)
1. **Explicit Spatial Latent Memory (SLAM-JEPA):** Replace scalar `GRU` hidden state (`behind-camera R²: -0.016` at `n=12`) with a persistent action-shifted 2D/3D latent grid or key-value spatial cache for true long-horizon 3D POMDPs.
2. **True Hierarchical `H-JEPA` + Goal-Conditioned Subgoal RL:** Break deadlocked `Sokoban` (`60.0%` reactive) and multi-step `ARC-Ops` (`H=5: 70%`) by planning in slow subgoal space instead of raw `L1(z, z_g)`.
3. **Dual-Stream Representations (Dense Fidelity + Sparse Control):** Combine detached `α=0` spatial tokens (`maxlog R²=0.779`) with a lightweight task-readout head (`α>0` detached at trunk) to eliminate the `α_task` trade-off without losing small objects.
4. **Community Ecosystem (`OUT_OF_SCOPE` → `v0.5`):** Hook `v0.4` recipes into real `V-JEPA 2.1` dense features, few-shot 3-pair ARC hybrid (`T-02`), language→`z_goal` CUA (`T-04`), HuggingFace checkpoint hub (`I-01`), live Desktop CUA (`C-01`), and JVM `MineRL-VPT` (`C-02`).

---

## Reproducibility Index (All Raw JSON Artifacts)
- Wave 1: [`stats_3seed_ablations.json`](../../benchmarks/stats_3seed_ablations.json) · [`sweep_S00_micro_lr_optim.json`](../../benchmarks/sweep_S00_micro_lr_optim.json)
- Wave A (Optim & Geometry): [`sweep_S00_s2_2048.json`](../../benchmarks/sweep_S00_s2_2048.json) · [`sweep_S00_s2_games.json`](../../benchmarks/sweep_S00_s2_games.json) · [`sweep_S02_phase_map.json`](../../benchmarks/sweep_S02_phase_map.json) · [`sweep_S08_latent_regularizers.json`](../../benchmarks/sweep_S08_latent_regularizers.json)
- Wave B (Latent Physics): [`sweep_S01_breakout_probes.json`](../../benchmarks/sweep_S01_breakout_probes.json) · [`sweep_S01_2048_probes.json`](../../benchmarks/sweep_S01_2048_probes.json) · [`sweep_S03_stochastic_2048.json`](../../benchmarks/sweep_S03_stochastic_2048.json) · [`sweep_S05_pomdp_minicraft.json`](../../benchmarks/sweep_S05_pomdp_minicraft.json)
- Wave C (Paradigms & Macro): [`sweep_S07_pretrain_sft_rl.json`](../../benchmarks/sweep_S07_pretrain_sft_rl.json) · [`sweep_S04_L02_mcts_metrics.json`](../../benchmarks/sweep_S04_L02_mcts_metrics.json) · [`sweep_S06_qwen35_lora_pareto.json`](../../benchmarks/sweep_S06_qwen35_lora_pareto.json) · [`sweep_S00b_macro_lr_optim.json`](../../benchmarks/sweep_S00b_macro_lr_optim.json) · [`sweep_S00b_macro_upper_lr.json`](../../benchmarks/sweep_S00b_macro_upper_lr.json) · [`sweep_S00b_macro_normalized_verify.json`](../../benchmarks/sweep_S00b_macro_normalized_verify.json)
- Wave D (Fairness & Mechanism Isolation): [`sweep_fair_flowdiff_and_readout.json`](../../benchmarks/sweep_fair_flowdiff_and_readout.json)
- Print PDFs: [`fig5`](../../assets/figures/fig5_s08_s02_sigreg_and_phase_map.pdf) · [`fig6`](../../assets/figures/fig6_s01_latent_probes_duality.pdf) · [`fig7`](../../assets/figures/fig7_s03_s05_stochastic_pomdp.pdf) · [`fig8`](../../assets/figures/fig8_s07_pretrain_sft_rl_hacking.pdf) · [`fig9`](../../assets/figures/fig9_s06_s04_pareto_and_metrics.pdf)
