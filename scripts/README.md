# `scripts/` — CLI、主图渲染与历史实验复现归档

> 如果你是新读者或社区贡献者，**优先阅读顶层 [`examples/`](../examples/README.md)** 里的 5 个百行单文件示例（首推 `04_latentbench_leaderboard.py` 与 `00_fleet512_parallel_anchor.py`）。

本目录仅保留 3 块清晰职责：

1. **[`run_latent_journey.py`](run_latent_journey.py)** — 命令行入口（配合 `latentbench --leaderboard`），一键查看全部 24 个对比基线、14 个环境与四域五维排行榜。
2. **[`figures/render_clean_summary_charts.py`](figures/render_clean_summary_charts.py)** & **[`figures/render_nxn_showcase.py`](figures/render_nxn_showcase.py)** — 渲染主文档与排行榜使用的极简少字主图（`assets/fig_1..4_*.png`）以及 H200 实机 3D MuJoCo + 真实无头 Chromium + 3D POMDP 地牢 `8×8` 四域并行闭环动画与高清宣发视频包（`assets/latentbench_8x8_showcase.gif`、`assets/fig_0_nxn_grid_hero.png`）。
3. **[`repro/`](repro/)** — 支撑 [`benchmarks/`](../benchmarks/) 中全部 **75 份原始实验 JSON** 的历史复现实验脚本归档（逐条对应关系见 [`docs/deep_dives/EXPERIMENT_LEDGER.md`](../docs/deep_dives/EXPERIMENT_LEDGER.md)）：
   - `repro/run_v14_three_tier_sim_and_hard_suite.py` & `repro/run_v14_mujoco_3d_worker.py`：`LatentBench v1.4` 三级分层（`Toy` 隔离 / `Sim-Simple` / `Sim-Hard`）实机评测套件，覆盖真实 3D MuJoCo `7-DoF Franka Panda`（`Lift / Wipe / Door / Stack / PickPlaceBread` + 腕部相机画中画）、真实 Playwright 无头 Chromium 浏览器（`Deploy / Filter / IncidentConsole-Hard`）、3D 钥匙-铁门-岩浆-哨兵 POMDP 地牢、`3-Box 9×9` 死锁与 `Depth-5` 随机调色板 ARC；
   - `repro/run_v13_latentbench_4pillar_suite.py`：`LatentBench` 四大领域（`CUA / Robo / Gaming / Grounding`）× 四条基线主线（基础搜参、类 LLM 三阶段 `Pretrain→SFT→RL`、并行基建、可选 Trick 方差）大样本 3-Seed 全流程评测；
   - `repro/run_v12_nanolatent_fleet512_showdown.py`：`LiveDispatch-512` 旗舰 512 并发世界实验（`Qwen3.5-2B + 512× NanoLatent` vs `1.033B DiT` 流扩散策略/MPC vs `Qwen3.5-2B` 直控 + `512` Actor 潜空间强化学习）；
   - `repro/run_v11_jump_gated_gui_3seed.py`：界面离散跳变门控预测器与双模态点击保留 4 步规划 3-Seed 验证（`0.0% → 97.5% ± 3.5%`，跳变误差 `-28.4%`）；
   - `repro/run_v10_todo1_todo2_benchmarks.py`：双流编码器（`8×8` 接触网格 + `16×16` 二阶矩关键点）与 `< 3 ms` BF16 `CUDAGraph` 编译规划器 3-Seed 验证；
   - `repro/run_waveH_foundational_laws.py` & `run_waveH_mechanistic_discoveries.py`：3-Seed 安慰剂世界模型对照、干扰物方差劫持、混杂干预与表征拓扑；
   - `repro/run_waveG_ecosystem_hjepa_and_fewshot.py`：`LeWM`、`EB-JEPA`、`DINO-WM`、`0.13 ms` 安全护栏、双箱推箱子与 3-Pair ARC；
   - `repro/run_waveF_control_vs_rl_vs_jepa.py`：传统几何控制 vs 在线/离线强化学习 vs JEPA；
   - `repro/run_waveA..E_*.py`、`run_tiny_benchmarks.py`、`run_qwen35_*.py`、`train_ddp.py`：防坍塌相图、学习率扫描、数据配比与多域基线。
