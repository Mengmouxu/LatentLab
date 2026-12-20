# `scripts/` — CLI、主图渲染与历史实验复现归档

> 如果你是新读者或开发者，**优先阅读顶层 [`examples/`](../examples/README.md)** 里的 4 个百行单文件示例（首推 `00_fleet512_parallel_anchor.py`）。

本目录仅保留 3 块清晰职责：

1. **[`run_latent_journey.py`](run_latent_journey.py)** — 统一命令行入口（等价于 `nanolatent` / `latent-journey`），一键列出全部 24 个对比算法、14 个诊断环境与核心结论（`--list --summary` / `--smoke-all`）。
2. **[`figures/render_clean_summary_charts.py`](figures/render_clean_summary_charts.py)** — 渲染主文档与博客使用的 3 张极简少字主图（`assets/fig_1..3_*.png`）。
3. **[`repro/`](repro/)** — 支撑 [`benchmarks/`](../benchmarks/) 中全部 **73 份原始实验 JSON** 的历史复现实验脚本归档（逐条对应关系见 [`docs/deep_dives/EXPERIMENT_LEDGER.md`](../docs/deep_dives/EXPERIMENT_LEDGER.md)）：
   - `repro/run_v12_nanolatent_fleet512_showdown.py`：`LiveDispatch-512` 旗舰 512 并发世界实验（`Qwen3.5-2B + 512× NanoLatent` vs `1.033B DiT` 流扩散策略/MPC vs `Qwen3.5-2B` 直控 + `512` Actor 潜空间强化学习）；
   - `repro/run_v11_jump_gated_gui_3seed.py`：界面离散跳变门控预测器与双模态点击保留 4 步规划 3-Seed 验证（`0.0% → 97.5% ± 3.5%`，跳变误差 `-28.4%`）；
   - `repro/run_v10_todo1_todo2_benchmarks.py`：双流编码器（`8×8` 接触网格 + `16×16` 二阶矩关键点）与 `< 3 ms` BF16 `CUDAGraph` 编译规划器 3-Seed 验证；
   - `repro/run_waveH_foundational_laws.py` & `run_waveH_mechanistic_discoveries.py`：3-Seed 安慰剂世界模型对照、干扰物方差劫持、混杂干预与表征拓扑；
   - `repro/run_waveG_ecosystem_hjepa_and_fewshot.py`：`LeWM`、`EB-JEPA`、`DINO-WM`、`0.13 ms` 安全护栏、双箱推箱子与 3-Pair ARC；
   - `repro/run_waveF_control_vs_rl_vs_jepa.py`：传统几何控制 vs 在线/离线强化学习 vs JEPA；
   - `repro/run_waveA..E_*.py`、`run_tiny_benchmarks.py`、`run_qwen35_*.py`、`train_ddp.py`：防坍塌相图、学习率扫描、数据配比与多域基线。
