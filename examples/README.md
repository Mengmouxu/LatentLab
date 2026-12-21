# `examples/` — 7 个百行单文件最小示例（`LatentLab`）

参考 `CleanRL` / Karpathy 极简风格，直接读下面 7 个百行单文件即可掌握 `LatentLab` 的核心实验结论、防坍缩算子库、并行规划器与扩展接口：

- **[`00_fleet512_parallel_anchor.py`](00_fleet512_parallel_anchor.py)** — **`512` 世界并行 JEPA 动力学求解器 + `512` Actor 潜空间想象强化学习**（`--quick` 5 秒跑通）。
- **[`01_compare_when_to_use_jepa.py`](01_compare_when_to_use_jepa.py)** — 对比传统几何控制（`< 4 ms`）与动作接地 JEPA 在干净控制与伪装干扰下的边界。
- **[`02_train_dual_stream_jepa.py`](02_train_dual_stream_jepa.py)** — 单文件训练双流空间关键点 JEPA 与 `CollapseGuard` 防假高秩坍塌检测。
- **[`03_sub3ms_cudagraph_planner.py`](03_sub3ms_cudagraph_planner.py)** — 单世界 Triton 编译 + BF16 `CUDAGraph` 将多步规划压至 **`2.90 ms/步`（`345 Hz`）**。
- **[`04_latentbench_leaderboard.py`](04_latentbench_leaderboard.py)** — 三级难度（`Toy / Simple / Hard`）统一排行榜与 10 行代码注册新任务/新求解器插件接口。
- **[`05_scale_1b_jepa_3stage_todo.py`](05_scale_1b_jepa_3stage_todo.py)** — **【参考代码 & 社区 TODO】`1.08B` 规模 Action-JEPA 类 LLM 三阶段训练骨架（`Stage 1 纯视频预训练` → `Stage 2 SFT + HA-CALI LoRA` → `Stage 3 KL 锚定 Latent-GRPO`）**。
- **[`06_anti_collapse_zoo_playground.py`](06_anti_collapse_zoo_playground.py)** — **15 组开源防坍缩与潜空间稳定化算子一键对比沙盒**（涵盖 `SimSiam`、`I-JEPA/V-JEPA 2 EMA`、`DINO`、`Barlow Twins`、`VICReg/EB-JEPA`、`W-MSE`、`MMCR`、`Align-Uniform`、`TD-MPC2 SimNorm`、`LeJEPA/LeWM SIGReg`、`SADL`、`MotionJEPA DISReg + C-SWM`、`HA-CALI`，并打印全部官方 GitHub 致谢仓库链接）。
