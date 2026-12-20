# `examples/` — 5 个百行单文件最小示例（`LatentBench`）

参考 `CleanRL` / Karpathy 极简风格，直接读下面 5 个百行单文件即可掌握 `LatentBench` 评测协议、4 条基线主线与社区扩展接口：

- **[`04_latentbench_leaderboard.py`](04_latentbench_leaderboard.py)** — **【评测总入口】一键输出四域（`CUA / Robo / Gaming / Grounding`）× 五维指标（`Acc / Speed / Efficiency / Robust / Overall`）排行榜、四条参考通过线，并演示如何用 10 行代码注册新社区任务或新 JEPA Trick**。
- **[`00_fleet512_parallel_anchor.py`](00_fleet512_parallel_anchor.py)** — **【基线 3：并行基建】`512` 世界并行 JEPA 动力学求解器 + `512` Actor 潜空间想象强化学习**（`--quick` 5 秒跑通）。
- **[`01_compare_when_to_use_jepa.py`](01_compare_when_to_use_jepa.py)** — 对比传统几何控制（`< 4 ms`）与动作接地 JEPA 在「干净推块」与「同色伪装杂物」上的边界。
- **[`02_train_dual_stream_jepa.py`](02_train_dual_stream_jepa.py)** — **【基线 1 & 4】单文件训练双流（`8×8` 峰值接触 + `16×16` `SE(2)` 关键点）JEPA 与 `CollapseGuard` 防假高秩坍塌检测**。
- **[`03_sub3ms_cudagraph_planner.py`](03_sub3ms_cudagraph_planner.py)** — 单世界 Triton 编译 + BF16 `CUDAGraph` 将 `96 采样 × 6 步 + 安全护栏` 压至 **`2.90 ms/步`（`345 Hz`）**。
