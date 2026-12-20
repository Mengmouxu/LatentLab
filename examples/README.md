# `examples/` — 3 个单文件可运行最小示例

参考 `CleanRL` / `LeRobot` 风格，如果你不想翻长实验脚本，直接读下面 3 个百行单文件就能看懂整个仓库的核心用法：

1. **[`01_compare_when_to_use_jepa.py`](01_compare_when_to_use_jepa.py)** — 对比零数据传统几何控制（`< 4 ms`）与动作接地 JEPA 在「干净推块」与「同色杂物推块」上的真实胜负（支持 `--quick` 5 秒跑通）。
2. **[`02_train_dual_stream_jepa.py`](02_train_dual_stream_jepa.py)** — 单文件从零训练「`8×8` 稠密接触网格 + `16×16` 二阶矩关键点」双流 JEPA，包含 `CollapseGuard` 假高秩坍塌检测与多颗粒清扫闭环测试。
3. **[`03_sub3ms_cudagraph_planner.py`](03_sub3ms_cudagraph_planner.py)** — 实测 Triton 全图编译 + BF16 `CUDAGraph` 把 `96 采样 × 6 步推演 + 安全护栏` 从 `~75 ms/步` 压缩到 **`< 3.0 ms/步`（`> 350 Hz`）**。
