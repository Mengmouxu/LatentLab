# `examples/` — 4 个百行单文件最小示例（`NanoLatent`）

参考 Andrej Karpathy (`nanoGPT` / `llm.c`) 与 `CleanRL` 极简风格，直接读下面 4 个百行单文件就能看懂 `NanoLatent` 的核心用法：

0. **[`00_fleet512_parallel_anchor.py`](00_fleet512_parallel_anchor.py)** — **【旗舰锚点】`512` 世界并行 JEPA 动力学求解器 + `512` Actor 潜空间想象强化学习**（单次 BF16 `CUDAGraph` 并行推演 `98,304` 步动力学与语言编译安全护栏，`--quick` 5 秒跑通）。
1. **[`01_compare_when_to_use_jepa.py`](01_compare_when_to_use_jepa.py)** — 对比零数据传统几何控制（`< 4 ms`）与动作接地 JEPA 在「干净推块」与「同色杂物推块」上的真实边界。
2. **[`02_train_dual_stream_jepa.py`](02_train_dual_stream_jepa.py)** — 单文件从零训练「`8×8` 峰值接触 + `16×16` `SE(2)` 关键点」双流 JEPA 与 `CollapseGuard` 防坍塌检测。
3. **[`03_sub3ms_cudagraph_planner.py`](03_sub3ms_cudagraph_planner.py)** — 单世界 Triton 编译 + BF16 `CUDAGraph` 将 `96 采样 × 6 步 + 安全护栏` 压至 **`2.90 ms/步`（`345 Hz`）**。
