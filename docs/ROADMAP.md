# `LatentBench` 社区路线图：已验证基线 & 12 项开放共建待办

> 返回 **[中文首页](../README_ZH.md)** · **[5 个百行单文件示例](../examples/README.md)** · **[四域五维实验结果](RESULTS.md)** · **[网页交互待办看板](../demo/collaborator_board.html)**

`LatentBench` 的目标不是宣称“某一个固定模型已经终结世界模型”，而是建立一套**覆盖 `CUA / Robo / Gaming / Grounding` 四大领域与 `Acc / Speed / Efficiency / Robust / Overall` 五维指标的防 Toy、大样本（每基线 `1,440` 局 × 3 随机种子）公平评测基准**：
- 用 **`2B VLM` (`Qwen3.5-2B`)、`1B DiT Diffusion` (`1.03B`)、`传统控制/MPC`、`像素 RL`** 设为四条客观**参考通过线（Pass Lines）**；
- 我们先行调好并开源 **4 条初步基线结论**（① 基础搜参防坍塌、② 类 LLM 三阶段 `Pretrain → SFT → RL`、③ `512×` 并行推演基建、④ 可选 Trick 跨种子方差矩阵），把**真正未解的边界问题做成插件化社区 Todo**，欢迎所有人一起接入新任务、新训练范式与新思考。

---

## 一、已开源落地的评测底座与 4 条初步基线（`[x]` 15/15 测试通过）

- [x] **四域 × 五维统一评分与插件注册中心** — [`latentbench/scoreboard.py`](../latentbench/scoreboard.py)、[`examples/04_latentbench_leaderboard.py`](../examples/04_latentbench_leaderboard.py)
  - 统一计算 `Acc (35%)`、`Speed (20%)`、`Efficiency (20%)`、`Robust (25%)` 与 `Overall (0–100)`，提供 10 行代码注册新环境（`register_benchmark_task`）与新求解器（`register_jepa_solver`）的扩展接口。
- [x] **四条跨范式参考通过线（Pass Lines）** — [`latentlab/models/unified_baselines.py`](../latentlab/models/unified_baselines.py)、[`latentlab/models/fleet_parallel.py`](../latentlab/models/fleet_parallel.py)
  - `2.21B Qwen3.5-2B`（零样本 + LoRA）、`1.03B DiT` 流扩散（10 步策略 + 世界模型 MPC）、零数据传统控制（`CV + PD/MPPI/KF+MPC/A*`）、无模型/离线像素 RL（`PPO-100k / DrQ-SAC-80k / IQL`），以及 `384px` 真实数据集锚点（`LIBERO`、`ViZDoom`、`Mind2Web+AndroidControl`）。
- [x] **四条 JEPA 初步结论基线代码** — [`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)、[`latentlab/models/foundational_laws.py`](../latentlab/models/foundational_laws.py)
  1. **基础训练与搜参基线**：`lr=8e-4, 10% warmup, EMA=0.992, SIGReg(0.10)` + `CollapseGuard` 防假高秩坍塌 + `30:70` 专家/探索混合配比；
  2. **模仿 LLM 三阶段训练基线**：`Stage 1 无标签/游走预训练` → `Stage 2 示范指令微调 (SFT)` → `Stage 3 KL/L2 可信域锚定潜空间 RL`（复现无锚定 RL 钻模型漏洞崩盘 vs 有锚定稳定提分）；
  3. **并行推理与批量 RL 基线**：单世界 `< 3 ms` `CUDAGraphSpatialCEMPlanner` + `512` 并发世界 `BatchedFleetJEPAPlanner`（`4× H200` 上比 `1.03B DiT MPC` 快 `401×`）；
  4. **可选 Trick 方差矩阵**：`Jump-Gate`（界面跳变）、`Dual-Stream 8×8+16×16 SE(2)`（多颗粒与旋转角）、`HA-CALI`（抗同色干扰）、`LTT + WTA`（死锁去重与随机分支）。

---

## 二、欢迎社区认领的 12 项开放共建 Todo（`[ ]` 四大方向）

### Track A · 扩展 `LatentBench` 真实场景与防 Toy 评测集（调用 `register_benchmark_task`）

- [ ] **`TODO-A1 [CUA]` 接入 `BrowserGym` / `OSWorld` 真实多标签网页与桌面虚拟机闭环**
  - **入口文件**：[`latentbench/scoreboard.py`](../latentbench/scoreboard.py)、[`latentlab/envs/scroll_modal_gui.py`](../latentlab/envs/scroll_modal_gui.py)
  - **目标**：在真实 DOM + 截图混合环境中评测离散跳变门控 JEPA 的多步跨页面规划与延迟收益。
- [ ] **`TODO-A2 [Robo]` 接入 GPU 并行 `ManiSkill3` / `MuJoCo Warp` 三维接触与柔性操作**
  - **入口文件**：[`latentlab/models/foundational_laws.py`](../latentlab/models/foundational_laws.py)
  - **目标**：将双流 `SE(2)` 二阶矩关键点扩展至三维 `SE(3)` 6-DoF 机械臂装配与多物体推扫（每组 `N ≥ 200` 局 × 3 Seeds）。
- [ ] **`TODO-A3 [Gaming]` 接入长程 `Crafter` / `MineRL` 科技树与多智能体博弈 POMDP**
  - **入口文件**：[`latentlab/envs/minicraft3d.py`](../latentlab/envs/minicraft3d.py)、[`latentlab/models/micro_jepa.py`](../latentlab/models/micro_jepa.py)
  - **目标**：评测 `> 500` 步跨时间尺度分层子目标与三维空间外部记忆。
- [ ] **`TODO-A4 [Grounding]` 开放式自然语言时空约束编译集 + 反事实物理直觉（IntPhys-2 VoE）套件**
  - **入口文件**：[`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)（`OpenJevConstraintJudge`）
  - **目标**：构建 200+ 条组合自然语言安全禁令，测试 `2B LLM → 0.13 ms 潜空间张量护栏` 的零样本泛化率。

### Track B · 深化「类 LLM 三阶段 JEPA 训练」（`Pretrain → SFT → RL`）

- [ ] **`TODO-B1` 大规模无动作纯视频预训练（`>95%` 纯视频 + `<5%` 动作预热伪标签）缩放律**
  - **核心问题**：动作标注比例最低降到多少时，`do(a)` 干预因果可控性会出现相变坍塌？
- [ ] **`TODO-B2` 潜空间 `Latent-GRPO / DPO` 轨迹偏好对齐（替代标量 Reward Head）**
  - **核心问题**：模仿 DeepSeek-R1 / RLHF，用成组想象轨迹相对排序 + 自适应 KL 退火能否进一步降低 Stage-3 RL 的跨种子方差？
- [ ] **`TODO-B3` 在线数据回流校准（Iterative World-Model Calibration）**
  - **核心问题**：当 Stage-3 策略探索出 SFT 未覆盖的新状态区域时，如何用最小在线交互修补世界模型幻觉？

### Track C · 并行推理与全 GPU 异步系统基建

- [ ] **`TODO-C1` 纯 PyTorch/Triton 张量物理环境直连 `BatchedFleetJEPAPlanner`**
  - **入口文件**：[`latentlab/models/fleet_parallel.py`](../latentlab/models/fleet_parallel.py)
  - **目标**：消除 Python `env.step()` 的 CPU↔GPU 往返，让 512 并发世界端到端闭环突破 `> 100 Hz`。
- [ ] **`TODO-C2` 连续动作空间静态图 MCTS / 投机树搜索（Speculative Latent Tree Kernel）**
  - **目标**：在固定显存 `CUDAGraph` 内融合 `LTT` 状态置换去重与连续动作分支剪枝。
- [ ] **`TODO-C3` 双频异步运行时：`5 Hz` VLM 慢思考调度器 × `345 Hz` 编译态 JEPA 快控制器**
  - **目标**：实现大模型后台异步刷新子目标与安全张量、前台 JEPA 零阻塞持续闭环控制。

### Track D · 可选 Trick 降方差与前沿架构探索（调用 `register_jepa_solver`）

- [ ] **`TODO-D1` 随机多模态潜空间流预测头（Latent Flow / `K`-Head `WTA`）消除遮挡期望模糊**
  - **目标**：解决桥下盲区会车中“快车/慢车均值化”问题，把盲区安全通行率与稳定性推至 `> 90% ± 2%`。
- [ ] **`TODO-D2` 预训练视觉基座（`V-JEPA 2` / `DINOv2`）+ 轻量因果投影微调（`LoRA + HA-CALI`）**
  - **目标**：同时兼顾预训练基座的高语义 UI 泛化（`95%`）与从头接地 JEPA 的抗同色干扰多体分辨力（消除 `73%` 干扰物方差劫持）。

---

## 三、如何提交新的基线、Trick 或评测任务？（3 步接入）

1. **注册模块**：参考 [`examples/04_latentbench_leaderboard.py`](../examples/04_latentbench_leaderboard.py) 调用 `register_benchmark_task` 或 `register_jepa_solver`。
2. **遵守防 Toy 评测铁律**：
   - 必须锁死与对应通过线相同的数据预算（默认每域 `18,000` 步），汇报 **至少 3 个独立随机种子（`42, 123, 2026`）、每域 `N ≥ 120` 局** 的 `mean ± std`；
   - 必须同时汇报 **五维指标（`Acc`, `Speed`, `Efficiency`, `Robust`, `Overall`）**，不得只挑单一最高分指标；
   - 原始日志保存为 [`benchmarks/`](../benchmarks/) 下新的 `.json` 文件（禁止覆盖历史 JSON），并在 [`EXPERIMENT_LEDGER.md`](deep_dives/EXPERIMENT_LEDGER.md) 登记。
3. **本地自检（10 秒内通过）**：
   ```bash
   ruff check latentbench/ nanolatent/ latent_journey/ latentlab/ examples/ tests/ scripts/
   pytest -v tests/
   latentbench --leaderboard
   ```
