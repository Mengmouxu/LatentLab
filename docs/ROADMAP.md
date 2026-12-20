# `NanoLatent` 工程路线图：干了什么 & 接下来干什么

> 返回 **[中文首页](../README_ZH.md)** · **[4 个百行单文件示例](../examples/README.md)** · **[实验结果与附录](RESULTS.md)** · **[网页待办看板](../demo/collaborator_board.html)**

---

## 一、已经落地的核心代码模块（`[x]` 14/14 测试通过）

- [x] **`512+` 世界批量并行动力学求解器与潜空间 RL** — [`latentlab/models/fleet_parallel.py`](../latentlab/models/fleet_parallel.py)、[`examples/00_fleet512_parallel_anchor.py`](../examples/00_fleet512_parallel_anchor.py)
  - `BatchedFleetJEPAPlanner`：将 `W=512..2,048` 个并发世界 × `32` 条采样轨迹 × `6` 步推演 + 逐世界语言编译安全护栏融合为单次 BF16 `CUDAGraph` 张量核（`4× H200` 上 512 世界仅 **`53.8 ms/步`**，比 `1.03B DiT Diffusion MPC` 快 **`401×`**，峰值吞吐 **`1.96M` 想象步/秒**）。
  - `train_fleet_imagined_rl`：`512` Actor 潜空间带梯度策略优化，`15.7 秒` 跑完 `512,000` 想象步（零步策略 `90.6% → 100.0%`，比 `1.03B DiT` 快 **`86×`**）。
- [x] **`1.03B DiT` 流扩散与 `Qwen3.5-2B` 公平对比基线（共 24 个基线）** — [`latentlab/models/fleet_parallel.py`](../latentlab/models/fleet_parallel.py)、[`latentlab/models/unified_baselines.py`](../latentlab/models/unified_baselines.py)
  - 包含 10.3 亿参数 `AdaLN-Zero DiT`（同时支持 10 步动作块策略与多步世界模型 MPC）、`Qwen3.5-2B` 语义规则编译器与直控基线、开源极简 `LeWM`/`EB-JEPA`/`DINO-WM`、传统控制与在线/离线 RL。
- [x] **JEPA 稳定训练四件套** — [`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)、[`latentlab/models/foundational_laws.py`](../latentlab/models/foundational_laws.py)
  - `CollapseGuard` 防假高秩坍塌 + 策略可信域锚定（二段门闩 `0% → 92.2%–100%`）；
  - `DualStreamSpatialKeypointJEPA` 双流 `8×8` 峰值接触 + `16×16` `SE(2)` 关键点（8 颗粒清扫 `8.9% → 44.4% ± 6.3%`）；
  - `discrete_jump_gate=True` 界面离散跳变门控（弹窗 GUI 4 步规划 `0% → 97.5%–100%`，`0%` 广告陷阱误触）；
  - `CUDAGraphSpatialCEMPlanner` 单世界编译规划（`69.4 ms → 2.90 ms / 345 Hz`）。

---

## 二、欢迎社区认领的下一步工程待办（`[ ]` 明确目标文件与验收线）

### 单卡可跑（单张 24GB+ 显卡 15 分钟一轮）

- [ ] **Todo 1 · 多 GPU 异步环境步进（EnvPool / GPU Vectorized Physics）对接 `BatchedFleetJEPAPlanner`**
  - **现状痛点**：目前 `512` 世界的模型推演核仅需 `53.8 ms`，但 Python 端 CPU 环境 `step()` 循环仍占额外开销。
  - **要改的文件**：[`latentlab/models/fleet_parallel.py`](../latentlab/models/fleet_parallel.py)、[`latentlab/envs/`](../latentlab/envs/__init__.py)
  - **验收标准**：把核心连续控制环境改写为纯 PyTorch GPU 张量环境，实现「观测→编码→512 世界规划→环境推进」全链路驻留显存，端到端闭环突破 `> 50 Hz`（512 世界）。

- [ ] **Todo 2 · 遮挡路口随机多模态分支预测 + 堵路全局拓扑绕行**
  - **现状痛点**：桥下盲区会车（`66.4%`）在确定性单均值预测下会把“快车/慢车”平均化；走廊彻底封死时局部采样无法跨越非凸鞍点。
  - **要改的文件**：[`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)、[`latentlab/models/fleet_parallel.py`](../latentlab/models/fleet_parallel.py)
  - **验收标准**：在 `BatchedFleetJEPAPlanner` 中引入 `K=3` 多假设分支风险推演与粗粒度潜空间航点图，`LiveDispatch-512` 四场景平均成功率从 `83.4%` 提升至 `> 92%`。

### 多卡生态扩展（2–16 张卡）

- [ ] **Scale 1 · 预训练 `V-JEPA 2` / `DINOv2` 顶层 LoRA + `BatchedFleetJEPAPlanner` 并行微调**
- [ ] **Scale 2 · 接入 `ManiSkill3`（GPU 并行三维机械臂）与 `BrowserGym` 真实网页集群评测**

---

## 三、贡献与公平评测铁律（提交 PR 必读）

1. **锁死预算**：新方法必须与对比基线使用完全相同的数据步数（默认 `18,000` 步）与相同测试随机种子。
2. **禁止覆盖原始日志**：新实验写入 [`benchmarks/`](../benchmarks/) 下新的 `.json` 文件，并在 [`EXPERIMENT_LEDGER.md`](deep_dives/EXPERIMENT_LEDGER.md) 登记。
3. **提交前必跑（CPU 10 秒内通过）**：
   ```bash
   ruff check nanolatent/ latent_journey/ latentlab/ examples/ tests/ scripts/
   pytest -v tests/
   ```
