<div align="center">
  <img src="assets/logo_nanolatent.png" alt="NanoLatent" width="460" />

  <p><b>极简、高吞吐的并行 JEPA 潜空间动力学求解器 —— 面向大模型协同、闭环策略与强化学习</b></p>

  <p>
    <a href="examples/00_fleet512_parallel_anchor.py"><b>512 世界并行示例</b></a> ·
    <a href="demo/index.html"><b>技术博客 &amp; 交互 Demo</b></a> ·
    <a href="docs/ROADMAP.md"><b>工程路线图 &amp; 待办</b></a> ·
    <a href="docs/RESULTS.md"><b>实验结果 &amp; 附录</b></a> ·
    <a href="README.md"><b>English</b></a>
  </p>
</div>

---

## 为什么做 `NanoLatent`？（探究 JEPA 的真实定位）

像素扩散模型（Diffusion）本质上是**高开销渲染器**（每步需 10–20 次迭代去噪），大语言模型（LLM/VLM）擅长**慢速语义与规则推理**，而 **JEPA 最不可替代的生态位，是夹在两者之间的「高速并行动力学求解器（Parallel Dynamics Solver & Planner）」**：

1. **天然适配 LLM 协同（System 2 × System 1.5）**：`2B` 多模态大模型只需在任务开始时把自然语言指令与安全禁令**编译一次**为紧凑约束张量；随后数百个并行 JEPA 实例在毫秒级推演上万条未来物理分支、剔除危险轨迹。
2. **比 Diffusion 更适合策略搜索与强化学习（RL）**：省去像素重建与多步 ODE 去噪后，单张 H200 即可在 **15.7 秒内完成 `512,000` 步带梯度的 `512` Actor 潜空间强化学习**（把零步策略从 `90.6%` 推至 **`100.0%`**，比 `1.03B DiT Diffusion` 快 **`86×`**）。
3. **真正的瓶颈在两层工程基建**：裸跑极简开源 JEPA（如两项损失 `LeWM` + Python 循环）往往拿低分且吃不满显卡。`NanoLatent` 把跑通 JEPA 所需的**训练稳定栈**（防假高秩坍塌 `CollapseGuard`、策略可信域锚定、双流接触+关键点、界面跳变门控）与**批量并行推演核**（`BatchedFleetJEPAPlanner`：Triton 编译 + BF16 `CUDAGraph`）浓缩成了几百行干净可读的 PyTorch 代码。

---

## 旗舰实验：`512` 世界并发实时调度（vs `1.03B Diffusion` & `2B VLM`）

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="512-World Showdown" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="LiveDispatch-512 Concurrent Worlds" width="100%" />
</p>

在 `LiveDispatch-512`（4 类物理与界面控制场景 × 128 个并发世界 = **512 个含自然语言突发安全禁令的实时任务**，锁死每场景 `18,000` 步离线数据，`4× H200` 实测）上：

| 方案（同离线预算，零碰撞训练） | 512 世界平均成功率 | 突发禁区碰撞率 | 512 世界单步耗时 (`4× H200`) | 核心瓶颈 / 胜出原因 |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3.5-2B` 端到端直控** *(2.2B VLM)* | `0.0%` | `100.0%` *(盲区)* | `4,351 ms` | 读得懂英文禁令，但文本 Token 算不出连续多步接触与盲区车速。 |
| **裸跑极简 JEPA** *(`LeWM` + Python 循环)* | `9.4%` | `40.6%` *(弹窗陷阱)* | `1,884 ms` | 欧氏直线距离卡死多阶段锁扣/墙壁；Python 串行循环饿死 GPU。 |
| **`1.03B DiT Diffusion` 多步 MPC** | `24.2%` | `12.5%` | `21,563 ms` *(21.6 秒)* | 每控制步需跑数十万次十亿参数去噪前向，并行算力墙慢 **`401×`**。 |
| **`1.03B DiT Diffusion` 10 步策略** | `32.2%` | `13.3%` | `410 ms` | 开环动作块克隆无法在测试时根据新语言禁令做反事实绕行。 |
| **`Qwen3.5-2B` + `512× NanoLatent`** | **`83.4%`** *(门闩/GUI `100%`)* | **`3.9%`** *(无规则时 `60.2%`)* | **`53.8 ms`** *(`0.105 ms`/世界)* | **LLM 一次编译规则 + 单次 `CUDAGraph` 并行推演 `98,304` 步（快 `401×`，峰值 `1.96M` 步/秒）。** |

---

## 30 秒上手

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

# 5 秒跑通并行 JEPA 动力学求解器 + 潜空间强化学习最小示例（去掉 --quick 跑完整 512 世界）
python examples/00_fleet512_parallel_anchor.py --quick

# 查看全部 24 个对比基线与 14 个环境套件（含 2048 / ARC / Sokoban 等基础探针附录）
nanolatent --list --summary
```

---

## 仓库极简导览

- **[`nanolatent/`](nanolatent/__init__.py) & [`latentlab/models/fleet_parallel.py`](latentlab/models/fleet_parallel.py)** — 核心并行求解器 `BatchedFleetJEPAPlanner`、`1.03B DiT` 流扩散基线与 `512` Actor 潜空间强化学习。
- **[`examples/`](examples/README.md)** — **4 个百行单文件可运行脚本**（`00` 旗舰 512 世界并行求解、`01` 传统控制 vs JEPA、`02` 双流关键点编码、`03` 单世界 `2.90 ms` 静态图规划）。
- **[`docs/RESULTS.md`](docs/RESULTS.md)** — 完整工程训练配方图（为什么裸跑 JEPA 失败、如何稳定训练与加速）+ 可折叠细分表与小游戏探针附录（溯源至 `benchmarks/` 下全部 **73 份原始 JSON**）。
- **[`docs/ROADMAP.md`](docs/ROADMAP.md)** — 一眼看清 `[x]` 已落地模块与 `[ ]` 剩余社区认领待办（附修改文件与验收标准）。

## License

Apache-2.0.
