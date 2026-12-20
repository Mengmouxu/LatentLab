<div align="center">
  <img src="assets/logo_latentbench.png" alt="LatentBench" width="470" />

  <p><b>面向 JEPA 世界模型的全流程、四领域 × 五维指标开源评测基准与社区实验台</b></p>

  <p>
    <a href="examples/04_latentbench_leaderboard.py"><b>五维排行榜 &amp; 插件 API</b></a> ·
    <a href="demo/index.html"><b>交互排行榜 &amp; 博客</b></a> ·
    <a href="docs/ROADMAP.md"><b>12 项社区开放 Todo</b></a> ·
    <a href="docs/RESULTS.md"><b>4 条基线实验手册</b></a> ·
    <a href="README.md"><b>English</b></a>
  </p>
</div>

<p align="center">
  <img src="assets/latentbench_8x8_showcase.gif" alt="LatentBench 8x8 Multi-Domain Parallel JEPA Rollouts" width="100%" />
</p>

---

## 为什么做 `LatentBench`？

现有世界模型评测要么停留在**几十局少样本 Toy 小游戏**，要么只看单步预测误差/`eRank`（极易被假高秩坍塌欺骗）。`LatentBench` 构建了一套**防 Toy、大样本（每基线 `1,440` 局闭环评测 × 3 随机种子 + `384px` 真实数据集锚点 `LIBERO` / `ViZDoom` / `Mind2Web+AC`）**的全流程基准：

- **四大评测领域（4 Pillars）**：**`CUA`**（桌面/网页弹窗控制）· **`Robo`**（多阶段锁扣、伪装接触推块与多颗粒清扫）· **`Gaming`**（推箱子不可逆死锁、随机 2048 与 3D 视野记忆）· **`Grounding`**（少样本 ARC 规则归纳、同色干扰状态 `R²`、`SE(2)` 角度接地与自然语言安全约束编译）。
- **五维统一指标（5 Metrics, `0–100`）**：**`Acc`**（准确率 `35%`）· **`Speed`**（实时与并行吞吐 `20%`）· **`Efficiency`**（样本效率与零碰撞安全 `20%`）· **`Robust`**（抗噪/伪装/跨物理泛化与安全合规 `25%`）· **`Overall`**（综合总分）。
- **四条跨流派参考通过线（Pass Lines）**：以 **`2B VLM` (`Qwen3.5-2B`)**、**`1.03B DiT Diffusion`**、**`传统控制/MPC`**、**`无模型/离线像素 RL`** 的最高综合分（**`59.9 / 100`**）作为客观守门线。

---

## 官方基线排行榜与 4 条初步实验结论（欢迎社区共建挑战）

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="LatentBench Overall Score & 5-Metric Profile" width="100%" />
</p>

| 类别 / 基线（锁死每域 1.8 万步预算, 3 Seeds × 1,440 局） | `CUA` | `Robo` | `Game` | `Grnd` | `Acc` | `Spd` | `Eff` | `Rob` | **`OVERALL` (±SD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **通过线 1 · `Pixel RL`** *(PPO-100k / DrQ-SAC / IQL)* | `26.2` | `24.5` | `38.4` | `8.0` | `24.3` | `85.5` | `11.6` | `25.2` | **`34.2`** *(±6.8)* |
| **通过线 2 · `Qwen3.5-2B`** *(2.21B VLM + LoRA)* | `42.5` | `5.0` | `14.0` | `38.8` | `25.1` | `34.6` | `71.7` | `62.4` | **`45.6`** *(±1.8)* |
| **通过线 3 · `1.03B DiT Diffusion`** *(Policy / MPC)* | `28.6` | `48.2` | `64.0` | `45.6` | `46.6` | `47.0` | `92.0` | `61.1` | **`59.4`** *(±3.4)* |
| **通过线 4 · `Classical CV + MPC`** *(PD / MPPI / A\*)* | `35.0` | `68.5` | `44.0` | `18.7` | `41.5` | `83.9` | `85.6` | `45.9` | **`59.9`** *(±0.9, **最高通过线**)* |
| **结论 1 · 基础搜参**：未调优 (`3e-4`) → **调优 Base JEPA (`8e-4 + SIGReg + EMA`)** | `100.0` | `64.6` | `21.2` | `62.8` | `62.1` | `80.2` | `100.0` | `86.7` | **`70.6 → 79.5`** *(±5.5)* |
| **结论 2 · 类 LLM 三阶段**：`Pretrain` (`46.7`) → `+SFT` (`79.5`) → **无锚定 RL vs `+KL 锚定 RL`** | `100.0` | `49.6` | `22.1` | `64.9` | `59.1` | `80.2` | `100.0` | **`88.2`** | **`62.1 (±14.3) → 78.8 (±7.9)`** |
| **结论 3 · 并行基建**：Python 循环 (`67.7`) → **`512×` 编译并行 JEPA + LLM 护栏** | **`100.0`** | `43.5` | **`26.2`** | **`64.9`** | `58.6` | **`99.0`** | **`100.0`** | `87.6` | **`82.2`** *(±8.8, **快 DiT 401×**)* |
| **结论 4 · 可选 Trick 方差**：无 EMA (`30.8`) → 缺模块 (`72.9 ±11.3`) → **全模块 JEPA** | **`100.0`** | `43.5` | **`26.2`** | `62.7` | `58.1` | **`99.0`** | **`100.0`** | `86.7` | **`81.8`** *(±9.1)* |

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="3-Stage JEPA Pipeline & 512-World Parallel Speed" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Optional Trick Stack & 3-Seed Variance" width="100%" />
</p>

### 四条初步结论速览（详见 [`docs/RESULTS.md`](docs/RESULTS.md)）
1. **基础训练搜参不能省**：默认参数（`lr=3e-4, EMA=0.95`）或去 EMA 极简损失（`Overall 30.8`）极易欠拟合或假高秩坍塌；`lr=8e-4, 10% warmup, EMA=0.992, SIGReg(0.10) + CollapseGuard` 直接将四域均分从 `46.3%` 拉升至 `62.1%`（`Overall 79.5`）。
2. **类 LLM `Pretrain → SFT → RL` 成立，但 Stage-3 必须加可信域锚定**：纯无标签预训练（`Overall 46.7`）过不了通过线；`SFT` 接地后跃升至 `79.5`；不加 KL/L2 约束的潜空间 RL 会钻模型误差漏洞刷分（掉至 `62.1`，跨种子方差暴增至 `±14.3%`），加锚定后取得最高抗噪鲁棒分（`Robust 88.2`，速度比 `1.03B DiT` 快 `86×`），同时也诚实暴露了精细接触操作下潜空间标量奖励的瓶颈（引出社区 `TODO-B2: Latent-GRPO/DPO`）。
3. **并行推理基建决定上限**：Triton + BF16 `CUDAGraph` 批量并行规划器（`BatchedFleetJEPAPlanner`）在 `4× H200` 上同时推进 **512 个并发世界仅需 `53.8 ms/步`**（比 `1.03B DiT MPC` 快 **`401×`**，比 `Qwen3.5-2B` 快 **`81×`**），将 `Speed` 推至 `99.0`、总分推至 **`82.2`**。
4. **模块化 Trick 显著降方差，但多步推演方差仍是开放富矿**：界面跳变门控（`Jump-Gate`）、双流 `SE(2)` 关键点、抗杂物 `HA-CALI` 与状态置换表（`LTT`）把总分从 `72.9 (±11.3)` 提升至 `81.8 (±9.1)`；如何把多步规划跨种子方差进一步压到零步 SFT 水平（`±5.5%` 以下）欢迎社区认领挑战！

---

## 30 秒上手 & 10 行代码贡献新任务/新 Trick

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

# 打印官方四域 × 五维排行榜与通过线，并演示注册新社区任务/新 JEPA 求解器
python examples/04_latentbench_leaderboard.py

# 5 秒跑通 512 世界并行 JEPA 求解器与潜空间强化学习冒烟示例
python examples/00_fleet512_parallel_anchor.py --quick
```

想加入共建？请直接查看 **[`docs/ROADMAP.md`（12 项开放社区 Todo 与接入指南）](docs/ROADMAP.md)**：
- **Track A（扩充真实场景）**：`BrowserGym/OSWorld` 网页闭环、`ManiSkill3` 三维接触、`Crafter/MineRL` 长程记忆、200+ 自然语言安全禁令集；
- **Track B（三阶段训练）**：`>95%` 纯视频预训练可控性相变、潜空间 `Latent-GRPO/DPO`、在线交互回流校准；
- **Track C & D（并行系统与低方差架构）**：纯 GPU 物理环境 `>100 Hz` 直连、双频异步 `5Hz VLM × 345Hz JEPA`、预训练 `V-JEPA 2 / DINOv2 + HA-CALI LoRA`。

## License

Apache-2.0.
