<div align="center">

# Latent Journey

### *不刷 SOTA：在固定预算与公平对比下，通过 14 类有意义的控制与推理任务探明未来 JEPA 该怎么做*

**Charting How Future Action-Conditioned JEPA Should Be Built — Through Fixed-Budget, Fair Multi-Paradigm Probes Across Meaningful Control and Reasoning Tasks**

[![Tests](https://img.shields.io/badge/Local_Checks-ruff_0_%7C_pytest_11%2F11-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v0.8.0-1A73E8.svg)](pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-Fixed_Setting_%26_Fair_Eval-0B57D0.svg)](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

<br/>

**[English README](README.md) · [14 任务全景评估与开源 JEPA/Jev 横评](docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md) · [未来 TODO 与社区参与指南（核心）](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md) · [传统自控 vs RL vs JEPA](docs/CONTROL_VS_RL_VS_JEPA.md) · [场景探针与 Data Mix](docs/COMMUNITY_PROBES_AND_DATAMIX.md) · [潜空间科学报告](docs/LATENT_SPACE_SCIENCE_REPORT.md) · [协作总账本](docs/COLLABORATOR_SYNC.md) · [交互看板](demo/collaborator_board.html) · [可视化主页](demo/index.html)**

<br/>

<img src="assets/card_fair_regime_scorecard.png" alt="LatentLab Fair 6-Axis Paradigm Scorecard" width="94%"/>

*4× 本地 NVIDIA H200 (BF16) 受控四范式对比：`JEPA` vs `FlowDiff-WM` vs `VQ-AR GPT` vs 零样本 `Qwen3.5-2B` vs `Qwen3.5 × JEPA` 混合架构。*

</div>

---

## 为什么叫 **Latent Journey**？（不刷 SOTA，用固定 Setting 与有意义的任务给未来 JEPA 探路）

当前世界模型领域最大的痛点，是各家工作的数据配比、主干规模、测试种子与延迟口径互不对齐，“刷榜 SOTA”掩盖了算法真正的结构性缺陷。

**Latent Journey 的唯一准则：锁死数据预算、参数规模、评测种子与延迟/安全代价（Fixed-Setting & Fair Comparison），把动作条件 JEPA 放进 14 个各有明确物理/因果诊断意义的任务里，和传统自控、在线/离线 RL、Diffusion/AR、VLM (`Qwen3.5`) 以及主流开源 JEPA (`LeWM` / `EB-JEPA` / `DINO-WM` / `Open-Jev`) 同台硬碰硬——在这里，“干净地测出 JEPA 输在哪里、为什么输”，和测出它赢在哪里同等重要：**

1. **探明 JEPA 现在的真实生态位（它该干什么、不该干什么）**：传感器干净的高频反射控制直接用 `<0.5 ms` 传统自控或 `500 Hz` `PPO`；而在**同色伪装/漂移杂物抗干扰、零破坏离线安全学习、遮挡 POMDP 信念规划、双箱组合死锁搜索、以及 3-Pair Few-Shot 抽象规则归纳**上，潜空间并行推演与 VLM / RL 形成了清晰的互补闭环。
2. **探明未来 JEPA 需要怎么造（6 条明确的下一代技术路线）**：我们的 14 项探针直接把下一代 JEPA 的必修课暴露了出来——**① 对象槽/粒子图潜空间（解决 `GranularSweep` 多体集合模糊）、② 离散/混合随机残差预测器（解决桥下遮挡空间 patch 均值化模糊）、③ 混合离散-连续模态跳变推演（解决 GUI 弹窗跳变漂移）、④ 显式空间记忆 `SLAM-JEPA` + 全局拓扑重规划耦合（解决 `Open-Jev` 局部鞍点死胡同）、⑤ `<3 ms` 编译级 CUDA-Graph/Triton 潜空间搜索算子、⑥ 冻结/微调视觉基座与动作可控子空间（`HA-CALI`）的大规模协同**。
3. **低门槛社区共建协议（1 张消费级显卡即可参与，负结果一等公民）**：单机 `4× H200` 无法独立完成大规模预训练与真机/多 VM 扩容；社区既可以提交 40 行代码的**“专治各种不服”新诊断任务**，也可以在**锁死 `18k–20k` 样本同预算下测试新模块**，或接力多卡真实基准扩容（详见 [`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)）。

---

## 诚实口径与训练来源边界（`0% Full SFT`）

| 组件 | 定位角色 | 当前真实状态 | 训练来源 |
| :--- | :--- | :--- | :--- |
| **`3-Pair Few-Shot ARC 规则归纳`**（`G-04`，12 算子 DSL，**零接触 `test_output`**） | `v0.7` Few-Shot 规则归纳探针 | **已验证（`94.7% @ 27.5 ms`，`H=3` 混合 `88.0%`）** | `MicroJEPA` 跨样本一致性 + `Qwen3.5-2B` |
| **`GranularSweep` / `ArticulatedLatch` / `ScrollModalGUI`** | `v0.7` 多体颗粒、二阶机械锁与 4D 弹窗 GUI | **已验证**（横评 `LeWM`、`EB-JEPA`、冻结 `DINO-WM`、`Open-Jev`、传统自控与 RL） | `From Scratch` & `冻结 DINOv2 + Predictor` |
| **`Goal-Conditioned ARC-Ops`**（基于官方 `fchollet/ARC-AGI` 网格 + 12 算子） | 核心闭环探针 | **已验证**（给定 `z_goal` 搜算子，与 `G-04` Few-Shot 严格区分） | `100% From Scratch`（纯自监督动力学） |
| **`Push-T` / `Stateful GUI` / `Driving 遮挡` / `Two-Room`** | `v0.5` 真实场景连续控制与物理探针 | **已验证**（`CEM-L2`、`CALI` 抗干扰、`IntPhys 2 VoE`、三轴 Data Mix） | `100% From Scratch`（`ContinuousActionJEPA`） |
| **`2048` / `Sokoban` / `Snake` / `Breakout` / `MiniCraft3D`** | 核心闭环探针 | **已验证**（纯 `64×64` RGB 闭环评测） | `100% From Scratch`（自监督 + 离线 BC/V） |
| **`LIBERO` / `ViZDoom` / `Mind2Web+AC`**（`321.1M`, 384px） | 离线 Held-Out 探针 | **已验证（离线）**（1/3 步潜空间、IDM、Policy、KV-MPPI；**尚未接闭环模拟器 SR**） | `冻结 V-JEPA 2 主干 + 从头训 Predictor` |
| **`Qwen3.5-2B`** | VLM 对照基线 | **Zero-Shot & `S-06` LoRA-SFT 已测**（`r=16`, 1,120 样本, 2 epochs） | `Pretrained + LoRA-SFT` |
| **`桌面 CUA 实机驱动` / `真实 MineRL-VPT` / `OSWorld`** | 下游社区插件 Track | **接口 / Dry-run 已就绪**（无实机截屏与键鼠注入） | 社区认领待开发 |

---

## 核心文档与协作入口（置顶导航）

- **[`docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md`](docs/JEPA_CAPABILITIES_LIMITS_AND_ECOSYSTEM.md)**：**`v0.7` JEPA 到底能干什么、卡在哪，以及与开源 `LeWM` / `EB-JEPA` / `DINO-WM` / `Open-Jev (LeJudge)` / RL / 传统自控的 14 世界公平总评**（揭示“不坍塌 ≠ 欧氏 `L2` 规划凸景观”、`DINO-WM` 在结构化 GUI 的 `95%` 优势与多体碰撞颗粒的模糊短板、`Open-Jev` `0.126 ms / 576 态` 的“同流形时序避让 `100%` vs 跨流形拓扑堵路 `0%` 碰撞但需全局 `A*`”边界定律、遮挡路口空间 patch 模糊根因与 `HA-CALI + Open-Jev` 信念 `CEM` `100%` 零碰撞修复、双箱推箱子 `78% vs RL 0%`、以及零接触 `test_output` 的 3-Pair Few-Shot `ARC-AGI` `94.7% @ 27.5 ms`）
- **[`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)**：**`4× H200` 诚实算力边界、40 行扩展示例与社区 TODO 认领路线图（`SCALE-01`~`SCALE-06` & `PLUGIN-01`~`PLUGIN-04`）**（明确交代单机四卡能证伪算法规律但无法独立完成大规模视频主干预训练、`Open-X`/`ManiSkill3` 多机器人扩展、实时 `OSWorld`/`BrowserGym` 虚拟机集群、`Waymax` 多车博弈与 `<3 ms` 编译级 Triton/CUDA-Graph `CEM` 算子）
- **[`docs/CONTROL_VS_RL_VS_JEPA.md`](docs/CONTROL_VS_RL_VS_JEPA.md)**：**`v0.6` 传统自控（`PD / MPPI / APF / Grid-A* / Kalman+MPC / Template-FSM`）vs 强化学习（`PPO / GRU-PPO / DrQ-SAC / IQL / TD3+BC / DDQN`）vs JEPA 速度与准确率全量横评**（涵盖 `0.001 ms ~ 242 ms` 延迟谱、传统视觉在同色伪装下 `-67.5 pts` 崩盘、`JEPA+IQL` `0%→57.5% @ 470Hz` 证实纯标量奖励 RL 视觉表征饥饿、在线 RL 训练期 `135` 次 `[Delete]` 破坏点击与 `7,800` 次撞车，以及多智能体交通中 `CALI` 的外生障碍悖论）
- **[`docs/COMMUNITY_PROBES_AND_DATAMIX.md`](docs/COMMUNITY_PROBES_AND_DATAMIX.md)**：**`v0.5` 社区最关心的 5 类 JEPA 探针迁移 + 真实微缩场景 + 三大 Data Mix 定律**（`Push-T` 动态干扰 `CALI` 修复、闭环 GUI `3×3` 光标恒等捷径、高架桥遮挡恒常性 `IntPhys 2 VoE`、`100%` 窄专家 `-98.2%` 幻觉悬崖、`10%+90%` 无动作视频两阶段预热修复、多域视觉尺度霸权与正迁移）
- **[`docs/LATENT_SPACE_SCIENCE_REPORT.md`](docs/LATENT_SPACE_SCIENCE_REPORT.md)**：`v0.4` 15+ 组受控实验终极报告（优化大反转、公平调优 `FlowDiff` 复赛、`EMA=0.90` 死亡谷、假 `eRank` 陷阱、`SIGReg+EMA`、`36×` policy 锚定定律、`WTA K=3`、`GRU` POMDP、Dyna Reward Hacking、`Qwen3.5-2B` LoRA-SFT Pareto）
- **[`AGENTS.md`](AGENTS.md)**：给其他 Code Agent 的快速上手契约（唯一主定位、红线、验证命令、文件边界）
- **[`docs/JEPA_LINEAGE_AND_PARADIGM.md`](docs/JEPA_LINEAGE_AND_PARADIGM.md)**：`2023–2026` JEPA 脉络复盘（`I-JEPA` → `V-JEPA 2-AC` → `LeJEPA/SIGReg` → `LeWM` → `V-JEPA 2.1`）+ **LLM 的 `Pretrain → SFT → RL` 能否套用到 JEPA** 深度分析
- **[`docs/COLLABORATOR_SYNC.md`](docs/COLLABORATOR_SYNC.md)**：Agent-Ready 实验状态总表（`DONE` / `IN_PROGRESS` / `QUEUED` / `BLOCKED` / `OUT_OF_SCOPE` + `S-00`/`S-00b` LR 调优与 `S-01`~`S-08` 实验矩阵 + `D-01`~`D-12` 缺陷簿）
- **[`demo/collaborator_board.html`](demo/collaborator_board.html)**：浅色极简交互看板（按双方向筛选、新增缺陷/参数搜索/评论、一键导出 Markdown 或提 GitHub Issue）
- **[`docs/BESTPAPER_EVALUATION.md`](docs/BESTPAPER_EVALUATION.md)**：95% Bootstrap CI、6-Variant 留一反坍塌消融、多步交叉点、失败归因（80% 剪枝漏解）与噪声压测
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** / **[`docs/MINECRAFT_AND_GAMES_SDK.md`](docs/MINECRAFT_AND_GAMES_SDK.md)** / **[`CONTRIBUTING.md`](CONTRIBUTING.md)**

---

## 关键实测结论速览（原始日志均在 [`benchmarks/`](benchmarks/)）

- **并行搜索速度护城河：** `MicroJEPA` `64px B=128` 仅 **`3.25 ms`**；`Macro 321M` `384px B=128` 仅 **`40.4 ms`**（比同分辨率 8/50-step Diffusion 快 `3.8×–23.9×`）。
- **System 2 × System 1.5 互补：** `Qwen3.5-2B` 开放英文语义强（Mind2Web `85.0%`）但物理控制弱（ARC-Ops `2.5%`、Sokoban `0%`）；耦合 `MicroJEPA` 验证后英文+网格 ARC-Ops 从 **`32.5% → 92.5%`**。
- **反坍塌实锤：** 去 `VICReg+SIGReg` 掉 `-20.0 pts`，去 `EMA Target` 使 `eRank 14.5 → 4.1`，去 `Decoupled GT-IDM` 使 `Val GT-IDM` 跌 `-52.5 pts`（隐写水印作弊），且严重坍塌时 Step-1 L1 反而低 `2×–3×`。
- **`v0.4` 潜空间科学突破（[完整报告](docs/LATENT_SPACE_SCIENCE_REPORT.md)）：**
  - **优化大反转（双方公平调优）：** `MicroJEPA` 切至 `lr=8e-4, wu=0.10, wd=5e-2, β₂=0.95` 后 **`2048 d=3` `3,004 → 5,242.9`（`66.7% ≥512`, `15.1 ms`）**、**`Breakout` `18.51`**、**`Snake min_std 8.5×`**、**`Sokoban Pol-1` `60.0%`**；Macro `321M`（`lr=7.2e-4`）三域全涨（**`LIBERO g3 +9.1% → +12.6%`, `Mind2Web IDM 79.8% → 82.3%`**）。公平调优 **`FlowDiff-WM` (`lr=4e-4, wu=0.10`)** 也涨至 `5,532.4 @ 66.2 ms`（`40.0% ≥512`）——**双方 CI 内打平，但 `MicroJEPA` 快 `4.4×`**。
  - **两条新坍塌陷阱 + `SIGReg+EMA`：** `EMA=0.90` 构成全参数 **`0%` 死亡谷**；坍塌表征会出现**假 `eRank=57–69` / 假各向同性 `0.92–0.97`**（`mean_std=0.0002`）。**`SIGReg(0.10)+EMA(0.992)`** 是最佳均衡默认（Clean `95.0%` / Noisy `92.5%` / Breakout `15.99`）。
  - **统一锚定定律（`36×` 差距）：** 去掉 policy/BC 先验锚定，纯想象优化在 Breakout（`18.06 → 0.50`）、Sokoban（`60% → 0%`）、Dyna RL `H=3`（`15.73 → 4.11` 奖励黑客）全面失效；`2048` 加上 policy 锚定后 **`d=4` 冲至 `4,909.3`（峰值 `10,856`）**。
  - **公平 `Qwen3.5-2B` LoRA-SFT (`S-06`) & 3D POMDP：** LoRA-SFT（`1,120` 样本）仅得 ARC `5.0%` / 2048 `724.4` / Sokoban `7.5%`（`206–242 ms/step`）；无小地图 `MiniCraft3D` 上 **`GRU n=4` 挖矿提升 `20×`（`+2.16` vs `FrameStack -1.69`）**。
- **诚实局限与单机 `4× H200` 扩容边界（急需社区协同）：** 单节点四张 H200 足以跑清 14 个受控闭环探针与数据配比/反坍塌定律，但**无法独立 Scale 到百万小时动作视频编码器预训练（`SCALE-01`）、`Open-X / ManiSkill3` 多本体真机/仿真集群（`SCALE-02`）、1080p `OSWorld / BrowserGym` 虚拟机并发闭环（`SCALE-03`）、多车博弈 `Waymax`（`SCALE-04`）、开放原语全量 `ARC-AGI-2`（`SCALE-05`）以及 `<3 ms` (`>330 Hz`) CUDA-Graph/Triton 融合 `CEM` 内核（`SCALE-06`）**。详见 [`docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md`](docs/DEVELOPER_GUIDE_AND_COMMUNITY_ROADMAP.md)。

---

## 快速上手与 CI 验证

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab
pip install -e ".[dev,bench]"

# 与 docs/ci-template.yml 完全一致的检查（开启 GitHub Actions 需将其放入 .github/workflows/ci.yml）
ruff check latentlab/ tests/
pytest -v tests/

# 单卡微探针复现（<4 GB VRAM）
python scripts/run_tiny_benchmarks.py --task arc
python scripts/run_bestpaper_ablations.py --group A
python scripts/run_bestpaper_ablations.py --group B
python scripts/run_v03_innovations.py --mode innovations
python scripts/run_v03_innovations.py --mode minicraft
python scripts/run_v03_innovations.py --mode snake
python scripts/run_v03_innovations.py --mode breakout
```

完整开源协议见 [Apache License 2.0](LICENSE)。
