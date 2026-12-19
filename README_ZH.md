<div align="center">

# Latent Journey

### *不刷 SOTA：在固定预算与公平对比下，用 14 类诊断任务收敛回答两个问题——`Why JEPA?` 与 `What JEPA?`*

**合并 7 大范式共 19 个基线算法（传统自控、在线/离线 RL、Diffusion/AR、`Qwen3.5`、`LeWM`、`EB-JEPA`、冻结 `DINO-WM`、`Open-Jev` 与 `H-JEPA + HA-CALI`），用同预算胜负与负结果共同给下一代潜空间世界模型探路。**

[![Tests](https://img.shields.io/badge/Checks-ruff_0_%7C_pytest_11%2F11-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v0.8.0-1A73E8.svg)](pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-Fixed_Setting_%26_Fair_Baselines-0B57D0.svg)](docs/DEVELOPER_GUIDE.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

<br/>

**[English README](README.md) · [核心结论与下一代路线图](docs/WHY_JEPA_AND_WHAT_JEPA.md) · [开发者与四锁公平协议](docs/DEVELOPER_GUIDE.md) · [64 份实验溯源账本](docs/deep_dives/EXPERIMENT_LEDGER.md) · [可视化主页](demo/index.html) · [路线图看板](demo/collaborator_board.html)**

<br/>

<img src="assets/card_hero_why_and_what_jepa.png" alt="Latent Journey: Why JEPA & What JEPA 统一合成总表" width="98%"/>

</div>

---

## 两大核心问题与九条初步结论（欢迎社区证伪与讨论）

> 7 大门派合并总表与全部 64 份 JSON 证据链见 **[`docs/WHY_JEPA_AND_WHAT_JEPA.md`](docs/WHY_JEPA_AND_WHAT_JEPA.md)**

### 问题一：`Why JEPA?`（传统自控、RL、VLM 都在牌桌上，为什么还需要 JEPA？）

<div align="center">
<img src="assets/card_v06_speed_accuracy_pareto.png" alt="传统自控 vs RL vs JEPA 速度与准确率帕累托" width="95%"/>
</div>

1. **别在画面干净的 `<1 ms` 快反射任务上硬套世界模型：** 干净 `Push-T`（`CV+MPPI 70.0% @ 3.7 ms`）、干净跟车（`CV+KF+MPC 100% @ 0.27 ms`）和 `Breakout`（`CV+PD 12.28 @ 0.09 ms`、`PPO-100k 12.43 @ 1.9 ms`）上，传统自控与廉价仿真 RL 又快又准。
2. **不可替代生态位 A · 视觉伪装杂波下的零碰撞离线学习：** 在线 RL 训练期在路口撞车 `7,800` 次、在 GUI 误触 `90–135` 次恶意广告/删除键；传统视觉遇同色伪装直接崩盘（`Push-T` `70% → 2.5%`；多颗粒清扫 `35% → 0%`）。仅靠 **`1.8 万–2 万` 步离线混合数据（训练期 `0` 事故）**，`HA-CALI JEPA` 稳住 **`52.5%`（传统视觉的 `21×`）** 与 **`39.4%` 零衰减颗粒入仓率（`7.4×`）**。
3. **不可替代生态位 B · 毫秒级并行搜索解开死锁与 Few-Shot 规则归纳：** 单次 batch 推演 `128` 条未来仅 **`3.25 ms`**（比 `FlowDiff` / `VQ-AR` 快 `4.4×–34×`），在 **50 个未见双箱 `Sokoban` 上拿 `78.0% @ 14.5 ms`**（`PPO-80k` / `DDQN-60k` 全 `0%`）；在**零接触 `test_output` 的 3-Pair Few-Shot `ARC-AGI`（`12-op DSL`）** 上 **`27.5 ms/题` 达 `94.7%`**（比 `Qwen3.5-2B` 快 `111×`，`H=3` 深层组合 `Qwen3.5 × JEPA` 达 **`88.0%`**）。
4. **不可替代生态位 C · 治好小样本离线 RL 的“表征饥饿”并做 VLM 物理验算器：** `2 万` 步纯像素离线 `IQL` 在 `Two-Room` 得 `0.0%`；**冻结 JEPA 编码器接 `Latent-IQL` 仅训 `10.3 秒` 即飙升至 `57.5% @ 2.13 ms (470 Hz)`**。

---

### 问题二：`What JEPA?`（`~75%` 是打开方式错了，`~25%` 才是下一代架构真硬伤）

<div align="center">
<img src="assets/card_v07_open_jepa_ecosystem.png" alt="开源 JEPA 生态同台对决" width="95%"/>
<br/><br/>
<img src="assets/card_v07_open_jev_and_hacali.png" alt="Open-Jev 0.13ms 约束面与遮挡信念 CEM" width="95%"/>
</div>

5. **不坍塌 ≠ 能规划（极简两项 `LeWM` / `EB-JEPA` 在非凸任务全 `0.0%`）：** `CollapseGuard` 实锤无 EMA 的开源 `LeWM` (`SIGReg`) 与 `EB-JEPA` (`VICReg`) 完全未坍塌（`eRank = 22.7–147.5`），但靠纯欧氏距离 `||z - z_goal||_2` 在颗粒清扫、二阶门闩、隔墙绕门、4D 弹窗 GUI 上**全部 `0.0%`**——凡需“先绕后/先拨销/先关弹窗”的非单调任务，直线潜空间距离必死。
6. **`~75%` 的“JEPA 控制失效”只是没绑可信域锚定（与 LLM RLHF 的 `KL` 锁完全同构）：** 把潜空间局部流形当全局真模拟器裸搜，3 步内必出奖励黑客（真实分跌 `3.8×` 到 `4.11`）。**加上策略先验可信域锚定（Policy-Prior Trust Region）后**：*同一个* `MicroJEPA` 随想象深度 `H=1→5` 真实分单调递增（`13.16 → 15.91`）；*同一个* 冻结 `DINO-WM` 在 4D 弹窗 GUI 上从 **`0.0%` 直接翻到 `95.0%`**、门闩从 **`27.5%` 翻到 `100.0%`**！
7. **冻结 `DINOv2` vs 从头动作接地 JEPA 胜负五五开：** `DINO-WM + Policy-CEM` 赢下高语义结构化 UI（`95.0%` vs `72.5%`），但在**多颗粒碰撞 + 杂物**上把小圆盘糊成一团（入仓率 `17.2%` vs `H-JEPA` `39.4%`），且比 0-step `H-JEPA` 慢 **`25.7×`（`16.5 Hz` vs `423 Hz`）**。
8. **`0.13 ms` `Open-Jev / LeJudge` 裁判面的「管刹车满分、管改道死锁」定律：** 在桥下遮挡驾驶中用 `Open-Jev` 解码 `GRU` 信念态，直接绕开空间 patch 均值模糊坑（**`16.0% → 100.0%` 成功率、`0.0%` 撞车 @ `9.1 ms`**）；但在 `Two-Room` 新禁区堵死唯一走廊时，它虽保住 **`0%` 碰撞**，旧价值函数却把局部 `CEM` 拉回死胡同（仅 `4%` 绕过，证明拓扑封路必须配全局 `Grid A*` / 高层航点）。
9. **剩下 `~25%` 换打开方式也救不了的真架构硬伤（下一代 JEPA 五张处方单）：** 粗池化抹平刚体旋转角（`Push-T` `θ R² = -14.7`）与多颗粒集合模糊（**`NEXT-01` 对象槽 Object-Slots**）、遮挡多模态均值模糊（**`NEXT-02` 离散/混合随机残差**）、点击关弹窗界面突变漂移（**`NEXT-03` Jump-JEPA**）、身后 3D 盲区（**`NEXT-04` `SLAM-JEPA`**）、以及 **`NEXT-05` `<3 ms` (`>330 Hz`) CUDA-Graph/Triton 编译级 `CEM` 内核**。

---

## 合并基线一键体验与快速复现

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

# 一键列出合并后的 7 大门派 19 个基线、14 个探针及两大问题核心结论
python scripts/run_latent_journey.py --list --summary
python scripts/run_latent_journey.py --smoke-all

# 全仓代码检查与 11/11 单元测试（CPU <5 秒）
ruff check latent_journey/ latentlab/ tests/ scripts/
pytest -v tests/
```

---

## 单机 `4× H200` 边界与社区如何参与讨论/共建

本仓全部 64 份评测 JSON 均在单机 `4× H200` 上固定预算跑出——足以把控制机制与范式边界剥离清楚，但**无法单靠 4 张卡完成百万小时视频基座预训练、多机械臂 `Open-X / ManiSkill3` 集群或数百并发 `BrowserGym / OSWorld` 虚拟机扩容**。

欢迎在 **「四锁固定 Setting 公平协议」**（锁数据量、锁主干标签、锁延迟+碰撞全账单、**负结果一等公民**，详见 **[`docs/WHY_JEPA_AND_WHAT_JEPA.md` §4](docs/WHY_JEPA_AND_WHAT_JEPA.md)** 与 **[`docs/DEVELOPER_GUIDE.md`](docs/DEVELOPER_GUIDE.md)**）下参与讨论或打擂：
- **Path 1（笔记本/零算力，40 行代码）：** 用 [诊断探针 Issue 模板](.github/ISSUE_TEMPLATE/new_diagnostic_probe.md) 提一个专门难倒现有 JEPA 的「破壁小任务」。
- **Path 2（单张 `<8 GB` 显卡，10 分钟一轮）：** 在锁死 `1.8 万–2 万` 样本下攻关 `NEXT-01`~`NEXT-05`，直接证伪或刷新上述初步结论。
- **Path 3 & 4（生态联动与多卡实验室接力）：** 接入 `PLDM / DreamerV3 / DINOv3` 或自然语言 `Open-Jev` 编译器（`PLUGIN-01`），或在 `ManiSkill3 / LIBERO / BrowserGym / Waymax`（`SCALE-01`~`SCALE-04`）上做大规模验证。

---

## 精简后的仓库目录

```text
LatentLab/
├── latent_journey/              # 顶层统一 API (`list_baselines`, `list_probes`, `build_baseline`, `build_probe`)
├── latentlab/                   # 核心引擎 (`envs/` 14 探针, `models/unified_baselines.py` 7 大门派 19 基线注册表)
├── docs/
│   ├── WHY_JEPA_AND_WHAT_JEPA.md   # 核心总纲：7 大门派合并总表 + 9 条初步结论 + NEXT-01..05 / SCALE-01..04 路线图
│   ├── DEVELOPER_GUIDE.md          # 开发者指南：60 秒上手、四锁公平协议、复现索引与 3 个扩展模板
│   └── deep_dives/                 # EXPERIMENT_LEDGER.md (64 份 JSON 账本) + 4 篇分波次实验深潜报告
├── assets/                      # 精简至 4.2 MB 的统一浅色学术图表集 (15 张 PNG + 15 份矢量 PDF)
├── scripts/                     # `run_latent_journey.py` 统一入口、各波次复现实验脚本、`figures/` 绘图器
├── benchmarks/                  # 64 份不可覆盖的原始评测 JSON + `eval_tri_domain.py`
├── demo/                        # 浅色极简交互演示页与协作看板
└── tests/test_latentlab.py      # CPU 快速单测套件 (11/11 全绿)
```

开源协议：[Apache License 2.0](LICENSE)。
