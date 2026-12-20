<div align="center">

# Latent Journey

**不刷 SOTA 榜单：锁死同样的数据预算与评测种子，在 14 个控制与推理环境里公平对比潜空间世界模型（JEPA）、传统控制、强化学习与视觉大模型。**

[![Tests](https://img.shields.io/badge/Tests-ruff_0_%7C_pytest_12%2F12-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v0.9.0-1A73E8.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**[English](README.md) · [工程维护与待办清单 (ROADMAP)](docs/ROADMAP.md) · [实验结论与折叠消融 (RESULTS)](docs/RESULTS.md) · [网页看板](demo/index.html)**

<br/>

<img src="assets/fig_1_when_to_use_jepa.png" alt="什么时候该用 JEPA，什么时候别用" width="94%"/>

</div>

---

## 30 秒快速上手

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

latent-journey --list --summary   # 查看全部 20 个对比算法、14 个环境与核心结论
latent-journey --smoke-all        # 零数据集下载，2 秒在 CPU 上跑通全部 14 个环境
pytest -v tests/                  # 运行单元测试（12/12 通过）
```

---

## 一张小表看懂核心结论

详细对比图与按需展开的消融实验见 **[`docs/RESULTS.md`](docs/RESULTS.md)**：

| 场景类型 | 谁赢了？ | 一句话大白话结论 |
| :--- | :--- | :--- |
| **画面干净的快反射** *(干净推块、打砖块)* | **传统控制 (`<4 ms`) / 在线 RL** | 颜色好分割、不怕试错的场景别硬上世界模型，传统 PID/MPPI 和 PPO 又快又准。 |
| **同色杂物干扰 & 零碰撞要求** *(伪装推块、多颗粒)* | **动作接地 JEPA (`68%` vs 传统 `2.5%`)** | 在线 RL 训练期撞车上千次，传统视觉遇同色杂物直接崩盘；JEPA 靠 `1.8 万` 离线样本零碰撞稳住。 |
| **死锁规划 & Few-Shot 规则** *(双箱推箱子、ARC)* | **JEPA 并行搜索 (`78%` / `95% @ 28ms`)** | 单次并行推演 128 条未来仅 `3.3 ms`，解开 RL 全 `0%` 的死锁，比 2B 视觉大模型快 `111 倍`。 |
| **为什么开源极简 JEPA 常得 `0%`？** | **加上「策略可信域 + 安全护栏」即翻盘** | `~75%` 的失败不是表征塌了，而是直接拿直线距离硬搜；绑上策略先验后同一模型从 `0% → 95%+`。 |
| **目前还没解决的真硬伤（下一步 Todo）** | *待攻克 → 见 [`docs/ROADMAP.md`](docs/ROADMAP.md)* | ① 8 颗圆盘挤在一起全清率仅 `9%`；② 粗池化看不清物体旋转角；③ Python 规划循环还需 `40–60 ms`。 |

---

## 仓库目录（去哪找什么）

```text
LatentLab/
├── docs/
│   ├── ROADMAP.md          # 【维护主文档】[x] 已经写好的代码模块 + [ ] 下一步具体改哪个文件、怎么验收
│   ├── RESULTS.md          # 【结果总览】3 张单问题大图 + 极简小表 + 可折叠 <details> 消融实验
│   └── deep_dives/         # 完整 69 份原始 JSON 实验溯源账本与分专题技术存档
├── latent_journey/         # 顶层极简 Python 接口与 `latent-journey` 命令行工具
├── latentlab/              # 核心代码：envs/ (14 个环境), models/ (JEPA、传统控制、RL、开源基线)
├── scripts/                # 实验复现脚本与 scripts/figures/ 图表生成脚本
├── benchmarks/             # 69 份原始实验结果 JSON（所有图表数字均可直接查验）
└── tests/test_latentlab.py # CPU 快速回归测试套件
```

开源协议：[Apache License 2.0](LICENSE)。
