<div align="center">

# Latent Journey

**不刷 SOTA 榜单：锁死同样的数据预算与评测种子，在 14 个控制与推理环境里公平对比潜空间世界模型（JEPA）、传统控制、强化学习与视觉大模型。**

[![Tests](https://img.shields.io/badge/Tests-ruff_0_%7C_pytest_13%2F13-137333.svg)](docs/ci-template.yml)
[![Version](https://img.shields.io/badge/Version-v1.0.0-1A73E8.svg)](pyproject.toml)
[![Assets](https://img.shields.io/badge/Assets-1.2_MB-188038.svg)](assets/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**[English](README.md) · [3 个百行单文件示例](examples/README.md) · [干了什么 & 待办清单 (ROADMAP)](docs/ROADMAP.md) · [实验结论与折叠消融 (RESULTS)](docs/RESULTS.md) · [网页看板](demo/index.html)**

<br/>

<img src="assets/fig_1_when_to_use_jepa.png" alt="什么时候该用 JEPA，什么时候别用" width="94%"/>

</div>

---

## 30 秒快速上手

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"

latent-journey --list --summary                         # 查看全部 22 个对比算法、14 个环境与一句话结论
latent-journey --smoke-all                              # 零数据集下载，2 秒在 CPU 上跑通全部 14 个环境
python examples/01_compare_when_to_use_jepa.py --quick  # 5 秒跑通「传统控制 vs 动作接地 JEPA」单文件示例
pytest -v tests/                                        # 运行单元测试（13/13 通过）
```

---

## 一张小表看懂核心结论

3 张单问题大图与按需展开的消融数字小表见 **[`docs/RESULTS.md`](docs/RESULTS.md)**：

| 场景与核心问题 | 实测结论（锁死预算 & 3-Seed 验证） | 一句话大白话解释 |
| :--- | :--- | :--- |
| **画面干净的快反射** *(干净推块、打砖块)* | **传统控制 (`70% @ <4 ms`) / PPO 胜出** | 颜色好分割、不怕试错的场景别硬套世界模型，传统几何控制更快更准。 |
| **同色杂物干扰 & 死锁搜索** *(伪装推块、双箱推箱子、3-Pair ARC)* | **动作接地 JEPA 胜出 (`68%` / `78%` / `95% @ 28ms`)** | 传统视觉跌至 `2.5%`，在线 RL 训练撞车数千次；JEPA 零碰撞抗干扰，比 2B VLM 快 `111 倍`。 |
| **为什么很多开源极简 JEPA 得 `0%`？** | **加上「策略可信域 + `0.13 ms` 护栏」即 `0% → 95%+`** | `~75%` 的失败不是表征塌了，而是直接拿直线距离硬搜卡在局部死胡同。 |
| **双流 + 弹窗跳变门控 + `< 3 ms` 编译规划 (`v1.0`)** | **8 颗粒 `8.9% → 44.4%` · 弹窗 GUI `0% → 97.5%` · `2.90 ms`** | 双流编码器提升多颗粒全清 `5×`，离散跳变门控消除弹窗残影（`-28%` 跳变误差），BF16 `CUDAGraph` 提速 **`24×`（`345 Hz`）**。 |
| **还剩哪些硬骨头欢迎社区接力？** | **2 项单卡待办 + 2 项多卡扩容 → [`docs/ROADMAP.md`](docs/ROADMAP.md)** | 遮挡随机多模态 + 3D 身后空间记忆 + 堵路全局绕行、自然语言安全禁令编译器。 |

---

## 仓库目录（去哪找什么）

```text
LatentLab/
├── examples/               # 【首选入口】3 个 CleanRL 风格百行单文件可运行示例（对比 / 双流训练 / <3ms 编译规划）
├── docs/
│   ├── ROADMAP.md          # 【维护主线】[x] 已经写好的代码模块 + [ ] 剩余社区待办与目标文件
│   ├── RESULTS.md          # 【结果手册】3 张单问题大图 + 极简小表 + 4 个可折叠 <details> 消融数字表
│   └── deep_dives/         # 全部 72 份原始实验 JSON 溯源账本 (EXPERIMENT_LEDGER.md)
├── latent_journey/         # 顶层 Python 接口与 `latent-journey` 命令行工具
├── latentlab/              # 核心库：envs/ (14 个环境), models/ (22 个算法基线、双流/跳变门控与 CUDAGraph 规划器)
├── scripts/                # figures/ (3 张主图渲染脚本) + repro/ (72 份历史实验复现归档)
├── benchmarks/             # 72 份原始实验结果 JSON（所有图表数字均可直接查验）
└── tests/test_latentlab.py # CPU 快速回归测试套件（13/13 通过）
```

开源协议：[Apache License 2.0](LICENSE)。
