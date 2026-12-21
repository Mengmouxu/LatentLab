<div align="center">
  <img src="assets/logo_latentlab.png" alt="LatentLab" width="460" />

  <p><b>探究 JEPA 世界模型何时有效、如何训练与并行扩展的开源实验台与评测底座</b></p>

  <p>
    <a href="demo/index.html"><b>Project Page &amp; 实验博客</b></a> ·
    <a href="examples/05_scale_1b_jepa_3stage_todo.py"><b>1B 三阶段训练参考骨架 (TODO)</b></a> ·
    <a href="examples/README.md"><b>6 个单文件示例</b></a> ·
    <a href="docs/ROADMAP.md"><b>社区共建路线图</b></a> ·
    <a href="README.md"><b>English</b></a>
  </p>
</div>

<p align="center">
  <img src="assets/latentbench_8x8_showcase.gif" alt="LatentLab 8x8 Parallel Latent Planning Rollouts" width="100%" />
</p>

---

## `LatentLab` 在研究什么？

`LatentLab` 聚焦一个核心问题：**在同等数据与算力预算下，潜空间世界模型（JEPA）相比传统强化学习、扩散策略与自回归多模态大模型，究竟擅长什么、卡在哪里、以及应该如何训练与并行化？**

为避免纯 2D 小球或少样本 Toy 带来的虚假结论，我们将代表性测试场景（覆盖三维刚体与铰接接触、真实浏览器 DOM 交互、三维局部观测迷宫与深层组合规则搜索等设计参考）划分为三级难度，并在主评分中**完全剥离 `Toy` 层**（主分 `Acc = 45% × Simple + 55% × Hard`）：

<p align="center">
  <img src="assets/fig_4_3tier_progression.png" alt="LatentLab 3-Tier Evaluation Ladder" width="90%" />
</p>

| 难度层级 | 主榜权重 | 定位与代表性测试环境（仅作机制与规划能力探针参考） |
| :--- | :---: | :--- |
| **Toy** | 0% *(隔离)* | 5 秒内定位假高秩坍塌（Fake-`eRank`）与背景干扰物方差劫持的轻量几何诊断探针。 |
| **Sim-Simple** | 45% | 标准单阶段仿真（3D MuJoCo 7-DoF Panda 抓取/擦拭、无头 Chromium 单页操作、三维石柱导航、少样本规则归纳）。 |
| **Sim-Hard** | 55% | 多阶段非凸接触与长程规划（三维弹簧门锁解锁、双物块堆叠与腕部双视角、三阶段暗黑弹窗网页、三维钥匙迷宫 POMDP、Depth-5 OOD 规则搜索）。 |

---

## 核心实验结果（固定预算 · 3 Seeds: `42, 123, 2026`）

> 各任务细项拆解、超参数消融与失败案例分析请直接阅读 **[Project Page & 实验博客 (`demo/index.html`)](demo/index.html)** 与 **[`docs/RESULTS.md`](docs/RESULTS.md)**。

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="Overall Evaluation Scores and Difficulty-Tier Scaling" width="100%" />
</p>

| 方法 | Simple | Hard | Acc | Speed | Eff | Robust | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pixel RL | 10.5 | 5.3 | 7.6 | 85.5 | 4.2 | 25.2 | 26.9 |
| Classical MPC | 14.3 | 15.0 | 14.7 | 83.9 | 36.0 | 45.9 | 40.6 |
| Qwen3.5-2B | 28.2 | 18.0 | 22.6 | 34.6 | 64.6 | 62.4 | 43.4 |
| 1.03B DiT (10-Step) | 41.2 | 17.8 | 28.4 | 47.0 | 74.7 | 61.1 | 49.6 |
| 1.03B DiT (2-Step) | 37.5 | 13.5 | 24.3 | 69.3 | 63.9 | 65.3 | 51.5 |
| Qwen3.5-2B (+MLP) | 32.7 | 18.1 | 24.6 | 61.4 | 70.3 | 72.8 | 53.2 |
| **Qwen3.5-2B (+JEV)** | 46.5 | **30.6** | 37.8 | 56.6 | **100.0** | 77.3 | **63.9** |
| JEPA (Untuned) | 28.5 | 7.2 | 16.8 | 80.2 | 44.2 | 79.8 | 50.7 |
| JEPA (Pretrain) | 14.8 | 9.4 | 11.8 | 73.6 | 33.7 | 54.6 | 39.2 |
| JEPA (SFT) | 46.7 | 30.5 | 37.8 | 80.2 | **100.0** | 86.7 | 70.9 |
| JEPA (RL, No KL) | 22.3 | 8.1 | 14.5 | 80.2 | 41.4 | 77.9 | 48.9 |
| JEPA (RL, +KL) | 38.2 | 26.3 | 31.7 | 80.2 | 90.6 | **88.2** | 67.3 |
| **JEPA (512× Parallel)** | **51.5** | 27.3 | **38.2** | **99.0** | **100.0** | 87.6 | **75.1** |

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="Three-Stage Training Recipe and 512-World Planning Latency" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Where Latent Planning Gains and Open Hard Tasks" width="100%" />
</p>

### 当前已锁定的 5 条核心结论
1. **防坍塌调优与可控子空间决定下限**：默认超参 JEPA（`50.7`）仅略高于非 JEPA 基线；引入 `SIGReg` 各向同性正则与动作可控子空间对齐（`HA-CALI`）后，`Overall` 跃升至 **`70.9`**（三维弹簧门锁成功率从 `40.5%` 提至 `78.6%`）。
2. **类 LLM 三阶段（`Pretrain → SFT → RL`）必须加 KL 锚定**：纯无动作预训练（`39.2`）缺乏干预因果性；无约束潜空间想象 RL（`48.9`）在 3 步展开内就会钻世界模型误差刷分；加入 SFT 策略 KL 锚定后稳住 **`67.3`** 并取得全场最高抗扰鲁棒分（**`88.2`**）。
3. **Few-Step DiT 蒸馏提速有效，但多步规划仍被 1B 主干绑死**：朴素 `1-Step` 截断会均值坍塌（`41.8`），经 `2-Step Reflow` 一致性蒸馏后直出策略快 `7.9×`、总分升至 **`51.5`**；但若做多步反事实规划（MPC），即便 **`1-Step 1.03B DiT` 在 512 世界单步仍需 `2.39 s`**，比仅编码一次、在轻量潜空间推演的编译并行 JEPA（**`53.8 ms`**）慢 **`44×`**。
4. **`Qwen3.5-2B + JEV Head` 强力验证了 VLM 与 JEPA 的互补性（`43.4 → 63.9`）**：若把高层 VLM 隐状态直接混入 JEPA 预测目标 $z_{t+1}$，语义高频抖动反而会损伤展开精度；采用**空间动力学解耦 + Qwen 语义子目标/护栏条件化的 `JEV Head`** 后，相比直出 `MLP` 头（`53.2`）将总分推至 **`63.9`**（`Sim-Hard` 达 **`30.6%`**，快自回归 Qwen `9.8×`）。
5. **`Sim-Hard` 远未饱和，并已提供 `1B` 三阶段扩展骨架**：小样本训练在双物块三维堆叠与多阶段网页交互上仍处 `2%–10%` 区间；我们在 **[`examples/05_scale_1b_jepa_3stage_todo.py`](examples/05_scale_1b_jepa_3stage_todo.py)** 中提供了 **`1.08B` Action-JEPA（`ViT-g` + `Latent-GRPO`）三阶段参考代码骨架**，欢迎社区共同扩展。

---

## 快速上手

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"   # 如需运行 3D MuJoCo / Chromium 仿真：pip install -e ".[sim]"

# 1. 查看三级评测看板与插件注册示例
latentbench --tiers --leaderboard
python examples/04_latentbench_leaderboard.py

# 2. 跑通 512 世界并行规划锚点 & 1.08B 三阶段 JEPA 训练参考骨架 (TODO)
python examples/00_fleet512_parallel_anchor.py --quick
python examples/05_scale_1b_jepa_3stage_todo.py --dry-run
```

想认领开放的 `Sim-Hard` 评测场景或大规模 `1B` 三阶段训练任务？请查看 **[`docs/ROADMAP.md`](docs/ROADMAP.md)**。

## License

Apache-2.0.
