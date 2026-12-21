<div align="center">
  <img src="assets/logo_latentlab.png" alt="LatentLab" width="460" />

  <p><b>探究 JEPA 世界模型何时有效、如何训练与并行扩展的开源实验台与评测底座</b></p>

  <p>
    <a href="demo/index.html"><b>Project Page &amp; 实验博客</b></a> ·
    <a href="examples/05_scale_1b_jepa_3stage_todo.py"><b>1B 三阶段训练参考骨架 (TODO)</b></a> ·
    <a href="examples/README.md"><b>7 个单文件示例</b></a> ·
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
4. **`Qwen3.5-2B + JEV Head` 强力验证了 VLM 与 JEPA 的互补性（`43.4 → 63.9`）**：若把高层 VLM 隐状态直接混入 JEPA 预测目标 `z_{t+1}`，语义高频抖动反而会损伤展开精度；采用**空间动力学解耦 + Qwen 语义子目标/护栏条件化的 `JEV Head`** 后，相比直出 `MLP` 头（`53.2`）将总分推至 **`63.9`**（`Sim-Hard` 达 **`30.6%`**，快自回归 Qwen `9.8×`）。
5. **`Sim-Hard` 远未饱和，并已提供 `1B` 三阶段扩展骨架**：小样本训练在双物块三维堆叠与多阶段网页交互上仍处 `2%–10%` 区间；我们在 **[`examples/05_scale_1b_jepa_3stage_todo.py`](examples/05_scale_1b_jepa_3stage_todo.py)** 中提供了 **`1.08B` Action-JEPA（`ViT-g` + `Latent-GRPO`）三阶段参考代码骨架**，欢迎社区共同扩展。

---

## 防坍缩与潜空间稳定化完整消融（15 组方法 · 3 Seeds · 开源仓库致谢）

在动作条件世界模型中，防坍缩需要同时克服两重陷阱：① **常数坍缩**（`Std → 0`，但尺度不变的谱有效秩 `eRank` 仍可能虚高达 `48.8`）；② **背景干扰物方差劫持（假高秩坍缩）**（编码器把 `90%+` 自由度全分给高熵动态背景噪声，导致微小可控目标与三维接触几何丢失）。我们在统一骨干与预算下系统消融了 **4 大流派共 15 组方案**（算子实现见 [`latentlab/models/anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py)，原始账本见 [`benchmarks/v16_anti_collapse_zoo_ablation.json`](benchmarks/v16_anti_collapse_zoo_ablation.json)），并向各方法原始开源仓库致谢：

<p align="center">
  <img src="assets/fig_5_anti_collapse_ablation.png" alt="15-Method Anti-Collapse Tricks Ablation and Controllable Variance" width="100%" />
</p>

| 防坍缩方案 | 类别 | Std | eRank | Ctrl-Var | Clean (%) | Dist/OOD (%) | 3D Grasp (%) | 官方开源仓库致谢 (Credits) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Unregularized | 对照组 | 0.0002 | 48.8 *(假高秩)* | 0.0% | 3.1 ± 2.6 | 4.2 | 0.0 | — *(无 EMA / 无正则坍缩基线)* |
| SimSiam | 非对称/动量 | 0.7945 | 3.7 | 48.7% | 30.2 ± 17.0 | 15.6 | 0.0 | [facebookresearch/simsiam](https://github.com/facebookresearch/simsiam) |
| EMA + Target LN | 非对称/动量 | 0.1333 | 24.8 | 54.5% | 17.7 ± 2.9 | 14.6 | 0.0 | [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) · [vjepa2](https://github.com/facebookresearch/vjepa2) · [mila-iqia/spr](https://github.com/mila-iqia/spr) |
| DINO Centering | 非对称/动量 | 0.2036 | 22.5 | 50.8% | 25.0 ± 9.2 | 14.6 | 0.0 | [facebookresearch/dino](https://github.com/facebookresearch/dino) · [dinov2](https://github.com/facebookresearch/dinov2) |
| Barlow Twins | 协方差/白化 | 0.0392 | **147.8** | 32.7% | 12.5 ± 2.6 | 14.6 | 8.3 | [facebookresearch/barlowtwins](https://github.com/facebookresearch/barlowtwins) |
| VICReg | 协方差/白化 | 0.9278 | 59.1 | 9.3% | 20.8 ± 2.9 | 17.7 | 8.3 | [facebookresearch/vicreg](https://github.com/facebookresearch/vicreg) · [eb_jepa](https://github.com/facebookresearch/eb_jepa) · [vicregl](https://github.com/facebookresearch/vicregl) |
| W-MSE Whitening | 协方差/白化 | 0.2757 | 5.3 | 14.3% | 5.2 ± 3.9 | 4.2 | 4.2 | [htdt/self-supervised](https://github.com/htdt/self-supervised) · [vturrisi/solo-learn](https://github.com/vturrisi/solo-learn) |
| MMCR Capacity | 协方差/白化 | 0.1958 | 28.7 | 10.6% | 3.1 ± 4.4 | 4.2 | 0.0 | [ThomasYerxa/mmcr](https://github.com/ThomasYerxa/mmcr) |
| Align &amp; Uniform | 分布/单纯形 | 0.2367 | 80.1 | 2.8% | 6.2 ± 8.8 | 11.5 | 0.0 | [ssnl/align_uniform](https://github.com/ssnl/align_uniform) |
| SimNorm | 分布/单纯形 | 0.1764 | 32.1 | 52.0% | 18.8 ± 11.7 | 10.4 | 4.2 *(门锁 29.2)* | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) · [lavoiems/simplicial-embeddings](https://github.com/lavoiems/simplicial-embeddings) |
| **SIGReg** | 分布/单纯形 | 0.9134 | 19.5 | 16.8% | 29.2 ± 6.4 | 19.8 | 4.2 *(门锁 20.8)* | [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| SADL | 分布/单纯形 | 0.6133 | 35.3 | 19.8% | 20.8 ± 6.4 | 5.2 | 4.2 | [zju3dv/SADL](https://github.com/zju3dv/SADL) |
| DISReg + C-SWM | 动态/控制感知 | 0.7456 | 30.8 | 21.8% | 21.9 ± 0.0 | 9.4 | 0.0 *(导航 83.3)* | [mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa) · [tkipf/c-swm](https://github.com/tkipf/c-swm) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) |
| **DINO-WM (Frozen)** | 动态/控制感知 | 0.4130 | 18.9 | 23.1% | **59.4 ± 8.8** | **36.5** | 0.0 *(导航 100)* | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) · [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| **EMA + SIGReg + HA-CALI** | 动态/控制感知 | **0.9495** | 10.2 | **71.0%** | **52.1 ± 1.5** | **32.3** | **45.8** | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) · [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) · [danijar/dreamerv3](https://github.com/danijar/dreamerv3) |

> **关键发现**：无 EMA 纯自监督正则中 **`SIGReg`（`29.2%`）综合最稳**，显著优于易被动态背景劫持方差的 `VICReg`（`eRank=59.1` 但可控方差仅 `9.3%`）与破坏局部欧氏规划度量的硬白化 `W-MSE`（`5.2%`）；**冻结预训练 `DINO-WM`** 天然免疫训练坍缩并在宏观导航/网页布局上最强（均分 `59.4%`），但通用网页语义丢失了毫米级三维夹爪闭合几何（`3D Grasp = 0.0%`）；从头训练的 **`EMA + SIGReg + HA-CALI`** 将可控方差比拉升至 **`71.0%`**，拿到全场最高三维刚体抓取（**`45.8%`**）与最低随机种子方差（**`±1.5%`**）。

---

## 快速上手

```bash
git clone https://github.com/WayneJin0918/LatentLab.git
cd LatentLab && pip install -e ".[dev]"   # 如需运行 3D MuJoCo / Chromium 仿真：pip install -e ".[sim]"

# 1. 查看三级评测看板与插件注册示例
latentbench --tiers --leaderboard
python examples/04_latentbench_leaderboard.py

# 2. 跑通 512 世界并行规划、15 组防坍缩算子对比沙盒 & 1.08B 三阶段训练骨架 (TODO)
python examples/00_fleet512_parallel_anchor.py --quick
python examples/06_anti_collapse_zoo_playground.py
python examples/05_scale_1b_jepa_3stage_todo.py --dry-run
```

想认领开放的 `Sim-Hard` 评测场景或大规模 `1B` 三阶段训练任务？请查看 **[`docs/ROADMAP.md`](docs/ROADMAP.md)**。

## License

Apache-2.0.
