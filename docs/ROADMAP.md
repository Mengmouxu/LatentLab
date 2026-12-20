# 工程维护总表：干了什么 & 接下来干什么 (`ROADMAP.md`)

> 这份文档是仓库的**日常维护主线**（参考 `llm.c` / `CleanRL` / `LeRobot` 清单风格）。不堆砌论文黑话，直接写清楚：**哪些代码已经写好能跑 `[x]`**、**接下来具体要改哪个文件解决什么问题 `[ ]`**，以及**新加实验怎么保持公平**。
> 实验图表与折叠消融小表请看 **[`docs/RESULTS.md`](RESULTS.md)**；想直接读百行单文件代码请看 **[`examples/`](../examples/README.md)**。

---

## 1. 我们已经干完了什么（`[x]` 已落地代码与功能清单）

| 状态 | 功能模块（大白话） | 所在代码文件 | 一行验证 / 运行命令 |
| :---: | :--- | :--- | :--- |
| `[x]` | **3 个百行单文件最小示例**<br>*(① 何时该用 JEPA vs 传统控制；② 单文件训练双流 JEPA；③ `< 3 ms` 静态图规划提速)* | [`examples/`](../examples/README.md) | `python examples/01_compare_when_to_use_jepa.py --quick` |
| `[x]` | **14 个轻量闭环测试环境**<br>*(推块、同色伪装干扰、8 颗粒清扫、二阶门闩、隔墙禁区、遮挡路口驾驶、弹窗滚屏 GUI、单/双箱推箱子、ARC 规则、3D 挖矿、2048/贪吃蛇/打砖块)* | [`latentlab/envs/`](../latentlab/envs/__init__.py) | `latent-journey --smoke-all` |
| `[x]` | **统一算法注册表与命令行入口**<br>*(把 7 大类共 22 个对比算法和 14 个环境收进同一个 Python API)* | [`latent_journey/cli.py`](../latent_journey/cli.py)<br>[`unified_baselines.py`](../latentlab/models/unified_baselines.py) | `latent-journey --list --summary` |
| `[x]` | **传统控制 + 在线/离线强化学习 + 主流开源世界模型基线**<br>*(PD、MPPI、卡尔曼+MPC、网格 A*、PPO、DrQ-SAC、IQL、`LeWM`、`EB-JEPA`、冻结 `DINOv2`、流扩散、VQ-AR、`Qwen3.5-2B`)* | [`classical_and_rl.py`](../latentlab/models/classical_and_rl.py)<br>[`jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py) | `pytest -v tests/test_latentlab.py -k "v06 or v07"` |
| `[x]` | **核心改进：抗干扰投影 + 分层子目标 + `0.13 ms` 安全护栏 + 坍塌检测器**<br>*(过滤不受控同色杂物、实时拦截突发禁区碰撞、自动识别假高秩坍塌)* | [`jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py) | `pytest -v tests/test_latentlab.py -k v07` |
| `[x]` | **双流峰值接触 + `SE(2)` 关键点编码器（已解决原 Todo 1）**<br>*(合并 `8×8` 峰值保留接触网格与 `16×16` 二阶/三阶矩关键点：3-Seed 下消除旋转角盲区 `R²: -0.37 → +0.27`，并将 8 颗粒全清率从旧版 `8.9%` / 同数据单流 `25.6%` 提升至 **`44.4% ± 6.3%`**)* | [`foundational_laws.py`](../latentlab/models/foundational_laws.py)<br>[`02_train_dual_stream_jepa.py`](../examples/02_train_dual_stream_jepa.py) | `python examples/02_train_dual_stream_jepa.py --quick` |
| `[x]` | **`2.90 ms (345 Hz)` 编译 + BF16 `CUDAGraph` 规划器**<br>*(Triton 单步全图融合 + 静态图重放 + 时序热启动：把 `96 采样 × 6 步 + 安全护栏` 从 `69.4 ms` 压到 **`2.90 ms/步`（提速 `24×`）**，二阶门闩 3-Seed 成功率 `89.3%`，突发障碍违规率 `1.3%`)* | [`jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)<br>[`03_sub3ms_cudagraph_planner.py`](../examples/03_sub3ms_cudagraph_planner.py) | `python examples/03_sub3ms_cudagraph_planner.py` |
| `[x]` | **界面离散跳变门控预测器（已解决弹窗瞬间消失漂移）**<br>*(保残差跳变增量门控 `discrete_jump_gate=True` + 终局吸收态保留 + 锐化点击聚合：弹窗出现/消失跳变帧预测误差降低 **`28.4%`**，`ScrollModalGUIEnv` 4 步规划成功率从 **`0.0%` 提升至 `97.5% ± 3.5%`（`0.0%` 误点恶意广告，超越冻结 `DINOv2` `95.0%`）**)* | [`jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)<br>[`run_v11_jump_gated_gui_3seed.py`](../scripts/repro/run_v11_jump_gated_gui_3seed.py) | `pytest -v tests/test_latentlab.py -k v10` |
| `[x]` | **72 份原始评测 JSON 与 3 张单问题大图渲染脚本**<br>*(全部结论均可直接溯源到原始 JSON，`assets/` 总体积仅 `1.2 MB`)* | [`benchmarks/`](../benchmarks/)<br>[`render_clean_summary_charts.py`](../scripts/figures/render_clean_summary_charts.py) | `python scripts/figures/render_clean_summary_charts.py` |

---

## 2. 接下来欢迎社区认领的待办（`[ ]` 剩余硬骨头）

本地 `4× H200` 已跑通双流编码器、界面跳变门控与 `< 3 ms` 编译闭环；下面按**单卡 15 分钟可做**和**多卡扩容**列出仅剩的清晰目标：

### A. 单卡算法待办（单张显卡 15 分钟一轮，绑死目标文件与验收线）

- [ ] **Todo 1 · 遮挡路口随机多模态预测 + 3D 身后空间记忆 + 堵路全局绕行**
  - **要解决的问题：** ① 确定性空间特征会把桥后看不见的来车均值抹平（纯空间规划仅 `16%`，目前靠时序记忆护栏救回）；② `MiniCraft3D` 转身后忘掉背后的矿石（`R² = -0.016`）；③ 唯一走廊被新障碍堵死时，安全护栏只能急刹保 `0%` 碰撞，不会像网格 `A*` 那样大绕路（仅 `4%` 绕过）。
  - **修改文件：** [`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)、[`latentlab/envs/tworoom.py`](../latentlab/envs/tworoom.py)、[`latentlab/envs/minicraft3d.py`](../latentlab/envs/minicraft3d.py)
  - **怎么算完成：** 纯空间多模态预测在遮挡路口成功率 `> 75%`；`MiniCraft3D` 身后矿石 `R² > +0.35`；隔墙突发堵路绕行成功率 `> 80%`（保持 `0%` 碰撞）。

- [ ] **Todo 2 · 自然语言安全规则实时编译器 + 目标图像去干扰**
  - **要解决的问题：** ① 目前 `0.13 ms` 安全护栏规则是用字典手写的（如 `avoid_circle`），需支持输入一句英文禁令（如 *"never click Accept Adware"*）自动编译成张量约束；② 当目标参考图 `x_goal` 本身也带有背景杂物（如 `Push-T` 同色干扰块被画进 `goal_rgb`）时，需自动剥离目标图里的无关背景。
  - **修改文件：** [`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)（`OpenJevConstraintJudge`）、[`latentlab/models/foundational_laws.py`](../latentlab/models/foundational_laws.py)

### B. 社区多卡扩容待办（2–16 张卡，欢迎外部实验室接力）

- [ ] **扩容 1 · 预训练视觉基座顶层微调（`DINOv2/v3` 或 `V-JEPA 2` 顶层 2 层 LoRA + 双流关键点投影）：** 验证能否同时保住 `DINO-WM` 在结构化 GUI 上的 `95%` 高准度，并修好它在多颗粒碰撞上的特征模糊问题。
- [ ] **扩容 2 · 接入三维机械臂与真实网页套件（`ManiSkill3 / LIBERO`、`BrowserGym`、开放原语 `ARC-AGI-2`）：** 在锁死同样离线示范条数下，同台跑 Diffusion Policy、DrQ-SAC、DINO-WM 与双流编译版 JEPA。

---

## 3. 维护与贡献的 4 条极简铁律

1. **锁死同样的数据量：** 离线对比必须读同一份样本池（如 `18,000` 步），绝不偷偷给某一个模型喂更多数据或内部真值坐标。
2. **标清有没有用预训练权重：** 明确写清是「从头训练」「冻结外部预训练视觉主干（如 `DINOv2`）」「零样本/微调大模型」还是「零数据传统控制」。
3. **速度和闯祸次数一起报：** 同时记录成功率、单步耗时（`ms/步`）以及碰撞/恶意按钮误触次数，并用 `CollapseGuard` 检查表征健康度。
4. **负结果也是正式成果：** 在公平预算下证伪某个想法，直接把 JSON 存进 `benchmarks/` 并写进文档——帮社区排雷和提分一样有价值。

提交前跑通这三行即可：
```bash
ruff check latent_journey/ latentlab/ examples/ tests/ scripts/
latent-journey --smoke-all
pytest -v tests/
```
