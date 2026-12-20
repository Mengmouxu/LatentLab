# 工程维护总表：干了什么 & 接下来干什么 (`ROADMAP.md`)

> 这份文档是仓库的**日常维护主线**（参考 `llm.c` / `LeRobot` 工程清单风格）。不堆砌论文黑话，直接写清楚：**哪些代码已经写好能跑 `[x]`**、**接下来具体要改哪个文件解决什么问题 `[ ]`**，以及**新加实验怎么保持公平**。
> 实验图表与折叠消融数据请看 **[`docs/RESULTS.md`](RESULTS.md)**。

---

## 1. 我们已经干完了什么（`[x]` 已落地代码与功能清单）

| 状态 | 功能模块（大白话） | 所在代码文件 | 一行验证 / 运行命令 |
| :---: | :--- | :--- | :--- |
| `[x]` | **14 个轻量闭环测试环境**<br>*(推块、同色伪装干扰、8 颗粒清扫、二阶门闩、隔墙禁区、遮挡路口驾驶、弹窗滚屏 GUI、单/双箱推箱子、ARC 规则、3D 挖矿、2048/贪吃蛇/打砖块)* | [`latentlab/envs/`](../latentlab/envs/__init__.py) | `latent-journey --smoke-all` |
| `[x]` | **统一算法注册表与命令行入口**<br>*(把 7 大类共 20 个算法和 14 个环境收进同一个 Python API)* | [`latent_journey/cli.py`](../latent_journey/cli.py)<br>[`unified_baselines.py`](../latentlab/models/unified_baselines.py) | `latent-journey --list --summary` |
| `[x]` | **传统控制 + 在线/离线强化学习基线**<br>*(PD、MPPI、卡尔曼滤波+MPC、网格 A*、PPO、DrQ-SAC、DDQN、IQL、TD3+BC)* | [`classical_and_rl.py`](../latentlab/models/classical_and_rl.py) | `pytest -v tests/test_latentlab.py -k v06` |
| `[x]` | **主流开源世界模型与大模型基线**<br>*(无 EMA 极简 `LeWM`、`EB-JEPA`、冻结 `DINOv2` 世界模型、像素流扩散、自回归 VQ、`Qwen3.5-2B`)* | [`jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)<br>[`baselines.py`](../latentlab/models/baselines.py) | `python scripts/run_waveG_ecosystem_hjepa_and_fewshot.py --help` |
| `[x]` | **我方核心改进模块**<br>*(① 抗干扰动作+危险投影；② 分层子目标预测；③ `0.13 ms` 运行时安全护栏；④ 假高秩坍塌实时检测器)* | [`jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py) | `pytest -v tests/test_latentlab.py -k v07` |
| `[x]` | **3-Seed 安慰剂对照与表征几何诊断**<br>*(真预测器 vs 冻结/失聪安慰剂、干扰物方差劫持拆解、观测混杂干预正则、二阶空间矩关键点编码器)* | [`foundational_laws.py`](../latentlab/models/foundational_laws.py) | `pytest -v tests/test_latentlab.py -k v09` |
| `[x]` | **69 份原始评测 JSON 与一键重绘图脚本**<br>*(所有结论均可溯源到原始 JSON，无手动填表)* | [`benchmarks/`](../benchmarks/)<br>[`scripts/figures/`](../scripts/figures/) | `python scripts/figures/render_clean_summary_charts.py` |

---

## 2. 接下来具体要干什么（`[ ]` 待开发任务清单）

按**单卡立刻能做**和**多卡社区接力**分成两档，每项都绑死具体代码文件和验收标准：

### A. 核心算法与提速待办（单张显卡 15 分钟一轮，优先推进）

- [ ] **Todo 1 · 双流编码器：合并「稠密空间网格」与「二阶空间矩关键点」**
  - **要解决的问题：** 现有 `8×8` 空间网格推块接触控制强（`68%`），但池化后看不清物体旋转角（线性探针 `R² = -0.37`），且 8 颗圆盘挤在一起全清率只有 `9%`；反过来纯关键点能看清旋转角（`R² = +0.32`），却丢了物体边缘接触细节（`30%`）。把两路特征拼在一起才能两全其美。
  - **修改文件：** [`latentlab/models/foundational_laws.py`](../latentlab/models/foundational_laws.py)、[`latentlab/envs/granular_sweep.py`](../latentlab/envs/granular_sweep.py)
  - **怎么算完成：** 锁死 `18,000` 步离线数据（3 个种子），`Push-T` 同色干扰成功率 `> 70%`（同时旋转角 `R² > +0.45`），且 8 颗粒全清成功率从 `9%` 提升到 `> 40%`。

- [ ] **Todo 2 · 规划器编译提速：把多步采样规划从 `40–60 ms` 压到 `< 3 ms`**
  - **要解决的问题：** 目前 `plan_cem` 在 Python 里循环跑多步采样，单步要 `40–60 ms`（约 `20 Hz`），比强化学习单步推理（`2 ms`）慢 20 倍。
  - **修改文件：** [`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)（`plan_cem` 方法，接入 `torch.compile` / CUDA Graph 静态图复用）
  - **怎么算完成：** `96` 条采样 × `6` 步展开 + 安全护栏单步耗时 `< 3.0 ms`（`> 330 Hz`），且闭环成功率与原版一致。

- [ ] **Todo 3 · 界面突变门控：解决点击关闭弹窗瞬间的多步想象漂移**
  - **要解决的问题：** 在弹窗滚屏 GUI 环境里，单步反应控制能拿 `72.5%`，但连续高斯采样往后推演 4 步反而漂移掉分——因为“点叉号弹窗瞬间消失”是离散画面跳变，不是平滑移动。
  - **修改文件：** [`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)、[`latentlab/envs/scroll_modal_gui.py`](../latentlab/envs/scroll_modal_gui.py)
  - **怎么算完成：** `ScrollModalGUIEnv` 上 4 步规划成功率从 `0%` 提升到 `> 80%`（超过单步反应策略且 `0%` 误点广告）。

- [ ] **Todo 4 · 遮挡路口多模态预测 + 3D 身后空间记忆 + 堵路全局绕行**
  - **要解决的问题：** ① 确定性空间特征会把桥后看不见的来车均值抹平（纯空间规划仅 `16%`）；② `MiniCraft3D` 转身后忘掉背后的矿石（`R² = -0.016`）；③ 唯一走廊被新障碍堵死时，安全护栏只能急刹保 `0%` 碰撞，不会像网格 `A*` 那样大绕路（仅 `4%` 绕过）。
  - **修改文件：** [`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)、[`latentlab/envs/tworoom.py`](../latentlab/envs/tworoom.py)、[`latentlab/envs/minicraft3d.py`](../latentlab/envs/minicraft3d.py)
  - **怎么算完成：** 纯空间多模态预测在遮挡路口成功率 `> 75%`；`MiniCraft3D` 身后矿石 `R² > +0.35`；隔墙突发堵路绕行成功率 `> 80%`（保持 `0%` 碰撞）。

- [ ] **Todo 5 · 自然语言安全规则实时编译器**
  - **要解决的问题：** 目前 `0.13 ms` 安全护栏规则是用字典手写的（如 `avoid_circle`），需要支持输入一句英文禁令（如 *"never click Accept Adware"*）自动编译成张量约束函数。
  - **修改文件：** [`latentlab/models/jepa_ecosystem.py`](../latentlab/models/jepa_ecosystem.py)（`OpenJevConstraintJudge`）

---

### B. 社区多卡扩容待办（超出本地单机 `4× H200` 范围，欢迎外部实验室认领）

- [ ] **扩容 1 · 预训练视觉基座顶层微调（`DINOv2/v3` 或 `V-JEPA 2` 顶层 2 层 LoRA + 抗干扰动作投影）：** 验证能否同时保住 `DINO-WM` 在结构化 GUI 上的 `95%` 高准度，并修好它在多颗粒碰撞上的特征糊成一团问题。
- [ ] **扩容 2 · 接入 `ManiSkill3 / LIBERO` 三维机械臂闭环套件：** 在锁死同样离线示范条数下，同台跑 Diffusion Policy、DrQ-SAC、DINO-WM 与动作接地 JEPA。
- [ ] **扩容 3 · 接入 1080p `BrowserGym` 真实网页操作与 `Waymax` 多车博弈交通 / 完整开放原语 `ARC-AGI-2`。**

---

## 3. 维护与贡献的 4 条极简铁律

每次往仓库加新模型或新环境，只需遵守这 4 条大白话规矩：

1. **锁死同样的数据量：** 离线对比必须读同一份样本池（如 `18,000` 步），绝不偷偷给某一个模型喂更多数据或内部真值坐标。
2. **标清有没有用预训练权重：** 明确写清是「从头随机初始化训练」「冻结外部预训练视觉主干（如 `DINOv2`）」「零样本/微调大模型」还是「零数据传统控制」。
3. **速度和闯祸次数一起报：** 除了成功率，必须同时记录单步耗时（`ms/步`）以及训练/测试期的碰撞或恶意按钮误触次数，并用 `CollapseGuard` 检查表征是否假高秩坍塌。
4. **负结果也是正式成果：** 在公平预算下证伪某个热门想法，直接把结果 JSON 存进 `benchmarks/` 并写进文档——帮大家排雷和刷高分一样有价值。

<details>
<summary><b>点击展开：新增一个 30 行测试环境或调用安全护栏的代码模板</b></summary>

```python
# 1. 在 latentlab/envs/ 新建一个纯 NumPy 64x64 闭环环境，并在 unified_baselines.py 注册：
class MyProbeEnv:
    action_dim = 2
    def reset(self, seed: int | None = None): ...
    def render_rgb(self, size: int = 64): ...
    def render_goal_rgb(self, size: int = 64): ...
    def state_vector(self): ...            # 仅给传统特权基线或安全探针拟合使用
    def heuristic_expert_action(self): ... # 用于采集固定比例的离线混合轨迹
    def step(self, action): ...

# 2. 训练时挂载坍塌检测器，规划时挂载 0.13 ms 安全护栏：
from latent_journey import CollapseGuard, OpenJevConstraintJudge

guard = CollapseGuard(min_mean_std=0.08, min_channel_std=0.02)
report = guard.inspect(model.encode(x_batch[:, 0]))

judge = OpenJevConstraintJudge(latent_dim=256, desc_dim=6).to(device)
judge.fit_probe(z_pooled_train, state_train, steps=450)
action = model.plan_cem(z0, z_goal, jev_judge=judge, jev_rule={"type": "avoid_circle", "hx": 0.5, "hy": 0.5, "hr": 0.08})
```

提交前跑通这三行即可：
```bash
ruff check latent_journey/ latentlab/ tests/ scripts/
latent-journey --smoke-all
pytest -v tests/
```
</details>
