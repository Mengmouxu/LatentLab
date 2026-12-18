# LatentDive v0.2.0-beta 开源发布：别再预测像素了，潜空间里直接起飞

> **用一个防坍塌 JEPA 世界模型打通 6 大环境——LIBERO 机械臂、ViZDoom 3D FPS、Mind2Web 桌面 CUA（Skydive）、2048、官方 ARC-AGI 与 Sokoban 推箱子，全部在本地 4 张 H200 上炼成。**

* **开源仓库**：[github.com/WayneJin0918/LatentDive](https://github.com/WayneJin0918/LatentDive)（Apache-2.0）
* **交互式演示页**：`demo/index.html`

![LatentDive v0.2.0-beta 六域全景图](../assets/latentdive_beta_banner.png)

---

## 一、 为什么要做 LatentDive？

OpenAI 的 **Skydive** 证明了一件事：真正好用的桌面 Agent 靠的不是“截张图 → 发云端 VLM → 等 4 秒 → 点一下”，而是实时流式感知与亚秒级反射。但它仅限 macOS、全程画面上云且订阅昂贵。

另一边，基于扩散/视频生成的**像素级世界模型**把 90% 以上的算力浪费在渲染壁纸纹理和字体边缘上，桌面 UI 文字一生成就糊，帧率也很难突破 10 FPS。

**LatentDive** 押注的是 Yann LeCun 的 **JEPA（联合嵌入预测架构）** 路线：**不再预测像素，直接在紧凑的空间潜空间（Spatial Latent Space）里做动作条件推演与多步树搜索**——一套架构同时覆盖 **桌面 CUA、3D 游戏、具身机械臂与视觉网格推理**，100% 本地运行、零云端 Token。

---

## 二、 两次差点翻车的真实踩坑复盘（也是最硬核的干货）

很多世界模型项目只晒成功指标，我们把在 4× H200 上亲手踩出的两个致命坑和解法完整公开：

### 踩坑 1：IDM 隐写串通坍塌 + Step 475 炸 `NaN`（`v0.1` → `v0.2`）

第一版我们用冻结的 `facebook/vjepa2-vitg-fpc64-384`（严格按 `[x_t, x_t]` 因果编码杜绝未来帧泄漏）+ 318M AdaLN-Zero Transformer 在三域真数据上联合训练。前 450 步三域验证集都在猛涨，**结果 Step 475 瞬间全线炸成 `NaN`**。

拆日志发现了极隐蔽的“作弊坍塌”：
* 训练集 `idm_loss` 暴跌到 `0.0073`，但验证集真实转移 `(z_t, z_{t+1})` 上的 `idm_loss` 还高达 `1.46–2.02`；
* 根因是第一版把**预测潜向量 `ẑ_{t+1}`** 直接喂给了 IDM，结果 Predictor 和 IDM 串通起来——Predictor 往 `ẑ_{t+1}` 里塞入尖峰状“动作暗号”，多步自回归叠加 16 层无界 AdaLN，直接把 BF16 Attention Logits 干爆。

**四重防坍塌修复方案（`v0.2`）**：
1. **QK-Norm（RMSNorm）+ `tanh` 有界 AdaLN + 单位方差超球面归一化**：每步预测强制投影回单位方差球面，数学上掐死自回归漂移和 `NaN`；
2. **解耦真值 IDM + 空间注意力池化**：IDM 严格只在真实 `(z_t, z_{t+1}, z_{t+1}-z_t)` 上训练，彻底切断串通作弊；
3. **Delta 增量方向余弦损失 + VICReg/SIGReg 混合正则**：显式监督转移向量 $\Delta \hat{z}_t = \hat{z}_{t+1} - z_t$ 的方向干掉“抄背景”，并用方差 + 协方差 + 随机投影高阶矩正则防止表征坍塌；
4. **反事实动作对比边际损失（Counterfactual Margin）**：每个 batch 混入错误动作 $a_{\text{wrong}}$，强迫真实动作预测误差显著低于错误动作误差。

效果立竿见影：**900 步零 `NaN`**，三域验证集 IDM 损失直接砍掉 **39%–51%**，`cf` 损失降到 `0.0033`。

### 踩坑 2：全局平均池化抹平 2D 空间坐标（2048 & Sokoban）

在端到端纯像素 `MicroJEPA`（13.8M，不依赖任何预训练模型）上，第一版 Sokoban 推箱子通关率只有 `6.7%`，哪怕世界模型本身像素探针误差已经低到 `0.010`！

罪魁祸首是一行 `z.mean(dim=1)`——把 `8×8` 空间 Token 平均掉，直接擦除了小蓝人、木箱和 2048 大数角落的 `(x, y)` 坐标！换成 **空间保真 2D ConvPool（`8×8 → 4×4`）+ 目标条件价值头 `V(z, z_goal)` + 潜空间循环记忆避障（Cycle-Avoidance）** 后，闭环成绩立刻大幅跃升。

---

## 三、 六大环境完整实测成绩单

### 第一幕：真实世界三域联合模型（321M 预测器 + 冻结 `V-JEPA 2 ViT-g-384`）

4× NVIDIA H200 上在 **5,883 条真实序列（35,298 帧）** 联合训练仅 **12 分 58 秒**，在 **1,454 条严格留出测试序列** 上实测：

| 赛道（严格留出真实测试集） | 1-Step 优于 Copy | 3-Step 自回归增益 | 1-Step CosSim | IDM MAE / 准确率 | Policy MAE / 准确率 | Reactive 速率 | KV-MPPI (`K=128`) | MPPI 优于随机 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Robotics（LIBERO）** | **+10.9%** | **+13.5%** | `0.9575` | `0.183` | `0.162` | **2,085 FPS** | `606.5 ms` | **+17.1%** |
| **Gaming（ViZDoom）** | **+19.9%** | **+24.1%** | `0.8523` | `0.197` / **50.4%** | `0.211` / **41.5%** | **2,098 FPS** | **`199.2 ms`** | **+2.8%** |
| **CUA Skydive（Mind2Web+AC）** | **+11.1%** | **+18.1%** | `0.8090` | `0.151` / **80.3%** | `0.152` / **78.0%** | **2,097 FPS** | `398.3 ms` | **+17.5%** |

![4x H200 训练与留出验证曲线](../assets/training_curves.png)

### 第二幕：端到端纯像素闭环基准（13.8M `MicroJEPA`，仅看 `64×64` RGB 像素）

无预训练模型、零符号网格输入；使用 Stop-Grad Mind's Eye 探针（零像素梯度反传进 JEPA）肉眼可视化潜空间想象画面：

| 纯像素闭环基准（`64×64` RGB） | Random 基线 | JEPA 1-Step 策略 | **JEPA 多步潜空间规划** | 实时速率 |
| :--- | :---: | :---: | :---: | :---: |
| **2048**（30 局完整未见种子） | `1,084.5` 均分（`10%` ≥256） | `2,751.5` 均分（单局最高 `10,064` / **`1024` 块！**） | **`3,672.0` 均分（`70%` ≥256，`36.7%` ≥512）** | **53–159 FPS** |
| **官方 ARC-AGI**（80 道未见 `evaluation/` 题） | `1.2%` 全对（`70.6%` 格子） | `20.0%` 全对（`80.2%` 格子） | **`95.0%` 精确全对（`99.9%` 格子）** | **20.2 ms / 题** |
| **Sokoban 推箱子**（60 个未见 7×7 关卡） | `3.3%` 通关 | **`48.3%` 通关（14.6× Random）** | `45.0%` 通关（3 步潜空间树） | **79–226 FPS** |

在我们的演示动图里最直观的一幕：**2048** 在把 `512` 稳稳锁在左上角后，面对第三排的 `4 | 4` 执行 `RIGHT`，JEPA 纯潜空间想象出的下一帧（Stop-Grad 探针还原）清清楚楚把两个 `4` 脑补合并成了右侧的橙色 `8`；而在 **官方 ARC-AGI** 未见网格上，3 步潜空间束搜索把精确解出率从 1 步策略的 `20.0%` 直接推到 **`95.0%`**。

---

## 四、 坦诚的局限与 `v0.3` 路线图

* **ARC-AGI 边界说明**：当前 `v0.2-beta` 评测的是在官方未见 `evaluation/` 网格上的多步视觉组合变换与闭环规划，尚未做 3-shot 示例隐式规则归纳（将在 `v0.3` 引入上下文规则潜向量编码器）。
* **真机桌面 Skydive 驱动**：目前 `SkydiveRuntime` 已实现流式潜空间循环、高危审批和人类键鼠瞬时让渡（Desktop Yield），下一步补齐 macOS / Linux / Windows 原生系统钩子与点击穿透浮层。
* **语音/文本目标编码**：接入轻量本地 `SigLIP / Whisper-Streaming`，打通“一句话本地零云端 Skydive”。

---

## 五、 立刻上手复现

```bash
git clone https://github.com/WayneJin0918/LatentDive.git
cd LatentDive
pip install -e ".[dev,bench]"
pytest -v tests/

# 单卡 2 分钟即可跑通 2048 / 官方 ARC-AGI / Sokoban 纯像素闭环！
python scripts/run_tiny_benchmarks.py --task arc
python scripts/run_tiny_benchmarks.py --task 2048
python scripts/run_tiny_benchmarks.py --task sokoban
```

欢迎 Star、提 Issue 或 PR，一起把 **JEPA-for-Control** 做成真正好玩的开源社区基建！
