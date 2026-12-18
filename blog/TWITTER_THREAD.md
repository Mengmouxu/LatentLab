# LatentDive v0.2.0-beta — Twitter / X Thread (Matched 1-to-1 with Repo & Blog)

> **Structure:** Tweet 1 opens immediately with the 12s live demo + core JEPA thesis (*fastest + strongest latent-space search, still has rough edges, worth pushing forward*). Every reply is ultra-brief (2–4 crisp lines) pointing to one matched visual + one matched blog section.

---

## English Thread (Primary — Global X / 10k-Star Push)

### Tweet 1 (Main Post) — Attach: `assets/latentdive_x_demo.mp4`
> JEPA is the fastest algorithm I've ever seen — and the strongest at searching through latent space.
>
> Yes, it still has rough edges today, but it's 100% worth pushing forward.
>
> Tonight I'm open-sourcing **LatentDive v0.2.0-beta** (Apache-2.0): one anti-collapse JEPA world model forged on 4 local H200s across 6 environments — Robotics, 3D FPS, Desktop CUA (Skydive), 2048, Official ARC-AGI, and Sokoban.
>
> Repo: https://github.com/WayneJin0918/LatentDive 🧵👇

---

### Reply 1 (Speed + Latent Search) — Attach: `assets/latentdive_beta_banner.png`
> **1/ Why JEPA feels like a cheat code for search & speed**
>
> Stop generating pixels → search in compact latent space instead.
>
> • Reactive policy: **2,095 FPS** (0.48 ms) locally, 0 cloud tokens
> • Multi-step latent search: **20 ms** for 3-step beam search on ARC-AGI, **199 ms** for K=128 KV-Cached MPPI on ViZDoom
>
> Blog §1: [Why JEPA](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#1-the-bet-why-jepa-instead-of-another-cloud-vlm)

---

### Reply 2 (Real-World 321M V-JEPA 2) — Attach: `assets/tri_domain_hero.png`
> **2/ One 321M causal V-JEPA 2 predictor across 3 real worlds**
>
> Trained on 5,883 real trajectories on 4× H200 (13 min!) and tested strictly held-out:
> • LIBERO Robotics: **+13.5%** 3-step rollout gain, **+17.1%** MPPI gain
> • ViZDoom 3D FPS: **+24.1%** rollout gain, **50.4%** 18-way IDM acc
> • Mind2Web + AndroidControl CUA: **80.3%** IDM / **78.0%** policy event acc, **+17.5%** MPPI gain
>
> Blog §3 (Act I): [Macro Tri-Domain](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#act-i-real-world-multi-embodiment-321m-causal-predictor--frozen-v-jepa-2-vit-g-384)

---

### Reply 3 (Closed-Loop Pixel Proof: ARC-AGI / 2048 / Sokoban) — Attach: `assets/tiny_benchmarks_hero.png`
> **3/ Proof that latent search beats 1-step reflexes (raw 64×64 RGB, no pretrained encoder)**
>
> • Official ARC-AGI (`evaluation/`): 1-step `20.0%` → 3-step latent beam **`95.0%` exact solve** (`99.9%` cell acc)
> • 2048: 1-step `2,751` → 3-step tree **`3,672` avg** (`36.7%` ≥512, peak `10,064` / `1024` tile!)
> • Sokoban: `3.3%` random → **`48.3%` solved** (`14.6×` random)
>
> Blog §3 (Act II): [Closed-Loop MicroJEPA](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#act-ii-end-to-end-closed-loop-pixel-to-latent-planning-138m-microjepa-raw-6464-rgb-only)

---

### Reply 4 (The Rough Edges We Fixed) — Attach: `assets/training_curves.png`
> **4/ The rough edges: how our v0.1 collapsed (and how v0.2 fixed it)**
>
> Our v0.1 hit `NaN` at Step 475 due to steganographic IDM collusion + unnormalized AdaLN, and global pooling wrecked 2048/Sokoban spatial coords.
>
> Fixing it with **QK-Norm + Decoupled GT-IDM + VICReg/SIGReg + Counterfactual Action Margin + Spatial ConvPool** gave zero NaNs and cut Val IDM loss by 39–51%.
>
> Blog §2: [Two Engineering Post-Mortems](https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md#2-two-engineering-post-mortems-that-almost-broke-everything)

---

### Reply 5 (Honest Limits + Full Blog & Repo) — No attachment (clean link card!)
> **5/ What's still imperfect — and why we're keeping going**
>
> Today's JEPA still needs better few-shot rule induction on ARC-AGI, native OS Skydive drivers, and voice/text goal conditioning. That's the `v0.3` roadmap.
>
> Full engineering blog + honest failure post-mortem:
> • EN Blog: https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md
> • 中文长文: https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_ZH.md
> • Release `v0.2.0-beta`: https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta

---
---

## 中文版 Thread（适合中文 X / 即刻 / 小红书同步发）

### 主贴 — 附视频：`assets/latentdive_x_demo.mp4`
> JEPA 是我见过**最快**、而且在**潜在空间（Latent Space）范围搜索能力最强**的算法。
>
> 它现在确实还有一些小毛病（比如容易坍塌、开放语义规划还不够完善），但绝对值得我们继续往下深挖。
>
> 今晚把 **LatentDive v0.2.0-beta** 开源出来（Apache-2.0）：本地 4 张 H200 炼的防坍塌 JEPA 世界模型，一口气跑通 6 个环境——LIBERO 机械臂、ViZDoom 3D FPS、Mind2Web 桌面 Skydive、2048、官方 ARC-AGI 和 Sokoban。
>
> 仓库：https://github.com/WayneJin0918/LatentDive 🧵👇

### Reply 1（速度与潜空间搜索）— 附图：`assets/latentdive_beta_banner.png`
> **1/ 为什么 JEPA 搜索又快又强？**
>
> 不生成像素，直接在紧凑空间潜向量里并行推演未来。
> • Reactive 策略：**2,095 FPS**（0.48ms），零云端 Token
> • 多步潜空间搜索：ARC-AGI 3 步束搜索仅 **20ms**，ViZDoom 128 条轨迹并行 KV-MPPI 仅 **199ms**
>
> 详见 Blog 第一节：`blog/LATENTDIVE_BETA_BLOG_ZH.md`

### Reply 2（真实世界三域 321M V-JEPA 2）— 附图：`assets/tri_domain_hero.png`
> **2/ 一个 321M 因果预测器打通 3 个真实世界赛道**
>
> 4× H200 训了 13 分钟（5,883 条真轨迹），严格留出测试集结果：
> • LIBERO 机械臂：3 步 Rollout **+13.5%**，MPPI **+17.1%**
> • ViZDoom FPS：Rollout **+24.1%**，18 类动作 IDM **50.4%**
> • 桌面 CUA Skydive：IDM **80.3%** / 策略 **78.0%**，MPPI **+17.5%**

### Reply 3（纯像素闭环小基准：ARC-AGI / 2048 / Sokoban）— 附图：`assets/tiny_benchmarks_hero.png`
> **3/ 纯 64×64 像素闭环实证：潜空间搜索吊打单步反射**
>
> • 官方 ARC-AGI 未见评估集：1 步 `20.0%` → 3 步潜空间束搜索 **`95.0%` 精确全对**（格子准确 `99.9%`）
> • 2048：1 步 `2,751` → 3 步树搜索 **`3,672` 均分**（`36.7%` ≥512，最高 **`10,064` 分合成 `1024` 块**）
> • Sokoban 推箱子：`3.3%` 随机 → **`48.3%` 通关**（14.6×）

### Reply 4（我们踩过的坍塌坑与解法）— 附图：`assets/training_curves.png`
> **4/ 坦白局：v0.1 确实炸了，也顺手把防坍塌做扎实了**
>
> v0.1 在第 475 步炸成 `NaN`（IDM 隐写串通作弊 + 无界 AdaLN），全局平均池化还抹平了 2048/Sokoban 的空间坐标。
>
> v0.2 换成 **QK-Norm + 解耦真值 IDM + VICReg/SIGReg + 反事实动作边际 + 空间 ConvPool** 后全程零 NaN，三域验证 IDM 误差直接降了 39%–51%。

### Reply 5（不足之处 + 完整 Blog 与 Beta 链接）
> **5/ 还有哪些小毛病？以及接下来的 v0.3**
>
> 目前还没做 ARC-AGI 3-shot 隐式规则归纳、真机 OS Skydive 驱动和语音目标编码——这些都在 v0.3 路线图里。
>
> 完整中英文开源长文 & Beta Release：
> • 中文长文：https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_ZH.md
> • EN Blog：https://github.com/WayneJin0918/LatentDive/blob/main/blog/LATENTDIVE_BETA_BLOG_EN.md
> • Release：https://github.com/WayneJin0918/LatentDive/releases/tag/v0.2.0-beta
