# Traditional Automatic Control vs Reinforcement Learning vs JEPA: Speed & Accuracy Showdown (`v0.6`, `4× NVIDIA H200`)

> **Executive Summary:** Anyone evaluating `JEPA-for-Control` from robotics, autonomous driving, or game AI asks two blunt engineering questions:
> 1. *"Why not use **Traditional Automatic Control** (`PID / PD`, `MPPI`, `Kalman Filter + MPC`, `Grid A*`, `Template FSM`) — which needs zero training data and runs at `1,000–100,000 Hz`?"*
> 2. *"Why not use **Reinforcement Learning** (`PPO`, `GRU-PPO`, `DrQ-SAC`, `Offline IQL / TD3+BC`, `Dueling-DDQN`) — whose compiled policy runs a single forward pass in `~2 ms` (`500 Hz`)?"*
>
> In `v0.6` (`Wave F`), we implement non-strawman **Privileged-State & Pixels-Only (`64×64 RGB`) Classical Control pipelines** alongside **Online & Offline Pixel/State RL** (sharing the exact same `ConvSpatialEncoder` backbone and `DrQ` random-shift augmentation as JEPA) across **all 7 continuous and discrete probes** (`Push-T`, `Two-Room`, `Stateful GUI CUA`, `Driving + Bridge Occluder`, `Breakout`, `2048`, `Sokoban`). Every experiment measures hardware-synchronized latency (`mean / p50 / p99 ms/step`, `Hz`), training wall-clock time, interaction budget, live destructive training failures, and closed-loop accuracy.

---

## 1. Master Speed Spectrum (`0.001 ms` to `242 ms` on H200)

![Speed vs Accuracy Pareto & RL Representation Starvation](https://raw.githubusercontent.com/WayneJin0918/LatentLab/main/assets/card_v06_speed_accuracy_pareto.png)

| Control Paradigm | Representative Method | Input Modality | Step Latency (`ms/step`) | Control Rate (`Hz`) | Data Budget | H200 Train Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Privileged Classical Servo** | `Linear PD` / `Hybrid-PD` / `APF` / `1D Lead-PD` | Exact `(x, y, θ, v)` | **`0.001 – 0.032 ms`** | **`31k – 1.28M Hz`** | `0` | `0.0 s` |
| **Privileged Classical Planning** | `Symbolic BFS` / `7-Step MPC` / `Analytical MPPI` | Exact state + physics | **`0.007 – 1.25 ms`** | **`800 – 136k Hz`** | `0` | `0.0 s` |
| **Pixels-Only Classical Control** | `CV+PD` / `CV+Kalman+MPC` / `CV+Grid A*` / `CV+MPPI` | Raw `64×64 RGB` | **`0.094 – 3.72 ms`** | **`269 – 10,602 Hz`** | `0` | `0.0 s` |
| **Privileged State RL** | `State-SAC (80k)` Actor | Exact state vector | **`0.258 – 0.313 ms`** | **`3,192 – 3,872 Hz`** | `80k` online | `129 – 155 s` |
| **Model-Free / Offline Pixel RL** | `Pixel-PPO` / `GRU-PPO` / `DrQ-SAC` / `IQL` / `DDQN` | Raw `64×64 RGB` | **`1.85 – 2.51 ms`** | **`398 – 539 Hz`** | `20k – 100k` | `12 – 367 s` |
| **JEPA Amortized 0-Step Actor** | `CALI-JEPA Policy` / `GRU-JEPA Policy` / `JEPA+IQL` | Raw `64×64 RGB` | **`1.89 – 4.36 ms`** | **`229 – 530 Hz`** | `20k` offline | `92 – 190 s` |
| **JEPA Discrete Batched Search** | `Expectimax d=2` / `Tree d=3` / `Tree d=4 + LTT` | Raw `64×64 RGB` | **`9.43 – 15.93 ms`** | **`62.8 – 106.0 Hz`** | `20k` offline | `108 – 122 s` |
| **JEPA Continuous Spatial CEM** | `Fast CEM (N=24)` → `Deep CEM (N=192)` (`64` tokens) | Raw `64×64 RGB` | **`31.45 – 99.05 ms`** | **`10.1 – 31.8 Hz`** | `20k` offline | `137 – 190 s` |
| **Pixel Diffusion / VLM (`v0.4`)** | `FlowDiff-WM Beam` / `Qwen3.5-2B LoRA-SFT` | Raw `64×64 RGB` | **`95.0 – 242.0 ms`** | **`4.1 – 10.5 Hz`** | `20k` / `SFT` | `160 – 420 s` |

---

## 2. Continuous Control Showdown I: `Push-T` Contact & Visual Clutter (`C-01`, `C-01b`)

Raw artifacts: [`benchmarks/v06_C01_pusht_control_rl_jepa.json`](../../benchmarks/v06_C01_pusht_control_rl_jepa.json) · [`benchmarks/v06_C01b_jepa_pretrained_iql_isolation.json`](../../benchmarks/v06_C01b_jepa_pretrained_iql_isolation.json)

| Method | Family | Budget | Latency (`ms` / `Hz`) | **Clean SR (%)** | **+3 Distractors SR (%)** | **+3 Same-Hue Camouflage SR (%)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Privileged Linear PD` | Classical (State) | `0` | `0.007 ms` (`144k Hz`) | `2.5%` | `2.5%` | `2.5%` |
| `Privileged Geometric Hybrid-PD` | Classical (State) | `0` | `0.011 ms` (`94k Hz`) | `77.5%` | `77.5%` | `77.5%` |
| `Privileged Analytical MPPI (N=72, H=7)` | Classical (State) | `0` | `1.24 ms` (`808 Hz`) | **`85.0%`** | **`85.0%`** | **`85.0%`** |
| `Pixels CV (Color/PCA/3rd-Mom) + Hybrid-PD` | Classical (Pixels) | `0` | `0.34 ms` (`2,932 Hz`) | `42.5%` | `52.5%` | **`2.5%`** (`-50.0 pts`) |
| `Pixels CV + Analytical MPPI (N=72, H=7)` | Classical (Pixels) | `0` | `2.11 ms` (`473 Hz`) | **`70.0%`** | **`57.5%`** | **`2.5%`** (**`-67.5 pts` collapse!**) |
| `Privileged State-SAC (80k)` | Online RL (State) | `80k` | `0.31 ms` (`3,192 Hz`) | `17.5%` (`cov 0.72`) | — | — |
| `Online Pixel-PPO (20k → 100k)` | Online RL (Pixels) | `20k / 100k` | `2.03 ms` (`494 Hz`) | `0.0% → 2.5%` | `0.0% → 0.0%` | `0.0% → 2.5%` |
| `Online DrQ-SAC (20k → 80k)` | Online RL (Pixels) | `20k / 80k` | `2.24 ms` (`447 Hz`) | `0.0% → 7.5%` | `2.5% → 5.0%` | `0.0% → 0.0%` |
| `Scratch Offline Pixel-IQL (20k)` | Offline RL (Pixels) | `20k` | `2.16 ms` (`463 Hz`) | `0.0%` | `0.0%` | `0.0%` |
| `Scratch Offline Pixel-TD3+BC (20k)` | Offline RL (Pixels) | `20k` | `2.15 ms` (`466 Hz`) | `0.0%` | `0.0%` | `0.0%` |
| **`Frozen CALI-JEPA + Offline Latent-IQL`** | **JEPA + RL (`C-01b`)** | **`20k`** | **`2.36 ms` (`424 Hz`)** | — | **`15.0%`** (`+15 pts` vs Scratch IQL!) | — |
| **`CALI-JEPA Reactive Policy (0-step)`** | **JEPA (Pixels)** | **`20k`** | **`2.30 ms` (`435 Hz`)** | **`42.5%`** | **`32.5%`** | `12.5%` |
| **`CALI-JEPA Policy-CEM (N=96..192)`** | **JEPA + Search** | **`20k`** | **`68–99 ms` (`10–15 Hz`)** | `35.0%` (`cov 0.60`) | **`45.0%`** (`cov 0.64`) | **`32.5%`** (**`13×` CV+MPPI!**) |

### Key Takeaways from `Push-T`
1. **Simple Linear PID/PD fails (`2.5%`) even with privileged state**, because non-prehensile pushing requires hybrid contact-detour switching and lever-arm torque control (`Hybrid-PD = 77.5%`, `Analytical MPPI = 85.0%`).
2. **When visual color segmentation holds (`Clean`), `Classical CV + Analytical MPPI` (`70.0% @ 3.7 ms`, `0` data) beats every `20k–100k` learned method.** However, as soon as background distractors share foreground cobalt/green hues (`camouflaged_3`), **Classical CV collapses by `-67.5 pts` (`70.0% → 2.5%`)**, whereas **`CALI-JEPA + CEM` recovers `12.5% → 32.5%`** by identifying controllable bodies through **action-conditioned causal dynamics** rather than RGB thresholds.
3. **Causal Proof of RL's Visual Representation Starvation (`C-01b`):** Scratch `Offline Pixel-IQL` gets **`0.0%`** on `Push-T` (`20k`) and **`0.0%`** on `Two-Room` (`20k`) because `1` scalar TD reward bit per step cannot organize a `64×64` CNN encoder. Freezing `CALI-JEPA`'s encoder and running the **exact same `Offline IQL` in latent space (`10.3–11.2 s` training)** lifts `Two-Room` from **`0.0% → 57.5% @ 2.13 ms (470 Hz)`** and `Push-T + Distractors` from **`0.0% → 15.0% @ 2.36 ms`**.

---

## 3. Continuous Control Showdown II: Runtime Safety, Destructive GUI RL & Driving Occlusion (`C-02`, `C-03`, `C-03b`)

![Runtime Hazard Avoidance, GUI Destructive RL & Driving Occlusion](https://raw.githubusercontent.com/WayneJin0918/LatentLab/main/assets/card_v06_safety_adaptation_pomdp.png)

Raw artifacts: [`benchmarks/v06_C02_tworoom_hazard_and_gui.json`](../../benchmarks/v06_C02_tworoom_hazard_and_gui.json) · [`benchmarks/v06_C03_driving_occlusion_control_rl_jepa.json`](../../benchmarks/v06_C03_driving_occlusion_control_rl_jepa.json) · [`benchmarks/v06_C03b_driving_no_cali_ablation.json`](../../benchmarks/v06_C03b_driving_no_cali_ablation.json)

### A. `Two-Room Doorway` + Zero-Shot Runtime Red Hazard Injection (`0` Retraining)
| Method | Latency (`ms` / `Hz`) | Normal SR (%) | **0-Shot Runtime Hazard Crash (%)** | **0-Shot Runtime Hazard SR (%)** |
| :--- | :---: | :---: | :---: | :---: |
| `Classical APF / PID (Potential Field)` | `0.003 ms` (`296k Hz`) | `0.0%` (wall deadlock) | `0.0%` (stuck at wall) | `0.0%` |
| **`Pixels CV + 32×32 Grid A* + PD`** | **`0.65 ms` (`1,545 Hz`)** | **`100.0%`** | **`0.0%`** | **`100.0%`** |
| `Online DrQ-SAC (20k → 80k)` | `2.06 ms` (`486 Hz`) | `18.0% →` **`100.0%`** | **`90.0%` CRASH!** | `0.0%` |
| `Scratch Offline Pixel-IQL (20k)` | `2.18 ms` (`458 Hz`) | `0.0%` | `0.0%` | `0.0%` |
| **`Frozen JEPA + Offline Latent-IQL (20k)`** | **`2.13 ms` (`470 Hz`)** | **`57.5%`** | — | — |
| `JEPA Pure CEM-L2` | `49.7 ms` (`20.1 Hz`) | `0.0%` (wall L2 trap) | `2.0%` | `0.0%` |
| `JEPA Policy-CEM (No Hazard Repulsion)` | `78.4 ms` (`12.8 Hz`) | `54.0%` | `82.0%` | `0.0%` |
| **`JEPA Policy-CEM + 0-Shot Latent z_avoid`** | **`80.1 ms` (`12.5 Hz`)** | `54.0%` | **`20.0%` (`4.1×` fewer crashes!)** | `0.0%` *(visual OOD stall)* |

- **Honest Double Lesson:** Model-free `Online DrQ-SAC (80k)` masters the training room (`100.0% @ 2.06 ms`), but because its policy `a = π(x)` is compiled into weights with no test-time rollout, dropping a red hazard zone after the doorway causes a **`90.0%` crash rate**. Adding zero-shot repulsive cost `z_avoid = encode_target(x_hazard)` inside `JEPA CEM` **cuts hazard crashes `4.1×` (`82.0% → 20.0%`) with zero gradient updates** — yet `SR` still drops to `0.0%` because the bright red circle creates an out-of-distribution pixel shift that stalls the unadapted encoder/prior, whereas explicit 2D spatial mapping (`CV + Grid A*`) achieves **`100.0%` SR (`0.0%` crash)**.

### B. `Stateful GUI CUA`: Accuracy vs Live Destructive `[Delete]` Clicks During Training
| Method | Latency (`ms` / `Hz`) | Clean GUI SR (%) | **+ Animated Ad SR (%)** | Test `[Delete]` Trap (%) | **Live `[Delete]` Clicks in Training** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Zero-Rule Pixel-Diff PD Servo` | `0.14 ms` (`6,973 Hz`) | `0.0%` | `0.0%` | `0%` clean / **`100%` ad!** | `0` |
| `Hardcoded Color-Template FSM + PD` | `0.11 ms` (`9,056 Hz`) | **`100.0%`** | **`100.0%`** *(breaks on theme change)* | `0.0%` | `0` |
| `Online Pixel-PPO (100k)` | `1.99 ms` (`502 Hz`) | `0.0%` | `0.0%` | `0.0%` | **`61 – 65` destructive episodes!** |
| `Online DrQ-SAC (80k)` | `2.03 ms` (`494 Hz`) | `0.0%` | `0.0%` | `0.0%` | **`127 – 135` destructive episodes!** |
| `Offline Pixel-IQL / TD3+BC (20k)` | `2.10 ms` (`476 Hz`) | `0.0%` | `0.0%` | **`14.0% – 32.0%`** | `0` |
| **`Task-Grounded CALI-JEPA Policy (20k)`** | **`2.19 ms` (`457 Hz`)** | **`70.0%`** | **`42.0%`** | **`0.0%`** | **`0` (100% offline safe!)** |

### C. `Autonomous Driving + Overhead Bridge Occluder`: Kalman Filter vs Recurrent RL vs `GRU-JEPA`
| Method | Latency (`ms` / `Hz`) | **Clean Bridge SR (%)** | **+ Roadside Crimson Clutter SR (%)** | **Live Vehicle Crashes in Training** |
| :--- | :---: | :---: | :---: | :---: |
| `Privileged True-State 7-Step MPC` | `0.007 ms` (`136k Hz`) | `78.0%` | `78.0%` | `0` |
| `Pixels CV + Memoryless IDM/PD` | `0.11 ms` (`9,371 Hz`) | `16.0%` (`84%` crash) | `14.0%` (`86%` crash) | `0` |
| **`Pixels CV + Kalman Filter + 7-Step MPC`** | **`0.25 ms` (`4,000 Hz`)** | **`100.0%`** (`0%` crash!) | `62.0%` (**`-38.0 pts` clutter spoof!**) | `0` |
| `Online Markov Pixel-PPO (100k)` | `2.18 ms` (`458 Hz`) | `74.0%` | `38.0%` | **`3,822 – 3,907` crashes!** |
| `Online Temporal GRU-Pixel-PPO (20k)` | `2.07 ms` (`483 Hz`) | `66.0%` | `70.0%` | **`770 – 861` crashes!** |
| `Online DrQ-SAC (80k, single-frame)` | `2.02 ms` (`496 Hz`) | `82.0%` | **`6.0%`** (`94%` crash!) | **`1,876 – 7,800` crashes!** |
| `Offline Markov Pixel-IQL / TD3+BC (20k)` | `2.08 ms` (`480 Hz`) | `6.0% – 12.0%` | `4.0% – 8.0%` | `0` |
| **`Temporal GRU-JEPA Reactive (W=6, 20k)`** | **`3.82 ms` (`262 Hz`)** | **`78.0%` (`80.0%` w/o CALI)** | **`82.0%`** (**#1 under clutter!**) | **`0` (100% offline safe!)** |
| `Temporal GRU-JEPA Policy-CEM (W=6)` | `71.1 ms` (`14.1 Hz`) | `16.0%` w/ CALI → `38.0%` w/o CALI | `32.0%` w/ CALI → `38.0%` w/o CALI | `0` |

- **New Discovery — The Exogenous Hazard Paradox of `CALI` (`C-03` vs `C-03b`):** In single-agent manipulation (`Push-T`), uncontrollable motion = background noise, so `CALI`'s inverse-dynamics bottleneck boosts `CEM` planning. In **multi-agent traffic (`Driving`)**, oncoming cross-traffic cars are *also* uncontrollable by the ego steering wheel yet are **lethal collision hazards**: enabling `CALI` suppresses cross-traffic in multi-step `CEM` rollouts (`38.0% → 16.0%` clean SR), and rolling out `predict_next` without advancing the `GRU` hidden state underperforms the **`3.82 ms` (`262 Hz`) `Temporal GRU-JEPA Reactive Policy` (`82.0%` SR under clutter, `+20.0 pts` above `Classical CV + Kalman + MPC`'s `62.0%` and `0` training crashes vs `DrQ-SAC`'s `7,800` crashes!)**.

---

## 4. Discrete Reflex → Tactical → Combinatorial Spectrum (`C-04`, `C-04c`)

![Discrete Reflex vs Tactical vs Combinatorial Showdown](https://raw.githubusercontent.com/WayneJin0918/LatentLab/main/assets/card_v06_discrete_and_decision_map.png)

Raw artifacts: [`benchmarks/v06_C04_discrete_arcade_and_latency_matrix.json`](../../benchmarks/v06_C04_discrete_arcade_and_latency_matrix.json) · [`benchmarks/v06_C04c_discrete_task_grounded_jepa.json`](../../benchmarks/v06_C04c_discrete_task_grounded_jepa.json)

| Method | Modality | Budget | **`Breakout` Bricks (`ms/step`)** | **`2048` Mean Score (`ms/step`)** | **Unseen `Sokoban` SR (`ms/step`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Classical Lead-PD / Symb. 2-Ply / BFS` | Pixels (`Breakout`) / **Oracle Sim** (`2048`, `Sokoban`) | `0` | **`12.28 ± 1.32` (`0.094 ms`)** | **`8,845.6` (`2.46 ms`, Sim)** | **`100.0%` (`0.11 ms`, Sim)** |
| `Online Pixel-PPO (20k)` | Pixels | `20k` | `2.27 ± 1.01` (`2.23 ms`) | `2,208.3` (`2.23 ms`) | `0.0%` (`2.98 ms`) |
| `Online Pixel-PPO (100k = 5× data)` | Pixels | `100k` | **`12.43 ± 1.89` (`1.88 ms`)** | `930.5` *(value collapse)* | `0.0%` (`1.85 ms`) |
| `Online Dueling-DDQN + DrQ (80k = 4× data)` | Pixels | `80k` | `2.27 ± 1.01` (`2.11 ms`) | `2,508.8` (`2.20 ms`) | `2.0%` (`2.02 ms`) |
| `Detached Micro-JEPA Policy (20k)` | Pixels | `20k` | `2.25 ± 0.87` (`1.89 ms`) | `2,660.4` (`2.35 ms`) | `36.0%` (`2.08 ms`) |
| **`Task-Grounded Micro-JEPA 0-Step (20k)`** | **Pixels** | **`20k`** | `8.43 ± 1.79` (`2.01 ms`) | `2,656.9` (`2.06 ms`) | **`64.0%` (`2.14 ms`)** |
| **`Task-Grounded Micro-JEPA + Tree Search (20k)`** | **Pixels** | **`20k`** | `8.47 ± 1.92` (`9.43 ms`) | **`3,109.6`** (`12.1 ms`; **`4,909` w/ WTA `K=3`**) | **`66.0%` (`15.9 ms`, `33×` DDQN!)** |

---

## 5. Practical Engineering Decision Rules: When to Use Control vs RL vs JEPA

1. **Use Traditional Automatic Control (`PID/PD`, `Kalman+MPC`, `Grid A*`, `MPPI`, `Template FSM`)** when physical coordinates or clean, un-spoofed visual segmentation (`Clean Push-T`, `Clean Bridge Occlusion`, `2D Obstacle Navigation`, `Breakout`, fixed-theme RPA) are available: it runs at **`300–10,000+ Hz` (`0.09–3.7 ms`)** with **zero training data**.
2. **Use Online Model-Free RL (`PPO`, `GRU-PPO`, `DrQ-SAC`)** when you have a **fast, crash-safe simulator (`100k+` interactive steps)**, dense rewards, and need **`500 Hz` (`~2 ms`) reflex execution** without combinatorial deadlocks (`Breakout PPO-100k = 12.43`, `Clean Driving DrQ-SAC-80k = 82.0%`). Never run online RL exploration directly on destructive real interfaces (`61–135` `[Delete]` clicks, `7,800` vehicle crashes).
3. **Use `JEPA` (and `JEPA Encoder + Offline RL / Fast Latent Search`)** when:
   - You only have **scarce offline mixed logs (`~20k` transitions)** where scratch `Pixel-IQL / TD3+BC` collapses to `0%` from scalar-TD representation starvation (`JEPA + Latent-IQL` jumps **`0.0% → 57.5% @ 2.13 ms / 470 Hz`**);
   - Visual clutter / same-hue camouflage or `96%`-static `3×3` GUI cursors break classical OpenCV trackers (`Push-T Camouflage: CV+MPPI 2.5% vs CALI-JEPA CEM 32.5%`; `GUI+Ad: RL 0% vs Grounded JEPA 42%–70%`; `Driving+Clutter: KF+MPC 62% vs GRU-JEPA 82%`);
   - The task requires **combinatorial multi-step lookahead or zero-shot runtime hazard repulsion** (`Unseen Sokoban: PPO/DDQN 0%–2% vs JEPA Tree+LTT 66%`; `Two-Room Runtime Hazard: DrQ-SAC 90% crash vs JEPA + z_avoid 20% crash`).
