# Universal Game SDK & Minecraft (MC) Interface (`v0.3`)

LatentDive `v0.3` turns our anti-collapse JEPA world model into a plug-and-play **Universal Gaming & Minecraft SDK** supporting:
1. **Minecraft (`MC`)**: `MineRL` / `MineDojo` Gym bridge, OpenAI `VPT` (`.mp4 + .jsonl`) trajectory shard parser, Zero-Mod **Live Desktop Minecraft 20 Hz Skydive Bridge** with instant human keyboard/mouse yield, and our built-in pure-Python 3D raycasted **`MiniCraft3DEnv`** (zero JVM needed!).
2. **Any Gymnasium / Atari ALE / Procgen / ViZDoom Environment**: one-line `GymnasiumGameBridge`.
3. **Built-In Zero-Dependency Closed-Loop Pixel Games**: `MiniCraft3DEnv`, `SnakeWorldEnv`, `BreakoutWorldEnv`, `Game2048Env`, `ARCWorldEnv`, `SokobanEnv`.

---

## 1. Minecraft (`MC`) Action Space Mapping (`UnifiedActionAdapter`)

`MinecraftActionCodec` ([`latentdive/adapters/minecraft.py`](../latentdive/adapters/minecraft.py)) maps the exact **20 Hz OpenAI VPT / MineRL / MineDojo** action space losslessly into LatentDive's `Domain.GAMING` slot (`action_cont: (9,)`, `action_disc1: 18 macro skills`) — zero architecture changes required to fine-tune the `321M` macro `V-JEPA 2` world model on Minecraft!

| `action_cont` Index | Field | Range | Notes |
| :---: | :--- | :---: | :--- |
| `0` | `forward - back` | `[-1, +1]` | Longitudinal movement (`W` / `S`) |
| `1` | `right - left` | `[-1, +1]` | Lateral strafe (`D` / `A`) |
| `2` | `dyaw / 30.0` | `[-1, +1]` | Camera horizontal delta (`±30°` per tick) |
| `3` | `dpitch / 30.0` | `[-1, +1]` | Camera vertical delta (`±30°` per tick) |
| `4` | `jump` | `{0, 1}` | `Space` |
| `5` | `sprint` | `{0, 1}` | `Left Ctrl` |
| `6` | `sneak` | `{0, 1}` | `Left Shift` |
| `7` | `attack` | `{0, 1}` | Left mouse click (chop / mine / fight) |
| `8` | `use` | `{0, 1}` | Right mouse click (place / interact) |

---

## 2. Quickstart Examples

### A. Run Built-In 3D First-Person `MiniCraft3D` (Zero JVM, 64px RGB -> JEPA-V)
```python
import torch
from latentdive.adapters import UniversalJEPAGameAgent
from latentdive.envs import MiniCraft3DEnv
from latentdive.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel

ckpt = torch.load("outputs/v03_games/micro_jepa_minicraft.pt", map_location="cuda", weights_only=False)
model = MicroJEPAWorldModel(MicroJEPAConfig(**ckpt["config"])).cuda().eval()
model.load_state_dict(ckpt["model"])

env = MiniCraft3DEnv(seed=42)
agent = UniversalJEPAGameAgent(model, action_names=env.action_names, planner="expectimax", depth=3)
summary = agent.run_episode(env, max_steps=80, seed=42)
print(summary)
```

### B. Connect Real `MineRL` or `MineDojo`
```python
from latentdive.adapters import MineRLBridge, UniversalJEPAGameAgent

# Requires `pip install minerl` (or backend="minedojo")
mc_env = MineRLBridge(env_id="MineRLTreechop-v0", backend="minerl", obs_size=64, action_repeat=4)
obs = mc_env.reset()
act_idx, telemetry = agent.act(obs)
res = mc_env.step(act_idx)
```

### C. Parse OpenAI VPT `.jsonl` Contractor Gameplay into LatentDive `GAMING` Tensors
```python
from pathlib import Path
from latentdive.adapters import parse_vpt_jsonl

action_cont, action_disc1 = parse_vpt_jsonl(Path("cheeky-cornflower-setter.jsonl"))
# action_cont: (T, 9) float32, action_disc1: (T,) int64 in [0..17] -> ready for V-JEPA 2 DDP training!
```

### D. Zero-Mod Live Desktop Minecraft 20 Hz Bridge (With Instant Human Yield)
```python
from latentdive.adapters import LiveMinecraftOSBridge, MinecraftActionCodec

bridge = LiveMinecraftOSBridge(capture_fn=my_screen_grab, emit_fn=my_wasd_mouse_emitter, tick_hz=20.0)
frame = bridge.capture_frame(size=384)
act_idx, _ = agent.act(frame)
mc_action = MinecraftActionCodec.from_core8_index(act_idx)
bridge.dispatch(mc_action)

# Any real player key/mouse event immediately yields control:
bridge.notify_human_input()
```

### E. Wrap Any `Gymnasium` / `Atari ALE` / `Procgen` Game
```python
import gymnasium as gym
from latentdive.adapters import GymnasiumGameBridge, UniversalJEPAGameAgent

env = GymnasiumGameBridge(gym.make("ALE/Breakout-v5", render_mode="rgb_array"), obs_size=64, frame_skip=4)
summary = agent.run_episode(env, max_steps=500, seed=0)
```
