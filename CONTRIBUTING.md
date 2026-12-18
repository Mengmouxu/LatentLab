# Contributing to LatentDive

We love contributions! **LatentDive** aims to be the cleanest, fastest open-source **JEPA-for-Control** workbench spanning Desktop CUA (Skydive), Gaming, and Robotics.

## High-Impact `good first issue` Areas

1. **New Encoders (`latentdive/encoders/`)**: Add drop-in adapters for `V-JEPA 2.1`, `LeWM` (SIGReg end-to-end JEPA), `DINOv3`, or Apple Silicon `MLX` encoders.
2. **New Embodiment Adapters (`latentdive/adapters/`)**: Plug in dual-arm humanoid actions, steering/throttle autonomous driving (`NAVSIM`), or richer browser DOM actions.
3. **Live OS Desktop Backends (`latentdive/runtime/`)**: Connect `SkydiveRuntime` to macOS (`ScreenCaptureKit` + Accessibility), Windows (`DXGI` + `UIA`), or Linux (`PipeWire` + `ydotool` / `xdotool`) with click-through overlay drawing.
4. **Closed-Loop Simulators (`benchmarks/`)**: Add closed-loop evaluation wrappers for `LIBERO`, `SimplerEnv`, `ViZDoom`, `Procgen`, and `OSWorld`.

## Development Setup

```bash
git clone https://github.com/WayneJin0918/LatentDive.git
cd LatentDive
pip install -e ".[dev]"
pytest -v tests/
```

## Pull Request Checklist

- Keep core modules minimal, typed, and free of heavy unnecessary dependencies.
- Add or update unit tests in `tests/` (must pass on CPU for CI).
- If adding a benchmark or dataset recipe, document exact reproduction commands in `docs/BENCHMARKS.md`.
