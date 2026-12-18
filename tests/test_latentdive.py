"""Unit tests for LatentDive core components (CPU-safe for GitHub Actions CI)."""

import torch

from latentdive.adapters.actions import Domain, MAX_CONT_DIM
from latentdive.encoders.vjepa2 import overlay_cua_cursor
from latentdive.envs.game2048 import Game2048Env
from latentdive.envs.sokoban import SokobanEnv
from latentdive.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from latentdive.models.predictor import LatentDiveConfig, LatentDiveWorldModel
from latentdive.planner.mppi import LatentMPPIPlanner
from latentdive.runtime.skydive import SkydiveRuntime


def _tiny_model() -> LatentDiveWorldModel:
    cfg = LatentDiveConfig(
        latent_dim=64,
        spatial_h=4,
        spatial_w=4,
        d_model=64,
        n_layers=2,
        n_heads=4,
        context_frames=3,
        rollout_horizon=3,
    )
    return LatentDiveWorldModel(cfg).eval()


def test_kv_cache_matches_non_cached_rollout() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    b, t_ctx, h, s, d = 2, 3, 3, 16, 64
    z_ctx = torch.randn(b, t_ctx, s, d)
    dom = torch.tensor([int(Domain.ROBO), int(Domain.CUA)])
    a_cont = torch.randn(b, t_ctx + h - 1, MAX_CONT_DIM)
    a_d1 = torch.randint(0, 6, (b, t_ctx + h - 1))
    a_d2 = torch.randint(0, 16, (b, t_ctx + h - 1))

    with torch.no_grad():
        out_kv = model.rollout(z_ctx, dom, a_cont, a_d1, a_d2, horizon=h, use_kv_cache=True)
        out_raw = model.rollout(z_ctx, dom, a_cont, a_d1, a_d2, horizon=h, use_kv_cache=False)

    assert out_kv.shape == (b, h, s, d)
    assert torch.allclose(out_kv, out_raw, atol=1e-4, rtol=1e-4)


def test_joint_loss_backward_all_domains() -> None:
    model = _tiny_model().train()
    batch = {
        "latents": torch.randn(3, 6, 16, 64),
        "domain_id": torch.tensor([int(Domain.ROBO), int(Domain.GAMING), int(Domain.CUA)]),
        "action_cont": torch.randn(3, 5, MAX_CONT_DIM),
        "action_disc1": torch.tensor([[0, 0, 0, 0, 0], [1, 2, 3, 4, 5], [1, 2, 3, 0, 1]]),
        "action_disc2": torch.randint(0, 128, (3, 5)),
    }
    loss, metrics = model(batch)
    assert torch.isfinite(loss)
    assert all(k in metrics for k in ("loss_1step", "loss_rollout", "loss_idm", "loss_policy"))
    loss.backward()


def test_cua_cursor_overlay_changes_pixels() -> None:
    frames = torch.zeros(1, 2, 3, 64, 64)
    xy = torch.tensor([[[0.5, 0.5], [0.25, 0.75]]])
    out = overlay_cua_cursor(frames, xy, radius_px=6)
    assert out.sum().item() > 0.0


def test_mppi_and_skydive_runtime_yield() -> None:
    model = _tiny_model()
    planner = LatentMPPIPlanner(model, num_samples=8, horizon=2, iterations=2)
    z_ctx = torch.randn(1, 3, 16, 64)
    z_goal = torch.randn(1, 1, 16, 64)
    act, cost = planner.plan_continuous(z_ctx, z_goal, Domain.CUA, action_dim=4, action_low=0.0, action_high=1.0)
    assert act.shape == (4,)
    assert cost >= 0.0

    rt = SkydiveRuntime(model, mode="reactive")
    res = rt.step(z_ctx[:, -1:], z_goal)
    assert res is not None and 0.0 <= res.x_norm <= 1.0
    rt.notify_human_input()
    assert rt.step(z_ctx[:, -1:], z_goal) is None


def test_micro_jepa_and_tiny_envs() -> None:
    env2 = Game2048Env(seed=1)
    img2 = Game2048Env.render_rgb(env2.board, size=64)
    assert img2.shape == (64, 64, 3)

    envs = SokobanEnv(size=7, num_boxes=1, seed=1)
    imgs = SokobanEnv.render_rgb(envs.to_grid(), size=64)
    assert imgs.shape == (64, 64, 3)

    cfg = MicroJEPAConfig(num_actions=4, latent_dim=64, n_layers=1, n_heads=4, goal_conditioned=False)
    m = MicroJEPAWorldModel(cfg)
    x = torch.rand(2, 3, 3, 64, 64)
    a = torch.randint(0, 4, (2, 2))
    r = torch.zeros(2, 2)
    v = torch.zeros(2, 3)
    loss, _ = m.compute_loss(x, a, r, v)
    assert torch.isfinite(loss)
    loss.backward()
    m.update_ema()
