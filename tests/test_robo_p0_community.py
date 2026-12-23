"""Unit tests for Community INTACT-Zero (`open_solved_jepa`), Robo P0 models, and 3 Sub-Benchmarks."""

from __future__ import annotations

import torch

import latentbench
from latentlab.models.intact_zero import (
    CenteredTangentAlignHead,
    CommunityINTACTZero,
    INTACTZeroConfig,
    linear_cka,
    tangent_hybrid_loss,
)
from latentlab.models.jepa_ecosystem import OpenJevConstraintJudge
from latentlab.models.robo_community import (
    ROBO_P0_COMMUNITY_REGISTRY,
    TDMPC2Config,
    TDMPC2WorldModel,
    VJEPA2ACConfig,
    VJEPA2ACWorldModel,
)


def test_community_intact_zero_forward_backward_direct_and_local_cem() -> None:
    torch.manual_seed(42)
    cfg = INTACTZeroConfig(action_dim=4, chunk_steps=4, embed_dim=64, text_dim=32, fiber_rank=8, predictor_depth=2, actor_hidden_dim=128, actor_depth=2)
    model = CommunityINTACTZero(cfg)

    b = 6
    x0 = torch.rand(b, 3, 64, 64)
    x1 = torch.rand(b, 3, 64, 64)
    xf = torch.rand(b, 3, 64, 64)
    a4 = torch.randn(b, 4, 4).clamp(-1.0, 1.0)
    pa4 = torch.randn(b, 4, 4).clamp(-1.0, 1.0)
    e_txt = torch.randn(b, 32)
    r0 = torch.randn(b)
    v0 = torch.randn(b)
    v1 = torch.randn(b)
    em = torch.ones(b, dtype=torch.bool)

    loss, metrics = model.compute_loss(x0, x1, xf, a4, pa4, e_text=e_txt, r0=r0, v0=v0, v1=v1, exp_mask=em)
    assert torch.isfinite(loss)
    assert "mae_goal" in metrics and "tan_cka" in metrics
    loss.backward()

    model.eval()
    with torch.no_grad():
        _, zg = model.encode(xf[:1])
        act_vis, zt, mt = model.act_direct(x0[:1], pa4[:1], z_goal=zg, mode="visual_intact")
        assert act_vis.shape == (1, 4, 4) and torch.isfinite(act_vis).all()
        assert zt.shape == (1, 64) and mt.shape == (1, 64)

        act_lang, _, _ = model.act_direct(x0[:1], pa4[:1], e_text=e_txt[:1], mode="platonic_intact")
        assert act_lang.shape == (1, 4, 4) and torch.isfinite(act_lang).all()

        judge = OpenJevConstraintJudge(latent_dim=64, desc_dim=8)
        act_cem = model.act_local_cem(
            x0[:1],
            pa4[:1],
            zg,
            num_samples=12,
            num_elites=4,
            num_iters=2,
            judge=judge,
            constraint_fn=lambda d, a: (d[:, 0] * a[:, 0]).abs(),
        )
        assert act_cem.shape == (4, 4) and torch.isfinite(act_cem).all()


def test_centered_tangent_head_linearity_and_cka() -> None:
    torch.manual_seed(7)
    head = CenteredTangentAlignHead(text_dim=32, latent_dim=48, fiber_rank=8)
    zt = torch.randn(8, 48)
    et = torch.randn(8, 32)
    pm, sem = head(zt, et, detach_state=True)
    dz = torch.randn(8, 48)
    out = tangent_hybrid_loss(pm, dz, sem_fiber=sem)
    assert torch.isfinite(out["loss"])
    assert 0.0 <= float(linear_cka(pm, dz).item()) <= 1.0001


def test_tdmpc2_and_vjepa2_ac_models() -> None:
    torch.manual_seed(123)
    td = TDMPC2WorldModel(TDMPC2Config(action_dim=4, latent_dim=64, sim_groups=8, hidden_dim=96))
    x0, x1, x2 = torch.rand(6, 3, 64, 64), torch.rand(6, 3, 64, 64), torch.rand(6, 3, 64, 64)
    a0, a1 = torch.randn(6, 4).clamp(-1, 1), torch.randn(6, 4).clamp(-1, 1)
    r0, r1, v0 = torch.randn(6), torch.randn(6), torch.randn(6)
    loss, _ = td.compute_loss(x0, x1, x2, a0, a1, r0, r1, v0)
    assert torch.isfinite(loss)
    loss.backward()
    with torch.no_grad():
        act = td.plan_mppi(td.encode(x0[:1]), horizon=3, num_samples=16, num_pi_trajs=4, num_elites=4, num_iters=2)
        assert act.shape == (4,) and torch.isfinite(act).all()

    vj = VJEPA2ACWorldModel(VJEPA2ACConfig(backbone_dim=64, latent_dim=48, action_dim=4, n_layers=2, n_heads=4, grid_hw=4))
    t0, t1, t2, tg = torch.randn(6, 16, 64), torch.randn(6, 16, 64), torch.randn(6, 16, 64), torch.randn(6, 16, 64)
    loss_v, _ = vj.compute_loss_from_tokens(t0, t1, t2, tg, a0, a1, r0=r0, v0=v0, v1=v0, exp_mask=torch.ones(6, dtype=torch.bool))
    assert torch.isfinite(loss_v)
    loss_v.backward()
    with torch.no_grad():
        act_v = vj.plan_cem(vj.project_tokens(t0[:1]), vj.project_tokens(tg[:1]), horizon=3, num_samples=12, num_elites=4, num_iters=2)
        assert act_v.shape == (4,) and torch.isfinite(act_v).all()


def test_three_subbenchmarks_and_domain_solver_registry() -> None:
    assert latentbench.SUBBENCHMARK_NAMES == ("robo", "cua", "gaming")
    assert set(ROBO_P0_COMMUNITY_REGISTRY.keys()) == {
        "intact_zero_direct",
        "intact_zero_local_cem",
        "vjepa2_ac_frozen",
        "lewm_sigreg",
        "dino_wm_frozen",
        "tdmpc2_simnorm",
    }
    for domain in latentbench.SUBBENCHMARK_NAMES:
        board = latentbench.load_subbenchmark_leaderboard(domain)
        assert len(board) >= 4
        assert all(e.domain == domain for e in board)
    latentbench.register_domain_solver("unit_test_robo_solver", "robo", lambda: None)
    assert "unit_test_robo_solver" in latentbench.CUSTOM_DOMAIN_SOLVER_REGISTRY["robo"]
