"""Unit tests for the 15-Configuration Open-Source Anti-Collapse & Stabilization Zoo."""

from __future__ import annotations

import torch

from latentlab.models.anti_collapse_zoo import (
    ANTI_COLLAPSE_CREDITS_REGISTRY,
    AntiCollapseControlledJEPA,
    AntiCollapseZooConfig,
    diagnose_latent_collapse,
)


def test_credits_registry_completeness() -> None:
    assert len(ANTI_COLLAPSE_CREDITS_REGISTRY) == 15
    for key, meta in ANTI_COLLAPSE_CREDITS_REGISTRY.items():
        assert "family" in meta and "short_name" in meta and "repos" in meta
        if key != "unregularized":
            assert len(meta["repos"]) >= 1, f"{key} must credit at least one GitHub repository"
            for label, url in meta["repos"]:
                assert "/" in label
                assert url.startswith("https://github.com/"), f"Invalid GitHub credit URL for {key}: {url}"


def test_all_14_trainable_anti_collapse_methods_forward_backward_and_plan() -> None:
    torch.manual_seed(42)
    b, act_dim = 6, 4
    xb = torch.rand(b, 3, 3, 64, 64)
    ab = torch.randn(b, 2, act_dim).clamp(-1.0, 1.0)
    rb = torch.randn(b, 2)
    vb = torch.randn(b, 2)
    xg = torch.rand(b, 3, 64, 64)

    for method in ANTI_COLLAPSE_CREDITS_REGISTRY:
        if method == "dino_wm_frozen":
            continue
        model = AntiCollapseControlledJEPA(
            AntiCollapseZooConfig(method=method, action_dim=act_dim, latent_dim=64, n_layers=2, n_heads=4, ha_dim=32)
        )
        loss, metrics = model.compute_loss(xb, ab, rb, vb, xg, x_subgoal=xb[:, 2])
        assert torch.isfinite(loss), f"Non-finite loss for {method}: {loss}"
        loss.backward()
        model.update_ema(progress=0.5)
        assert "pred" in metrics and "reg" in metrics

        with torch.no_grad():
            z0 = model.encode(xb[:1, 0])
            zg = model.encode_target(xg[:1])
            act = model.plan_cem(z0, zg, horizon=3, num_samples=16, num_elites=4, num_iters=2)
            assert act.shape == (act_dim,)
            assert torch.isfinite(act).all()


def test_unregularized_collapses_while_sigreg_and_simplicial_stay_healthy() -> None:
    torch.manual_seed(123)
    xb = torch.rand(12, 3, 3, 64, 64)
    ab = torch.randn(12, 2, 2).clamp(-1.0, 1.0)
    rb = torch.randn(12, 2)
    vb = torch.randn(12, 2)
    xg = xb[:, 2]

    stds = {}
    for method in ("unregularized", "sigreg_lewm", "simplicial_tdmpc2"):
        m = AntiCollapseControlledJEPA(
            AntiCollapseZooConfig(method=method, action_dim=2, latent_dim=64, n_layers=2, n_heads=4, ha_dim=16)
        )
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
        for step_i in range(35):
            opt.zero_grad()
            loss, _ = m.compute_loss(xb, ab, rb, vb, xg)
            loss.backward()
            opt.step()
            m.update_ema(progress=step_i / 35.0)
        diag = diagnose_latent_collapse(m.encode, m.pool, m.predict_next, xb[:, 0], xb[:, 1], xb[:, 2], ab)
        stds[method] = diag["mean_std"]

    assert stds["unregularized"] < stds["sigreg_lewm"] * 0.25, f"Expected collapse in unregularized, got {stds}"
    assert stds["simplicial_tdmpc2"] > 0.05, f"Expected bounded simplicial variance, got {stds}"


def test_task_grounded_readout_and_hacali_weight_overrides() -> None:
    torch.manual_seed(7)
    xb = torch.rand(4, 3, 3, 64, 64)
    ab = torch.randn(4, 2, 3).clamp(-1.0, 1.0)
    rb = torch.randn(4, 2)
    vb = torch.randn(4, 2)
    xg = xb[:, 2]

    m_det = AntiCollapseControlledJEPA(
        AntiCollapseZooConfig(
            method="ema_sigreg_hacali",
            action_dim=3,
            latent_dim=64,
            n_layers=2,
            n_heads=4,
            ha_dim=16,
            task_grounded_readout=False,
            ha_cali_weight=0.0,
        )
    )
    assert not m_det.is_task_grounded_readout
    loss_det, _ = m_det.compute_loss(xb, ab, rb, vb, xg)
    assert torch.isfinite(loss_det)
    loss_det.backward()
    # With ha_cali_weight=0.0, ha_proj receives zero gradients
    assert all(p.grad is None for p in m_det.ha_proj.parameters())

    m_sig_tg = AntiCollapseControlledJEPA(
        AntiCollapseZooConfig(
            method="sigreg_lewm",
            action_dim=3,
            latent_dim=64,
            n_layers=2,
            n_heads=4,
            task_grounded_readout=True,
        )
    )
    assert m_sig_tg.is_task_grounded_readout
    loss_tg, _ = m_sig_tg.compute_loss(xb, ab, rb, vb, xg)
    assert torch.isfinite(loss_tg)
    loss_tg.backward()
