"""Unit tests for Few-Step Reflow DiT and Qwen3.5-2B + JEV Head."""

from __future__ import annotations

import torch

from latentlab.models import (
    BASELINE_REGISTRY,
    FewStepReflowDiT,
    OpenJevConstraintJudge,
    QwenDirectActionMLP,
    QwenJEVConfig,
    QwenJEVWorldActionHead,
    build_baseline,
)


def test_fewstep_reflow_dit_teacher_and_distill() -> None:
    teacher = FewStepReflowDiT(action_dim=4, chunk_h=4, dim=64)
    student = FewStepReflowDiT(action_dim=4, chunk_h=4, dim=64)

    x_obs = torch.rand(4, 3, 64, 64)
    x_goal = torch.rand(4, 3, 64, 64)
    a_chunk = torch.randn(4, 4, 4).clamp(-1.0, 1.0)

    l_flow = teacher.flow_loss(x_obs, x_goal, a_chunk)
    assert torch.isfinite(l_flow)
    l_flow.backward()

    teacher.eval()
    l_dist = student.distill_loss_from_teacher(teacher, x_obs, x_goal, teacher_steps=4)
    assert torch.isfinite(l_dist)
    l_dist.backward()

    student.eval()
    for nfe in (1, 2, 4, 10):
        a = student.act(x_obs[:1], x_goal[:1], steps=nfe)
        assert a.shape == (4,)
        assert (a >= -1.0).all() and (a <= 1.0).all()


def test_qwen_jev_world_action_head_and_direct_mlp() -> None:
    mlp = QwenDirectActionMLP(vlm_dim=128, action_dim=4, hidden_dim=64)
    x0 = torch.rand(3, 3, 64, 64)
    xg = torch.rand(3, 3, 64, 64)
    hv = torch.randn(3, 128)
    out = mlp(x0, xg, hv)
    assert out.shape == (3, 4)

    cfg = QwenJEVConfig(vlm_dim=128, latent_dim=48, ha_dim=12, action_dim=4)
    jev = QwenJEVWorldActionHead(cfg)
    x1 = torch.rand(3, 3, 64, 64)
    x2 = torch.rand(3, 3, 64, 64)
    xsub = torch.rand(3, 3, 64, 64)
    h1, h2, hsub, hg = torch.randn(3, 128), torch.randn(3, 128), torch.randn(3, 128), torch.randn(3, 128)
    acts = torch.randn(3, 2, 4).clamp(-1.0, 1.0)
    rews = torch.randn(3, 2)
    vals = torch.randn(3, 3)
    exp = torch.tensor([True, True, False])

    loss = jev.compute_loss(x0, x1, x2, xsub, xg, hv, h1, h2, hsub, hg, acts, rews, vals, exp)
    assert torch.isfinite(loss)
    loss.backward()
    jev.update_ema()

    jev.eval()
    judge = OpenJevConstraintJudge(latent_dim=48, desc_dim=6)
    z0 = jev.encode(x0[:1], hv[:1])
    zg = jev.encode_target(xg[:1], hg[:1])
    act = jev.plan_jev_cem(
        z0,
        zg,
        h_vlm=hv[:1],
        h_goal=hg[:1],
        horizon=3,
        num_samples=12,
        num_elites=4,
        num_iters=2,
        jev_judge=judge,
        jev_penalty_fn=lambda sh, _a: sh[:, 0].clamp(min=0.0),
    )
    assert act.shape == (4,)
    assert "fewstep_reflow_dit" in BASELINE_REGISTRY
    assert "qwen35_2b_jev_head" in BASELINE_REGISTRY
    assert isinstance(build_baseline("fewstep_reflow_dit"), FewStepReflowDiT)
