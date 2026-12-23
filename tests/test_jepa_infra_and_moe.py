"""Unit tests for JEPA Pretrain Infra, Latent-GRPO RL Infra, and Sparse MoE Predictor."""

from __future__ import annotations

import copy
import torch

from latentlab.infra import (
    AsyncEMATargetUpdater,
    DistributedIsotropyReducer,
    GaussianLatentActor,
    HallucinationCalibrationBuffer,
    JEPA_INFRA_AND_SCALING_TODOS,
    LatentActionBridge,
    LatentGRPOTrainer,
    MaskedContextViTEncoder,
    MoEActionJEPA,
    MoEJEPAConfig,
    PessimisticEnsemblePredictor,
    SCALE_BLUEPRINTS,
    SpatioTemporalBlockMasker,
    VectorizedLatentImaginationEnv,
    gather_tokens,
)


def test_pretrain_infra_masking_ema_isotropy_and_action_bridge() -> None:
    torch.manual_seed(42)
    b, d = 8, 64
    x0 = torch.rand(b, 3, 64, 64)
    x1 = torch.rand(b, 3, 64, 64)

    masker = SpatioTemporalBlockMasker(grid_h=8, grid_w=8, num_target_blocks=2)
    mb = masker.sample(batch_size=b, device=x0.device)
    assert 0.10 < mb.visible_ratio < 0.90

    online_enc = MaskedContextViTEncoder(latent_dim=d, n_layers=2, n_heads=4)
    target_enc = copy.deepcopy(online_enc)
    z_ctx = online_enc(x0, visible_idx=mb.context_idx)
    assert z_ctx.shape == (b, mb.context_idx.shape[1], d)

    with torch.no_grad():
        z_full_t = target_enc(x1)
        z_tgt_sliced = gather_tokens(z_full_t, mb.target_idx)
        assert z_tgt_sliced.shape == (b, mb.target_idx.shape[1], d)

    iso = DistributedIsotropyReducer(n_proj=32)
    l_iso = iso(z_ctx)
    assert torch.isfinite(l_iso)

    # Heterogeneous 75% unlabeled video + 25% action-labeled control batch
    bridge = LatentActionBridge(latent_dim=d, action_dim=4, latent_action_dim=6)
    gt_a = torch.randn(b, 4).clamp(-1.0, 1.0)
    has_a = torch.tensor([True, True, False, False, False, False, False, False])
    cond, b_stats = bridge(z_ctx, z_full_t, gt_action=gt_a, has_action=has_a)
    assert cond.shape == (b, d)
    assert torch.isfinite(b_stats["align_loss"])
    (l_iso + b_stats["align_loss"] + cond.pow(2).mean()).backward()

    ema = AsyncEMATargetUpdater(tau_base=0.99, tau_end=1.0, use_cuda_stream=False)
    tau = ema.step(online_enc, target_enc, step=10, max_steps=100)
    assert 0.99 <= tau <= 1.0


def test_rl_infra_pessimistic_latent_grpo_and_calibration_buffer() -> None:
    torch.manual_seed(7)
    b, d, a_dim = 6, 48, 3
    z0 = torch.randn(b, 16, d)
    zg = torch.randn(b, d)

    dyn_w = torch.nn.Linear(d + a_dim, d)
    pred_fn = lambda z, a: z + 0.1 * dyn_w(torch.cat([z.mean(dim=1), a], dim=-1)).unsqueeze(1)  # noqa: E731
    pool_fn = lambda z: z.mean(dim=1)  # noqa: E731
    rew_fn = lambda pz, pg, a: -(pz - pg).pow(2).mean(dim=-1) - 0.05 * a.pow(2).mean(dim=-1)  # noqa: E731

    ens = PessimisticEnsemblePredictor(pred_fn, latent_dim=d, action_dim=a_dim, num_heads=3)
    env = VectorizedLatentImaginationEnv(pool_fn, rew_fn, ens, pessimism_coef=1.2)
    actor = GaussianLatentActor(latent_dim=d, action_dim=a_dim)
    ref_actor = copy.deepcopy(actor)
    trainer = LatentGRPOTrainer(actor, ref_actor, pool_fn, pred_fn, lr=1e-3, kl_beta=0.30)

    rb = env.rollout_groups(actor, z0, zg, group_size=4, horizon=4)
    stats = trainer.update_from_group_rollout(z0, zg, rb)
    assert stats["epistemic_unc"] >= 0.0
    assert torch.isfinite(torch.tensor(stats["loss"]))

    cbuf = HallucinationCalibrationBuffer(capacity=64, latent_dim=d, action_dim=a_dim)
    surp = cbuf.push_with_surprise(z0, torch.randn(b, a_dim), z0 + 0.3, pred_fn(z0, torch.randn(b, a_dim)))
    assert surp > 0.0
    s_zt, s_at, s_zn = cbuf.sample_prioritized(4)
    assert s_zt.shape == (4, d) and s_at.shape == (4, a_dim) and s_zn.shape == (4, d)


def test_tanh_squashed_log_prob_consistency_and_variance_sensitive_kl() -> None:
    torch.manual_seed(11)
    b, d, a_dim = 16, 32, 4
    pz = torch.randn(b, d)
    pg = torch.randn(b, d)
    actor = GaussianLatentActor(latent_dim=d, action_dim=a_dim, init_log_std=-0.5)
    ref_actor = copy.deepcopy(actor)

    # 1. sample_and_log_prob and log_prob must agree with tanh Jacobian correction
    act, sampled_lp = actor.sample_and_log_prob(pz, pg)
    assert torch.all(act > -1.0) and torch.all(act < 1.0)
    recomputed_lp = actor.log_prob(pz, pg, act)
    assert torch.allclose(sampled_lp, recomputed_lp, atol=1e-4, rtol=1e-4)

    # 2. Exact KL must strictly penalize pure log_std drift even when means are identical
    with torch.no_grad():
        actor.log_std.fill_(-2.0)
    pool_fn = lambda z: z  # noqa: E731
    pred_fn = lambda z, a: z  # noqa: E731
    ens = PessimisticEnsemblePredictor(pred_fn, latent_dim=d, action_dim=a_dim, num_heads=2)
    env = VectorizedLatentImaginationEnv(pool_fn, lambda z, g, a: torch.zeros(z.shape[0]), ens, pessimism_coef=0.0)
    trainer = LatentGRPOTrainer(actor, ref_actor, pool_fn, pred_fn, lr=1e-3, kl_beta=0.5)
    rb = env.rollout_groups(actor, pz, pg, group_size=2, horizon=2)
    stats = trainer.update_from_group_rollout(pz, pg, rb)
    assert stats["kl_drift"] > 0.5, f"Expected variance-drift KL > 0.5, got {stats['kl_drift']}"


def test_sparse_moe_jepa_aux_free_routing_and_scale_specs() -> None:
    torch.manual_seed(99)
    cfg = MoEJEPAConfig(action_dim=4, latent_dim=64, n_layers=2, n_heads=4, num_routed_experts=4, top_k=1)
    moe = MoEActionJEPA(cfg)
    pb = moe.parameter_breakdown()
    assert pb["active_params_per_token"] < pb["total_trainable_params"]

    x0 = torch.rand(6, 3, 64, 64)
    x1 = torch.rand(6, 3, 64, 64)
    x2 = torch.rand(6, 3, 64, 64)
    acts = torch.randn(6, 2, 4).clamp(-1.0, 1.0)
    loss, st = moe.compute_world_model_loss(x0, x1, x2, acts)
    assert torch.isfinite(loss)
    loss.backward()
    moe.update_ema()
    loads = moe.get_expert_load_distribution()
    assert loads.shape == (4,) and abs(float(loads.sum().item()) - 1.0) < 1e-4
    assert st["router_balance"] > 0.0

    assert "jepa_1b_dense_3stage" in SCALE_BLUEPRINTS
    assert "jepa_3b8_a1b1_moe" in SCALE_BLUEPRINTS
    assert len(JEPA_INFRA_AND_SCALING_TODOS) >= 6
