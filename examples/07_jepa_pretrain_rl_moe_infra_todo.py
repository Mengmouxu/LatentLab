"""Single-File Reference & Preliminary Probe: JEPA Pretrain Infra, Latent-GRPO RL Infra & MoE-JEPA.

Demonstrates in ~5 seconds (without heavy large-scale training) the four open-source infrastructure
pillars designed for scaling Action/Video-JEPA beyond single-node preliminary baselines:

  1. Pretrain Infra : Block-masked context pruning (~3x encoder speedup) + `LatentActionBridge`
                      unifying 95% unlabeled video with 5% action-labeled trajectories.
  2. Sparse MoE-JEPA: 1 Shared Inertial Expert + E Routed Regime Experts with DeepSeek-style
                      auxiliary-loss-free bias load balancing (`AuxFreeTopKRouter`).
  3. Latent RL Infra: `2,048`-world GPU-resident `VectorizedLatentImaginationEnv` + critic-free
                      `Latent-GRPO` + `PessimisticEnsemblePredictor` blocking reward hacking.
  4. Scale TODOs    : `1.11B Dense` and `3.82B-A1.14B MoE` FSDP2/Expert-Parallel specs & roadmap.

Run:
    python examples/07_jepa_pretrain_rl_moe_infra_todo.py --dry-run
"""

from __future__ import annotations

import argparse
import copy
import time

import torch

from latentlab.infra import (
    AsyncEMATargetUpdater,
    DistributedIsotropyReducer,
    GaussianLatentActor,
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
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Run fast ~5s preliminary infra verification")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(2026)

    print("=" * 96)
    print("[LatentLab Infra Blueprint] Pretrain Infra · Latent-GRPO RL Infra · Sparse MoE-JEPA (Preliminary)")
    print("=" * 96)

    # 1. Pretrain Infra: Context-Only Token Pruning + 95%/5% Unlabeled-Video/Action Bridge
    b_pre, d_pre = 32, 256
    x0 = torch.rand(b_pre, 3, 64, 64, device=device)
    x1 = torch.rand(b_pre, 3, 64, 64, device=device)
    masker = SpatioTemporalBlockMasker(grid_h=8, grid_w=8, target_block_scale=(0.35, 0.50), num_target_blocks=2)
    mb = masker.sample(b_pre, device=device)

    enc = MaskedContextViTEncoder(latent_dim=d_pre, n_layers=6, n_heads=8).to(device)
    tgt_enc = copy.deepcopy(enc)
    bridge = LatentActionBridge(latent_dim=d_pre, action_dim=4, latent_action_dim=8).to(device)
    iso = DistributedIsotropyReducer(n_proj=64).to(device)
    ema = AsyncEMATargetUpdater(tau_base=0.994, tau_end=1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(15):
        _ = enc(x0, visible_idx=None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_full = (time.perf_counter() - t0) / 15.0

    t0 = time.perf_counter()
    for _ in range(15):
        z_ctx = enc(x0, visible_idx=mb.context_idx)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_pruned = (time.perf_counter() - t0) / 15.0

    with torch.no_grad():
        z_tgt_full = tgt_enc(x1)
    has_act = torch.zeros(b_pre, dtype=torch.bool, device=device)
    has_act[:2] = True  # ~6% labeled control trajectories + ~94% unlabeled video clips
    cond, b_stats = bridge(z_ctx, z_tgt_full, gt_action=torch.randn(b_pre, 4, device=device), has_action=has_act)
    _ = iso(z_ctx) + b_stats["align_loss"] + cond.mean() * 0.0
    tau = ema.step(enc, tgt_enc, step=100, max_steps=10000)
    ema.synchronize()
    print(
        f"[1. Pretrain Infra] Visible ratio={mb.visible_ratio:.1%} | Context-pruned ViT speedup="
        f"{dt_full / max(1e-6, dt_pruned):.2f}x | 94% video + 6% action align_loss={b_stats['align_loss'].detach().item():.4f} | EMA tau={tau:.5f}"
    )

    # 2. Preliminary Sparse MoE-JEPA Predictor (1 Shared Inertial + 4 Routed Top-1 Regime Experts)
    moe = MoEActionJEPA(
        MoEJEPAConfig(action_dim=4, latent_dim=192, n_layers=3, n_heads=6, num_routed_experts=4, top_k=1)
    ).to(device)
    pb = moe.parameter_breakdown()
    opt_m = torch.optim.AdamW(moe.parameters(), lr=8e-4)
    for _ in range(12):
        xa = torch.rand(16, 3, 64, 64, device=device)
        xb_n = torch.rand(16, 3, 64, 64, device=device)
        xc_n = torch.rand(16, 3, 64, 64, device=device)
        ab = torch.randn(16, 2, 4, device=device).clamp(-1.0, 1.0)
        lm, mst = moe.compute_world_model_loss(xa, xb_n, xc_n, ab)
        opt_m.zero_grad(set_to_none=True)
        lm.backward()
        opt_m.step()
        moe.update_ema()
    loads = [round(float(x), 3) for x in moe.get_expert_load_distribution().cpu().tolist()]
    print(
        f"[2. Sparse MoE-JEPA] Total={pb['total_trainable_params']/1e6:.2f}M | Active/token="
        f"{pb['active_params_per_token']/1e6:.2f}M | Aux-free router balance={mst['router_balance']:.3f} | Expert loads={loads}"
    )

    # 3. Latent RL Infra: 2,048 Concurrent Imagined Worlds (256 states x Group G=8 x Horizon H=5)
    n_prompts, g_sz, h_rl, d_rl = 256, 8, 5, 192
    z0_rl = torch.randn(n_prompts, d_rl, device=device)
    zg_rl = torch.randn(n_prompts, d_rl, device=device)
    w_dyn = torch.nn.Linear(d_rl + 4, d_rl, bias=False).to(device)
    pred_fn = lambda z, a: torch.nn.functional.layer_norm(z + 0.15 * w_dyn(torch.cat([z, a], dim=-1)), (d_rl,))  # noqa: E731
    pool_fn = lambda z: z  # noqa: E731
    rew_fn = lambda pz, pg, a: -(pz - pg).pow(2).mean(dim=-1) - 0.05 * a.pow(2).mean(dim=-1)  # noqa: E731

    ens = PessimisticEnsemblePredictor(pred_fn, latent_dim=d_rl, action_dim=4, num_heads=4).to(device)
    vec_env = VectorizedLatentImaginationEnv(pool_fn, rew_fn, ens, pessimism_coef=1.2)
    actor = GaussianLatentActor(latent_dim=d_rl, action_dim=4).to(device)
    ref_actor = copy.deepcopy(actor)
    grpo = LatentGRPOTrainer(actor, ref_actor, pool_fn, pred_fn, lr=5e-4, kl_beta=0.35)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    rb = vec_env.rollout_groups(actor, z0_rl, zg_rl, group_size=g_sz, horizon=h_rl)
    rl_st = grpo.update_from_group_rollout(z0_rl, zg_rl, rb)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_rl = time.perf_counter() - t0
    steps_per_s = (n_prompts * g_sz * h_rl) / max(1e-6, dt_rl)
    print(
        f"[3. Latent-GRPO RL] {n_prompts * g_sz} concurrent worlds x H={h_rl} ({steps_per_s:,.0f} imagined steps/s) | "
        f"epistemic_unc={rl_st['epistemic_unc']:.4f} | kl_drift={rl_st['kl_drift']:.5f}"
    )

    print("-" * 96)
    print("[4. Large-Scale Distributed Target Configs & Open Community TODOs]")
    for spec in SCALE_BLUEPRINTS.values():
        print(
            f"  * {spec.name:28s}: {spec.approx_total_params_b:.2f}B total ({spec.approx_active_params_b:.2f}B active) | "
            f"{spec.parallelism_strategy}"
        )
    for item in JEPA_INFRA_AND_SCALING_TODOS:
        print(f"  - [{item['id']}] ({item['track']}): {item['title']} -> {item['module']}")
    print("=" * 96)


if __name__ == "__main__":
    main()
