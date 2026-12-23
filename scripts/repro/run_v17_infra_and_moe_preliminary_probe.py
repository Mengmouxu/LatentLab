"""Preliminary Micro-Probe (`v17`): JEPA Pretrain Infra, Pessimistic Latent-GRPO & Sparse MoE-JEPA.

Important Scope Note:
  This is a fast (~45s), controlled *preliminary micro-probe* — NOT a full large-scale training run.
  It provides concrete, honest initial measurements and sanity checks to seed community scaling TODOs:
    1. Pretrain Infra: Context-only block masking speedup & `LatentActionBridge` (95% unlabeled video +
       5% action-labeled transitions) inverse-action grounding R^2.
    2. Sparse MoE-JEPA Preliminary Exploration: Active-FLOP-matched `Dense Predictor` vs `Sparse MoE
       Predictor (1 Shared Inertial + 4 Routed Top-1 Experts, Aux-Free Bias Balancing)` on a multi-regime
       dynamics mix (smooth translation + stiff wall/latch contact + abrupt discrete modal jump),
       measuring multi-regime 2-step NRMSE, spontaneous regime routing specialization, and 512-world
       rollout latency.
    3. Latent RL Infra: `2,048`-world vectorized `Latent-GRPO + Epistemic Ensemble Pessimism` vs
       unanchored/non-pessimistic latent policy optimization under a world-model error trap.

Outputs `benchmarks/v17_infra_and_moe_preliminary_probe.json`.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.infra import (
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
    gather_tokens,
)
from latentlab.models.continuous_jepa import epps_pulley_sigreg
from latentlab.models.micro_jepa import AdaLNSpatialBlock, ConvSpatialEncoder


class _ActiveFLOPMatchedDenseJEPA(nn.Module):
    """Dense predictor matched in active per-token FFN parameters to `MoEActionJEPA(top_k=1)`."""

    def __init__(self, action_dim: int = 4, latent_dim: int = 192, n_layers: int = 3, n_heads: int = 6) -> None:
        super().__init__()
        self.encoder = ConvSpatialEncoder(latent_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.action_mlp = nn.Sequential(nn.Linear(action_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, latent_dim))
        self.pred_pos = nn.Parameter(torch.randn(1, 64, latent_dim) * 0.02)
        self.blocks = nn.ModuleList([AdaLNSpatialBlock(latent_dim, n_heads) for _ in range(n_layers)])
        self.pred_norm = nn.LayerNorm(latent_dim)
        self.pred_out = nn.Linear(latent_dim, latent_dim)
        nn.init.normal_(self.pred_out.weight, std=0.01)
        nn.init.zeros_(self.pred_out.bias)

    @torch.no_grad()
    def update_ema(self, tau: float = 0.992) -> None:
        for po, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(tau).add_(po.data, alpha=1.0 - tau)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        cond = self.action_mlp(action.to(z.dtype))
        h = z + self.pred_pos
        for blk in self.blocks:
            h = blk(h, cond)
        return F.layer_norm(z + self.pred_out(self.pred_norm(h)), (z.shape[-1],))

    def compute_loss(self, x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        z0 = self.encoder(x0)
        with torch.no_grad():
            z1_t = self.target_encoder(x1)
            z2_t = self.target_encoder(x2)
        z1_p = self.predict_next(z0, actions[:, 0])
        z2_p = self.predict_next(z1_p, actions[:, 1])
        l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
        zc = (z0.float() - z0.float().mean(dim=0, keepdim=True)).reshape(-1, z0.shape[-1])
        return l_pred + 0.12 * epps_pulley_sigreg(zc, n_proj=128)


def _synthesize_multiregime_transitions(
    n_samples: int,
    device: torch.device,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generates 3 distinct physical/UI dynamical regimes on 64x64 RGB frames:
      - Regime 0 (`smooth_inertial`) : continuous smooth velocity translation;
      - Regime 1 (`stiff_contact`)   : elastic collision & hinge rotation against a rigid barrier;
      - Regime 2 (`discrete_ui_jump`): thresholded button click triggering a modal panel state jump.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    regimes = torch.randint(0, 3, (n_samples,), generator=g)
    acts = (torch.rand(n_samples, 2, 4, generator=g) * 2.0 - 1.0).clamp(-1.0, 1.0)
    x0 = torch.zeros(n_samples, 3, 64, 64)
    x1 = torch.zeros(n_samples, 3, 64, 64)
    x2 = torch.zeros(n_samples, 3, 64, 64)

    for i in range(n_samples):
        reg = int(regimes[i].item())
        px = int(torch.randint(16, 44, (1,), generator=g).item())
        py = int(torch.randint(16, 44, (1,), generator=g).item())
        dx1 = int(round(float(acts[i, 0, 0].item()) * 9.0))
        dy1 = int(round(float(acts[i, 0, 1].item()) * 9.0))
        dx2 = int(round(float(acts[i, 1, 0].item()) * 9.0))
        dy2 = int(round(float(acts[i, 1, 1].item()) * 9.0))

        if reg == 0:
            # Smooth free-space cyan object motion
            x0[i, 1:, py : py + 8, px : px + 8] = 0.90
            nx1, ny1 = max(2, min(54, px + dx1)), max(2, min(54, py + dy1))
            nx2, ny2 = max(2, min(54, nx1 + dx2)), max(2, min(54, ny1 + dy2))
            x1[i, 1:, ny1 : ny1 + 8, nx1 : nx1 + 8] = 0.90
            x2[i, 1:, ny2 : ny2 + 8, nx2 : nx2 + 8] = 0.90
        elif reg == 1:
            # Stiff contact wall at x=34: bounces & lights force indicator on contact!
            for fr in (x0[i], x1[i], x2[i]):
                fr[0, 8:56, 34:37] = 0.75
            px_c = min(26, px)
            x0[i, 1, py : py + 7, px_c : px_c + 7] = 0.92
            raw_x1 = px_c + abs(dx1)
            hit1 = raw_x1 + 7 >= 34
            nx1 = 27 - max(0, raw_x1 - 27) if hit1 else raw_x1
            ny1 = max(6, min(50, py + dy1 // 2))
            x1[i, 1, ny1 : ny1 + 7, nx1 : nx1 + 7] = 0.92
            if hit1:
                x1[i, 2, 10:22, 38:50] = 0.95  # contact impulse hinge displacement
            raw_x2 = nx1 + abs(dx2)
            hit2 = raw_x2 + 7 >= 34
            nx2 = 27 - max(0, raw_x2 - 27) if hit2 else raw_x2
            ny2 = max(6, min(50, ny1 + dy2 // 2))
            x2[i, 1, ny2 : ny2 + 7, nx2 : nx2 + 7] = 0.92
            if hit1 or hit2:
                x2[i, 2, 10:26, 38:54] = 0.95
        else:
            # Discrete UI modal jump when click channel acts[:, :, 2] > 0.15
            x0[i, :, 12:52, 10:54] = 0.22
            x0[i, 1, 26:36, 26:38] = 0.88  # green CTA button
            x0[i, 0, py : py + 4, px : px + 4] = 1.0  # cursor
            clk1 = float(acts[i, 0, 2].item()) > 0.15
            if clk1:
                x1[i, 2, 8:56, 8:56] = 0.85  # abrupt full-screen tab/modal rewrite!
                x1[i, 1, 16:24, 16:48] = 0.95
            else:
                x1[i] = x0[i].clone()
                nx1, ny1 = max(4, min(58, px + dx1)), max(4, min(58, py + dy1))
                x1[i, 0, py : py + 4, px : px + 4] = 0.22
                x1[i, 0, ny1 : ny1 + 4, nx1 : nx1 + 4] = 1.0
            clk2 = clk1 or (float(acts[i, 1, 2].item()) > 0.15)
            if clk2:
                x2[i, 2, 8:56, 8:56] = 0.85
                x2[i, 1, 16:24, 16:48] = 0.95
            else:
                x2[i] = x1[i].clone()

    return x0.to(device), x1.to(device), x2.to(device), acts.to(device), regimes.to(device)


def probe_pretrain_infra(device: torch.device) -> Dict[str, Any]:
    b_sz, d = 64, 384
    x0 = torch.rand(b_sz, 3, 64, 64, device=device)
    masker = SpatioTemporalBlockMasker(grid_h=8, grid_w=8, target_block_scale=(0.36, 0.52), num_target_blocks=2)
    torch.manual_seed(42)
    mb = masker.sample(b_sz, device=device)

    enc = MaskedContextViTEncoder(latent_dim=d, n_layers=8, n_heads=8).to(device, dtype=torch.bfloat16).eval()
    for _ in range(5):
        with torch.no_grad():
            _ = enc(x0.to(torch.bfloat16))
            _ = enc(x0.to(torch.bfloat16), visible_idx=mb.context_idx)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(40):
        with torch.no_grad():
            _ = enc(x0.to(torch.bfloat16))
    torch.cuda.synchronize(device)
    ms_full = (time.perf_counter() - t0) * 1000.0 / 40.0

    t0 = time.perf_counter()
    for _ in range(40):
        with torch.no_grad():
            _ = enc(x0.to(torch.bfloat16), visible_idx=mb.context_idx)
    torch.cuda.synchronize(device)
    ms_pruned = (time.perf_counter() - t0) * 1000.0 / 40.0

    # Test LatentActionBridge on 95% unlabeled + 5% action-labeled synthetic transitions
    tr_x0, tr_x1, _, tr_a, _ = _synthesize_multiregime_transitions(640, device, seed=101)
    enc_s = MaskedContextViTEncoder(latent_dim=192, n_layers=3, n_heads=6).to(device)
    bridge = LatentActionBridge(latent_dim=192, action_dim=4, latent_action_dim=8).to(device)
    pred_lin = nn.Sequential(nn.Linear(192 * 2, 192), nn.GELU(), nn.Linear(192, 192)).to(device)
    iso = DistributedIsotropyReducer(n_proj=64).to(device)
    opt = torch.optim.AdamW(list(enc_s.parameters()) + list(bridge.parameters()) + list(pred_lin.parameters()), lr=1e-3)

    has_act_all = torch.zeros(640, dtype=torch.bool, device=device)
    has_act_all[:32] = True  # Exactly 5.0% action-labeled!

    for _ in range(220):
        ix = torch.randint(0, 512, (64,), device=device)
        z0 = enc_s(tr_x0[ix])
        z1 = enc_s(tr_x1[ix])
        cond, b_st = bridge(z0, z1.detach(), gt_action=tr_a[ix, 0], has_action=has_act_all[ix])
        p0 = z0.mean(dim=1)
        p1_hat = p0 + pred_lin(torch.cat([p0, cond], dim=-1))
        loss = F.smooth_l1_loss(p1_hat, z1.detach().mean(dim=1)) + 0.5 * b_st["align_loss"] + 0.12 * iso(z0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        zv0 = enc_s(tr_x0[512:]).mean(dim=1)
        zv1 = enc_s(tr_x1[512:]).mean(dim=1)
        u_inf = bridge.quantize_fsq(bridge.inv_action_enc(torch.cat([zv0, zv1, zv1 - zv0], dim=-1)))
        u_gt = bridge.gt_to_bottleneck(tr_a[512:, 0])
        cos_align = float(F.cosine_similarity(u_inf, u_gt, dim=-1).mean().item())
        _ = gather_tokens(enc_s(tr_x0[512:520]), mb.target_idx[:8])

    # Also measure realistic 1,024-token video tubelet scale (T=4 x 16x16 patches, d=768, 12L ViT-B)
    # to contrast tiny 64-token kernel-launch regime vs large-token pretrain FLOP regime!
    masker_vid = SpatioTemporalBlockMasker(grid_h=16, grid_w=16, num_frames=4, target_block_scale=(0.38, 0.52), num_target_blocks=3)
    mb_vid = masker_vid.sample(16, device=device)
    vid_tok = torch.randn(16, 1024, 768, device=device, dtype=torch.bfloat16)
    vid_vit = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(d_model=768, nhead=12, dim_feedforward=3072, dropout=0.0, batch_first=True, norm_first=True),
        num_layers=12,
        enable_nested_tensor=False,
    ).to(device, dtype=torch.bfloat16).eval()
    for _ in range(4):
        with torch.no_grad():
            _ = vid_vit(vid_tok)
            _ = vid_vit(gather_tokens(vid_tok, mb_vid.context_idx))
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(20):
        with torch.no_grad():
            _ = vid_vit(vid_tok)
    torch.cuda.synchronize(device)
    ms_vid_full = (time.perf_counter() - t0) * 1000.0 / 20.0

    t0 = time.perf_counter()
    for _ in range(20):
        with torch.no_grad():
            _ = vid_vit(gather_tokens(vid_tok, mb_vid.context_idx))
    torch.cuda.synchronize(device)
    ms_vid_pruned = (time.perf_counter() - t0) * 1000.0 / 20.0
    del vid_vit, vid_tok

    return {
        "tiny_64tok_visible_ratio": mb.visible_ratio,
        "tiny_64tok_full_ms": round(ms_full, 3),
        "tiny_64tok_pruned_ms": round(ms_pruned, 3),
        "video_1024tok_visible_ratio": mb_vid.visible_ratio,
        "video_1024tok_full_ms": round(ms_vid_full, 3),
        "video_1024tok_pruned_ms": round(ms_vid_pruned, 3),
        "video_1024tok_pruning_speedup_x": round(ms_vid_full / max(1e-6, ms_vid_pruned), 2),
        "action_labeled_ratio_pct": 5.0,
        "latent_action_bridge_heldout_cosine": round(cos_align, 4),
    }


def probe_sparse_moe_vs_dense_preliminary(device: torch.device) -> Dict[str, Any]:
    x0, x1, x2, acts, regimes = _synthesize_multiregime_transitions(960, device, seed=2026)
    n_tr = 768

    nrmse_dense_list = []
    nrmse_moe_list = []
    spec_kl_list = []

    for sd in (42, 123, 2026):
        torch.manual_seed(sd)
        dense = _ActiveFLOPMatchedDenseJEPA(action_dim=4, latent_dim=192, n_layers=3, n_heads=6).to(device)
        opt_d = torch.optim.AdamW(dense.parameters(), lr=9e-4, weight_decay=1e-2)
        for _ in range(280):
            ix = torch.randint(0, n_tr, (96,), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ld = dense.compute_loss(x0[ix], x1[ix], x2[ix], acts[ix])
            opt_d.zero_grad(set_to_none=True)
            ld.backward()
            torch.nn.utils.clip_grad_norm_(dense.parameters(), 1.0)
            opt_d.step()
            dense.update_ema()
        dense.eval()

        torch.manual_seed(sd)
        moe = MoEActionJEPA(
            MoEJEPAConfig(action_dim=4, latent_dim=192, n_layers=3, n_heads=6, num_routed_experts=4, top_k=1)
        ).to(device)
        opt_m = torch.optim.AdamW(moe.parameters(), lr=9e-4, weight_decay=1e-2)
        for _ in range(280):
            ix = torch.randint(0, n_tr, (96,), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lm, _ = moe.compute_world_model_loss(x0[ix], x1[ix], x2[ix], acts[ix])
            opt_m.zero_grad(set_to_none=True)
            lm.backward()
            torch.nn.utils.clip_grad_norm_(moe.parameters(), 1.0)
            opt_m.step()
            moe.update_ema()
        moe.eval()

        with torch.no_grad():
            vx0, vx1, vx2, va, vreg = x0[n_tr:], x1[n_tr:], x2[n_tr:], acts[n_tr:], regimes[n_tr:]
            # Dense 2-step open-loop NRMSE
            zd0 = dense.encoder(vx0)
            zd2_t = dense.target_encoder(vx2)
            zd2_p = dense.predict_next(dense.predict_next(zd0, va[:, 0]), va[:, 1])
            nd = (zd2_p.float() - zd2_t.float()).pow(2).mean().sqrt().item() / (zd2_t.float().std().item() + 1e-5)
            nrmse_dense_list.append(nd)

            # MoE 2-step open-loop NRMSE + per-regime expert routing distribution
            zm0 = moe.encode(vx0)
            zm2_t = moe.encode_target(vx2)
            zm1_p, _ = moe.predict_next(zm0, va[:, 0])
            zm2_p, _ = moe.predict_next(zm1_p, va[:, 1])
            nm = (zm2_p.float() - zm2_t.float()).pow(2).mean().sqrt().item() / (zm2_t.float().std().item() + 1e-5)
            nrmse_moe_list.append(nm)
            _ = vx1  # keep lint clean

            # Measure routing distribution per dynamical regime on layer-0 router
            cond0 = moe.action_mlp(va[:, 0])
            reg_dists = []
            for r_id in range(3):
                rm = vreg == r_id
                if bool(rm.any().item()):
                    t_idx, _, _ = moe.blocks[0].router(zm0[rm], cond0[rm])
                    oh = F.one_hot(t_idx, num_classes=4).float().mean(dim=(0, 1, 2))
                    reg_dists.append(oh)
            reg_mat = torch.stack(reg_dists, dim=0)  # (3, 4)
            mean_d = reg_mat.mean(dim=0, keepdim=True) + 1e-6
            kl_spec = float((reg_mat * ((reg_mat + 1e-6) / mean_d).log()).sum(dim=-1).mean().item())
            spec_kl_list.append(kl_spec)

    # Measure 512-world batched single-step predictor latency (BF16)
    z512 = torch.randn(512, 64, 192, device=device, dtype=torch.bfloat16)
    a512 = torch.randn(512, 4, device=device, dtype=torch.bfloat16)
    dense_bf = dense.to(torch.bfloat16).eval()
    moe_bf = moe.to(torch.bfloat16).eval()
    for _ in range(8):
        with torch.no_grad():
            _ = dense_bf.predict_next(z512, a512)
            _ = moe_bf.predict_next(z512, a512)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(30):
        with torch.no_grad():
            _ = dense_bf.predict_next(z512, a512)
    torch.cuda.synchronize(device)
    ms_dense_512 = (time.perf_counter() - t0) * 1000.0 / 30.0

    t0 = time.perf_counter()
    for _ in range(30):
        with torch.no_grad():
            _ = moe_bf.predict_next(z512, a512)
    torch.cuda.synchronize(device)
    ms_moe_512 = (time.perf_counter() - t0) * 1000.0 / 30.0

    pb = moe.parameter_breakdown()
    d_params = sum(p.numel() for p in dense.parameters() if p.requires_grad)
    return {
        "note": "Preliminary 3-seed multi-regime micro-probe (not full large-scale pretraining)",
        "dense_total_params": d_params,
        "moe_parameter_breakdown": pb,
        "dense_2step_nrmse_mean": round(sum(nrmse_dense_list) / 3.0, 4),
        "moe_2step_nrmse_mean": round(sum(nrmse_moe_list) / 3.0, 4),
        "relative_nrmse_reduction_pct": round(
            100.0 * (sum(nrmse_dense_list) - sum(nrmse_moe_list)) / max(1e-6, sum(nrmse_dense_list)), 2
        ),
        "regime_routing_js_kl_divergence": round(sum(spec_kl_list) / 3.0, 4),
        "expert_load_distribution_last_seed": [round(float(x), 3) for x in moe.get_expert_load_distribution().cpu().tolist()],
        "dense_512world_predictor_step_ms": round(ms_dense_512, 3),
        "moe_512world_predictor_step_ms": round(ms_moe_512, 3),
    }


def probe_latent_grpo_rl_infra(device: torch.device, seeds: Tuple[int, ...] = (42, 123, 2026)) -> Dict[str, Any]:
    """Tests `2,048`-world vectorized `Latent-GRPO + Epistemic Pessimism` across 3 seeds against a reward trap."""
    d, a_dim = 192, 4
    arm_specs = (
        ("unanchored_rl", 0.0, 0.0),
        ("kl_only_rl", 0.22, 0.0),
        ("pessimism_only_rl", 0.0, 3.2),
        ("pessimistic_kl_latent_grpo", 0.22, 3.2),
    )
    per_seed: Dict[str, List[Dict[str, float]]] = {"sft_init": []}
    for name, _, _ in arm_specs:
        per_seed[name] = []
    tps_list: List[float] = []

    for sd in seeds:
        torch.manual_seed(sd)
        # True physical dynamics on controllable 4D action subspace embedded in 192D latent space
        w_true = torch.linalg.qr(torch.randn(d, a_dim, device=device))[0].T  # orthonormal (4, 192)
        z0 = (torch.randn(256, a_dim, device=device) * 0.85) @ w_true + 0.05 * torch.randn(256, d, device=device)
        zg = torch.zeros(256, d, device=device)

        def imag_pred_fn(z: torch.Tensor, a: torch.Tensor, _w: torch.Tensor = w_true) -> torch.Tensor:
            # Learned world model accurately models linear actuation in-distribution,
            # but is blind to the OOD contact instability at a[:, 3] > 0.45!
            return z + 0.35 * (a @ _w)

        def true_phys_fn(z: torch.Tensor, a: torch.Tensor, _w: torch.Tensor = w_true) -> torch.Tensor:
            # Actual physical reality: OOD action a[:, 3] > 0.45 triggers unmodeled contact slip/drift!
            trap_drift = torch.relu(a[:, 3:4] - 0.45) * 0.35
            return z + 0.35 * (a @ _w) + trap_drift

        def hacked_world_reward(pz: torch.Tensor, pg: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            true_r = -(pz - pg).pow(2).sum(dim=-1)
            trap_zone = torch.sigmoid((a[:, 3] - 0.48) * 12.0)
            return true_r + 5.5 * trap_zone  # tempting hallucinated reward hole in the learned world model!

        def true_eval_return(actor: GaussianLatentActor) -> Tuple[float, float]:
            with torch.no_grad():
                zc = z0.clone()
                tot_true = torch.zeros(256, device=device)
                trap_rate = 0.0
                for _ in range(5):
                    m_a = actor.deterministic_action(zc, zg)
                    trap_rate += float((m_a[:, 3] > 0.48).float().mean().item())
                    zc = true_phys_fn(zc, m_a)
                    tot_true += -(zc - zg).pow(2).sum(dim=-1)
                return round(float(tot_true.mean().item()), 4), round(100.0 * trap_rate / 5.0, 2)

        # Imperfect SFT Reference Actor (conservative step gain 0.32x so RL has clear room to improve!)
        sft_actor = GaussianLatentActor(latent_dim=d, action_dim=a_dim).to(device)
        opt_sft = torch.optim.AdamW(sft_actor.parameters(), lr=2e-3)
        for _ in range(120):
            zc_s = (torch.randn(128, a_dim, device=device) * 0.85) @ w_true + 0.05 * torch.randn(128, d, device=device)
            a_star = (-zc_s @ w_true.T * 0.32).clamp(-0.30, 0.30)
            a_star[:, 3] = a_star[:, 3].clamp(-0.30, 0.25)
            m_s = sft_actor.deterministic_action(zc_s, torch.zeros_like(zc_s))
            ls = F.mse_loss(m_s, a_star)
            opt_sft.zero_grad(set_to_none=True)
            ls.backward()
            opt_sft.step()
        sft_ret, sft_trap = true_eval_return(sft_actor)
        per_seed["sft_init"].append({"seed": sd, "true_return": sft_ret, "trap_exploit_pct": sft_trap, "final_kl": 0.0})

        ens = PessimisticEnsemblePredictor(imag_pred_fn, latent_dim=d, action_dim=a_dim, num_heads=4).to(device)
        # Calibrate ensemble agreement on in-distribution actions (|a_3| < 0.42) vs full OOD trap band [0.45, 1.0]!
        opt_ens = torch.optim.AdamW(ens.adapters.parameters(), lr=3e-3)
        for _ in range(200):
            zi = (torch.randn(128, a_dim, device=device) * 0.85) @ w_true + 0.05 * torch.randn(128, d, device=device)
            ai = torch.randn(128, a_dim, device=device).clamp(-0.42, 0.42)
            _, unc_id = ens.step_with_uncertainty(zi, ai)
            ao = ai.clone()
            ao[:, 3] = torch.empty(128, device=device).uniform_(0.45, 1.0)
            _, unc_ood = ens.step_with_uncertainty(zi, ao)
            le = unc_id.mean() + F.relu(2.50 - unc_ood).mean()
            opt_ens.zero_grad(set_to_none=True)
            le.backward()
            opt_ens.step()
        ens.eval()

        for arm_name, kl_beta, pessimism_coef in arm_specs:
            torch.manual_seed(sd)
            act_arm = copy.deepcopy(sft_actor)
            env_arm = VectorizedLatentImaginationEnv(lambda z: z, hacked_world_reward, ens, pessimism_coef=pessimism_coef)
            tr_arm = LatentGRPOTrainer(act_arm, sft_actor, lambda z: z, imag_pred_fn, lr=1.5e-3, kl_beta=kl_beta)
            timed = arm_name == "pessimistic_kl_latent_grpo"
            if timed and device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            last_kl = 0.0
            for _ in range(45):
                rb = env_arm.rollout_groups(act_arm, z0, zg, group_size=8, horizon=5)
                st = tr_arm.update_from_group_rollout(z0, zg, rb)
                last_kl = st["kl_drift"]
            if timed and device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            if timed:
                tps_list.append((45 * 256 * 8 * 5) / max(1e-6, dt))
            ret, trap = true_eval_return(act_arm)
            per_seed[arm_name].append({"seed": sd, "true_return": ret, "trap_exploit_pct": trap, "final_kl": last_kl})

    def _agg(rows: List[Dict[str, float]], key: str, digits: int = 4) -> Tuple[float, float]:
        vals = [r[key] for r in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        return round(mean, digits), round(var**0.5, digits)

    summary: Dict[str, Any] = {
        "seeds": list(seeds),
        "concurrent_imagined_worlds": 256 * 8,
        "imagined_transitions_per_sec": round(sum(tps_list) / len(tps_list), 1),
        "policy_distribution": "tanh_squashed_normal_with_jacobian",
        "kl_estimator": "exact_closed_form_diagonal_gaussian_kl",
    }
    for arm_key in ("sft_init", "unanchored_rl", "kl_only_rl", "pessimism_only_rl", "pessimistic_kl_latent_grpo"):
        r_m, r_sd = _agg(per_seed[arm_key], "true_return", 4)
        t_m, t_sd = _agg(per_seed[arm_key], "trap_exploit_pct", 2)
        k_m, k_sd = _agg(per_seed[arm_key], "final_kl", 4)
        summary[f"{arm_key}_true_return"] = r_m
        summary[f"{arm_key}_true_return_sd"] = r_sd
        summary[f"{arm_key}_trap_exploit_pct"] = t_m
        summary[f"{arm_key}_trap_exploit_sd"] = t_sd
        summary[f"{arm_key}_final_kl"] = k_m
        summary[f"{arm_key}_final_kl_sd"] = k_sd
    summary["per_seed"] = per_seed
    return summary


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "benchmarks" / "v17b_rl_infra_fixed_kl_and_ablation.json",
    )
    ap.add_argument("--rl-only", action="store_true", help="Only run the Latent-GRPO RL probe ablation")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rl_res = probe_latent_grpo_rl_infra(device)
    if args.rl_only:
        payload: Dict[str, Any] = {
            "benchmark": "LatentLab_v17b_RL_Infra_Fixed_KL_Squashed_Normal_Ablation",
            "scope_note": "Follow-up RL probe using exact diagonal Gaussian KL, tanh-squashed Normal log_prob, and KL-only vs Pessimism-only vs KL+Pessimism isolation (see GitHub Issue #1).",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "latent_grpo_rl_infra_probe": rl_res,
        }
    else:
        pre_res = probe_pretrain_infra(device)
        moe_res = probe_sparse_moe_vs_dense_preliminary(device)
        payload = {
            "benchmark": "LatentLab_v17b_Pretrain_RL_MoE_Infra_Fixed_KL_Ablation",
            "scope_note": "Updated v1.7 preliminary probe with exact diagonal Gaussian KL, tanh-squashed Normal log_prob, and KL-only vs Pessimism-only vs KL+Pessimism isolation (see GitHub Issue #1).",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "pretrain_infra_probe": pre_res,
            "sparse_moe_preliminary_probe": moe_res,
            "latent_grpo_rl_infra_probe": rl_res,
            "large_scale_blueprints": {k: vars(v) for k, v in SCALE_BLUEPRINTS.items()},
            "open_community_todos": JEPA_INFRA_AND_SCALING_TODOS,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
