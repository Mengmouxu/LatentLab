"""Comprehensive Open-Source Anti-Collapse & World-Model Stabilization Zoo (`anti_collapse_zoo.py`).

Implements 15 controlled configurations across 4 scientific anti-collapse families under a strictly
identical `ConvSpatialEncoder` (`CoordConv`) + `AdaLNSpatialBlock` world-model backbone, giving
explicit academic and open-source credits to each canonical GitHub repository:

0. Collapse Control:
   - `unregularized`      : Online target without stop-grad, EMA, or variance loss (constant collapse).

I. Asymmetric Target & Momentum Family (No Explicit Variance Penalty):
   - `simsiam`            : Stop-Grad + Bottleneck MLP Predictor (`facebookresearch/simsiam`)
   - `ema_ijepa`          : Cosine Momentum EMA + Target LayerNorm (`facebookresearch/ijepa`, `facebookresearch/vjepa2`, `mila-iqia/spr`)
   - `dino_centering`     : EMA + Online Momentum Centering & Sharpening (`facebookresearch/dino`, `facebookresearch/dinov2`)

II. Covariance, Whitening & Manifold-Capacity Family (EMA-Free):
   - `barlow_twins`       : Cross-Correlation Identity Matrix (`facebookresearch/barlowtwins`)
   - `vicreg_ebjepa`      : Variance Hinge + Covariance Decorrelation (`facebookresearch/vicreg`, `facebookresearch/eb_jepa`)
   - `wmse_whitening`     : Differentiable Cholesky Batch Whitening (`htdt/self-supervised`, `vturrisi/solo-learn`)
   - `mmcr_capacity`      : Nuclear-Norm Maximum Manifold Capacity (`ThomasYerxa/mmcr`)

III. Distributional, Hyperspherical, Simplicial & Supply-Demand Geometry Family:
   - `align_uniform`      : Hypersphere Alignment + Log-RBF Uniformity (`ssnl/align_uniform`)
   - `simplicial_tdmpc2`  : Grouped Simplex Softmax Projection (`nicklashansen/tdmpc2`, `lavoiems/simplicial-embeddings`)
   - `sigreg_lewm`        : Sketched Isotropic Gaussian CF Test (`galilai-group/lejepa`, `lucas-maes/le-wm`)
   - `sadl_supply_demand` : Encoder-Predictor Supply-Demand Spectrum Alignment (`zju3dv/SADL`)

IV. Dynamics- & Control-Grounded Anti-Collapse Family (Solving Distractor Variance Hijacking):
   - `dino_wm_frozen`     : Frozen Pretrained ViT Patch World Model (`gaoyuezhou/dino_wm`, `facebookresearch/dinov2`)
   - `disreg_cswm`        : Temporal-Difference DISReg + Action-Contrastive Hinge (`mkarmann/motion-jepa`, `tkipf/c-swm`, `zju3dv/INTACT-JEPA`)
   - `ema_sigreg_hacali`  : Cosine EMA + SIGReg + Hazard-Aware Control/Value Bottleneck (`facebookresearch/vjepa2` + `lucas-maes/le-wm` + `LatentLab`)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.continuous_jepa import epps_pulley_sigreg
from latentlab.models.jepa_ecosystem import OpenJevConstraintJudge, vicreg_spatial_loss
from latentlab.models.micro_jepa import AdaLNSpatialBlock, ConvSpatialEncoder


# ==============================================================================
# 1. VERIFIED OPEN-SOURCE CREDITS REGISTRY (24 OFFICIAL GITHUB REPOSITORIES)
# ==============================================================================
ANTI_COLLAPSE_CREDITS_REGISTRY: Dict[str, Dict[str, Any]] = {
    "unregularized": {
        "family": "0. Collapse Control",
        "family_zh": "0. 坍缩对照组",
        "short_name": "Unregularized (No EMA / No Reg)",
        "repos": [],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Shared online target without stop-grad or regularizer (constant collapse baseline)",
    },
    "simsiam": {
        "family": "I. Asymmetric & Momentum",
        "family_zh": "I. 非对称停止梯度与动量目标",
        "short_name": "SimSiam (Stop-Grad + Bottleneck)",
        "repos": [
            ("facebookresearch/simsiam", "https://github.com/facebookresearch/simsiam"),
        ],
        "ema": False,
        "stop_grad": True,
        "mechanism": "Stop-gradient target + D->D/4->D bottleneck predictor + cosine alignment",
    },
    "ema_ijepa": {
        "family": "I. Asymmetric & Momentum",
        "family_zh": "I. 非对称停止梯度与动量目标",
        "short_name": "EMA + Target LN (I-JEPA / V-JEPA 2)",
        "repos": [
            ("facebookresearch/ijepa", "https://github.com/facebookresearch/ijepa"),
            ("facebookresearch/vjepa2", "https://github.com/facebookresearch/vjepa2"),
            ("mila-iqia/spr", "https://github.com/mila-iqia/spr"),
        ],
        "ema": True,
        "stop_grad": True,
        "mechanism": "Slow momentum teacher (tau=0.994) + parameterless target LayerNorm",
    },
    "dino_centering": {
        "family": "I. Asymmetric & Momentum",
        "family_zh": "I. 非对称停止梯度与动量目标",
        "short_name": "DINO Centering & Sharpening",
        "repos": [
            ("facebookresearch/dino", "https://github.com/facebookresearch/dino"),
            ("facebookresearch/dinov2", "https://github.com/facebookresearch/dinov2"),
        ],
        "ema": True,
        "stop_grad": True,
        "mechanism": "EMA teacher with online mean centering (c <- m*c + (1-m)*mean) + temperature sharpening",
    },
    "barlow_twins": {
        "family": "II. Covariance & Whitening",
        "family_zh": "II. 协方差去相关与流形容量",
        "short_name": "Barlow Twins (Cross-Corr Identity)",
        "repos": [
            ("facebookresearch/barlowtwins", "https://github.com/facebookresearch/barlowtwins"),
        ],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Pushes batch cross-correlation matrix C(z_pred, z_tgt) toward identity I",
    },
    "vicreg_ebjepa": {
        "family": "II. Covariance & Whitening",
        "family_zh": "II. 协方差去相关与流形容量",
        "short_name": "VICReg (EB-JEPA Var-Cov)",
        "repos": [
            ("facebookresearch/vicreg", "https://github.com/facebookresearch/vicreg"),
            ("facebookresearch/eb_jepa", "https://github.com/facebookresearch/eb_jepa"),
            ("facebookresearch/vicregl", "https://github.com/facebookresearch/vicregl"),
        ],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Per-channel std hinge max(0, 1-std) + off-diagonal covariance penalty",
    },
    "wmse_whitening": {
        "family": "II. Covariance & Whitening",
        "family_zh": "II. 协方差去相关与流形容量",
        "short_name": "W-MSE (Cholesky Whitening)",
        "repos": [
            ("htdt/self-supervised", "https://github.com/htdt/self-supervised"),
            ("vturrisi/solo-learn", "https://github.com/vturrisi/solo-learn"),
        ],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Hard batch Cholesky spherical whitening Sigma^{-1/2}(z - mu) + normalized MSE",
    },
    "mmcr_capacity": {
        "family": "II. Covariance & Whitening",
        "family_zh": "II. 协方差去相关与流形容量",
        "short_name": "MMCR (Manifold Capacity)",
        "repos": [
            ("ThomasYerxa/mmcr", "https://github.com/ThomasYerxa/mmcr"),
        ],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Maximizes nuclear norm ||Z_centroid||_* while compressing trajectory views",
    },
    "align_uniform": {
        "family": "III. Distributional & Simplex Geometry",
        "family_zh": "III. 分布检验、超球与单纯形几何",
        "short_name": "Align & Uniform (Hypersphere)",
        "repos": [
            ("ssnl/align_uniform", "https://github.com/ssnl/align_uniform"),
        ],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Unit-hypersphere alignment + pairwise Gaussian RBF log-potential uniformity",
    },
    "simplicial_tdmpc2": {
        "family": "III. Distributional & Simplex Geometry",
        "family_zh": "III. 分布检验、超球与单纯形几何",
        "short_name": "Simplicial Norm (SEM / TD-MPC2)",
        "repos": [
            ("nicklashansen/tdmpc2", "https://github.com/nicklashansen/tdmpc2"),
            ("lavoiems/simplicial-embeddings", "https://github.com/lavoiems/simplicial-embeddings"),
        ],
        "ema": True,
        "stop_grad": True,
        "mechanism": "Projects latent into G=32 probability simplices (V=8) with sharp Softmax(z/tau) + marginal entropy",
    },
    "sigreg_lewm": {
        "family": "III. Distributional & Simplex Geometry",
        "family_zh": "III. 分布检验、超球与单纯形几何",
        "short_name": "SIGReg (LeJEPA / LeWorldModel)",
        "repos": [
            ("galilai-group/lejepa", "https://github.com/galilai-group/lejepa"),
            ("lucas-maes/le-wm", "https://github.com/lucas-maes/le-wm"),
        ],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Cramer-Wold 1D random projections + Epps-Pulley CF test against N(0, I)",
    },
    "sadl_supply_demand": {
        "family": "III. Distributional & Simplex Geometry",
        "family_zh": "III. 分布检验、超球与单纯形几何",
        "short_name": "SADL (Supply-Demand Geometry)",
        "repos": [
            ("zju3dv/SADL", "https://github.com/zju3dv/SADL"),
        ],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Matches encoder variance supply spectrum to predictor directional variance demand",
    },
    "dino_wm_frozen": {
        "family": "IV. Dynamics- & Control-Grounded",
        "family_zh": "IV. 动态差分与控制感知防假高秩坍缩",
        "short_name": "DINO-WM (Frozen DINOv2 Patch)",
        "repos": [
            ("gaoyuezhou/dino_wm", "https://github.com/gaoyuezhou/dino_wm"),
            ("facebookresearch/dinov2", "https://github.com/facebookresearch/dinov2"),
        ],
        "ema": False,
        "stop_grad": True,
        "mechanism": "Freezes web-pretrained DINOv2 ViT-S/14 patches; immune to collapse but coarse on 5px UI",
    },
    "disreg_cswm": {
        "family": "IV. Dynamics- & Control-Grounded",
        "family_zh": "IV. 动态差分与控制感知防假高秩坍缩",
        "short_name": "DISReg + C-SWM (Motion + Contrast)",
        "repos": [
            ("mkarmann/motion-jepa", "https://github.com/mkarmann/motion-jepa"),
            ("tkipf/c-swm", "https://github.com/tkipf/c-swm"),
            ("zju3dv/INTACT-JEPA", "https://github.com/zju3dv/INTACT-JEPA"),
        ],
        "ema": False,
        "stop_grad": False,
        "mechanism": "Regularizes temporal difference dz = z_{t+1} - z_t (DISReg) + transition hinge (C-SWM)",
    },
    "ema_sigreg_hacali": {
        "family": "IV. Dynamics- & Control-Grounded",
        "family_zh": "IV. 动态差分与控制感知防假高秩坍缩",
        "short_name": "EMA + SIGReg + HA-CALI (LatentLab)",
        "repos": [
            ("facebookresearch/vjepa2", "https://github.com/facebookresearch/vjepa2"),
            ("lucas-maes/le-wm", "https://github.com/lucas-maes/le-wm"),
            ("danijar/dreamerv3", "https://github.com/danijar/dreamerv3"),
        ],
        "ema": True,
        "stop_grad": True,
        "mechanism": "Cosine EMA + SIGReg isotropy + Symlog IDM/Hazard-Value bottleneck filtering distractors",
    },
}


# ==============================================================================
# 2. STANDALONE ANTI-COLLAPSE REGULARIZERS & GEOMETRIC PROJECTIONS
# ==============================================================================
def _batch_center_tokens(z: torch.Tensor) -> torch.Tensor:
    """Centers across batch `dim=0` BEFORE flattening spatial tokens `(B, S, D)` -> `(B*S, D)`.

    Crucial for spatial ViT/Conv-ViT JEPAs: naive `(B*S, D)` centering lets fixed positional
    embeddings `pos[1, S, D]` fake full variance even when `z(x)` ignores the input image `x`!
    """
    zf = z.float()
    zc = zf - zf.mean(dim=0, keepdim=True)
    return zc.reshape(-1, zf.shape[-1])


def barlow_twins_loss(z_a: torch.Tensor, z_b: torch.Tensor, lambd: float = 5e-3) -> torch.Tensor:
    """Barlow Twins cross-correlation identity loss (`facebookresearch/barlowtwins`)."""
    if z_a.shape[0] < 2:
        return z_a.new_tensor(0.0)
    za_c = _batch_center_tokens(z_a)
    zb_c = _batch_center_tokens(z_b)
    n, d = za_c.shape
    if n < 4:
        return za_c.new_tensor(0.0)
    za_n = za_c / (za_c.std(dim=0, unbiased=False, keepdim=True) + 1e-4)
    zb_n = zb_c / (zb_c.std(dim=0, unbiased=False, keepdim=True) + 1e-4)
    corr = (za_n.T @ zb_n) / float(n)
    on_diag = torch.diagonal(corr).add_(-1.0).pow_(2).sum() / float(d)
    off_diag = (corr - torch.diag(torch.diagonal(corr))).pow(2).sum() / float(d)
    return on_diag + lambd * float(d) * off_diag


def wmse_cholesky_whitening(z: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    """Differentiable batch Cholesky spherical whitening (`htdt/self-supervised`, Ermolov et al. 2021)."""
    orig_shape = z.shape
    d = orig_shape[-1]
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        zc = _batch_center_tokens(z.float())
        n = zc.shape[0]
        if n <= d or orig_shape[0] < 2:
            return (zc / (zc.std(dim=0, unbiased=False, keepdim=True) + 1e-3)).reshape(orig_shape).to(z.dtype)
        if n > 1024:
            idx = torch.linspace(0, n - 1, 1024, device=z.device).long()
            z_cov = zc[idx]
        else:
            z_cov = zc
        cov = (z_cov.T @ z_cov) / float(max(1, z_cov.shape[0] - 1))
        cov = (1.0 - eps) * cov + eps * torch.eye(d, device=z.device, dtype=torch.float32)
        chol = torch.linalg.cholesky(cov)
        zw = torch.linalg.solve_triangular(chol, zc.T, upper=False).T
    return zw.reshape(orig_shape).to(z.dtype)


def wmse_loss(z_pred: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
    """W-MSE loss: aligns unit-normalized predictions against Cholesky-whitened targets."""
    zt_w = wmse_cholesky_whitening(z_tgt, eps=1e-2)
    zp_w = wmse_cholesky_whitening(z_pred, eps=1e-2)
    zp_n = F.normalize(zp_w.float(), dim=-1)
    zt_n = F.normalize(zt_w.float(), dim=-1)
    return 2.0 - 2.0 * (zp_n * zt_n).sum(dim=-1).mean()


def mmcr_manifold_capacity_loss(z0: torch.Tensor, z1_pred: torch.Tensor, z1_tgt: torch.Tensor) -> torch.Tensor:
    """Maximum Manifold Capacity Representation loss (`ThomasYerxa/mmcr`, Yerxa et al. NeurIPS 2023).

    Maximizes the nuclear norm (sum of singular values via SPD Gram spectrum `Tr sqrt(C C^T + eps I)`)
    of multi-view trajectory centroids while compressing within-transition view variance.
    """
    d = z0.shape[-1]
    with torch.amp.autocast(device_type=z0.device.type, enabled=False):
        u0 = F.normalize(z0.float().mean(dim=1), dim=-1, eps=1e-5)
        u1p = F.normalize(z1_pred.float().mean(dim=1), dim=-1, eps=1e-5)
        u1t = F.normalize(z1_tgt.float().mean(dim=1), dim=-1, eps=1e-5)
        views = torch.stack([u0, u1p, u1t], dim=1)  # (B, 3, D)
        centroids = views.mean(dim=1)  # (B, D)
        b_sz = centroids.shape[0]
        gram_c = centroids @ centroids.T + 1e-3 * torch.eye(b_sz, device=z0.device, dtype=torch.float32)
        s_cent = torch.linalg.eigvalsh(gram_c).clamp(min=1e-5).sqrt()
        v_flat = views.reshape(-1, d)
        m_sz = v_flat.shape[0]
        if m_sz <= d:
            gram_v = v_flat @ v_flat.T + 1e-3 * torch.eye(m_sz, device=z0.device, dtype=torch.float32)
        else:
            gram_v = v_flat.T @ v_flat + 1e-3 * torch.eye(d, device=z0.device, dtype=torch.float32)
        s_all = torch.linalg.eigvalsh(gram_v).clamp(min=1e-5).sqrt()
        nuc_cent = s_cent.sum() / float(max(1, b_sz))
        nuc_views = s_all.sum() / (3.0 * float(max(1, b_sz)))
        align = (1.0 - (u1p * u1t).sum(dim=-1)).mean()
    return -nuc_cent + 0.35 * nuc_views + 1.25 * align


def hypersphere_align_uniform_loss(
    z_pred: torch.Tensor,
    z_tgt: torch.Tensor,
    t: float = 2.0,
    unif_weight: float = 0.35,
) -> torch.Tensor:
    """Hyperspherical Alignment + Log-RBF Uniformity (`ssnl/align_uniform`, Wang & Isola ICML 2020)."""
    zp = F.normalize(z_pred.float().reshape(-1, z_pred.shape[-1]), dim=-1)
    zt = F.normalize(z_tgt.float().reshape(-1, z_tgt.shape[-1]), dim=-1)
    l_align = (zp - zt).pow(2).sum(dim=-1).mean()
    # Subsample up to 256 vectors for pairwise RBF Gaussian potential on S^{D-1}
    m = min(256, zt.shape[0])
    idx = torch.randperm(zt.shape[0], device=zt.device)[:m]
    sub = torch.cat([zp[idx[: m // 2]], zt[idx[m // 2 :]]], dim=0)
    sq_pdist = torch.cdist(sub, sub, p=2.0).pow(2)
    mask = ~torch.eye(sub.shape[0], dtype=torch.bool, device=sub.device)
    l_unif = torch.pdist(sub, p=2).pow(2).mul(-t).exp().mean().clamp(min=1e-8).log() if m > 2 else sq_pdist[mask].mean()
    return l_align + unif_weight * l_unif


def _safe_bn1d(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    """Applies `BatchNorm1d` across batch `B`, safely falling back to running stats when `B == 1`."""
    use_batch = bn.training and (x.shape[0] > 1)
    return F.batch_norm(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, use_batch, bn.momentum, bn.eps)


class SimplicialProjection(nn.Module):
    """Simplicial Embedding projection (`lavoiems/simplicial-embeddings` & `nicklashansen/tdmpc2`).

    Splits `D` channels into `G = D // V` groups of `V`-way simplices via temperature-scaled Softmax,
    structurally bounding representation norm (impossible to explode or collapse to zero vector).
    """

    def __init__(self, dim: int = 256, simplex_dim: int = 8, temperature: float = 0.5, num_tokens: int = 64) -> None:
        super().__init__()
        assert dim % simplex_dim == 0, f"dim={dim} must be divisible by simplex_dim={simplex_dim}"
        self.dim = dim
        self.num_tokens = num_tokens
        self.simplex_dim = simplex_dim
        self.num_groups = dim // simplex_dim
        self.temperature = temperature
        # Per-(token, channel) affine-free BatchNorm across batch `B` (works at B=1 eval via running stats!)
        self.bn = nn.BatchNorm1d(num_tokens * dim, affine=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        orig_shape = z.shape
        if z.ndim == 3 and z.shape[1] == self.num_tokens:
            zn = _safe_bn1d(self.bn, z.reshape(z.shape[0], self.num_tokens * self.dim)).reshape(orig_shape)
        else:
            zn = z
        grouped = zn.view(*orig_shape[:-1], self.num_groups, self.simplex_dim)
        probs = F.softmax(grouped / self.temperature, dim=-1)
        # Scale by sqrt(simplex_dim) so downstream dot-products stay O(1)
        return (probs * (self.simplex_dim**0.5)).reshape(orig_shape)


def sadl_supply_demand_loss(z_enc: torch.Tensor, z_pred: torch.Tensor) -> torch.Tensor:
    """Supply-And-Demand Geometric Collapse Loss (`zju3dv/SADL`, 2026).

    Prevents dominant shared components from starving minor subspaces by matching the encoder's
    per-direction variance supply to the predictor's directional variance demand + floor hinge.
    """
    if z_enc.shape[0] < 2:
        return z_enc.new_tensor(0.0)
    ze_c = _batch_center_tokens(z_enc)
    zp_c = _batch_center_tokens(z_pred)
    if ze_c.shape[0] < 4:
        return ze_c.new_tensor(0.0)
    supply_var = ze_c.var(dim=0, unbiased=False) + 1e-4
    demand_var = zp_c.var(dim=0, unbiased=False).detach() + 1e-4
    l_match = (supply_var.log() - demand_var.clamp(min=0.25).log()).pow(2).mean()
    l_floor = F.relu(0.65 - supply_var.sqrt()).mean()
    z_unit = F.normalize(ze_c, dim=-1)
    mean_dir_norm = z_unit.mean(dim=0).norm()
    cov = (ze_c.T @ ze_c) / float(ze_c.shape[0] - 1)
    l_decorr = (cov - torch.diag(torch.diagonal(cov))).pow(2).sum() / float(ze_c.shape[-1])
    return 0.35 * l_match + l_floor + 0.50 * mean_dir_norm + 0.03 * l_decorr


def disreg_cswm_motion_loss(
    z0: torch.Tensor,
    z1: torch.Tensor,
    z1_pred: torch.Tensor,
    margin: float = 0.35,
) -> torch.Tensor:
    """MotionJEPA DISReg (`mkarmann/motion-jepa`) + C-SWM Transition Hinge (`tkipf/c-swm`).

    - `DISReg`: applies batch-centered variance-covariance anti-collapse jointly to static embeddings `z0`
      AND temporal difference embeddings `dz = z1 - z0` so static background noise cannot hijack variance!
    - `C-SWM`: contrastive transition hinge separating true next state `z1` from batch-permuted `z1_neg`.
    """
    dz = (z1.float() - z0.float()) * 2.5
    l_disreg = 0.5 * vicreg_spatial_loss(_batch_center_tokens(z0)) + 0.85 * vicreg_spatial_loss(
        dz.reshape(-1, dz.shape[-1])
    )
    p1_hat = z1_pred.float().mean(dim=1)
    p1_pos = z1.float().mean(dim=1)
    perm = torch.roll(torch.arange(p1_pos.shape[0], device=z0.device), shifts=1)
    p1_neg = p1_pos[perm]
    d_pos = (p1_hat - p1_pos).pow(2).mean(dim=-1)
    d_neg = (p1_hat - p1_neg.detach()).pow(2).mean(dim=-1)
    l_hinge = F.relu(margin + d_pos - d_neg).mean()
    return l_disreg + 1.2 * l_hinge


# ==============================================================================
# 3. UNIFIED CONTROLLED WORLD-MODEL HARNESS FOR ANTI-COLLAPSE ABLATIONS
# ==============================================================================
@dataclass
class AntiCollapseZooConfig:
    method: str = "ema_sigreg_hacali"
    action_dim: int = 4
    latent_dim: int = 256
    n_layers: int = 4
    n_heads: int = 8
    ha_dim: int = 64
    ema_decay: float = 0.994
    discrete_jump_gate: bool = False
    task_grounded_readout: Optional[bool] = None
    ha_cali_weight: float = 0.22


class AntiCollapseControlledJEPA(nn.Module):
    """Identical backbone & CEM planner across all anti-collapse methods (`only` the anti-collapse rule changes)."""

    def __init__(self, cfg: AntiCollapseZooConfig) -> None:
        super().__init__()
        assert cfg.method in ANTI_COLLAPSE_CREDITS_REGISTRY, f"Unknown anti-collapse method: {cfg.method}"
        assert cfg.method != "dino_wm_frozen", "Use DINOWMWorldModel directly for dino_wm_frozen"
        self.cfg = cfg
        self.meta = ANTI_COLLAPSE_CREDITS_REGISTRY[cfg.method]
        self.is_task_grounded_readout: bool = (
            cfg.method in ("simplicial_tdmpc2", "ema_sigreg_hacali")
            if cfg.task_grounded_readout is None
            else bool(cfg.task_grounded_readout)
        )
        d = cfg.latent_dim

        self.encoder = ConvSpatialEncoder(d)
        self.enc_proj = nn.Linear(d, d)
        self.simsiam_bn = nn.BatchNorm1d(64 * d, affine=False) if cfg.method == "simsiam" else None
        self.simplicial = (
            SimplicialProjection(d, simplex_dim=8, temperature=0.35, num_tokens=64)
            if cfg.method == "simplicial_tdmpc2"
            else None
        )

        self.use_ema = bool(self.meta["ema"])
        self.target_encoder = copy.deepcopy(self.encoder) if self.use_ema else None
        self.target_enc_proj = copy.deepcopy(self.enc_proj) if self.use_ema else None
        if self.target_encoder is not None and self.target_enc_proj is not None:
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
            for p in self.target_enc_proj.parameters():
                p.requires_grad_(False)

        # DINO online centering buffer
        self.register_buffer("dino_center", torch.zeros(1, 1, d))

        # SimSiam asymmetric bottleneck predictor head (D -> D/4 -> D)
        self.simsiam_pred = (
            nn.Sequential(
                nn.Linear(d, d // 4, bias=False),
                nn.LayerNorm(d // 4),
                nn.GELU(),
                nn.Linear(d // 4, d),
            )
            if cfg.method == "simsiam"
            else None
        )

        # Identical Action-Conditioned Spatial Predictor (near-identity residual init matching HazardAwareHJEPA)
        self.action_mlp = nn.Sequential(nn.Linear(cfg.action_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.pred_pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.blocks = nn.ModuleList([AdaLNSpatialBlock(d, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.pred_norm = nn.LayerNorm(d)
        self.pred_out = nn.Linear(d, d)
        nn.init.normal_(self.pred_out.weight, std=0.01)
        nn.init.zeros_(self.pred_out.bias)
        self.use_post_ln = cfg.method not in ("unregularized", "simsiam")

        if cfg.discrete_jump_gate:
            self.jump_gate_head: Optional[nn.Linear] = nn.Linear(d, 1)
            nn.init.normal_(self.jump_gate_head.weight, std=0.02)
            nn.init.constant_(self.jump_gate_head.bias, -2.2)
            self.jump_rewrite_head: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
            )
            nn.init.normal_(self.jump_rewrite_head[-1].weight, std=0.02)
            nn.init.zeros_(self.jump_rewrite_head[-1].bias)
        else:
            self.jump_gate_head = None
            self.jump_rewrite_head = None

        # Quadrant-preserving spatial readout (4x4 x 64 = 1024 -> Linear(1024, d), never sum-pooling!)
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(d, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 16, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # HA-CALI controllability + hazard-value subspace (active only for `ema_sigreg_hacali`)
        self.ha_proj = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, cfg.ha_dim),
            nn.LayerNorm(cfg.ha_dim),
        )
        self.ha_idm = nn.Sequential(
            nn.Linear(cfg.ha_dim * 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, cfg.action_dim),
            nn.Tanh(),
        )
        self.ha_rew = nn.Sequential(nn.Linear(cfg.ha_dim + cfg.action_dim, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.ha_val = nn.Sequential(nn.Linear(cfg.ha_dim * 2, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

        # Identical Downstream Planning Readout Heads
        self.subgoal_head = nn.Sequential(
            nn.LayerNorm(d * 3), nn.Linear(d * 3, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d)
        )
        self.policy_head = nn.Sequential(
            nn.LayerNorm(d * 3), nn.Linear(d * 3, d), nn.GELU(), nn.Linear(d, cfg.action_dim), nn.Tanh()
        )
        self.value_head = nn.Sequential(nn.LayerNorm(d * 3), nn.Linear(d * 3, d), nn.GELU(), nn.Linear(d, 1))
        self.reward_head = nn.Sequential(nn.LayerNorm(d * 2), nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))

    def _post_encode(self, z_raw: torch.Tensor) -> torch.Tensor:
        m = self.cfg.method
        if self.simplicial is not None:
            return self.simplicial(z_raw)
        if m == "simsiam" and self.simsiam_bn is not None:
            # Official SimSiam (`facebookresearch/simsiam`, Table 2): per-(token, channel) affine-free BatchNorm
            orig = z_raw.shape
            return _safe_bn1d(self.simsiam_bn, z_raw.reshape(orig[0], 64 * orig[-1])).reshape(orig)
        if m in ("ema_ijepa", "dino_centering"):
            # Official I-JEPA / V-JEPA 2 / DINO ViT final LayerNorm
            return F.layer_norm(z_raw, (z_raw.shape[-1],))
        if m in ("mmcr_capacity", "align_uniform"):
            # Official MMCR / Align-Uniform hyperspherical embedding (scaled by sqrt(D) for O(1) coordinates)
            return F.normalize(z_raw, dim=-1) * (z_raw.shape[-1] ** 0.5)
        return z_raw

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc_proj(self.encoder(x))
        return self._post_encode(z)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_ema and self.target_encoder is not None and self.target_enc_proj is not None:
            zt = self.target_enc_proj(self.target_encoder(x))
            if self.cfg.method == "ema_ijepa":
                zt = F.layer_norm(zt.float(), (zt.shape[-1],)).to(zt.dtype)
            return self._post_encode(zt)
        return self.encode(x)

    @torch.no_grad()
    def update_ema(self, progress: float = 0.5) -> None:
        if not self.use_ema or self.target_encoder is None or self.target_enc_proj is None:
            return
        # Cosine EMA schedule tau -> 0.999 as in I-JEPA / V-JEPA 2 / BYOL
        base_tau = self.cfg.ema_decay
        tau = 1.0 - (1.0 - base_tau) * (0.5 * (1.0 + float(torch.cos(torch.tensor(progress * 3.14159265)).item())))
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)
        for p_o, p_t in zip(self.enc_proj.parameters(), self.target_enc_proj.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def pool(self, z: torch.Tensor) -> torch.Tensor:
        b, _, d = z.shape
        return self.spatial_proj(z.transpose(1, 2).reshape(b, d, 8, 8))

    def _step_tokens(self, z: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        cond = self.action_mlp(action.to(z.dtype))
        h = z + self.pred_pos
        for blk in self.blocks:
            h = blk(h, cond)
        h_norm = self.pred_norm(h)
        z_next = z + self.pred_out(h_norm)
        j_logits: Optional[torch.Tensor] = None
        if self.cfg.discrete_jump_gate and self.jump_gate_head is not None and self.jump_rewrite_head is not None:
            j_logits = self.jump_gate_head(h_norm)
            j_gate = torch.sigmoid(j_logits)
            z_next = z_next + j_gate * self.jump_rewrite_head(h_norm)
        if self.simplicial is not None:
            return self.simplicial(z_next), j_logits
        if self.use_post_ln:
            return F.layer_norm(z_next, (z.shape[-1],)), j_logits
        return z_next, j_logits

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z_next, _ = self._step_tokens(z, action)
        return z_next

    def predict_subgoal(self, pz: torch.Tensor, pg: torch.Tensor) -> torch.Tensor:
        pt = pg.expand(pz.shape[0], -1) if pg.shape[0] == 1 and pz.shape[0] > 1 else pg
        return self.subgoal_head(torch.cat([pz, pt, pt - pz], dim=-1))

    def predict_policy_pooled(self, pz: torch.Tensor, p_target: torch.Tensor) -> torch.Tensor:
        pt = p_target.expand(pz.shape[0], -1) if p_target.shape[0] == 1 and pz.shape[0] > 1 else p_target
        return self.policy_head(torch.cat([pz, pt, pt - pz], dim=-1))

    def predict_value_pooled(self, pz: torch.Tensor, p_target: torch.Tensor) -> torch.Tensor:
        pt = p_target.expand(pz.shape[0], -1) if p_target.shape[0] == 1 and pz.shape[0] > 1 else p_target
        return self.value_head(torch.cat([pz, pt, pt - pz], dim=-1)).squeeze(-1)

    def compute_loss(
        self,
        xb: torch.Tensor,
        ab: torch.Tensor,
        rb: torch.Tensor,
        vb: torch.Tensor,
        xg: torch.Tensor,
        x_subgoal: Optional[torch.Tensor] = None,
        is_expert: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        m = self.cfg.method
        z0 = self.encode(xb[:, 0])
        z1_on = self.encode(xb[:, 1])
        z2_on = self.encode(xb[:, 2])
        if self.use_ema:
            with torch.no_grad():
                z1_t = self.encode_target(xb[:, 1])
                z2_t = self.encode_target(xb[:, 2])
                zg_t = self.encode_target(xg)
                zsub_t = self.encode_target(x_subgoal) if x_subgoal is not None else z2_t
        elif self.meta["stop_grad"]:
            z1_t = z1_on.detach()
            z2_t = z2_on.detach()
            zg_t = self.encode(xg).detach()
            zsub_t = (self.encode(x_subgoal) if x_subgoal is not None else z2_on).detach()
        else:
            # EMA-free & stop-grad-free symmetric joint training (Unregularized, VICReg, Barlow, W-MSE, MMCR, SIGReg, SADL, DISReg)
            z1_t = z1_on
            z2_t = z2_on
            zg_t = self.encode(xg).detach()
            zsub_t = (self.encode(x_subgoal) if x_subgoal is not None else z2_on).detach()

        z1_p, j_logits1 = self._step_tokens(z0, ab[:, 0])
        z2_p, _ = self._step_tokens(z1_p, ab[:, 1])
        l_jump = z0.new_tensor(0.0)
        if self.cfg.discrete_jump_gate and j_logits1 is not None and m != "unregularized":
            with torch.no_grad():
                tok_j1 = (z1_t.detach().float() - z0.detach().float()).norm(dim=-1, keepdim=True)
                med1 = tok_j1.median().clamp(min=0.05)
                j_tgt = torch.sigmoid((tok_j1.squeeze(-1) / med1 - 1.6) * 5.0)
            l_jump = F.binary_cross_entropy_with_logits(j_logits1.squeeze(-1).float(), j_tgt) * 0.10

        # --- Method-Specific Anti-Collapse + World-Model Prediction Loss ---
        l_reg = z0.new_tensor(0.0)
        if m == "unregularized":
            l_pred = F.mse_loss(z1_p.float(), z1_t.float()) + 0.7 * F.mse_loss(z2_p.float(), z2_t.float())
        elif m == "simsiam":
            assert self.simsiam_pred is not None
            p1 = F.normalize(self.simsiam_pred(z1_p).float(), dim=-1)
            p2 = F.normalize(self.simsiam_pred(z2_p).float(), dim=-1)
            l_pred = (
                1.0
                - (p1 * F.normalize(z1_t.detach().float(), dim=-1)).sum(dim=-1).mean()
                + 0.7 * (1.0 - (p2 * F.normalize(z2_t.detach().float(), dim=-1)).sum(dim=-1).mean())
            )
        elif m == "ema_ijepa":
            l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
        elif m == "dino_centering":
            with torch.no_grad():
                batch_center = z1_t.float().mean(dim=(0, 1), keepdim=True)
                t_prob1 = F.softmax((z1_t.float() - self.dino_center) / 0.07, dim=-1)
                t_prob2 = F.softmax((z2_t.float() - self.dino_center) / 0.07, dim=-1)
                self.dino_center.mul_(0.90).add_(batch_center * 0.10)
            s_logp1 = F.log_softmax(z1_p.float() / 0.12, dim=-1)
            s_logp2 = F.log_softmax(z2_p.float() / 0.12, dim=-1)
            l_dino = -(t_prob1 * s_logp1).sum(dim=-1).mean() - 0.7 * (t_prob2 * s_logp2).sum(dim=-1).mean()
            l_pred = 0.5 * F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.35 * l_dino
        elif m == "barlow_twins":
            l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.detach().float()) + 0.7 * F.smooth_l1_loss(
                z2_p.float(), z2_t.detach().float()
            )
            l_reg = 0.25 * (barlow_twins_loss(z1_p, z1_t) + 0.5 * barlow_twins_loss(z0, z1_on))
        elif m == "vicreg_ebjepa":
            l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
            l_reg = 0.45 * (
                vicreg_spatial_loss(_batch_center_tokens(z0)) + vicreg_spatial_loss(_batch_center_tokens(z1_on))
            )
        elif m == "wmse_whitening":
            l_pred = wmse_loss(z1_p, z1_t) + 0.7 * wmse_loss(z2_p, z2_t)
            l_reg = 0.05 * F.smooth_l1_loss(z1_p.float(), z1_t.detach().float())
        elif m == "mmcr_capacity":
            l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.detach().float()) + 0.7 * F.smooth_l1_loss(
                z2_p.float(), z2_t.detach().float()
            )
            l_reg = 0.65 * mmcr_manifold_capacity_loss(
                _batch_center_tokens(z0).view(z0.shape),
                _batch_center_tokens(z1_p).view(z1_p.shape),
                _batch_center_tokens(z1_t).view(z1_t.shape),
            )
        elif m == "align_uniform":
            l_pred = hypersphere_align_uniform_loss(
                _batch_center_tokens(z1_p), _batch_center_tokens(z1_t)
            ) + 0.7 * hypersphere_align_uniform_loss(_batch_center_tokens(z2_p), _batch_center_tokens(z2_t))
        elif m == "simplicial_tdmpc2":
            # Simplicial cross-entropy across G simplices (`TD-MPC2` SimNorm + `SEM` marginal balance)
            d_s = 8
            g_s = self.cfg.latent_dim // d_s
            b_sz, n_tok = z0.shape[0], z0.shape[1]
            p1_prob = (z1_p.float() / (d_s**0.5)).clamp(min=1e-6).view(b_sz, n_tok, g_s, d_s)
            t1_prob = (z1_t.detach().float() / (d_s**0.5)).clamp(min=1e-6).view(b_sz, n_tok, g_s, d_s)
            p2_prob = (z2_p.float() / (d_s**0.5)).clamp(min=1e-6).view(b_sz, n_tok, g_s, d_s)
            t2_prob = (z2_t.detach().float() / (d_s**0.5)).clamp(min=1e-6).view(b_sz, n_tok, g_s, d_s)
            z0_prob = (z0.float() / (d_s**0.5)).clamp(min=1e-6).view(b_sz, n_tok, g_s, d_s)
            l_pred = -(t1_prob * p1_prob.log()).sum(dim=-1).mean() - 0.7 * (t2_prob * p2_prob.log()).sum(dim=-1).mean()
            p_bar = z0_prob.mean(dim=0)
            h_marg = -(p_bar * p_bar.clamp(min=1e-6).log()).sum(dim=-1).mean()
            l_reg = -0.35 * h_marg
        elif m == "sigreg_lewm":
            l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
            l_reg = 0.55 * (
                epps_pulley_sigreg(_batch_center_tokens(z0), n_proj=256)
                + 0.5 * epps_pulley_sigreg(_batch_center_tokens(z1_on), n_proj=256)
            )
        elif m == "sadl_supply_demand":
            l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
            l_reg = 0.35 * (sadl_supply_demand_loss(z0, z1_p) + 0.5 * sadl_supply_demand_loss(z1_on, z2_p))
        elif m == "disreg_cswm":
            l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.detach().float()) + 0.7 * F.smooth_l1_loss(
                z2_p.float(), z2_t.detach().float()
            )
            l_reg = 0.35 * disreg_cswm_motion_loss(z0, z1_on, z1_p)
        elif m == "ema_sigreg_hacali":
            l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
            l_sig = 0.10 * epps_pulley_sigreg(_batch_center_tokens(z0), n_proj=64)
            if self.cfg.ha_cali_weight > 0.0:
                symlog = lambda y: torch.sign(y) * torch.log1p(y.abs())  # noqa: E731
                c0 = self.ha_proj(self.pool(z0))
                c1 = self.ha_proj(self.pool(z1_on))
                cg = self.ha_proj(self.pool(zg_t)).detach()
                c1_p = self.ha_proj(self.pool(z1_p))
                l_ha = (
                    F.smooth_l1_loss(self.ha_idm(torch.cat([c0, c1, c1 - c0], dim=-1)).float(), ab[:, 0].float())
                    + 0.65
                    * (
                        F.smooth_l1_loss(
                            self.ha_rew(torch.cat([c0, ab[:, 0].to(c0.dtype)], dim=-1)).squeeze(-1).float(),
                            symlog(rb[:, 0].float()),
                        )
                        + F.smooth_l1_loss(
                            self.ha_val(torch.cat([c0, cg], dim=-1)).squeeze(-1).float(),
                            symlog(vb[:, 0].float()),
                        )
                    )
                    + 0.6 * F.smooth_l1_loss(c1_p.float(), c1.detach().float())
                )
                l_reg = l_sig + self.cfg.ha_cali_weight * l_ha
            else:
                l_reg = l_sig
        else:
            raise ValueError(f"Unhandled method {m}")

        # CRITICAL FAIRNESS ISOLATION:
        # Pure SSL anti-collapse families detach readout heads (`z0.detach()`) so supervised BC/value
        # gradients cannot artificially rescue a collapsed encoder; `simplicial_tdmpc2` (per official TD-MPC2
        # implicit RL world model) and `ema_sigreg_hacali` default to task-grounded readout gradients,
        # which can be overridden via `cfg.task_grounded_readout` for 2x2 attribution ablations.
        task_grounded = self.is_task_grounded_readout
        p0 = self.pool(z0 if task_grounded else z0.detach())
        pg = self.pool(zg_t).detach()
        psub_true = self.pool(zsub_t).detach()

        em = is_expert if is_expert is not None else torch.ones(z0.shape[0], dtype=torch.bool, device=z0.device)
        if bool(em.any().item()):
            psub_hat = self.predict_subgoal(p0[em], pg[em])
            l_sub = F.smooth_l1_loss(psub_hat.float(), psub_true[em].float())
            p_tgt_pol = psub_true[em] if x_subgoal is not None else pg[em]
            l_pol = F.smooth_l1_loss(self.predict_policy_pooled(p0[em], p_tgt_pol).float(), ab[em, 0].float())
        else:
            l_sub = z0.new_tensor(0.0)
            l_pol = z0.new_tensor(0.0)

        symlog = lambda y: torch.sign(y) * torch.log1p(y.abs())  # noqa: E731
        l_val = F.smooth_l1_loss(self.predict_value_pooled(p0, pg).float(), symlog(vb[:, 0].float()))
        l_rew = F.smooth_l1_loss(
            self.reward_head(torch.cat([p0, self.action_mlp(ab[:, 0].to(p0.dtype)).detach()], dim=-1)).squeeze(-1).float(),
            symlog(rb[:, 0].float()),
        )

        total = l_pred + l_jump + l_reg + 0.65 * l_sub + 0.65 * l_pol + 0.35 * l_val + 0.25 * l_rew
        return total, {
            "pred": float(l_pred.item()),
            "reg": float(l_reg.item()),
            "pol": float(l_pol.item()),
        }

    @torch.no_grad()
    def plan_cem(
        self,
        z0: torch.Tensor,
        z_goal: torch.Tensor,
        horizon: int = 4,
        num_samples: int = 64,
        num_elites: int = 12,
        num_iters: int = 2,
        anchor_weight: float = 0.30,
        jev_judge: Optional[OpenJevConstraintJudge] = None,
        jev_penalty_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        device = z0.device
        a_dim = self.cfg.action_dim
        p0 = self.pool(z0)
        pg = self.pool(z_goal)
        p_target = self.predict_subgoal(p0, pg)

        mean = torch.zeros(horizon, a_dim, device=device)
        zc_roll = z0
        for t in range(horizon):
            pt_r = self.pool(zc_roll)
            at_r = self.predict_policy_pooled(pt_r, p_target)[0].float()
            mean[t] = at_r
            zc_roll = self.predict_next(zc_roll, at_r.unsqueeze(0))
        pol_a0 = mean[0].clone()
        std = torch.full((horizon, a_dim), 0.35, device=device)

        pt_exp = p_target.expand(num_samples, -1)
        pg_exp = pg.expand(num_samples, -1)

        for it in range(num_iters):
            noise = torch.randn(num_samples, horizon, a_dim, device=device)
            acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -1.0, 1.0)
            if it == 0:
                acts[0] = mean

            zc = z0.expand(num_samples, -1, -1)
            cum_rew = torch.zeros(num_samples, device=device)
            jev_pen = torch.zeros(num_samples, device=device)
            for t in range(horizon):
                at = acts[:, t]
                pz_t = self.pool(zc)
                if jev_judge is not None and jev_penalty_fn is not None:
                    s_hat = jev_judge.predict_descriptors(pz_t)
                    jev_pen = jev_pen + jev_penalty_fn(s_hat, at)
                cum_rew = cum_rew + (0.94**t) * self.reward_head(
                    torch.cat([pz_t, self.action_mlp(at.to(pz_t.dtype))], dim=-1)
                ).squeeze(-1).float()
                zc = self.predict_next(zc, at)

            pz_end = self.pool(zc)
            l2_sub = (pz_end.float() - pt_exp.float()).pow(2).mean(dim=-1)
            l2_goal = (pz_end.float() - pg_exp.float()).pow(2).mean(dim=-1)
            v_end = self.predict_value_pooled(pz_end, pg_exp).float()
            prior_dev = (acts[:, 0] - pol_a0.unsqueeze(0)).pow(2).mean(dim=-1)

            cost = 0.75 * l2_sub + 0.35 * l2_goal - 0.35 * v_end - 0.25 * cum_rew + anchor_weight * prior_dev + jev_pen
            elites = acts[torch.topk(cost, k=num_elites, largest=False).indices]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0, unbiased=False).clamp(min=0.04)

        return mean[0].detach().cpu()


# ==============================================================================
# 4. COLLAPSE & VARIANCE-HIJACKING DIAGNOSTIC SUITE
# ==============================================================================
@torch.no_grad()
def synthesize_high_entropy_distractor_frames(x_clean: torch.Tensor, seed: int = 2026) -> torch.Tensor:
    """Overlays realistic high-entropy animated corner PIP/ad widgets without occluding UI buttons or robot workspace.

    Places two 10x10 animated RGB noise widgets in the top-left and top-right corners (`y=0..10, x=0..10 & 54..64`),
    injecting high raw pixel variance that hijacks isotropic/covariance regularizers (`Distractor Variance Hijacking`)
    without blocking central workspace or bottom/header buttons.
    """
    g = torch.Generator(device=x_clean.device)
    g.manual_seed(seed)
    b, c, h, w = x_clean.shape
    noise = torch.rand((b, c, h, w), generator=g, device=x_clean.device, dtype=x_clean.dtype)
    mask = torch.zeros((1, 1, h, w), device=x_clean.device, dtype=x_clean.dtype)
    cw = max(8, w // 6)
    mask[:, :, :cw, -cw:] = 0.90  # top-right animated ad/status widget (leaves top-left wrist PiP untouched!)
    mask[:, :, -cw:, :cw] = 0.85  # bottom-left animated ad/status widget
    return torch.clamp(x_clean * (1.0 - mask) + noise * mask, 0.0, 1.0)


@torch.no_grad()
def diagnose_latent_collapse(
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    pool_fn: Callable[[torch.Tensor], torch.Tensor],
    predict_next_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    actions: torch.Tensor,
) -> Dict[str, float]:
    """Quantifies both Classical Constant Collapse (`mean_std -> 0`) and Distractor Hijacking (`ctrl_var_pct -> 0`)."""
    z0 = encode_fn(x0)
    z1 = encode_fn(x1)
    z2 = encode_fn(x2)
    x0_dist = synthesize_high_entropy_distractor_frames(x0)
    z0_dist = encode_fn(x0_dist)

    p0 = pool_fn(z0).float() if z0.ndim == 3 else z0.float()
    # Center strictly across batch `dim=0` BEFORE flattening tokens so spatial pos-embeddings cannot fake std/eRank!
    zc = _batch_center_tokens(z0)
    stds = zc.std(dim=0, unbiased=False)
    mean_std = float(stds.mean().item())
    dead_pct = float((stds < 0.01).float().mean().item() * 100.0)

    svals = torch.linalg.svdvals(zc)
    p = svals.pow(2)
    p = p / (p.sum() + 1e-12)
    erank = float((-(p * (p + 1e-12).log()).sum()).exp().item())

    # Action-Controllable Transition Energy vs Exogenous Distractor Energy (%)
    e_action_dyn = (z1.float() - z0.float()).pow(2).mean().item()
    e_distractor = (z0_dist.float() - z0.float()).pow(2).mean().item()
    if mean_std < 1e-3:
        ctrl_var_pct = 0.0
    else:
        ctrl_var_pct = float(100.0 * e_action_dyn / (e_action_dyn + e_distractor + 1e-10))

    # Ridge-regression Linear Inverse-Dynamics R^2 on frozen pooled latents [p0, p1 - p0] -> a_0
    p1 = pool_fn(z1).float() if z1.ndim == 3 else z1.float()
    x_feat = torch.cat([p0, p1 - p0], dim=-1)
    x_feat = x_feat - x_feat.mean(dim=0, keepdim=True)
    y_act = actions[:, 0].float()
    y_c = y_act - y_act.mean(dim=0, keepdim=True)
    n_s = x_feat.shape[0]
    n_tr = max(16, int(0.75 * n_s))
    reg_eye = 1e-1 * torch.eye(x_feat.shape[1], device=x_feat.device)
    w_idm = torch.linalg.solve(x_feat[:n_tr].T @ x_feat[:n_tr] + reg_eye, x_feat[:n_tr].T @ y_c[:n_tr])
    y_hat = x_feat[n_tr:] @ w_idm
    ss_res = (y_c[n_tr:] - y_hat).pow(2).sum().item()
    ss_tot = y_c[n_tr:].pow(2).sum().item() + 1e-8
    idm_r2 = float(max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) * 100.0) if mean_std >= 1e-3 else 0.0

    # 2-Step Open-Loop Rollout Normalized Drift
    z1_p = predict_next_fn(z0, actions[:, 0])
    z2_p = predict_next_fn(z1_p, actions[:, 1])
    denom = float(z2.float().std().item() + 1e-4)
    rollout_nrmse = float((z2_p.float() - z2.float()).pow(2).mean().sqrt().item() / denom)

    return {
        "mean_std": round(mean_std, 4),
        "dead_pct": round(dead_pct, 1),
        "erank": round(erank, 2),
        "ctrl_var_pct": round(ctrl_var_pct, 1),
        "idm_r2_pct": round(idm_r2, 1),
        "rollout_nrmse": round(rollout_nrmse, 4),
    }
