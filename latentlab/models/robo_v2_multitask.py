"""LatentBench-Robo v2 (`Robo-Std` & Official LIBERO-40) Multi-Task World Models (`robo_v2_multitask.py`).

Implements apples-to-apples `128x128` Dual-Cam (`agentview` + `wrist`) + `8D` Proprio + `7-DoF OSC_POSE`
language-conditioned multi-task models for official `LIBERO-40` (`Spatial / Object / Goal / LIBERO-10`):

  1. `PlatonicINTACTZeroV2` (`Specialist`, adapted from `vanwayplus/open_solved_jepa` [MIT] + `zju3dv/SADL` & `INTACT-JEPA`):
     ImageNet-pretrained `ResNet-18` + `16x16 SpatialSoftmax` dual-cam + `8D` proprio + `SADL/SIGReg`
     + `ARLatentPredictor` + `CenteredTangentAlignHead` (Zero-Template Corpus-Centered `CLIP` + `Linear CKA + dz`)
     + official 4-slot `IntentActionActor` (`~1.5 ms` zero-search `K=5` chunking; supports both language
     `platonic_intact` and oracle `visual_intact` modes).
  2. `RecurrentHACALIJEPAV2` (`Generalist *`, LatentLab):
     Adds a **Causal GRU Task-History State `h_t`** + `HA-CALI` latent world predictor + subgoal progress
     prediction on top of the identical `128x128` dual-cam + `8D` proprio encoder — explicitly testing
     whether recurrent temporal memory breaks `INTACT-Zero`'s memoryless bottleneck on 2-subgoal `LIBERO-10`.
  3. `DINOWMMultiTaskV2` (`Specialist`, `gaoyuezhou/dino_wm` adapted to Dual-Cam + Language):
     Frozen `facebook/dinov2-small` patch tokens for both cameras + `8D` proprio + language-conditioned
     forward latent dynamics & action-chunk head.
  4. `FlowDiffusion7DoFPolicy` (`PassLine`, Non-JEPA):
     Rectified-Flow ODE (`8`-step) `7-DoF` action-chunking policy on the identical `128x128` dual-cam +
     `8D` proprio + `CLIP` text inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.anti_collapse_zoo import sadl_supply_demand_loss
from latentlab.models.continuous_jepa import epps_pulley_sigreg
from latentlab.models.intact_zero import (
    ARLatentPredictor,
    CenteredTangentAlignHead,
    IntentActionActor,
    SpatialSoftmax2D,
    SpatialSoftmaxEncoder,
    tangent_hybrid_loss,
)


class DualViewResNetSpatialEncoder(nn.Module):
    """`open_solved_jepa`-aligned Dual-Cam (`128x128`) ResNet-18 + `16x16 SpatialSoftmax` + `8D` Proprio encoder.

    Uses `timm` ImageNet-pretrained `resnet18` when `use_timm_resnet18=True` and `timm` is installed;
    falls back cleanly to `SpatialSoftmaxEncoder(dual_cam=True)` for lightweight CPU tests.
    """

    def __init__(
        self,
        proprio_dim: int = 8,
        embed_dim: int = 256,
        use_timm_resnet18: bool = True,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.embed_dim = embed_dim
        self._use_timm = False

        if use_timm_resnet18:
            try:
                import timm

                self.trunk = timm.create_model(
                    "resnet18",
                    pretrained=pretrained,
                    features_only=True,
                    out_indices=(2, 3),  # stride 8 (128ch, 16x16) & stride 16 (256ch, 8x8)
                )
                self.kp_reduce = nn.Conv2d(128, 64, kernel_size=1)
                self.spatial_softmax = SpatialSoftmax2D(16, 16)
                self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
                self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
                self.proprio_mlp = nn.Sequential(
                    nn.Linear(proprio_dim, 128),
                    nn.LayerNorm(128),
                    nn.GELU(),
                    nn.Linear(128, 128),
                    nn.GELU(),
                )
                # Per cam: 64*2 keypoints + 256 global ctx = 384 -> 2 cams (768) + proprio (128) = 896
                self.fuse = nn.Sequential(
                    nn.Linear(384 * 2 + 128, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Linear(512, embed_dim),
                )
                self._use_timm = True
            except Exception:
                self._use_timm = False

        if not self._use_timm:
            self.fallback = SpatialSoftmaxEncoder(
                embed_dim=embed_dim,
                proprio_dim=proprio_dim,
                dual_cam=True,
                kp_hw=16,
            )

    def _encode_cam(self, img: torch.Tensor) -> torch.Tensor:
        x = img.float().div(255.0) if img.dtype == torch.uint8 else img.float()
        x = (x - self.img_mean) / self.img_std
        f2, f3 = self.trunk(x)
        kp = self.spatial_softmax(self.kp_reduce(f2))
        ctx = f3.mean(dim=(-2, -1))
        return torch.cat([kp, ctx], dim=-1)

    def forward(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        if not self._use_timm:
            return self.fallback(agentview, wrist=wrist, proprio=proprio)
        has_time = agentview.ndim == 5
        if has_time:
            b, t = agentview.shape[:2]
            av = agentview.flatten(0, 1)
            wr = wrist.flatten(0, 1)
            pr = proprio.flatten(0, 1)
        else:
            b, t = agentview.shape[0], 1
            av, wr, pr = agentview, wrist, proprio
        cam_feats = self._encode_cam(torch.cat([av, wr], dim=0))
        f_av, f_wr = cam_feats.chunk(2, dim=0)
        f_pr = self.proprio_mlp(pr.float())
        h = self.fuse(torch.cat([f_av, f_wr, f_pr], dim=-1))
        return h.reshape(b, t, -1) if has_time else h


@dataclass
class RoboV2Config:
    action_dim: int = 7
    chunk_steps: int = 5
    proprio_dim: int = 8
    embed_dim: int = 256
    text_dim: int = 512  # CLIP-B/32 = 512 (or SigLIP = 768)
    fiber_rank: int = 16
    goal_tau_scale: float = 5.0
    use_timm_resnet18: bool = True
    pretrained_backbone: bool = True


class PlatonicINTACTZeroV2(nn.Module):
    """Full `open_solved_jepa` Dual-Cam `128x128` + `8D` Proprio + `7-DoF` Platonic INTACT-Zero."""

    def __init__(self, cfg: RoboV2Config, text_mean: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.flat_act_dim = cfg.chunk_steps * cfg.action_dim
        self.encoder = DualViewResNetSpatialEncoder(
            proprio_dim=cfg.proprio_dim,
            embed_dim=cfg.embed_dim,
            use_timm_resnet18=cfg.use_timm_resnet18,
            pretrained=cfg.pretrained_backbone,
        )
        self.projector = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.embed_dim * 2),
            nn.LayerNorm(cfg.embed_dim * 2),
            nn.GELU(),
            nn.Linear(cfg.embed_dim * 2, cfg.embed_dim),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(self.flat_act_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.GELU(),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )
        self.predictor = ARLatentPredictor(embed_dim=cfg.embed_dim, depth=3, heads=8)
        self.intent_actor = IntentActionActor(
            embed_dim=cfg.embed_dim,
            action_emb_dim=cfg.embed_dim,
            action_dim=self.flat_act_dim,
            hidden_dim=768,
            depth=3,
        )
        self.tangent_head = CenteredTangentAlignHead(
            text_dim=cfg.text_dim,
            latent_dim=cfg.embed_dim,
            fiber_rank=cfg.fiber_rank,
            text_mean=text_mean,
        )

    def encode(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(av, wr, pr)
        z = self.projector(h)
        return h, z

    def _chunk_loss(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_chunk: torch.Tensor,
        tgt_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pe = self.action_encoder(prev_chunk.reshape(z.shape[0], -1).float())
        mean, log_std = self.intent_actor(z, intent, pe)
        tgt = tgt_chunk.reshape(z.shape[0], -1).float()
        nll = 0.5 * ((tgt - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()
        l1 = F.smooth_l1_loss(mean, tgt, beta=0.02)
        return 0.20 * nll + 2.5 * l1, (mean - tgt).abs().mean().detach()

    def compute_loss(
        self,
        av0: torch.Tensor,
        wr0: torch.Tensor,
        pr0: torch.Tensor,
        av1: torch.Tensor,
        wr1: torch.Tensor,
        pr1: torch.Tensor,
        av_fut: torch.Tensor,
        wr_fut: torch.Tensor,
        pr_fut: torch.Tensor,
        a_chunk: torch.Tensor,
        prev_chunk: torch.Tensor,
        e_text: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = av0.shape[0]
        # Stack 3 timepoints in 1 encoder pass for 3x GPU throughput
        av_cat = torch.cat([av0, av1, av_fut], dim=0)
        wr_cat = torch.cat([wr0, wr1, wr_fut], dim=0)
        pr_cat = torch.cat([pr0, pr1, pr_fut], dim=0)
        _, z_cat = self.encode(av_cat, wr_cat, pr_cat)
        z0, z1, z_fut = z_cat.chunk(3, dim=0)

        # 1. Forward JEPA Dynamics + SADL/SIGReg
        a_emb0 = self.action_encoder(a_chunk.reshape(b, -1).float()).unsqueeze(1)
        pred_z1 = self.predictor(z0.unsqueeze(1), a_emb0)[:, 0]
        l_pred = F.smooth_l1_loss(pred_z1, z1.detach(), beta=0.1)
        l_reg = 0.03 * epps_pulley_sigreg(torch.cat([z0, z1], dim=0)) + 0.04 * sadl_supply_demand_loss(z0, pred_z1)

        # 2. Zero-Template Centered Tangent Alignment (`sg(z0)` prevents static text collapse!)
        dz_fut = z_fut.detach() - z0.detach()
        pred_m, sem_fiber = self.tangent_head(z0, e_text, detach_state=True)
        tan = tangent_hybrid_loss(pred_m, dz_fut, sem_fiber=sem_fiber)

        # 3. Official 4-slot Isomorphic Intent-to-Action (local dz + visual future + predicted language tangent)
        m_local = z1.detach() - z0.detach()
        m_vis = dz_fut / self.cfg.goal_tau_scale
        l_loc, _ = self._chunk_loss(z0.detach(), m_local, prev_chunk, a_chunk)
        l_vis, mae_vis = self._chunk_loss(z0.detach(), m_vis, prev_chunk, a_chunk)
        l_txt, mae_txt = self._chunk_loss(z0.detach(), pred_m.detach() / self.cfg.goal_tau_scale, prev_chunk, a_chunk)
        l_actor = 0.25 * l_loc + 0.35 * l_vis + 0.40 * l_txt

        total = l_pred + l_reg + 0.8 * tan["loss"] + l_actor
        return total, {
            "total": float(total.item()),
            "pred": float(l_pred.item()),
            "tan_cos": float(tan["cos"].item()),
            "tan_cka": float(tan["cka"].item()),
            "mae_vis": float(mae_vis.item()),
            "mae_txt": float(mae_txt.item()),
        }

    @torch.no_grad()
    def act_direct(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        prev_chunk: torch.Tensor,
        mode: str = "platonic_intact",
        e_text: Optional[torch.Tensor] = None,
        z_goal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, z_t = self.encode(av, wr, pr)
        if mode == "platonic_intact":
            assert e_text is not None
            m_t, _ = self.tangent_head(z_t, e_text, detach_state=True)
            m_t = m_t / self.cfg.goal_tau_scale
        elif mode == "visual_intact":
            assert z_goal is not None
            m_t = (z_goal.float() - z_t.float()) / self.cfg.goal_tau_scale
        else:
            raise ValueError(f"Unknown mode: {mode}")
        pe = self.action_encoder(prev_chunk.reshape(z_t.shape[0], -1).float())
        act_flat = self.intent_actor.action_mean(z_t.float(), m_t.float(), pe.float())
        return act_flat.view(-1, self.cfg.chunk_steps, self.cfg.action_dim).clamp(-1.0, 1.0)


class RecurrentHACALIJEPAV2(nn.Module):
    """LatentLab Generalist `*` Architecture: `HA-CALI` + **Causal GRU Task Memory** for Long-Horizon `LIBERO-10`.

    Directly addresses `INTACT-Zero`'s memoryless Markov bottleneck by maintaining a recurrent
    task-progress memory `h_t = GRU([z_t, A(a_{t-1}), v_sem], h_{t-1})` alongside a forward latent
    world model & progress-value head.
    """

    def __init__(self, cfg: RoboV2Config, text_mean: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.flat_act_dim = cfg.chunk_steps * cfg.action_dim
        self.encoder = DualViewResNetSpatialEncoder(
            proprio_dim=cfg.proprio_dim,
            embed_dim=cfg.embed_dim,
            use_timm_resnet18=cfg.use_timm_resnet18,
            pretrained=cfg.pretrained_backbone,
        )
        self.projector = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.embed_dim * 2),
            nn.LayerNorm(cfg.embed_dim * 2),
            nn.GELU(),
            nn.Linear(cfg.embed_dim * 2, cfg.embed_dim),
        )
        self.tangent_head = CenteredTangentAlignHead(
            text_dim=cfg.text_dim,
            latent_dim=cfg.embed_dim,
            fiber_rank=cfg.fiber_rank,
            text_mean=text_mean,
        )
        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.GELU(),
        )
        self.act_enc = nn.Sequential(
            nn.Linear(self.flat_act_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.GELU(),
        )
        # Causal GRU Task Memory for multi-subgoal long-horizon LIBERO-10!
        self.gru = nn.GRU(input_size=cfg.embed_dim * 3, hidden_size=cfg.embed_dim, num_layers=1, batch_first=True)
        # Forward HA-CALI dynamics & IDM / progress heads
        self.dynamics = nn.Sequential(
            nn.Linear(cfg.embed_dim + self.flat_act_dim, cfg.embed_dim * 2),
            nn.LayerNorm(cfg.embed_dim * 2),
            nn.GELU(),
            nn.Linear(cfg.embed_dim * 2, cfg.embed_dim),
        )
        self.idm_head = nn.Sequential(
            nn.Linear(cfg.embed_dim * 2, 256),
            nn.GELU(),
            nn.Linear(256, self.flat_act_dim),
        )
        self.progress_head = nn.Sequential(
            nn.Linear(cfg.embed_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )
        self.actor = nn.Sequential(
            nn.Linear(cfg.embed_dim * 4, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Linear(768, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Linear(768, self.flat_act_dim),
        )

    def encode(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(av, wr, pr))

    def compute_sequence_loss(
        self,
        av_seq: torch.Tensor,  # (B, L, 3, H, W)
        wr_seq: torch.Tensor,
        pr_seq: torch.Tensor,  # (B, L, 8)
        a_seq: torch.Tensor,  # (B, L, K, 7)
        prev_a_seq: torch.Tensor,  # (B, L, K, 7)
        e_text: torch.Tensor,  # (B, D_txt)
        prog_seq: torch.Tensor,  # (B, L) normalized episode progress in [0, 1]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b, seq_len = av_seq.shape[:2]
        z_seq = self.encode(av_seq, wr_seq, pr_seq)  # (B, L, D)
        txt_e = self.text_proj(F.normalize(e_text.float(), dim=-1)).unsqueeze(1).expand(-1, seq_len, -1)
        pa_e = self.act_enc(prev_a_seq.reshape(b * seq_len, -1).float()).reshape(b, seq_len, -1)

        gru_in = torch.cat([z_seq, pa_e, txt_e], dim=-1)
        h_seq, _ = self.gru(gru_in)  # (B, L, D)

        # Forward latent world model + HA-CALI IDM & Progress bottlenecks
        a_flat = a_seq.reshape(b, seq_len, -1).float()
        z_pred_next = z_seq[:, :-1] + self.dynamics(torch.cat([z_seq[:, :-1], a_flat[:, :-1]], dim=-1))
        l_pred = F.smooth_l1_loss(z_pred_next, z_seq[:, 1:].detach(), beta=0.1)
        l_reg = 0.03 * epps_pulley_sigreg(z_seq.reshape(b * seq_len, -1))
        l_idm = F.smooth_l1_loss(
            self.idm_head(torch.cat([z_seq[:, :-1], z_seq[:, 1:]], dim=-1)),
            a_flat[:, :-1],
            beta=0.05,
        )
        prog_pred = self.progress_head(torch.cat([h_seq, txt_e], dim=-1)).squeeze(-1)
        l_prog = F.mse_loss(prog_pred, prog_seq.float())

        # Language tangent alignment on step transitions
        e_rep = e_text.unsqueeze(1).expand(-1, seq_len - 1, -1).reshape(-1, e_text.shape[-1])
        m_hat, sem = self.tangent_head(z_seq[:, :-1].reshape(-1, self.cfg.embed_dim), e_rep, detach_state=True)
        dz_step = (z_seq[:, 1:] - z_seq[:, :-1]).detach().reshape(-1, self.cfg.embed_dim)
        tan = tangent_hybrid_loss(m_hat, dz_step, sem_fiber=sem)

        # Memory-conditioned action chunk prediction
        m_all, _ = self.tangent_head(z_seq.reshape(-1, self.cfg.embed_dim), e_text.unsqueeze(1).expand(-1, seq_len, -1).reshape(-1, e_text.shape[-1]), detach_state=True)
        m_all = m_all.reshape(b, seq_len, -1)
        act_pred = self.actor(torch.cat([z_seq, h_seq, m_all, txt_e], dim=-1))
        l_act = F.smooth_l1_loss(act_pred, a_flat, beta=0.02)

        total = l_pred + l_reg + 0.35 * l_idm + 0.40 * l_prog + 0.50 * tan["loss"] + 2.5 * l_act
        return total, {
            "total": float(total.item()),
            "pred": float(l_pred.item()),
            "act_mae": float((act_pred - a_flat).abs().mean().item()),
            "prog_mse": float(l_prog.item()),
        }

    @torch.no_grad()
    def act_step(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        prev_chunk: torch.Tensor,
        e_text: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_t = self.encode(av, wr, pr)
        txt_e = self.text_proj(F.normalize(e_text.float(), dim=-1))
        pa_e = self.act_enc(prev_chunk.reshape(z_t.shape[0], -1).float())
        gru_in = torch.cat([z_t, pa_e, txt_e], dim=-1).unsqueeze(1)
        h_out, h_next = self.gru(gru_in, h_prev)
        h_t = h_out[:, 0]
        m_t, _ = self.tangent_head(z_t, e_text, detach_state=True)
        act_flat = self.actor(torch.cat([z_t, h_t, m_t, txt_e], dim=-1))
        return act_flat.view(-1, self.cfg.chunk_steps, self.cfg.action_dim).clamp(-1.0, 1.0), h_next


class DINOWMMultiTaskV2(nn.Module):
    """Frozen `facebook/dinov2-small` Dual-Cam Patch Tokens + `8D` Proprio + Language Multi-Task World Model."""

    def __init__(
        self,
        dino_dim: int = 384,
        proprio_dim: int = 8,
        text_dim: int = 512,
        embed_dim: int = 256,
        action_dim: int = 7,
        chunk_steps: int = 5,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.chunk_steps = chunk_steps
        self.flat_act_dim = action_dim * chunk_steps
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(dino_dim),
            nn.Linear(dino_dim, embed_dim),
            nn.GELU(),
        )
        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 2 + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(embed_dim + self.flat_act_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )
        self.actor = nn.Sequential(
            nn.Linear(embed_dim * 2 + self.flat_act_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, self.flat_act_dim),
        )

    def encode_features(self, av_feat: torch.Tensor, wr_feat: torch.Tensor, pr: torch.Tensor) -> torch.Tensor:
        z_av = self.patch_proj(av_feat.float())
        z_wr = self.patch_proj(wr_feat.float())
        z_pr = self.proprio_mlp(pr.float())
        return self.fuse(torch.cat([z_av, z_wr, z_pr], dim=-1))

    def compute_loss(
        self,
        av0_f: torch.Tensor,
        wr0_f: torch.Tensor,
        pr0: torch.Tensor,
        av1_f: torch.Tensor,
        wr1_f: torch.Tensor,
        pr1: torch.Tensor,
        a_chunk: torch.Tensor,
        prev_chunk: torch.Tensor,
        e_text: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = av0_f.shape[0]
        z0 = self.encode_features(av0_f, wr0_f, pr0)
        z1 = self.encode_features(av1_f, wr1_f, pr1)
        a_flat = a_chunk.reshape(b, -1).float()
        pa_flat = prev_chunk.reshape(b, -1).float()
        l_pred = F.smooth_l1_loss(z0 + self.dynamics(torch.cat([z0, a_flat], dim=-1)), z1.detach(), beta=0.1)
        te = self.text_proj(F.normalize(e_text.float(), dim=-1))
        a_pred = self.actor(torch.cat([z0, te, pa_flat], dim=-1))
        l_act = F.smooth_l1_loss(a_pred, a_flat, beta=0.02)
        total = l_pred + 2.5 * l_act
        return total, {"total": float(total.item()), "pred": float(l_pred.item()), "mae": float((a_pred - a_flat).abs().mean().item())}

    @torch.no_grad()
    def act_chunk(
        self,
        av_f: torch.Tensor,
        wr_f: torch.Tensor,
        pr: torch.Tensor,
        prev_chunk: torch.Tensor,
        e_text: torch.Tensor,
    ) -> torch.Tensor:
        z0 = self.encode_features(av_f, wr_f, pr)
        te = self.text_proj(F.normalize(e_text.float(), dim=-1))
        pa_flat = prev_chunk.reshape(z0.shape[0], -1).float()
        out = self.actor(torch.cat([z0, te, pa_flat], dim=-1))
        return out.view(-1, self.chunk_steps, self.action_dim).clamp(-1.0, 1.0)


class FlowDiffusion7DoFPolicy(nn.Module):
    """Non-JEPA Pass Line: `8`-step Rectified-Flow `7-DoF` Action-Chunking Policy on `128x128` Dual-Cam + Proprio."""

    def __init__(self, cfg: RoboV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.flat_act_dim = cfg.chunk_steps * cfg.action_dim
        self.encoder = DualViewResNetSpatialEncoder(
            proprio_dim=cfg.proprio_dim,
            embed_dim=cfg.embed_dim,
            use_timm_resnet18=cfg.use_timm_resnet18,
            pretrained=cfg.pretrained_backbone,
        )
        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.GELU(),
        )
        self.vel_net = nn.Sequential(
            nn.Linear(cfg.embed_dim * 2 + self.flat_act_dim + 1, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            nn.Linear(768, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            nn.Linear(768, self.flat_act_dim),
        )

    def compute_loss(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        e_text: torch.Tensor,
        a_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = av.shape[0]
        cond = torch.cat([self.encoder(av, wr, pr), self.text_proj(F.normalize(e_text.float(), dim=-1))], dim=-1)
        a1 = a_chunk.reshape(b, -1).float()
        a0 = torch.randn_like(a1)
        t = torch.rand(b, 1, device=av.device)
        at = (1.0 - t) * a0 + t * a1
        v_pred = self.vel_net(torch.cat([cond, at, t], dim=-1))
        loss = F.mse_loss(v_pred, a1 - a0)
        return loss, {"flow_mse": float(loss.item())}

    @torch.no_grad()
    def sample_chunk(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        e_text: torch.Tensor,
        ode_steps: int = 8,
    ) -> torch.Tensor:
        b = av.shape[0]
        cond = torch.cat([self.encoder(av, wr, pr), self.text_proj(F.normalize(e_text.float(), dim=-1))], dim=-1)
        a = torch.randn(b, self.flat_act_dim, device=av.device)
        dt = 1.0 / float(ode_steps)
        for k in range(ode_steps):
            t = torch.full((b, 1), k * dt, device=av.device)
            a = a + dt * self.vel_net(torch.cat([cond, a, t], dim=-1))
        return a.view(b, self.cfg.chunk_steps, self.cfg.action_dim).clamp(-1.0, 1.0)
