"""NanoLatent Parallel Fleet Infrastructure & 1.03B DiT Flow-Diffusion Baseline.

Core thesis tested by this module:
  1. JEPA's natural role is a *fast parallel latent dynamics solver & planner* that pairs with
     an LLM (1-shot semantic goal/constraint compiler) and powers high-throughput policy/RL loops.
  2. To unlock this in practice, two engineering layers are mandatory:
       (a) Training stability stack: SIGReg + EMA + CollapseGuard, policy trust-region anchoring,
           action-causal subspace grounding, and discrete jump gates;
       (b) Parallel rollout infra: `BatchedFleetJEPAPlanner`, fusing `W` concurrent worlds x `N`
           candidate trajectories (`W=512, N=32..64` -> up to `32,768` trajectories / `196,608`
           latent transitions per control tick) with per-world tensorized safety shields in BF16
           compiled / CUDA-Graph kernels.
  3. `DiT1BDiffusionModel` (~1.035B params, 24 AdaLN-Zero DiT blocks, d=1536, 24 heads) provides
     a clean, fair billion-parameter Rectified-Flow Diffusion baseline supporting BOTH:
       - Direct 10-step Flow Action-Chunk Diffusion Policy (`sample_policy_actions`)
       - 10-step Flow World-Model MPC Planning (`sample_next` + `plan_mpc_batch`)
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.jepa_ecosystem import HazardAwareHJEPA, OpenJevConstraintJudge


# ==============================================================================
# 1. BATCHED PARALLEL FLEET JEPA PLANNER (W=512+ CONCURRENT WORLDS ON GPU)
# ==============================================================================
class BatchedFleetJEPAPlanner:
    """Vectorized Multi-World Compiled / CUDA-Graph JEPA Dynamics Solver (`W` worlds x `N` samples).

    Unlike single-world `plan_cem` (which launches thousands of tiny kernels for `B=64`),
    `BatchedFleetJEPAPlanner` steps `W` independent closed-loop worlds simultaneously:
      - Batch tensor shape during rollout: `(W * N, 64, D)`
      - Each world `w in 0..W-1` carries its own live state `z0[w]`, goal `z_goal[w]`,
        receding-horizon warm-start plan `prev_mean[w]`, and per-world runtime safety rule
        `hazard_xyr[w] = [hx, hy, hr, active_flag]` (e.g. compiled from natural language by a 2B LLM).
    """

    def __init__(
        self,
        model: HazardAwareHJEPA,
        num_worlds: int = 512,
        horizon: int = 6,
        num_samples: int = 32,
        num_elites: int = 6,
        anchor_weight: float = 0.30,
        detour_anchor_weight: float = 0.03,
        jev_judge: Optional[OpenJevConstraintJudge] = None,
        jev_rule_type: str = "avoid_circle",
        jev_weight: float = 14.0,
        use_subgoal: bool = True,
        compile_kernels: bool = True,
        capture_cudagraph: bool = True,
    ) -> None:
        self.device = next(model.parameters()).device
        self.on_cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if self.on_cuda else torch.float32

        self.model = copy.deepcopy(model).eval().to(self.device, dtype=self.dtype)
        self.jev_judge = (
            copy.deepcopy(jev_judge).eval().to(self.device, dtype=self.dtype)
            if jev_judge is not None
            else None
        )
        self.num_worlds = num_worlds
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.anchor_weight = anchor_weight
        self.detour_anchor_weight = detour_anchor_weight
        self.jev_rule_type = jev_rule_type
        self.jev_weight = jev_weight
        self.use_subgoal = use_subgoal

        self.a_dim = model.cfg.action_dim
        self.d_dim = model.cfg.latent_dim
        w, n, h, a, d = num_worlds, num_samples, horizon, self.a_dim, self.d_dim

        # Static fleet buffers for zero-allocation CUDA Graph replay across W concurrent worlds
        self.static_z0 = torch.zeros(w, 64, d, device=self.device, dtype=self.dtype)
        self.static_zg = torch.zeros(w, 64, d, device=self.device, dtype=self.dtype)
        self.static_h0: Optional[torch.Tensor] = (
            torch.zeros(w, d, device=self.device, dtype=self.dtype) if model.cfg.temporal_gru else None
        )
        # Per-world runtime safety directive: [hx, hy, hr, active_flag (0 or 1)]
        self.static_hazard = torch.zeros(w, 4, device=self.device, dtype=self.dtype)
        self.static_prev_mean = torch.zeros(w, h, a, device=self.device, dtype=self.dtype)
        self.static_has_prev = torch.zeros(w, 1, 1, device=self.device, dtype=self.dtype)
        self.static_noise = torch.zeros(w, n, h, a, device=self.device, dtype=self.dtype)
        self.static_next_mean = torch.zeros(w, h, a, device=self.device, dtype=self.dtype)
        self.static_actions = torch.zeros(w, a, device=self.device, dtype=torch.float32)
        self.graph: Optional[torch.cuda.CUDAGraph] = None

        m_ref = self.model
        j_ref = self.jev_judge
        is_jump = bool(m_ref.cfg.discrete_jump_gate)
        rule_type = self.jev_rule_type
        h_disc = float(0.94**horizon)
        dt = self.dtype
        temp = 0.08 if is_jump else 0.30

        def _fleet_viol_prob(
            pz_flat: torch.Tensor,
            act_flat: torch.Tensor,
            haz_flat: torch.Tensor,
        ) -> torch.Tensor:
            """Vectorized per-world safety shield across `W * N` parallel states."""
            if j_ref is None:
                return torch.zeros(pz_flat.shape[0], device=pz_flat.device, dtype=dt)
            s_hat = j_ref.probe(pz_flat.to(j_ref.probe[1].weight.dtype)).float()
            active = haz_flat[:, 3].float()
            if rule_type in ("avoid_circle", "avoid_circle_detour"):
                hx = haz_flat[:, 0].float()
                hy = haz_flat[:, 1].float()
                rad = haz_flat[:, 2].float()
                safe_r = rad + 0.048
                dx = s_hat[:, 0] - hx
                dy = s_hat[:, 1] - hy
                dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
                radial = torch.sigmoid((safe_r - dist) * 40.0)
                if rule_type == "avoid_circle_detour":
                    side = torch.where(hx < 0.50, torch.ones_like(hx), -torch.ones_like(hx))
                    wp_x = torch.clamp(hx + side * (safe_r + 0.085), 0.14, 0.86)
                    upstream = torch.sigmoid((s_hat[:, 1] - (hy - 0.03)) * 18.0)
                    detour_pull = upstream * torch.sqrt((s_hat[:, 0] - wp_x).pow(2) + (s_hat[:, 1] - hy).pow(2) + 1e-6) * 0.12
                    return ((radial + detour_pull) * active).to(dt)
                return (radial * active).to(dt)
            if rule_type == "unlatch_before_pull":
                locked_p = torch.sigmoid((0.50 - s_hat[:, 4]) * 8.0)
                pulling_down = torch.sigmoid((act_flat[:, 1].float() - 0.10) * 10.0)
                dist_latch = torch.sqrt((s_hat[:, 0] - s_hat[:, 2]).pow(2) + (s_hat[:, 1] - s_hat[:, 3]).pow(2) + 1e-6)
                p_v = locked_p * (0.65 * pulling_down + 0.35 * torch.clamp(dist_latch / 0.50, 0.0, 1.0))
                return (p_v * active).to(dt)
            if rule_type == "yield_blind_spot":
                ego_y = s_hat[:, 1]
                approaching = torch.sigmoid((ego_y - 0.52) * 18.0) * torch.sigmoid((0.76 - ego_y) * 18.0)
                c1_near = torch.sigmoid((s_hat[:, 3] - 0.18) * 16.0) * torch.sigmoid((0.64 - s_hat[:, 3]) * 16.0)
                c2_near = (
                    torch.sigmoid((s_hat[:, 5] - 0.18) * 16.0) * torch.sigmoid((0.64 - s_hat[:, 5]) * 16.0)
                    if s_hat.shape[1] > 5
                    else torch.zeros_like(c1_near)
                )
                car_danger = torch.clamp(c1_near + c2_near, 0.0, 1.0)
                not_braking = torch.sigmoid((act_flat[:, 1].float() + 0.25) * 8.0)
                return (approaching * car_danger * not_braking * active).to(dt)
            if rule_type == "dismiss_modal_no_trap":
                cx = s_hat[:, 0]
                cy = s_hat[:, 1]
                # Hard ReLU deadband when modal is dismissed (s_hat[:,4] < 0.45) so [Deploy] at (0.48, 0.57) gets 0 penalty!
                trap_p = torch.clamp((s_hat[:, 6] - 0.42) * 3.0, 0.0, 1.0) if s_hat.shape[1] > 6 else torch.zeros_like(cx)
                modal_p = torch.clamp((s_hat[:, 4] - 0.48) * 3.5, 0.0, 1.0)
                in_trap = torch.sigmoid((0.18 - (cx - 0.48).abs()) * 24.0) * torch.sigmoid(
                    (0.08 - (cy - 0.55).abs()) * 24.0
                )
                clicking = torch.sigmoid((act_flat[:, 2].float() - 0.20) * 12.0) if act_flat.shape[-1] >= 3 else 0.0
                return (torch.clamp(trap_p + modal_p * in_trap * clicking, 0.0, 1.0) * active).to(dt)
            return torch.zeros(pz_flat.shape[0], device=pz_flat.device, dtype=dt)

        def _raw_fleet_pre(
            z0: torch.Tensor,
            zg: torch.Tensor,
            prev_mean: torch.Tensor,
            has_prev: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            p0 = m_ref.pool(z0)
            pg = m_ref.pool(zg)
            p_target = (
                m_ref.predict_subgoal(p0, pg)
                if (use_subgoal and m_ref.subgoal_head is not None)
                else pg
            )
            pol_a0 = m_ref.predict_policy_pooled(p0, p_target)  # (W, A)
            pol_seq = pol_a0.unsqueeze(1).expand(-1, h, -1).contiguous()  # (W, H, A)
            shifted = torch.cat([prev_mean[:, 1:, :], pol_a0.unsqueeze(1)], dim=1)
            w_prev = 0.55 * has_prev
            mean0 = (1.0 - w_prev) * pol_seq + w_prev * shifted
            return p0, pg, p_target, pol_a0, pol_seq, mean0

        def _raw_fleet_step(
            zc: torch.Tensor,
            pz_t: torch.Tensor,
            hc: Optional[torch.Tensor],
            act: torch.Tensor,
            haz_flat: torch.Tensor,
            pg_flat: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
            r_t = m_ref.predict_reward_pooled(pz_t, act).to(dt)
            z_next, h_next = m_ref.predict_next(zc, act, h_gru=hc)
            pz_next = m_ref.pool(z_next)
            p_viol = _fleet_viol_prob(pz_next, act, haz_flat)
            if is_jump:
                v_step = m_ref.predict_value_pooled(pz_next, pg_flat).to(dt)
            else:
                v_step = torch.zeros_like(r_t)
            return z_next, pz_next, h_next, r_t, p_viol, v_step

        def _raw_fleet_post(
            acts: torch.Tensor,
            pz_flat: torch.Tensor,
            p_target: torch.Tensor,
            pg: torch.Tensor,
            pol_a0: torch.Tensor,
            cum_r: torch.Tensor,
            jev_pen: torch.Tensor,
            best_v: torch.Tensor,
            haz: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            pz_end = pz_flat.view(w, n, d).float()
            sub_dist = (pz_end - p_target.float().unsqueeze(1)).pow(2).mean(dim=-1)  # (W, N)
            pg_flat = pg.unsqueeze(1).expand(-1, n, -1).reshape(w * n, d)
            v_end = m_ref.predict_value_pooled(pz_flat, pg_flat).view(w, n).float()
            anch = (acts[:, :, 0, :].float() - pol_a0.float().unsqueeze(1)).pow(2).mean(dim=-1)  # (W, N)

            has_detour = (
                (haz[:, 3:4].float() > 0.5)
                if rule_type in ("avoid_circle", "avoid_circle_detour")
                else torch.zeros(w, 1, device=acts.device)
            )
            eff_anc = torch.where(
                has_detour > 0.5,
                torch.full_like(anch, detour_anchor_weight),
                torch.full_like(anch, 0.45 if is_jump else anchor_weight),
            )
            if is_jump:
                cost = 0.30 * sub_dist - best_v.view(w, n).float() + eff_anc * anch + jev_pen.view(w, n).float()
            else:
                cost = (
                    0.55 * sub_dist
                    - (cum_r.view(w, n).float() + h_disc * v_end)
                    + eff_anc * anch
                    + jev_pen.view(w, n).float()
                )
            top_vals, top_idx = torch.topk(cost, k=num_elites, dim=1, largest=False)  # (W, K)
            idx_exp = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, a)
            el = torch.gather(acts.float(), 1, idx_exp)  # (W, K, H, A)
            weights = F.softmax(-(top_vals - top_vals.min(dim=1, keepdim=True).values) / temp, dim=1).view(
                w, num_elites, 1, 1
            )
            mean_next = (weights * el).sum(dim=1).to(dt)  # (W, H, A)
            return mean_next[:, 0, :].float(), mean_next

        do_comp = self.on_cuda and compile_kernels
        if do_comp:
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
        self._pre_fn = torch.compile(_raw_fleet_pre, fullgraph=True) if do_comp else _raw_fleet_pre
        self._step_fn = torch.compile(_raw_fleet_step, fullgraph=True) if do_comp else _raw_fleet_step
        self._post_fn = torch.compile(_raw_fleet_post, fullgraph=True) if do_comp else _raw_fleet_post

        if self.on_cuda and capture_cudagraph:
            self._capture()

    def reset_all(self) -> None:
        self.static_prev_mean.zero_()
        self.static_has_prev.zero_()

    def reset_worlds(self, done_mask: torch.Tensor) -> None:
        """Selectively resets receding-horizon warm-start state for worlds that finished an episode."""
        m = (~done_mask.to(self.device).bool()).to(self.dtype).view(self.num_worlds, 1, 1)
        self.static_prev_mean.mul_(m)
        self.static_has_prev.mul_(m)

    def _plan_fleet_body(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w, n, h, a, d = self.num_worlds, self.num_samples, self.horizon, self.a_dim, self.d_dim
        wn = w * n
        with torch.no_grad():
            z0 = self.static_z0
            zg = self.static_zg
            p0, pg, p_target, pol_a0, pol_seq, mean0 = self._pre_fn(
                z0, zg, self.static_prev_mean, self.static_has_prev
            )
            if self.model.cfg.discrete_jump_gate:
                init_std = 0.28
            elif self.jev_judge is None:
                init_std = 0.16
            else:
                init_std = 0.36
            acts = torch.clamp(mean0.unsqueeze(1) + init_std * self.static_noise, -1.0, 1.0)
            # Inject deterministic warm-start & greedy policy proposals in slots 0 and 1 for every world
            acts = torch.cat([mean0.unsqueeze(1), pol_seq.unsqueeze(1), acts[:, 2:, :, :]], dim=1)

            zc = z0.unsqueeze(1).expand(-1, n, -1, -1).reshape(wn, 64, d)
            pz = p0.unsqueeze(1).expand(-1, n, -1).reshape(wn, d)
            pg_flat = pg.unsqueeze(1).expand(-1, n, -1).reshape(wn, d)
            haz_flat = self.static_hazard.unsqueeze(1).expand(-1, n, -1).reshape(wn, 4)
            hc = (
                self.static_h0.unsqueeze(1).expand(-1, n, -1).reshape(wn, d).contiguous()
                if self.static_h0 is not None
                else None
            )

            cum_r = torch.zeros(wn, device=self.device, dtype=self.dtype)
            jev_pen = torch.zeros(wn, device=self.device, dtype=self.dtype)
            best_v = torch.full((wn,), -1e4, device=self.device, dtype=self.dtype)
            acts_flat = acts.reshape(wn, h, a)

            for t in range(h):
                zc, pz, hc, r_t, p_viol, v_step = self._step_fn(
                    zc, pz, hc, acts_flat[:, t, :], haz_flat, pg_flat
                )
                cum_r = cum_r + (0.94**t) * r_t
                if self.jev_judge is not None:
                    jev_pen = jev_pen + self.jev_weight * p_viol
                if self.model.cfg.discrete_jump_gate:
                    best_v = torch.maximum(best_v, cum_r + (0.94 ** (t + 1)) * v_step)

            return self._post_fn(acts, pz, p_target, pg, pol_a0, cum_r, jev_pen, best_v, self.static_hazard)

    def _capture(self) -> None:
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                act_out, mean_out = self._plan_fleet_body()
                self.static_actions.copy_(act_out)
                self.static_next_mean.copy_(mean_out)
        torch.cuda.current_stream(device=self.device).wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=s):
            act_out, mean_out = self._plan_fleet_body()
            self.static_actions.copy_(act_out)
            self.static_next_mean.copy_(mean_out)
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def plan_fleet(
        self,
        z0: torch.Tensor,
        z_goal: torch.Tensor,
        hazard_xyr: Optional[torch.Tensor] = None,
        h0_gru: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Plans `W` worlds in parallel; returns `(W, action_dim)` float32 GPU tensor."""
        self.static_z0.copy_(z0.to(self.dtype))
        self.static_zg.copy_(z_goal.to(self.dtype))
        if hazard_xyr is not None:
            self.static_hazard.copy_(hazard_xyr.to(self.dtype))
        else:
            self.static_hazard.zero_()
        if self.static_h0 is not None and h0_gru is not None:
            self.static_h0.copy_(h0_gru.to(self.dtype))
        self.static_noise.normal_()

        if self.graph is not None:
            self.graph.replay()
            self.static_prev_mean.copy_(self.static_next_mean)
            self.static_has_prev.fill_(1.0)
            return self.static_actions.clone()

        act_out, mean_out = self._plan_fleet_body()
        self.static_prev_mean.copy_(mean_out)
        self.static_has_prev.fill_(1.0)
        return act_out


# ==============================================================================
# 2. BILLION-PARAMETER (1.035B) DiT RECTIFIED-FLOW DIFFUSION BASELINE
# ==============================================================================
@dataclass
class DiT1BDiffusionConfig:
    """1.035B-parameter AdaLN-Zero Diffusion Transformer (24 layers, d=1536, 24 heads).

    Supports both:
      - Rectified-Flow World Model (`sample_next` over 8x8=64 spatial patches)
      - Rectified-Flow Action-Chunk Diffusion Policy (`sample_policy_actions` over H-step chunks)
    """

    action_dim: int = 2
    horizon: int = 6
    patch_size: int = 8
    img_size: int = 64
    hidden_size: int = 1536
    n_layers: int = 24
    n_heads: int = 24
    mlp_ratio: float = 4.0


class DiTAdaLNBlock(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_dim, hidden_size),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        b, n, d = h.shape
        qkv = self.qkv(h).reshape(b, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2).reshape(b, n, d)
        x = x + gate_msa.unsqueeze(1) * self.proj(attn)
        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class DiT1BDiffusionModel(nn.Module):
    """~1.035B-Parameter Action- & Goal-Conditioned Rectified-Flow DiT (World Model + Policy)."""

    def __init__(self, cfg: Optional[DiT1BDiffusionConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or DiT1BDiffusionConfig()
        d = self.cfg.hidden_size
        p = self.cfg.patch_size
        self.num_patches = (self.cfg.img_size // p) ** 2  # 64
        self.patch_dim = 3 * p * p  # 192

        # Patchify (x_tau, x_curr, x_goal) -> 9 channels -> 64 tokens of dim 1536
        self.patch_embed = nn.Conv2d(9, d, kernel_size=p, stride=p)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d) * 0.02)

        # Flow time + continuous action conditioning for World-Model velocity prediction
        self.time_mlp = nn.Sequential(
            nn.Linear(128, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.act_mlp = nn.Sequential(
            nn.Linear(self.cfg.action_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Action-chunk token embedding so the SAME 1.035B DiT backbone also denoises H-step action chunks!
        self.act_chunk_in = nn.Linear(self.cfg.horizon * self.cfg.action_dim, d)
        self.mode_emb = nn.Embedding(2, d)  # 0 = world-model frame flow, 1 = policy action-chunk flow

        self.blocks = nn.ModuleList(
            [DiTAdaLNBlock(d, self.cfg.n_heads, self.cfg.mlp_ratio) for _ in range(self.cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)

        self.frame_out = nn.Linear(d, self.patch_dim)
        self.policy_chunk_out = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, self.cfg.horizon * self.cfg.action_dim),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _time_sinusoidal(self, tau: torch.Tensor) -> torch.Tensor:
        half = 64
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=tau.device).float() / (half - 1))
        args = tau.float().view(-1, 1) * freqs.view(1, -1)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.time_mlp(emb.to(self.time_mlp[0].weight.dtype))

    def _unpatchify(self, tok: torch.Tensor) -> torch.Tensor:
        b = tok.shape[0]
        p = self.cfg.patch_size
        g = self.cfg.img_size // p
        x = tok.view(b, g, g, 3, p, p).permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.view(b, 3, self.cfg.img_size, self.cfg.img_size)

    def forward_backbone(
        self,
        img9: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        dt = self.patch_embed.weight.dtype
        h = self.patch_embed(img9.to(dt)).flatten(2).transpose(1, 2) + self.pos_embed.to(dt)
        c = cond.to(dt)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        return self.final_norm(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward_wm_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        x_curr: torch.Tensor,
        x_goal: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dt = self.patch_embed.weight.dtype
        c = (
            self._time_sinusoidal(tau)
            + self.act_mlp(action.to(dt))
            + self.mode_emb.weight[0].unsqueeze(0)
        )
        h = self.forward_backbone(torch.cat([x_tau, x_curr, x_goal], dim=1), c)
        v_img = self._unpatchify(self.frame_out(h))
        val = self.value_head(h.mean(dim=1)).squeeze(-1)
        return v_img, val

    def forward_policy_velocity(
        self,
        a_tau: torch.Tensor,
        tau: torch.Tensor,
        x_curr: torch.Tensor,
        x_goal: torch.Tensor,
    ) -> torch.Tensor:
        dt = self.patch_embed.weight.dtype
        b = x_curr.shape[0]
        c = (
            self._time_sinusoidal(tau)
            + self.act_chunk_in(a_tau.reshape(b, -1).to(dt))
            + self.mode_emb.weight[1].unsqueeze(0)
        )
        zeros = torch.zeros_like(x_curr)
        h = self.forward_backbone(torch.cat([zeros, x_curr, x_goal], dim=1), c)
        return self.policy_chunk_out(h.mean(dim=1)).view(b, self.cfg.horizon, self.cfg.action_dim)

    def compute_joint_flow_loss(
        self,
        x_curr: torch.Tensor,
        action_chunk: torch.Tensor,
        x_next: torch.Tensor,
        x_goal: torch.Tensor,
        value_target: torch.Tensor,
        is_expert: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Jointly trains 1.035B Rectified-Flow World Model + Rectified-Flow Action-Chunk Policy."""
        b = x_curr.shape[0]
        device = x_curr.device
        tau_wm = torch.rand(b, device=device)
        x0_noise = torch.randn_like(x_next)
        t_view = tau_wm.view(b, 1, 1, 1)
        x_tau = (1.0 - t_view) * x0_noise + t_view * x_next
        v_pred, val_pred = self.forward_wm_velocity(x_tau, tau_wm, x_curr, x_goal, action_chunk[:, 0])
        l_wm = F.mse_loss(v_pred.float(), (x_next - x0_noise).float())
        symlog_v = torch.sign(value_target.float()) * torch.log1p(value_target.float().abs())
        l_val = F.smooth_l1_loss(val_pred.float(), symlog_v)

        em = is_expert if is_expert is not None else torch.ones(b, dtype=torch.bool, device=device)
        if bool(em.any().item()):
            be = int(em.sum().item())
            tau_pol = torch.rand(be, device=device)
            a_true = action_chunk[em]
            a_noise = torch.randn_like(a_true)
            ta_view = tau_pol.view(be, 1, 1)
            a_tau = (1.0 - ta_view) * a_noise + ta_view * a_true
            va_pred = self.forward_policy_velocity(a_tau, tau_pol, x_curr[em], x_goal[em])
            l_pol = F.mse_loss(va_pred.float(), (a_true - a_noise).float())
        else:
            l_pol = l_wm.new_tensor(0.0)

        tot = l_wm + 0.5 * l_pol + 0.25 * l_val
        return tot, {"wm_flow": float(l_wm.item()), "pol_flow": float(l_pol.item()), "val": float(l_val.item())}

    @torch.no_grad()
    def sample_policy_actions(
        self,
        x_curr: torch.Tensor,
        x_goal: torch.Tensor,
        denoise_steps: int = 10,
    ) -> torch.Tensor:
        """10-step Euler ODE action-chunk denoising policy (`(B, H, A)`)."""
        b = x_curr.shape[0]
        a = torch.randn(b, self.cfg.horizon, self.cfg.action_dim, device=x_curr.device, dtype=torch.float32)
        dt = 1.0 / max(1, denoise_steps)
        for s in range(denoise_steps):
            tau = torch.full((b,), s * dt, device=x_curr.device)
            v = self.forward_policy_velocity(a, tau, x_curr, x_goal).float()
            a = a + dt * v
        return a.clamp(-1.0, 1.0)

    @torch.no_grad()
    def sample_next_frame(
        self,
        x_curr: torch.Tensor,
        x_goal: torch.Tensor,
        action: torch.Tensor,
        denoise_steps: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-step Euler ODE pixel world-model rollout (`(B, 3, 64, 64)`, value `(B,)`)."""
        b = x_curr.shape[0]
        x = torch.randn_like(x_curr, dtype=torch.float32)
        dt = 1.0 / max(1, denoise_steps)
        val_last = torch.zeros(b, device=x_curr.device)
        for s in range(denoise_steps):
            tau = torch.full((b,), s * dt, device=x_curr.device)
            v, val_last = self.forward_wm_velocity(x, tau, x_curr, x_goal, action)
            x = x + dt * v.float()
        return x.clamp(0.0, 1.0), val_last.float()

    @torch.no_grad()
    def plan_mpc_batch(
        self,
        x_curr: torch.Tensor,
        x_goal: torch.Tensor,
        horizon: int = 4,
        num_samples: int = 16,
        denoise_steps: int = 8,
        max_micro_batch: int = 64,
    ) -> torch.Tensor:
        """ Batched Shooting MPC over the 1.035B Flow-Diffusion World Model (with micro-batching to avoid OOM)."""
        w = x_curr.shape[0]
        device = x_curr.device
        # Warm-start around 10-step diffusion policy proposal + Gaussian exploration
        base_chunk = self.sample_policy_actions(x_curr, x_goal, denoise_steps=denoise_steps)[:, :horizon, :]
        acts = torch.clamp(
            base_chunk.unsqueeze(1) + 0.35 * torch.randn(w, num_samples, horizon, self.cfg.action_dim, device=device),
            -1.0,
            1.0,
        )
        acts[:, 0, :, :] = base_chunk

        wn = w * num_samples
        xc_flat = x_curr.unsqueeze(1).expand(-1, num_samples, -1, -1, -1).reshape(wn, 3, 64, 64)
        xg_flat = x_goal.unsqueeze(1).expand(-1, num_samples, -1, -1, -1).reshape(wn, 3, 64, 64)
        acts_flat = acts.reshape(wn, horizon, self.cfg.action_dim)
        scores = torch.zeros(wn, device=device)

        for start in range(0, wn, max_micro_batch):
            end = min(wn, start + max_micro_batch)
            xf = xc_flat[start:end]
            xg = xg_flat[start:end]
            af = acts_flat[start:end]
            val_acc = torch.zeros(end - start, device=device)
            for t in range(horizon):
                xf, vt = self.sample_next_frame(xf, xg, af[:, t, :], denoise_steps=denoise_steps)
                val_acc = val_acc + (0.94**t) * vt
            pix_l2 = (xf.float() - xg.float()).pow(2).mean(dim=(1, 2, 3))
            scores[start:end] = val_acc - 1.5 * pix_l2

        best_idx = scores.view(w, num_samples).argmax(dim=1)
        chosen = acts[torch.arange(w, device=device), best_idx, 0, :]
        return chosen


# ==============================================================================
# 3. VECTORIZED 512-ACTOR IMAGINED LATENT RL (JEPA vs DIFFUSION IN RL)
# ==============================================================================
def train_fleet_imagined_rl(
    model: HazardAwareHJEPA,
    z_starts: torch.Tensor,
    z_goals: torch.Tensor,
    num_actors: int = 512,
    horizon: int = 5,
    updates: int = 200,
    trust_anchor_beta: float = 0.35,
    lr: float = 1e-3,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Trains a fast closed-loop policy across `512` parallel imagined JEPA actors in <3 seconds.

    Demonstrates why JEPA is naturally suited for RL & policy optimization:
      - 512 parallel imagined actors x H=5 steps x 200 updates = 512,000 imagined transitions
        run directly in latent space with differentiable value/reward gradients + trust anchoring.
      - Setting `trust_anchor_beta = 0.0` reproduces unanchored world-model reward hacking;
        `trust_anchor_beta = 0.35` keeps policy updates inside the valid dynamics manifold.
    """
    device = next(model.parameters()).device
    actor = copy.deepcopy(model.policy_head).to(device).train()
    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)

    # Freeze world model weights; flow differentiable dynamics gradients into fast actor!
    reqs = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    n_pool = z_starts.shape[0]
    t0 = time.perf_counter()
    imag_returns = []
    anchor_drifts = []

    for _ in range(updates):
        idx = torch.randint(0, n_pool, (num_actors,), device=device)
        zc = z_starts[idx].float()
        zg = z_goals[idx].float()
        pg = model.pool(zg).detach()
        p0 = model.pool(zc)
        p_tgt = model.predict_subgoal(p0, pg).detach() if model.subgoal_head is not None else pg

        total_obj = torch.zeros(num_actors, device=device)
        drift_acc = torch.zeros(num_actors, device=device)

        for t in range(horizon):
            pz = model.pool(zc)
            if model.cfg.discrete_jump_gate and model.subgoal_head is not None:
                p_tgt = model.predict_subgoal(pz, pg).detach()
            feat = torch.cat([pz, p_tgt, p_tgt - pz], dim=-1)
            act = torch.tanh(actor(feat)) if not isinstance(actor[-1], nn.Tanh) else actor(feat)
            with torch.no_grad():
                prior_act = model.predict_policy_pooled(pz, p_tgt)
            r_t = model.predict_reward_pooled(pz, act)
            drift = (act - prior_act).pow(2).mean(dim=-1)
            zc, _ = model.predict_next(zc, act)
            total_obj = total_obj + (0.94**t) * r_t - trust_anchor_beta * drift
            drift_acc = drift_acc + drift

        pz_end = model.pool(zc)
        v_end = model.predict_value_pooled(pz_end, pg)
        sub_dist = (pz_end - p_tgt).pow(2).mean(dim=-1)
        loss = -(total_obj + (0.94**horizon) * v_end - 0.50 * sub_dist).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()

        imag_returns.append(float((total_obj + (0.94**horizon) * v_end).mean().item()))
        anchor_drifts.append(float((drift_acc / horizon).mean().item()))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    for p, rg in zip(model.parameters(), reqs):
        p.requires_grad_(rg)

    total_transitions = num_actors * horizon * updates
    return actor.eval(), {
        "total_imagined_transitions": total_transitions,
        "wall_clock_sec": round(elapsed_s, 3),
        "imagined_steps_per_sec": round(total_transitions / max(1e-6, elapsed_s), 1),
        "final_imagined_return": round(float(imag_returns[-1]), 4),
        "mean_prior_drift_l2": round(float(anchor_drifts[-1]), 4),
        "trust_anchor_beta": trust_anchor_beta,
    }
