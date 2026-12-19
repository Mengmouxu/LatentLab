"""Warmed Batch-Scaling Latency Benchmark across World Model Paradigms (H200 BF16).

Measures strictly warmed-up 1-step forward imagination latency across parallel branching factors
B in {1, 4, 16, 64, 128} — the exact bottleneck of Tree/Beam/MPPI Latent Range Search:
  1. MicroJEPA (13.9M, 64px latent 8x8 -> single-pass AdaLN DiT)
  2. FlowDiff-WM (16.7M, 64px pixel Rectified Flow UNet — 4-step & 8-step Euler)
  3. VQ-AR-WM (15.3M, 64px VQ-Tokenizer + KV-Cached Causal GPT — 64 sequential tokens)
  4. Macro LatentLab V-JEPA 2 Predictor (321M, 384px 24x24 latent tokens — single-pass)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from latentlab.envs.arc_agi import ARC_ACTION_NAMES
from latentlab.models.baselines import ARVisualTokenWorldModel, FlowDiffusionWorldModel
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel


def time_fn(fn, warmup: int = 5, iters: int = 20) -> float:
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / iters, 3)


def main() -> None:
    device = torch.device("cuda:0")
    out_dir = Path("./outputs/paradigm_showdown")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all three trained 64px ARC-AGI world models
    jepa_ckpt = torch.load("./outputs/tiny_benchmarks/micro_jepa_arc.pt", map_location="cpu", weights_only=False)
    jepa = MicroJEPAWorldModel(MicroJEPAConfig(**jepa_ckpt["config"])).to(device).eval()
    jepa.load_state_dict(jepa_ckpt["model"])

    flow = FlowDiffusionWorldModel(num_actions=len(ARC_ACTION_NAMES), base_c=96, cond_dim=256).to(device).eval()
    flow.load_state_dict(torch.load(out_dir / "flow_diff_arc.pt", map_location="cpu", weights_only=True))

    ar = ARVisualTokenWorldModel(num_actions=len(ARC_ACTION_NAMES), codebook_size=512, d_model=384, n_layers=8, n_heads=6).to(device).eval()
    ar.load_state_dict(torch.load(out_dir / "ar_token_arc.pt", map_location="cpu", weights_only=True))

    batches = [1, 4, 16, 64, 128]
    results = {
        "hardware": torch.cuda.get_device_name(0),
        "precision": "bf16",
        "batch_sizes": batches,
        "micro_jepa_13.9m_ms": {},
        "flow_diff_4step_16.7m_ms": {},
        "flow_diff_8step_16.7m_ms": {},
        "ar_token_gpt_15.3m_ms": {},
        "macro_vjepa2_321m_384px_ms": {},
    }

    for b in batches:
        xb = torch.rand(b, 3, 64, 64, device=device)
        ab = torch.randint(0, len(ARC_ACTION_NAMES), (b,), device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zb = jepa.encode(xb)
            tb, _, _ = ar.tok.encode_indices(xb)

        iters_fast = 20
        iters_ar = 2 if b >= 16 else 4
        results["micro_jepa_13.9m_ms"][str(b)] = time_fn(
            lambda _j=jepa, _z=zb, _a=ab: _j.predict_next(_z, _a), warmup=5, iters=iters_fast
        )
        results["flow_diff_4step_16.7m_ms"][str(b)] = time_fn(
            lambda _f=flow, _x=xb, _a=ab: _f.sample_next(_x, _a, num_steps=4), warmup=3, iters=8 if b <= 64 else 4
        )
        results["flow_diff_8step_16.7m_ms"][str(b)] = time_fn(
            lambda _f=flow, _x=xb, _a=ab: _f.sample_next(_x, _a, num_steps=8), warmup=3, iters=8 if b <= 64 else 4
        )
        results["ar_token_gpt_15.3m_ms"][str(b)] = time_fn(
            lambda _ar=ar, _t=tb, _a=ab: _ar.generate_next_tokens(_t, _a), warmup=1, iters=iters_ar
        )
        print(
            f"[B={b:3d}] JEPA={results['micro_jepa_13.9m_ms'][str(b)]:6.2f}ms | "
            f"Flow4={results['flow_diff_4step_16.7m_ms'][str(b)]:7.2f}ms | "
            f"Flow8={results['flow_diff_8step_16.7m_ms'][str(b)]:7.2f}ms | "
            f"AR64={results['ar_token_gpt_15.3m_ms'][str(b)]:8.2f}ms",
            flush=True,
        )

    # Also benchmark Macro 321M LatentLab V-JEPA 2 Predictor (384x384 -> 12x12 = 144 spatial tokens)
    del jepa, flow, ar
    torch.cuda.empty_cache()
    mcfg = LatentLabConfig()
    macro = LatentLabWorldModel(mcfg).to(device).eval()
    s_tok = mcfg.spatial_h * mcfg.spatial_w
    for b in [1, 4, 16, 64, 128]:
        z_m = torch.randn(b, 1, s_tok, mcfg.latent_dim, device=device, dtype=torch.bfloat16)
        d_m = torch.zeros(b, dtype=torch.long, device=device)
        a_c = torch.randn(b, 1, 9, device=device, dtype=torch.bfloat16)
        a_1 = torch.zeros(b, 1, dtype=torch.long, device=device)
        a_2 = torch.zeros(b, 1, dtype=torch.long, device=device)
        ms_m = time_fn(lambda: macro.predict_next(z_m, d_m, a_c, a_1, a_2), warmup=4, iters=10 if b <= 16 else 5)
        results["macro_vjepa2_321m_384px_ms"][str(b)] = ms_m
        print(f"[Macro 321M 384px B={b:3d}] 1-step rollout = {ms_m:.2f} ms ({1000.0 * b / ms_m:.0f} rollouts/s)", flush=True)

    # Derived speedup ratios at B=64 and B=128
    j64 = results["micro_jepa_13.9m_ms"]["64"]
    j128 = results["micro_jepa_13.9m_ms"]["128"]
    results["speedup_at_b64"] = {
        "jepa_vs_flow4_x": round(results["flow_diff_4step_16.7m_ms"]["64"] / j64, 1),
        "jepa_vs_flow8_x": round(results["flow_diff_8step_16.7m_ms"]["64"] / j64, 1),
        "jepa_vs_ar_token_x": round(results["ar_token_gpt_15.3m_ms"]["64"] / j64, 1),
    }
    results["speedup_at_b128"] = {
        "jepa_vs_flow4_x": round(results["flow_diff_4step_16.7m_ms"]["128"] / j128, 1),
        "jepa_vs_flow8_x": round(results["flow_diff_8step_16.7m_ms"]["128"] / j128, 1),
        "jepa_vs_ar_token_x": round(results["ar_token_gpt_15.3m_ms"]["128"] / j128, 1),
    }
    (out_dir / "showdown_batch_scaling.json").write_text(json.dumps(results, indent=2))
    print("\nSaved -> outputs/paradigm_showdown/showdown_batch_scaling.json", flush=True)


if __name__ == "__main__":
    main()
