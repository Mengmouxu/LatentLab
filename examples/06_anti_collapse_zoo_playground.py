"""Single-File Playground: 15-Method Anti-Collapse Zoo & Open-Source Credits (`LatentLab`).

Demonstrates in ~5 seconds how classical constant collapse (`std -> 0` despite Fake `eRank`) and
distractor variance hijacking (`Ctrl-Var% -> low`) behave across 4 families of anti-collapse tricks,
and prints the credited official open-source GitHub repositories for every method:

    python examples/06_anti_collapse_zoo_playground.py
"""

from __future__ import annotations

import argparse

import torch

from latentlab.models.anti_collapse_zoo import (
    ANTI_COLLAPSE_CREDITS_REGISTRY,
    AntiCollapseControlledJEPA,
    AntiCollapseZooConfig,
    diagnose_latent_collapse,
    synthesize_high_entropy_distractor_frames,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(42)
    b, act_dim = 16, 4

    # Synthetic controllable foreground square + exogenous animated banner strip
    x0 = torch.zeros(b, 3, 64, 64, device=device)
    ab = torch.randn(b, 2, act_dim, device=device).clamp(-1.0, 1.0)
    x1 = torch.zeros_like(x0)
    x2 = torch.zeros_like(x0)
    for i in range(b):
        cx = int(20 + 12 * float(ab[i, 0, 0].item()))
        cy = int(24 + 12 * float(ab[i, 0, 1].item()))
        x0[i, 0, 26:34, 26:34] = 0.95
        x1[i, 0, cy : cy + 8, cx : cx + 8] = 0.95
        x2[i, 1, cy : cy + 8, cx : cx + 8] = 0.90
    x0_tr = synthesize_high_entropy_distractor_frames(x0, seed=11)
    x1_tr = synthesize_high_entropy_distractor_frames(x1, seed=22)
    x2_tr = synthesize_high_entropy_distractor_frames(x2, seed=33)
    xb = torch.stack([x0_tr, x1_tr, x2_tr], dim=1)
    rb = -ab[:, :, :2].pow(2).sum(dim=-1)
    vb = rb.clone()

    print("=" * 108)
    print(f"{'Method':22s} | {'MeanStd':>7s} | {'Dead%':>6s} | {'eRank':>6s} | {'CtrlVar%':>8s} | Official Open-Source GitHub Credits")
    print("-" * 108)

    for method, meta in ANTI_COLLAPSE_CREDITS_REGISTRY.items():
        if method == "dino_wm_frozen":
            repos_str = ", ".join(u for _, u in meta["repos"])
            print(f"{method:22s} | {'(frozen ViT-S/14 patch baseline)':>36s} | {repos_str}")
            continue
        torch.manual_seed(42)
        mdl = AntiCollapseControlledJEPA(
            AntiCollapseZooConfig(method=method, action_dim=act_dim, latent_dim=64, n_layers=2, n_heads=4, ha_dim=16)
        ).to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=1e-2)
        for st in range(args.steps):
            opt.zero_grad(set_to_none=True)
            loss, _ = mdl.compute_loss(xb, ab, rb, vb, x2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            mdl.update_ema(progress=st / float(max(1, args.steps)))
        mdl.eval()
        diag = diagnose_latent_collapse(mdl.encode, mdl.pool, mdl.predict_next, x0, x1, x2, ab)
        repos_str = ", ".join(u for _, u in meta["repos"]) if meta["repos"] else "(collapse control baseline)"
        print(
            f"{method:22s} | {diag['mean_std']:7.4f} | {diag['dead_pct']:5.1f}% | "
            f"{diag['erank']:6.1f} | {diag['ctrl_var_pct']:7.1f}% | {repos_str}"
        )
    print("=" * 108)


if __name__ == "__main__":
    main()
