"""Unit tests for LatentLab core components (CPU-safe for GitHub Actions CI)."""

import torch

from latentlab.adapters.actions import Domain, MAX_CONT_DIM
from latentlab.encoders.vjepa2 import overlay_cua_cursor
from latentlab.envs.game2048 import Game2048Env
from latentlab.envs.sokoban import SokobanEnv
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel
from latentlab.planner.mppi import LatentMPPIPlanner
from latentlab.runtime.cua_runtime import DesktopCUARuntime


def _tiny_model() -> LatentLabWorldModel:
    cfg = LatentLabConfig(
        latent_dim=64,
        spatial_h=4,
        spatial_w=4,
        d_model=64,
        n_layers=2,
        n_heads=4,
        context_frames=3,
        rollout_horizon=3,
    )
    return LatentLabWorldModel(cfg).eval()


def test_kv_cache_matches_non_cached_rollout() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    b, t_ctx, h, s, d = 2, 3, 3, 16, 64
    z_ctx = torch.randn(b, t_ctx, s, d)
    dom = torch.tensor([int(Domain.ROBO), int(Domain.CUA)])
    a_cont = torch.randn(b, t_ctx + h - 1, MAX_CONT_DIM)
    a_d1 = torch.randint(0, 6, (b, t_ctx + h - 1))
    a_d2 = torch.randint(0, 16, (b, t_ctx + h - 1))

    with torch.no_grad():
        out_kv = model.rollout(z_ctx, dom, a_cont, a_d1, a_d2, horizon=h, use_kv_cache=True)
        out_raw = model.rollout(z_ctx, dom, a_cont, a_d1, a_d2, horizon=h, use_kv_cache=False)

    assert out_kv.shape == (b, h, s, d)
    assert torch.allclose(out_kv, out_raw, atol=1e-4, rtol=1e-4)


def test_joint_loss_backward_all_domains() -> None:
    model = _tiny_model().train()
    batch = {
        "latents": torch.randn(3, 6, 16, 64),
        "domain_id": torch.tensor([int(Domain.ROBO), int(Domain.GAMING), int(Domain.CUA)]),
        "action_cont": torch.randn(3, 5, MAX_CONT_DIM),
        "action_disc1": torch.tensor([[0, 0, 0, 0, 0], [1, 2, 3, 4, 5], [1, 2, 3, 0, 1]]),
        "action_disc2": torch.randint(0, 128, (3, 5)),
    }
    loss, metrics = model(batch)
    assert torch.isfinite(loss)
    assert all(k in metrics for k in ("loss_1step", "loss_rollout", "loss_idm", "loss_policy"))
    loss.backward()


def test_cua_cursor_overlay_changes_pixels() -> None:
    frames = torch.zeros(1, 2, 3, 64, 64)
    xy = torch.tensor([[[0.5, 0.5], [0.25, 0.75]]])
    out = overlay_cua_cursor(frames, xy, radius_px=6)
    assert out.sum().item() > 0.0


def test_mppi_and_cua_runtime_yield() -> None:
    model = _tiny_model()
    planner = LatentMPPIPlanner(model, num_samples=8, horizon=2, iterations=2)
    z_ctx = torch.randn(1, 3, 16, 64)
    z_goal = torch.randn(1, 1, 16, 64)
    act, cost = planner.plan_continuous(z_ctx, z_goal, Domain.CUA, action_dim=4, action_low=0.0, action_high=1.0)
    assert act.shape == (4,)
    assert cost >= 0.0

    rt = DesktopCUARuntime(model, mode="reactive")
    res = rt.step(z_ctx[:, -1:], z_goal)
    assert res is not None and 0.0 <= res.x_norm <= 1.0
    rt.notify_human_input()
    assert rt.step(z_ctx[:, -1:], z_goal) is None


def test_micro_jepa_and_tiny_envs() -> None:
    env2 = Game2048Env(seed=1)
    img2 = Game2048Env.render_rgb(env2.board, size=64)
    assert img2.shape == (64, 64, 3)

    envs = SokobanEnv(size=7, num_boxes=1, seed=1)
    imgs = SokobanEnv.render_rgb(envs.to_grid(), size=64)
    assert imgs.shape == (64, 64, 3)

    cfg = MicroJEPAConfig(num_actions=4, latent_dim=64, n_layers=1, n_heads=4, goal_conditioned=False)
    m = MicroJEPAWorldModel(cfg)
    x = torch.rand(2, 3, 3, 64, 64)
    a = torch.randint(0, 4, (2, 2))
    r = torch.zeros(2, 2)
    v = torch.zeros(2, 3)
    loss, _ = m.compute_loss(x, a, r, v)
    assert torch.isfinite(loss)
    loss.backward()
    m.update_ema()


def test_v03_ltt_astar_and_expectimax_d4() -> None:
    cfg_g = MicroJEPAConfig(num_actions=4, latent_dim=64, n_layers=1, n_heads=4, goal_conditioned=True)
    mg = MicroJEPAWorldModel(cfg_g).eval()
    z0 = mg.encode(torch.rand(1, 3, 64, 64))
    zg = mg.encode_target(torch.rand(1, 3, 64, 64))
    path, dist, z1, stats = mg.plan_goal_ltt_astar(z0, zg, max_depth=4, beam_width=8)
    assert len(path) >= 1 and dist >= 0.0 and z1.shape == z0.shape
    assert "dedup_pruned_pct" in stats and "early_exited" in stats

    cfg_v = MicroJEPAConfig(num_actions=4, latent_dim=64, n_layers=1, n_heads=4, goal_conditioned=False)
    mv = MicroJEPAWorldModel(cfg_v).eval()
    z0v = mv.encode(torch.rand(1, 3, 64, 64))
    act, q, z1v = mv.plan_value_expectimax(z0v, depth=4)
    assert 0 <= act < 4 and q.shape == (4,) and z1v.shape == z0v.shape


def test_universal_game_sdk_and_minecraft_interface(tmp_path) -> None:
    import json
    from latentlab.adapters import (
        LiveMinecraftOSBridge,
        MinecraftAction,
        MinecraftActionCodec,
        UniversalJEPAGameAgent,
        parse_vpt_jsonl,
    )
    from latentlab.envs import BreakoutWorldEnv, MiniCraft3DEnv, SnakeWorldEnv

    # 1. Minecraft Action <-> MineRL dict <-> VPT .jsonl <-> LatentLab GAMING codec round-trip
    act = MinecraftAction(forward=1, sprint=1, attack=1, dyaw=15.0, dpitch=-6.0, hotbar=2)
    md = act.to_minerl_dict()
    act_back = MinecraftAction.from_minerl_dict(md)
    assert act_back.forward == 1 and act_back.attack == 1 and act_back.hotbar == 2 and abs(act_back.dyaw - 15.0) < 1e-4

    cont, macro = MinecraftActionCodec.encode_to_latentlab(act)
    assert cont.shape == (9,) and 0 <= macro < 18
    dec = MinecraftActionCodec.decode_from_latentlab(cont, macro)
    assert dec.forward == 1 and dec.sprint == 1 and dec.attack == 1

    # Verify VPT .jsonl parser + UnifiedActionAdapter forward compatibility
    jp = tmp_path / "vpt_sample.jsonl"
    jp.write_text(json.dumps({"keyboard": {"keys": ["key.keyboard.w", "key.keyboard.1"]}, "mouse": {"dx": 60, "dy": -20, "buttons": [0]}}) + "\n")
    c_arr, d_arr = parse_vpt_jsonl(jp)
    assert c_arr.shape == (1, 9) and d_arr.shape == (1,)

    # Verify LiveMinecraftOSBridge human-yield safety
    live = LiveMinecraftOSBridge()
    assert live.dispatch(act) is True
    live.notify_human_input()
    assert live.dispatch(act) is False

    # 2. All 3 new closed-loop pixel games + UniversalJEPAGameAgent
    for env in (MiniCraft3DEnv(seed=3), SnakeWorldEnv(seed=3), BreakoutWorldEnv(seed=3)):
        obs = env.reset(seed=3)
        assert obs.shape == (64, 64, 3)
        cfg = MicroJEPAConfig(num_actions=env.num_actions, latent_dim=64, n_layers=1, n_heads=4, goal_conditioned=False)
        agent = UniversalJEPAGameAgent(MicroJEPAWorldModel(cfg), action_names=env.action_names, planner="expectimax", depth=2)
        ep = agent.run_episode(env, max_steps=4, seed=3)
        assert ep["steps"] >= 1 and ep["avg_ms"] >= 0.0


def test_v05_real_scenario_probes_and_continuous_jepa() -> None:
    from latentlab.envs import DrivingOccluderEnv, PushTContactEnv, StatefulGUICUAEnv, TwoRoomWallEnv
    from latentlab.models.continuous_jepa import ContinuousActionJEPA, ContinuousJEPAConfig

    # 1. All 4 real-scenario probes step, render goal RGB, and expose ground-truth state probes
    for env in (
        PushTContactEnv(n_distractors=3, seed=7),
        StatefulGUICUAEnv(ad_distractor=True, seed=7),
        DrivingOccluderEnv(enable_occluder=True, seed=7),
        TwoRoomWallEnv(seed=7),
    ):
        obs0 = env.reset(seed=7)
        goal = env.render_goal_rgb(64)
        assert obs0.shape == (64, 64, 3) and goal.shape == (64, 64, 3)
        act = env.heuristic_expert_action()
        res = env.step(act)
        assert res.obs_rgb.shape == (64, 64, 3) and env.state_vector().ndim == 1

    # Verify IntPhys-2 VoE matched physical vs impossible occlusion generator
    drv = DrivingOccluderEnv(seed=11)
    phys_f, imp_f, acts = drv.generate_voe_pair(seed=11)
    assert phys_f.shape == (8, 64, 64, 3) and imp_f.shape == (8, 64, 64, 3) and acts.shape == (7, 2)
    assert (phys_f[:7] == imp_f[:7]).all() and not (phys_f[7] == imp_f[7]).all()

    # 2. ContinuousActionJEPA multi-domain loss, semi-supervised IDM pseudo-actions, CALI & CEM modes
    cfg = ContinuousJEPAConfig(action_dim=3, latent_dim=64, ctrl_dim=16, n_layers=1, n_heads=4, num_domains=3, temporal_gru=True)
    model = ContinuousActionJEPA(cfg)
    xb = torch.rand(8, 3, 3, 64, 64)
    ab = torch.rand(8, 2, 3) * 2.0 - 1.0
    rb = torch.randn(8, 2)
    vb = torch.randn(8, 3)
    xg = torch.rand(8, 3, 64, 64)
    has_act = torch.tensor([True, True, True, True, False, False, False, False])
    dom_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])
    loss, met = model.compute_loss(
        xb, ab, rb, vb, xg,
        has_action=has_act, domain_ids=dom_ids, use_domain_sigreg=True, cali_weight=0.5,
    )
    loss.backward()
    assert torch.isfinite(loss) and "cali" in met

    z_seq = model.encode_sequence(xb[:2], prev_actions=ab[:2], domain_ids=dom_ids[:2])
    assert z_seq.shape == (2, 64, 64)
    z_g = model.encode_target(xg[:1], domain_ids=dom_ids[:1])
    for mode in ("pure_l2", "cali_subspace", "value_l2", "policy_anchored"):
        a0 = model.plan_cem(z_seq[:1], z_g, horizon=3, num_samples=16, num_elites=4, num_iters=2, mode=mode, domain_id=0)
        assert a0.shape == (3,) and bool((a0.abs() <= 1.001).all())



def test_v06_classical_control_and_rl_baselines() -> None:
    import numpy as np

    from latentlab.envs import BreakoutWorldEnv, DrivingOccluderEnv, PushTContactEnv, StatefulGUICUAEnv, TwoRoomWallEnv
    from latentlab.models.classical_and_rl import (
        BreakoutClassicalPD,
        ContinuousPPOAgent,
        ContinuousSACAgent,
        DrivingKalmanMPCController,
        DuelingDoubleDQN,
        GUIClassicalController,
        OfflinePixelIQL,
        OfflinePixelTD3BC,
        PushTClassicalController,
        TwoRoomClassicalController,
        drq_random_shift,
    )

    # 1. Verify Classical Control perception-to-action pipelines on raw 64x64 RGB
    pt = PushTContactEnv(n_distractors=3, camouflage_distractor=True, seed=5)
    pose = PushTClassicalController.extract_pose_cv(pt.render_rgb(64))
    assert len(pose) == 8
    a_pd = PushTClassicalController.hybrid_pd_from_state(*pose)
    a_mppi = PushTClassicalController.mppi_from_state(*pose, rng=np.random.default_rng(0), horizon=4, num_samples=16)
    assert a_pd.shape == (2,) and a_mppi.shape == (2,)

    tr = TwoRoomWallEnv(runtime_hazard=True, seed=5)
    a_tr = TwoRoomClassicalController.vision_grid_astar_pd(tr.render_rgb(64))
    assert a_tr.shape == (2,) and tr.render_hazard_probe_rgb(64).shape == (64, 64, 3)

    drv = DrivingOccluderEnv(roadside_clutter=True, seed=5)
    kf_ctrl = DrivingKalmanMPCController(use_kalman_memory=True)
    assert kf_ctrl.step_from_rgb(drv.render_rgb(64)).shape == (2,)

    gui = StatefulGUICUAEnv(ad_distractor=True, seed=5)
    assert GUIClassicalController.color_template_fsm_pd(gui.render_rgb(64)).shape == (3,)
    assert BreakoutClassicalPD.vision_cv_pd(BreakoutWorldEnv(seed=5).render_rgb(64)) in (0, 1, 2)

    # 2. Verify RL architectures & DrQ augmentation forward passes
    x = drq_random_shift(torch.rand(4, 3, 64, 64))
    assert x.shape == (4, 3, 64, 64)
    ppo = ContinuousPPOAgent(action_dim=2, obs_mode="pixel", temporal_gru=True)
    act, logp, ent, val, h1 = ppo.get_action_and_value(x)
    assert act.shape == (4, 2) and logp.shape == (4,) and ent.shape == (4,) and val.shape == (4,) and h1 is not None

    sac = ContinuousSACAgent(action_dim=2, obs_mode="pixel")
    assert sac.act(x).shape == (4, 2)

    x6 = torch.rand(4, 6, 64, 64)
    assert OfflinePixelIQL(action_dim=2).act(x6).shape == (4, 2)
    assert OfflinePixelTD3BC(action_dim=2).act(x6).shape == (4, 2)
    assert DuelingDoubleDQN(num_actions=4)(x).shape == (4, 4)



def test_v07_new_downstream_envs_open_jev_and_hjepa() -> None:
    from latentlab.envs import ArticulatedLatchEnv, GranularSweepEnv, ScrollModalGUIEnv
    from latentlab.models.jepa_ecosystem import (
        CollapseGuard,
        HazardAwareHJEPA,
        HazardAwareHJEPAConfig,
        MinimalOpenJEPA,
        OpenJevConstraintJudge,
    )

    # 1. All 3 new v0.7 downstream probes step, render goal RGB, and expose state vectors
    for env in (GranularSweepEnv(n_debris=3, seed=4), ArticulatedLatchEnv(seed=4), ScrollModalGUIEnv(seed=4)):
        obs = env.reset(seed=4)
        goal = env.render_goal_rgb(64)
        assert obs.shape == (64, 64, 3) and goal.shape == (64, 64, 3)
        res = env.step(env.heuristic_expert_action())
        assert res.obs_rgb.shape == (64, 64, 3) and env.state_vector().ndim == 1

    # 2. CollapseGuard catches Fake-eRank collapse (high rank isotropic noise at 1e-4 std)
    guard = CollapseGuard()
    fake_z = torch.randn(32, 64, 128) * 1e-4
    rep = guard.inspect(fake_z)
    assert rep.healthy is False and rep.fake_erank_trap is True and rep.recommended_sigreg_mult > 1.0

    # 3. MinimalOpenJEPA (LeWM & EB-JEPA), OpenJevConstraintJudge, and HazardAwareHJEPA
    xb = torch.rand(6, 3, 3, 64, 64)
    ab = torch.rand(6, 2, 2) * 2.0 - 1.0
    for mode in ("lewm", "eb_jepa"):
        m_open = MinimalOpenJEPA(action_dim=2, latent_dim=64, n_layers=1, n_heads=4, mode=mode)
        l_o, _ = m_open.compute_loss(xb, ab)
        l_o.backward()
        assert torch.isfinite(l_o)

    hj = HazardAwareHJEPA(HazardAwareHJEPAConfig(action_dim=2, latent_dim=64, ha_dim=16, n_layers=1, n_heads=4, temporal_gru=True))
    rb = torch.randn(6, 2)
    vb = torch.randn(6, 3)
    xg = torch.rand(6, 3, 64, 64)
    l_h, _ = hj.compute_loss(xb, ab, rb, vb, xg, x_subgoal=xb[:, 2])
    l_h.backward()
    assert torch.isfinite(l_h)

    judge = OpenJevConstraintJudge(latent_dim=64, desc_dim=5)
    z_seq, h_seq = hj.encode_sequence_with_hidden(xb[:2], prev_actions=ab[:2])
    judge.fit_probe(hj.pool(z_seq.detach()), torch.rand(2, 5), steps=4)
    # Regression test: fit_probe handles mismatched (zp_n != states_n) without OOB indexing
    judge.fit_probe(torch.randn(19, 64), torch.rand(11, 5), steps=4)
    p_mod = judge.violation_probability(torch.randn(4, 64), torch.randn(4, 4), {"type": "dismiss_modal_no_trap"})
    assert p_mod.shape == (4,)

    # Regression test: CollapseGuard catches Fake-eRank trap (isotropic tiny-variance noise)
    from latentlab.models.jepa_ecosystem import CollapseGuard

    fake_z = torch.randn(64, 64, 64) * 0.0005
    rep_fake = CollapseGuard().inspect(fake_z)
    assert (not rep_fake.healthy) and rep_fake.fake_erank_trap

    zg = hj.encode_target(xg[:1])
    a0 = hj.plan_cem(
        z_seq[:1], zg, h0_gru=h_seq[:1], horizon=3, num_samples=16, num_elites=4, num_iters=2,
        jev_judge=judge, jev_rule={"type": "avoid_circle", "hx": 0.5, "hy": 0.4, "hr": 0.08},
    )
    assert a0.shape == (2,) and bool((a0.abs() <= 1.001).all())


def test_latent_journey_package_alias() -> None:
    import latent_journey

    assert latent_journey.__project_name__ == "Latent Journey"
    assert latent_journey.__version__ == "1.7.0"
    assert hasattr(latent_journey, "HazardAwareHJEPA")
    assert hasattr(latent_journey, "OpenJevConstraintJudge")
    assert hasattr(latent_journey, "CollapseGuard")
    assert len(latent_journey.list_baselines()) == 27
    assert len(latent_journey.list_baselines("why_jepa")) >= 11
    assert len(latent_journey.list_baselines("what_jepa")) >= 7
    assert len(latent_journey.list_probes()) == 14
    p = latent_journey.build_probe("granular_sweep", seed=1)
    assert p.render_rgb(64).shape == (64, 64, 3)  # type: ignore[attr-defined]
    b = latent_journey.build_baseline("lewm_minimal", action_dim=2)
    assert hasattr(b, "plan_cem_l2")
    kf = latent_journey.build_baseline("classical_driving_kf_mpc")
    assert not isinstance(kf, type) and hasattr(kf, "step_from_rgb")

    # Fresh-clone fallback check: ARCWorldEnv works even without ./data_cache/arc_agi
    from latentlab.envs.arc_agi import ARCWorldEnv

    arc_fallback = ARCWorldEnv(arc_root="./nonexistent_arc_cache_dir", split="evaluation", seed=7)
    assert arc_fallback.using_fallback_grids and arc_fallback.curr.shape == (10, 10)


def test_v09_foundational_laws_placebo_mahalanobis_cf_and_slots() -> None:
    import math
    from latentlab.envs import GranularSweepEnv
    from latentlab.models.foundational_laws import (
        CounterfactualResidualPlanner,
        ObjectSlotJEPA,
        ObjectSlotJEPAConfig,
        SelfSupervisedCausalMetric,
        compute_do_interventional_loss,
        plan_cem_placebo_and_trust,
    )
    from latentlab.models.jepa_ecosystem import HazardAwareHJEPA, HazardAwareHJEPAConfig

    # 1. Law I: Placebo vs Causal CEM + inf Pure BC
    hj = HazardAwareHJEPA(HazardAwareHJEPAConfig(action_dim=2, latent_dim=64, n_layers=1, n_heads=4, ha_dim=16)).eval()
    z0 = torch.randn(1, 64, 64)
    zg = torch.randn(1, 64, 64)
    for mode in ("causal", "placebo_identity", "placebo_action_deaf", "placebo_shuffled_action"):
        act = plan_cem_placebo_and_trust(hj, z0, zg, prior_lambda=0.25, predictor_mode=mode, horizon=3, num_samples=12, num_elites=4, num_iters=2)
        assert act.shape == (2,) and bool((act.abs() <= 1.001).all())
    act_bc = plan_cem_placebo_and_trust(hj, z0, zg, prior_lambda=math.inf)
    assert act_bc.shape == (2,)

    # 2. Law II: Zero-reward Self-Supervised Causal Mahalanobis Metric
    met = SelfSupervisedCausalMetric(latent_dim=32, rank=8, action_dim=2)
    f0, f1, fk = torch.randn(48, 32), torch.randn(48, 32), torch.randn(48, 32)
    a0 = torch.randn(48, 2).clamp(-1, 1)
    info_m = met.fit_self_supervised(f0, f1, fk, a0, steps=10)
    assert "idm_mse" in info_m
    assert met.project(f0[:4], "causal").shape == (4, 8)
    assert met.project(f0[:4], "placebo_random_proj").shape == (4, 8)

    # 3. Law III: Do-Interventional Loss & Counterfactual Residual Abduction
    idm_fn = lambda za, zb: hj.ha_idm(  # noqa: E731
        torch.cat([hj.ha_proj(hj.pool(za)), hj.ha_proj(hj.pool(zb)), hj.ha_proj(hj.pool(zb)) - hj.ha_proj(hj.pool(za))], dim=-1)
    )
    l_do = compute_do_interventional_loss(hj.predict_next, idm_fn, torch.randn(4, 64, 64), torch.randn(4, 2).clamp(-1, 1))
    assert torch.isfinite(l_do)
    cfp = CounterfactualResidualPlanner()
    _ = cfp.observe_and_plan(hj, z0, zg, mode="cf_abduction", horizon=3, num_samples=10, num_elites=4, num_iters=1)
    a_cf2 = cfp.observe_and_plan(hj, z0 + 0.1, zg, mode="cf_abduction", horizon=3, num_samples=10, num_elites=4, num_iters=1)
    assert a_cf2.shape == (2,) and cfp.residual_ema is not None

    # 4. Law IV: ObjectSlotJEPA & Compositional Particle-Count GranularSweepEnv
    env_ood = GranularSweepEnv(n_particles=11, n_debris=3, seed=5)
    assert env_ood.p_pos.shape == (11, 2) and env_ood.render_rgb(64).shape == (64, 64, 3)
    slot_m = ObjectSlotJEPA(ObjectSlotJEPAConfig(action_dim=2, n_slots=6, slot_dim=32, slot_iters=2, n_pred_layers=1, n_heads=4))
    xb = torch.rand(3, 3, 3, 64, 64)
    ab = torch.randn(3, 2, 2).clamp(-1, 1)
    rb = torch.randn(3, 2)
    vb = torch.randn(3, 3)
    xg_i = torch.rand(3, 3, 64, 64)
    loss_s, m_s = slot_m.compute_loss(xb, ab, rb, vb, xg_i)
    assert torch.isfinite(loss_s) and "slot_temporal_consistency" in m_s
    loss_s.backward()
    slot_m.eval()
    s_cur, _ = slot_m.encode_slots(xg_i[:1], use_target=True)
    a_sl = slot_m.plan_cem(s_cur, s_cur, horizon=3, num_samples=10, num_elites=4, num_iters=1)
    assert a_sl.shape == (2,)


def test_v10_dual_stream_jepa_and_cudagraph_planner() -> None:
    from latentlab.models.foundational_laws import DualStreamJEPAConfig, DualStreamSpatialKeypointJEPA
    from latentlab.models.jepa_ecosystem import CUDAGraphSpatialCEMPlanner, HazardAwareHJEPA, HazardAwareHJEPAConfig, OpenJevConstraintJudge

    ds = DualStreamSpatialKeypointJEPA(
        DualStreamJEPAConfig(action_dim=2, latent_dim=64, n_keypoints=6, ha_dim=16, n_layers=1, n_heads=4, temporal_gru=True)
    )
    xb = torch.rand(3, 3, 3, 64, 64)
    hist_x = torch.rand(3, 4, 3, 64, 64)
    hist_a = torch.randn(3, 3, 2).clamp(-1, 1)
    ab = torch.randn(3, 2, 2).clamp(-1, 1)
    rb = torch.randn(3, 2)
    vb = torch.randn(3, 3)
    xg = torch.rand(3, 3, 64, 64)
    loss_d, met_d = ds.compute_loss(xb, ab, rb, vb, xg, x_subgoal=xb[:, 2], prev_x_hist=hist_x, prev_a_hist=hist_a)
    assert torch.isfinite(loss_d) and "jepa" in met_d
    loss_d.backward()
    ds.update_ema()
    ds.eval()
    zc, hc = ds.encode_sequence_with_hidden(hist_x[:1], hist_a[:1], use_target=True)
    zg = ds.encode_target(xg[:1])
    assert zc.shape == (1, 65, 64) and hc is not None
    a_ds = ds.plan_cem(zc, zg, h0_gru=hc, horizon=3, num_samples=10, num_elites=4, num_iters=2)
    assert a_ds.shape == (2,) and bool((a_ds.abs() <= 1.001).all())

    hj = HazardAwareHJEPA(HazardAwareHJEPAConfig(action_dim=2, latent_dim=64, ha_dim=16, n_layers=1, n_heads=4, temporal_gru=True)).eval()
    judge = OpenJevConstraintJudge(latent_dim=64, desc_dim=5).eval()
    cg_planner = CUDAGraphSpatialCEMPlanner(
        hj, horizon=3, num_samples=12, num_elites=4, num_iters=2, jev_judge=judge, jev_rule={"type": "avoid_circle", "hx": 0.5, "hy": 0.4, "hr": 0.08}
    )
    a_cg = cg_planner.plan(torch.randn(1, 64, 64), torch.randn(1, 64, 64), h0_gru=torch.randn(1, 64))
    assert a_cg.shape == (2,) and bool((a_cg.abs() <= 1.001).all())

    # Discrete UI Jump-Gated H-JEPA forward/backward + 4-step CEM check
    hj_jump = HazardAwareHJEPA(
        HazardAwareHJEPAConfig(action_dim=4, latent_dim=64, ha_dim=16, n_layers=1, n_heads=4, discrete_jump_gate=True)
    )
    ab4 = torch.randn(3, 2, 4).clamp(-1, 1)
    loss_j, _ = hj_jump.compute_loss(xb, ab4, rb, vb, xg, x_subgoal=xb[:, 2])
    assert torch.isfinite(loss_j)
    loss_j.backward()
    hj_jump.eval()
    judge4 = OpenJevConstraintJudge(latent_dim=64, desc_dim=7).eval()
    a_jmp = hj_jump.plan_cem(
        torch.randn(1, 64, 64), torch.randn(1, 64, 64), horizon=4, num_samples=12, num_elites=4, num_iters=2,
        jev_judge=judge4, jev_rule={"type": "dismiss_modal_no_trap"},
    )
    assert a_jmp.shape == (4,) and bool((a_jmp.abs() <= 1.001).all())


def test_v12_nanolatent_fleet_and_dit_diffusion() -> None:
    import nanolatent

    assert nanolatent.__project_name__ == "NanoLatent"
    hj = nanolatent.HazardAwareHJEPA(
        nanolatent.HazardAwareHJEPAConfig(action_dim=2, latent_dim=32, ha_dim=8, n_layers=1, n_heads=4)
    ).eval()
    judge = nanolatent.OpenJevConstraintJudge(latent_dim=32, desc_dim=6).eval()

    for rtype in ("avoid_circle_detour", "unlatch_before_pull", "yield_blind_spot"):
        fleet = nanolatent.BatchedFleetJEPAPlanner(
            hj, num_worlds=6, horizon=3, num_samples=8, num_elites=3,
            jev_judge=judge, jev_rule_type=rtype, compile_kernels=False, capture_cudagraph=False,
        )
        z0 = torch.randn(6, 64, 32)
        zg = torch.randn(6, 64, 32)
        haz = torch.tensor([[0.5, 0.4, 0.08, 1.0]] * 6)
        acts = fleet.plan_fleet(z0, zg, haz)
        assert acts.shape == (6, 2) and bool((acts.abs() <= 1.001).all())
        fleet.reset_worlds(torch.tensor([True, False, False, True, False, False]))

    actor, stats = nanolatent.train_fleet_imagined_rl(
        hj, torch.randn(16, 64, 32), torch.randn(16, 64, 32), num_actors=8, horizon=3, updates=3
    )
    assert stats["total_imagined_transitions"] == 72 and actor is not None

    tiny_dit = nanolatent.DiT1BDiffusionModel(
        nanolatent.DiT1BDiffusionConfig(action_dim=2, horizon=3, hidden_size=64, n_layers=2, n_heads=4)
    )
    xc = torch.rand(2, 3, 64, 64)
    xg = torch.rand(2, 3, 64, 64)
    ach = torch.randn(2, 3, 2).clamp(-1, 1)
    loss_d, _ = tiny_dit.compute_joint_flow_loss(xc, ach, xc, xg, torch.randn(2))
    assert torch.isfinite(loss_d)
    loss_d.backward()
    tiny_dit.eval()
    assert tiny_dit.sample_policy_actions(xc, xg, denoise_steps=2).shape == (2, 3, 2)
    xn, vn = tiny_dit.sample_next_frame(xc, xg, ach[:, 0], denoise_steps=2)
    assert xn.shape == (2, 3, 64, 64) and vn.shape == (2,)


def test_v13_latentbench_scoreboard_and_registry() -> None:
    import latentbench
    from latentlab.envs import (
        ARCCompositionalHardEnv,
        ChromiumDeploySimpleEnv,
        ChromiumIncidentHardEnv,
        DungeonKeyLavaHard3DEnv,
        VoxelArenaSimple3DEnv,
    )

    assert latentbench.__project_name__ == "LatentBench"
    assert latentbench.__version__ == "1.7.0"
    assert latentbench.TIER_NAMES == ("tier1_toy", "tier2_sim_simple", "tier3_sim_hard")
    assert latentbench.TIER_ROLES["tier1_toy"]["role"] == "training_probe"
    assert latentbench.TIER_ROLES["tier2_sim_simple"]["role"] == "standard_test"
    assert latentbench.TIER_ROLES["tier3_sim_hard"]["role"] == "community_frontier"
    probe_out = latentbench.run_toy_training_probe(lambda x: x.mean(dim=(2, 3)), batch_size=8, image_size=64)
    assert probe_out["tier_role"] == "tier1_toy:training_probe"
    assert "ctrl_var_pct" in probe_out and "fake_erank_collapse" in probe_out
    assert len(latentbench.COMMUNITY_HARD_CALL_TASKS) == 12
    for t_name in latentbench.TIER_NAMES:
        assert set(latentbench.TIER_TASK_CATALOG[t_name].keys()) == {"cua", "robo", "gaming", "grounding"}

    board = latentbench.load_official_leaderboard()
    assert len(board) >= 4
    pass_lines = [e for e in board if e.category == "pass_line"]
    assert len(pass_lines) == 4
    for e in board:
        s = e.to_summary_dict()
        assert 0.0 <= float(s["overall"]) <= 100.0
        assert set(latentbench.PILLAR_NAMES) == {"cua", "robo", "gaming", "grounding"}

    latentbench.register_benchmark_task("unit_test_task", "cua", lambda seed=0: seed)
    latentbench.register_jepa_solver("unit_test_solver", lambda: None)
    assert "cua/unit_test_task" in latentbench.CUSTOM_TASK_REGISTRY
    assert latentbench.CUSTOM_TASK_TIERS["cua/unit_test_task"] == "tier3_sim_hard"
    assert "unit_test_solver" in latentbench.CUSTOM_SOLVER_REGISTRY

    # Smoke-test Tier-2 Sim-Simple & Tier-3 Sim-Hard environments
    c_sim = ChromiumDeploySimpleEnv(obs_size=64, seed=7)
    ob_cs = c_sim.reset(seed=7)
    assert ob_cs.shape == (64, 64, 3)
    rs_cs = c_sim.step(c_sim.heuristic_expert_action())
    assert rs_cs.obs_rgb.shape == (64, 64, 3)
    c_sim.close()

    c_hard = ChromiumIncidentHardEnv(obs_size=64, ood_theme_shift=True, seed=9)
    c_hard.reset(seed=9)
    for _ in range(15):
        rs_ch = c_hard.step(c_hard.heuristic_expert_action())
        if rs_ch.done:
            break
    assert rs_ch.info["success"] is True and rs_ch.info["trapped"] is False
    c_hard.close()

    v_sim = VoxelArenaSimple3DEnv(obs_size=64, seed=11)
    assert v_sim.reset(seed=11).shape == (64, 64, 3)
    d_hard = DungeonKeyLavaHard3DEnv(obs_size=64, seed=13)
    assert d_hard.reset(seed=13).shape == (64, 64, 3)
    rs_dh = d_hard.step(d_hard.heuristic_expert_action())
    assert rs_dh.obs_rgb.shape == (64, 64, 3)

    arc_h = ARCCompositionalHardEnv(depth=5, ood_palette=True, seed=17)
    pairs, t_in, t_goal = arc_h.reset(task_offset=0, seed=17)
    assert len(pairs) == 3 and t_in.shape == (10, 10) and t_goal.shape == (10, 10)
