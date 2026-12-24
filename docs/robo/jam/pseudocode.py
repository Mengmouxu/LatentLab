"""JAM-Small integration pseudocode for LatentBench-Robo v2.

Pinned JAM ac0b960 and LatentLab a0e4c32. Read README.md first.
The host owns simulator setup, task scheduling, logging, storage and scoring.
Requires the new adapter in JAM validation, Source and factory. Copy the head
classes into jam/action_heads.py when wiring the factory to avoid import cycles.
"""

import json
from pathlib import Path

import numpy as np
import torch
from jam.action_heads import LiberoActionHead
from jam.config import load_config
from jam.data.core import (
    UnifiedSequenceDataset,
    _build_sample,
    _sample_frame_indices,
    collate_seq,
)
from jam.data.preprocessing import _pack_uint8_images
from jam.data.sampling import UniformAnchorBatchSampler
from jam.data.source import sources_from_config
from jam.factory import build_model
from jam.inference import InferenceSettings, predict_native_actions
from jam.training.losses import compute_losses, prepare_images
from jam.training.optim import set_encoder_mode
from torch.utils.data import DataLoader

WIPE = "panda_wipe_hazard"
SE3 = "panda_se3_perturb"
DUAL = "panda_bimanual_lift"
LANG = "panda_bifurcate_antonym"


# Use task_key only for dataset routing, shape and prompt lookup.
def geometry(task, width):
    expected = 8 if task == DUAL else 7 if task == SE3 else 4
    if width != expected:
        raise ValueError(f"Unexpected native command width {width} for {task}")
    return expected, 7 if task == SE3 else 4


def recipe(task, width, seed):
    d, arm = geometry(task, width)
    return load_config(
        "latentlab",
        overrides=[
            f"seed={seed}",
            f"model.action_dim={d}",
            f"model.action_entity_dim={arm}",
            f"loss.gripper_weight={0.0 if task == WIPE else 0.1}",
            f"output_dir=outputs/latentlab/{task}/{seed}",
        ],
    )


def prompt(task, sid, *, unseen=False):
    from latentlab.envs.robo_jepa_suite import (
        BIFURCATE_PROMPTS_TRAIN,
        BIFURCATE_PROMPTS_UNSEEN,
        TASK_DEFAULT_LANGUAGE,
    )

    if task == LANG:
        assert 0 <= sid < 4
        table = BIFURCATE_PROMPTS_UNSEEN if unseen else BIFURCATE_PROMPTS_TRAIN
        return table[sid]
    assert sid == 0
    return TASK_DEFAULT_LANGUAGE[task]


# Factory dispatch for cfg.data.adapter == "latentlab" only.
# Dimensions must exist before the base initializer constructs projections.
class SingleXYZ(LiberoActionHead):
    action_dim, action_entity_dim = 4, 4


class DualXYZ(LiberoActionHead):
    action_dim, action_entity_dim = 8, 4

    def _decode(self, tokens, cond, memory, memory_mask, action_mask):
        assert self.attention_mode == "bidirectional"
        # _prepare already added entity positions. Order is time, then arm.
        if action_mask is not None:
            action_mask = action_mask.repeat_interleave(2, dim=1)
        y = super()._decode(tokens, cond, memory, memory_mask, action_mask)
        return y.reshape(y.size(0), self.action_chunk_size, 2, 4).flatten(-2)


OSC_HEAD = {(4, 4): SingleXYZ, (7, 7): LiberoActionHead, (8, 4): DualXYZ}


# All commands including the two grippers are signed controller units.
def native_commands(a, task):
    a = np.asarray(a, dtype=np.float32)
    assert a.ndim == 2 and np.isfinite(a).all()
    geometry(task, a.shape[-1])
    x = np.clip(a, -1.0, 1.0)
    if task == WIPE:
        x[:, 3] = 0.0
    return np.ascontiguousarray(x)


class RoboClips:
    """Receive the v19 client's in-memory arrays for exactly one task."""

    def __init__(self, ds, task):
        self.ds, self.task = ds, task
        self.episode_lengths = [int(x) for x in ds["ep_ln"]]
        self.starts = [int(x) for x in ds["ep_st"]]
        assert self.starts == np.cumsum([0] + self.episode_lengths[:-1]).tolist()
        assert min(self.episode_lengths) >= 6
        n = sum(self.episode_lengths)
        assert all(len(ds[k]) == n for k in ("av", "wr", "act", "sub"))
        assert all(
            ds[k].shape == (n, 128, 128, 3) and ds[k].dtype == np.uint8
            for k in ("av", "wr")
        )
        assert np.max(np.abs(ds["act"])) <= 1.000001
        self.act = native_commands(ds["act"], task)

    def get_sample(self, source, episode_id, start_idx):
        i, length = self.starts[episode_id], self.episode_lengths[episode_id]
        assert source.action_dim == self.act.shape[1]
        ids = _sample_frame_indices(source, length, start_idx)
        rows = i + np.asarray(ids)
        views = [_pack_uint8_images(self.ds[k][rows], 224) for k in ("av", "wr")]
        sid = int(self.ds["sub"][i])
        assert np.all(self.ds["sub"][i : i + length] == sid)
        meta = {
            "task": self.task,
            "text": prompt(self.task, sid),
            "episode_index": episode_id,
        }
        times = torch.arange(source.sequence_length, dtype=torch.float32) * (
            source.sample_stride / source.native_fps
        )
        # Rates are indexed by LOCAL episode offsets, even when start_idx > 0.
        # The post-action observation for row L-1 was never stored by v19.
        return _build_sample(
            source,
            meta,
            start_idx,
            views,
            times,
            self.act[i : i + length - 1],
            complete_action_anchors=False,
        )


def clip_loader(ds, task, cfg, *, rank, world_size):
    """One task per learner. Keep all 64 clips in the same optimizer update."""
    assert rank == 0 and world_size == cfg.train.devices == 1
    assert cfg.train.batch_size * world_size == 64
    assert not cfg.distribution_regularizer.ddp_gather
    sources = sources_from_config(cfg.data, action_horizon=4)
    b, steps = cfg.train.batch_size, cfg.train.steps_per_epoch
    clips = UnifiedSequenceDataset(
        adapters={"latentlab": RoboClips(ds, task)},
        sources=sources,
        nominal_length=world_size * b * steps,
    )
    clips.uniform_anchor_sampling = True  # makes both sampling weights available
    sampler = UniformAnchorBatchSampler(
        clips,
        batch_size=b,
        steps_per_epoch=steps,
        seed=cfg.seed,
        rank=rank,
        world_size=world_size,
    )
    return DataLoader(
        clips, batch_sampler=sampler, collate_fn=collate_seq, num_workers=0
    )


def device_batch(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


# Put these helpers in jam/training/losses.py for the LatentLab branch.
# Keep the original difference path for other adapters. Route compute_losses
# to this replacement on Robo v2, and use joint_step in the learner forward.
def visual_tokens(model, batch, valid, *, lag, encoder_frozen, chunk_size):
    """Stream valid raw/difference pairs, leaving fusion outside recomputation."""
    from torch.utils.checkpoint import checkpoint

    raw = batch["seq"]
    b, t, views = raw.shape[:3]
    assert raw.dtype == torch.uint8 and views == 2 and lag in (0, 2)
    assert valid.shape == (b, t - lag) and chunk_size >= views
    width = t - lag
    ids = valid.reshape(-1).nonzero().flatten()
    selected = ids if ids.numel() else ids.new_zeros(1)
    per_chunk = chunk_size // views

    def encode_rows(frames, rows):
        # Bind the row IDs explicitly so backward recomputes the same chunk.
        owner, tick = rows // width, rows % width
        pixels = frames[owner, tick].float()
        std = pixels.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
        if lag:
            pixels = (frames[owner, tick + lag].float() - pixels) / 255.0
        else:
            mean = pixels.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
            pixels = pixels / 255.0 - mean
        return model.encode_spatial_only((pixels / std).unsqueeze(0), chunk_size)[0]

    chunks = []
    for rows in selected.split(per_chunk):
        if encoder_frozen or not torch.is_grad_enabled():
            with torch.no_grad():
                chunks.append(encode_rows(raw, rows))
        else:
            chunks.append(checkpoint(encode_rows, raw, rows, use_reentrant=False))
    packed = torch.cat(chunks, dim=0)
    flat = packed.new_zeros(b * width, *packed.shape[1:])
    flat = flat.index_copy(0, ids, packed[:len(ids)])
    return flat.reshape(b, width, *packed.shape[1:])


def encode_image_differences(model, batch, valid, *, lag, encoder_frozen, chunk_size):
    tokens = visual_tokens(
        model, batch, valid, lag=lag, encoder_frozen=encoder_frozen, chunk_size=chunk_size
    )
    roles = batch.get("camera_role_ids")
    if roles is not None and roles.ndim == 3:
        roles = roles[:, :-lag]
    return model.aggregate_tokens(tokens, valid, roles, image_type="diff")


def joint_step(model, reg, batch, cfg, step):
    """Robo v2 replacement for the forward body. Use JAM's native training_step."""
    valid = batch["seq_valid_mask"].bool()
    vit = model.vision_backbone
    frozen = step < cfg.train.freeze_encoder_steps
    if frozen:
        vit.eval()
    else:
        set_encoder_mode(vit, cfg.vision_backbone.finetune_last_layers, True)
    tokens = visual_tokens(
        model, batch, valid, lag=0, encoder_frozen=frozen,
        chunk_size=cfg.vision_backbone.microbatch_size,
    )
    z = model.aggregate_tokens(tokens, valid, batch["camera_role_ids"])
    return compute_losses(model, z, batch, reg, cfg, training=True, encoder_frozen=frozen)


def vision_probes(model):
    """Small deterministic samples for the pilot. Use a matrix in each block."""
    vit = model.vision_backbone

    def matrix(block):
        return next(p for p in block.parameters() if p.ndim == 2)

    return {
        "early": matrix(vit.spatial_layers[0]),
        "late": matrix(vit.spatial_layers[-1]),
        "norm": vit.vision_model.norm.weight,
    }


def pilot_row(batch, result, step):
    """Read step-level metrics before Lightning averages them for display."""
    from jam.data.sampling import horizon_targets

    v = batch["seq_valid_mask"].bool()
    assert v.shape == (64, 16)
    assert batch["seq"].shape[2:] == (2, 3, 224, 224)
    metrics = result["metrics"]
    z = result["embedding"].detach()
    world = int(horizon_targets(z, batch, 1, 2)[1].sum())
    policy = int(horizon_targets(z, batch, 2, 4)[1].sum())
    assert int(metrics["anchors/world"]) == world
    for branch in ("policy", "action", "motion"):
        assert int(metrics[f"anchors/{branch}"]) == policy
    row = {"step": step, "world": world, "policy": policy}
    for key, count in (("z", int(v.sum())), ("d", policy)):
        pools = (count + 255) // 256 if count >= 2 else 0
        assert int(metrics[f"regularizer/{key}/sample_count"]) == count
        assert int(metrics[f"regularizer/{key}/pool_count"]) == pools
        row[key] = {"valid": count, "pools": pools}
    row["losses"] = {k: x.detach().item() for k, x in result["raw"].items()}
    assert set(row["losses"]) == {
        "world_transition", "policy_transition", "action",
        "motion_alignment", "state_visreg", "difference_visreg",
    }
    return row


def check_update(row):
    """Step indices are zero-based. JAM advances schedules after each update."""
    step = row["step"]
    lr = row["applied_lr"]["vision_backbone"]
    assert row["early_delta"] == row["early_grad"] == 0
    if step < 34:
        assert row["late_grad"] == row["norm_grad"] == 0
    if step <= 34:
        assert lr == row["late_delta"] == row["norm_delta"] == 0
    else:
        assert lr > 0
    if step == 51:
        assert np.isclose(lr, 5e-5, rtol=1e-5, atol=0)
    if step in (34, 35, 51, 59):
        assert min(row["late_grad"], row["norm_grad"]) > 0
        if step >= 35:
            assert min(row["late_delta"], row["norm_delta"]) > 0


def train_one(ds, task, seed, *, pilot=False):
    """Start from a fresh model for each seed on the task worker.

    The host collects one episode-ordered CPU dataset and reuses it across seeds.
    The 60-batch pilot and the 540-batch run start from fresh initializations.
    """
    import lightning as pl
    from jam.training.checkpoint_io import LocalCheckpointIO
    from jam.training.engine import JAMTrainingModule
    from jam.training.runtime import configure_training_runtime
    from lightning.pytorch.loggers import CSVLogger
    from omegaconf import OmegaConf

    cfg = recipe(task, ds["act"].shape[1], seed)
    assert cfg.train.epochs == 1 and cfg.train.steps_per_epoch == 540
    assert cfg.ema.decay is None and cfg.resume is None
    assert cfg.train.context_length == 14 and cfg.action_head.action_chunk_size == 4
    assert cfg.vision_backbone.microbatch_size == 32
    cfg.output_dir += "/pilot" if pilot else "/train"
    output = Path(cfg.output_dir)
    assert torch.cuda.device_count() == 1  # host masks physical devices before launch
    assert cfg.train.devices == 1 and cfg.train.batch_size == 64
    assert cfg.train.freeze_encoder_steps == 34 and cfg.optimizer.warmup_steps == 17
    assert cfg.vision_backbone.finetune_last_layers == 8
    assert cfg.distribution_regularizer.max_pool_size == 256
    assert not cfg.distribution_regularizer.ddp_gather
    configure_training_runtime(cfg)
    pl.seed_everything(seed, workers=True)
    batches = clip_loader(ds, task, cfg, rank=0, world_size=1)
    assert len(batches) == 540
    d, arm = cfg.model.action_dim, cfg.model.action_entity_dim
    stats = {
        "min": [-1.0] * d,
        "max": [1.0] * d,
        "action_space": "osc_command",
        "gripper_encoding": "signed_close",
        "statistics_id": "robo_v2_fixed_unit",
    }
    # Factory dispatch must select OSC_HEAD[(d, arm)] for the new adapter.
    model = build_model(cfg, stats, init_from_config_only=False)
    assert (model.action_head.action_dim, model.action_head.action_entity_dim) == (
        d,
        arm,
    )
    assert not model.action_head.quaternion_pose

    # Override forward only on the Robo v2 learner. In JAM's
    # compute_losses, dispatch its difference call to the helper above for
    # cfg.data.adapter == "latentlab". Importing that helper here alone does
    # not change the function referenced inside jam.training.losses.
    class RoboLearner(JAMTrainingModule):
        def forward(self, batch):
            step = self.train_step
            result = joint_step(
                self.model, self.distribution_regularizer, batch, self.cfg, step
            )
            if not torch.isfinite(result["loss"]):
                raise FloatingPointError(f"Non-finite joint loss at batch {step}")
            if pilot:
                self.row = pilot_row(batch, result, step)
            return result

        def on_train_batch_start(self, batch, batch_idx):
            if not pilot:
                return
            torch.cuda.reset_peak_memory_stats(self.device)
            self.applied = {
                name: opt.param_groups[0]["lr"]
                for name, opt in zip(self.optimizer_names, self.trainer.optimizers)
            }
            self.old = {
                key: p.detach().clone() for key, p in vision_probes(self.model).items()
            }

        def on_train_batch_end(self, outputs, batch, batch_idx):
            if not pilot:
                return
            assert self.row["step"] == batch_idx
            assert self.train_step == batch_idx + 1
            self.row["applied_lr"] = self.applied
            for key, p in vision_probes(self.model).items():
                self.row[f"{key}_delta"] = (p.detach() - self.old[key]).abs().max().item()
                self.row[f"{key}_grad"] = (
                    0.0 if p.grad is None else p.grad.detach().float().norm().item()
                )
            self.row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            self.row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
            with (output / "pilot.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(self.row, allow_nan=False) + "\n")
            check_update(self.row)

    module = RoboLearner(model, cfg)
    output.mkdir(exist_ok=True, parents=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    if pilot:
        meta = {
            "task": task, "seed": seed, "collected_rows": len(ds["act"]),
            "device": torch.cuda.get_device_name(0),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "image_microbatch": cfg.vision_backbone.microbatch_size,
            "checkpoint_vision_chunks": True,
        }
        (output / "pilot_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (output / "pilot.jsonl").write_text("", encoding="utf-8")
    # Preserve the native training_step for the joint backward and all optimizer steps.
    trainer = pl.Trainer(
        default_root_dir=output,
        accelerator="gpu",
        devices=cfg.train.devices,
        precision=cfg.train.precision,
        max_epochs=1,
        accumulate_grad_batches=1,
        limit_train_batches=60 if pilot else 540,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        use_distributed_sampler=False,
        strategy="auto",
        logger=CSVLogger(str(output), name="metrics"),
        log_every_n_steps=cfg.logging.every_n_steps,
        enable_checkpointing=False,
        plugins=[LocalCheckpointIO()],
    )
    trainer.fit(module, train_dataloaders=batches, ckpt_path=None)
    assert module.train_step == (60 if pilot else 540)
    if pilot:
        with (output / "pilot.jsonl").open(encoding="utf-8") as log:
            if [json.loads(line)["step"] for line in log] != list(range(60)):
                raise RuntimeError("Incomplete pilot log")
    # The worker reloads only after training ends.
    trainer.save_checkpoint(output / "last.ckpt")
    return output / "last.ckpt"


def runtime_settings(d):
    return InferenceSettings(
        context_frames=14,
        native_fps=20.0,
        observation_stride=2,
        image_size=224,
        action_horizon=4,
        action_dim=d,
        reference_fps=20.0,
        camera_role_ids=(0, 1),
        action_fps=20.0,
        prediction_horizon=4,
    )


@torch.no_grad()
def review_prefix(model, reg, batch, cfg, j=2):
    """Standalone FP32 parity check. First clip must be full."""
    model.eval()
    reg.eval()
    assert 0 <= j < 14 and batch["seq_valid_mask"][0].all()
    assert batch["action_valid"][0, : j + 1].all()
    captured = []

    def hook(module, args, output):
        # compute_losses packs valid anchors in row-major order.
        captured.append(output[j].detach().clone())

    def forward(b):
        z = model.encode_frames(
            prepare_images(b),
            valid_mask=b["seq_valid_mask"],
            camera_role_ids=b["camera_role_ids"],
        )
        compute_losses(model, z, b, reg, cfg, training=False, encoder_frozen=True)
        return z

    handle = model.action_head.register_forward_hook(hook)
    try:
        z = forward(batch)
        altered = dict(
            batch, seq=batch["seq"].clone(), action_target=-batch["action_target"]
        )
        altered["seq"][:, j + 1 :] = 255 - altered["seq"][:, j + 1 :]
        forward(altered)
    finally:
        handle.remove()
    assert len(captured) == 2
    torch.testing.assert_close(captured[0], captured[1], rtol=1e-5, atol=1e-6)
    settings = runtime_settings(cfg.model.action_dim)
    hist = settings.make_history(cache_mode="rebuild")
    txt, mask = model.encode_instruction(batch["text"][:1], device=z.device)
    for k in range(j + 1):
        hist.append(z[:1, k : k + 1], step=2 * k)
        pred = hist.predict(model.predictor, text_tokens=txt, text_mask=mask)
    native = predict_native_actions(
        model,
        pred["state_h"][:, -1],
        z[:1, j],
        settings,
        text_tokens=txt,
        text_mask=mask,
    )
    expected = model.action_head._denormalize_action(captured[0])
    torch.testing.assert_close(native[0], expected, rtol=1e-4, atol=1e-5)
    return float((native[0] - expected).abs().max())


@torch.inference_mode()
def rollout(client, model, task, seed, episode, ood, max_steps):
    """One episode. Supply max_steps from the official task spec."""
    device = next(model.parameters()).device
    model.eval()
    d, _ = geometry(task, client.action_dim)
    assert model.action_head.action_dim == d
    settings = runtime_settings(d)
    hist = settings.make_history(cache_mode="rebuild")
    sid = episode % 4 if task == LANG else 0
    text = prompt(task, sid, unseen=ood)
    txt, mask = model.encode_instruction([text], device=device)
    av, wr, _ = client.reset(is_ood=ood, seed=seed * 100 + episode * 13, subtask_id=sid)
    tick, best, success, hazard = 0, 0.0, False, False
    while tick < max_steps:
        # The identical uint8 resize and one normalization are used during training.
        pair = _pack_uint8_images(np.stack([av, wr]), 224).to(device)
        x = prepare_images(
            {
                "seq": pair[None, None],
                "seq_valid_mask": torch.ones(1, 1, dtype=torch.bool, device=device),
            }
        )
        z = model.encode_frames(x, camera_role_ids=(0, 1))  # [1,1,384]
        hist.append(z, step=tick)  # actual control ticks 0,2,4,..., never 0,1,2,...
        pred = hist.predict(model.predictor, text_tokens=txt, text_mask=mask)
        chunk = predict_native_actions(
            model,
            pred["state_h"][:, -1],
            z[:, -1],
            settings,
            text_tokens=txt,
            text_mask=mask,
            plan_horizon=4,
        )
        assert chunk.shape == (1, 4, d)
        send = native_commands(chunk[0, :2].float().cpu().numpy(), task)
        av, wr, _, done, success, hazard, progress = client.step_chunk(send)
        best = max(best, progress)
        if done:
            break
        tick += 2
    return success, best, hazard  # host keeps the official metric definitions


# Host orchestration. Bind one GPU per task before importing CUDA libraries.
# Run the SE3 seed-42 pilot and the README section 7 checks once before the sweep.
# The host supplies the environment client, device, episode limits and record().
# Report any failed check to the task runner.
# client = RoboV2EnvClient(mj_python=mj_python, task_key=task)
# try:
#     ds = client.collect_dataset(n_target=2400, seed=42, chunk_k=4)
#     if pilot_only:  # separate invocation, SE3 only
#         assert task == SE3
#         pilot_path = train_one(ds, SE3, 42, pilot=True)
#         run_reload_parity_and_one_episode(pilot_path, ds, client)  # host hook
#         return  # retain the same training data for the scored worker
#     for seed in (42, 123, 2026):
#         path = train_one(ds, task, seed, pilot=False)
#         from jam.inference import load_policy_model
#         model, cfg, payload = load_policy_model(path, device, use_ema=False)
#         del payload
#         for ood, count in ((False, 12), (True, 8)):
#             for ep in range(count):
#                 result = rollout(client, model, task, seed, ep, ood, max_steps)
#                 record(task, seed, ood, ep, result)
#         del model
# finally:
#     client.close()
