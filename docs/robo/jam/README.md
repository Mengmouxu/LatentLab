# JAM on LatentBench-Robo v2

**One GPU · 64 clips per batch · 4 native commands per prediction · 2 commands per replan**

> The Policy branch predicts the change in the scene over 0.20 s. The actor returns four commands for that same interval. Execute the first two, observe both cameras and replan. The robot runs at 20 Hz and the policy receives observations at 10 Hz.

This guide covers per-task supervised fine-tuning (SFT) of JAM-Small. The LatentLab team can use these files to implement the adapter in its existing task worker. The pseudocode assumes the JAM changes in section 2. Benchmark results are pending.

| Start here | Purpose |
|---|---|
| [Reference pseudocode](pseudocode.py) | Data adapter, native command heads, checkpointed vision, training and closed-loop inference. The host integrates the adapter and task runner. |
| [Hydra profile](latentlab.yaml) | One profile for all tasks. Change only the seed, task-specific geometry, Wipe gripper weight and output path as described below. Compose with the pinned JAM defaults after the changes in §2. |
| [Optional VISReg pool audit](pool_audit.py) | Forecast valid descriptors, repeated episode ticks and pool sizes from the collected episode lengths before training. NumPy only. |
| [JAM paper](https://arxiv.org/abs/2612.10944) · [JAM source @ ac0b960](https://github.com/Mengmouxu/JAM/tree/ac0b960aee6094338eafd2398bc810e922ea742d) | Architecture, objective and reference implementation. |
| [Robo v2 track](https://github.com/WayneJin0918/LatentLab/blob/a0e4c3281db65e4b98ec14736c8d3da845a7b4ac/latentbench-robo/README.md) · [collector](https://github.com/WayneJin0918/LatentLab/blob/a0e4c3281db65e4b98ec14736c8d3da845a7b4ac/scripts/repro/run_v19_robo_v2_jepa_suite.py#L232-L312) · [v20 worker](https://github.com/WayneJin0918/LatentLab/blob/a0e4c3281db65e4b98ec14736c8d3da845a7b4ac/scripts/repro/run_v20_lewam_and_lewm_sft_addon.py#L60-L121) | Snapshot of the host contract at LatentLab `a0e4c32`. Check for changes before running. |

**Evaluation scope** — JAM-Small with per-task SFT, partial DINOv3 fine-tuning, frozen SigLIP and freshly initialized robot modules. No LIBERO checkpoint or external robot demonstrations are used.

### Scope and comparability

- Run one learner process on one GPU. Each update uses 64 clips in a single forward and backward pass. Both camera streams and the signed image differences contribute to the same update.
- JAM uses dual RGB history and the original instruction via SigLIP. It omits the 8D proprioception and CLIP features available in the host runner.
- Collection and the 540 training updates follow the host protocol. Multiple supervised times in one clip change the number of labels per update. Report actual valid counts, peak memory and elapsed time alongside the scores.

### Integration order

1. Pin the two source revisions above and prepare the two pretrained backbones. Add the OSC adapter and the three task geometries in §2–3.
2. Start a fresh process for each task. Collect the dataset once and reuse the same episode order for every seed. The optional audit in §4 estimates actual VISReg pool sizes.
3. Run the 60-batch diagnostic in §7 once on the SE3 task, followed by the reload, parity and rollout checks. Proceed automatically when the checks pass. On failure, retain the log and report the failing check before starting the scored sweep.
4. Start each scored task and seed from a fresh model and optimizer. Load the final online checkpoint for evaluation and retain the standard Robo v2 scoring loop.

## 1. What the implementation must preserve

JAM learns two transitions from a shared causal history. The World pass asks how a short sequence of commands changes the scene. The Policy pass asks how the scene should change given the instruction. Training also aligns a *measured* change in the latent state with the signed change in the two cameras. At deployment only the Policy path and its action decoder are needed.

```text
observed av + wr → shared DINOv3 → RGB aggregator → z
                                                    │
          ┌─────────────────────────────────────────┴──────────────────┐
          ▼                                                            ▼
z prefix + local commands                                  z prefix + instruction
          │                                                            │
    World pass ───────────── shared predictor weights ────────── Policy pass
          │                                                            │
          ▼                                               ┌────────────┴────────────┐
  shared latent readout                          shared latent readout      z + hidden + text
          │                                               │                         │
          ▼                                               ▼                         ▼
  0.10 s displacement                             0.20 s displacement       4 native commands

Training only
    z(t+4) − z(t) ──► motion MLP ──────┐
                                      ├── live alignment loss
    RGB(t+4) − RGB(t) ──► same ViT ──► difference aggregator
    separate VISReg losses on the state and difference features
```

The action head reads the current state and **Policy hidden state**, plus projected instruction tokens. The predicted future displacement is a training output. Do not feed ground-truth future observations, actions or the World hidden state into the actor. Do not replace the shared predictor with two separately trained networks or reduce JAM to behavior cloning.

**Initialization decision.** Each task and each training seed starts from the same two generic backbone repositories. Reinitialize the aggregators, token projection, predictor, actor, motion MLP and diagnostic probes. Do not restore robot weights, action statistics, optimizer state or EMA from LIBERO or RoboTwin. This isolates learning from the current task. The effect of alternative initializations remains unmeasured.

## 2. Port the smallest set of interfaces

Use the [JAM environment](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/docs/setup.md) for the learning process and the existing LatentLab simulator subprocess for the environment. The learner also needs the host runner and its prompt tables. If the environment module cannot be imported in the learner, pass the exact prompt strings from the worker.

From the pinned JAM root, prepare the generic backbones once. Obtain DINOv3 access and authenticate as described in [JAM training](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/docs/training.md). The config loads local files only.

```bash
python environment/download_backbones.py --model small --output pretrained
source pretrained/small.env.sh
```

Record the resolved model revisions. Verify that `JAM_DINO_MODEL` and `JAM_TEXT_MODEL` resolve to the intended snapshots. The training entry point uses `init_from_config_only=False`. A missing backbone must fail visibly.

| Location in JAM | Integration change |
|---|---|
| [Config](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/config.py#L102-L193) and [Source](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/data/source.py#L71-L85) | Add a scoped `latentlab` branch for `osc_command`. Permit only the three dimension pairs in §3, including entity width 4. Keep checks for the existing adapters. Copy the profile to `configs/latentlab.yaml`. Call `recipe(task, width, seed)` so overrides are set **before** validation. |
| [Data](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/data/core.py#L25-L133) and [sampling](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/data/sampling.py#L281-L364) | The reference loader receives the client's arrays in memory. Reuse `_build_sample`, `UnifiedSequenceDataset`, `UniformAnchorBatchSampler` and `collate_seq`. If using the stock data loader instead of the companion loader, also wire [build_adapter](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/data.py#L23-L63), dataset metadata and fixed action statistics. The companion loader bypasses that factory. |
| [Factory](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/factory.py#L99-L157) and [action heads](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/action_heads.py#L405-L428) | Add explicit dispatch to `OSC_HEAD[(D, A)]` for this adapter. The current factory sends every non-LIBERO adapter to the RoboTwin pose head. Place classes in the action-head module to avoid circular imports. Pass the usual command-head kwargs, including bounds. |
| [Predictor](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/predictor.py#L148-L168) and [action conditioning](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/layers.py#L445-L475) | Set both dimensions when constructing the predictor. Existing World conditioning already expands intervals and masks by entity. Do this once. |
| [Visual encoder](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/engine.py#L166-L205) and [difference encoder](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/losses.py#L37-L54) | Route the RGB forward pass and `encode_image_differences` through `visual_tokens` from the companion. Keep the masked aggregators and all loss reductions outside the checkpointed function. See §5. |
| [Inference](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/inference.py#L42-L108) | The example constructs `InferenceSettings` directly. If using `from_config`, add the new adapter, ordered camera roles and width validation there too. On reload, rebuild the same head and require a strict state-dict match. |

The public JAM checkout does not yet support `adapter=latentlab`. No change to either benchmark's task definitions is needed. For a first check, keep the core files intact wherever possible and run `panda_se3_perturb` with the existing 7D command head.

## 3. Data, commands and physical time

### The client contract

For each task, call `client.collect_dataset(n_target=2400, seed=42, chunk_k=4)` once. Keep the complete returned episodes for all training seeds, including noisier trajectories. Collection can exceed the target. Log the actual row count. Training uses the collected **issued** commands in `act`. Do not infer commands from successive poses or add the simulator's internal disturbances to the labels.

- Slice by `ep_st[e]` and `ep_ln[e]` before computing any local index. The collector stores observation and action rows 0 through L−1. The observation after the final action is absent. For the endpoint-supervised recipe, use actions through L−2, allow valid two-step World tails and mask missing Policy endpoints.
- `av` and `wr` are separate RGB uint8 arrays of shape `[N,128,128,3]`. Preserve their order as roles `[0,1]` and retain the simulator’s orientation, occlusion and tint. Resize each view to 224 × 224 with the same bilinear uint8 path in training and evaluation. Keep `batch["seq"]` in uint8. Training normalizes selected views within `visual_tokens` using [JAM’s normalization formulas](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/losses.py#L23-L54). Inference can apply `prepare_images` once to the current pair.
- Use [official prompt strings](https://github.com/WayneJin0918/LatentLab/blob/a0e4c3281db65e4b98ec14736c8d3da845a7b4ac/latentlab/envs/robo_jepa_suite.py#L128-L153). For Bifurcate, map `sub` to training prompts 0–3. Select unseen paraphrases only for its OOD evaluation. All other tasks use `TASK_DEFAULT_LANGUAGE[task]`. The numeric ID selects text and never enters the network.
- Feed only the two camera streams and language to the deployed policy. Ignore `pr`, `g_*`, `exp`, reward, returns and simulator state. Disclose the input difference from the v20 CLIP and proprioception baselines. The model may use observed history. No extra sensor or expert query is required.

### Native command layout

`D` is the full width and `A` is the width for one arm. Each training job has a single geometry. The [host controller](https://github.com/WayneJin0918/LatentLab/blob/a0e4c3281db65e4b98ec14736c8d3da845a7b4ac/latentlab/envs/robo_jepa_suite.py#L447-L477) expects normalized operational-space commands at 20 Hz.

| Task | (D, A) | Channel order and special handling |
|---|---|---|
| Seven ordinary single-arm tasks | (4, 4) | `[dx, dy, dz, g]`. This includes Door and Bifurcate. |
| `panda_wipe_hazard` | (4, 4) | Slot 3 is ignored by the simulator. Zero it for World inputs, action labels and deployment. Set the gripper loss weight to zero and omit its accuracy. |
| `panda_se3_perturb` | (7, 7) | `[dx, dy, dz, rx, ry, rz, g]`. Keep native controller rotation commands unchanged. |
| `panda_bimanual_lift` | (8, 4) | `[dx0, dy0, dz0, g0, dx1, dy1, dz1, g1]`. Preserve robot 0 then robot 1. Two grippers at indices 3 and 7. |

Use fixed FP32 min/max bounds of −1 and +1 per channel. This proposed transform is the identity in controller units and works for constant channels. Grippers are signed, with −1 open and +1 close. Retain real-valued noisy labels. Skip LIBERO's raw-data conversion `1−2g`, quaternion processing, pose deltas, previous-command prefixes and gripper binarization. `predict_native_actions` already denormalizes. Check finite values and clip at the environment boundary.

For the dual-arm actor, the base query builder already produces `[N,4×2,384]` in time-major order. Define `action_dim` and `action_entity_dim` **before** base initialization. Expand an optional time mask from `[N,4]` to `[N,8]` for decoding, then reshape the shared 4D projection `[N,8,4] → [N,4,2,4] → [N,4,8]`. Here N counts valid anchors. Preserve both arms in each control step.

### One fully observed window

`B = 64` is the number of clips processed together by the single learner. The vision microbatch size is fixed at 32 camera images. Only the final chunk in each stream may be shorter.

Let `i = start + 2j` be the local control tick for sampled frame j. Visual observations are separated by two native ticks. Commands retain every native tick.

| Field | Shape or value | Meaning |
|---|---|---|
| `seq` | `[B,16,2,3,224,224]` uint8 | Ticks 0, 2, …, 30 relative to the window, spanning 31 raw observations. |
| `seq_valid_mask`, `pad_mask` | `[B,16]`, `[B,15]` | True denotes a real frame or valid transition. Right-pad short clips. |
| `frame_time`, `transition_dt` | `[B,16]`, `[B,15]` | Seconds relative to the window, in 0.10 s increments. |
| `action_target` | `[B,15,4,D]` float32 | Four consecutive commands per potential World anchor. |
| `action_valid`, `action_time` | `[B,15,4]` | Per-step validity and relative endpoints `[0.05, 0.10, 0.15, 0.20]` s. |
| `world_sampling_weight`, `policy_sampling_weight` | `[B,15]`, `[B,14]` | Set `uniform_anchor_sampling=True` on the dataset. Retain JAM's coverage and context balancing. |

A full window gives 15 World and 14 Policy anchors. At native tick 6, World uses commands 6 and 7 to target frame 8. Policy sees the observed prefix through 6 with text and predicts commands 6–9 plus the transition to frame 10. The two clocks imply `context_length = 16 − 4/2 = 14`. At inference this is a maximum of 14 real observations spanning 1.30 s. Never reshape four commands into four observed frames.

## 4. Training pseudocode and loss semantics

The [reference pseudocode](pseudocode.py) uses `train_one` and [JAM’s joint loss](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/losses.py#L129-L332). The sketch below expands the computation inside one full training job. `j` indexes valid anchors in the vectorized loss, and `i` is the corresponding native control tick.

```python
cfg = recipe(task, ds["act"].shape[1], seed)
batches = clip_loader(ds, task, cfg, rank=0, world_size=1)
model = fresh_jam_small(cfg, pretrained_vision=True, pretrained_text=True)
register_trainable_parameters_before_building_optimizers(model)

for step, batch in enumerate(batches):  # 540 batches of 64 clips
    frozen = step < cfg.train.freeze_encoder_steps
    tokens = visual_tokens(
        model, batch, batch["seq_valid_mask"],
        lag=0, encoder_frozen=frozen, chunk_size=32,
    )
    z = rgb_aggregator(tokens, batch["seq_valid_mask"])  # [64,16,384]
    text = trainable_projection(frozen_siglip(batch["text"]))

    # The following terms are computed once by compute_losses.
    h_w = shared_predictor.world(z_prefix(j), local_commands(i, i + 2))
    h_p = shared_predictor.policy(z_prefix(j), text, plan_seconds=0.20)
    dw = shared_readout(h_w, seconds=0.10)
    dp = shared_readout(h_p, seconds=0.20)
    actions = actor(concat(z[j], h_p), text, times=[0.05, 0.10, 0.15, 0.20])
    diff = encode_image_differences(
        model, batch, motion_valid, lag=2, encoder_frozen=frozen, chunk_size=32,
    )
    motion = motion_mlp(z[j + 2] - z[j])
    task_loss = world_loss(dw) + policy_loss(dp) + command_loss(actions)
    task_loss += alignment(motion, diff) + 2 * VISReg(z) + 4 * VISReg(diff)
    optimize_once(task_loss + probe(z.detach(), diff.detach()))
```

| Term | Weight | Required implementation |
|---|---:|---|
| World transition | 1 | Causal state history with each state's outgoing two commands. Target `z[j+1] − z[j]`. No language is needed on this path. |
| Policy transition | 1 | Causal states and language with a 0.20 s plan token. Target `z[j+2] − z[j]`. Shared predictor and shared latent-rate readout. |
| Action regression | 1 | Per-arm continuous MSE plus 0.1 × gripper MSE, reduced over valid complete chunks. Use 0 for Wipe's gripper coefficient. Bidirectional attention applies only among the future **queries**, never to future images or labels. |
| Motion Alignment | 1 | MSE between `motion_mlp(z[j+2] − z[j])` and the live difference feature. Compute `(float(rgb[i+4]) − float(rgb[i])) / 255 / ImageNet_std` on both views. Use the shared ViT and a separate difference aggregator. |
| State VISReg | 2 | Regularize valid fused RGB states with a separate state regularizer. |
| Difference VISReg | 4 | Regularize valid signed-difference features through the model's difference regularizer. |

**Gradient contract.** Keep both latent endpoints and the encoded difference target live. The motion input is the observed latent displacement, distinct from the predicted Policy displacement. The RGB readout is a diagnostic probe trained from detached features. Use `out["loss"]` for the single backward pass. It already includes the probe once. The detached metric `loss/total` omits it. See [motion objective](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/motion_objective.py#L8-L55) and [training engine](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/engine.py#L166-L255).

**Time and reduction.** Both [velocity errors](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/transition_loss.py) square the displacement residual after scaling by `0.10 / duration_in_seconds`. The World scale is 1 and the Policy scale is 0.5. Do not scale twice. JAM averages trailing feature dimensions, sums valid weighted anchors and divides by B. A mean over valid elements or a division by the weight sum changes the effective strength of these objectives.

### Pool construction and effective batch size

Follow [JAM Appendix A.3](https://arxiv.org/html/2612.10944v1#A1.SS3), [the pool sampler](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/regularizers.py#L106-L164) and [the released weights for each term](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/configs/common.yaml#L49-L69). For each branch the inner loss is `center + scale + 0.75 × shape`. Apply the outer weights of 2 and 4 once. Keep the 16 fixed 24D subspaces and the 2,048 random slicing directions per subspace. These directions do not increase the number of descriptors.

1. Select valid **fused** states using `seq_valid_mask` and valid signed-difference features using `motion_valid`. Construct each pool once from all 64 clips in the same forward pass. Two cameras yield one scene descriptor per valid time.
2. Shuffle each branch's N valid entries without replacement, then split into `ceil(N / 256)` near-equal groups. Weight each group by its population divided by N. For N < 2 that branch contributes zero. For N = 257 the groups have 129 and 128 entries. The cap does not fill small pools. If there is only one group, shuffling cannot change membership. The projection directions still vary.
3. At stride 2 and a four-tick motion interval, each clip with r real frames contributes r states and up to `max(0, r − 2)` differences. Overlapping windows may repeat an episode tick. VISReg has no physical-frame deduplication or anchor-coverage reweighting. Record both raw and unique counts. Unique ticks can still be temporally correlated.

The table gives upper bounds for 64 complete clips. Two cameras contribute to each fused descriptor.

| Quantity | Per full clip | Across 64 clips | VISReg groups |
|---|---:|---:|---|
| RGB states | 16 | 1,024 | 4 × 256 |
| World targets | 15 | 960 | — |
| Policy targets and action chunks | 14 | 896 | — |
| Difference features | 14 | 896 | 4 × 224 |

The motion interval spans two sampled frames here. Short episodes and late starts reduce actual counts. Keep partial windows and masks. Log the distribution of valid anchors per update, especially for short tasks. Overlapping windows can contain the same physical tick.

Run the following on the collected lengths. This simulation follows the single-source JAM sampler and assumes contiguous valid labels. It does not read images, alter the training RNG state or use evaluation outcomes.

```python
from pool_audit import audit

for seed in (42, 123, 2026):
    print(
        audit(
            ds["ep_ln"],
            seed=seed,
            batch=64,
            length=16,
            steps=540,
            stride=2,
            horizon=4,
            cap=256,
        )
    )
```

Use `python pool_audit.py --example` for a synthetic sanity check. Compare the forecast with `regularizer/{z,d}/{sample_count,pool_count,center,scale,shape}`, `anchors/world` and `anchors/policy` from `compute_losses` before logging-window aggregation. Log lower deciles, medians, distinct episodes and any inactive steps. All counts come from the one learner.

## 5. Single-GPU training configuration

### Architecture inherited from JAM

The effective Small recipe combines [common.yaml](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/configs/common.yaml), [model/small.yaml](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/configs/model/small.yaml) and the architecture overrides from [libero.yaml](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/configs/libero.yaml). Only the architecture and training design carry over. The robot data path and policy checkpoint do not.

| Component | Setting |
|---|---|
| Vision | `facebook/dinov3-vits16-pretrain-lvd1689m`, 224² input, CLS plus four registers per view. After the initial delay, tune only the last 8 transformer blocks and final LayerNorm. |
| Text | `google/siglip-base-patch16-224`, max length 64. Keep SigLIP frozen in eval mode. Train its LN–Linear–LN token projection. Cache only frozen text features. |
| Fusion | Separate RGB and difference MLPs, 10 tokens across two cameras, hidden width 1,536, output width 384. |
| Shared predictor | Depth 6, 16 heads × 64, MLP 4,096, dropout and condition dropout 0.1. These override the standalone Small predictor defaults. |
| Actor | Deterministic, width 384, depth 4, 8 heads, MLP ratio 2, time width 64, dropout 0, bidirectional queries. |
| Motion and probe | Motion MLP 384 → 512 → 384. Diagnostic RGB readout hidden width 256, maximum 8 pairs. |
| VISReg | Independent state and difference instances, 2,048 projections, 16 subspaces of width 24, maximum random pool 256, frozen orthogonal initialization. |

### Host budget and proposed short schedule

The [v20 full runner](https://github.com/WayneJin0918/LatentLab/blob/a0e4c3281db65e4b98ec14736c8d3da845a7b4ac/scripts/repro/run_v20_lewam_and_lewm_sft_addon.py#L51-L89) supplies the data target, training seeds, 540 updates and evaluation counts. These values are distinct from JAM-specific choices below. The numerical schedule is a starting hypothesis for the short run, with no empirical claim of optimality.

| Setting | Proposed value | Reason or check |
|---|---|---|
| Training loop | One process, one GPU, 1 epoch × 540 batches, no gradient accumulation | Use one joint backward per batch, then step each disjoint optimizer and scheduler once. Count completed batches with `train_step`. |
| Batch | 64 clips, 32 images per vision microbatch, BF16 mixed precision | Up to 896 Policy anchors per update. The v20 add-on samples 96 individual anchors. Log actual valid counts, runtime and memory use. |
| Vision delay | First 34 batches | Scaled from 1,000 of 16,000 released batches. Use eval mode and no gradient only on the ViT for both image paths. Keep aggregators trainable. |
| Warmup and decay | 17 batches per group, then cosine decay | Scaled from 500 of 16,000. The vision schedule starts after the delay. Keep a 0.05 s model time unit and the separate 0.10 s transition-loss reference. |
| Peak learning rates | Vision `5e-5`, other model groups `1e-4`, RGB probe `1e-3` | Main cosine floor `1e-6`. The JAM scheduler scales the other floors proportionally. |
| AdamW | β = (0.9, 0.999), ε = `1e-8`, decay 0.01 | Apply JAM's grouped gradient clipping at 1.0 after the joint backward. |
| Selection | Final online weights, EMA disabled, no resume | Explicit short-run choice. Save the effective config and weight source. Any EMA variant must be labeled separately. |

The released 1,000-step freeze and 500-step warmup fail [JAM validation](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/config.py#L198-L212) for a 540-batch job. Set trainability **before** creating the optimizers because [build_optimizers](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/training/optim.py#L47-L122) filters by `requires_grad`. Control the temporary freeze with the forward context. Recompute both image streams after unfreezing. Do not cache stale ViT embeddings.

With the reference scheduler, a step uses the LR set before its optimizer update. On zero-based batch 34 the vision gradient path is open but the LR is still zero. Expect the first positive vision LR on batch 35 and the peak on batch 51. Log applied LRs before stepping the scheduler. The 60-batch pilot covers the first visual parameter updates.

### Vision memory and gradients

A full batch contains **2,048 RGB images** (`64 × 16 × 2`) and **1,792 signed difference images** (`64 × 14 × 2`). These are the two inputs to the same DINOv3 backbone. At 32 images per microbatch, the complete forward pass uses 64 RGB and 56 difference microbatches. Skip padded frames and invalid differences. All valid images contribute to the loss.

1. Keep the full source tensor in uint8. In `visual_tokens(model, batch, valid, *, lag, encoder_frozen, chunk_size)`, select valid positions in stable clip, time and view order. Split their indices into groups of at most 32 images. For the RGB branch use `lag=0`. For `encode_image_differences`, use `lag=2` sampled observations, equivalent to four native control ticks.
2. Inside the chunk function, select the pixels, convert to FP32 and normalize. RGB uses `(rgb / 255 − mean) / std`. The difference branch subtracts the earlier FP32 image from the later one and divides by `255 × std`. Encode with the shared ViT. Avoid materializing full floating-point image batches or caching detached tokens after the initial vision delay.
3. During the delay, run the encoder in eval mode under `no_grad()`. From zero-based batch 34 onward, wrap each trainable chunk in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` so backward can recompute activations and update the last eight blocks and final LayerNorm. Pass the chunk indices explicitly so recomputation selects the same pixels. Keep the early blocks frozen.
4. Restore the token order and masks for each path. Run view fusion, masked BatchNorm and VISReg outside activation checkpointing. This preserves batch statistics and the two full descriptor populations, and avoids repeating BatchNorm updates during backward. Never accumulate gradients over separate clip batches.

### Task execution

- Bind a fresh task process to one device with `CUDA_VISIBLE_DEVICES` before CUDA initialization. For example, `CUDA_VISIBLE_DEVICES=2` exposes physical GPU 2 as `cuda:0` in that process. The simulator runs in the existing host subprocess.
- Keep the task dataset in memory. Call `train_one(ds, task, seed, pilot=False)` once for each scored seed. The loader uses `clip_loader(ds, task, cfg, rank=0, world_size=1)`. Recreate the model, optimizer, schedule and sampler for every seed.
- Keep diagnostic and full runs in separate directories. Save the resolved config and final checkpoint for each run. Log peak allocated and reserved memory, throughput and the largest valid image counts. A full batch is an upper bound on work. Verify actual memory use on the target hardware.

## 6. Closed-loop inference

Reuse the [official v20 reset and step loop](https://github.com/WayneJin0918/LatentLab/blob/a0e4c3281db65e4b98ec14736c8d3da845a7b4ac/scripts/repro/run_v20_lewam_and_lewm_sft_addon.py#L189-L226). Only substitute JAM's policy call. Use `model.eval()`, frozen parameters or inference mode and the selected online weights.

```python
sid = ep % 4 if task == "panda_bifurcate_antonym" else 0
official_prompt = prompt(task, sid, unseen=ood)
best_progress = 0.0
history = settings.make_history(cache_mode="rebuild")  # new for each episode
text, mask = model.encode_instruction([official_prompt], device=device)
av, wr, _ = client.reset(is_ood=ood, seed=seed * 100 + ep * 13, subtask_id=sid)
for tick in range(0, max_steps, 2):
    z = encode_current_pair(av, wr)  # [1,1,384]
    history.append(z, step=tick)
    pred = history.predict(model.predictor, text_tokens=text, text_mask=mask)
    cmd = predict_native_actions(
        model,
        pred["state_h"][:, -1],
        z[:, -1],
        settings,
        text_tokens=text,
        text_mask=mask,
        plan_horizon=4,
    )
    issued = native_commands(cmd[0, :2].float().cpu().numpy(), task)
    av, wr, _, done, success, hazard, progress = client.step_chunk(issued)
    best_progress = max(best_progress, progress)
    if done:
        break
```

- Make a native 4-step prediction at ticks 0, 2, 4, … and send only the first two commands as contiguous float32 `[2,D]`. The last two are discarded. Use exact task limits from the host. Stop immediately on `done` and score the explicit success flag.
- Pass actual control ticks to [JAM history](https://github.com/Mengmouxu/JAM/blob/ac0b960aee6094338eafd2398bc810e922ea742d/jam/inference.py#L120-L240). Each returned image pair is 0.10 s apart, even though the native clock is 0.05 s. Keep at most 14 real observations. Start empty after reset. Rebuild history if instructions or model weights change.
- Build the predictor and actor with horizon 4 from initialization. Set the runtime argument `plan_horizon=4` for full native decoding. Never use unexecuted commands as actual history, invent intermediate images or add a LIBERO reset warmup.

## 7. Automatic checks and scored runs

The diagnostic uses the same configuration and training code as the scored run. The task runner can proceed automatically once the checks pass.

### A. Small deterministic checks

| Check | Expected evidence |
|---|---|
| Episode tail | With L = 20 and local start 17, only frames 17 and 19 exist. There is one World target and no Policy target. No row comes from the next episode. |
| Full clip | A 31-frame span yields 16 observed frames, 15 World and 14 Policy anchors. A batch of this clip plus the short tail above yields counts 16 and 14. |
| Command transport | A synthetic dual command `[.1,.2,.3,-1,-.4,-.5,-.6,1]` preserves channel order and opposite gripper signs. Wipe maps `[.1,.2,.3,.8]` to `[.1,.2,.3,0]`. A Wipe-only backward has zero gripper-row gradient. |
| Causal Policy | In eval mode, hold text and observed prefix fixed. Modify later RGB and all action labels while keeping masks fixed. The current Policy action must remain unchanged. The World loss may change. |
| Online parity | Replay the same observed prefix through the cache. Compare the full decoded chunk to the denormalized teacher-path output at that anchor before clipping. Verify strict save/reload parity separately. |
| Visual update | Inspect gradients and parameter changes in the last 8 blocks and final norm after positive LR. Earlier blocks and SigLIP must stay fixed. Text projection, aggregators and the motion MLP should receive gradients. |

The companion includes `review_prefix` to check causal independence and online parity using JAM's actual `compute_losses` and `predict_native_actions` paths. Run on a disposable FP32 eval copy, outside AMP, using a batch whose first clip is fully valid. The helper changes the modules to eval mode.

```python
# Use one episode with at least 31 rows for this full-window test.
loader = clip_loader(ds, task, cfg, rank=0, world_size=1)
e = next(i for i, length in enumerate(ds["ep_ln"]) if length >= 31)
batch = device_batch(collate_seq([loader.dataset[(0, e, 0)]]), device)
max_abs_error = review_prefix(eval_model, eval_state_regularizer, batch, cfg, j=2)
```

If a task has no complete 31-row clip, use another task or a synthetic fixture for this full-window check. Keep all eligible real windows for training. Do not extend trajectories by repeating terminal frames.

### B. Automatic 60-batch diagnostic

Use `panda_se3_perturb` with seed 42 and `train_one(ds, task, seed, pilot=True)`. Limit the outer training loop to 60 batches while retaining the **540-batch schedule**. Keep the original delay, warmup and decay. Record applied learning rates before stepping each scheduler.

| Zero-based batch | Expected behavior |
|---|---|
| 0–33 | Both image paths use the temporarily frozen backbone. The aggregators and text projection can train. |
| 34 | The last eight vision blocks and final LayerNorm participate in backward. The applied vision learning rate is still zero. |
| 35 | The vision learning rate is positive. Assert that a trainable vision parameter changes. |
| 51 | The vision learning rate reaches its scheduled peak. |
| 59 | The diagnostic ends after 60 batches. Keep its logs and checkpoint separate from the scored runs. |

Keep `config.yaml`, `pilot_meta.json` and `pilot.jsonl` in the diagnostic output directory. Record the adapter commit and backbone revisions in the host run manifest. The pseudocode logs per-batch losses, valid anchors, VISReg counts, applied learning rates, memory peaks and gradients and parameter deltas for selected vision parameters. Use explicit runtime checks in the port if Python assertions are disabled. A nonfinite loss, a failed update check or an incomplete pilot stops the sweep.

The host implements the separate reload and rollout checks. Load the online checkpoint strictly, run `review_prefix` on one complete clip, then run one episode. Check that observation ticks start at zero and advance by two, actions have shape `[1,4,D]`, and issued commands have shape `[2,D]`. Verify that reset clears the history. Store the checks and any deviations alongside the pilot log. Proceed automatically when the implementation checks pass. The diagnostic episode does not need to solve the task.

### C. Scored runs

Start fresh from the generic backbones. Evaluate 10 tasks × 3 seeds (`42`, `123`, `2026`), with 12 Clean and 8 OOD episodes per task and seed, for 600 closed-loop episodes. Exclude the diagnostic from the scores. Retain the raw logs and [benchmark PR disclosures](https://github.com/WayneJin0918/LatentLab/blob/a0e4c3281db65e4b98ec14736c8d3da845a7b4ac/.github/PULL_REQUEST_TEMPLATE.md#L9-L19).
