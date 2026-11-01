"""Memory-preserving two-pass loss measurement and weighted backward."""
import copy, gc, json, math, random, statistics, time
from pathlib import Path
import numpy as np
import torch
from gradnorm import (
    AUXILIARY_COEFFICIENTS,
    AUXILIARY_NAMES,
    GRADNORM_ALPHA,
    GRADNORM_LEARNING_RATE,
    PROBE_REINS_LAYER,
    PROBE_LOSS_SCALE,
    GradNorm,
    shared_reins_gradients,
)
from pilot_components import refinement_loss, mim_loss
from pilot_loss import (
    M2F_COMPONENT_COEFFICIENTS,
    M2F_FIXED_COEFFICIENT,
    mask2former_loss,
)
from execution_config import (
    FIXED_EXECUTION_CONFIG,
    validate_execution,
    require_same_execution,
    require_effective_batch,
)
from training_schedule import DEFAULT_PROTOTYPE_THRESHOLD, require_same_schedule
from prototype_streaming import prototype_summary, prototype_micro_gradient


def fastest_candidate(candidates):
    safe = [
        r for r in candidates
        if r.get('memory_headroom_passed') and r.get('images_per_second', 0) > 0
    ]
    if not safe:
        raise RuntimeError('No safe GradNorm execution configuration passed autotune')
    return max(
        safe,
        key=lambda r: (
            r['images_per_second'],
            -r['peak_allocated_bytes'],
        ),
    )


def install(rt, log_path, resume_execution=None, training_schedule=None,
            resume_schedule=None):
    balancer = GradNorm('cuda:0' if torch.cuda.is_available() else 'cpu')
    old_write, old_load = rt.write_checkpoint, rt.load_checkpoint
    schedule = training_schedule

    def set_training_schedule(value):
        nonlocal schedule
        if schedule is not None and schedule != value:
            raise ValueError("GradNorm training schedule was already configured differently")
        schedule = value
        if resume_schedule is not None:
            require_same_schedule(resume_schedule, schedule)

    rt.configure_training_schedule = set_training_schedule

    def write(path, model, optimizer, scheduler, scaler, progress, run_id,
              python_rng, metadata=None):
        if schedule is None:
            raise ValueError("Cannot checkpoint before the training schedule is resolved")
        checkpoint_metadata = {
            "execution": validate_execution(selection),
            "training_schedule": schedule,
            "loss_strategy": "fixed_m2f_gradnorm_auxiliary_v1",
        }
        if metadata is not None:
            require_same_execution(metadata.get("execution"), selection)
            require_same_schedule(metadata.get("training_schedule"), schedule)
            checkpoint_metadata.update({key: metadata[key]
                                        for key in ("scenario", "seed", "effective_batch",
                                                    "microbatch", "accumulation_steps")
                                        if key in metadata})
        def packed_rng():
            state = python_rng()
            state['gradnorm'] = {
                'module': balancer.state_dict(),
                'optimizer': balancer.optimizer.state_dict(),
                'execution': validate_execution(selection),
                'training_schedule': schedule,
                'loss_strategy': "fixed_m2f_gradnorm_auxiliary_v1",
            }
            return state

        old_write(path, model, optimizer, scheduler, scaler, progress, run_id,
                  packed_rng, metadata=checkpoint_metadata)

    def load(path, model, optimizer, scheduler, scaler, restore_rng,
             expected_metadata=None):
        if schedule is None:
            raise ValueError("Cannot resume before the training schedule is resolved")
        if expected_metadata is not None:
            require_same_execution(expected_metadata.get("execution"), selection)
            require_same_schedule(expected_metadata.get("training_schedule"), schedule)
        def restore(state):
            saved = state.get('gradnorm')
            if saved is None:
                raise ValueError('Cannot resume fixed-weight pilot as GradNorm training')
            if saved.get("loss_strategy") != "fixed_m2f_gradnorm_auxiliary_v1":
                raise ValueError("Checkpoint uses an incompatible GradNorm loss strategy")
            require_same_execution(saved.get('execution'), selection)
            require_same_schedule(saved.get('training_schedule'), schedule)
            balancer.load_state_dict(saved['module'])
            balancer.optimizer.load_state_dict(saved['optimizer'])
            restore_rng(state)

        return old_load(
            path, model, optimizer, scheduler, scaler, restore,
            expected_metadata={
                "execution": validate_execution(selection),
                "training_schedule": schedule,
                "loss_strategy": "fixed_m2f_gradnorm_auxiliary_v1",
                **({key: expected_metadata[key]
                    for key in ("scenario", "seed", "effective_batch", "microbatch",
                                "accumulation_steps") if key in expected_metadata}
                   if expected_metadata is not None else {}),
            },
        )

    rt.write_checkpoint, rt.load_checkpoint = write, load
    benchmarking = False
    selection = None

    def step(
        model,
        batch,
        optimizer,
        scaler,
        iteration,
        proto_enabled,
        micro_size=1,
        audit_callback=None,
        prototype_threshold=None,
    ):
        if schedule is None and not benchmarking:
            raise ValueError("GradNorm training schedule was not configured")
        if selection is not None:
            require_effective_batch(batch, selection)
            if micro_size != selection['microbatch']:
                raise ValueError('train_step micro_size differs from selected physical microbatch')
            if model.gradient_checkpointing != selection['checkpointing']:
                raise ValueError('Model checkpointing differs from selected execution')
        model.train()

        active = batch['valid'].flatten(1).any(1).tolist()
        count = sum(active)
        size = len(active)

        # Physical microbatch no longer has to equal the effective batch and does
        # not have to be a power of two. The final microbatch may be smaller.
        if not isinstance(micro_size, int) or micro_size < 1 or micro_size > size:
            raise ValueError(
                f'Unsupported physical batch micro_size={micro_size} for effective batch {size}'
            )

        if not count:
            return {'skip_update': True, 'ignored_invalid_samples': size}, 0.0

        start_rng = rt._rng_state()
        step_index = iteration - 1
        threshold = (schedule["prototype_threshold_updates"]
                     if prototype_threshold is None and schedule is not None
                     else prototype_threshold)
        if threshold is None:
            threshold = DEFAULT_PROTOTYPE_THRESHOLD
        replay = (
            prototype_summary(model, batch, micro_size, rt._rng_state)
            if proto_enabled and step_index >= threshold
            else None
        )

        probe_parameters = (
            model.reins.learnable_tokens_a[PROBE_REINS_LAYER],
            model.reins.learnable_tokens_b[PROBE_REINS_LAYER],
        )
        gradients = {
            name: [torch.zeros_like(parameter, dtype=torch.float32)
                   for parameter in probe_parameters]
            for name in AUXILIARY_NAMES
        }
        probe_events = {
            name: {"none": False, "nonfinite": False, "any_nonzero_micro": False,
                   "evaluated": False}
            for name in AUXILIARY_NAMES
        }

        def collect_probe(name, loss, contribution=1.0):
            measured, diagnostic = shared_reins_gradients(
                loss, model.reins, return_diagnostics=True)
            event = probe_events[name]
            event["evaluated"] = True
            event["none"] |= diagnostic["none"]
            event["nonfinite"] |= diagnostic["nonfinite"]
            event["any_nonzero_micro"] |= bool(diagnostic["scaled_norm"])
            if not diagnostic["nonfinite"]:
                for total, gradient in zip(gradients[name], measured):
                    total.add_(gradient, alpha=contribution)
        raw_losses = {name: 0.0 for name in AUXILIARY_NAMES}
        raw_m2f = 0.0
        detail = {}

        def main(micro, index):
            if replay is not None:
                rt._restore_rng(replay["states"][index // micro_size])

            with torch.autocast('cuda', dtype=torch.float16):
                output = model.forward_main(
                    micro['rgb'], micro['spec'], micro['label']
                )

            selected = [
                i for i in range(len(micro['rgb']))
                if active[index + i]
            ]
            parts = {}
            refs = []

            for i in selected:
                item = mask2former_loss(
                    model.decode_head,
                    [x[i:i + 1].float() for x in output['cls_predictions']],
                    [x[i:i + 1].float() for x in output['mask_predictions']],
                    micro['label'][i:i + 1],
                )
                for key, value in item.items():
                    parts[key] = parts.get(key, 0) + value / len(selected)

                refs.append(
                    refinement_loss(
                        output['refined_logits'][i:i + 1].float(),
                        micro['label'][i:i + 1],
                    )
                )

            ref = torch.stack(refs).mean()
            if replay is not None:
                proto_gradient = prototype_micro_gradient(
                    output['mask_features'], micro['label'], micro['domain'],
                    replay['weights'],
                )
                proto_surrogate = (
                    output['mask_features'].float() * proto_gradient
                ).sum() * AUXILIARY_COEFFICIENTS["proto"]
                del proto_gradient
            else:
                proto_surrogate = ref * 0.0
            return parts['m2f/total'], ref, proto_surrogate, parts

        def auxiliary_loss(micro, index):
            with torch.autocast('cuda', dtype=torch.float16):
                reconstructed, mask = model.forward_mim(micro['rgb'])

            values = [
                mim_loss(
                    reconstructed[i:i + 1].float(),
                    micro['mim_target'][i:i + 1],
                    None if mask is None else mask[i:i + 1],
                    micro['valid'][i:i + 1],
                )
                for i in range(len(micro['rgb']))
                if active[index + i]
            ]
            return torch.stack(values).mean()

        # Pass 1: measure auxiliary gradients only. M2F is fixed and is not
        # included in GradNorm's losses, probes, weights, or normalization.
        for index in range(0, size, micro_size):
            valid_count = sum(active[index:index + micro_size])
            if not valid_count:
                continue

            contribution = valid_count / count
            micro = {k: v[index:index + micro_size] for k, v in batch.items()}
            m2f_loss, ref_loss, proto_surrogate, parts = main(micro, index)
            raw_m2f += float(m2f_loss.detach()) * contribution
            raw_losses["ref"] += float(ref_loss.detach()) * contribution

            collect_probe("ref", AUXILIARY_COEFFICIENTS["ref"] * ref_loss,
                          contribution)
            if replay is not None:
                collect_probe("proto", proto_surrogate)

            for k, v in parts.items():
                detail[k] = detail.get(k, 0) + float(v.detach()) * contribution

            del m2f_loss, ref_loss, proto_surrogate, parts, v
            model._last_mask_features = None

            auxiliary = auxiliary_loss(micro, index)
            raw_losses["mim"] += float(auxiliary.detach()) * contribution
            collect_probe("mim", AUXILIARY_COEFFICIENTS["mim"] * auxiliary,
                          contribution)
            del auxiliary

        if replay is not None:
            raw_losses["proto"] = float(replay["loss"])

        norms = {}
        probe_diagnostics = {}
        for name, group in gradients.items():
            event = probe_events[name]
            flat = torch.cat([gradient.flatten() for gradient in group])
            norm = float(torch.linalg.vector_norm(flat))
            if event["nonfinite"]:
                norm = float("nan")
            norms[name] = norm
            probe_diagnostics[name] = {
                "none": event["none"], "nonfinite": event["nonfinite"],
                "scaled_norm": norm * PROBE_LOSS_SCALE if math.isfinite(norm) else None,
                "true_zero": event["evaluated"] and not event["none"]
                and not event["nonfinite"] and norm == 0
                and not event["any_nonzero_micro"],
                "cancelled": event["evaluated"] and norm == 0
                and event["any_nonzero_micro"],
            }
        scaled_losses = {
            name: AUXILIARY_COEFFICIENTS[name] * raw_losses[name]
            for name in AUXILIARY_NAMES
        }

        # Replay with identical stochastic choices and newly learned weights.
        rt._restore_rng(start_rng)
        w, record = balancer.update(
            [scaled_losses[name] for name in AUXILIARY_NAMES],
            [norms[name] for name in AUXILIARY_NAMES],
            step_index,
            [raw_losses[name] for name in AUXILIARY_NAMES],
            proto_enabled=proto_enabled,
            prototype_threshold=threshold,
            probe_diagnostics=probe_diagnostics,
        )
        optimizer.zero_grad(set_to_none=True)

        # Pass 2: fixed M2F plus GradNorm-weighted auxiliary objectives.
        for index in range(0, size, micro_size):
            valid_count = sum(active[index:index + micro_size])
            if not valid_count:
                continue

            contribution = valid_count / count
            micro = {k: v[index:index + micro_size] for k, v in batch.items()}
            m2f_loss, ref_loss, proto_surrogate, parts = main(micro, index)
            fixed_m2f = M2F_FIXED_COEFFICIENT * m2f_loss
            auxiliary_ref = (
                w[AUXILIARY_NAMES.index("ref")]
                * AUXILIARY_COEFFICIENTS["ref"]
                * ref_loss
            )
            total_main = (fixed_m2f + auxiliary_ref) * contribution
            if replay is not None:
                total_main = total_main + (
                    w[AUXILIARY_NAMES.index("proto")] * proto_surrogate
                )
            scaler.scale(total_main).backward()
            del m2f_loss, ref_loss, proto_surrogate, parts, total_main
            model._last_mask_features = None

            auxiliary = auxiliary_loss(micro, index)
            scaler.scale(
                w[AUXILIARY_NAMES.index("mim")]
                * AUXILIARY_COEFFICIENTS["mim"]
                * auxiliary
                * contribution
            ).backward()
            del auxiliary

        scaler.unscale_(optimizer)
        norm = float(
            sum(
                p.grad.float().square().sum()
                for p in model.parameters()
                if p.grad is not None
            ).sqrt()
        )

        if not math.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            raise FloatingPointError(
                'GradNorm step had nonfinite model gradients; '
                'resume last checkpoint, inspect loss log'
            )

        if audit_callback:
            audit_callback(model, iteration)

        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() < old_scale:
            raise FloatingPointError(
                'AMP skipped GradNorm model update; stop before advancing scheduler'
            )

        fixed_m2f_contribution = M2F_FIXED_COEFFICIENT * raw_m2f
        auxiliary_contribution = sum(record["weighted_losses"].values())
        total_loss = fixed_m2f_contribution + auxiliary_contribution
        record.update({
            "m2f_raw_loss": raw_m2f,
            "m2f_fixed_coefficient": M2F_FIXED_COEFFICIENT,
            "m2f_component_coefficients": dict(M2F_COMPONENT_COEFFICIENTS),
            "m2f_fixed_contribution": fixed_m2f_contribution,
            "auxiliary_coefficients": dict(AUXILIARY_COEFFICIENTS),
            "auxiliary_weighted_contribution": auxiliary_contribution,
            "total_loss": total_loss,
            "probe_reins_layer": PROBE_REINS_LAYER,
            "gradnorm_alpha": GRADNORM_ALPHA,
            "gradnorm_learning_rate": GRADNORM_LEARNING_RATE,
        })
        detail.update({
            "m2f_raw": raw_m2f,
            "m2f_fixed_coefficient": M2F_FIXED_COEFFICIENT,
            "m2f_fixed_contribution": fixed_m2f_contribution,
            "ref": raw_losses["ref"],
            "mim": raw_losses["mim"],
            "proto": raw_losses["proto"],
            "auxiliary_weighted_contribution": auxiliary_contribution,
            "total": total_loss,
            "ignored_invalid_samples": size - count,
        })
        if benchmarking:
            return detail, norm

        with open(log_path, 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')

        try:
            import wandb

            if wandb.run is not None:
                payload = {
                    f'gradnorm/{group}/{name}': value
                    for group in (
                        'raw_losses',
                        'weights',
                        'stored_weights',
                        'applied_weights',
                        'gradient_norms',
                        'weighted_losses',
                        'task_loss_valid',
                        'probe_valid',
                        'probe_none',
                        'probe_nonfinite',
                        'probe_scaled_norm',
                        'probe_unscaled_norm',
                        'probe_true_zero',
                        'probe_cancelled',
                        'fallback_used',
                        'fresh_update',
                    )
                    for name, value in record[group].items()
                    if value is not None
                }
                payload.update(
                    {
                        'gradnorm/mean_gradient_norm': record['mean_gradient_norm'],
                        'gradnorm/proto_active': int(record['proto_active']),
                        'gradnorm/proto_valid': int(record['proto_valid']),
                        'gradnorm/zero_based_step': record['step'],
                        'gradnorm/active_weight_sum': record['active_weight_sum'],
                        'gradnorm/probe_reins_layer': PROBE_REINS_LAYER,
                        'gradnorm/alpha': GRADNORM_ALPHA,
                        'gradnorm/learning_rate': GRADNORM_LEARNING_RATE,
                        'gradnorm/probe_loss_scale': PROBE_LOSS_SCALE,
                        'gradnorm/normalization_capped': int(record['normalization_capped']),
                        'loss/raw/m2f': raw_m2f,
                        'loss/fixed_coefficients/m2f': M2F_FIXED_COEFFICIENT,
                        **{
                            f'loss/fixed_coefficients/m2f_{name}': coefficient
                            for name, coefficient in M2F_COMPONENT_COEFFICIENTS.items()
                        },
                        'loss/contributions/m2f_fixed': fixed_m2f_contribution,
                        'loss/contributions/auxiliary_weighted': auxiliary_contribution,
                        'loss/total': total_loss,
                        'train/iteration': iteration,
                    }
                )
                for name, coefficient in AUXILIARY_COEFFICIENTS.items():
                    payload[f'loss/raw/{name}'] = raw_losses[name]
                    payload[f'loss/fixed_coefficients/{name}'] = coefficient
                payload['loss/contributions/m2f_cls'] = M2F_FIXED_COEFFICIENT * detail.get('m2f/cls', 0.0)
                payload['loss/contributions/m2f_mask'] = M2F_FIXED_COEFFICIENT * detail.get('m2f/mask', 0.0)
                payload['loss/contributions/m2f_dice'] = M2F_FIXED_COEFFICIENT * detail.get('m2f/dice', 0.0)
                wandb.run.log(payload, step=iteration, commit=False)
        except Exception as exc:
            print(
                'W&B GradNorm logging unavailable; local JSONL retained:',
                type(exc).__name__,
            )

        return detail, norm

    rt.train_step = step

    def execution(model, batch, proto):
        nonlocal selection
        fixed = {
            **FIXED_EXECUTION_CONFIG,
        }
        if selection is None:
            selection = validate_execution(fixed)
            if resume_execution is not None:
                require_same_execution(resume_execution, selection)
            print(f"FIXED EXECUTION: effective_batch={selection['effective_batch']} "
                  f"microbatch={selection['microbatch']} checkpointing={selection['checkpointing']}", flush=True)
            report = {
                'effective_batch': selection['effective_batch'],
                'selected': selection,
                'trials': [],
                'search_order': [],
                'checkpoint_modes': [],
                'policy': 'autotune disabled; fixed from prior benchmark',
                'note': 'Explicit EB8 GradNorm ablation; production fixed objective selects microbatch on RTX 4090.',
            }
            (Path(log_path).parent / 'execution_autotune.json').write_text(
                json.dumps(report, indent=2)
            )
        require_effective_batch(batch, selection)
        model.gradient_checkpointing = selection['checkpointing']
        return copy.deepcopy(selection)

    rt.choose_execution_config = execution
    return balancer
