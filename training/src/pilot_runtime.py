"""Single-seed TreeFinder East-to-West pilot orchestration.

Architecture/training source: Kiến trúc chi tiết DG cây chết v2, §10–12,
pp.37–47. The existing notebook supplies geographic splits and global_metrics.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from pilot_components import mim_loss, prototype_loss, refinement_loss
from pilot_loss import (
    FIXED_AUXILIARY_COEFFICIENTS as AUXILIARY_COEFFICIENTS,
    FIXED_LOSS_STRATEGY,
    M2F_COMPONENT_COEFFICIENTS,
    M2F_FIXED_COEFFICIENT,
    mask2former_loss,
)
from execution_config import validate_execution, require_effective_batch, require_same_execution
from training_schedule import (
    DEFAULT_PROTOTYPE_THRESHOLD,
    POLY_POWER,
    AMP_GROWTH_INTERVAL,
    print_training_schedule,
    require_same_schedule,
    resolve_training_schedule,
)


def parameters_by_component(model):
    out = {}
    for name in ("backbone", "reins", "spectral", "injectors", "skip",
                 "decode_head", "refine", "mim_head"):
        module = getattr(model, name, None)
        if module is None:
            out[name] = {"total": 0, "trainable": 0, "frozen": 0, "active": False}
            continue
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        out[name] = {"total": total, "trainable": trainable,
                     "frozen": total - trainable, "active": True}
    return out


def assert_parameter_policy(model):
    report = parameters_by_component(model)
    assert report["backbone"]["trainable"] == 0
    for name, counts in report.items():
        if name != "backbone" and counts.get("active", True):
            assert counts["trainable"] > 0, name
    print("Parameter counts:", json.dumps(report, indent=2))
    return report


def build_optimizer(model):
    # PDF §12.6 and named CrossEarth optimizer exclusions.
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lower = name.lower()
        excluded = (parameter.ndim == 1 or "norm" in lower or
                    "query_embed" in lower or "level_embed" in lower or
                    "learnable_tokens" in lower or "reins.scale" in lower or
                    lower.endswith(".gamma"))
        (no_decay if excluded else decay).append(parameter)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": 0.05},
        {"params": no_decay, "weight_decay": 0.0}],
        lr=1e-4, betas=(0.9, 0.999), eps=1e-8)


def build_scheduler(optimizer, budget, warmup_steps, power=POLY_POWER):
    warmup_steps = min(warmup_steps, max(0, budget - 1))
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0., 1 - (step - warmup_steps) / max(1, budget - warmup_steps)) ** power
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def build_grad_scaler(growth_interval=AMP_GROWTH_INTERVAL):
    # Ten Mask2Former supervision layers can overflow the default initial
    # 65536x FP16 loss scale before any optimizer update. Start conservatively;
    # GradScaler still increases the scale after sustained finite updates.
    return torch.cuda.amp.GradScaler(init_scale=256.0, growth_interval=growth_interval)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def one_loss(model, batch, iteration, prototype_enabled, proto_bridge=None,
             include_mim=True, prototype_threshold=DEFAULT_PROTOTYPE_THRESHOLD):
    rgb, spec, label = (batch[k] for k in ("rgb", "spec", "label"))
    use_c1_refine = getattr(model, "use_c1_refine", True)
    use_mim = include_mim and getattr(model, "use_mim", True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model.forward_main(rgb, spec, label)
        if use_mim:
            reconstructed, pixel_mask = model.forward_mim(rgb)
    m2f = mask2former_loss(model.decode_head,
                            [x.float() for x in output["cls_predictions"]],
                            [x.float() for x in output["mask_predictions"]], label)
    ref = (refinement_loss(output["refined_logits"].float(), label)
           if use_c1_refine else m2f["m2f/total"].new_zeros(()))
    mim = (mim_loss(reconstructed.float(), batch["mim_target"], pixel_mask,
                    batch["valid"]) if use_mim else ref.new_zeros(()))
    fixed_m2f = M2F_FIXED_COEFFICIENT * m2f["m2f/total"]
    auxiliary_ref = (AUXILIARY_COEFFICIENTS["ref"] * ref) if use_c1_refine else ref.new_zeros(())
    auxiliary_mim = (AUXILIARY_COEFFICIENTS["mim"] * mim) if use_mim else ref.new_zeros(())
    total = fixed_m2f + auxiliary_ref + auxiliary_mim
    proto_value = 0.
    proto_contribution = ref.new_zeros(())
    if prototype_enabled and iteration - 1 >= prototype_threshold:
        if proto_bridge is None:
            proto = prototype_loss(output["mask_features"].float(),
                                   label, batch["domain"])
            proto_contribution = AUXILIARY_COEFFICIENTS["proto"] * proto
            total = total + proto_contribution
            proto_value = float(proto.detach())
        else:
            if isinstance(proto_bridge, dict):
                from prototype_streaming import prototype_micro_gradient
                grad = prototype_micro_gradient(
                    output["mask_features"], label, batch["domain"],
                    proto_bridge["weights"])
            else:
                reference, grad = proto_bridge
                discrepancy = (output["mask_features"].float().detach() - reference).abs().max()
                if discrepancy > 1e-3:
                    raise RuntimeError("Prototype replay changed mask features")
            proto_contribution = AUXILIARY_COEFFICIENTS["proto"] * (
                output["mask_features"].float() * grad
            ).sum()
            if isinstance(proto_bridge, dict):
                proto_bridge["surrogate"] = proto_contribution
            total = total + proto_contribution
    metrics = {k: float(v.detach()) for k, v in m2f.items() if k in (
        "m2f/cls", "m2f/mask", "m2f/dice", "m2f/total")}
    metrics.update({
        "ref": float(ref.detach()),
        "mim": float(mim.detach()),
        "proto": proto_value,
        "m2f_raw": float(m2f["m2f/total"].detach()),
        "m2f_fixed_coefficient": M2F_FIXED_COEFFICIENT,
        "m2f_fixed_contribution": float(fixed_m2f.detach()),
        "auxiliary_weighted_contribution": float(
            (auxiliary_ref + auxiliary_mim + proto_contribution).detach()
        ),
        "total": float(total.detach()),
    })
    return total, metrics, output


def _rng_state():
    return (torch.get_rng_state(), torch.cuda.get_rng_state())


def _restore_rng(state):
    torch.set_rng_state(state[0]); torch.cuda.set_rng_state(state[1])


def prototype_replay_preflight(model, batch, prototype_threshold):
    """Exercise the configured prototype path before a long training run."""
    from prototype_streaming import prototype_summary, prototype_micro_gradient
    saved_rng = _rng_state()
    model.train()
    try:
        replay = prototype_summary(model, batch, 1, _rng_state)
        if not torch.isfinite(replay["loss"]):
            raise FloatingPointError("Nonfinite prototype replay before training")
        valid_indices = batch["valid"].flatten(1).any(1).nonzero(as_tuple=False).flatten()
        if len(valid_indices) == 0:
            raise ValueError("Prototype preflight requires a valid East sample")
        index = int(valid_indices[0])
        _restore_rng(replay["states"][index])
        micro = {key: value[index:index + 1] for key, value in batch.items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            reference = model.forward_main(
                micro["rgb"], micro["spec"], micro["label"]
            )["mask_features"].float().detach()
        gradients = prototype_micro_gradient(
            reference, micro["label"], micro["domain"], replay["weights"])
        if not torch.isfinite(gradients).all():
            raise FloatingPointError("Nonfinite prototype replay before training")
        _restore_rng(replay["states"][index])
        loss, _, output = one_loss(
            model, micro, prototype_threshold + 1, True,
            (reference, gradients),
            include_mim=False, prototype_threshold=prototype_threshold)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite prototype bridge before training")
        del loss, output
        print("Prototype replay preflight passed", flush=True)
    finally:
        _restore_rng(saved_rng)
        model._last_mask_features = None


def _train_step_once(model, batch, optimizer, scaler, iteration, proto_enabled,
                     micro_size=1, audit_callback=None,
                     prototype_threshold=DEFAULT_PROTOTYPE_THRESHOLD):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch_size = len(batch["rgb"])
    valid_images = batch["valid"].flatten(1).any(1)
    active_count = int(valid_images.sum())
    if active_count == 0:
        # The sampler position is still consumed, but an all-ignored batch
        # must not trigger an optimizer/weight-decay or scheduler update.
        return {"skip_update": True, "ignored_invalid_samples": batch_size}, 0.0
    replay = None
    if proto_enabled and iteration - 1 >= prototype_threshold:
        from prototype_streaming import prototype_summary
        replay = prototype_summary(model, batch, micro_size, _rng_state)
    aggregated = {}
    for start in range(0, batch_size, micro_size):
        micro = {k: v[start:start + micro_size] for k, v in batch.items()}
        active_in_micro = int(valid_images[start:start + micro_size].sum())
        if active_in_micro == 0:
            continue
        contribution = active_in_micro / active_count
        bridge = None
        if replay is not None:
            _restore_rng(replay["states"][start // micro_size])
            bridge = {"weights": replay["weights"]}
        loss, parts, output = one_loss(model, micro, iteration, proto_enabled,
                                       bridge, include_mim=False,
                                       prototype_threshold=prototype_threshold)
        # Ignore all-invalid samples in the effective-batch mean. Prototype
        # gradient was computed over the full valid-pixel batch and is not divided.
        if bridge is None:
            scaled_loss = loss * contribution
        else:
            surrogate = bridge["surrogate"]
            scaled_loss = (loss - surrogate) * contribution + surrogate
        if not torch.isfinite(scaled_loss):
            raise FloatingPointError(f"Nonfinite loss at iteration {iteration}: {parts}")
        scaler.scale(scaled_loss).backward()
        del output, loss, scaled_loss
        model._last_mask_features = None
        if getattr(model, "use_mim", True):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                reconstructed, pixel_mask = model.forward_mim(micro["rgb"])
            auxiliary = mim_loss(reconstructed.float(), micro["mim_target"],
                                 pixel_mask, micro["valid"])
            if not torch.isfinite(auxiliary):
                raise FloatingPointError(f"Nonfinite MIM loss at iteration {iteration}")
            scaler.scale(
                AUXILIARY_COEFFICIENTS["mim"] * auxiliary * contribution
            ).backward()
            parts["mim"] = float(auxiliary.detach())
        else:
            parts["mim"] = 0.0
        for key, value in parts.items():
            aggregated[key] = aggregated.get(key, 0.) + value * contribution
    scaler.unscale_(optimizer)
    squared = torch.zeros((), device=batch["rgb"].device)
    for parameter in model.parameters():
        if parameter.grad is not None:
            squared += parameter.grad.detach().float().square().sum()
    grad_norm = float(squared.sqrt())
    if not math.isfinite(grad_norm):
        old_scale = scaler.get_scale()
        scaler.step(optimizer)  # GradScaler skips the update with nonfinite grads.
        scaler.update()
        raise FloatingPointError(
            f"AMP overflow at iteration {iteration}: scale {old_scale} "
            f"-> {scaler.get_scale()}")
    if audit_callback is not None:
        audit_callback(model, iteration)
    scaler.step(optimizer)
    old_scale = scaler.get_scale()
    scaler.update()
    if scaler.get_scale() < old_scale:
        raise FloatingPointError(f"AMP skipped optimizer step {iteration}")
    if replay is not None:
        aggregated["proto"] = float(replay["loss"])
    aggregated["proto_active"] = int(replay is not None)
    aggregated["proto_valid"] = int(replay is not None and bool(replay["weights"]))
    aggregated["m2f_raw"] = aggregated["m2f/total"]
    aggregated["m2f_fixed_coefficient"] = M2F_FIXED_COEFFICIENT
    aggregated["m2f_fixed_contribution"] = (
        M2F_FIXED_COEFFICIENT * aggregated["m2f_raw"]
    )
    aggregated["auxiliary_weighted_contribution"] = (
        AUXILIARY_COEFFICIENTS["ref"] * aggregated["ref"]
        + AUXILIARY_COEFFICIENTS["mim"] * aggregated["mim"]
        + (
            AUXILIARY_COEFFICIENTS["proto"] * aggregated["proto"]
            if proto_enabled and iteration - 1 >= prototype_threshold
            else 0.0
        )
    )
    for name, coefficient in AUXILIARY_COEFFICIENTS.items():
        aggregated[f"{name}_fixed_coefficient"] = coefficient
        aggregated[f"{name}_fixed_contribution"] = (
            coefficient * aggregated[name]
            if name != "proto" or replay is not None else 0.0
        )
    aggregated["total"] = (
        aggregated["m2f_fixed_contribution"]
        + aggregated["auxiliary_weighted_contribution"]
    )
    aggregated["ignored_invalid_samples"] = batch_size - active_count
    return aggregated, grad_norm


def train_step(model, batch, optimizer, scaler, iteration, proto_enabled,
               micro_size=1, audit_callback=None,
               prototype_threshold=DEFAULT_PROTOTYPE_THRESHOLD):
    """Retry the same effective batch if FP16 loss scaling overflows."""
    for attempt in range(9):
        rng = _rng_state()
        try:
            return _train_step_once(model, batch, optimizer, scaler, iteration,
                                    proto_enabled, micro_size, audit_callback,
                                    prototype_threshold)
        except FloatingPointError as exc:
            if not str(exc).startswith(("AMP overflow", "AMP skipped optimizer step")):
                raise
            if attempt == 8 or scaler.get_scale() < 1.0:
                raise FloatingPointError(
                    f"Nonfinite gradients persist at iteration {iteration} "
                    f"after AMP scale reduction to {scaler.get_scale()}") from exc
            print(f"AMP overflow at iteration {iteration}; retrying the same "
                  f"batch at scale {scaler.get_scale()}", flush=True)
            _restore_rng(rng)


def choose_execution_config(model, batch, proto_enabled):
    """Time no-update steps across microbatch and activation recomputation."""
    saved_rng = _rng_state()
    original_checkpointing = model.gradient_checkpointing
    candidates = {}
    try:
        for checkpointing, size in ((mode, batch_size)
                                    for mode in (True, False)
                                    for batch_size in (1, 2, 4, 8)):
            model.gradient_checkpointing = checkpointing
            trial_optimizer = torch.optim.SGD(
                (p for p in model.parameters() if p.requires_grad), lr=0.0)
            trial_scaler = build_grad_scaler()
            _restore_rng(saved_rng)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(batch["rgb"].device)
            torch.cuda.synchronize(batch["rgb"].device)
            started = time.monotonic()
            try:
                # Exercise the later prototype path too; SGD(lr=0) leaves
                # model weights and the real AdamW optimizer untouched.
                train_step(model, batch, trial_optimizer, trial_scaler,
                           DEFAULT_PROTOTYPE_THRESHOLD + 1 if proto_enabled else 1,
                           proto_enabled, size)
                torch.cuda.synchronize(batch["rgb"].device)
                elapsed = time.monotonic() - started
                peak = torch.cuda.max_memory_allocated(batch["rgb"].device)
                candidates[(checkpointing, size)] = elapsed
                print(f"Execution trial micro={size} checkpointing={checkpointing}: "
                      f"{elapsed:.2f}s, "
                      f"peak VRAM {peak / 1e9:.2f} GB", flush=True)
            except torch.cuda.OutOfMemoryError:
                if (checkpointing, size) == (True, 1):
                    raise
                print(f"Execution trial micro={size} checkpointing={checkpointing}: "
                      "out of GPU memory", flush=True)
            except FloatingPointError as exc:
                if (checkpointing, size) == (True, 1):
                    raise
                print(f"Execution trial micro={size} checkpointing={checkpointing}: "
                      "numerical failure "
                      f"{str(exc)[:120]}", flush=True)
            finally:
                trial_optimizer.zero_grad(set_to_none=True)
                model._last_mask_features = None
                del trial_optimizer, trial_scaler
                torch.cuda.empty_cache()
    finally:
        _restore_rng(saved_rng)
        model.gradient_checkpointing = original_checkpointing
    if not candidates:
        raise RuntimeError("No execution configuration passed the real-batch trial")
    fastest = min(candidates, key=candidates.get)
    # A marginal timing difference is not enough to justify changing the
    # established microbatch-one execution.
    chosen = fastest if candidates[fastest] < candidates[(True, 1)] * 0.95 else (True, 1)
    model.gradient_checkpointing = chosen[0]
    execution = validate_execution({'effective_batch': len(batch['rgb']),
                                   'microbatch': chosen[1], 'checkpointing': chosen[0],
                                   'policy': 'physical microbatch timing at fixed effective batch'})
    print('SELECTED EXECUTION', json.dumps(execution), flush=True)
    return execution


@torch.no_grad()
def validation_probabilities(model, loader, device, image_limit=4):
    model.eval()
    scores, labels = [], []
    images = []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            output = model.forward_main(batch["rgb"], batch["spec"])
        logits = F.interpolate(output["refined_logits"].float(),
                               size=(224, 224), mode="bilinear", align_corners=False)
        probs = logits.softmax(1)[:, 1].cpu().numpy()
        truth = batch["original_label"].cpu().numpy()
        valid = batch["original_valid"].cpu().numpy()
        for i in range(len(probs)):
            if not valid[i].any():
                continue
            valid_scores = probs[i][valid[i]]
            if not np.isfinite(valid_scores).all():
                raise FloatingPointError("Nonfinite probability on valid validation/test pixels")
            scores.append(valid_scores.astype(np.float32))
            labels.append((truth[i][valid[i]] == 1).astype(np.uint8))
            if len(images) < image_limit:
                rgb = batch["rgb"][i].cpu() * torch.tensor([58.395, 57.12, 57.375])[:, None, None]
                rgb += torch.tensor([123.675, 116.28, 103.53])[:, None, None]
                rgb = F.interpolate(rgb[None], size=(224, 224), mode="bilinear",
                                    align_corners=False)[0].clamp(0, 255).byte()
                images.append((rgb.permute(1, 2, 0).numpy(), truth[i], probs[i]))
    if not scores:
        raise ValueError("No valid pixels in the requested validation/test split")
    return np.concatenate(scores), np.concatenate(labels), images


@torch.no_grad()
def evaluate_fixed_threshold(model, loader, device, threshold, global_metrics):
    """Evaluate held-out West exactly, without retaining pixel arrays in RAM."""
    model.eval()
    counts = torch.zeros(4, dtype=torch.int64, device=device)
    valid_pixels = torch.zeros((), dtype=torch.int64, device=device)
    for raw in loader:
        batch = to_device(raw, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            output = model.forward_main(batch["rgb"], batch["spec"])
        logits = F.interpolate(output["refined_logits"].float(),
                               size=(224, 224), mode="bilinear", align_corners=False)
        probability = logits.softmax(1)[:, 1]
        valid = batch["original_valid"]
        if not torch.isfinite(probability[valid]).all():
            raise FloatingPointError("Nonfinite probability on valid West pixels")
        prediction = probability >= threshold
        truth = batch["original_label"] == 1
        valid_pixels += valid.sum()
        counts[0] += (prediction & truth & valid).sum()
        counts[1] += (prediction & ~truth & valid).sum()
        counts[2] += (~prediction & truth & valid).sum()
        counts[3] += (~prediction & ~truth & valid).sum()
    if int(valid_pixels) == 0:
        raise ValueError("No valid pixels in West test split")
    return global_metrics(*(int(value) for value in counts.cpu().tolist()))


@torch.no_grad()
def evaluate_dual_thresholds(model, loader, device, tuned_threshold, global_metrics):
    """Evaluate held-out target once at both tuned (>= tau*) and TreeFinder fixed (> 0.5)."""
    model.eval()
    counts_tuned = torch.zeros(4, dtype=torch.int64, device=device)
    counts_fixed = torch.zeros(4, dtype=torch.int64, device=device)
    valid_pixels = torch.zeros((), dtype=torch.int64, device=device)
    for raw in loader:
        batch = to_device(raw, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            output = model.forward_main(batch["rgb"], batch["spec"])
        logits = F.interpolate(output["refined_logits"].float(),
                               size=(224, 224), mode="bilinear", align_corners=False)
        probability = logits.softmax(1)[:, 1]
        valid = batch["original_valid"]
        if not torch.isfinite(probability[valid]).all():
            raise FloatingPointError("Nonfinite probability on valid target pixels")
        truth = batch["original_label"] == 1
        valid_pixels += valid.sum()

        pred_tuned = probability >= tuned_threshold
        counts_tuned[0] += (pred_tuned & truth & valid).sum()
        counts_tuned[1] += (pred_tuned & ~truth & valid).sum()
        counts_tuned[2] += (~pred_tuned & truth & valid).sum()
        counts_tuned[3] += (~pred_tuned & ~truth & valid).sum()

        # TreeFinder released evaluate.py uses strict > 0.5
        pred_fixed = probability > 0.5
        counts_fixed[0] += (pred_fixed & truth & valid).sum()
        counts_fixed[1] += (pred_fixed & ~truth & valid).sum()
        counts_fixed[2] += (~pred_fixed & truth & valid).sum()
        counts_fixed[3] += (~pred_fixed & ~truth & valid).sum()
    if int(valid_pixels) == 0:
        raise ValueError("No valid pixels in target test split")
    return {
        "tuned": global_metrics(*(int(v) for v in counts_tuned.cpu().tolist())),
        "fixed_0p5": global_metrics(*(int(v) for v in counts_fixed.cpu().tolist())),
    }


def best_east_threshold(scores, labels):
    # Exact empirical F1 maximization over all observed East valid-pixel scores.
    order = np.argsort(scores)[::-1]
    ordered_scores = scores[order]
    positives = labels[order].astype(np.int64)
    tp = np.cumsum(positives)
    predicted = np.arange(1, len(scores) + 1)
    f1 = 2 * tp / np.maximum(predicted + int(positives.sum()), 1)
    boundaries = np.r_[np.flatnonzero(np.diff(ordered_scores)), len(scores) - 1]
    chosen = boundaries[np.argmax(f1[boundaries])]
    return float(ordered_scores[chosen])


def metrics_at_threshold(scores, labels, threshold, global_metrics):
    pred = scores >= threshold
    truth = labels.astype(bool)
    return global_metrics(np.sum(pred & truth), np.sum(pred & ~truth),
                          np.sum(~pred & truth), np.sum(~pred & ~truth))


def write_checkpoint(path, model, optimizer, scheduler, scaler, progress,
                     run_id, python_rng, metadata=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
               "progress": progress, "wandb_run_id": run_id,
               "rng": python_rng(), "metadata": metadata}
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    temp_sidecar = sidecar.with_suffix(sidecar.suffix + ".tmp")
    temp_sidecar.write_text(digest.hexdigest() + "\n", encoding="ascii")
    os.replace(temp_sidecar, sidecar)


def verify_checkpoint_digest(path):
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.is_file():
        raise ValueError(f"Checkpoint hash sidecar is missing: {sidecar}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != sidecar.read_text(encoding="ascii").strip():
        raise ValueError(f"Checkpoint SHA256 mismatch: {path}")


def load_checkpoint(path, model, optimizer, scheduler, scaler, restore_rng,
                    expected_metadata=None):
    if expected_metadata is not None:
        verify_checkpoint_digest(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if expected_metadata is not None:
        recorded = payload.get("metadata")
        if not isinstance(recorded, dict):
            raise ValueError("Checkpoint is missing execution/schedule metadata")
        if recorded.get("loss_strategy") != expected_metadata.get("loss_strategy"):
            raise ValueError(
                "Checkpoint loss strategy mismatch: "
                f"checkpoint={recorded.get('loss_strategy')!r}, "
                f"selected={expected_metadata.get('loss_strategy')!r}; "
                "start a fresh output directory for a different objective")
        require_same_execution(recorded.get("execution"), expected_metadata["execution"])
        require_same_schedule(recorded.get("training_schedule"),
                              expected_metadata["training_schedule"])
        for key in ("scenario", "seed", "effective_batch", "microbatch",
                    "accumulation_steps"):
            if recorded.get(key) != expected_metadata.get(key):
                raise ValueError(f"Checkpoint {key} mismatch: "
                                 f"{recorded.get(key)!r} != {expected_metadata.get(key)!r}")
        if "spectral_mode" in recorded and expected_metadata.get("spectral_mode") is not None:
            if recorded.get("spectral_mode") != expected_metadata.get("spectral_mode"):
                raise ValueError(f"Checkpoint spectral_mode mismatch: "
                                 f"{recorded.get('spectral_mode')!r} != {expected_metadata.get('spectral_mode')!r}")
        if expected_metadata["loss_strategy"] == FIXED_LOSS_STRATEGY:
            if "gradnorm" in payload.get("rng", {}):
                raise ValueError("Fixed-objective checkpoint contains GradNorm state")
        else:
            gradnorm_metadata = payload.get("rng", {}).get("gradnorm")
            if not isinstance(gradnorm_metadata, dict):
                raise ValueError("GradNorm checkpoint is missing balancer state")
            if gradnorm_metadata.get("loss_strategy") != expected_metadata["loss_strategy"]:
                raise ValueError("GradNorm checkpoint loss strategy mismatch")
            require_same_execution(gradnorm_metadata.get("execution"),
                                   expected_metadata["execution"])
            require_same_schedule(gradnorm_metadata.get("training_schedule"),
                                  expected_metadata["training_schedule"])
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    scaler.load_state_dict(payload["scaler"])
    restore_rng(payload["rng"])
    return payload["progress"], payload["wandb_run_id"]


def safe_wandb_init(config, run_id):
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        try:
            from kaggle_secrets import UserSecretsClient
            key = UserSecretsClient().get_secret("WANDB_API_KEY")
        except Exception as exc:
            print("W&B unavailable: Kaggle Secret WANDB_API_KEY could not be read:", type(exc).__name__)
            return None
    try:
        import wandb
        wandb.login(key=key, relogin=True)
        return wandb.init(project=config["wandb_project"],
                          entity=config["wandb_entity"],
                          name=config["wandb_run_name"], id=run_id,
                          group=f"SNAG-{config['loss_strategy']}/{config['task']}/seed{config['seed']}",
                          job_type="resume" if config.get("resume") else "train",
                          tags=["SNAG", config.get("ablation_id", "5channels"), config['loss_strategy'], "single-GPU", config["task"], f"seed-{config['seed']}"],
                          resume="must" if config.get("wandb_resume", config["resume"]) else "never",
                          config={k: v for k, v in config.items() if k != "resume"})
    except Exception as exc:
        print("W&B unavailable; local training/checkpoints continue:", type(exc).__name__, str(exc)[:160])
        return None


def safe_log(run, data, step=None):
    if run is None:
        return
    try:
        run.log(data, step=step)
    except Exception as exc:
        print("W&B logging failed; local training continues:", type(exc).__name__)


def gpu_snapshot():
    """Best-effort per-GPU utilization/memory/power snapshot for saved logs."""
    if getattr(gpu_snapshot, "unavailable", False):
        return "gpu=n/a"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=1.0, check=True)
        rows = []
        for line in result.stdout.strip().splitlines():
            index, utilization, memory_mib, power_w = [x.strip() for x in line.split(",")]
            rows.append(f"gpu{index}={utilization}%/{float(memory_mib) / 1024:.1f}GiB/"
                        f"{power_w}W")
        return " ".join(rows) if rows else "gpu=n/a"
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        gpu_snapshot.unavailable = True
        print(f"GPU utilization probe unavailable: {type(exc).__name__}; "
              "per-iteration timers and PyTorch VRAM remain available", flush=True)
        return "gpu=n/a"


def gradient_audit(model):
    report = {}
    for name in ("backbone", "reins", "spectral", "injectors", "skip",
                 "decode_head", "refine", "mim_head"):
        module = getattr(model, name, None)
        if module is None:
            report[name] = {"trainable": 0, "has_grad": False, "grad_norm": 0.0, "active": False}
            continue
        parameters = list(module.parameters())
        norm = math.sqrt(sum(float(p.grad.detach().float().square().sum())
                             for p in parameters if p.grad is not None))
        report[name] = {"trainable": sum(p.numel() for p in parameters if p.requires_grad),
                        "has_grad": any(p.grad is not None for p in parameters),
                        "grad_norm": norm, "active": True}
    print("Gradient audit:", json.dumps(report, indent=2))
    assert not report["backbone"]["has_grad"]
    for name in report:
        if name != "backbone" and report[name].get("active", True):
            assert report[name]["has_grad"], f"Disconnected: {name}"
            assert math.isfinite(report[name]["grad_norm"]), \
                f"Nonfinite unscaled gradient in {name}"
    return report


def sanity_and_gradient(model, batch, device):
    """One real East batch through every active path and a two-step gate audit."""
    use_spectral = getattr(model, "use_spectral_branch", True)
    use_c2_skip = getattr(model, "use_c2_skip", True)
    use_mim = getattr(model, "use_mim", True)
    valid_indices = batch["valid"].flatten(1).any(1).nonzero(as_tuple=False).flatten()
    if len(valid_indices) == 0:
        raise ValueError("Sanity batch contains no valid East pixels")
    selected = int(valid_indices[0])
    sample = to_device({k: v[selected:selected + 1] for k, v in batch.items()}, device)
    assert sample["rgb"].shape == (1, 3, 512, 512)
    assert sample["spec"].shape == (1, 5, 512, 512)
    model.train()
    observed = {"patch": [], "reins": [], "injectors": [],
                "skip": [], "pixel_decoder": []}
    hooks = [
        model.backbone.patch_embed.register_forward_hook(
            lambda _m, _i, o: observed["patch"].append(tuple(o.shape))),
        model.reins.register_forward_hook(
            lambda _m, _i, o: observed["reins"].append(tuple(o.shape))),
        model.decode_head.pixel_decoder.register_forward_hook(
            lambda _m, _i, o: observed["pixel_decoder"].append(
                (tuple(o[0].shape), [tuple(x.shape) for x in o[1]]))),
    ]
    if use_c2_skip and model.skip is not None:
        hooks.append(model.skip.register_forward_hook(
            lambda _m, _i, o: observed["skip"].append(tuple(o.shape))))
    if use_spectral and model.injectors is not None:
        for injector in model.injectors:
            hooks.append(injector.register_forward_hook(
                lambda _m, _i, o: observed["injectors"].append(tuple(o.shape))))
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        if use_spectral and model.spectral is not None:
            q, c1, c2 = model.spectral(sample["spec"])
            assert q.shape == (1, 1024, 1024)
            assert c1.shape == (1, 64, 256, 256)
            assert c2.shape == (1, 128, 128, 128)
        output = model.forward_main(sample["rgb"], sample["spec"], sample["label"])
        assert len(output["cls_predictions"]) == 10
        assert output["cls_predictions"][-1].shape == (1, 100, 3)
        assert output["mask_predictions"][-1].shape == (1, 100, 128, 128)
        assert output["mask_features"].shape == (1, 256, 128, 128)
        assert output["refined_logits"].shape == (1, 2, 256, 256)
        if use_mim:
            reconstruction, mask = model.forward_mim(sample["rgb"])
            assert reconstruction.shape == (1, 4, 512, 512)
            assert mask.shape == (1, 512, 512)
    for hook in hooks:
        hook.remove()
    assert observed["patch"] == [(1, 1024, 1024)] * (2 if use_mim else 1)
    assert observed["reins"] == [(1, 1025, 1024)] * (48 if use_mim else 24)
    assert observed["injectors"] == ([(1, 1025, 1024)] * 4 if use_spectral else [])
    assert observed["skip"] == ([(1, 1024, 128, 128)] if use_c2_skip else [])
    assert observed["pixel_decoder"] == [
        ((1, 256, 128, 128), [(1, 256, 16, 16),
                               (1, 256, 32, 32),
                               (1, 256, 64, 64)])]
    print("Component shape audit:", observed)
    del output
    model._last_mask_features = None
    print("Real-batch tensor shapes match the active ablation specification")
    optimizer = build_optimizer(model)
    scaler = build_grad_scaler()

    def check_gradients(audit_model, iteration):
        audit = gradient_audit(audit_model)
        if iteration == 2:
            # At initialization the zero Injector/skip/refine gates can give
            # earlier layers zero gradient. After one update they must move.
            for name in ("reins", "spectral", "injectors", "skip",
                         "decode_head", "refine", "mim_head"):
                if audit[name].get("active", True):
                    assert audit[name]["grad_norm"] > 0, f"No gradient after gate update: {name}"

    for iteration in (1, 2):
        train_step(model, sample, optimizer, scaler, iteration, False,
                   audit_callback=check_gradients)
    del optimizer, scaler
    return True


def tiny_overfit(model, train_dataset, positive_flags, device, global_metrics,
                 steps=200):
    """Train on two positive East tiles, stop full run if they cannot fit."""
    chosen = [i for i, flag in enumerate(positive_flags) if flag][:2]
    if len(chosen) != 2:
        raise RuntimeError("Tiny-overfit requires two positive East tiles")
    loader = DataLoader(Subset(train_dataset, chosen), batch_size=1,
                        shuffle=False, num_workers=0)
    optimizer = build_optimizer(model)
    scaler = build_grad_scaler()

    @torch.no_grad()
    def score():
        model.eval()
        tp = fp = fn = tn = 0
        for raw in loader:
            batch = to_device(raw, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model.forward_main(batch["rgb"], batch["spec"])
            pred = F.interpolate(output["refined_logits"].float(),
                                 size=(224, 224), mode="bilinear",
                                 align_corners=False).softmax(1)[:, 1] >= 0.5
            truth = batch["original_label"] == 1
            valid = batch["original_valid"]
            tp += int((pred & truth & valid).sum())
            fp += int((pred & ~truth & valid).sum())
            fn += int((~pred & truth & valid).sum())
            tn += int((~pred & ~truth & valid).sum())
        return global_metrics(tp, fp, fn, tn)["dead_tree"]["f1"]

    initial = score()
    model.train()
    final = initial
    passed = False
    for step in range(steps):
        raw = train_dataset[chosen[step % 2]]
        raw = {k: v[None] if torch.is_tensor(v) else torch.tensor([v])
               for k, v in raw.items()}
        batch = to_device(raw, device)
        parts, _ = train_step(model, batch, optimizer, scaler, step + 1, False)
        if (step + 1) % 20 == 0:
            print("Tiny-overfit", step + 1, "loss", parts["total"])
        if (step + 1) % 25 == 0:
            final = score()
            passed = final >= 0.8 or (final - initial >= 0.3 and final >= 0.6)
            model.train()
            if passed:
                break
    print("Tiny-overfit F1 (fixed 0.5 threshold):", initial, "→", final,
          "passed:", passed)
    if not passed:
        raise RuntimeError("Tiny-overfit gate failed; diagnose before full E→W run")
    return {"initial_f1": initial, "final_f1": final, "passed": passed,
            "indices": chosen, "steps": step + 1}


def fixed_loss_payload(parts):
    """Auditable fixed objective; no adaptive-weight or probe fields."""
    payload = {
        "loss/strategy_fixed": 1,
        "loss/raw/m2f": parts["m2f_raw"],
        "loss/fixed_coefficients/m2f": M2F_FIXED_COEFFICIENT,
        "loss/contributions/m2f": parts["m2f_fixed_contribution"],
        "loss/total": parts["total"],
        "loss/active/proto_scheduled": parts["proto_active"],
        "loss/active/proto_valid": parts["proto_valid"],
    }
    for name in ("cls", "mask", "dice"):
        payload[f"loss/fixed_coefficients/m2f_{name}"] = M2F_COMPONENT_COEFFICIENTS[name]
        payload[f"loss/contributions/m2f_{name}"] = parts[f"m2f/{name}"]
    for name in ("ref", "mim", "proto"):
        payload[f"loss/raw/{name}"] = parts[name]
        payload[f"loss/fixed_coefficients/{name}"] = AUXILIARY_COEFFICIENTS[name]
        payload[f"loss/contributions/{name}"] = parts[f"{name}_fixed_contribution"]
    return payload


def training_loop(model, train_loader, val_loader, west_loader, device,
                  global_metrics, python_rng, restore_python_rng,
                  output_dir, run_config, resume_checkpoint=None):
    output_root = Path(output_dir); output_root.mkdir(parents=True, exist_ok=True)
    loss_strategy = run_config.get("loss_strategy", FIXED_LOSS_STRATEGY)
    execution = validate_execution(run_config['execution'])
    if train_loader.batch_sampler.batch_size != execution['effective_batch']:
        raise ValueError('DataLoader batch size differs from configured effective batch')
    if run_config['effective_batch_size'] != execution['effective_batch']:
        raise ValueError('Run config effective batch differs from execution config')
    micro_batch_size = execution['microbatch']
    schedule = resolve_training_schedule(len(train_loader.dataset), execution)
    require_same_schedule(run_config.get("training_schedule"), schedule)
    if len(train_loader) != schedule["steps_per_epoch"]:
        raise ValueError("Training loader length differs from resolved steps_per_epoch")
    model.gradient_checkpointing = execution['checkpointing']
    optimizer = build_optimizer(model)
    budget = schedule["budget_updates"]
    validation_interval = schedule["validation_interval"]
    print_training_schedule(schedule)
    scheduler = build_scheduler(optimizer, budget, schedule["warmup_updates"],
                                schedule["poly_power"])
    expected_initial_lr = 1e-4 / min(schedule["warmup_updates"], max(1, budget - 1))
    if optimizer.defaults["lr"] != 1e-4 or not math.isclose(
            scheduler.get_last_lr()[0], expected_initial_lr, rel_tol=1e-6):
        raise ValueError("AdamW/PolyLR startup learning rate differs from proposal EB8")
    print("OPTIMIZER LR", optimizer.defaults["lr"],
          "INITIAL SCHEDULED LR", scheduler.get_last_lr()[0], flush=True)
    scaler = build_grad_scaler(schedule["amp_growth_interval"])
    progress = {"iteration": 0, "epoch": 0, "epoch_batch": 0,
                "best_val_f1": -1., "best_iteration": None,
                "best_threshold": None, "no_improve": 0,
                "invalid_only_batches": 0, "ignored_invalid_samples": 0}
    run_id = uuid.uuid4().hex[:12]
    parent_run_id = None
    resumed_iteration = None
    checkpoint_metadata = {
        "execution": execution,
        "training_schedule": schedule,
        "loss_strategy": loss_strategy,
        "spectral_mode": run_config.get("spectral_mode", "rgb_nir_ndvi"),
        "ablation_id": run_config.get("ablation_id"),
        "ablation_flags": run_config.get("ablation_flags"),
        "scenario": run_config["task"],
        "seed": run_config["seed"],
        "effective_batch": execution["effective_batch"],
        "microbatch": execution["microbatch"],
        "accumulation_steps": execution["effective_batch"] // execution["microbatch"],
        "stats": run_config.get("source_spectral_stats"),
    }
    if resume_checkpoint is not None:
        progress, parent_run_id = load_checkpoint(resume_checkpoint, model, optimizer,
                                                  scheduler, scaler, restore_python_rng,
                                                  expected_metadata=checkpoint_metadata)
        resumed_iteration = progress["iteration"]
        # The remote W&B run may have advanced beyond this checkpoint. Reusing
        # its ID would discard all logs until training catches up to that step.
        # A resumed checkpoint therefore starts a distinct, linked W&B run.
        run_id = uuid.uuid4().hex[:12]
    progress.setdefault("invalid_only_batches", 0)
    progress.setdefault("ignored_invalid_samples", 0)
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume_checkpoint is not None:
        import shutil
        prev_best = Path(resume_checkpoint).parent / "best.pt"
        if not prev_best.is_file():
            older_bests = sorted(output_root.glob("*/best.pt"),
                                 key=lambda p: p.stat().st_mtime, reverse=True)
            prev_best = older_bests[0] if older_bests else prev_best
        if prev_best.is_file() and prev_best.resolve() != (output_dir / "best.pt").resolve():
            shutil.copy2(prev_best, output_dir / "best.pt")
            prev_sha = prev_best.with_suffix(".pt.sha256")
            if prev_sha.is_file():
                shutil.copy2(prev_sha, output_dir / "best.pt.sha256")
            print(f"Carried forward prior best.pt into {output_dir} from {prev_best}", flush=True)
    print("Experiment checkpoint directory:", output_dir)
    train_loader.batch_sampler.set_epoch(progress["epoch"], progress["epoch_batch"])
    config = dict(run_config, resume=resume_checkpoint is not None,
                  wandb_resume=False, parent_wandb_run_id=parent_run_id,
                  resumed_checkpoint_iteration=resumed_iteration,
                  train_iterations=budget, train_samples=len(train_loader.dataset),
                  val_samples=len(val_loader.dataset), west_samples=len(west_loader.dataset),
                  effective_batch=execution['effective_batch'],
                  microbatch=micro_batch_size,
                  accumulation_steps=execution['effective_batch'] // micro_batch_size,
                  checkpointing=execution['checkpointing'],
                  effective_batch_size=execution['effective_batch'], micro_batch_size=micro_batch_size,
                  gradient_checkpointing=execution['checkpointing'], execution=execution,
                  training_schedule=schedule,
                  schedule_version=schedule["schedule_version"],
                  proposal_effective_batch=schedule["proposal_effective_batch"],
                  actual_effective_batch=schedule["actual_effective_batch"],
                  exposure_conversion_ratio=schedule["exposure_conversion_ratio"],
                  max_updates_cap=schedule["max_updates_cap"],
                  poly_end_update=schedule["poly_end_update"],
                  steps_per_epoch=schedule["steps_per_epoch"],
                  budget_updates=budget, warmup_updates=schedule["warmup_updates"],
                  prototype_activation_step=schedule["prototype_start_update"],
                  validation_interval=schedule["validation_interval"],
                  checkpoint_interval=schedule["checkpoint_interval"],
                  early_stopping_patience=schedule["early_stopping_patience"],
                  amp_growth_interval=schedule["amp_growth_interval"],
                  optimizer="AdamW", learning_rate=1e-4, weight_decay=0.05,
                  warmup_iterations=schedule["warmup_updates"],
                  scheduler=f"PolyLR power {schedule['poly_power']}",
                  loss_weighting_strategy=loss_strategy,
                  m2f_fixed_coefficient=M2F_FIXED_COEFFICIENT,
                  m2f_component_coefficients=dict(M2F_COMPONENT_COEFFICIENTS),
                  auxiliary_loss_coefficients=dict(AUXILIARY_COEFFICIENTS),
                  gradnorm_tasks=(["ref", "mim", "proto"]
                                  if loss_strategy != FIXED_LOSS_STRATEGY else []),
                  prototype_start_iteration=schedule["prototype_start_update"])
    run = safe_wandb_init(config, run_id)
    allow_no_wandb = (os.environ.get("SNAG_ALLOW_NO_WANDB", "0") == "1"
                      or Path("/kaggle/working").is_dir())
    if loss_strategy == FIXED_LOSS_STRATEGY and run is None and not allow_no_wandb:
        raise RuntimeError("Production fixed EB8 run requires W&B initialization; "
                           "set WANDB_API_KEY in the private .env and retry")
    (output_dir / "wandb_run.json").write_text(json.dumps({
        "run_id": run_id, "run_name": config["wandb_run_name"],
        "initialized": run is not None, "config": config,
    }, indent=2, default=str), encoding="utf-8")
    start_time = time.monotonic()
    prior_time = progress.get("training_time_seconds", 0.)
    max_runtime_hours = run_config.get("max_runtime_hours")
    max_session_seconds = (float(max_runtime_hours) * 3600.0
                           if max_runtime_hours is not None else None)
    post_proto_gate = (max(schedule["warmup_updates"], schedule["prototype_start_update"])
                       if run_config["prototype_enabled"] else schedule["warmup_updates"])
    min_es_iter = schedule.get("min_early_stop_iteration", post_proto_gate)
    progress.setdefault("post_proto_reset_done",
                        bool(progress["iteration"] >= post_proto_gate
                             and progress.get("best_iteration") is not None
                             and progress["best_iteration"] >= post_proto_gate))
    paused_for_time_limit = False
    iterator = iter(train_loader)
    # Resume at the next batch position; replaying a partially completed epoch
    # would change its shuffle, so the checkpoint stores epoch_batch. The
    # domain sampler is stochastic; complete RNG recovery is at step boundary.
    prototype_preflight_done = not run_config["prototype_enabled"]
    while (progress["iteration"] < budget
           and progress["no_improve"] < schedule["early_stopping_patience"]):
        fetch_started = time.monotonic()
        try:
            raw = next(iterator)
        except StopIteration:
            progress["epoch"] += 1
            progress["epoch_batch"] = 0
            train_loader.batch_sampler.set_epoch(progress["epoch"])
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = to_device(raw, device)
        require_effective_batch(batch, execution)
        data_seconds = time.monotonic() - fetch_started
        if not prototype_preflight_done and batch["valid"].any():
            prototype_replay_preflight(
                model, batch, schedule["prototype_threshold_updates"])
            prototype_preflight_done = True
        iteration = progress["iteration"] + 1
        torch.cuda.reset_peak_memory_stats(device)
        cpu_started = time.process_time()
        step_started = time.monotonic()
        parts, grad_norm = train_step(model, batch, optimizer, scaler,
                                      iteration, run_config["prototype_enabled"],
                                      micro_batch_size,
                                      prototype_threshold=schedule["prototype_threshold_updates"])
        step_seconds = time.monotonic() - step_started
        step_cpu_cores = (time.process_time() - cpu_started) / max(step_seconds, 1e-9)
        peak_vram_gib = torch.cuda.max_memory_allocated(device) / 2**30
        progress["epoch_batch"] += 1
        progress["ignored_invalid_samples"] += parts["ignored_invalid_samples"]
        if parts.get("skip_update"):
            progress["invalid_only_batches"] += 1
            print("Ignored all-invalid East batch at epoch", progress["epoch"],
                  "batch", progress["epoch_batch"], flush=True)
            continue
        scheduler.step()
        progress["iteration"] = iteration
        hardware = gpu_snapshot()
        print(f"iter {iteration} loss {parts['total']:.4f} grad {grad_norm:.2f} "
              f"data_s {data_seconds:.3f} step_s {step_seconds:.3f} "
              f"step_cpu_cores {step_cpu_cores:.2f} "
              f"peak_alloc_gib {peak_vram_gib:.2f} "
              f"effective_batch {execution['effective_batch']} micro {micro_batch_size} checkpointing {model.gradient_checkpointing} "
              f"{hardware}", flush=True)
        with (output_dir / "step_telemetry.jsonl").open("a", encoding="utf-8") as telemetry:
            telemetry.write(json.dumps({
                "iteration": iteration, "loss": parts["total"],
                "data_wait_seconds": data_seconds,
                "optimizer_step_seconds": step_seconds,
                "step_cpu_cores": step_cpu_cores,
                "peak_allocated_gib": peak_vram_gib,
                "effective_batch_size": execution['effective_batch'],
                "physical_micro_batch_size": micro_batch_size,
                "accumulation_steps": execution['effective_batch'] // micro_batch_size,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "gradient_norm": grad_norm,
                "amp_scale": scaler.get_scale(),
                "gradient_checkpointing": model.gradient_checkpointing,
                "gpu_snapshot": hardware,
                "fixed_loss": (fixed_loss_payload(parts)
                               if loss_strategy == FIXED_LOSS_STRATEGY else None)}) + "\n")
        validating_now = iteration % validation_interval == 0 or iteration == budget
        if (iteration % 20 == 0 or iteration == 1) and not validating_now:
            train_payload = {"train/total_loss": parts["total"],
                           "train/m2f_cls": parts["m2f/cls"],
                           "train/m2f_mask": parts["m2f/mask"],
                           "train/m2f_dice": parts["m2f/dice"],
                           "train/ref": parts["ref"], "train/mim": parts["mim"],
                           "train/proto": parts["proto"],
                           "train/learning_rate": optimizer.param_groups[0]["lr"],
                           "train/grad_norm": grad_norm,
                           "train/data_wait_seconds": data_seconds,
                           "train/optimizer_step_seconds": step_seconds,
                           "train/step_cpu_cores": step_cpu_cores,
                           "train/physical_micro_batch_size": micro_batch_size,
                           "train/effective_batch_size": execution['effective_batch'],
                           "train/accumulation_steps": execution['effective_batch'] // micro_batch_size,
                           "train/amp_scale": scaler.get_scale(),
                           "train/gradient_checkpointing": int(model.gradient_checkpointing),
                           "train/ignored_invalid_samples": parts["ignored_invalid_samples"],
                           "train/ignored_invalid_samples_cumulative": progress["ignored_invalid_samples"],
                           "train/iteration": iteration,
                           "train/epoch": progress["epoch"],
                           "train/runtime_seconds": prior_time + time.monotonic() - start_time,
                           "train/peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device)}
            if loss_strategy == FIXED_LOSS_STRATEGY:
                train_payload.update(fixed_loss_payload(parts))
            safe_log(run, train_payload, step=iteration)
        if iteration % schedule["checkpoint_interval"] == 0:
            progress["training_time_seconds"] = prior_time + time.monotonic() - start_time
            checkpoint_path = output_dir / "latest.pt"
            print(f"Saving checkpoint at iter {iteration}: {checkpoint_path}", flush=True)
            write_checkpoint(checkpoint_path, model, optimizer,
                             scheduler, scaler, progress, run_id, python_rng,
                             metadata=checkpoint_metadata)
            print(f"Checkpoint saved at iter {iteration}: {checkpoint_path} "
                  f"({checkpoint_path.stat().st_size / 1e9:.2f} GB)", flush=True)
        if validating_now:
            scores, truths, images = validation_probabilities(model, val_loader, device)
            threshold = best_east_threshold(scores, truths)
            metrics = metrics_at_threshold(scores, truths, threshold, global_metrics)
            metrics_0p5 = metrics_at_threshold(scores, truths, 0.5, global_metrics)
            dead = metrics["dead_tree"]
            dead_0p5 = metrics_0p5["dead_tree"]
            val_payload = {"val/dead_tree_precision": dead["precision"],
                           "val/dead_tree_recall": dead["recall"],
                           "val/dead_tree_f1": dead["f1"],
                           "val/dead_tree_iou": dead["iou"],
                           "val/dead_tree_f1_fixed_0p5": dead_0p5["f1"],
                           "val/threshold": threshold,
                           "val/background_f1": metrics["background"]["f1"],
                           "val/mean_f1": metrics["all"]["f1"],
                           "val/accuracy": metrics["accuracy"]}
            with (output_dir / "validation_telemetry.jsonl").open(
                    "a", encoding="utf-8") as validation_log:
                validation_log.write(json.dumps({"iteration": iteration,
                                                 "threshold": threshold,
                                                 "metrics": metrics,
                                                 "metrics_fixed_0p5": metrics_0p5}) + "\n")
            if run is not None and images:
                try:
                    import wandb
                    visuals = [wandb.Image(rgb, masks={"ground_truth": {
                        "mask_data": gt.astype(np.uint8), "class_labels": {0: "background", 1: "dead_tree"}},
                        "predictions": {"mask_data": (prob >= threshold).astype(np.uint8),
                                        "class_labels": {0: "background", 1: "dead_tree"}}},
                        caption=f"fixed East validation example {i}")
                               for i, (rgb, gt, prob) in enumerate(images)]
                    val_payload["val/fixed_examples"] = visuals
                except Exception as exc:
                    print("W&B image logging failed:", type(exc).__name__)
            safe_log(run, val_payload, step=iteration)
            print("Source validation", iteration, dead, "threshold", threshold,
                  "fixed_0.5_f1", dead_0p5["f1"], flush=True)
            if iteration >= post_proto_gate and not progress["post_proto_reset_done"]:
                print(f"Reached post-warmup/prototype gate (iter {iteration} >= {post_proto_gate}); "
                      f"resetting best_val_f1 so best.pt is guaranteed post-prototype.", flush=True)
                progress["best_val_f1"] = -1.0
                progress["no_improve"] = 0
                progress["post_proto_reset_done"] = True
            if dead["f1"] > progress["best_val_f1"]:
                progress.update(best_val_f1=dead["f1"], best_iteration=iteration,
                                best_threshold=threshold, no_improve=0)
                progress["training_time_seconds"] = prior_time + time.monotonic() - start_time
                write_checkpoint(output_dir / "best.pt", model, optimizer,
                                 scheduler, scaler, progress, run_id, python_rng,
                                 metadata=checkpoint_metadata)
            elif iteration >= min_es_iter:
                progress["no_improve"] += 1
            else:
                progress["no_improve"] = 0
                print(f"Early-stopping guard active (iter {iteration} < min_es_iter {min_es_iter}); "
                      f"no_improve held at 0.", flush=True)
            progress["training_time_seconds"] = prior_time + time.monotonic() - start_time
            write_checkpoint(output_dir / "latest.pt", model, optimizer,
                             scheduler, scaler, progress, run_id, python_rng,
                             metadata=checkpoint_metadata)
        if max_session_seconds is not None and (time.monotonic() - start_time) >= max_session_seconds:
            progress["training_time_seconds"] = prior_time + time.monotonic() - start_time
            latest_path = output_dir / "latest.pt"
            print(f"[TIME LIMIT] Reached {max_runtime_hours:.2f}h session budget at iter {iteration}/{budget}. "
                  f"Saving resumable checkpoint to {latest_path}...", flush=True)
            write_checkpoint(latest_path, model, optimizer,
                             scheduler, scaler, progress, run_id, python_rng,
                             metadata=checkpoint_metadata)
            best_local = output_dir / "best.pt"
            if not best_local.is_file() and resume_checkpoint is not None:
                prev_best = Path(resume_checkpoint).parent / "best.pt"
                if prev_best.is_file():
                    import shutil
                    shutil.copyfile(prev_best, best_local)
                    prev_sha = prev_best.with_suffix(".pt.sha256")
                    if prev_sha.is_file():
                        shutil.copyfile(prev_sha, best_local.with_suffix(".pt.sha256"))
            paused_for_time_limit = True
            break
    if paused_for_time_limit:
        elapsed = prior_time + time.monotonic() - start_time
        status_payload = {
            "status": "paused_for_time_limit",
            "training_completed": False,
            "iteration": progress["iteration"],
            "budget_updates": budget,
            "epoch": progress["epoch"],
            "best_checkpoint_iteration": progress["best_iteration"],
            "best_val_dead_tree_f1": progress["best_val_f1"],
            "best_threshold": progress["best_threshold"],
            "total_training_time_seconds": elapsed,
            "checkpoint_directory": str(output_dir),
            "latest_checkpoint": str(output_dir / "latest.pt"),
            "best_checkpoint": str(output_dir / "best.pt") if (output_dir / "best.pt").is_file() else None,
            "wandb_run_id": run_id,
            "seed": run_config["seed"],
        }
        (output_dir / "session_status.json").write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
        if run is not None:
            try:
                run.summary.update(status_payload)
            finally:
                try:
                    run.finish()
                except Exception:
                    pass
        print(f"[TIME LIMIT] Session paused cleanly at iter {progress['iteration']}/{budget}. "
              f"Attach this output folder in the next Kaggle session to resume.", flush=True)
        return status_payload
    # Ensure final-iteration checkpoint exists for last.pt export.
    latest_path = output_dir / "latest.pt"
    if not latest_path.is_file():
        progress["training_time_seconds"] = prior_time + time.monotonic() - start_time
        write_checkpoint(latest_path, model, optimizer,
                         scheduler, scaler, progress, run_id, python_rng,
                         metadata=checkpoint_metadata)
    best_path = output_dir / "best.pt"
    if not best_path.is_file() and resume_checkpoint is not None:
        best_path = Path(resume_checkpoint).parent / "best.pt"
    if not best_path.is_file():
        older_bests = sorted(output_root.glob("*/best.pt"),
                             key=lambda p: p.stat().st_mtime, reverse=True)
        if older_bests:
            best_path = older_bests[0]
    if run_config.get("checkpoints_only", False):
        import shutil
        elapsed = prior_time + time.monotonic() - start_time
        if not best_path.is_file():
            best_path = latest_path
        else:
            verify_checkpoint_digest(best_path)
        verify_checkpoint_digest(latest_path)
        final_best = output_root / "best.pt"
        final_last = output_root / "last.pt"
        # Preserve hashes and the identity/split/evaluation sidecars. Removing
        # the whole run directory here made held-out evaluation unauditable.
        best_sidecar = best_path.with_suffix(".pt.sha256")
        latest_sidecar = latest_path.with_suffix(".pt.sha256")
        exported_best_sidecar = final_best.with_suffix(".pt.sha256")
        exported_last_sidecar = final_last.with_suffix(".pt.sha256")
        if best_path.resolve() == latest_path.resolve():
            shutil.copy2(best_path, final_best)
            shutil.copy2(best_sidecar, exported_best_sidecar)
        elif best_path.resolve() != final_best.resolve():
            # Best may belong to a prior resumed session. Preserve that copy.
            shutil.copy2(best_path, final_best)
            shutil.copy2(best_sidecar, exported_best_sidecar)
        os.replace(latest_path, final_last)
        os.replace(latest_sidecar, exported_last_sidecar)
        export_summary = {
            "status": "completed_checkpoints_only",
            "training_completed": True,
            "spectral_mode": run_config.get("spectral_mode", "rgb_nir_ndvi"),
            "best_val_dead_tree_f1": progress["best_val_f1"],
            "best_checkpoint_iteration": progress["best_iteration"],
            "best_threshold": progress["best_threshold"],
            "final_iteration": progress["iteration"],
            "total_training_time_seconds": elapsed,
            "checkpoint_sha256": exported_best_sidecar.read_text().strip(),
            "best_checkpoint": str(final_best),
            "last_checkpoint": str(final_last),
            "seed": run_config["seed"],
        }
        if run is not None:
            try:
                run.summary.update(export_summary)
            except Exception as exc:
                print("W&B summary update failed:", type(exc).__name__)
            finally:
                try:
                    run.finish()
                except Exception:
                    pass
        print(f"[CHECKPOINTS ONLY] Saved {final_best} and {final_last} with provenance.", flush=True)
        return export_summary
    # Target test domain is evaluated once at both source-val tuned threshold and TreeFinder fixed > 0.5.
    verify_checkpoint_digest(best_path)
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    dual = evaluate_dual_thresholds(model, west_loader, device,
                                    progress["best_threshold"], global_metrics)
    west = dual["tuned"]
    west_0p5 = dual["fixed_0p5"]
    elapsed = prior_time + time.monotonic() - start_time
    peak_memory = torch.cuda.max_memory_allocated(device)
    result = {"status": "completed",
              "training_completed": True,
              "checkpoint_sha256": best_path.with_suffix(".pt.sha256").read_text().strip(),
              "ablation_id": run_config.get("ablation_id"),
              "spectral_mode": run_config.get("spectral_mode", "rgb_nir_ndvi"),
              "best_val_dead_tree_f1": progress["best_val_f1"],
              "best_checkpoint_iteration": progress["best_iteration"],
              "best_threshold": progress["best_threshold"],
              "west_dead_tree_precision": west["dead_tree"]["precision"],
              "west_dead_tree_recall": west["dead_tree"]["recall"],
              "west_dead_tree_f1": west["dead_tree"]["f1"],
              "west_dead_tree_iou": west["dead_tree"]["iou"],
              "west_all_metrics": west,
              "test_dead_tree_precision_fixed_0p5": west_0p5["dead_tree"]["precision"],
              "test_dead_tree_recall_fixed_0p5": west_0p5["dead_tree"]["recall"],
              "test_dead_tree_f1_fixed_0p5": west_0p5["dead_tree"]["f1"],
              "test_dead_tree_iou_fixed_0p5": west_0p5["dead_tree"]["iou"],
              "test_all_metrics_fixed_0p5": west_0p5,
              "total_training_time_seconds": elapsed,
              "peak_gpu_memory_bytes": peak_memory,
              "wandb_run_id": run_id, "checkpoint_directory": str(output_dir),
              "tiny_overfit_passed": run_config["tiny_overfit_passed"],
              "sanity_passed": run_config["sanity_passed"],
              "ignored_invalid_training_samples": progress["ignored_invalid_samples"],
              "invalid_only_training_batches": progress["invalid_only_batches"],
              "seed": run_config["seed"], "train_samples": len(train_loader.dataset),
              "val_samples": len(val_loader.dataset),
              "west_samples": len(west_loader.dataset)}
    (output_dir / "pilot_result.json").write_text(json.dumps(result, indent=2))
    safe_log(run, {"test/dead_tree_precision": result["west_dead_tree_precision"],
                   "test/dead_tree_recall": result["west_dead_tree_recall"],
                   "test/dead_tree_f1": result["west_dead_tree_f1"],
                   "test/dead_tree_iou": result["west_dead_tree_iou"],
                   "test/dead_tree_precision_fixed_0p5": result["test_dead_tree_precision_fixed_0p5"],
                   "test/dead_tree_recall_fixed_0p5": result["test_dead_tree_recall_fixed_0p5"],
                   "test/dead_tree_f1_fixed_0p5": result["test_dead_tree_f1_fixed_0p5"],
                   "test/dead_tree_iou_fixed_0p5": result["test_dead_tree_iou_fixed_0p5"],
                   "test/background_f1": west["background"]["f1"],
                   "test/mean_f1": west["all"]["f1"],
                   "test/accuracy": west["accuracy"]}, step=progress["iteration"] + 1)
    if run is not None:
        try:
            run.summary.update(result)
            import wandb
            artifact = wandb.Artifact(run_config["wandb_run_name"] + "_best", type="model")
            artifact.add_file(str(best_path))
            run.log_artifact(artifact)
        except Exception as exc:
            print("W&B finalization failed; local result saved:", type(exc).__name__)
        finally:
            try:
                run.finish()
            except Exception:
                pass
    return result
