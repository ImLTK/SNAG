"""Single-seed TreeFinder East-to-West pilot orchestration.

Architecture/training source: Kiến trúc chi tiết DG cây chết v2, §10–12,
pp.37–47. The existing notebook supplies geographic splits and global_metrics.
"""

from __future__ import annotations

import copy
import gc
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
from pilot_loss import mask2former_loss


def base_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def forward_model_for_batch(model, batch_size):
    # DataParallel scatters positional tensor inputs over the batch but
    # replicates non-tensor kwargs such as task="main". With batch size 1,
    # its second replica receives task but no rgb and raises TypeError.
    # Run the original module on GPU 0 for undersized eval batches.
    if (isinstance(model, torch.nn.DataParallel)
            and batch_size < len(model.device_ids)):
        return model.module
    return model


def main_forward(model, rgb, spec, label=None):
    return forward_model_for_batch(model, len(rgb))(
        rgb, spec, label, task="main")


def mim_forward(model, rgb):
    return forward_model_for_batch(model, len(rgb))(rgb, task="mim")


def clear_pixel_features(model):
    module = base_model(model)
    module._last_mask_features = None
    module.decode_head.pixel_decoder._last_mask_features = None


def parameters_by_component(model):
    out = {}
    for name in ("backbone", "reins", "spectral", "injectors", "skip",
                 "decode_head", "refine", "mim_head"):
        module = getattr(model, name)
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        out[name] = {"total": total, "trainable": trainable,
                     "frozen": total - trainable}
    return out


def assert_parameter_policy(model):
    report = parameters_by_component(model)
    assert report["backbone"]["trainable"] == 0
    for name, counts in report.items():
        if name != "backbone":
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


def build_scheduler(optimizer, budget):
    # PDF §12.6: 1500 linear warmup, poly power .9 to actual budget.
    def factor(step):
        if step < min(1500, budget):
            return (step + 1) / min(1500, budget)
        return max(0., 1 - (step - 1500) / max(1, budget - 1500)) ** 0.9
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def build_grad_scaler():
    # Ten Mask2Former supervision layers can overflow the default initial
    # 65536x FP16 loss scale before any optimizer update. Start conservatively;
    # GradScaler still increases the scale after sustained finite updates.
    return torch.cuda.amp.GradScaler(init_scale=256.0, growth_interval=2000)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def one_loss(model, batch, iteration, prototype_enabled, proto_bridge=None,
             include_mim=True):
    rgb, spec, label = (batch[k] for k in ("rgb", "spec", "label"))
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = main_forward(model, rgb, spec, label)
        if include_mim:
            reconstructed, pixel_mask = mim_forward(model, rgb)
    m2f = mask2former_loss(base_model(model).decode_head,
                            [x.float() for x in output["cls_predictions"]],
                            [x.float() for x in output["mask_predictions"]], label)
    ref = refinement_loss(output["refined_logits"].float(), label)
    mim = (mim_loss(reconstructed.float(), batch["mim_target"], pixel_mask,
                    batch["valid"]) if include_mim else ref.new_zeros(()))
    total = m2f["m2f/total"] + ref + mim
    proto_value = 0.
    if prototype_enabled and iteration > 2000:
        if proto_bridge is None:
            proto = prototype_loss(output["mask_features"].float(),
                                   label, batch["domain"])
            total = total + 0.1 * proto
            proto_value = float(proto.detach())
        else:
            reference, grad = proto_bridge
            discrepancy = (output["mask_features"].float().detach() - reference).abs().max()
            if discrepancy > 1e-3:
                raise RuntimeError("Prototype replay changed mask features")
            total = total + 0.1 * (output["mask_features"].float() * grad).sum()
    metrics = {k: float(v.detach()) for k, v in m2f.items() if k in (
        "m2f/cls", "m2f/mask", "m2f/dice", "m2f/total")}
    metrics.update({"ref": float(ref.detach()), "mim": float(mim.detach()),
                    "proto": proto_value})
    return total, metrics, output


def _rng_state():
    return (torch.get_rng_state(), torch.cuda.get_rng_state_all())


def _restore_rng(state):
    torch.set_rng_state(state[0]); torch.cuda.set_rng_state_all(state[1])


def _prototype_replay(model, batch, micro_size):
    """Exact batch-wide prototype gradient while processing microbatches.

    Run a no-grad forward for all eight samples, differentiate the PDF's
    batch prototype loss with respect to mask features, then replay each
    microbatch before its optimizer step. This keeps the effective batch's
    domain interaction and avoids retaining eight full ViT graphs.
    """
    features, states = [], []
    for start in range(0, len(batch["rgb"]), micro_size):
        micro = {k: v[start:start + micro_size] for k, v in batch.items()}
        states.append(_rng_state())
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            features.append(main_forward(model,
                micro["rgb"], micro["spec"], micro["label"])["mask_features"].float().detach())
    replay_features = torch.cat(features).requires_grad_()
    proto = prototype_loss(replay_features, batch["label"], batch["domain"])
    grads = torch.autograd.grad(proto, replay_features)[0].detach()
    return proto.detach(), replay_features.detach(), grads, states


def prototype_replay_preflight(model, batch):
    """Exercise the post-2000 prototype path before a long training run."""
    saved_rng = _rng_state()
    model.train()
    try:
        proto, reference, gradients, states = _prototype_replay(model, batch, 1)
        if not torch.isfinite(proto) or not torch.isfinite(gradients).all():
            raise FloatingPointError("Nonfinite prototype replay before training")
        valid_indices = batch["valid"].flatten(1).any(1).nonzero(as_tuple=False).flatten()
        if len(valid_indices) == 0:
            raise ValueError("Prototype preflight requires a valid East sample")
        index = int(valid_indices[0])
        _restore_rng(states[index])
        micro = {key: value[index:index + 1] for key, value in batch.items()}
        loss, _, output = one_loss(
            model, micro, 2001, True,
            (reference[index:index + 1], gradients[index:index + 1]),
            include_mim=False)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite prototype bridge before training")
        del loss, output
        print("Prototype replay preflight passed", flush=True)
    finally:
        _restore_rng(saved_rng)
        clear_pixel_features(model)


def _train_step_once(model, batch, optimizer, scaler, iteration, proto_enabled,
                     micro_size=1, audit_callback=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch_size = len(batch["rgb"])
    valid_images = batch["valid"].flatten(1).any(1)
    active_count = int(valid_images.sum())
    if active_count == 0:
        # The sampler position is still consumed, but an all-ignored batch
        # must not trigger an optimizer/weight-decay or scheduler update.
        return {"skip_update": True, "ignored_invalid_samples": batch_size}, 0.0
    replay = _prototype_replay(model, batch, micro_size) if proto_enabled and iteration > 2000 else None
    aggregated = {}
    for start in range(0, batch_size, micro_size):
        micro = {k: v[start:start + micro_size] for k, v in batch.items()}
        active_in_micro = int(valid_images[start:start + micro_size].sum())
        if active_in_micro == 0:
            continue
        contribution = active_in_micro / active_count
        bridge = None
        if replay is not None:
            end = start + len(micro["rgb"])
            _restore_rng(replay[3][start // micro_size])
            bridge = (replay[1][start:end], replay[2][start:end])
        loss, parts, output = one_loss(model, micro, iteration, proto_enabled,
                                       bridge, include_mim=False)
        # Ignore all-invalid samples in the effective-batch mean. Prototype
        # gradient was computed over the full valid-pixel batch and is not divided.
        if bridge is None:
            scaled_loss = loss * contribution
        else:
            surrogate = 0.1 * (output["mask_features"].float() * bridge[1]).sum()
            scaled_loss = (loss - surrogate) * contribution + surrogate
        if not torch.isfinite(scaled_loss):
            raise FloatingPointError(f"Nonfinite loss at iteration {iteration}: {parts}")
        scaler.scale(scaled_loss).backward()
        del output, loss, scaled_loss
        clear_pixel_features(model)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            reconstructed, pixel_mask = mim_forward(model, micro["rgb"])
        auxiliary = mim_loss(reconstructed.float(), micro["mim_target"],
                             pixel_mask, micro["valid"])
        if not torch.isfinite(auxiliary):
            raise FloatingPointError(f"Nonfinite MIM loss at iteration {iteration}")
        scaler.scale(auxiliary * contribution).backward()
        parts["mim"] = float(auxiliary.detach())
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
        aggregated["proto"] = float(replay[0])
    aggregated["total"] = aggregated["m2f/total"] + aggregated["ref"] + aggregated["mim"] \
        + (0.1 * aggregated["proto"] if proto_enabled and iteration > 2000 else 0.)
    aggregated["ignored_invalid_samples"] = batch_size - active_count
    return aggregated, grad_norm


def train_step(model, batch, optimizer, scaler, iteration, proto_enabled,
               micro_size=1, audit_callback=None):
    """Retry the same effective batch if FP16 loss scaling overflows."""
    for attempt in range(9):
        rng = _rng_state()
        try:
            return _train_step_once(model, batch, optimizer, scaler, iteration,
                                    proto_enabled, micro_size, audit_callback)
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


def choose_execution_config(model, batch, proto_enabled, sizes=(1, 2, 4, 8),
                            memory_thresholds=(0.80, 0.90, 0.95)):
    """Time no-update steps across several VRAM headroom thresholds."""
    saved_rng = _rng_state()
    module = base_model(model)
    original_checkpointing = module.gradient_checkpointing
    candidates = {}
    device_ids = model.device_ids if isinstance(model, torch.nn.DataParallel) else [batch["rgb"].device.index]
    try:
        for checkpointing, size in ((mode, batch_size)
                                    for mode in (True, False)
                                    for batch_size in sizes):
            module.gradient_checkpointing = checkpointing
            for attempt in range(2):
                trial_optimizer = torch.optim.SGD(
                    (p for p in model.parameters() if p.requires_grad), lr=0.0)
                trial_scaler = build_grad_scaler()
                _restore_rng(saved_rng)
                torch.cuda.empty_cache()
                for gpu_id in device_ids:
                    torch.cuda.reset_peak_memory_stats(gpu_id)
                    torch.cuda.synchronize(gpu_id)
                started = time.monotonic()
                try:
                    # Exercise the later prototype path too; SGD(lr=0) leaves
                    # model weights and the real AdamW optimizer untouched.
                    train_step(model, batch, trial_optimizer, trial_scaler,
                               2001 if proto_enabled else 1, proto_enabled, size)
                    for gpu_id in device_ids:
                        torch.cuda.synchronize(gpu_id)
                    elapsed = time.monotonic() - started
                    peaks = {gpu_id: torch.cuda.max_memory_allocated(gpu_id)
                             for gpu_id in device_ids}
                    limits = {gpu_id: torch.cuda.get_device_properties(gpu_id).total_memory
                              for gpu_id in device_ids}
                    peak_text = " ".join(f"gpu{gpu_id}={peaks[gpu_id] / 2**30:.2f}/"
                                         f"{limits[gpu_id] / 2**30:.1f}GiB"
                                         for gpu_id in device_ids)
                    print(f"Execution trial micro={size} checkpointing={checkpointing}: "
                          f"{elapsed:.2f}s, peak allocated {peak_text}", flush=True)
                    peak_fraction = max(peaks[gpu_id] / limits[gpu_id]
                                        for gpu_id in device_ids)
                    if peak_fraction <= memory_thresholds[-1]:
                        tier = next(threshold for threshold in memory_thresholds
                                    if peak_fraction <= threshold)
                        candidates[(checkpointing, size)] = (elapsed, peak_fraction)
                        print(f"Execution trial micro={size} checkpointing={checkpointing}: "
                              f"passes {tier:.0%} VRAM threshold", flush=True)
                    else:
                        print(f"Execution trial micro={size} checkpointing={checkpointing}: "
                              f"rejected above {memory_thresholds[-1]:.0%} VRAM threshold",
                              flush=True)
                    break
                except torch.cuda.OutOfMemoryError:
                    print(f"Execution trial micro={size} checkpointing={checkpointing}: "
                          f"GPU OOM on attempt {attempt + 1}/2", flush=True)
                    if attempt == 1 and (checkpointing, size) == (True, sizes[0]):
                        raise
                except FloatingPointError as exc:
                    print(f"Execution trial micro={size} checkpointing={checkpointing}: "
                          f"numerical failure {str(exc)[:120]}", flush=True)
                    if (checkpointing, size) == (True, sizes[0]):
                        raise
                    break
                finally:
                    trial_optimizer.zero_grad(set_to_none=True)
                    clear_pixel_features(model)
                    del trial_optimizer, trial_scaler
                    gc.collect()
                    torch.cuda.empty_cache()
    finally:
        _restore_rng(saved_rng)
        module.gradient_checkpointing = original_checkpointing
    if not candidates:
        raise RuntimeError("No execution configuration passed the real-batch trial")
    baseline = (True, sizes[0])
    if baseline not in candidates:
        raise RuntimeError("Safest execution configuration exceeded the VRAM threshold")
    fastest = min(candidates, key=lambda setting: candidates[setting][0])
    stable = {setting: measurement for setting, measurement in candidates.items()
              if measurement[1] <= memory_thresholds[-2]}
    if stable:
        stable_fastest = min(stable, key=lambda setting: stable[setting][0])
        if candidates[fastest][0] >= stable[stable_fastest][0] * 0.95:
            fastest = stable_fastest
    # A marginal timing difference is not enough to justify changing the
    # established microbatch-one execution.
    chosen = fastest if candidates[fastest][0] < candidates[baseline][0] * 0.95 else baseline
    module.gradient_checkpointing = chosen[0]
    print(f"Selected physical microbatch {chosen[1]}, "
          f"gradient checkpointing {chosen[0]} for effective batch 8", flush=True)
    return chosen[1], candidates[chosen][0], candidates


@torch.no_grad()
def validation_probabilities(model, loader, device, image_limit=4):
    model.eval()
    scores, labels = [], []
    images = []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            output = main_forward(model, batch["rgb"], batch["spec"])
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
def single_tile_evaluation_preflight(model, val_loader, device):
    """Exercise the exact batch-one inference call before long training."""
    raw = next(iter(val_loader))
    batch = to_device(raw, device)
    was_training = model.training
    model.eval()
    try:
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            output = main_forward(model, batch["rgb"], batch["spec"])
        logits = output["refined_logits"]
        assert logits.shape == (1, 2, 256, 256), logits.shape
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite single-tile East validation logits")
    finally:
        model.train(was_training)
        clear_pixel_features(model)
    print("Single-tile East evaluation preflight passed", flush=True)


@torch.no_grad()
def evaluate_fixed_threshold(model, loader, device, threshold, global_metrics,
                             progress_every=0):
    """Evaluate held-out West exactly, without retaining pixel arrays in RAM."""
    model.eval()
    counts = torch.zeros(4, dtype=torch.int64, device=device)
    valid_pixels = torch.zeros((), dtype=torch.int64, device=device)
    started = time.monotonic()
    processed = 0
    next_progress = progress_every
    for raw in loader:
        # The training batch also contains 512-pixel targets and MIM inputs.
        # West inference only needs these four tensors on the GPU.
        batch = {name: raw[name].to(device, non_blocking=True)
                 for name in ("rgb", "spec", "original_label", "original_valid")}
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            output = main_forward(model, batch["rgb"], batch["spec"])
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
        processed += len(batch["rgb"])
        if progress_every and processed >= next_progress:
            elapsed = time.monotonic() - started
            rate = processed / max(elapsed, 1e-9)
            remaining_min = (len(loader.dataset) - processed) / max(rate, 1e-9) / 60
            print(f"West inference {processed}/{len(loader.dataset)}; "
                  f"{rate:.2f} tiles/s; about {remaining_min:.0f} min remaining",
                  flush=True)
            next_progress += progress_every
    if int(valid_pixels) == 0:
        raise ValueError("No valid pixels in West test split")
    return global_metrics(*(int(value) for value in counts.cpu().tolist()))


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
                     run_id, python_rng):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": base_model(model).state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
               "progress": progress, "wandb_run_id": run_id,
               "rng": python_rng()}
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, restore_rng):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    base_model(model).load_state_dict(payload["model"], strict=True)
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
        parameters = list(getattr(model, name).parameters())
        norm = math.sqrt(sum(float(p.grad.detach().float().square().sum())
                             for p in parameters if p.grad is not None))
        report[name] = {"trainable": sum(p.numel() for p in parameters if p.requires_grad),
                        "has_grad": any(p.grad is not None for p in parameters),
                        "grad_norm": norm}
    print("Gradient audit:", json.dumps(report, indent=2))
    assert not report["backbone"]["has_grad"]
    for name in report:
        if name != "backbone":
            assert report[name]["has_grad"], f"Disconnected: {name}"
            assert math.isfinite(report[name]["grad_norm"]), \
                f"Nonfinite unscaled gradient in {name}"
    return report


def sanity_and_gradient(model, batch, device):
    """One real East batch through every path and a two-step gate audit."""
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
        model.skip.register_forward_hook(
            lambda _m, _i, o: observed["skip"].append(tuple(o.shape))),
        model.decode_head.pixel_decoder.register_forward_hook(
            lambda _m, _i, o: observed["pixel_decoder"].append(
                (tuple(o[0].shape), [tuple(x.shape) for x in o[1]]))),
    ]
    for injector in model.injectors:
        hooks.append(injector.register_forward_hook(
            lambda _m, _i, o: observed["injectors"].append(tuple(o.shape))))
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        q, c1, c2 = model.spectral(sample["spec"])
        assert q.shape == (1, 1024, 1024)
        assert c1.shape == (1, 64, 256, 256)
        assert c2.shape == (1, 128, 128, 128)
        output = main_forward(model, sample["rgb"], sample["spec"], sample["label"])
        assert len(output["cls_predictions"]) == 10
        assert output["cls_predictions"][-1].shape == (1, 100, 3)
        assert output["mask_predictions"][-1].shape == (1, 100, 128, 128)
        assert output["mask_features"].shape == (1, 256, 128, 128)
        assert output["refined_logits"].shape == (1, 2, 256, 256)
        reconstruction, mask = mim_forward(model, sample["rgb"])
        assert reconstruction.shape == (1, 4, 512, 512)
        assert mask.shape == (1, 512, 512)
    for hook in hooks:
        hook.remove()
    assert observed["patch"] == [(1, 1024, 1024)] * 2
    assert observed["reins"] == [(1, 1025, 1024)] * 48
    assert observed["injectors"] == [(1, 1025, 1024)] * 4
    assert observed["skip"] == [(1, 1024, 128, 128)]
    assert observed["pixel_decoder"] == [
        ((1, 256, 128, 128), [(1, 256, 16, 16),
                               (1, 256, 32, 32),
                               (1, 256, 64, 64)])]
    print("Component shape audit:", observed)
    del q, c1, c2, output, reconstruction, mask
    clear_pixel_features(model)
    print("Real-batch tensor shapes match the architecture specification")
    optimizer = build_optimizer(model)
    scaler = build_grad_scaler()

    def check_gradients(audit_model, iteration):
        audit = gradient_audit(audit_model)
        if iteration == 2:
            # At initialization the zero Injector/skip/refine gates can give
            # earlier layers zero gradient. After one update they must move.
            for name in ("reins", "spectral", "injectors", "skip",
                         "decode_head", "refine", "mim_head"):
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
                output = main_forward(model, batch["rgb"], batch["spec"])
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


def resolve_pilot_stop_iteration(budget, validation_interval, requested_stop):
    if requested_stop is None:
        return budget
    if not isinstance(requested_stop, int) or requested_stop <= 0:
        raise ValueError("pilot_stop_after_iteration must be a positive integer or None")
    return min(budget,
               ((requested_stop + validation_interval - 1)
                // validation_interval) * validation_interval)


def training_loop(model, train_loader, val_loader, west_loader, device,
                  global_metrics, python_rng, restore_python_rng,
                  output_dir, run_config, resume_checkpoint=None):
    output_root = Path(output_dir); output_root.mkdir(parents=True, exist_ok=True)
    optimizer = build_optimizer(model)
    steps_per_epoch = len(train_loader)
    budget = min(30000, 40 * steps_per_epoch)
    validation_interval = min(2000, steps_per_epoch)
    requested_stop = run_config.get("pilot_stop_after_iteration")
    stop_iteration = resolve_pilot_stop_iteration(
        budget, validation_interval, requested_stop)
    if requested_stop is not None:
        print(f"Early pilot endpoint: validation at iteration {stop_iteration} "
              f"(requested {requested_stop}); full scheduler budget remains {budget}",
              flush=True)
    scheduler = build_scheduler(optimizer, budget)
    scaler = build_grad_scaler()
    progress = {"iteration": 0, "epoch": 0, "epoch_batch": 0,
                "best_val_f1": -1., "best_iteration": None,
                "best_threshold": None, "no_improve": 0,
                "invalid_only_batches": 0, "ignored_invalid_samples": 0}
    run_id = uuid.uuid4().hex[:12]
    parent_run_id = None
    resumed_iteration = None
    if resume_checkpoint is not None:
        progress, parent_run_id = load_checkpoint(resume_checkpoint, model, optimizer,
                                                  scheduler, scaler, restore_python_rng)
        resumed_iteration = progress["iteration"]
        print(f"Restored optimizer, scheduler, scaler, and model at iteration "
              f"{resumed_iteration} from {resume_checkpoint}", flush=True)
        minimum_resume_iteration = run_config.get("minimum_resume_iteration")
        if (minimum_resume_iteration is not None
                and resumed_iteration < minimum_resume_iteration):
            raise RuntimeError(
                f"Checkpoint contains iteration {resumed_iteration}, but this run "
                f"requires at least {minimum_resume_iteration}. Change "
                "RESUME_CHECKPOINT to the newer latest.pt; do not infer its "
                "iteration from the dataset or filename.")
        if resumed_iteration > stop_iteration:
            raise RuntimeError(
                f"Resume checkpoint is already at iteration {resumed_iteration}, "
                f"past the early pilot endpoint {stop_iteration}. Use the "
                "standalone best.pt evaluator or increase PILOT_STOP_AFTER_ITERATION.")
        # The remote W&B run may have advanced beyond this checkpoint. Reusing
        # its ID would discard all logs until training catches up to that step.
        # A resumed checkpoint therefore starts a distinct, linked W&B run.
        run_id = uuid.uuid4().hex[:12]
    progress.setdefault("invalid_only_batches", 0)
    progress.setdefault("ignored_invalid_samples", 0)
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Experiment checkpoint directory:", output_dir)
    if torch.cuda.device_count() < 2:
        raise RuntimeError("This dual-GPU notebook requires two visible CUDA GPUs")
    parallel_model = torch.nn.DataParallel(model, device_ids=[0, 1], output_device=0)
    single_tile_evaluation_preflight(parallel_model, val_loader, device)
    train_loader.batch_sampler.set_epoch(progress["epoch"], progress["epoch_batch"])
    config = dict(run_config, resume=resume_checkpoint is not None,
                  wandb_resume=False, parent_wandb_run_id=parent_run_id,
                  resumed_checkpoint_iteration=resumed_iteration,
                  train_iterations=stop_iteration,
                  scheduler_budget_iterations=budget,
                  train_samples=len(train_loader.dataset),
                  val_samples=len(val_loader.dataset), west_samples=len(west_loader.dataset),
                  effective_batch_size=8, micro_batch_size="auto_trial_1_2_4_8",
                  execution_memory_thresholds=[0.80, 0.90, 0.95],
                  two_gpu_speedup_threshold=0.95,
                  optimizer="AdamW", learning_rate=1e-4, weight_decay=0.05,
                  warmup_iterations=1500, scheduler="PolyLR power 0.9",
                  m2f_loss_weights={"cls": 2., "mask": 5., "dice": 5.},
                  other_loss_weights={"ref": 1., "mim": 1., "proto": 0.1},
                  prototype_start_iteration=2000)
    run = safe_wandb_init(config, run_id)
    start_time = time.monotonic()
    prior_time = progress.get("training_time_seconds", 0.)
    iterator = iter(train_loader)
    # Resume at the next batch position; replaying a partially completed epoch
    # would change its shuffle, so the checkpoint stores epoch_batch. The
    # domain sampler is stochastic; complete RNG recovery is at step boundary.
    prototype_preflight_done = not run_config["prototype_enabled"]
    micro_batch_size = None
    execution_mode = None
    execution_plan = []
    current_plan_index = 0
    while progress["iteration"] < stop_iteration and progress["no_improve"] < 5:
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
        data_seconds = time.monotonic() - fetch_started
        if not prototype_preflight_done and batch["valid"].any():
            prototype_replay_preflight(model, batch)
            prototype_preflight_done = True
        if micro_batch_size is None and batch["valid"].any():
            single_size, single_seconds, single_candidates = choose_execution_config(
                model, batch, run_config["prototype_enabled"])
            single_checkpointing = base_model(model).gradient_checkpointing
            try:
                dual_size, dual_seconds, dual_candidates = choose_execution_config(
                    parallel_model, batch, run_config["prototype_enabled"],
                    sizes=(2, 4, 8))
            except Exception as exc:
                print("Two-GPU real-batch trial failed:", type(exc).__name__,
                      str(exc)[:240], flush=True)
                dual_size, dual_seconds, dual_candidates = None, float("inf"), {}
            all_candidates = [
                ("single_gpu", model, checkpointing, size, seconds, peak)
                for (checkpointing, size), (seconds, peak) in single_candidates.items()
            ] + [
                ("two_gpu_data_parallel", parallel_model, checkpointing, size,
                 seconds, peak)
                for (checkpointing, size), (seconds, peak) in dual_candidates.items()
            ]
            if dual_seconds < single_seconds * 0.95:
                selected = next(item for item in all_candidates
                                if item[0] == "two_gpu_data_parallel"
                                and item[2:4] == (base_model(parallel_model).gradient_checkpointing,
                                                   dual_size))
            else:
                selected = next(item for item in all_candidates
                                if item[0] == "single_gpu"
                                and item[2:4] == (single_checkpointing, single_size))
            # If a later batch needs more VRAM than the trial, retry that same
            # batch with previously tested configurations using less memory.
            execution_plan = [selected]
            remaining = [item for item in all_candidates if item is not selected]
            while remaining:
                safer = [item for item in remaining
                         if item[5] < execution_plan[-1][5] - 0.01]
                if not safer:
                    break
                next_item = min(safer, key=lambda item: item[4])
                execution_plan.append(next_item)
                remaining.remove(next_item)
            execution_mode, model, checkpointing, micro_batch_size, _, _ = selected
            base_model(model).gradient_checkpointing = checkpointing
            print(f"Execution choice: {execution_mode}; single {single_seconds:.2f}s, "
                  f"two GPUs {dual_seconds:.2f}s on one effective batch; "
                  f"{len(execution_plan)} tested fallback settings", flush=True)
        iteration = progress["iteration"] + 1
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.reset_peak_memory_stats(1)
        cpu_started = time.process_time()
        step_started = time.monotonic()
        iteration_rng = _rng_state()
        iteration_scaler_state = copy.deepcopy(scaler.state_dict())
        while True:
            try:
                parts, grad_norm = train_step(model, batch, optimizer, scaler,
                                              iteration, run_config["prototype_enabled"],
                                              micro_batch_size or 1)
                break
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                # An OOM after unscale_ can leave GradScaler's per-optimizer
                # stage unusable for another attempt at this same iteration.
                scaler = build_grad_scaler()
                scaler.load_state_dict(iteration_scaler_state)
                clear_pixel_features(model)
                gc.collect()
                torch.cuda.empty_cache()
                if current_plan_index + 1 >= len(execution_plan):
                    raise RuntimeError(
                        f"Iteration {iteration} exceeded VRAM in every tested "
                        "execution configuration")
                current_plan_index += 1
                execution_mode, model, checkpointing, micro_batch_size, _, _ = (
                    execution_plan[current_plan_index])
                base_model(model).gradient_checkpointing = checkpointing
                _restore_rng(iteration_rng)
                print(f"GPU OOM at iteration {iteration}; retrying same batch with "
                      f"{execution_mode}, micro {micro_batch_size}, "
                      f"checkpointing {checkpointing}", flush=True)
        step_seconds = time.monotonic() - step_started
        step_cpu_cores = (time.process_time() - cpu_started) / max(step_seconds, 1e-9)
        peak_vram_gib = torch.cuda.max_memory_allocated(device) / 2**30
        gpu1_peak_vram_gib = torch.cuda.max_memory_allocated(1) / 2**30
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
              f"gpu0_peak_alloc_gib {peak_vram_gib:.2f} "
              f"gpu1_peak_alloc_gib {gpu1_peak_vram_gib:.2f} "
              f"micro {micro_batch_size or 1} "
              f"checkpointing {base_model(model).gradient_checkpointing} "
              f"mode {execution_mode} "
              f"{hardware}", flush=True)
        with (output_dir / "step_telemetry.jsonl").open("a", encoding="utf-8") as telemetry:
            telemetry.write(json.dumps({
                "iteration": iteration, "loss": parts["total"],
                "data_wait_seconds": data_seconds,
                "optimizer_step_seconds": step_seconds,
                "step_cpu_cores": step_cpu_cores,
                "peak_allocated_gib": peak_vram_gib,
                "gpu1_peak_allocated_gib": gpu1_peak_vram_gib,
                "physical_micro_batch_size": micro_batch_size or 1,
                "gradient_checkpointing": base_model(model).gradient_checkpointing,
                "execution_mode": execution_mode,
                "gpu_snapshot": hardware}) + "\n")
        validating_now = iteration % validation_interval == 0 or iteration == stop_iteration
        if (iteration % 20 == 0 or iteration == 1) and not validating_now:
            safe_log(run, {"train/total_loss": parts["total"],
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
                           "train/gradient_checkpointing": int(base_model(model).gradient_checkpointing),
                           "train/two_gpu_enabled": int(execution_mode == "two_gpu_data_parallel"),
                           "train/ignored_invalid_samples": parts["ignored_invalid_samples"],
                           "train/ignored_invalid_samples_cumulative": progress["ignored_invalid_samples"],
                           "train/iteration": iteration,
                           "train/epoch": progress["epoch"],
                           "train/runtime_seconds": prior_time + time.monotonic() - start_time,
                           "train/peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
                           "train/gpu1_peak_memory_bytes": torch.cuda.max_memory_allocated(1)},
                     step=iteration)
        if iteration % 500 == 0:
            progress["training_time_seconds"] = prior_time + time.monotonic() - start_time
            checkpoint_path = output_dir / "latest.pt"
            print(f"Saving checkpoint at iter {iteration}: {checkpoint_path}", flush=True)
            write_checkpoint(checkpoint_path, model, optimizer,
                             scheduler, scaler, progress, run_id, python_rng)
            print(f"Checkpoint saved at iter {iteration}: {checkpoint_path} "
                  f"({checkpoint_path.stat().st_size / 1e9:.2f} GB)", flush=True)
        if validating_now:
            scores, truths, images = validation_probabilities(model, val_loader, device)
            threshold = best_east_threshold(scores, truths)
            metrics = metrics_at_threshold(scores, truths, threshold, global_metrics)
            dead = metrics["dead_tree"]
            val_payload = {"val/dead_tree_precision": dead["precision"],
                           "val/dead_tree_recall": dead["recall"],
                           "val/dead_tree_f1": dead["f1"],
                           "val/dead_tree_iou": dead["iou"],
                           "val/threshold": threshold,
                           "val/background_f1": metrics["background"]["f1"],
                           "val/mean_f1": metrics["all"]["f1"],
                           "val/accuracy": metrics["accuracy"]}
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
            print("East validation", iteration, dead, "threshold", threshold)
            if dead["f1"] > progress["best_val_f1"]:
                progress.update(best_val_f1=dead["f1"], best_iteration=iteration,
                                best_threshold=threshold, no_improve=0)
                progress["training_time_seconds"] = prior_time + time.monotonic() - start_time
                write_checkpoint(output_dir / "best.pt", model, optimizer,
                                 scheduler, scaler, progress, run_id, python_rng)
            else:
                progress["no_improve"] += 1
            progress["training_time_seconds"] = prior_time + time.monotonic() - start_time
            write_checkpoint(output_dir / "latest.pt", model, optimizer,
                             scheduler, scaler, progress, run_id, python_rng)
    # West is evaluated once, using the selected East checkpoint and threshold.
    if requested_stop is not None and progress["iteration"] >= stop_iteration:
        print(f"Reached early pilot endpoint at iteration {progress['iteration']}; "
              "evaluating the East-selected best.pt on West", flush=True)
    best_path = output_dir / "best.pt"
    if not best_path.is_file() and resume_checkpoint is not None:
        if progress["best_iteration"] == resumed_iteration:
            best_path = Path(resume_checkpoint)
        else:
            best_path = Path(resume_checkpoint).parent / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(
            f"East-selected best.pt is required for West evaluation. "
            f"Checked {best_path}; attach the matching best checkpoint.")
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    if payload["progress"]["iteration"] != progress["best_iteration"]:
        raise ValueError("Selected best.pt weights do not match the best East iteration")
    base_model(model).load_state_dict(payload["model"], strict=True)
    west = evaluate_fixed_threshold(model, west_loader, device,
                                    payload["progress"]["best_threshold"],
                                    global_metrics, progress_every=100)
    elapsed = prior_time + time.monotonic() - start_time
    peak_memory = torch.cuda.max_memory_allocated(device)
    result = {"best_val_dead_tree_f1": progress["best_val_f1"],
              "best_checkpoint_iteration": progress["best_iteration"],
              "best_threshold": progress["best_threshold"],
              "west_dead_tree_precision": west["dead_tree"]["precision"],
              "west_dead_tree_recall": west["dead_tree"]["recall"],
              "west_dead_tree_f1": west["dead_tree"]["f1"],
              "west_dead_tree_iou": west["dead_tree"]["iou"],
              "west_all_metrics": west, "total_training_time_seconds": elapsed,
              "peak_gpu_memory_bytes": peak_memory,
              "wandb_run_id": run_id, "checkpoint_directory": str(output_dir),
              "tiny_overfit_passed": run_config["tiny_overfit_passed"],
              "sanity_passed": run_config["sanity_passed"],
              "ignored_invalid_training_samples": progress["ignored_invalid_samples"],
              "invalid_only_training_batches": progress["invalid_only_batches"],
              "seed": 42, "train_samples": len(train_loader.dataset),
              "val_samples": len(val_loader.dataset),
              "west_samples": len(west_loader.dataset)}
    result["training_completed"] = progress["iteration"] >= budget
    result["pilot_stop_after_iteration"] = requested_stop
    (output_dir / "pilot_result.json").write_text(json.dumps(result, indent=2))
    safe_log(run, {"test/dead_tree_precision": result["west_dead_tree_precision"],
                   "test/dead_tree_recall": result["west_dead_tree_recall"],
                   "test/dead_tree_f1": result["west_dead_tree_f1"],
                   "test/dead_tree_iou": result["west_dead_tree_iou"],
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
