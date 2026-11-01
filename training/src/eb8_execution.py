"""Choose physical execution on the target GPU without changing EB8 science."""

import gc
import json
from pathlib import Path

import torch

from execution_config import validate_execution
from pilot_runtime import build_grad_scaler, build_optimizer, train_step
from training_schedule import DEFAULT_PROTOTYPE_THRESHOLD


def select_execution(model, batch, prototype_enabled, rng_state, restore_rng,
                     audit_path, minimum_free_gib=1.0):
    device = batch["rgb"].device
    if device.type != "cuda" or "RTX 4090" not in torch.cuda.get_device_name(device):
        raise RuntimeError("Production EB8 physical trial requires an RTX 4090")
    if len(batch["rgb"]) != 8:
        raise ValueError("Physical trial requires one full effective batch of 8")
    total = torch.cuda.get_device_properties(device).total_memory
    minimum_free = max(int(minimum_free_gib * 2**30), int(total * 0.05))
    saved_rng = rng_state()
    original_checkpointing = model.gradient_checkpointing
    trials = []
    selected = None
    try:
        for size in (8, 4, 2, 1):
            for checkpointing in (False, True):
                model.gradient_checkpointing = checkpointing
                optimizer = None
                scaler = None
                result = {"microbatch": size, "checkpointing": checkpointing,
                          "accumulation_steps": 8 // size}
                try:
                    restore_rng(saved_rng)
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    optimizer = build_optimizer(model)
                    # AdamW allocates its real momentum/variance state at step.
                    # lr=0 leaves model weights unchanged during this trial.
                    for group in optimizer.param_groups:
                        group["lr"] = 0.0
                    scaler = build_grad_scaler()
                    iteration = (DEFAULT_PROTOTYPE_THRESHOLD + 1
                                 if prototype_enabled else 1)
                    parts, grad_norm = train_step(
                        model, batch, optimizer, scaler, iteration,
                        prototype_enabled, micro_size=size,
                        prototype_threshold=DEFAULT_PROTOTYPE_THRESHOLD,
                    )
                    if prototype_enabled and not parts["proto_valid"]:
                        raise RuntimeError("Selected EB8 trial batch did not activate a valid prototype loss")
                    torch.cuda.synchronize(device)
                    reserved = torch.cuda.max_memory_reserved(device)
                    allocated = torch.cuda.max_memory_allocated(device)
                    result.update(status="passed", peak_allocated_bytes=allocated,
                                  peak_reserved_bytes=reserved,
                                  free_headroom_bytes=total-reserved,
                                  grad_norm=grad_norm, loss=parts["total"],
                                  prototype_active=parts["proto_active"],
                                  prototype_valid=parts["proto_valid"])
                    if total - reserved < minimum_free:
                        result["status"] = "insufficient_headroom"
                    elif not torch.isfinite(torch.tensor(parts["total"])):
                        raise FloatingPointError("Nonfinite EB8 physical trial loss")
                except torch.cuda.OutOfMemoryError:
                    result["status"] = "oom"
                except FloatingPointError:
                    result["status"] = "numerical_failure"
                    trials.append(result)
                    raise
                finally:
                    if optimizer is not None:
                        optimizer.zero_grad(set_to_none=True)
                    model._last_mask_features = None
                    del optimizer, scaler
                    gc.collect()
                    torch.cuda.empty_cache()
                trials.append(result)
                print("EB8 PHYSICAL TRIAL", json.dumps(result), flush=True)
                if result["status"] == "passed":
                    selected = validate_execution({
                        "effective_batch": 8, "microbatch": size,
                        "checkpointing": checkpointing,
                        "policy": "largest RTX 4090 real-batch AdamW trial with VRAM headroom",
                    })
                    break
            if selected is not None:
                break
    finally:
        restore_rng(saved_rng)
        model.gradient_checkpointing = original_checkpointing
    audit = {"gpu": torch.cuda.get_device_name(device),
             "gpu_total_bytes": total, "minimum_free_bytes": minimum_free,
             "effective_batch": 8, "trials": trials, "selected": selected}
    path = Path(audit_path)
    path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if selected is None:
        raise RuntimeError("No physical microbatch passed the EB8 real-GPU trial")
    print("SELECTED EB8 EXECUTION", json.dumps(selected), flush=True)
    return selected
