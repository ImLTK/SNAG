"""Native proposal/pilot EB8 schedule; physical microbatch is selected on GPU."""

import math

from execution_config import validate_execution

POLY_POWER = 0.9
EPOCHS = 40
PROPOSAL_EFFECTIVE_BATCH = 8
CURRENT_EFFECTIVE_BATCH = 8
PROPOSAL_WARMUP_UPDATES = 1500
PROPOSAL_PROTOTYPE_THRESHOLD = 2000
PROPOSAL_VALIDATION_INTERVAL = 2000
PROPOSAL_MAX_UPDATES = 30000
SCHEDULE_VERSION = "proposal_eb8_native_v1"
CHECKPOINT_INTERVAL = 100
EARLY_STOPPING_PATIENCE = 5
AMP_GROWTH_INTERVAL = 2000


def exposure_updates(proposal_updates, current_effective_batch=CURRENT_EFFECTIVE_BATCH):
    """Legacy helper for optional exposure comparisons; unused by native EB8."""
    if type(proposal_updates) is not int or proposal_updates < 0:
        raise ValueError("Proposal update count must be a nonnegative integer")
    if type(current_effective_batch) is not int or current_effective_batch < 1:
        raise ValueError("Current effective batch must be a positive integer")
    # Round (proposal_updates * 8 / current_batch) with integer arithmetic.
    return (2 * proposal_updates * PROPOSAL_EFFECTIVE_BATCH
            + current_effective_batch) // (2 * current_effective_batch)


WARMUP_UPDATES = PROPOSAL_WARMUP_UPDATES
DEFAULT_PROTOTYPE_THRESHOLD = PROPOSAL_PROTOTYPE_THRESHOLD
VALIDATION_UPDATE_CAP = PROPOSAL_VALIDATION_INTERVAL
MAX_UPDATES_CAP = PROPOSAL_MAX_UPDATES


def resolve_training_schedule(training_samples, execution):
    if type(training_samples) is not int or training_samples < 1:
        raise ValueError("Training sample count must be a positive integer")
    execution = validate_execution(execution)
    if execution["effective_batch"] != PROPOSAL_EFFECTIVE_BATCH:
        raise ValueError("The production proposal schedule requires effective batch 8")
    if PROPOSAL_EFFECTIVE_BATCH % execution["microbatch"]:
        raise ValueError("Physical microbatch must divide effective batch 8")

    steps_per_epoch = math.ceil(training_samples / execution["effective_batch"])
    budget = min(MAX_UPDATES_CAP, EPOCHS * steps_per_epoch)
    validation_interval = min(VALIDATION_UPDATE_CAP, steps_per_epoch)
    early_stopping_patience = EARLY_STOPPING_PATIENCE
    min_early_stop_iteration = max(WARMUP_UPDATES, DEFAULT_PROTOTYPE_THRESHOLD + 1)
    return {
        **execution,
        "schedule_version": SCHEDULE_VERSION,
        "proposal_effective_batch": PROPOSAL_EFFECTIVE_BATCH,
        "actual_effective_batch": execution["effective_batch"],
        "exposure_conversion_ratio": 1,
        "proposal_warmup_updates": PROPOSAL_WARMUP_UPDATES,
        "proposal_prototype_threshold_updates": PROPOSAL_PROTOTYPE_THRESHOLD,
        "proposal_validation_interval": PROPOSAL_VALIDATION_INTERVAL,
        "proposal_max_updates": PROPOSAL_MAX_UPDATES,
        "max_updates_cap": MAX_UPDATES_CAP,
        "target_epochs": EPOCHS,
        "training_samples": training_samples,
        "steps_per_epoch": steps_per_epoch,
        "budget_updates": budget,
        "poly_end_update": budget,
        "warmup_updates": WARMUP_UPDATES,
        "poly_power": POLY_POWER,
        "prototype_threshold_updates": DEFAULT_PROTOTYPE_THRESHOLD,
        "prototype_start_update": DEFAULT_PROTOTYPE_THRESHOLD + 1,
        "validation_interval": validation_interval,
        "checkpoint_interval": CHECKPOINT_INTERVAL,
        "early_stopping_patience": early_stopping_patience,
        "min_early_stop_iteration": min_early_stop_iteration,
        "amp_growth_interval": AMP_GROWTH_INTERVAL,
    }


def require_same_schedule(recorded, selected):
    keys = (
        "schedule_version", "proposal_effective_batch", "actual_effective_batch",
        "exposure_conversion_ratio", "proposal_warmup_updates",
        "proposal_prototype_threshold_updates", "proposal_validation_interval",
        "proposal_max_updates", "max_updates_cap", "target_epochs", "poly_end_update",
        "effective_batch", "microbatch", "checkpointing", "training_samples",
        "steps_per_epoch", "budget_updates", "warmup_updates", "poly_power",
        "prototype_threshold_updates", "prototype_start_update",
        "validation_interval", "checkpoint_interval",
        "early_stopping_patience", "amp_growth_interval",
    )
    if not isinstance(recorded, dict):
        raise ValueError("Checkpoint is missing training schedule metadata")
    for key in keys:
        if recorded.get(key) != selected[key]:
            raise ValueError(
                f"Training schedule mismatch for {key}: "
                f"recorded {recorded.get(key)!r}, selected {selected[key]!r}"
            )


def print_training_schedule(schedule):
    print("TRAINING SCHEDULE", flush=True)
    print(f"schedule_version: {schedule['schedule_version']}", flush=True)
    print(f"proposal_effective_batch: {schedule['proposal_effective_batch']}", flush=True)
    print(f"actual_effective_batch: {schedule['actual_effective_batch']}", flush=True)
    print(f"exposure_conversion_ratio: {schedule['exposure_conversion_ratio']}", flush=True)
    print(f"effective_batch: {schedule['effective_batch']}", flush=True)
    print(f"microbatch: {schedule['microbatch']}", flush=True)
    print(f"accumulation_steps: {schedule['effective_batch'] // schedule['microbatch']}", flush=True)
    print(f"steps_per_epoch: {schedule['steps_per_epoch']}", flush=True)
    print(f"budget_updates: {schedule['budget_updates']}", flush=True)
    print(f"max_updates_cap: {schedule['max_updates_cap']}", flush=True)
    print(f"poly_end_update: {schedule['poly_end_update']}", flush=True)
    print(f"warmup_updates: {schedule['warmup_updates']}", flush=True)
    print(f"prototype_start_update: {schedule['prototype_start_update']}", flush=True)
    print(f"validation_every: {schedule['validation_interval']}", flush=True)
    print(f"checkpoint_every: {schedule['checkpoint_interval']}", flush=True)
    print(f"early_stop_patience: {schedule['early_stopping_patience']}", flush=True)
    if "min_early_stop_iteration" in schedule:
        print(f"min_early_stop_iteration: {schedule['min_early_stop_iteration']}", flush=True)
    print(f"checkpointing: {schedule['checkpointing']}", flush=True)
