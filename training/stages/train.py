assert SANITY_PASSED and TINY_RESULT["passed"]
if RUN_FULL_TRAINING:
    seed_all(SEED)
    batch_sampler.set_epoch(0, 0)
    model = TreeFinderDGModel(converted_dino, MODEL_CONFIG, **MODEL_KWARGS).to(DEVICE)
    PARAMETER_COUNTS = assert_parameter_policy(model)
    import pilot_runtime
    calibration_rng = rng_state()
    probe = to_device(next(iter(train_loader)), DEVICE)
    execution = SELECTED_EXECUTION
    if LOSS_STRATEGY == FIXED_LOSS_STRATEGY:
        from execution_config import validate_execution, require_effective_batch
        execution = validate_execution(execution)
        require_effective_batch(probe, execution)
        model.gradient_checkpointing = execution['checkpointing']
        print('FIXED EXECUTION', execution, flush=True)
    else:
        model.gradient_checkpointing = execution['checkpointing']
    selected_batch = execution['effective_batch']
    from training_schedule import require_same_schedule, resolve_training_schedule
    training_schedule = TRAINING_SCHEDULE
    require_same_schedule(
        training_schedule,
        resolve_training_schedule(len(train_data), execution),
    )
    if LOSS_STRATEGY != FIXED_LOSS_STRATEGY:
        pilot_runtime.configure_training_schedule(training_schedule)
    del probe
    gc.collect(); torch.cuda.empty_cache()
    restore_rng(calibration_rng)
    batch_sampler = EastDomainBatchSampler(domain_info, len(train_data), batch_size=selected_batch, seed=SEED)
    train_loader = DataLoader(train_data, batch_sampler=batch_sampler, num_workers=0,
                             pin_memory=True, generator=torch.Generator().manual_seed(SEED))
    actual_config = {
        "task": PILOT_TASK, "seed": SEED,
        "ablation_id": ABLATION_ID,
        "ablation_flags": ABLATION_FLAGS,
        "spectral_mode": SPECTRAL_MODE,
        "loss_strategy": LOSS_STRATEGY,
        "execution_policy": execution['policy'],
        "execution": execution,
        "training_schedule": training_schedule,
        "schedule_version": training_schedule["schedule_version"],
        "proposal_effective_batch": training_schedule["proposal_effective_batch"],
        "actual_effective_batch": training_schedule["actual_effective_batch"],
        "exposure_conversion_ratio": training_schedule["exposure_conversion_ratio"],
        "max_updates_cap": training_schedule["max_updates_cap"],
        "poly_end_update": training_schedule["poly_end_update"],
        "steps_per_epoch": training_schedule["steps_per_epoch"],
        "budget_updates": training_schedule["budget_updates"],
        "warmup_updates": training_schedule["warmup_updates"],
        "prototype_activation_step": training_schedule["prototype_start_update"],
        "validation_interval": training_schedule["validation_interval"],
        "checkpoint_interval": training_schedule["checkpoint_interval"],
        "early_stopping_patience": training_schedule["early_stopping_patience"],
        "effective_batch_size": selected_batch,
        "micro_batch_size": execution['microbatch'],
        "gradient_checkpointing": execution['checkpointing'],
        "wandb_project": WANDB_PROJECT, "wandb_entity": WANDB_ENTITY,
        "wandb_run_name": WANDB_RUN_NAME,
        "input_size": 512, "backbone": "frozen DINOv2 ViT-L patch16",
        "backbone_blocks": 24, "reins_tokens_per_layer": 100,
        "reins_rank": 16, "injector_blocks": [8, 12, 16, 24],
        "spectral_channels": 5, "decoder_queries": 100,
        "decoder_layers": 9, "mim_mask_ratio": 0.7,
        "mim_block_pixels": 32, "random_scale_distribution": SCALE_DISTRIBUTION,
        "prototype_enabled": domain_info["prototype_enabled"],
        "prototype_domain_key": domain_info["key"],
        "minimum_resume_iteration": MIN_RESUME_ITERATION,
        "pilot_stop_after_iteration": PILOT_STOP_AFTER_ITERATION,
        "max_runtime_hours": MAX_RUNTIME_HOURS,
        "checkpoints_only": CHECKPOINTS_ONLY,
        "source_spectral_stats": stats,
        "dino_checkpoint_sha256": DINO_CHECKPOINT_SHA256,
        "accumulation_steps": selected_batch // execution['microbatch'],
        "parameter_counts": PARAMETER_COUNTS,
        "sanity_passed": SANITY_PASSED,
        "tiny_overfit_passed": TINY_RESULT["passed"],
        "upstream_cross_earth_commit": "644a5a1b3c01b2e5531820b5291d4397597f75de",
        "treefinder_release_commit": TREEFINDER_RELEASE_COMMIT,
    }
    write_runtime_audit(Path(OUTPUT_ROOT)/'numbers_audit.json', model, actual_config,
                        CFG, MODEL_CONFIG, BASE_DATASETS, TILE_IDS)
    prelaunch = {
        "gpu": torch.cuda.get_device_name(DEVICE),
        "gpu_total_bytes": torch.cuda.get_device_properties(DEVICE).total_memory,
        "execution": execution,
        "accumulation_steps": selected_batch // execution['microbatch'],
        "physical_trial": EXECUTION_AUDIT,
        "schedule": training_schedule,
        "peak_learning_rate": 1e-4,
        "initial_scheduler_learning_rate": 1e-4 / min(
            training_schedule["warmup_updates"],
            max(1, training_schedule["budget_updates"] - 1)),
        "objective": LOSS_STRATEGY,
        "split_counts": {key: len(value) for key, value in BASE_DATASETS.items()},
        "source_spectral_stats": stats,
        "parameter_counts": PARAMETER_COUNTS,
        "dino_checkpoint_sha256": DINO_CHECKPOINT_SHA256,
        "sanity_passed": SANITY_PASSED,
        "tiny_overfit": TINY_RESULT,
        "output_root": str(OUTPUT_ROOT),
        "wandb_run_name": WANDB_RUN_NAME,
    }
    (Path(OUTPUT_ROOT) / "prelaunch_report.json").write_text(
        json.dumps(prelaunch, indent=2, default=str), encoding="utf-8")
    print("FINAL PRE-LAUNCH REPORT", json.dumps(prelaunch, indent=2, default=str), flush=True)
    RESULT = training_loop(model, train_loader, val_loader, west_loader, DEVICE,
                           global_metrics, rng_state, restore_rng,
                           OUTPUT_ROOT, actual_config, RESUME_CHECKPOINT)
    print(json.dumps(RESULT, indent=2))
    # Attach the same identity used for checkpoint checks before publishing artifacts.
    RESULT.update(scenario=PILOT_TASK, ablation_id=ABLATION_ID, ablation_flags=ABLATION_FLAGS,
                  spectral_mode=SPECTRAL_MODE, seed=SEED, loss_strategy=LOSS_STRATEGY)
    identity_path = Path(OUTPUT_ROOT) / "identity.json"
    if identity_path.is_file():
        identity_payload = json.loads(identity_path.read_text(encoding="utf-8"))
        RESULT.update(split_sha256=identity_payload["split_sha256"],
                      config_sha256=identity_payload["config_sha256"])
    def write_result(name, result):
        path = Path(OUTPUT_ROOT) / name
        staging = path.with_suffix(".json.tmp")
        staging.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        staging.replace(path)
    if RESULT.get("status") == "completed_checkpoints_only":
        write_result("checkpoint_export.json", RESULT)
        print("Checkpoint export has weights and provenance; no test metrics were computed.", flush=True)
    elif RESULT.get("status") == "paused_for_time_limit":
        write_result("session_status.json", RESULT)
    else:
        RESULT["test_domain_metrics"] = RESULT["west_all_metrics"]
        RESULT["test_domain_metrics_fixed_0p5"] = RESULT["test_all_metrics_fixed_0p5"]
        RESULT["note"] = "west_* are legacy key names; split.json identifies the test domain"
        write_result("result.json", RESULT)
else:
    print("Full training disabled; no West result exists.")
