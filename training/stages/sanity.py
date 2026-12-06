import gc
assert RUN_SANITY_CHECK or not RUN_FULL_TRAINING
if RUN_SANITY_CHECK and RESUME_CHECKPOINT is None:
    sanity_model = TreeFinderDGModel(converted_dino, MODEL_CONFIG, **MODEL_KWARGS).to(DEVICE)
    assert_parameter_policy(sanity_model)
    sanity_batches = iter(train_loader)
    for _ in range(len(train_loader)):
        real_east_batch = next(sanity_batches)
        if real_east_batch["valid"].any():
            break
    else:
        raise ValueError("No valid East training pixels reached the sanity gate")
    SANITY_PASSED = sanity_and_gradient(sanity_model, real_east_batch, DEVICE)
    del sanity_model, real_east_batch
    gc.collect(); torch.cuda.empty_cache()
    batch_sampler.set_epoch(0, 0)
else:
    SANITY_PASSED = RESUME_CHECKPOINT is not None
