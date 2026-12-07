assert RUN_TINY_OVERFIT_TEST or not RUN_FULL_TRAINING
if RUN_TINY_OVERFIT_TEST and RESUME_CHECKPOINT is None:
    tiny_model = TreeFinderDGModel(converted_dino, MODEL_CONFIG, **MODEL_KWARGS).to(DEVICE)
    TINY_RESULT = tiny_overfit(tiny_model, tiny_data, domain_info["positive"],
                               DEVICE, global_metrics, steps=200)
    del tiny_model
    gc.collect(); torch.cuda.empty_cache()
else:
    TINY_RESULT = {"passed": RESUME_CHECKPOINT is not None,
                   "reason": "resume from prior checked experiment"}
