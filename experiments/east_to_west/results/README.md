# Saved aggregate result

`early_west_result_east_threshold.json` is the user-supplied standalone West evaluation output from the East-selected iteration-3,123 checkpoint. It uses threshold 0.6177797913551331 and contains aggregate TP/FP/FN/TN counts. The JSON's `training_completed: false` was hardcoded by that evaluator version and does not identify the training session's final step.

The [audit report](../EW_EARLY_WEST_AUDIT_REPORT.md) independently recomputes the reported metrics from those counts and records the remaining evidence gaps. Raw predictions, per-tile IDs, checkpoints, and a fixed-0.5 result have not been provided for this repository.
