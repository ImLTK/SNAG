# TreeFinder E→W early checkpoint evaluation: audit report

**Audit date:** 2026-10-22
**Result inspected:** `results/early_west_result_east_threshold.json` (copied unchanged from the user-provided `early_west_result.json`)
**Result SHA-256:** `7BDB81D57A7034899CD5F9EFEC9F7C3BB905397C26B6F68D42510688157B2736`
**Scope:** Saved result JSON and the locally available pilot, standalone evaluator, and reproduced TreeFinder notebook code. The Kaggle training log, `best.pt`, tile ID manifests, and per-tile predictions were not supplied.

## Result recorded in the JSON

| Field | Value |
|---|---:|
| Task / seed | E→W / 42 |
| Best checkpoint iteration | 3,123 |
| Best East validation dead-tree F1 | 0.4950595924 |
| Saved East-selected threshold | 0.6177797914 |
| Reported West tiles | 6,240 |
| West dead-tree precision | 0.3444221704 |
| West dead-tree recall | 0.4478616891 |
| West dead-tree F1 | 0.3893889759 |
| West dead-tree IoU | 0.2417651316 |

## Answers to the ten audit questions

1. **Why is `training_completed` false?** The evaluator version that produced this JSON wrote `false` unconditionally. It evaluated an uploaded `best.pt` without performing training. This field does not record the source training session's final iteration or termination reason. The saved best checkpoint at 3,123 is below the intended 30,000-step budget, but the result file does not establish the last training step. The current evaluator generator uses `null` and an explanatory note instead.

2. **Is the E→W split identical to the reproduced TreeFinder E→W split?** **Geographic state membership: yes. Exact East train/validation tile membership: no claim of identity.** The pilot reuses the released E→W state lists and `StateSplitDataset` constructor. That constructor applies `train_test_split(..., test_size=0.1, random_state=seed)` to East tiles. The reproduced run uses seed 2025; this pilot uses seed 42. The two East partitions are therefore expected to differ. Both produce the recorded 8,324 East train / 925 East validation / 6,240 West test counts on the same released dataset. Tile ID manifests from both executions would be required for a direct set comparison.

3. **Which regions enter each phase?** The training notebook constructs `train_data` from the East training split, `val_data` from the East validation split, and `west_data` from the West test split. The split constructor asserts disjoint tile IDs and East/West state groups. The runtime count shown in the prior Kaggle logs was 8,324 / 925 / 6,240. The supplied JSON independently reports only the West dataset size.

4. **Was West never used for selection?** In the reviewed code, **West labels and West performance do not select the checkpoint, threshold, early-stop point, or model hyperparameters**. East validation F1 updates `best.pt`, East validation scores set `best_threshold`, and the early-stop counter tracks East validation improvements. The training routine evaluates West after selection; the standalone routine reads the selected checkpoint and threshold. This is a code-path finding. The files cannot certify every manual decision made outside the code after a West score became visible.

5. **Are validity/255 pixels ignored in all metrics?** In the reviewed quantitative paths, **yes**. The TreeFinder loader identifies label 255 as no-data. East validation retains only `original_valid` pixels. West TP, FP, FN, and TN each require `original_valid`; dead-tree, background, macro, and accuracy metrics derive from those counts. The tiny-overfit F1 also applies the mask. From the JSON, TP+FP+FN+TN = **202,788,541 counted pixels**. If all 6,240 tiles were processed, their 313,098,240 pixel positions include **110,309,699 excluded positions** (35.23%). The JSON does not store the validity masks needed to audit each exclusion independently.

6. **Does `west_dead_tree_f1` use TreeFinder's dead-tree F1 definition?** **Yes, for the metric formula.** Both the released TreeFinder evaluator and the pilot pool valid-pixel class-1 TP/FP/FN globally, calculate precision and recall, then calculate their harmonic mean with a `1e-6` denominator adjustment. TreeFinder's released inference uses a fixed 0.5 threshold; this pilot uses an East-selected 0.6177797914 threshold. Thus the F1 *definition* matches, while the threshold protocol differs. Official evaluator: <https://raw.githubusercontent.com/zhwang0/treefinder/main/exps/evaluate.py>.

7. **Were all 6,240 West tiles evaluated?** The JSON reports `west_samples=6240`, and the reviewed evaluator asserts that dataset length before evaluation. Its result-writing path executes after the West loader loop completes. This supports complete evaluation **if the reviewed loop is the one that produced the file**. The JSON records neither a separate `processed_tiles` counter nor tile IDs, so the file by itself cannot independently prove 6,240 completed inferences. The supplied JSON also lacks execution-mode fields present in the current evaluator generator, so its exact executed revision is not established by this file.

8. **Did threshold 0.61778 come only from East validation?** The JSON records **0.6177797913551331**, which rounds to 0.61778. In the reviewed training code, `best_east_threshold` receives only East validation scores and labels; `best.pt` saves that threshold, and standalone West evaluation reads it without fitting a West threshold. The JSON alone cannot independently verify the checkpoint contents or rerun the East search. That requires `best.pt` and East validation predictions or logs.

9. **Do TP/FP/FN reproduce the metrics independently?** **Yes, at the aggregate-arithmetic level.** The JSON records TP=222,495; FP=423,500; FN=274,299; TN=201,868,247. Independent calculation gives precision **0.3444221704497025**, recall **0.44786168914993363**, F1 **0.3893889758697112**, IoU **0.2417651315772549**, and accuracy **0.9965589820975091**, exactly matching the stored values when TreeFinder's `1e-6` rule is applied. The algebraic `2TP/(2TP+FP+FN)` value is 0.3893894673; the ~0.00000049 difference is solely the released evaluator's extra epsilon in the harmonic-mean denominator. **Prediction-level recount remains impossible:** the standalone evaluator did not save per-pixel prediction masks, labels, or validity masks.

10. **Why did the run stop around iteration 3,123 instead of the intended schedule?** The result does **not** show that training stopped at 3,123. It shows that the evaluated `best.pt` was selected at 3,123. With 8,324 East training tiles and effective batch 8, the sampler has 1,041 steps per epoch. Validations occur at 1,041, 2,082, and 3,123; the reviewed full training budget is `min(30000, 40 × 1041) = 30000`. For a fresh run, five non-improving validations cannot trigger early stopping by the third validation. A manual stop, Kaggle time limit, or runtime error is possible, but none can be identified from this JSON. The exact executed notebook, later training log, and `latest.pt` progress are needed to establish the final step and cause.

## Overall conclusion and remaining evidence

The saved West result is arithmetically consistent with the released TreeFinder dead-tree metric and with valid-pixel counting. The reviewed code keeps East data in training/validation selection and West data in final evaluation. Exact East tile membership differs by seed from the reproduced run, and the JSON cannot by itself prove per-tile West coverage, threshold provenance, prediction-level counts, or why training ended. Preserve this result as an **early-checkpoint E→W test**, not a completed 30,000-step comparison.

To close the remaining audit points, retain the exact executed notebook, `best.pt`, `latest.pt`, the training log after iteration 3,123, both split tile-ID manifests, and per-tile prediction/validity outputs (or rerun inference with an audit export).
