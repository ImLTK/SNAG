# Reproduce or audit a SNAG run

## Start with the CPU-only checks

From the repository root, use Python 3.11:

```bash
python -m unittest discover -s training -p test_reproduction.py
python training/run_assignment.py --task e_to_w --data ./data/treefinder \
  --output ./output --plan
```

The plan lists seeds 42, 2025 and 2026 for Random, E→W and Climate, and seed 42 for other shifts. Add `--seed 42` for one seed. Running the plan does not access data, train or contact W&B. Removing `--plan` launches all listed jobs. These may use substantial GPU time.

## SNAG training and checkpoint evaluation

The reference source setup is Linux, Python 3.11, one RTX 4090, and a CUDA 12.8 development image. Obtain TreeFinder from its [original release](https://www.kaggle.com/datasets/zhihaow/tree-finder); point `--data` at the release root containing `tile_info224_v3.csv`, `tile_info224_v3_aux.csv` and the released TIFF tree. Use the publisher's metadata unchanged.

From the repository root:

```bash
(cd training && bash setup_4090.sh)
export SNAG_ALLOW_NO_WANDB=1
# Leave WANDB_API_KEY unset and do not copy the team .env to run without W&B.
training/.venv/bin/python training/preflight.py
training/.venv/bin/python training/run_task.py --scenario e_to_w --seed 42 \
  --spectral-mode nir_ndvi_only --data /path/to/treefinder --output ./output
```

- Use `--spectral-mode rgb_nir_ndvi` for SNAG–5ch. To reproduce Table 2, add one of the committed `--ablation-config configs/ablation/*.json` files, use seed 42 and E→W or Climate, and keep the appropriate NIR–NDVI setting. The ablation JSON's `training` block is explanatory; the schedule is defined in [training_schedule.py](training/src/training_schedule.py).
- A completed run goes under `<output>/<ablation-id>/<spectral-mode>/<loss-strategy>/<scenario>/seed_<seed>/`. Do not move historical checkpoints into this layout to force-resume. Resume checks the original code/split/config/schedule metadata. Use the original snapshot for historic resumption and provide the original `identity.json` with the source checkpoint.
- `--checkpoints-only` exports `best.pt`, `last.pt`, their digests and a completion record. To evaluate a newly exported run, use the **same scenario, seed, spectral mode, ablation config and loss strategy**, remove `--checkpoints-only`, and add `--evaluate-checkpoint /path/to/export/best.pt`. Keep `identity.json`, `checkpoint_export.json` and the SHA-256 sidecar alongside the checkpoint. This scores the selected model on the held-out data, with no training. An older export that discarded lineage sidecars is not accepted as a verified new export.
- Only load checkpoints you trust. Full training checkpoints can contain serialized Python objects. Put private paths, credentials, TIFFs, caches and large checkpoints outside the release.
- Read `identity.json`, `split.json`, `numbers_audit.json` and the result JSON for provenance. Fixed test metrics use `p > 0.5`; tuned test metrics use `p >= tau` with `tau` chosen on source validation. The legacy field `west_all_metrics` means the test domain for that scenario, not always West. `summarize.py` reports both operating points and will not average incomplete seed sets.

The older [Vast team notes](training/HUONG_DAN_SU_DUNG.md) and [pilot asset instructions](ASSETS.md) describe historical mounts/commands. The Kaggle notebooks contain embedded source bundles and may differ from `training/`; use the exact executed notebook/version and retain its source hash for historical results.

## DINOv2-L baseline evaluation

The baseline training notebooks use `--skip-test`; completing the training notebook is not a test result. Run the separate evaluation (in the compatible baseline environment used by the notebook):

```bash
python treefinder_dinol16_scenario_notebooks/src/run.py \
  --config treefinder_dinol16_scenario_notebooks/src/config_scenarios.yaml \
  --stage evaluate --scenario e_to_w --seed 42 --data-root /path/to/treefinder \
  --output-dir ./output/baseline/e_to_w/seed_42 \
  --checkpoint /path/to/trusted/best.pt \
  --eval-output ./output/baseline/e_to_w/seed_42/paper_result.json
```

Pin `dino_revision` and `mask2former_revision` to the **original** recorded Hugging Face revisions for an exact repeat, using the run's `environment.json` and checkpoint metadata if available. A config that uses `main` is not a historical pin. The evaluator rejects incompatible checkpoint identity or split information when present and refuses an audited export if the checkpoint does not record its scenario, seed, and split digest. Retain the exact original outputs or explicitly mark these runs as unresolved. Do not assign a new model hash to an old run.

## Build Tables 1–3 from recorded results

1. Copy [paper_manifest.example.json](training/paper_manifest.example.json) into a local results directory. Add a run's `variant`, `scenario`, numerical `seed`, `result` path (relative to the manifest or absolute), and a `provenance` object with `result_sha256`, `split_sha256`, `checkpoint_sha256`, and the exact `source_commit` (40-character Git SHA). For an embedded historical notebook, record the corresponding source snapshot and notebook version/hash separately; do not claim it ran current HEAD. Use real provenance or leave the row missing. Use `dinov2_l`, `5channels`, `nir_ndvi` or the four IDs in the ablation configs.
2. For an original SNAG JSON lacking `ablation_flags` or `loss_strategy`, add those fields to `provenance` only when recovered from its original run identity. Do not replace an original tuned result with fixed `0.5`, or fill missing runs with manuscript numbers. For historical DINOv2-L, retain the raw evidence and prepare a separate normalized JSON only if it supports the exact scenario/seed, `variant: "dinov2_l"`, `status: "completed"`, `threshold_fixed: 0.5`, `threshold_tuned`, both `metrics_fixed_0p5` and `metrics_tuned` objects (each `f1`, `precision`, `recall`, `iou` as fractions), and original `checkpoint_sha256` and `split_sha256`. If confusion counts exist, retain both sets with the raw evidence. Independently verify original table metrics and retain config, split IDs and environment when sharing permits.
3. Published comparison values are a separate dataset. For each scenario, use the source's actual `f1` fraction, `model`, `citation` and, where reported, `sample_std`. This is a published reference, not a reproduced run. The published Random split is fixed; the local Random test membership can vary with seed.
4. Build the tables and spot-check one row at each threshold against its original result:

```bash
python training/paper_tables.py --manifest ./output/paper_manifest.json \
  --output ./output/paper_tables.json --require-complete
```

Without `--require-complete`, the same output is an inventory of missing runs and any cells that can already be verified. Checksums bind listed files to the manifest; they do not establish the truth of a manually supplied provenance claim. Results are fractions, and sample standard deviation uses `ddof=1`. The seven-shift means exclude Random. Before citing a release, rebuild from authentic artifacts, verify a fresh setup and a trusted checkpoint evaluation without team credentials, confirm what can be shared, and cite an immutable version.
