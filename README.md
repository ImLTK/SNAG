# TreeFinder East→West segmentation pilot

This repository shares a Kaggle pilot for dead-tree segmentation across the TreeFinder East→West geographic split. It trains on Eastern US tiles, chooses its checkpoint on Eastern validation tiles, and evaluates Western tiles afterward. The proposed model uses a frozen DINOv2 ViT-L backbone, Reins, a spectral branch, Mask2Former decoding, boundary refinement, and a training-only masked-image objective.

**Current evidence:** the saved early checkpoint at iteration 3,123 reported West dead-tree F1 **0.389389** at an East-selected threshold of **0.617780**. This is an early result, not a completed 30,000-iteration comparison. The [audit](EW_EARLY_WEST_AUDIT_REPORT.md) explains what the saved aggregate result does and does not prove.

## Run on Kaggle

| Notebook | Use |
|---|---|
| [Two-GPU training](TreeFinder_EW_Kaggle_dual_gpu.ipynb) | Main training and East-validation pilot. |
| [Standalone checkpoint evaluation](TreeFinder_EW_Kaggle_best_checkpoint_eval.ipynb) | Evaluate an uploaded `best.pt` on West with the fixed `probability > 0.5` comparison. |
| [Single-GPU training](TreeFinder_EW_Kaggle_all_in_one.ipynb) | Alternative when two GPUs are unavailable. |

1. Attach the released TreeFinder dataset, the complete decoded cache, and the appropriate checkpoint as described in [ASSETS.md](ASSETS.md).
2. Enable a Kaggle GPU and Internet. The notebooks install their pinned Python/PyTorch/MMCV environment and download official DINOv2 weights unless you provide a local weight path.
3. Edit the notebook's **Pilot controls and reproducibility** cell for your Kaggle input paths, W&B account if used, and intended training endpoint. Run cells in order.

The notebooks contain their required pilot and pinned upstream code. The files in [source](source) are readable copies for review; the notebooks do **not** import them from this GitHub repository at runtime. Editing those copies alone will not change the embedded notebook code.

## Inputs kept outside GitHub

The tile dataset, decoded `.npy` cache, `best.pt`/`latest.pt` checkpoints, and pretrained weights are too large or separately distributed. Attach them as Kaggle datasets or artifacts. Their exact filenames and expected layout are in [ASSETS.md](ASSETS.md). The original PDFs are references, not runtime inputs.

## Protocol and limitations

The pilot uses the released TreeFinder East and West **state groups**, with seed 42 for its 10% East validation split. The reproduced TreeFinder run used seed 2025, so individual Eastern training and validation tiles are not identical. The reviewed code uses West only for final evaluation; the saved JSON does not include per-tile predictions for an independent coverage check. The fixed-0.5 evaluator is a follow-up comparison after the earlier West result was viewed.

See the [architecture compliance specification](ARCHITECTURE_COMPLIANCE_SPECIFICATION.md), [audit](EW_EARLY_WEST_AUDIT_REPORT.md), and [saved aggregate result](results/early_west_result_east_threshold.json). The saved result reports 6,240 West tiles and is not a replacement for the original predictions or a full-training result.

## License and attribution

Original pilot code and documentation use [MIT](LICENSE). Embedded TreeFinder material remains under [CC BY 4.0](licenses/TREEFINDER_CC_BY_4_0.txt), and embedded CrossEarth material remains under [MIT](licenses/CROSS_EARTH_MIT.txt). See [third-party notices](THIRD_PARTY_NOTICES.md).
