# SNAG East→West seed-42 pilot

This folder contains the current implementation of the proposed architecture for TreeFinder E→W. It trains on East, selects on East validation, and evaluates on held-out West. This is a single early pilot, not the complete paper benchmark.

- [Two-GPU Kaggle training](TreeFinder_EW_Kaggle_dual_gpu.ipynb)
- [Single-GPU Kaggle training](TreeFinder_EW_Kaggle_all_in_one.ipynb)
- [Standalone fixed-0.5 evaluation](TreeFinder_EW_Kaggle_best_checkpoint_eval.ipynb)
- [Early West result audit](EW_EARLY_WEST_AUDIT_REPORT.md)
- [Saved aggregate result](results/early_west_result_east_threshold.json)

Required Kaggle datasets, cache files, and checkpoints are listed in the repository [asset guide](../../ASSETS.md).
