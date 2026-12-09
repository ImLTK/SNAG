# External assets for the historical E→W Kaggle pilot

For the paper-mode launcher and current result lineage, see [the reproduction guide](REPRODUCIBILITY.md).

The repository contains the notebook code and its embedded TreeFinder/CrossEarth source. It does **not** contain the large data, cache arrays, or trained weights. Attach them as Kaggle input datasets and edit the notebook control paths to match your own mounts.

## 1. TreeFinder dataset — required for all runs

Get the [released TreeFinder Kaggle dataset](https://www.kaggle.com/datasets/zhihaow/tree-finder). The notebook's resolver looks for `tile_info224_v3.csv` and verifies tile filenames under `tiles224_v3/` or `tiles224_v3/tiles224_v3/`. The expected files are:

```text
tree-finder/
├── tile_info224_v3.csv
├── tile_info224_v3_aux.csv       # optional climate-domain metadata; state fallback exists
└── tiles224_v3/
    └── tiles224_v3/
        └── *.tif                 # released five-band tiles, including labels
```

Use the original released metadata and TIFFs. Their contents define the split and validity mask. The full dataset is needed even when the decoded cache is attached because the notebook resolves and checks the original paths.

## 2. Decoded tile cache — required by the current notebook controls

The current controls set `CACHE_SOURCE_ROOT` to a mounted cache. Upload the **entire** `decoded_tiles_v1` directory produced by a prior Kaggle run, keeping these four files together. If you have `east_source_scan_seed42.json`, include it beside the cache directory to avoid repeating the East statistics scan:

```text
treefinder_dg_seed42/
├── east_source_scan_seed42.json   # recommended; reusable East statistics
└── decoded_tiles_v1/
    ├── manifest.json
    ├── train.npy
    ├── val.npy
    └── test.npy
```

The manifest records tile order, split counts, dtype, and path digests. The loader checks it against the current split before reuse. Do not rename or independently reorder the arrays. Set `CACHE_SOURCE_ROOT` to the directory containing `manifest.json`, not to the manifest file. The original experiment used `/kaggle/input/datasets/kiet1106/treefinder-cache/treefinder_dg_seed42/decoded_tiles_v1`; other users must replace that path. To build a new cache from the TIFFs, set `CACHE_SOURCE_ROOT = None` and allow the initial preprocessing pass to finish.

## 3. Checkpoint — choose according to the task

| Task | File to attach | Notebook setting |
|---|---|---|
| Evaluate the selected checkpoint | `best.pt` from the intended run | Set `RESUME_CHECKPOINT` to that file, or let the standalone evaluator find exactly one candidate under its configured Kaggle input root. |
| Resume training with optimizer, scheduler, scaler, and RNG state | `latest.pt` from the same run | Set `RESUME_CHECKPOINT` to that file and set the minimum-resume guard appropriately. |
| Train from scratch | No checkpoint | Set `RESUME_CHECKPOINT = None` and `MIN_RESUME_ITERATION = None`. |

Example checkpoint layout:

```text
treefinder_dg_seed42/
└── <run-id>/
    ├── best.pt
    └── latest.pt
```

`best.pt` and `latest.pt` are different roles. Do not substitute a dataset folder name for the actual file unless the notebook's resolver explicitly accepts it. Kaggle may unpack a PyTorch archive into a folder named `best.pt` or `latest.pt`; the control cell can repack supported extracted archives. The recommended `east_source_scan_seed42.json` saves the East statistics scan when its path digest matches. The notebooks can recompute it from the decoded cache if it is unavailable.

## 4. Runtime downloads and optional services

- The notebooks install the compatible Python 3.11/PyTorch 2.1.0 CUDA 11.8/MMCV 2.1.0 stack inside Kaggle. Enable Internet for installation.
- With `PRETRAINED_DINO_PATH = None`, they download the official DINOv2 ViT-L pretrained weights. You may mount the official weight file and set that path instead if Internet access is unavailable.
- W&B logging is optional. Add `WANDB_API_KEY` through Kaggle Secrets; do not upload it or add it to this repository. Set your own `WANDB_ENTITY` if you use W&B.
- The historical design and TreeFinder PDFs are not required to run the pilot.

## What to share where

Push the code, notebooks, documentation, licenses, and small aggregate result JSON in this repository. Upload the TreeFinder dataset through its original Kaggle listing. Share `decoded_tiles_v1` and selected `.pt` checkpoints through Kaggle datasets or another artifact store, then provide their links and exact mount paths to collaborators. These large files are intentionally ignored by Git.
