# SNAG training source

Start with [the reproduction guide](../REPRODUCIBILITY.md) for the NIR–NDVI main model, SNAG–5ch, ablations and paper evaluation. The code path in this directory targets Python 3.11, one RTX 4090 and the CUDA 12.8 development toolkit.

The [historical Vast team notes](HUONG_DAN_SU_DUNG.md) describe older launcher commands and paths. They are not needed for the clean setup. W&B is optional for the documented runner when `SNAG_ALLOW_NO_WANDB=1` and no W&B credentials are configured.
