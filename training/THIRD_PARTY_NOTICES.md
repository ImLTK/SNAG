# Third-party notices

The root [MIT license](LICENSE) covers original pilot code and repository Markdown documentation, excluding the user-authored architecture PDF. The following upstream material keeps its own license and attribution.

| Source | Material used | License and attribution |
|---|---|---|
| [TreeFinder](https://github.com/zhwang0/treefinder) | Released E→W state configuration, TIFF loader, state split, and metric definitions embedded in the Kaggle notebooks. The pilot adapts the split seed, model, and training/evaluation code. | Copyright 2025 Zhihao Wang and contributors; [CC BY 4.0](licenses/TREEFINDER_CC_BY_4_0.txt). Pinned release commit: `3191651e6d3dc11a69bfebf946be8f45ff28268f`. |
| [CrossEarth](https://github.com/VisionXLab/CrossEarth) | Pinned backbone, Mask2Former head, conversion, and configuration source embedded in generated Kaggle notebooks. The pilot adds its own adapter and refinement modules. | Copyright 2024 Ziyang Gong; [MIT](licenses/CROSS_EARTH_MIT.txt). Pinned commit: `644a5a1b3c01b2e5531820b5291d4397597f75de`. |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Pretrained ViT-L weights fetched at Kaggle runtime. Weights are not included here. | See the upstream repository and model terms. |

The TreeFinder dataset, model checkpoints, decoded tile cache, and third-party TreeFinder paper PDF are not included in this repository. The user-authored architecture specification is included under `paper/`.
