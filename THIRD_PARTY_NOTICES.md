# Third-party notices

The root [MIT license](LICENSE) describes its scope for original pilot code and repository-authored Markdown. This notice does not relicense third-party material or design documents. The following upstream material keeps its own license and attribution.

| Source | Material used | License and attribution |
|---|---|---|
| [TreeFinder](https://github.com/zhwang0/treefinder) | Scenario configurations, TIFF loaders, split logic and metrics in training and notebook bundles; original TreeFinder metadata CSVs included with the baseline source. SNAG adapts the split seed, model and training/evaluation code. Dataset imagery is distributed upstream. | Copyright 2025 Zhihao Wang and contributors; [CC BY 4.0](licenses/TREEFINDER_CC_BY_4_0.txt). Pinned release commit: `3191651e6d3dc11a69bfebf946be8f45ff28268f`. |
| [CrossEarth](https://github.com/VisionXLab/CrossEarth) | Pinned backbone, Mask2Former head, conversion, and configuration source embedded in generated Kaggle notebooks. The pilot adds its own adapter and refinement modules. | Copyright 2024 Ziyang Gong; [MIT](licenses/CROSS_EARTH_MIT.txt). Pinned commit: `644a5a1b3c01b2e5531820b5291d4397597f75de`. |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Pretrained ViT-L weights fetched at Kaggle runtime. Weights are not included here. | See the upstream repository and model terms. |

TreeFinder image tiles, model checkpoints, and decoded caches are not included in this source release. Check upstream terms before redistributing any derived caches or weights. Repository design PDFs are not assigned a reuse license here.

The baseline’s [metadata CSVs](treefinder_dinol16_scenario_notebooks/src/) are attributed to TreeFinder. The committed baseline references Hugging Face [DINOv2-L](https://huggingface.co/facebook/dinov2-large) and [Mask2Former](https://huggingface.co/facebook/mask2former-swin-tiny-ade-semantic); see the matching revision's model terms. No model weights are distributed here.
