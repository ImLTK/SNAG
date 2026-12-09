# SNAG: Source-Only, NIR-Aware Generalization for Dead Tree Segmentation

SNAG studies source-only domain generalization for dead-tree segmentation on TreeFinder. The model keeps DINOv2 ViT-L frozen, adapts its RGB features with Rein, and adds a gated spectral branch, a high-resolution skip and refinement, masked reconstruction, and source-domain prototype learning.

In the paper's main **SNAG (NIR–NDVI)** variant, the spectral encoder keeps its five input positions but the first three are zero. The frozen backbone still sees RGB. **SNAG–5ch** instead gives the spectral branch standardized RGB as well as NIR and NDVI.

## Start here

- Use the [reproduction guide](REPRODUCIBILITY.md) to set up the environment, train the paper variants, and evaluate on held-out TreeFinder data.
- Find the SNAG model, data pipeline, and CLI in [training](training/).
- Find the 224-pixel DINOv2-L/Mask2Former implementation in the [baseline source](treefinder_dinol16_scenario_notebooks/src/).
- Run the four matched ablations with the [ablation configs](configs/ablation/). The [Kaggle notebooks](notebooks/ablation/) use their own bundled source snapshots.
- Browse the [early E→W pilot](experiments/east_to_west/) and its [asset instructions](ASSETS.md).

Preview the East-to-West training commands without installing ML packages.

```bash
python training/run_assignment.py --task e_to_w --data /path/to/treefinder \
  --output /path/to/results --plan
```

## License

See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md), and [contributors](AUTHORS.md). Training data and pretrained weights are obtained from their original distributors; their terms are separate.
