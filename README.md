# SNAG: Source-Only, NIR-Aware Generalization for Dead Tree Segmentation

SNAG studies source-only domain generalization for dead-tree segmentation on TreeFinder. The model keeps DINOv2 ViT-L frozen, adapts its RGB features with Rein, and adds a gated spectral branch, a high-resolution skip and refinement, masked reconstruction, and source-domain prototype learning.

In the paper's main **SNAG (NIR–NDVI)** variant, the spectral encoder keeps its five input positions but the first three are zero. The frozen backbone still sees RGB. **SNAG–5ch** instead gives the spectral branch standardized RGB as well as NIR and NDVI.

## Start here

- [Reproduction guide](REPRODUCIBILITY.md): exact entry points, paper seed lists, threshold conventions, and the run-to-table manifest.
- [Training source](training/): canonical SNAG runner, model, data and CUDA setup for this repository snapshot.
- [Baseline source](treefinder_dinol16_scenario_notebooks/src/): 224-pixel DINOv2-L/Mask2Former baseline.
- [Ablation configs](configs/ablation/): four matched variants. The separate [Kaggle notebooks](notebooks/ablation/) execute bundled snapshots, not files from the live checkout.
- [Legacy E→W pilot](experiments/east_to_w/) and its [asset instructions](ASSETS.md): archived early experiment, not the final paper scores. [Study scope](PAPER_SCOPE.md) explains what can and cannot be reproduced from the tracked artifacts.

Without installing any ML packages, inspect the work the paper-mode launcher would run:

```bash
python training/run_assignment.py --task e_to_w --data /path/to/treefinder \
  --output /path/to/results --plan
python training/paper_tables.py --manifest training/paper_manifest.example.json \
  --output /path/to/results/paper_tables.json
```

The example manifest is empty on purpose. The repository contains implementation and tooling, but not all original paper-run outputs, checkpoints or their source hashes. The table builder reports missing data instead of copying reported results into a fabricated archive.

## License

See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md), and [contributors](AUTHORS.md). Training data and pretrained weights are obtained from their original distributors; their terms are separate.
