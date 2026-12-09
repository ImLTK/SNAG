# SNAG experiment scope

The code implements the source-only TreeFinder experiment family: Random, E→W, W→E, Colorado, Climate, Climate-hard, Forest and Forest-hard. The main NIR–NDVI route and the five-channel comparison share the same backbone and architecture. The four sequential ablation settings change the named model flags; see [the reproduction guide](REPRODUCIBILITY.md) for scenario/seed detail and both test operating points.

The [early E→W pilot](experiments/east_to_w/EW_EARLY_WEST_AUDIT_REPORT.md) is historical, with a different checkpoint and a source-selected cutoff. Its tracked aggregate is not a paper table row. The repository does not include a complete verified set of original paper outputs. Use the [table manifest template](training/paper_manifest.example.json) to link exact results when available, rather than using a pilot or a new unrelated run to fill missing evidence.

The [implementation map](ARCHITECTURE_COMPLIANCE_SPECIFICATION.md) records design and pilot decisions, not the current artifact inventory.
