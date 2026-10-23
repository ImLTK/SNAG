# SNAG paper scope and evidence ledger

The source for the planned architecture and experiments is [the user-authored architecture specification](paper/architecture_specification.pdf). This file distinguishes its study plan from the evidence currently available in the repository.

## Proposed model

The method combines a frozen DINOv2 ViT-L image backbone, trainable Reins, a five-channel spectral branch using RGB, NIR, and NDVI, four positional Injectors, a Mask2Former pixel and query decoder, high-resolution boundary refinement, masked-image reconstruction during training, and source-domain prototype loss. The [implementation map](ARCHITECTURE_COMPLIANCE_SPECIFICATION.md) gives component details and records pilot decisions that the PDF leaves open.

## Planned TreeFinder evaluation

The architecture document lists these domain-generalization scenarios. The current repository implements and reports only the E→W pilot; the other rows describe the proposed study, not completed runs.

| Scenario | Repository evidence |
|---|---|
| E→W | One early seed-42 pilot, with aggregate West counts and an audit. |
| W→E | No implementation or result included. |
| CO→other states | No implementation or result included. |
| Climate | No implementation or result included. |
| Climate-hard | No implementation or result included. |
| Forest | No implementation or result included. |
| Forest-hard | No implementation or result included. |

The document's minimum reporting plan covers E→W, Climate-hard, and Forest-hard; at least three seeds per configuration; dead-tree F1 and IoU as mean ± standard deviation; and dead-tree recall for small, medium, and large crown groups. A paper-wide result table cannot be filled from the current pilot. In particular, the single saved E→W run is incomplete and does not provide multi-seed uncertainty.

## Current experiment

The [E→W notebooks](experiments/east_to_west) use East training tiles for fitting, East validation tiles for checkpoint and threshold selection, and West tiles for held-out evaluation. The [saved early aggregate result](experiments/east_to_west/results/early_west_result_east_threshold.json) reports iteration 3,123 and dead-tree F1 0.389389. The [audit](experiments/east_to_west/EW_EARLY_WEST_AUDIT_REPORT.md) describes the verified metric arithmetic and the evidence still missing. The fixed-0.5 standalone evaluator is a follow-up analysis; its result has not been supplied.

## Missing paper artifacts

The architecture PDF is included. No manuscript source, final paper PDF, figures, full experiment matrix, ablation results, raw prediction masks, or additional-seed results were provided. Add those as they become available and update this ledger before making paper-wide performance claims.
