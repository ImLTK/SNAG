# SNAG: Spectral-NIR Adapter for Generalizable dead-tree segmentation

SNAG is the proposed dead-tree segmentation architecture and TreeFinder domain-generalization study by [Hồ Nhật Tân, Lê Phan Thanh Nghi, and Lê Tuấn Kiệt](AUTHORS.md). The [architecture specification](paper/architecture_specification.pdf) describes a frozen DINOv2 ViT-L backbone with Reins, a spectral encoder, positional injection, Mask2Former decoding, boundary refinement, masked-image modeling, and source-domain prototype learning. The [implementation map](ARCHITECTURE_COMPLIANCE_SPECIFICATION.md) records the pilot decisions and code locations.

**Project status:** the architecture document and an early **East→West, seed-42 pilot** are available. The full paper manuscript, completed training schedule, other domain-generalization scenarios, multi-seed statistics, and ablations are **not yet in this repository**. The current result must not be presented as the paper's final benchmark.

## Study plan and current evidence

The architecture document lists seven TreeFinder scenarios: E→W, W→E, CO→other states, Climate, Climate-hard, Forest, and Forest-hard. Its minimum evaluation plan calls for **E→W, Climate-hard, and Forest-hard**, with **at least three seeds per configuration**, dead-tree F1 and IoU reported as mean ± standard deviation, and recall by crown-size group. See [study scope](PAPER_SCOPE.md) for the planned protocol and a status ledger.

| Experiment | Status | Evidence |
|---|---|---|
| E→W, seed 42 | Early pilot at iteration 3,123 | West dead-tree F1 **0.389389** at an East-selected threshold of **0.617780**; [audit](experiments/east_to_west/EW_EARLY_WEST_AUDIT_REPORT.md) |
| Other scenarios and seeds | Not included | No results claimed |

The E→W run reuses TreeFinder's East/West state groups. Its seed-42 East validation membership differs from the reproduced TreeFinder seed-2025 split. The saved aggregate JSON does not contain raw predictions or per-tile IDs; see the audit before using its numbers in a comparison.

## Repository map

| Location | Contents |
|---|---|
| [paper](paper) | The user-authored architecture PDF; the paper manuscript has not been supplied. |
| [PAPER_SCOPE.md](PAPER_SCOPE.md) | Intended scenarios, metrics, and what has actually been run. |
| [experiments/east_to_west](experiments/east_to_west) | Three self-contained Kaggle notebooks, saved aggregate result, and audit. |
| [source](source) | Readable copies of the pilot implementation modules. |
| [ASSETS.md](ASSETS.md) | Exact TreeFinder data, cache, and checkpoint files to attach in Kaggle. |
| [licenses](licenses) and [third-party notices](THIRD_PARTY_NOTICES.md) | Attribution for code embedded in the notebooks. |

## Run the available E→W experiment

Choose the [two-GPU training notebook](experiments/east_to_west/TreeFinder_EW_Kaggle_dual_gpu.ipynb), [single-GPU training notebook](experiments/east_to_west/TreeFinder_EW_Kaggle_all_in_one.ipynb), or [standalone checkpoint evaluator](experiments/east_to_west/TreeFinder_EW_Kaggle_best_checkpoint_eval.ipynb). Attach the Kaggle inputs listed in [ASSETS.md](ASSETS.md), enable a GPU and Internet, set the notebook control paths, and run cells in order. The evaluator compares the uploaded East-selected `best.pt` checkpoint at fixed `probability > 0.5`; no result from that comparison is included yet.

Each notebook contains its required pilot and pinned upstream source. The files in [source](source) are for review; changing them alone does not update the embedded notebooks. The large dataset, decoded cache, pretrained weights, and checkpoints are distributed outside GitHub.

## License

Original pilot code and repository Markdown documentation use [MIT](LICENSE). No separate reuse license has been assigned to the user-authored architecture PDF. Embedded TreeFinder material retains [CC BY 4.0](licenses/TREEFINDER_CC_BY_4_0.txt), and embedded CrossEarth material retains its [MIT license](licenses/CROSS_EARTH_MIT.txt). See [third-party notices](THIRD_PARTY_NOTICES.md).
