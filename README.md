# Visual heatmap alignment research runner

Code for a controlled test of local evidence in frozen Qwen3.5 vision and language models. The small reliability network is trained on labeled source data. The base model is frozen. The 0-shot and 1-shot counts refer to normal reference images from the target product.

## Running

In an activated Linux Conda terminal, use `python a_check_gpu.py` for a CUDA matrix product and package check. The training run is `python a_train_9b.py`, and rebuilding maps is `python a_visa_maps.py`. Each is a separate, manual invocation. Full-file commands in the VS Code Python extension also work in a dedicated remote terminal. The check and training profiles default to GPU 2, the rebuild profile to GPU 3. Choose an available card with `--gpu`, and pass an ISO-8601 `--until` including the UTC offset to change the example cutoff. Run only in the intended workspace. No job is started on import.

- Clone this directory under an assigned workspace's `code` folder. Supply the local checkpoint at `data/checkpoints/qwen/Qwen3.5-9B` in that workspace. Use a compatible Python environment. See `requirements-qa.txt` for the reference package versions.
- Run `python -B check_all.py` for offline unit tests. No weights are needed for those tests.
- On Linux, open the repository folder or `experiment.code-workspace` and choose the appropriate Python interpreter. The IDE profiles require the existing `qwen38-gpu` or `triad` environments and use the internal debugger. Select a free device. Check the example deadline before use. There is no automatic launch or installation.
- The CUDA inspection profile checks the local model and runtime. The offline profile reads `data/datasets/MVTec-AD`. It trains on four source products and evaluates on eleven disjoint products with a fixed RGB and gradient texture detector. The VisA profile additionally downloads public assets into `data/vision_alignment` and runs the VisA and MMAD protocol with two feature extractors.
- The command-line entry is `server_run.py`. Use `--help` for paths and `--dry-run` to review all stages. A separate `--local-mvtec` path selects the offline protocol. Results and logs are kept in a fresh run directory.

## Reading results

Compare fixed-score reranking against the input map and its spatial negative control in `budget/report.json`. Inspect question accuracy separately from image score AUROC. Experiments with only a projected readout do not measure the language model.

## Building a separate dataset

Use the manual Rebuild profile with original VisA at `data/datasets/VisA`, MMAD at `data/datasets/MMAD` and MVTec AD at `data/datasets/MVTec-AD`. It checks two pinned public metadata files, fetching missing copies from their original GitHub repositories into a new run folder. Original images, weights and previous heatmaps remain unchanged. All generated files are in a new folder under `data/vision_alignment/rebuilds`.

The pipeline recomputes two independent sets of retrieval maps from the query photographs and frozen weights. The texture baseline uses color and gradients. The visual baseline uses Qwen3.5-9B vision blocks 9, 18 and 27. Both preserve continuous distances and the three matching patch indices. The strict 0-shot model manifest excludes normal references. The 1-shot manifest includes a fixed training normal for the product. Ground truth and MMAD answers stay under `evaluation`. The ratings are not calibrated probabilities. Check the final `checks.json` before using a generated dataset. Do not redistribute the assets.

No private logs, user data, images, predictions or model weights are included. Respect the terms for [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), [VisA](https://github.com/amazon-science/spot-diff), [MMAD](https://github.com/jam-cc/MMAD), [Qwen](https://huggingface.co/Qwen/Qwen3.5-9B), [DINOv2](https://huggingface.co/facebook/dinov2-small) and [ResNet-18](https://huggingface.co/timm/resnet18.a1_in1k). The nonparametric controls draw inspiration from [AnomalyDINO](https://github.com/dammsi/AnomalyDINO).

### Offline metadata check

When the original metadata are already installed, use `python a_local_maps.py` to build maps without any downloads. It accepts differences in line endings and JSON formatting, and requires identical official split fields and VisA questions, choices, answers and task types. Alternative template lists are recorded separately. The one reference is drawn from the split, independently of the annotations. If an existing build has started copying images, this entry point avoids duplicating an active run. `python a_results.py` reads progress in the current workspace without starting another model.

### Direct comparison of correspondence and score injection

After the offline source and local rebuild profiles are complete, run `python a_transfer.py`. The 9B decoder sees the same 192 queries for all interventions, followed by a disjoint second 192, using the same normal references. Each variant starts from a frozen model. `matched_qa.py` preserves the detector's three nearest locations, retrieves the corresponding target-tower vectors and writes a bounded change before the merger. Controls include spatially shifted locations or amplitudes, a reversed direction and direct target-tower matching. The secondary task measures defect classification, localization and description using independently presented MMAD questions.

Use `python a_summary.py` for paired detection metrics on completed stages. In `*_pairs.json`, `macro` averages product-level estimates and `total` counts false positives and false negatives. Each interval resamples paired products, conditional on the chosen support. `sym_acc` averages yes-minus-no margins after swapping the letter meanings, with half credit for ties. It is a separate diagnostic from ordinary v0 answer accuracy. Candidate logits and unrestricted first-token validity are retained. Only data from the assigned workspace enter the run.

### Comparing a direct Linear layer to learned semantic updates

The optional `python a_channels.py` experiment reuses the source partitions and original RGB cache of the completed offline run. It trains four independent adapters, each initialized at an identity edit. Only 80 labelled source photos and their four normal references participate in gradient computation. The frozen 9B merger and decoder backpropagate the losses on the detection and auxiliary classification and quadrant questions. Auxiliary labels are generated from the original source defect names and mask centroids. They are not MMAD questions.

The four branches are a per-patch Linear projection from all 256 score values, an RGB and reference branch without scores, a version with repeated patch means, and an interaction model with all the evidence. All branches share a norm limit of 5 percent per token before BF16 rounding. The interaction variants also predict local reliability. The direct projection omits that extra multiplier and uses a clipped linear proposal. Its auxiliary local readout does not modify the proposal. `python a_target.py` replays the fitted models after both VisA baseline caches are ready. `python a_channels_report.py` reads progress and available aggregate results. Keep the transfer and source training runs separate.
