# Interpretable Slice-Level MRI Classification for Alzheimer’s Disease Using CNN and Vision Transformer Pipelines

This repository contains the implementation, experimental results, data integrity audits, partition manifests, and explainability analyses for a comparative study of Alzheimer’s disease-related MRI slice classification using VGG-19, ResNet-50, and Vision Transformer (ViT-B/16).

The study investigates how evaluation design affects reported classification performance, with particular emphasis on participant overlap, reproducibility, class imbalance, and the reliability of Local Interpretable Model-agnostic Explanations (LIME).

## 1. Experimental design

Two complementary experiments are provided:

| | Experiment A | Experiment B |
|---|---|---|
| Task | Four-Class Image-Level Classification | Three-Class Participant-Independent Classification |
| Partitioning unit | Individual MRI slices | Participants (all slices from a participant remain in one partition) |
| Diagnostic classes | Non Demented, Very mild Dementia, Mild Dementia, Moderate Dementia | Non Demented, Very mild Dementia, Mild Dementia |
| Stratified split | 70/15/15 by image | Approximately 70/15/15 by participant |
| Split seed | 42 | 42 |
| Evaluation unit | MRI slice | MRI slice from a held-out participant |
| Participant overlap | Present in all partition pairs | None |

Experiment A follows the earlier image-level partitioning procedure and explicitly quantifies participant leakage. The earlier file enumeration order was not retained, so exact historical image assignments are not guaranteed. Experiment B uses participant-grouped partitions to assess slice classification on unseen participants. Moderate Dementia is excluded in Experiment B because the source data contain only two participants in that class, which is insufficient for a three-way participant-disjoint evaluation.

**Neither experiment reports a clinically validated patient-level diagnostic system.** In Experiment B, participant independence describes the partitioning strategy; the reported performance metrics remain slice-level.

## 2. Repository structure

```text
.
├── README.md
├── Experiment A_Four-Class Image-Level Classification /
│   ├── scripts/
│   │   └── image-level-slice-level.py
│   ├── results/
│   │   ├── source_image_integrity_audit.csv
│   │   ├── image_level_split_manifest.csv
│   │   ├── audit_summary.json
│   │   ├── image_level_overlap_participants.csv
│   │   ├── source_population_by_class.csv
│   │   ├── split_class_counts.csv
│   │   ├── fourclass_imagelevel_model_comparison.csv
│   │   ├── resnet50/seed_42/
│   │   ├── vgg19/seed_42/
│   │   ├── vit_base_patch16_224/seed_42/
│   │   └── figures/
│   └── lime_imagelevel/
│       └── vit_base_patch16_224/seed_42/
└── Experiment B_Three-Class Participant-Independent Classification/
    ├── scripts/
    │   └── three_class_participant_independent_classification.py
    ├── results/
    │   ├── raw_image_integrity_audit.csv
    │   ├── full_integrity_and_exclusion_manifest.csv
    │   ├── participant_grouped_primary_manifest.csv
    │   ├── subject_partition_assignments.csv
    │   ├── audit_summary.json
    │   ├── source_population_by_class.csv
    │   ├── split_class_counts.csv
    │   ├── model_comparison_summary.csv
    │   ├── resnet50/seed_42/
    │   ├── vgg19/seed_42/
    │   ├── vit_base_patch16_224/seed_42/
    │   └── publication_figures/
    └── lime_analysis/
        └── lime_reliability_visuals/
```

The tree lists the principal files and directories, not every output. The Experiment A directory name in the supplied repository contains a trailing space; quote the full path when accessing it from a shell.

Each model's `seed_42/` directory contains test predictions, metrics, a classification report, a confusion matrix, and training history. The two source scripts contain the training, evaluation, visualisation, and LIME workflows.

## 3. Dataset and integrity audit

The experiments use an OASIS-derived, class-labelled MRI image dataset attached to Kaggle (the paths in the saved manifests identify the Kaggle dataset as `ninadaithal/imagesoasis`). The source population recorded in the repository consists of 86,437 images from 347 unique participant identifiers.

| Diagnostic class | Images | Participants |
|---|---:|---:|
| Non Demented | 67,222 | 266 |
| Very mild Dementia | 13,725 | 58 |
| Mild Dementia | 5,002 | 21 |
| Moderate Dementia | 488 | 2 |
| **Total** | **86,437** | **347** |

The raw MRI image collection and trained model checkpoints are not included in this repository snapshot. Obtain the same dataset version through its authorised source and comply with applicable OASIS and dataset distribution terms.

### Integrity and partitioning

Before training, both scripts:

1. Discover labelled JPEG/PNG images in the actual dataset directories.
2. Extract participant identifiers from filenames (e.g., the `OAS1_####` pattern).
3. Verify image readability, decoding, and minimum dimensions using Pillow.
4. Calculate SHA-256 content hashes to identify byte-identical files.
5. Check for conflicting diagnostic labels within a participant.
6. Create and save the applicable stratified split, audit summaries, and class counts.

The audit rejects unresolved participant IDs. Experiment A stops if cross-participant exact duplicates are detected; Experiment B excludes implicated images. Both remove within-participant byte-identical duplicates before splitting. The saved audit reports no invalid-image exclusions in either experiment, and Experiment B reports no duplicate-image exclusions. Exact-hash auditing does not establish the absence of near-duplicates.

### Recorded partition sizes

| Partition | Experiment A: images | Experiment A: participants | Experiment B: images | Experiment B: participants |
|---|---:|---:|---:|---:|
| Training | 60,505 | 347 | 59,292 | 241 |
| Validation | 12,966 | 347 | 13,359 | 52 |
| Test | 12,966 | 347 | 13,298 | 52 |
| **Total unique** | **86,437** | **347** | **85,949** | **345** |

Participant counts in Experiment A are not additive because the same participants occur in multiple partitions.

| Participant-overlap check | Experiment A | Experiment B |
|---|---:|---:|
| Training vs. validation | 347 | 0 |
| Training vs. test | 347 | 0 |
| Validation vs. test | 347 | 0 |

Experiment B's test set contains 732 Mild Dementia slices from 3 participants, 10,370 Non Demented slices from 40 participants, and 2,196 Very mild Dementia slices from 9 participants.

The respective manifests and all six saved seed-42 prediction CSVs have been cross-checked for identical test membership (paths, participant IDs, class labels, and target indices) across the three models within each experiment.

**Important manifest detail:** Experiment A's `participant_grouped_primary_manifest.csv` is a compatibility copy of `image_level_split_manifest.csv`; despite its filename, it is not participant-grouped. Only the corresponding Experiment B manifest represents a genuinely participant-disjoint split.

## 4. Model architectures and training

The classification pipelines are implemented using PyTorch and `timm`:

| Architecture | Model identifier |
|---|---|
| VGG-19 | `vgg19` |
| ResNet-50 | `resnet50` |
| ViT-B/16 | `vit_base_patch16_224` |

All three pipelines initialise ImageNet-pretrained models and use common preprocessing and training settings within each experiment.

- MRI slices are converted to RGB and resized to 224 × 224 pixels.
- Training-only augmentation consists of small rotations, translations, and brightness/contrast jitter.
- ImageNet mean and standard deviation are used for normalisation.
- Inverse-frequency class weights in cross-entropy are derived exclusively from the training partition.
- The classification head is trained for one epoch, followed by full-network fine-tuning.
- AdamW optimisation and CUDA mixed-precision training are used.
- The checkpoint with the lowest validation weighted cross-entropy is selected for test evaluation.

| Configuration | Value |
|---|---|
| Maximum training epochs | 12 |
| Head-only epochs | 1 |
| Early-stopping patience | 5 |
| Batch size | 8 per GPU (approximately 16 globally with two GPUs) |
| Head learning rate | 2 × 10⁻⁴ |
| Full-network learning rate | 2 × 10⁻⁵ |
| Weight decay | 1 × 10⁻⁴ |
| Hardware configuration | Kaggle, 2 × NVIDIA T4 |
| Parallel training | PyTorch DistributedDataParallel (DDP) |

The scripts save accuracy, balanced accuracy, macro-F1, weighted-F1, per-class precision/recall/F1, confusion matrices and per-slice predictions. Experiment B additionally uses 1,000 class-stratified participant-bootstrap replicates to estimate 95% intervals for slice-level metrics, accounting for within-participant correlation. Experiment A does not report participant-independent uncertainty intervals because participants overlap across partitions.

These settings permit a comparison of the implemented pipelines under a shared training budget, not a definitive claim of architecture superiority.

## 5. Recorded experimental results

The following results are from **training seed 42**, as saved in each model's `test_metrics.json`. Scores are reported as percentages, rounded to two decimal places.

### Experiment A: Four-Class Image-Level Classification

Test set: 12,966 slices; 347 participants also occur in the other partitions.

| Model | Accuracy (%) | Balanced accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|---:|
| VGG-19 | 99.98 | 99.97 | 99.98 | 99.98 |
| ResNet-50 | 99.24 | 99.46 | 98.46 | 99.24 |
| ViT-B/16 | 99.95 | 99.96 | 99.96 | 99.95 |

These very high scores are obtained under an image-level split with complete participant overlap and should not be interpreted as generalisation to unseen participants.

### Experiment B: Three-Class Participant-Independent Classification

Test set: 13,298 slices from 52 independent held-out participants.

| Model | Accuracy (%) | Balanced accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|---:|
| VGG-19 | 64.67 | 48.51 | 44.20 | 69.47 |
| ResNet-50 | 66.65 | 54.99 | 48.52 | 71.59 |
| ViT-B/16 | 69.31 | 53.28 | 48.70 | 72.24 |

ViT-B/16 has the highest recorded accuracy and macro-F1, whereas ResNet-50 has the highest balanced accuracy in the archived seed-42 runs. The results are substantially more modest than those of Experiment A. The majority class accounts for approximately 77.98% of Experiment B's test slices, highlighting why overall accuracy alone is inadequate; balanced accuracy, macro-F1, class-specific performance, and uncertainty must also be considered.

The two experiments differ in their class composition and partitioning strategy; the difference in their scores must not be attributed solely to participant leakage. Experiment B includes only three Mild Dementia test participants, limiting the strength of conclusions for that class. Neither experiment establishes clinical validity, anatomically meaningful decision-making, or generalisability to an external cohort.

**Results provenance:** Experiment A's aggregate `all_run_metrics.csv` and `model_comparison_summary.csv` contain only ViT-B/16 in this snapshot, because the workflow trains one model at a time and writes those summaries per invocation. Use `fourclass_imagelevel_model_comparison.csv` and the three individual metric files for the complete comparison. Experiment B's archived classification results contain seed 42 only; multi-seed averages and standard deviations cannot be calculated from this snapshot.

## 6. Explainable AI: LIME

LIME explains the model-predicted class by identifying image superpixels with positive contributions to the local model prediction. Both workflows use SLIC segmentation (nominally 40 superpixels), up to eight positively weighted superpixels, and 500 or 1,000 perturbation samples. Reliability is examined by comparing explanation masks using Jaccard overlap, deleting highlighted regions, and measuring the change in predicted-class probability relative to a random deletion control.

| Configuration | Experiment A | Experiment B |
|---|---|---|
| Explained model | ViT-B/16 | ViT-B/16 |
| Model training seed | 42 | 44 |
| Evaluated slices | 8 (2 participants per class) | 9 (3 held-out participants per class) |
| Explanation randomness | Seeds 101, 202, 303 | Seeds 101, 202 |
| Perturbation sample sizes | 500, 1,000 | 500, 1,000 |
| Reliability explanations | 48 | 36 |
| Random deletion control | Same number of randomly selected superpixels | Same number of randomly selected pixels |

Experiment A selects one test slice per sampled participant with fixed selection seed 2026. Experiment B selects the middle slice by sorted path for each held-out participant and uses deterministic participant selection. It additionally provides three qualitative visualisations, one per class.

The saved outputs include selected-slice records, stability scores, occlusion sensitivity metrics, and MRI overlays. Experiment A includes a seed-stability chart and a sample-size stability summary; Experiment B includes a Jaccard stability boxplot.

The archived Experiment B LIME files explicitly refer to training seed 44, which is distinct from the classification result files (seed 42) available here. The seed-44 checkpoint must be obtained or regenerated before reproducing those explanations.

The deletion experiments are limited occlusion-sensitivity proxies. Near-black background fractions are not anatomical segmentations, and visualised regions should not be interpreted as clinically verified biomarkers. Experiment A's LIME results also inherit its participant-overlap limitation.

## 7. Reproducing the experiments

### Prerequisites

- Kaggle Notebook with Python/IPython and the OASIS-derived dataset attached.
- Accelerator configured as **GPU T4 ×2** for model training.
- Internet access (or compatible cached ImageNet weights) for pretrained model initialisation.
- Python packages: `torch`, `torchvision`, `timm`, `numpy`, `pandas`, `scikit-learn`, `Pillow`, `tqdm`, `matplotlib`, `seaborn`, and, for LIME, `lime`, `scikit-image`.

The scripts are Python exports of notebook cells (identified by `# In[...]` markers); they use IPython functions and Kaggle paths. Run the relevant cells in a Kaggle Notebook rather than treating the outer exported files as ordinary standalone command-line programs. The exact historical package versions are not recorded in a pinned environment file.

### Reproduce Experiment A

1. Open a new Kaggle Notebook and attach the dataset.
2. Copy the cells from `Experiment A_Four-Class Image-Level Classification /scripts/image-level-slice-level.py`.
3. Run the setup, dataset discovery, and script-building cells. They generate `/kaggle/working/kaggle_oasis_imagelevel_4class_ddp.py`.
4. Run the audit-only cell before training. Confirm the counts and expected participant overlap in `audit_summary.json`.
5. Set `TRAINING_SEEDS = [42]` and run the three model-training cells using the same audited manifest.
6. Run the test-set consistency checks, result comparison, plotting, and export cells.
7. Run the LIME cells using the generated ViT-B/16 seed-42 checkpoint.

Default output: `/kaggle/working/oasis_imagelevel_baseline_results/`.

### Reproduce Experiment B

1. Open a separate Kaggle Notebook using the same dataset.
2. Copy the cells from `Experiment B_Three-Class Participant-Independent Classification/scripts/three_class_participant_independent_classification.py`.
3. Run setup, dataset discovery, and script-building cells. They generate `/kaggle/working/kaggle_oasis_participant_ddp.py`.
4. Run the audit-only cell. Verify that all partitions are non-empty and all pairwise participant overlaps equal zero.
5. To reproduce the archived classification runs, set `SEEDS = [42]` in the training configuration (the exported notebook currently sets `[43, 44]`).
6. Train all three architectures and verify prediction paths against the same audited test manifest.
7. Run the seed-42 result tables and plotting cells. Skip or adapt cells explicitly requiring seeds 43 and 44 unless those runs have been completed.
8. For the archived LIME configuration, also train ViT-B/16 with seed 44 using the same partition manifest, or obtain the corresponding verified checkpoint. Then execute the LIME cells with `TRAINING_SEED = 44`.

Default output: `/kaggle/working/oasis_revision_results/`.

### Command-line alternative for the generated workers

After the notebook has assembled the standalone training workers, their audit and training stages can also be invoked from a terminal in the Kaggle runtime. The following example assumes the dataset discovery cell resolved `/kaggle/input/datasets`. Adjust `DATA` if the mount differs.

```bash
DATA=/kaggle/input/datasets
A=/kaggle/working/oasis_imagelevel_baseline_results
B=/kaggle/working/oasis_revision_results

# Experiment A: audited image-level partitions
python /kaggle/working/kaggle_oasis_imagelevel_4class_ddp.py \
  --data-root "$DATA" --output "$A" --split-seed 42 --audit-only

torchrun --standalone --nproc_per_node=2 \
  /kaggle/working/kaggle_oasis_imagelevel_4class_ddp.py \
  --data-root "$DATA" --output "$A" --split-seed 42 --reuse-audit \
  --seeds 42 --models vgg19 resnet50 vit_base_patch16_224

# Experiment B: audited participant-disjoint partitions
python /kaggle/working/kaggle_oasis_participant_ddp.py \
  --data-root "$DATA" --output "$B" --split-seed 42 --audit-only

torchrun --standalone --nproc_per_node=2 \
  /kaggle/working/kaggle_oasis_participant_ddp.py \
  --data-root "$DATA" --output "$B" --split-seed 42 --reuse-audit \
  --seeds 42 --models vgg19 resnet50 vit_base_patch16_224
```

The generated workers use the common training defaults documented above. The audit should be regenerated when the dataset location or version changes: saved manifest paths are absolute Kaggle paths. Keep hash auditing enabled. Plotting, LIME, and output packaging remain in the outer notebook workflow and are not performed by the worker commands.

## 8. Research artefacts

| Output | Purpose |
|---|---|
| `audit_summary.json` | Source counts, exclusions, partition sizes and participant-overlap checks |
| Integrity audit CSVs | Per-file validation status and content hashes |
| Split manifests | Exact MRI slice membership, participant IDs, and class targets |
| `split_class_counts.csv` | Image and participant distribution by class and partition |
| `test_slice_predictions.csv` | True labels, predictions and class probabilities for each test slice |
| `test_metrics.json` | Test metrics and run configuration; Experiment B also includes bootstrap intervals |
| `training_history.csv` | Training/validation loss and validation macro-F1 by epoch |
| `confusion_matrix.csv`, `classification_report.txt` | Per-class evaluation |
| LIME CSV and PNG files | Selected examples, explanation stability, occlusion proxies, and visualisations |

Model checkpoints are generated locally as `best_weights.pt`. They are not supplied in the current repository snapshot. When maintaining the repository, keep large generated checkpoints, raw datasets, and transient Kaggle archives out of ordinary Git history unless deliberately distributing them through an approved storage service.

## 9. Citation, data use, and limitations

If using this implementation or its findings, please cite the associated manuscript:

> Interpretable Slice-Level MRI Classification for Alzheimer’s Disease Using CNN and Vision Transformer Pipelines.

The final author list, publication year, journal reference and DOI should be added once the bibliographic record is confirmed. Cite the original OASIS dataset and the specific Kaggle dataset source separately where applicable.

No software licence file is included in the supplied snapshot. Confirm permission for source-code reuse and redistribution of MRI-derived artefacts, including LIME visualisations and participant-linked manifests, before reuse or public distribution.

This repository is intended for academic research and reproducibility. It is not a medical diagnostic tool.
