# Corrected NAVA training and external MICM evaluation

[Kaggle version 17](https://www.kaggle.com/code/amiraliaraghi/ashena-2025-nava-manual-retrain/versions/17) and [version 18](https://www.kaggle.com/code/amiraliaraghi/ashena-2025-nava-manual-retrain/versions/18) both completed. Their final log timestamps were 23 min 7 s and 22 min 57 s. Version 16 was cancelled.

The two executions produced **byte-identical copies of all 26 output files**, including three checkpoints. Both used seed 42, 20 epochs, two CUDA devices and the same [run configuration](run.json). The seven code cells matched the [archived notebook](https://github.com/Persian-Music-Processing/ashena2025-mlp-ecoc/blob/7442f79/notebooks/ashena2025_mlp_ecoc_kaggle.ipynb). These are repeated executions of one configuration. They do not estimate variability across seeds. This directory contains one copy of the metrics, reports and raw confusion plots plus [checksums for all outputs](SHA256SUMS). The raw execution logs differ in timing.

## Test results

| Protocol | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| [NAVA primary 80/20 holdout](nava_holdout/metrics.json) | 310 / 357 | 86.83% | 0.8713 |
| [NAVA five-fold by track](nava_cv5/metrics.json) | 1,591 / 1,785 | 89.13% | 0.8913 |
| [NAVA five-fold by artist ID](artist_cv5/metrics.json) | 515 / 1,785 | 28.85% | 0.2836 |
| [MICM external test](micm_transfer/eval_metrics.json) | 314 / 1,136 | 27.64% | 0.2671 |

Accuracy and macro F1 were recomputed from all eight confusion matrices across the two runs. Replaying the saved holdout checkpoint on CPU reproduced both the NAVA and MICM test matrices exactly. The scaler means matched the NAVA fitting partition. MICM was evaluated once per execution with the frozen NAVA holdout weights and scaler. All model fitting and validation used NAVA.

The primary NAVA score falls 9.49 percentage points below the 96.32% in [Ashena and Ghaderi (2025), Table 6](https://doi.org/10.1080/09298215.2025.2598209). The paper does not give identical partitions. The MICM score is below both the 95% reported in Section 6.5 and the 39.08% majority-class baseline. The precise treatment of weights in that section is uncertain. The most frequent MICM error was predicting Mahoor for Shour (113 of 444 Shour recordings).

## Validation experiments

All 16 comparisons used the same 286 NAVA validation tracks, excluding the 357 test tracks. The highest [Table 6 validation score](table6_validation.csv) was 90.21% with 63 exhaustive bits and 128 units in the second hidden layer. The prespecified 32-unit model scored 88.11% on validation. In [Table 7](table7_validation.csv), chroma plus Mel reached 88.46% versus 88.11% with all three features. This difference amounts to one validation track. The primary test used the prespecified 32-unit model and all three features.

## Artist grouping limitation

| Fold | Fit | Validation | Test | Accuracy |
|---|---:|---:|---:|---:|
| 1 | 1,772 | 12 | 1 | 0.00% |
| 2 | 1,070 | 31 | 684 | 23.25% |
| 3 | 1,275 | 25 | 485 | 30.52% |
| 4 | 1,551 | 2 | 232 | 43.10% |
| 5 | 1,370 | 32 | 383 | 28.20% |

The first fold's zero reflects one incorrect prediction. The 28.85% pooled score weights tracks equally. The unweighted fold mean of 25.01% gives a single test track the same influence as 684 tracks. Fold sizes differ substantially from the [local CPU partitions](../corrected/artist_cv5/metrics.json). The cause cannot be established from the saved metadata. Treat the grouped score as exploratory. Before comparing generalization across environments, freeze the artist partitions, check class coverage and report the grouping library version.
