# Dastgah classification on NAVA and MICM

**Kaggle update.** [Versions 17 and 18](../results/kaggle-corrected/README.md) reproduced the same 26 output files. The corrected GPU holdout scored 86.83% on NAVA and 27.64% on MICM using the same frozen model. The local CPU analysis below is a separate run.

[Experiment records and reproduction commands](../results/README.md) · [Dataset documentation](datasets.md) · [Implementation choices](reproduction_notes.md)

## Abstract

We evaluated a 63-bit multilayer perceptron ensemble with error-correcting output codes (MLP-ECOC) on seven Iranian classical music modes (Dastgahs). After correcting 25 NAVA labels, five-fold cross-validation yielded **88.85% accuracy** when partitioning by track and **29.30%** when partitioning by artist ID. In the track-level evaluation, 1,778 of 1,785 test tracks shared an artist ID with at least one training track in the same fold. The track-level result therefore provides little evidence about classification performance for previously unseen performers.

## Research questions

1. How closely does the implementation reproduce the accuracy reported by [Ashena and Ghaderi (2025)](https://doi.org/10.1080/09298215.2025.2598209)?
2. How did incorrect NAVA labels affect model fitting and scoring?
3. How does performance change when training, validation and test sets contain disjoint artist IDs?

## Data and methods

**Data integrity.** The original Kaggle cache contained 1,785 NAVA tracks, one fewer Shour recording than the paper reports. For 25 tracks, the parser removed only the last suffix from filenames such as `0_3_03_0.mp3.mp3`. When numeric parsing failed, the directory name led the parser to assign the Nava class. The affected recordings comprised 20 Homayoun and five Rast-Panjgah tracks, all from artist ID 3.

We recovered labels from the second numeric field and verified that all feature arrays and their order remained unchanged. A subsequent Kaggle listing used a single extension for those 25 tracks. All 1,785 four-field identifiers matched one-to-one across versions. This check establishes identifier correspondence only. We did not compare audio bytes across releases.

**Model.** Each recording was represented by the temporal means of 13 MFCCs, 24 chroma bins and 128 Mel bands. Each of 63 independent binary classifiers used two ReLU layers with 165 and 32 units. Training used Adam with a learning rate of 0.001, binary cross-entropy, 20 epochs and batches of 32. We estimated scaling parameters from each fitting partition and decoded the predicted probabilities by Euclidean distance to the seven codewords.

**Evaluation.** We used seed 42 for the outer splits. The holdout reserved 357 tracks for testing and divided the remainder into 1,142 fitting and 286 validation tracks. For five-fold cross-validation, each track contributed one out-of-fold prediction. The grouped protocol kept artist IDs disjoint in both the outer test partition and the inner validation split. We report pooled accuracy and the unweighted mean of the seven per-class F1 scores. Pooled accuracy weights tracks equally even when fold sizes differ.

## Results

| Dataset and protocol | Correct predictions | Accuracy | Macro F1 |
|---|---:|---:|---:|
| [NAVA, 80/20 holdout](../results/corrected/nava_holdout/metrics.json) | 311 / 357 | 87.11% | 0.8738 |
| [NAVA, five folds by track](../results/corrected/nava_cv5/metrics.json) | 1,586 / 1,785 | 88.85% | 0.8885 |
| [NAVA, five folds by artist ID](../results/corrected/artist_cv5/metrics.json) | 523 / 1,785 | 29.30% | 0.2838 |
| [MICM external test, frozen NAVA holdout model](../results/corrected/micm_holdout_transfer/eval_metrics.json) | 328 / 1,136 | 28.87% | 0.2693 |
| [MICM, five folds within MICM](../results/kaggle/micm_cv5_independent/metrics.json) | 969 / 1,136 | 85.30% | 0.8334 |
| [NAVA first-fold checkpoint applied to MICM](../results/corrected/micm_transfer/eval_metrics.json) | 299 / 1,136 | 26.32% | 0.2523 |

**Primary external test.** Section 6.5 describes the NAVA-optimized model without dataset-specific tuning. We operationalize this as a single pass over MICM with the NAVA 80/20 model, its fitted scaler and its fixed Euclidean decoder. The paper does not explicitly specify weight reuse. The CPU model classified 328 of 1,136 tracks correctly, 66.13 percentage points below the published 95%. The majority-class baseline is 39.08%. This comparison cannot determine the authors' exact procedure.

The within-MICM result comes from the original Kaggle run. That run and transfer from the first CV fold are historical comparisons excluded from the current notebook. The remaining rows come from local CPU runs with corrected NAVA labels. The NAVA parsing error did not affect MICM labels.

### Separating training errors from scoring errors

The original holdout contained **19 incorrect training labels, three incorrect validation labels and three incorrect test labels**. The five cross-validation fitting partitions contained 20, 13, 18, 15 and 17 mislabeled tracks, respectively.

| Intervention | What remained fixed | Result |
|---|---|---|
| Correct test labels only | Original Kaggle checkpoint, test tracks and predictions | Correct predictions fell from 319 to 316 out of 357 (89.36% to 88.52%). The model classified all three affected Homayoun tracks as Nava. |
| Correct training labels only | Two CPU fits with identical track assignments, initialization, scaling, minibatch order and corrected evaluation labels | Correct predictions rose from 318 to 324 out of 357 (89.08% to 90.76%). Six predictions improved and none deteriorated. |

The [paired training comparison](../results/corrected/fixed_split.json) estimates a 1.68 percentage point improvement on this particular holdout. Reconstructing stratified splits with corrected labels changes which tracks enter each partition, even with the same seed. This explains why the fresh 87.11% holdout and the fixed-partition 90.76% score answer different questions. A single paired comparison cannot establish the expected improvement across new splits.

### Recall by Dastgah

Recall is the fraction of recordings of a given Dastgah that the model classified correctly. Both columns use the same 1,785 tracks. The change is artist-grouped recall minus track-level recall, computed from counts before rounding.

| Dastgah | Tracks | Track-level recall | Artist-grouped recall | Change (percentage points) |
|---|---:|---:|---:|---:|
| Shour | 278 | 84.89% | 30.22% | -54.68 |
| Segah | 252 | 90.48% | 40.87% | -49.60 |
| Mahoor | 272 | 86.40% | 33.09% | -53.31 |
| Homayoun | 253 | 88.14% | 23.32% | -64.82 |
| Rast-Panjgah | 217 | 89.86% | 12.90% | -76.96 |
| Nava | 242 | 88.84% | 19.83% | -69.01 |
| Chahargah | 271 | 93.73% | 40.96% | -52.77 |

Rast-Panjgah showed the largest decline. Correct classifications fell from 195 to 28 of 217 tracks. Under artist grouping, the model predicted Mahoor for 68 Rast-Panjgah tracks and Segah for 70 Chahargah tracks. These counts describe model errors. They do not establish musical similarity between the corresponding modes.

| Track-level cross-validation | Artist-grouped cross-validation |
|---|---|
| ![Confusion matrix for track-level evaluation](../results/corrected/nava_cv5/confusion_matrix_raw.png) | ![Confusion matrix for artist-grouped evaluation](../results/corrected/artist_cv5/confusion_matrix_raw.png) |

## Comparison with the published study

The track-level accuracy was **7.47 percentage points below** the 96.32% reported in Table 6. Several differences limit the interpretation of this gap.

- Section 5.4.2 describes an 80/20 split, while Table 5 and Figure 6 cover all 1,786 recordings. Figure 6 gives 1,720 correct predictions (96.30%). The paper provides no split manifest. We used five-fold pooling to obtain one held-out prediction per available recording.
- The implementation uses constant-Q chroma, track-relative Mel decibels and Euclidean decoding. The paper leaves these details underspecified. The independent ensemble has 2,062,305 parameters, compared with approximately 100,000 stated in the introduction.
- Section 6.5 reports 95% accuracy on MICM without dataset-specific tuning. Whether the model weights were refitted remains unclear. In our direct transfer experiment, the first NAVA fold's checkpoint achieved 26.32%, below the 39.08% accuracy obtained by always predicting Shour (444 of 1,136 tracks).

## Limitations and next experiment

The 59.55 percentage point difference between the NAVA protocols indicates limited generalization to unseen artist IDs in this experiment. The 39 IDs have highly unequal catalog sizes. One ID accounts for an entire 411-track test fold. Grouped accuracy varied from 17.03% to 35.54% across folds. Instrument mix, recording conditions and training set size may also contribute to the difference. These data cannot isolate performer identity as the cause or establish leakage in the published study.

For applications involving new performers, we recommend artist-grouped evaluation with repeated seeds and fold-level reporting of artist, instrument and class distributions. Architecture and feature selection should use inner validation partitions. The original [architecture](../results/kaggle/nava_ablations/table6_ablation.md) and [feature](../results/kaggle/nava_ablations/table7_ablation.md) comparisons used the earlier NAVA labels and remain exploratory.
