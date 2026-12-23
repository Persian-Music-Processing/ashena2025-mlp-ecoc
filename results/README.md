# NAVA and MICM experiment audit

**Kaggle update.** [Versions 17 and 18](kaggle-corrected/README.md) reproduced the same 26 output files. The corrected GPU holdout scored 86.83% on NAVA and 27.64% on MICM using the same frozen model. The local CPU analysis below is a separate run.

The 63-bit ensemble falls short of the **96.32%** NAVA accuracy in [Ashena & Ghaderi (2025), Table 6](https://doi.org/10.1080/09298215.2025.2598209). With corrected labels, the local model classified **1,586 of 1,785** tracks correctly in stratified cross-validation. When the evaluation required unseen artist IDs, it classified **523 of 1,785** correctly. These experiments answer different questions.

[Scientific findings and error analysis](../docs/findings.md)

## What changed in the data

All corrected runs reuse the original 1,785 cached feature vectors. The audit required no audio edits or uploads. The later Kaggle file listing has a single extension for 25 previously double-suffixed files. All 1,785 numeric track IDs match one-to-one after suffix normalization. ID matching does not verify byte-level audio identity. In the original Kaggle cache, 25 numeric filenames ended in `.mp3.mp3`. Removing just the last suffix broke the numeric parser. A fallback then found “nava” in the dataset directory. This assigned class 5 to **20 Homayoun** and **5 Rast-Panjgah** tracks, all from artist ID 3. The issue affected NAVA and downstream transfer, with no change to MICM's own labels.

| Class | Original cache | Corrected | Paper Table 2 |
|---|---:|---:|---:|
| Homayoun | 233 | 253 | 253 |
| Rast-Panjgah | 212 | 217 | 217 |
| Nava | 267 | 242 | 242 |
| Shour | 278 | 278 | 279 |

The other three class counts agree with Table 2. The release has one fewer Shour track than the paper. Comparing both caches verified that all 1,785 paths, track order and all three feature arrays were unchanged. Every corrected label agrees with its filename. Both feature caches contain finite, distinct 165-dimensional vectors within each dataset. This does not exclude near-duplicate recordings.

## Which splits were affected?

The original split was reconstructed using the stored record order, the original labels and seed 42. Each row below partitions the same 25 affected tracks. Each track appears once as a test item across the five CV folds.

| Original split | Training | Validation | Test |
|---|---:|---:|---:|
| 80/20 holdout | 19 | 3 | 3 |
| Fold 1 | 20 | 2 | 3 |
| Fold 2 | 13 | 3 | 9 |
| Fold 3 | 18 | 4 | 3 |
| Fold 4 | 15 | 3 | 7 |
| Fold 5 | 17 | 5 | 3 |

**Changing test labels alone.** The reconstructed holdout training means matched the saved Kaggle scaler exactly. Replaying its checkpoint reproduced the full original confusion matrix. The three affected test tracks were Homayoun. The model predicted Nava for all three. Rescoring the same predictions with corrected labels reduced the score from 319/357 (89.36%) to 316/357 (88.52%).

**Changing training labels alone.** Two fresh CPU fits used identical original track assignments, initialization, feature scaling and minibatch order. Both used corrected validation and test labels, with validation for monitoring only. Correcting the 19 training labels raised the number correct from 318/357 (89.08%) to 324/357 (90.76%). Six predictions improved and none worsened on this particular test set. See [paired counts](corrected/fixed_split.json) and [comparison code](../scripts/compare_nava_labels.py). This single split is a diagnostic. It does not establish a general gain of 1.68 percentage points.

## Fresh splits after correction

These CPU runs regenerated the stratified partitions from corrected labels. Changing labels changes the split membership even with an identical seed. The difference from a historical Kaggle score combines partition changes, retraining and device differences.

| Evaluation | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| [NAVA 80/20](corrected/nava_holdout/metrics.json) | 311/357 | 87.11% | 0.8738 |
| [NAVA five-fold, pooled](corrected/nava_cv5/metrics.json) | 1,586/1,785 | 88.85% | 0.8885 |
| [NAVA five-fold by artist ID, pooled](corrected/artist_cv5/metrics.json) | 523/1,785 | 29.30% | 0.2838 |
| [MICM external test, frozen NAVA holdout model](corrected/micm_holdout_transfer/eval_metrics.json) | 328 / 1,136 | 28.87% | 0.2693 |
| [NAVA first fold to MICM, no fine-tuning](corrected/micm_transfer/eval_metrics.json) | 299/1,136 | 26.32% | 0.2523 |

### How well does the model generalize?

In ordinary five-fold CV, 1,778 of 1,785 test tracks shared an artist ID with a fitting track in the same fold. The grouped diagnostic kept artist IDs disjoint across training, validation and test. It used 39 filename IDs and included every class in every test fold. Catalog sizes vary substantially. One ID accounts for 411 tracks and forms a test fold by itself. Grouped fold accuracies ranged from 17.03% to 35.54%. The pooled accuracy weights each track equally.

The 59.55-point gap suggests limited generalization to unseen artist IDs. Differences in instrument, recording conditions and catalog composition may also contribute. ID grouping cannot isolate the effect of performer identity. Report both protocols for new work and reserve grouped evaluation for claims about unseen performers.

| Random track split | Artist-disjoint split |
|---|---|
| ![Corrected track CV counts](corrected/nava_cv5/confusion_matrix_raw.png) | ![Artist CV counts](corrected/artist_cv5/confusion_matrix_raw.png) |

The current notebook uses MICM only once, with the frozen NAVA holdout checkpoint (28.87% locally). Both comparisons below are historical and excluded from that protocol.

On MICM, training and evaluating within MICM reached 85.30% on Kaggle. Direct transfer of the corrected NAVA first-fold CPU model reached 26.32%, below the 39.08% majority-class baseline (444 Shour tracks). Section 6.5 reports 95% using the NAVA-optimized model without dataset-specific tuning. It does not specify enough detail to resolve whether weights were refitted. Keep transfer and within-dataset training separate.

## Original Kaggle run before the fix

The [Kaggle notebook](https://www.kaggle.com/code/amiraliaraghi/ashena-2025-mlp-ecoc-reproduction) completed with two Tesla T4 GPUs, PyTorch 2.11.0+cu130 and about 105 minutes of logged runtime. The seven code cells matched the checkout at `0d076de`. Its unpinned clone did not record a training commit. The [selected log lines](kaggle/summary.log) report zero extraction skips for 1,785 NAVA and 1,136 MICM records. The parser issue did not trigger an extraction warning. Accuracy and macro F1 were checked against all eight confusion matrices.

| Original run | Accuracy | Macro F1 |
|---|---:|---:|
| [NAVA independent, five-fold](kaggle/nava_cv5_independent/metrics.json) | 89.52% | 0.8954 |
| [NAVA independent, holdout](kaggle/nava_holdout_independent/metrics.json) | 89.36% | 0.8938 |
| [NAVA shared layers, five-fold](kaggle/nava_cv5_shared/metrics.json) | 85.71% | 0.8579 |
| [NAVA Hamming](kaggle/nava_cv5_dec_hamming/metrics.json) | 89.52% | 0.8956 |
| [NAVA L1](kaggle/nava_cv5_dec_l1/metrics.json) | 89.52% | 0.8954 |
| [NAVA BCE](kaggle/nava_cv5_dec_bce/metrics.json) | 89.86% | 0.8988 |
| [MICM independent, five-fold](kaggle/micm_cv5_independent/metrics.json) | 85.30% | 0.8334 |
| [NAVA first fold to MICM](kaggle/micm_zeroshot_from_nava/eval_metrics.json) | 27.55% | 0.2666 |

The best historical [architecture](kaggle/nava_ablations/table6_ablation.md) used 128 second-layer units (89.92%). The best historical [feature subset](kaggle/nava_ablations/table7_ablation.md) was chroma plus Mel (89.80%). These searches reused the same folds and the erroneous labels. Treat the rankings as exploratory and use inner validation for selection before reporting an independent test score. L1 and Euclidean decoding give the same nearest binary codeword because their squared-L2 and L1 costs differ by a class-independent constant.

## Implementation review

- Section 5.2 matches the cache settings of 22,050 Hz, hop 512, temporal means of 13 MFCCs, 24 chroma bins and 128 Mel bands. CQT, per-track dB reference, standardization and Euclidean decoding are implementation choices. The paper does not fully specify them.
- Sections 5.4.1–5.4.3 match two ReLU layers (165, 32), independent binary outputs, Adam at 0.001, binary cross-entropy, 20 epochs and batches of 32. Each network has 32,735 parameters. The full ensemble has 2,062,305, inconsistent with the approximate 100,000 in the introduction. Validation is logged and the final epoch is used.
- Section 5.4.2 describes a single 80/20 split. Table 5 and Figure 6 cover all 1,786 tracks. The figure gives 1,720/1,786 (96.30%), close to Table 6 (96.32%). Five-fold pooling is a reconstruction choice. The paper provides no split manifest to establish identical partitions.
- Each fold fits scaling only on training data. Out-of-fold metrics pool five models' test predictions. The saved checkpoint and loss curves belong to fold one. A single saved checkpoint cannot reproduce the pooled CV result by predicting the entire dataset.

## Reproduce the CPU checks

Run from the repository root after installing the package. The CPU audit used Python 3.14.7, PyTorch 2.16.0+cpu, scikit-learn 1.9.1, NumPy 2.5.3, one compute thread, seed 42 and [default settings](../configs/default.yaml). Use the original feature caches as input. The repair command creates a new file.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/relabel_nava.py outputs/features/nava_features.json outputs/features/corrected.json
python scripts/compare_nava_labels.py outputs/features/nava_features.json outputs/features/corrected.json outputs/fixed_split.json
python scripts/train.py --features-json outputs/features/corrected.json --device cpu --cv-folds 1 --output-dir outputs/corrected_cv1
python scripts/train.py --features-json outputs/features/corrected.json --device cpu --cv-folds 5 --output-dir outputs/corrected_cv5
python scripts/train.py --features-json outputs/features/corrected.json --device cpu --cv-folds 5 --group-by-artist --output-dir outputs/artist_cv5
python scripts/evaluate.py --checkpoint outputs/corrected_cv1/model.pt --features-json outputs/features/micm_features.json --device cpu --output-dir outputs/micm_holdout_transfer
# Optional historical comparison only
python scripts/evaluate.py --checkpoint outputs/corrected_cv5/model.pt --features-json outputs/features/micm_features.json --device cpu --output-dir outputs/corrected_transfer
```
