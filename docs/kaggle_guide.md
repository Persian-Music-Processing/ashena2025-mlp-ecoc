# Kaggle reproduction guide

Open the [manual notebook](https://www.kaggle.com/code/amiraliaraghi/ashena-2025-nava-manual-retrain) in the owning Kaggle account or import the [repository copy](../notebooks/ashena2025_mlp_ecoc_kaggle.ipynb). Select **GPU T4 x2**, enable Internet for the pinned Git checkout and choose **Save Version → Save & Run All**.

## Inputs

- Attach the NAVA audio dataset `amiraliaraghi/nava-persian-music-dataset` for track-ID verification.
- Attach the output of `amiraliaraghi/ashena-2025-mlp-ecoc-reproduction` containing both original JSON feature caches. Access to the private output is required. The notebook checks both file hashes before use. Raw audio alone cannot substitute for the caches in this notebook.

The notebook repairs the 25 original NAVA labels in a temporary copy and compares all 1,785 numeric IDs with the mounted release. Single and double MP3 extensions are accepted. See the [dataset audit](datasets.md#nava-filename-issue-found-during-the-kaggle-run).

## Protocol

1. Fit the nine Table 6 configurations and seven Table 7 feature sets on the same NAVA fitting partition. Compare them on the 286 validation tracks. The 357 outer test tracks remain excluded from these comparisons.
2. Evaluate the prespecified 63-bit independent ensemble on the NAVA holdout following Section 5.4.2. The network uses 165 and 32 hidden units, Adam at 0.001, batch size 32 and 20 epochs.
3. Report track-level and artist-disjoint five-fold NAVA evaluations separately. Neither supplies the primary transfer checkpoint.
4. Apply the frozen NAVA holdout checkpoint and its scaler once to all 1,136 MICM tracks. No MICM training, normalization fitting or model selection occurs. Section 6.5 motivates this interpretation.

## Outputs

Retrieve `outputs/summary.csv` and `outputs/run.json` from the completed version. The two validation tables, individual classification reports, confusion matrices and NAVA checkpoints are under `outputs/`. For historical comparisons and the CPU reference run, see the [experiment audit](../results/README.md).
