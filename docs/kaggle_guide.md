# Kaggle reproduction guide

Open the [offline notebook](https://www.kaggle.com/code/amiraliaraghi/ashena-2025-nava-offline) in the owning Kaggle account or import the [repository copy](../notebooks/ashena2025_mlp_ecoc_kaggle.ipynb). Select **GPU T4 x2**, leave Internet off and choose **Save Version → Save & Run All**.

The [published GPU results](../results/kaggle-corrected/README.md) used the earlier Git-based setup. The offline setup was checked locally through the primary holdout. Its full GPU run has not been verified.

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

## Offline setup and troubleshooting

The earlier notebook cloned the repository in cell 1. A DNS failure such as `Could not resolve host: github.com` stopped that version before any model training. The offline version unpacks a compressed JSON mapping of project files in a new temporary directory each time the setup cell runs. It uses the Python packages installed in the Kaggle image. No Git checkout, credentials or online package installation are required.

After the first cell prints `Offline setup complete`, check that the next cell confirms all 1,785 tracks. If a cache is missing or has a different digest, verify the original notebook output attached under Inputs. Do not substitute the audio dataset for the feature caches. If cell 1 still contains `git clone`, open the offline notebook linked above in a fresh session.

The SHA-256 value recorded as `revision` in `outputs/run.json` identifies the embedded source bundle. To update it after editing the package, configuration or training scripts, run the following from the repository root and commit the regenerated notebook alongside the changes.

```bash
python scripts/bundle_notebook.py
python scripts/bundle_notebook.py --check
```
