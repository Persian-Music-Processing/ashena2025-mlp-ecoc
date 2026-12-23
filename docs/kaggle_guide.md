# Kaggle GPU Guide

Because both benchmark datasets are hosted directly on Kaggle, running feature extraction, training, and ablations on a **Kaggle GPU notebook** avoids downloading ~36 GB of audio locally and accelerates MLP ensemble training dramatically.

---

## 1. Datasets to Attach

Attach both datasets as inputs to your Kaggle notebook:

1. **NAVA:** `amiraliaraghi/nava-persian-music-dataset` (~5.52 GiB, `1,785` MP3 files)
2. **MICM:** `sabermalek/iranian-traditional-music` (~30.43 GB, `1,136` matched tracks via `Music/Dastgah/Class.txt` + `Label.txt`)

---

## 2. Running the Bundled Notebook

Open [`notebooks/ashena2025_mlp_ecoc_kaggle.ipynb`](../notebooks/ashena2025_mlp_ecoc_kaggle.ipynb) in Kaggle (or push it via the Kaggle CLI):

- **Accelerator:** GPU T4 x2 (or P100)
- **Internet:** Enabled (to clone `https://github.com/Persian-Music-Processing/ashena2025-mlp-ecoc.git` and install any missing packages)

The notebook executes end-to-end:
1. Auto-detects mounted NAVA and MICM paths under `/kaggle/input/`.
2. Extracts `165`-dim features (MFCC 13 + Chroma CQT 24 + Mel dB 128) and caches them as JSON in `/kaggle/working/outputs/features/`.
3. Generates sample feature plots (**Fig. 3, 4, 5**) for Shour, Mahoor, and Nava.
4. Trains the primary Exhaustive 63-bit MLP-ECOC model with **5-fold stratified CV** (one prediction per available track) and logs **Table 5**, **Fig. 6** (confusion matrix), and **Fig. 7** (best/worst/average base classifier loss curves).
5. Runs a single **80/20** holdout split + **shared-backbone** comparison (`34,781` params).
6. Runs **Table 6** (ECOC matrix × hidden neurons) and **Table 7** (feature subset) ablations.
7. Extracts & evaluates on **MICM** (producing **Table 8**, **Fig. 8** raw CM, **Fig. 9** row-normalized CM).
8. Saves all metrics JSON/CSV, Markdown tables, PNG plots, and model checkpoints under `/kaggle/working/outputs/`.

---

## 3. Running via Kaggle CLI (Automated)

Ensure `~/.kaggle/kaggle.json` exists with permissions `600` (never commit this file!):

```bash
chmod 600 ~/.kaggle/kaggle.json

# Push notebook with metadata (kernel-metadata.json)
kaggle kernels push -p /path/to/kernel_dir

# Check execution status
kaggle kernels status amiraliaraghi/ashena2025-mlp-ecoc

# Download all outputs once status == "complete"
kaggle kernels output amiraliaraghi/ashena2025-mlp-ecoc -p outputs/kaggle_run
```

## Reuse the original audio and features

The [NAVA labeling issue](datasets.md#nava-filename-issue-found-during-the-kaggle-run) needs no audio upload or file renaming. The notebook pins the code revision and reads double extensions correctly on fresh extraction. To save extraction time, attach the previous notebook output as an additional input, keep the original NAVA dataset attached and set `os.environ["NAVA_CACHE"]` to the mounted `nava_features.json` path before cell 3. The notebook writes a separate cache and compares all four-field numeric IDs with the mounted release, allowing either one or two MP3 suffixes. Only reuse features from the same audio release and extraction configuration.

The grouped experiment is optional. Run it from the project directory using the corrected cache.

```bash
python scripts/train.py --features-json outputs/features/corrected.json --cv-folds 5 --group-by-artist --output-dir outputs/artist_cv5
```
