# Datasets — NAVA & MICM

Both benchmark datasets evaluated in Ashena & Ghaderi (2025) are supported natively with **canonicalized class ordering** so cross-dataset evaluation never suffers from label-index mismatches.

---

## Canonical Class Order

All models, JSON feature caches, tables, and confusion matrices in this repository use the exact class order of **Table 5 and Figures 6, 8, and 9**:

| Canonical ID | Dastgah Name | Common Aliases |
| :---: | :--- | :--- |
| `0` | `Shour` | `Shur`, `Shor` |
| `1` | `Segah` | `Se-Gah` |
| `2` | `Mahoor` | `Mahur` |
| `3` | `Homayoun` | `Homayun` |
| `4` | `Rast-Panjgah` | `Rastpanjgah`, `Rast_Panjgah` |
| `5` | `Nava` | `Navā` |
| `6` | `Chahargah` | `Chahar-Gah`, `Chahārgāh` |

> **Critical Label Ordering Difference:** NAVA and MICM use **different numeric IDs** for the same Dastgahs! Our loaders in [`src/mlp_ecoc/constants.py`](../src/mlp_ecoc/constants.py) and [`src/mlp_ecoc/features.py`](../src/mlp_ecoc/features.py) map both datasets into the unified canonical IDs above automatically.

---

## 1. NAVA Dataset

- **Reference:** Baba Ali, B., Gorgan Mohammadi, A., & Faraji Dizaji, A. (2019). *Nava: A Persian traditional music database for the Dastgah and instrument recognition tasks.* Advanced Signal Processing, 3(2), 125–134.
- **Format:** Solo MP3 performances (44,100 Hz, 16-bit), ~55 hours total, ~40 artists across 5 traditional Iranian instruments (*Tar, Kamancheh, Santur, Setar, Ney*).
- **Kaggle Slug (verified):** `amiraliaraghi/nava-persian-music-dataset` (~5.52 GiB; 1,785 MP3 tracks + split files `all_train.txt`, `dev.txt`, `test.txt`, `train_40.txt`).
- **Source Integrity:** Verified identical file counts, split files, and `{instrument}_{dastgah}` distribution against the original `NavaDataset.zip` archive (5,932,159,322 bytes, 1,785 MP3s).
- **Filename Schema (verified):**
  ```text
  Data/{instrument_id}_{dastgah_id}_{artist_id}_{track_id}.mp3
  ```
  - `instrument_id`: `0=Tar`, `1=Kamancheh`, `2=Santur`, `3=Setar`, `4=Ney`
  - `dastgah_id`: `0=Shour`, `1=Segah`, `2=Mahoor`, `3=Homayoun`, `4=Rast-Panjgah`, `5=Nava`, `6=Chahargah`

### NAVA filename issue found during the Kaggle run

The original feature cache contains **25 tracks ending in `.mp3.mp3`**. The later mounted release lists those same IDs with a single extension. The notebook checks the complete four-field ID, rejects duplicates and requires exactly 1,785 matching IDs. For example, `0_3_03_0.mp3.mp3` and `0_3_03_0.mp3` refer to the same ID. The original reader stripped one suffix, missed the numeric pattern and inferred Nava from the dataset directory. This changed 20 Homayoun and 5 Rast-Panjgah labels to Nava before splitting. In the original seed-42 holdout, **19 were used for fitting, 3 for validation and 3 for testing**. All three affected test tracks were Homayoun. All five CV training partitions were affected too.

Use the numeric IDs even with the repeated extension. The corrected cache matches the class counts below. Loading an old NAVA cache with contradictory numeric labels now raises an error. To preserve the original and reuse the unchanged feature vectors, run

```bash
python scripts/relabel_nava.py outputs/features/nava_features.json outputs/features/corrected.json
python scripts/train.py --features-json outputs/features/corrected.json --cv-folds 5 --output-dir outputs/corrected_cv5
```

Use a fresh output directory for every experiment. The repair writes a new file and refuses to overwrite an existing cache. Refit models after correcting labels, including the NAVA model used for transfer to MICM.

### Table 2 — Tracks & Duration per Dastgah (Paper vs. Verified Kaggle)

| Dastgah | Paper Files | Paper Duration (h) | Verified Kaggle Files |
| :--- | :---: | :---: | :---: |
| Shour | 279 | 8.33 | 278 |
| Mahoor | 272 | 8.42 | 272 |
| Chahargah | 271 | 9.22 | 271 |
| Homayoun | 253 | 8.12 | 253 |
| Segah | 252 | 8.09 | 252 |
| Nava | 242 | 6.40 | 242 |
| Rast-Panjgah | 217 | 6.39 | 217 |
| **Total** | **1,786** | **54.97** | **1,785** *(−1 Shour/Kamancheh)* |

### Table 3 — Tracks per Dastgah × Instrument (Paper / Verified)

| Dastgah | Kamancheh (`1`) | Tar (`0`) | Setar (`3`) | Ney (`4`) | Santur (`2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Shour | 34 / 33 | 57 | 53 | 47 | 88 |
| Mahoor | 50 | 42 | 82 | 48 | 50 |
| Chahargah | 34 | 42 | 67 | 57 | 71 |
| Homayoun | 28 | 50 | 41 | 69 | 65 |
| Segah | 23 | 67 | 39 | 50 | 73 |
| Nava | 41 | 51 | 40 | 57 | 53 |
| Rast-Panjgah | 32 | 39 | 42 | 66 | 38 |

### Table 4 — Tracks & Duration per Instrument (Paper vs. Verified)

| Instrument | Paper Files | Paper Duration (h) | Verified Kaggle Files |
| :--- | :---: | :---: | :---: |
| Kamancheh | 242 | 8.16 | 241 |
| Tar | 348 | 9.23 | 348 |
| Setar | 364 | 12.01 | 364 |
| Ney | 394 | 8.48 | 394 |
| Santur | 438 | 17.10 | 438 |

---

## 2. MICM Dataset

- **Link (Paper Footnote 2):** [`https://www.kaggle.com/datasets/sabermalek/iranian-traditional-music`](https://www.kaggle.com/datasets/sabermalek/iranian-traditional-music) (~30.43 GB, CC BY 4.0).
- **Verified Structure:**
  - `Music/Dastgah/Class.txt` — alternating `(name, id)` pairs.
  - `Music/Dastgah/Label.txt` — alternating `(track_id, class_id)` pairs (**1,137** tracks).
  - `Data/Music/SoundSamples/{track_id}.mp3.wav` (note: duplicated under `s/` on Kaggle — our loader deduplicates by `track_id`!).
- **Original MICM `Class.txt` IDs (remapped automatically to Canonical IDs):**
  - `0=Shour`, `1=Homayoun`, `2=Mahour`, `3=Segah`, `4=Chahargah`, `5=Rastpanjgah`, `6=Nava`

### Class Distribution (Paper Table 8 vs. Verified Kaggle `Label.txt`)

| Dastgah | Table 8 Support | Verified `Label.txt` |
| :--- | :---: | :---: |
| Shour | 444 | 445 |
| Segah | 74 | 74 |
| Mahoor | 150 | 150 |
| Homayoun | 173 | 173 |
| Rast-Panjgah | 94 | 94 |
| Nava | 95 | 95 |
| Chahargah | 106 | 106 |
| **Total** | **1,136** | **1,137** *(+1 Shour)* |

The Kaggle run produced 1,136 unique audio records with the Table 8 distribution, including 444 Shour tracks. The cache contains IDs 1 through 1,137 except 1,080. Zero extraction failures refers to discovered audio files only.

Notice that MICM is strongly **imbalanced** (Shour accounts for ~39% of tracks vs. ~6.5% for Segah), which is why Figure 9 reports a **row-wise normalized confusion matrix** (recall per class).
