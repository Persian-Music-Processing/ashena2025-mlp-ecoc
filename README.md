# Ashena & Ghaderi (2025) — MLP-ECOC for Iranian Classical Music Classification

[![Paper DOI](https://img.shields.io/badge/DOI-10.1080%2F09298215.2025.2598209-blue)](https://doi.org/10.1080/09298215.2025.2598209)
[![Framework](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An **independent, open-source PyTorch reproduction** of:

> **Mehdi Ashena & Reza Ghaderi (2025).** *Classification of Iranian classical music using a combination of simple networks.* **Journal of New Music Research**, 54(2–3), 89–106.  
> DOI: [`10.1080/09298215.2025.2598209`](https://doi.org/10.1080/09298215.2025.2598209) · [Taylor & Francis Article Page](https://www.tandfonline.com/doi/abs/10.1080/09298215.2025.2598209)

> **Note:** No official author-released code repository was found online for this paper. This repository provides a clean, modular, fully documented implementation from scratch—including transparent notes on every point where the paper left implementation details underspecified (see [`docs/reproduction_notes.md`](docs/reproduction_notes.md)). The copyrighted publisher PDF is **not** hosted in this repository; please access the paper through the official DOI link above.

---

## Documentation Index

- **[Scientific findings and error analysis](docs/findings.md)** · **[Experiment audit and raw metrics](results/README.md)**

- **[Paper Summary (`docs/paper_summary.md`)](docs/paper_summary.md)** — Complete structured summary of Sections 1–8 and full transcriptions of Tables 1–9.
- **[Methodology (`docs/methodology.md`)](docs/methodology.md)** — Radif/Dastgah background, 24-bin microtonal chroma, Exhaustive & BCH ECOC matrices, MLP architecture, exact parameter counts, loss/optimizer, and decoding strategies.
- **[Datasets (`docs/datasets.md`)](docs/datasets.md)** — NAVA and MICM statistics, Kaggle sources, verified file layouts, and exact class-index mappings (including the critical NAVA vs. MICM label ordering difference).
- **[Reproduction Notes (`docs/reproduction_notes.md`)](docs/reproduction_notes.md)** — Careful analysis of every ambiguity/discrepancy in the paper, the principled choices we made, and configurable flags for ablation.
- **[Kaggle Guide (`docs/kaggle_guide.md`)](docs/kaggle_guide.md)** — Running feature extraction, training, ablations, and evaluation on Kaggle GPU via the bundled notebook and CLI.

---

## Method Overview

```mermaid
flowchart LR
    A["Audio Track (MP3/WAV)"] --> B["Resample: 22,050 Hz"]
    B --> C1["MFCC (13)"]
    B --> C2["Chroma CQT (24)"]
    B --> C3["Mel Spectrogram dB (128)"]
    C1 & C2 & C3 --> D["Temporal Mean"]
    D --> E["JSON Feature Cache"]
    E --> F["Split, Fit Scalers on Training Data, Concatenate (165-d)"]
    F --> G["ECOC Matrix (Exhaustive 7×63 or BCH)"]
    G --> H["Binary MLPs (165 → 165 → 32 → 1)"]
    H --> I["Soft/Hard Decoding (Euclidean / L1 / BCE / Hamming)"]
    I --> J["Predicted Dastgah (7 Classes)"]
```

Key design choices (defaults in [`configs/default.yaml`](configs/default.yaml)):
- **Audio features (`165` dims):** `13` MFCC + `24` quarter-tone chroma (`chroma_cqt`, `bins_per_octave=24`) + `128` Mel spectrogram bands (`power_to_db`, `ref=np.max`), all with `hop_length=512` at `sr=22050 Hz`, averaged over time and normalized per feature block on the training split only.
- **ECOC coding:** Dietterich & Bakiri (1994) **Exhaustive** `7 × 63` matrix (pairwise Hamming distance = `32`, error-correcting capacity `t = 15`), plus deterministic pure-NumPy GF(2) **BCH** code matrices for lengths `{6, 7, 8, 16}`.
- **Classifier ensemble:** `L` independent PyTorch MLPs (`165 → 165 (ReLU) → 32 (ReLU) → 1 (logit/sigmoid)`), trained with Adam (`lr=0.001`), `BCEWithLogitsLoss`, `epochs=20`, `batch_size=32`, and `20%` inner validation split. An optional `--mode shared` single-backbone multi-output MLP (`34,781` params) is also included for comparison.
- **Decoding:** Soft **Euclidean** distance by default (following Windeatt & Ghaderi, 2003), with `l1`, `bce`, and hard `hamming` decoding selectable.

---

## Reported Paper Results vs. Reproduction

[Corrected Kaggle runs 17 and 18](results/kaggle-corrected/README.md) produced identical outputs. The primary NAVA holdout reached **86.83%** and the frozen model scored **27.64%** on MICM. The CPU benchmarks below use a separate execution.

**The reported 96.32% NAVA accuracy was not reproduced.** The original Kaggle reader mislabeled 25 tracks with repeated file extensions. The [audit](results/README.md) separates the original runs, a paired training-label check and full retraining. The [fix](docs/datasets.md#nava-filename-issue-found-during-the-kaggle-run) works on the existing dataset without renaming or re-uploading audio.

| Experiment | Accuracy | Macro F1 |
|---|---:|---:|
| NAVA corrected, CPU, 80/20 holdout | 87.11% | 0.8738 |
| NAVA corrected, CPU, five-fold track CV | 88.85% | 0.8885 |
| NAVA corrected, CPU, five-fold artist-disjoint CV | 29.30% | 0.2838 |
| [MICM external test, frozen NAVA holdout model, CPU](results/corrected/micm_holdout_transfer/eval_metrics.json) | 28.87% | 0.2693 |

In the corrected track-level CPU evaluation, 1,778 of 1,785 test tracks shared an artist ID with a fitting track. Use `--group-by-artist --cv-folds 5` to evaluate unseen artist IDs. The paper reports 95% on MICM (Table 8). Section 6.5 describes a NAVA-optimized model without MICM-specific tuning. We freeze the weights and scaler and use MICM only for external testing. The paper does not explicitly describe weight reuse.

---

## Repository Structure

```text
ashena2025-mlp-ecoc/
├── configs/
│   ├── default.yaml               # Default experiment config
│   └── ablations.yaml             # Table 6 & Table 7 ablation grids
├── docs/
│   ├── paper_summary.md           # Full paper summary & Tables 1–9
│   ├── methodology.md             # Mathematical & architectural details
│   ├── datasets.md                # NAVA & MICM specs and label schemas
│   ├── reproduction_notes.md      # Audit of paper ambiguities & our choices
│   └── kaggle_guide.md            # Kaggle GPU execution guide
├── notebooks/
│   └── ashena2025_mlp_ecoc_kaggle.ipynb   # Ready-to-run Kaggle GPU notebook
├── scripts/
│   ├── extract_features.py        # Audio -> JSON feature cache + Fig. 3–5
│   ├── train.py                   # Train & evaluate MLP-ECOC + Fig. 6–7
│   ├── evaluate.py                # Evaluate checkpoint on another JSON
│   └── run_ablations.py           # Run Table 6 & Table 7 sweeps
├── src/mlp_ecoc/
│   ├── constants.py               # Canonical 7 Dastgahs & dataset mappings
│   ├── ecoc.py                    # Exhaustive & GF(2) BCH matrices + decoders
│   ├── features.py                # Librosa extraction, JSON I/O & scalers
│   ├── models.py                  # BinaryMLP, SharedMLP & MLPECOCEnsemble
│   ├── plotting.py                # Fig. 3–9 visualizations
│   ├── training.py                # Splits, CV, training loop & ablations
│   └── utils.py                   # Seeding, device selection, JSON/MD helpers
├── tests/                         # Synthetic-data unit tests (no full training)
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Local Installation

```bash
git clone https://github.com/Persian-Music-Processing/ashena2025-mlp-ecoc.git
cd ashena2025-mlp-ecoc
python3 -m pip install -e ".[dev]"
```

### 2. Run Unit Tests (Synthetic Data Only)

```bash
pytest -v
```

### 3. Extract Features to JSON Cache

```bash
# NAVA dataset
python3 scripts/extract_features.py \
  --dataset nava \
  --data-dir /path/to/nava/Data \
  --output-json data/nava_features.json \
  --plot-dir outputs/sample_plots

# MICM dataset (public on Kaggle: sabermalek/iranian-traditional-music)
python3 scripts/extract_features.py \
  --dataset micm \
  --data-dir /path/to/micm \
  --output-json data/micm_features.json
```

### 4. Train & Evaluate

```bash
# Default: 5-fold stratified CV (one held-out prediction per track)
python3 scripts/train.py \
  --features-json data/nava_features.json \
  --config configs/default.yaml \
  --output-dir outputs/nava_cv5

# Single 80/20 split (literal Sec. 5.4.2 setup) with shared-backbone comparison
python3 scripts/train.py \
  --features-json data/nava_features.json \
  --cv-folds 1 \
  --mode shared \
  --output-dir outputs/nava_shared
```

### 5. Run Paper Ablations (Tables 6 & 7)

```bash
python3 scripts/run_ablations.py \
  --features-json data/nava_features.json \
  --ablations-config configs/ablations.yaml \
  --output-dir outputs/ablations
```

### 6. Run on Kaggle GPU

Upload or push [`notebooks/ashena2025_mlp_ecoc_kaggle.ipynb`](notebooks/ashena2025_mlp_ecoc_kaggle.ipynb) with GPU enabled, the NAVA dataset and the original feature-cache notebook output attached. Full instructions are in [`docs/kaggle_guide.md`](docs/kaggle_guide.md).

---

## Citation

If you use this codebase or reference the paper, please cite the original authors:

```bibtex
@article{ashena2025classification,
  title   = {Classification of Iranian classical music using a combination of simple networks},
  author  = {Ashena, Mehdi and Ghaderi, Reza},
  journal = {Journal of New Music Research},
  volume  = {54},
  number  = {2--3},
  pages   = {89--106},
  year    = {2025},
  doi     = {10.1080/09298215.2025.2598209},
  url     = {https://doi.org/10.1080/09298215.2025.2598209}
}
```
