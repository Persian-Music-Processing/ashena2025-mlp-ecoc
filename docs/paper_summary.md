# Paper Summary — Ashena & Ghaderi (2025)

**Title:** Classification of Iranian classical music using a combination of simple networks  
**Authors:** Mehdi Ashena & Reza Ghaderi (Electrical Engineering, Shahid Beheshti University, Tehran, Iran)  
**Journal:** *Journal of New Music Research*, 2025, Vol. 54, Nos. 2–3, pp. 89–106  
**DOI:** [`10.1080/09298215.2025.2598209`](https://doi.org/10.1080/09298215.2598209)  
**Article History:** Received 23 August 2024 · Accepted 27 November 2025 · Published online 9 December 2025  
**Keywords:** Music information retrieval (MIR), Error-correcting output codes (ECOC), Multilayer perceptron (MLP), Iranian classical music, computational musicology, ensemble learning techniques.

> **Copyright Notice:** This is an original technical summary written for reproduction purposes. The publisher PDF is not distributed here; read the official article at [Taylor & Francis](https://www.tandfonline.com/doi/abs/10.1080/09298215.2025.2598209).

---

## Abstract & Core Contribution

The authors address automatic **Dastgah** classification in Iranian classical music—a challenging non-Western MIR task characterized by closely related modal systems, microtonal intervals, expressive ornamentation, improvisation, and scarce standardized datasets.

Instead of deep recurrent/convolutional networks (such as **BiLGNet**, ~5M parameters, 92% on NAVA), they propose an ensemble of simple **Multilayer Perceptrons (MLPs)** integrated with **Error-Correcting Output Codes (ECOC)**. By decomposing the 7-class Dastgah problem into binary sub-problems using Exhaustive or BCH coding matrices, the model leverages:
- **165-dimensional time-averaged audio features**: 13 MFCCs + 128 Mel spectrogram bands + 24 microtonal chroma bins.
- **Simple binary MLPs**: `165 → 165 (ReLU) → 32 (ReLU) → 1 (Sigmoid)`.
- **State-of-the-art reported accuracy**: **96.32%** on **NAVA** and **95%** on **MICM** (without dataset-specific hyperparameter tuning).

*(See [`reproduction_notes.md`](reproduction_notes.md) for critical caveats regarding parameter count and evaluation support.)*

---

## Section-by-Section Summary

- **Section 1 — Introduction:** Frames the gap in non-Western MIR and the lack of standardized, publicly available Iranian music datasets. Motivates MLP-ECOC as a lightweight, transparent alternative to data-hungry deep networks, claiming ~100k parameters and 20 min training on a single GPU.
- **Section 2 — Iranian Classical Music:** Introduces the *Radif* repertoire, the **7 primary Dastgahs** (*Shour, Segah, Chahargah, Homayoun, Mahoor, Nava, Rast-Panjgah*), the 5 derivative *Avazes*, and *Gushehs*. Discusses the 24-quarter-tone theoretical octave division vs. ~17 practical pitch steps and transposing instruments.
- **Section 3 — Literature Review:** Surveys 15+ studies (2006–2023) spanning Markov models, MLPs, SVMs, fuzzy logic (IT2FS), HMMs, GMM/LDA + i-vectors, AzarNet, ACGAN, BiLGNet, LSTM, and ECOC-SVM in non-speech audio (bird sounds & GTZAN). Summarized in **Table 1**.
- **Section 4 — ECOC:** Explains Dietterich & Bakiri (1994) / Ghaderi (2000) / Windeatt & Ghaderi (2003): decomposing a `k`-class problem into `L` binary classifiers via a `k × L` coding matrix, and decoding predictions by minimum distance to class codewords for fault tolerance and variance/bias reduction.
- **Section 5 — Methodology:**
  - Notes why standard audio augmentation (pitch shifting, time stretching, noise) can corrupt microtonal identity and tonic stability in Iranian classical music.
  - **Feature extraction (Sec. 5.2, Fig. 1–2):** Resample to `22,050 Hz`, `hop_length=512` via `librosa`, extract `13` MFCCs, `128` Mel bands, `24` chroma bins, take mean across time, normalize, concatenate (`165` dims), and store in JSON.
  - **ECOC matrices (Sec. 5.3.1):** Exhaustive generation (`3 ≤ k ≤ 7`, yielding `63` bits for `k=7`) and BCH codes (lengths `6, 7, 8, 16`).
  - **Architecture & training (Sec. 5.4):** `165 → 165 (ReLU) → 32 (ReLU) → 1 (Sigmoid)`, binary cross-entropy loss, Adam (`lr=0.001`), `20` epochs, batch size `32`, `80/20` train/test split with `20%` validation split of train.
- **Section 6 — Results & Analysis:**
  - **6.1 Dataset:** Describes NAVA (Tables 2–4) and visualizes sample 24-bin chroma (Fig. 3), Mel spectrograms (Fig. 4), and MFCCs (Fig. 5) for Shour, Mahoor, and Nava.
  - **6.2 Model training & performance:** Reports **96.32%** test accuracy on NAVA (Table 5, confusion matrix Fig. 6, best/worst/average base-classifier loss curves Fig. 7).
  - **6.3 Architectural variations:** Compares BCH vs. Exhaustive matrices and second-layer neuron counts (Table 6).
  - **6.4 Feature ablations:** Tests all 7 non-empty subsets of `{MFCC, chroma, mel}` (Table 7).
  - **6.5 Generality on MICM:** Evaluates the NAVA-tuned configuration on the imbalanced MICM dataset (`sabermalek/iranian-traditional-music`), achieving **95%** accuracy (Table 8, raw CM Fig. 8, row-normalized CM Fig. 9).
- **Sections 7 & 8 — Conclusion & Future Work:** Recommends testing on heterophonic recordings, Iranian *Avazes*/*Maqams*, and related microtonal traditions (Arabic Maqam, Turkish Makam, Indian Raga).

---

## Transcribed Tables

### Table 1 — Chronological Literature Comparison

| Reference | Year | Features | Classifier | Accuracy (%) | Dataset |
| :--- | :---: | :--- | :--- | :---: | :--- |
| Darabi et al. | 2006 | Frequency-domain interval features | MLP (1 hidden layer) | 71.8 | Not specified |
| Gavahian | 2010 | QCT & tuning profile | Similarity measurement | 71 | Not specified |
| Abdoli | 2011 | Musical interval measurement | IT2FS | 85 | 210 Iranian + 21 Maqam |
| Hajimolahoseini et al. | 2012 | 24-note scale with STFT | 3-layer NN (Gaussian act.) | 100 | 120 synthesized vectors |
| Layegh et al. | 2013 | Inharmonicity, pitch, MFCC, centroid | SVM (RBF) | 65–97 | 1,250 files (12 modes) |
| Peivandi | 2014 | Segmented window features | HMM | 75 | 330 pieces (1 instrument) |
| Abdollahzadegan | 2015 | Note frequency interval analysis | Custom method | 94 | 46 solo samples |
| Beigzadeh & Belali Koochesfahani | 2016 | Local maxima from FT, 20 FFT segments | MLP (2 hidden layers) | 55–64 | Not specified |
| Samsekai Manjabhat et al. | 2017 | Pitch PDF, peak stats, energy, rhythm | FFNN, GMM, DT | 90.14 (raga), 94.83 (tonic) | 213 / 538 Carnatic clips |
| RezezadehAzar et al. | 2018 | FT | AzarNet (CNN+GRU+FC) | 86 | MICM |
| Sharma et al. | 2018 | Perceptual + physical (hybrid) | ECOC + SVM | 87 | GTZAN |
| Vafaeian | 2019 | Temporal, spectral, cepstral | LDA | 84 (Gushehs), 87.9 (notes) | Diverse datasets |
| Ciamarone et al. | 2019 | Tuning approximation | Markov Model | 98 | 73 files (imbalanced) |
| Malekzadeh et al. | 2019 | STFT | ACGAN | 74 | MICM |
| Baba Ali et al. | 2019 | MFCC | LDA, GMM (i-vector/SVM) | 34 | NAVA |
| Heydarian & Bainbridge | 2019 | Spectrogram, chroma, spectral avg | Manhattan Dist., GMM | 90.11 / 89 | 91 Santur pieces (5,706 s) |
| Ghazanfaripour et al. | 2022 | Iranian musical intervals | Complex LSTM | 76 | ARG (5 Dastgahs) |
| Ebrat et al. | 2022 | Chroma, mel-spectrogram, MFCC | BiLGNet (BiLSTM+GRU) | 92 | NAVA |
| Geravanchizadeh et al. | 2022 | FSST2, LCPL | Multiclass SVM | 92 *(74 in prose)* | Not available |
| Han & Peng | 2023 | MFCC | ECOC-SVM | 100 | Macaulay Library (11 birds) |

*(Note: Paper prose reports 74% for Geravanchizadeh et al. (2022) and 71.8%/74.5% slightly differently than Table 1—flagged for transparency.)*

### Tables 2–4 — NAVA Dataset Statistics

See [`datasets.md`](datasets.md) for full transcribed Tables 2, 3, and 4 alongside empirically verified counts from Kaggle.

### Table 5 — NAVA Classification Report (MLP-ECOC)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Shour | 0.95 | 0.92 | 0.94 | 279 |
| Segah | 0.96 | 0.96 | 0.96 | 252 |
| Mahoor | 0.98 | 0.95 | 0.96 | 272 |
| Homayoun | 0.95 | 0.96 | 0.96 | 253 |
| Rast-Panjgah | 0.95 | 0.98 | 0.97 | 217 |
| Nava | 0.96 | 0.97 | 0.97 | 242 |
| Chahargah | 0.98 | 0.98 | 0.98 | 271 |
| **accuracy** | | | **0.97** *(exact: 96.32%)* | **1786** |
| **macro avg** | **0.97** | **0.97** | **0.97** | **1786** |
| **weighted avg** | **0.97** | **0.97** | **0.97** | **1786** |

### Table 6 — ECOC Coding Matrix & Second-Layer Neurons Ablation

| Matrix | Matrix Code Bits | Second Layer Neurons | Accuracy (%) |
| :--- | :---: | :---: | :---: |
| BCH Code | 16 | 10 | 93.95 |
| BCH Code | 8 | 20 | 94.68 |
| BCH Code | 7 | 32 | 94.21 |
| BCH Code | 6 | 64 | 94.57 |
| BCH Code | 6 | 128 | 94.38 |
| BCH Code | 6 | 512 | 93.25 |
| Exhaustive generation | 63 | 16 | 94.95 |
| Exhaustive generation | 63 | 128 | 94.32 |
| **Exhaustive generation** | **63** | **32** | **96.32** |

### Table 7 — Feature Subset Ablation

| Feature Set | Accuracy (%) |
| :--- | :---: |
| **MFCC + chroma + mel spectrogram** | **96.32** |
| MFCC + mel spectrogram | 93.84 |
| Chroma + mel spectrogram | 91.22 |
| MFCC + chroma | 90.23 |
| Mel spectrogram | 88.68 |
| Chroma | 80.22 |
| MFCC | 52.04 |

### Table 8 — MICM Classification Report (MLP-ECOC)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Shour | 0.95 | 0.96 | 0.96 | 444 |
| Segah | 0.96 | 0.89 | 0.92 | 74 |
| Mahoor | 0.95 | 0.95 | 0.95 | 150 |
| Homayoun | 0.95 | 0.94 | 0.95 | 173 |
| Rast-Panjgah | 0.91 | 0.91 | 0.91 | 94 |
| Nava | 0.91 | 0.93 | 0.92 | 95 |
| Chahargah | 0.96 | 0.96 | 0.96 | 106 |
| **accuracy** | | | **0.95** | **1136** |
| **macro avg** | **0.94** | **0.94** | **0.94** | **1136** |
| **weighted avg** | **0.95** | **0.95** | **0.95** | **1136** |

### Table 9 — Comparison with Prior Iranian Classical Music Classifiers

| Model | Dataset | Accuracy (%) |
| :--- | :---: | :---: |
| GMM and LDA (Baba Ali et al., 2019) | NAVA | 34 |
| ACGAN (Malekzadeh et al., 2019) | MICM | 74 |
| LCPL, FSST2, MSVM (Geravanchizadeh et al., 2022) | — | 74 |
| MLP (Layegh et al., 2013) | — | 55–74 |
| Complex LSTM Network (Ghazanfaripour et al., 2022) | — | 74.5 |
| HMM (Peivandi, 2014) | — | 75 |
| IT2FS (Abdoli, 2011; RezezadehAzar et al., 2018) | — | 85 |
| DNN (RezezadehAzar et al., 2018) | MICM | 86 |
| Manhattan Distance & GMM (Heydarian & Bainbridge, 2019) | — | 89–90 |
| Bidirectional LSTM & GRU (Ebrat et al., 2022) | NAVA | 92 |
| Frequency Intervals Detection (Abdollahzadegan, 2015) | — | 93 |
| **MLP-ECOC (Proposed Model)** | **NAVA** | **96.3** |
