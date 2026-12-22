# Methodology

This document details the signal processing pipeline, error-correcting output code (ECOC) constructions, neural network architecture, training objective, and decoding rules implemented in [`src/mlp_ecoc/`](../src/mlp_ecoc/).

---

## 1. Acoustic & Modal Context

Iranian classical music (*Radif*) is organized into **7 principal Dastgahs**:

`Shour`, `Segah`, `Mahoor`, `Homayoun`, `Rast-Panjgah`, `Nava`, `Chahargah`

Unlike Western 12-tone equal temperament (12-TET), Persian classical music employs non-equal-tempered **microtonal intervals** theoretically modeled on a 24-quarter-tone octave division (and ~17 practical steps per octave). Closely related Dastgahs—such as *Shour* and *Nava*, or *Mahoor* and *Rast-Panjgah*—share overlapping pitch sets and differ in tonic (*shahed*), modal progression, ornamentation, and characteristic *Gusheh* motifs.

Standard audio augmentations (pitch shifting, time stretching, noise injection) risk distorting tonic stability and microtonal spacing, which is why Ashena & Ghaderi (2025) avoid augmentation and favor compact feature representations paired with ensemble decomposition.

---

## 2. Feature Extraction Pipeline

Every audio track is loaded as mono, resampled to **`sr = 22,050 Hz`**, and analyzed with **`hop_length = 512`** (~23.2 ms per frame) using `librosa`:

1. **MFCC (`13` dims):** Captures spectral envelope and instrumental/vocal timbre.
   $$\mathbf{f}_{\text{mfcc}} = \frac{1}{T}\sum_{t=1}^{T} \mathrm{MFCC}(y, sr=22050, n_{\text{mfcc}}=13, \text{hop}=512)_{:, t}$$
2. **Microtonal Chroma (`24` dims):** Constant-Q chromagram with **24 bins per octave** (50-cent quarter-tone resolution), capturing harmonic/modal pitch-class energy distributions.
   $$\mathbf{f}_{\text{chroma}} = \frac{1}{T}\sum_{t=1}^{T} \mathrm{chroma\_cqt}(y, sr=22050, n_{\text{chroma}}=24, \text{bins\_per\_octave}=24, \text{hop}=512)_{:, t}$$
   *(An optional `chroma_stft(..., n_chroma=24)` mode is provided for ablation.)*
3. **Mel Spectrogram (`128` dims):** Log-power Mel filterbank energies (`power_to_db` with `ref=np.max`, matching Fig. 4 of the paper) averaged over time to represent spectral texture and energy distribution.
   $$\mathbf{f}_{\text{mel}} = \frac{1}{T}\sum_{t=1}^{T} \mathrm{power\_to\_db}\big(\mathrm{MelSpec}(y, sr=22050, n_{\text{mels}}=128, \text{hop}=512),\, \mathrm{ref}=\max\big)_{:, t}$$

### Per-Feature Normalization & Concatenation

Following Figure 1 of the paper (`Normalize` → `Concatenate Features`), each feature block is normalized independently using a scaler (`StandardScaler` by default, or `MinMaxScaler`) **fit strictly on the training split** to prevent data leakage, then concatenated into a **`165`-dimensional** feature vector (`13 + 24 + 128 = 165`).

Extracted vectors, labels, and metadata are cached to a **JSON** file so model training and ablations run cleanly without re-decoding audio.

---

## 3. Error-Correcting Output Codes (ECOC)

Given $K = 7$ classes and codeword length $L$, a binary coding matrix $M \in \{0, 1\}^{K \times L}$ assigns each class $c \in \{0, \dots, K-1\}$ a unique codeword $M_c$, and each column $M_{:, j}$ defines a binary partition of the classes trained by classifier $h_j$.

If the minimum pairwise Hamming distance between any two distinct rows is $d_{\min}$, the code can detect up to $d_{\min} - 1$ bit errors and **correct up to**:
$$t = \left\lfloor \frac{d_{\min} - 1}{2} \right\rfloor$$
independent binary classifier errors.

### 3.1 Exhaustive Generation ($3 \le K \le 7$)

Following Dietterich & Bakiri (1994), removing constant columns and complementary duplicates leaves exactly:
$$L = 2^{K - 1} - 1$$
distinct informative columns. For $K = 7$:
- Shape: **`(7, 63)`**
- Row 0 is all `1`s; rows $r \in \{1, \dots, 6\}$ alternate runs of $2^{K-1-r}$ zeros and ones.
- Every pair of distinct rows has **exact Hamming distance $d = 2^{K-2} = 32$**.
- Error-correcting capacity: **$t = \lfloor (32 - 1)/2 \rfloor = 15$** bit errors.

### 3.2 BCH Code Matrices ($L \in \{6, 7, 8, 16\}$)

Standard binary BCH codes have block lengths $n = 2^m - 1$. To reproduce Table 6 of the paper deterministically with zero external algebra dependencies, [`src/mlp_ecoc/ecoc.py`](../src/mlp_ecoc/ecoc.py) constructs cyclic GF(2) BCH codebooks and selects $K=7$ codewords maximizing minimum row Hamming distance while ensuring no constant or duplicate columns:

| Requested `code_bits` | GF(2) Construction | Shape | $d_{\min}$ | $t$ |
| :---: | :--- | :---: | :---: | :---: |
| `16` | Extended BCH(15, 5) with overall parity bit (`g(x) = x^10+x^8+x^5+x^4+x^2+x+1`) | `(7, 16)` | 8 | 3 |
| `8` | Extended BCH(7, 4) / Hamming(8, 4) with overall parity bit (`g(x) = x^3+x+1`) | `(7, 8)` | 4 | 1 |
| `7` | Exact BCH(7, 4) / Hamming(7, 4) (`g(x) = x^3+x+1`) | `(7, 7)` | 3 | 1 |
| `6` | Punctured BCH(7, 4) dropping 1 parity column | `(7, 6)` | 2 | 0 |

---

## 4. MLP Architecture & Parameter Counts

Each binary classifier follows Section 5.4.1 / Figure 1:

```text
Input (D = 165)
  └─ Linear(165, 165) + ReLU      [27,390 params]
  └─ Linear(165, 32)  + ReLU      [ 5,312 params]
  └─ Linear(32, 1)    (+ Sigmoid) [    33 params]
```

| Mode | Description | Exact Params (`D=165, h1=165, h2=32, L=63`) |
| :--- | :--- | :---: |
| **`independent`** *(default)* | `L` separate `BinaryMLP` models trained independently per bit (matches Sec. 5.4.2 & Fig. 7) | **32,735** per classifier · **2,062,305** total |
| **`shared`** *(optional)* | Single backbone `165 → 165 → 32` with `L` sigmoid output heads | **34,781** total |

*Note: For `independent` training, we use `BCEWithLogitsLoss` (log-sum-exp stabilized sigmoid + binary cross-entropy) and apply $\sigma(\cdot)$ at evaluation/decoding time.*

**Training hyperparameters (Sec. 5.4.2):**
- Optimizer: **Adam**, learning rate $\eta = 0.001$
- Loss: Binary Cross-Entropy (BCE)
- Epochs: `20`, Batch size: `32`
- Validation split: `20%` of the training fold (monitored per epoch for Fig. 7)

---

## 5. ECOC Decoding Rules

Given continuous predicted probabilities $\hat{\mathbf{p}} \in [0, 1]^L$ for an input sample and binary codebook $M \in \{0, 1\}^{K \times L}$, the predicted class is $\hat{y} = \arg\min_{c} d(\hat{\mathbf{p}}, M_c)$:

| Method | Formula $d(\hat{\mathbf{p}}, M_c)$ | Notes |
| :--- | :--- | :--- |
| **`euclidean`** *(default)* | $\sqrt{\sum_{j=1}^{L} (\hat{p}_j - M_{c,j})^2}$ | Soft decoding; preserves confidence margins and avoids ties (Windeatt & Ghaderi, 2003) |
| **`l1`** | $\sum_{j=1}^{L} \|\hat{p}_j - M_{c,j}\|$ | Soft linear loss decoding |
| **`bce`** | $-\sum_{j=1}^{L} \big[M_{c,j}\log \hat{p}_j + (1-M_{c,j})\log(1-\hat{p}_j)\big]$ | Proper probabilistic log-loss decoding (clipped to $[\epsilon, 1-\epsilon]$) |
| **`hamming`** | $\sum_{j=1}^{L} \mathbb{I}\big[(\hat{p}_j \ge 0.5) \ne M_{c,j}\big]$ | Classic hard-bit decoding (Dietterich & Bakiri, 1994) |
