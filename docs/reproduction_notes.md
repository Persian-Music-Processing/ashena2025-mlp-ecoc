# Reproduction Notes — Ambiguities & Design Decisions

During a close reading of **Ashena & Ghaderi (2025)** alongside the foundational references it cites (**Dietterich & Bakiri, 1994/1995**; **Ghaderi, 2000**; **Windeatt & Ghaderi, 2003**; **Ebrat et al., 2022**), we identified **7 places** where the paper either omitted exact implementation details or contained minor internal inconsistencies.

This document transparently records what was ambiguous, what we chose as our default, why we believe it is the most principled choice, and how to override it for ablation.

---

## 1. 24-Bin Microtonal Chroma Algorithm (`chroma_cqt` vs. `chroma_stft`)

- **What the paper says:** Section 5.2 specifies computing 24 chroma bins at `sr = 22050 Hz` and `hop_length = 512` with `librosa` to capture Iranian quarter-tones, without naming the exact `librosa.feature.chroma_*` function.
- **Evidence & analysis:**
  - **Figure 3** renders 24 pitch-class tick labels using quarter-tone arrow notation, which corresponds to `bins_per_octave=24` / `n_chroma=24` in `librosa`.
  - Acoustically, `chroma_stft` projects linearly spaced FFT bins onto pitch classes; at low musical octaves (below ~500 Hz), adjacent quarter-tones (50 cents apart, e.g., ~6 Hz separation at C3 = 130.8 Hz) fall inside a single FFT bin (`22050 / 2048 ≈ 10.8 Hz`), blurring microtonal distinctions. By contrast, `chroma_cqt` uses logarithmically spaced Constant-Q bins matched to musical intervals across octaves.
- **Our choice (default):** `librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=512, n_chroma=24, bins_per_octave=24)`.
- **Override flag:** `--chroma-method stft` (or `audio.chroma_method: stft` in YAML).

---

## 2. Mel Spectrogram Scale (`power_to_db` vs. Linear Power)

- **What the paper says:** Section 5.2 states that 128 Mel bands are computed and averaged across time, while **Figure 4** plots them in decibels from `+0 dB` down to `-80 dB`. It does not explicitly state whether `power_to_db` was applied before temporal averaging.
- **Evidence & analysis:**
  - Linear power spectrograms span 6–8 orders of magnitude, causing loud transient peaks to dominate the temporal mean and hurting MLP gradient conditioning.
  - Applying `librosa.power_to_db(S, ref=np.max)` matches Figure 4's exact `[−80, 0] dB` range and provides **per-track gain invariance**, which is crucial because NAVA mixes studio and live recordings from 40 artists.
- **Our choice (default):** `mel_db: true` with `ref=np.max`.
- **Override flags:** `--no-mel-db` (raw power) or `audio.mel_db_ref: 1.0` (absolute dB).

---

## 3. Feature Normalization Placement & Data Leakage Prevention

- **What the paper says:** **Figure 1** shows `Normalize` placed *before* `Concatenate Features`, without specifying the scaler (`StandardScaler` vs. `MinMaxScaler`) or confirming whether scaler statistics were fit only on the training set.
- **Evidence & analysis:** The three feature blocks live on completely different numerical scales (`MFCC[0]` ≈ `−400 to −100`, `Mel dB` ∈ `[−80, 0]`, `Chroma` ∈ `[0, 1]`). Standardizing each feature dimension to zero mean and unit variance is standard practice for ReLU MLPs trained with Adam and is less sensitive to outliers than MinMax scaling. Critically, fitting scalers on the entire dataset before splitting would leak test-set distributions.
- **Our choice (default):** `PerFeatureNormalizer(method="standard")` fit **strictly on the training fold** and applied independently to the `mfcc`, `chroma`, and `mel` blocks before concatenation.
- **Override flag:** `features.normalization: minmax | none`.

---

## 4. Parameter Count & Independent vs. Shared-Backbone MLPs

- **What the paper says:**
  - **Section 1** claims *"about 100,000 parameters"* (vs. ~5M for BiLGNet).
  - **Section 5.4.1** describes `165 → 165 (ReLU) → 32 (ReLU)` followed by sigmoid outputs.
  - **Section 5.4.2** and **Figure 7** explicitly state that *"each binary classifier within the network is trained independently, targeting one bit position in the ECOC code matrix"*, plotting best/worst/average loss curves across base classifiers.
- **Exact parameter count calculation:**
  - **1 binary MLP** (`165 → 165 → 32 → 1`): `27,390 + 5,312 + 33 =` **`32,735` parameters**.
  - **63 independent binary MLPs** (Exhaustive ECOC): `63 × 32,735 =` **`2,062,305` parameters** (still < 42% of BiLGNet's ~5M).
  - **1 shared-backbone multi-output MLP** (`165 → 165 → 32 → 63`): `27,390 + 5,312 + 2,079 =` **`34,781` parameters**.
  - *(Note: The paper's "~100,000" figure does not match either exact total—it may reflect an earlier draft or approximate count.)*
- **Evidence & analysis:** Classical ECOC theory (Windeatt & Ghaderi, 2003; Dietterich & Bakiri, 1995) recommends **independent** base classifiers to reduce error correlation across bits and genuinely unlock ECOC error correction, which matches Section 5.4.2 and Figure 7 verbatim.
- **Our choice (default):** `mode: independent` (with `BCEWithLogitsLoss` for numerical stability).
- **Override flag:** `--mode shared` (to directly benchmark the 34.8k-parameter shared-backbone variant).

---

## 5. Evaluation Split vs. Full-Dataset Support (`1,786` vs. `~358`)

- **What the paper says:** Section 5.4.2 states an `80%` train / `20%` test split (with `20%` of train used for validation). However, **Table 5** reports total support = **`1,786`** (the entire NAVA dataset), and **Figure 6**'s confusion matrix sums to `1,786` with diagonal sum `259+243+259+245+214+238+262 = 1,720` (`1720 / 1786 = 96.30%`, close to the reported `96.32%`).
- **Interpretation** — A single 20% test set cannot account for the full support. The paper does not specify how predictions for all tracks were obtained. Neither pooling out-of-fold predictions nor evaluation on training data can be inferred from support alone.
- **Default protocol** — Five stratified folds give one held-out prediction per track. Fit the scaler on the fitting partition of each fold. This controls feature scaling across splits but allows the same artist ID to appear in multiple partitions. Use `--group-by-artist --cv-folds 5` on NAVA to keep artist IDs disjoint in both the outer and inner splits. Unequal artist catalog sizes make the inner 20% target approximate.
- **Saved model** — CV metrics pool all five test folds. The checkpoint, normalizer and training curves represent only the first fold. Use the pooled metrics for evaluation, and treat any transfer from that checkpoint as a separate experiment.
- **Override flag:** `--cv-folds 1` for a single stratified 80/20 holdout split (with inner 20% validation split) matching Section 5.4.2 literally.

---

## 6. BCH Code Lengths (`6, 7, 8, 16`) for `K = 7` Classes

- **What the paper says:** Table 6 compares BCH codes with `16, 8, 7, 6` bits alongside the `63`-bit Exhaustive code, without printing the exact matrices or generator polynomials.
- **Evidence & analysis:** Primitive binary BCH codes natively have block lengths $n = 2^m - 1$ (`7, 15, 31, ...`). As Dietterich & Bakiri (1995) note, practical ECOC matrices for non-power-of-2 class counts shorten rows and puncture/extend columns to hit target lengths while preserving row separation and removing constant columns.
- **Our choice (default):** Deterministic pure-NumPy GF(2) cyclic BCH generator in [`src/mlp_ecoc/ecoc.py`](../src/mlp_ecoc/ecoc.py):
  - `16`: Extended BCH(15, 5) + parity bit ($d_{\min} = 8$, corrects $t = 3$ errors).
  - `8`: Extended BCH(7, 4) / Hamming(8, 4) + parity bit ($d_{\min} = 4$, corrects $t = 1$ error).
  - `7`: Exact BCH(7, 4) ($d_{\min} = 3$, corrects $t = 1$ error).
  - `6`: Punctured BCH(7, 4) ($d_{\min} = 2$).

---

## 7. ECOC Decoding Strategy (Soft Continuous vs. Hard Hamming)

- **What the paper says:** Section 4 describes minimum-distance decoding against binary codewords without specifying hard Hamming vs. soft continuous distance (e.g., L1, Euclidean, or BCE log-loss).
- **Evidence & analysis:** **Windeatt & Ghaderi (2003)**—co-authored by the second author of this paper—explicitly demonstrate that continuous/soft decoding (such as Euclidean or L1 distance) outperforms hard thresholded Hamming decoding for margin/probability outputs like sigmoid MLPs, reducing ties and preserving classifier confidence.
- **Our choice (default):** `decoder: euclidean` (soft L2 distance over sigmoid probabilities).
- **Override flag:** `--decoder hamming | l1 | bce | euclidean`.

---

## Minor Literature-Table Discrepancies Noted

For completeness, a few minor internal rounding/transcription differences exist in the paper's text vs. tables:
- **Table 5** prints `accuracy: 0.97` (rounded to 2 decimals), whereas the text and Table 6 report **`96.32%`** and the diagonal of Figure 6 yields **`96.30%`**.
- **Table 1** lists `Geravanchizadeh et al. (2022)` as `92%`, while Section 3 prose and Table 9 report `74%`.
- **Section 3** cites MICM as `3,311` samples (from Malekzadeh et al., 2019), while **Table 8** evaluates `1,136` tracks — the run matched 1,136 audio IDs, one fewer than the documented label list.
