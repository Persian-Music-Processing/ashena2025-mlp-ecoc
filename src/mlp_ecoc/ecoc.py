"""Error-Correcting Output Codes (ECOC) matrix generation and decoding.

Implements:
- Dietterich & Bakiri (1994) Exhaustive codes for 3 <= k <= 7 (k=7 -> 63 bits, d_min=32).
- Deterministic pure-NumPy GF(2) binary BCH / extended / punctured code matrices
  supporting Table 6 lengths (6, 7, 8, 16) for k=7 classes.
- Hard (Hamming) and soft continuous (Euclidean, L1, BCE) decoders following
  Windeatt & Ghaderi (2003).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np


def _gf2_poly_mul(a: list[int], b: list[int]) -> list[int]:
    """Multiply two binary polynomials (LSB-first coefficient lists) over GF(2)."""
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                res[i + j] ^= cb
    return res


def _bch_codewords_from_generator(n: int, k: int, gen_poly_lsb: list[int]) -> np.ndarray:
    """Generate all 2^k binary codewords of a cyclic (n, k) code over GF(2)."""
    if len(gen_poly_lsb) != (n - k + 1):
        raise ValueError(
            f"Generator degree mismatch for ({n}, {k}): expected length {n - k + 1}, "
            f"got {len(gen_poly_lsb)}"
        )
    codewords = np.zeros((1 << k, n), dtype=np.int64)
    for msg_idx in range(1 << k):
        msg = [(msg_idx >> bit) & 1 for bit in range(k)]
        cw = _gf2_poly_mul(msg, gen_poly_lsb)
        if len(cw) < n:
            cw.extend([0] * (n - len(cw)))
        codewords[msg_idx] = cw[:n]
    return codewords


def _is_valid_column_set(matrix: np.ndarray, forbid_complements: bool = True) -> bool:
    """Check that no column is constant and (optionally) no two are complements/duplicates."""
    n_classes, n_cols = matrix.shape
    seen: set[tuple[int, ...]] = set()
    for j in range(n_cols):
        col = matrix[:, j]
        col_sum = int(col.sum())
        if col_sum == 0 or col_sum == n_classes:
            return False
        t_col = tuple(int(v) for v in col)
        t_comp = tuple(1 - int(v) for v in col)
        if t_col in seen:
            return False
        if forbid_complements and t_comp in seen:
            return False
        seen.add(t_col)
    return True


def _select_max_distance_rows(
    codewords: np.ndarray,
    n_classes: int,
    seed: int = 42,
    forbid_complements: bool = True,
) -> np.ndarray:
    """Select n_classes distinct rows maximizing min pairwise Hamming distance."""
    # Remove duplicate rows while preserving deterministic order.
    unique_rows = np.unique(codewords, axis=0)
    if len(unique_rows) < n_classes:
        raise ValueError(
            f"Codebook has only {len(unique_rows)} unique codewords for {n_classes} classes."
        )

    # First check all-zeros row: avoid constant column when possible.
    rng = np.random.default_rng(seed)
    n_total = len(unique_rows)

    # Compute full pairwise Hamming distance matrix.
    dist = np.abs(unique_rows[:, None, :] - unique_rows[None, :, :]).sum(axis=2)

    # Greedy farthest-point seeding from each possible starting codeword (deterministic).
    best_matrix: np.ndarray | None = None
    best_score: tuple[int, float] = (-1, -1.0)

    # For small codebooks (<= 64 rows), evaluate every start index; otherwise sample.
    starts = list(range(n_total)) if n_total <= 64 else rng.choice(n_total, 32, replace=False).tolist()
    for start in starts:
        chosen = [start]
        while len(chosen) < n_classes:
            remaining = [i for i in range(n_total) if i not in chosen]
            # Pick candidate maximizing minimum distance to already chosen rows,
            # breaking ties by total distance.
            best_cand = max(
                remaining,
                key=lambda i: (int(dist[i, chosen].min()), int(dist[i, chosen].sum())),
            )
            chosen.append(best_cand)
        mat = unique_rows[chosen]
        if _is_valid_column_set(mat, forbid_complements=forbid_complements):
            stats = code_matrix_stats(mat)
            score = (stats["min_hamming_dist"], stats["mean_hamming_dist"])
            if score > best_score:
                best_score = score
                best_matrix = mat

    if best_matrix is not None:
        return best_matrix

    # Fallback: allow complementary columns if strict uniqueness is impossible for short L.
    if forbid_complements:
        return _select_max_distance_rows(
            codewords, n_classes=n_classes, seed=seed, forbid_complements=False
        )

    # Final fallback: drop only constant-column requirement check and pick farthest points.
    chosen = [0]
    while len(chosen) < n_classes:
        remaining = [i for i in range(n_total) if i not in chosen]
        best_cand = max(
            remaining,
            key=lambda i: (int(dist[i, chosen].min()), int(dist[i, chosen].sum())),
        )
        chosen.append(best_cand)
    return unique_rows[chosen]


def _pick_best_columns(matrix: np.ndarray, target_cols: int) -> np.ndarray:
    """Select target_cols non-constant, non-complementary columns maximizing row separation."""
    n_classes, n_cols = matrix.shape
    if n_cols == target_cols:
        return matrix
    if n_cols < target_cols:
        raise ValueError(f"Cannot pick {target_cols} columns from matrix with {n_cols} columns.")

    # Filter out constant columns and complementary duplicates first.
    valid_cols: list[int] = []
    seen: set[tuple[int, ...]] = set()
    for j in range(n_cols):
        col = matrix[:, j]
        if col.sum() in (0, n_classes):
            continue
        t_col = tuple(int(v) for v in col)
        t_comp = tuple(1 - int(v) for v in col)
        if t_col in seen or t_comp in seen:
            continue
        seen.add(t_col)
        valid_cols.append(j)

    if len(valid_cols) < target_cols:
        # Relax complementary constraint if needed.
        valid_cols = [j for j in range(n_cols) if matrix[:, j].sum() not in (0, n_classes)]

    if len(valid_cols) <= 18 and target_cols <= 8 and (
        len(list(combinations(valid_cols, target_cols))) <= 2000
        if len(valid_cols) <= 14
        else False
    ):
        best_sub = None
        best_score = (-1, -1.0)
        for comb in combinations(valid_cols, target_cols):
            sub = matrix[:, list(comb)]
            st = code_matrix_stats(sub)
            score = (st["min_hamming_dist"], st["mean_hamming_dist"])
            if score > best_score:
                best_score = score
                best_sub = sub
        assert best_sub is not None
        return best_sub

    # Greedy column selection maximizing minimum pairwise row Hamming distance.
    chosen: list[int] = []
    remaining = list(valid_cols)
    while len(chosen) < target_cols:
        best_j = remaining[0]
        best_score = (-1, -1.0)
        for j in remaining:
            sub = matrix[:, chosen + [j]]
            st = code_matrix_stats(sub)
            score = (st["min_hamming_dist"], st["mean_hamming_dist"])
            if score > best_score:
                best_score = score
                best_j = j
        chosen.append(best_j)
        remaining.remove(best_j)
    return matrix[:, chosen]


def build_exhaustive_code_matrix(n_classes: int) -> np.ndarray:
    """Build Dietterich & Bakiri (1994) exhaustive binary ECOC matrix.

    For k classes, produces shape (k, 2^(k-1) - 1) with exact pairwise Hamming
    distance 2^(k-2) between every pair of distinct rows.
    For k=7: shape (7, 63), pairwise distance = 32, error-correction capacity t = 15.
    """
    if not (3 <= n_classes <= 12):
        raise ValueError(
            f"Exhaustive ECOC is practical for 3 <= n_classes <= 12, got {n_classes}."
        )
    n_cols = (1 << (n_classes - 1)) - 1
    matrix = np.zeros((n_classes, n_cols), dtype=np.int64)
    # Row 0 is all 1s.
    matrix[0, :] = 1
    # Row r alternates blocks of 2^(n_classes - 1 - r) zeros and ones.
    for r in range(1, n_classes):
        block = 1 << (n_classes - 1 - r)
        for c in range(n_cols):
            matrix[r, c] = (c // block) % 2
    return matrix


def build_bch_code_matrix(n_classes: int, code_length: int, seed: int = 42) -> np.ndarray:
    """Build a deterministic GF(2) BCH-based binary ECOC matrix.

    Supports Table 6 lengths directly:
    - code_length == 16: Extended BCH(15, 5) with overall parity bit (d_min = 8, t = 3).
    - code_length == 8:  Extended BCH(7, 4) / Hamming(8, 4) (d_min = 4, t = 1).
    - code_length == 7:  Exact BCH(7, 4) / Hamming(7, 4) (d_min = 3, t = 1).
    - code_length == 6:  Punctured BCH(7, 4) selecting best 6 columns (d_min = 2).
    Other lengths are derived from BCH(7, 4), BCH(15, 5), or BCH(31, 6).
    """
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}")
    if (1 << code_length) < n_classes:
        raise ValueError(
            f"code_length={code_length} cannot uniquely encode {n_classes} classes."
        )

    if code_length <= 7:
        # BCH(7, 4): g(x) = x^3 + x + 1 -> LSB-first [1, 1, 0, 1]
        base = _bch_codewords_from_generator(7, 4, [1, 1, 0, 1])
        if code_length < 7:
            # Remove constant/redundant columns then pick best code_length columns.
            rows = _select_max_distance_rows(base, n_classes, seed=seed)
            return _pick_best_columns(rows, code_length)
        return _select_max_distance_rows(base, n_classes, seed=seed)

    if code_length == 8:
        # Extended BCH(7, 4) -> (8, 4) with even parity bit, d_min = 4.
        base = _bch_codewords_from_generator(7, 4, [1, 1, 0, 1])
        parity = (base.sum(axis=1, keepdims=True) % 2)
        ext = np.concatenate([base, parity], axis=1)
        return _select_max_distance_rows(ext, n_classes, seed=seed)

    if code_length <= 16:
        # BCH(15, 5): g(x) = x^10 + x^8 + x^5 + x^4 + x^2 + x + 1
        gen_15_5 = [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1]
        base = _bch_codewords_from_generator(15, 5, gen_15_5)
        if code_length == 16:
            parity = (base.sum(axis=1, keepdims=True) % 2)
            ext = np.concatenate([base, parity], axis=1)
            return _select_max_distance_rows(ext, n_classes, seed=seed)
        if code_length == 15:
            return _select_max_distance_rows(base, n_classes, seed=seed)
        rows = _select_max_distance_rows(base, n_classes, seed=seed)
        return _pick_best_columns(rows, code_length)

    if code_length <= 32:
        # BCH(31, 6): g(x) = (x^5+x^2+1) * ... -> degree 25 dual/BCH(31,6) via
        # generator lcm(m1, m3, m5, m7, m11) = standard 2-error-correcting?
        # Here we use BCH(31, 6) simplex-extended generator of degree 25:
        # Using primitive poly p(x) = x^5 + x^2 + 1 gives dual m-sequence code (31, 5, d=16).
        # Combine with parity if code_length == 32; works for up to 32 classes.
        if n_classes <= 32:
            # Dual of Hamming(31, 26) -> m-sequence BCH(31, 5), d_min = 16!
            # Generator polynomial of (31, 5): (x^31 + 1) / (x^5 + x^2 + 1)
            base = _simplex_codewords(5)  # (32, 31), exact pairwise distance 16
            if code_length == 32:
                parity = (base.sum(axis=1, keepdims=True) % 2)
                ext = np.concatenate([base, parity], axis=1)
                return _select_max_distance_rows(ext, n_classes, seed=seed)
            rows = _select_max_distance_rows(base, n_classes, seed=seed)
            return _pick_best_columns(rows, code_length)

    raise ValueError(f"Unsupported BCH code_length={code_length} for n_classes={n_classes}")


def _simplex_codewords(m: int) -> np.ndarray:
    """Generate the (2^m, 2^m - 1) binary simplex code (dual of Hamming/BCH)."""
    n = (1 << m) - 1
    k = m
    # All non-zero m-bit column vectors.
    cols = np.array(
        [[(j >> b) & 1 for b in range(m)] for j in range(1, n + 1)],
        dtype=np.int64,
    ).T  # (m, n)
    msgs = np.array(
        [[(i >> b) & 1 for b in range(m)] for i in range(1 << k)],
        dtype=np.int64,
    )  # (2^m, m)
    return (msgs @ cols) % 2


def build_code_matrix(
    n_classes: int,
    matrix_type: str = "exhaustive",
    code_bits: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Dispatch helper returning an ECOC matrix of shape (n_classes, L)."""
    mtype = matrix_type.strip().lower()
    if mtype == "exhaustive":
        return build_exhaustive_code_matrix(n_classes)
    if mtype == "bch":
        if code_bits is None:
            code_bits = 16
        return build_bch_code_matrix(n_classes, code_length=code_bits, seed=seed)
    raise ValueError(f"Unknown ECOC matrix type: {matrix_type!r} (expected 'exhaustive' or 'bch')")


def code_matrix_stats(code_matrix: np.ndarray) -> dict[str, Any]:
    """Compute structural statistics and error-correction capacity of an ECOC matrix."""
    n_classes, n_bits = code_matrix.shape
    dists = []
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            dists.append(int(np.sum(code_matrix[i] != code_matrix[j])))
    min_d = min(dists) if dists else 0
    max_d = max(dists) if dists else 0
    mean_d = float(np.mean(dists)) if dists else 0.0
    col_sums = code_matrix.sum(axis=0)
    constant_cols = int(np.sum((col_sums == 0) | (col_sums == n_classes)))
    return {
        "n_classes": int(n_classes),
        "n_bits": int(n_bits),
        "min_hamming_dist": int(min_d),
        "max_hamming_dist": int(max_d),
        "mean_hamming_dist": round(mean_d, 4),
        "error_correction_capacity": int((min_d - 1) // 2) if min_d > 0 else 0,
        "constant_columns": constant_cols,
        "unique_rows": int(len(np.unique(code_matrix, axis=0))),
    }


def decode_ecoc(
    probs: np.ndarray,
    code_matrix: np.ndarray,
    method: str = "euclidean",
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode binary classifier probabilities against an ECOC code matrix.

    Args:
        probs: Array of shape (n_samples, n_bits) with predicted probabilities in [0, 1].
        code_matrix: Binary array of shape (n_classes, n_bits) with values in {0, 1}.
        method: One of "euclidean", "l1", "bce", or "hamming".
        eps: Probability clipping epsilon for BCE decoding.

    Returns:
        (pred_indices, distances) where pred_indices has shape (n_samples,) and
        distances has shape (n_samples, n_classes).
    """
    p = np.asarray(probs, dtype=np.float64)
    M = np.asarray(code_matrix, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    if p.shape[1] != M.shape[1]:
        raise ValueError(
            f"Probability width {p.shape[1]} does not match code matrix width {M.shape[1]}."
        )

    dec = method.strip().lower()
    if dec == "euclidean":
        diff = p[:, None, :] - M[None, :, :]
        distances = np.sqrt(np.sum(diff * diff, axis=2))
    elif dec == "l1":
        distances = np.sum(np.abs(p[:, None, :] - M[None, :, :]), axis=2)
    elif dec == "bce":
        p_clip = np.clip(p, eps, 1.0 - eps)
        # BCE(M_c, p) = -(M_c log p + (1 - M_c) log(1 - p))
        log_p = np.log(p_clip)
        log_1mp = np.log(1.0 - p_clip)
        distances = -(log_p @ M.T + log_1mp @ (1.0 - M).T)
    elif dec == "hamming":
        hard = (p >= 0.5).astype(np.float64)
        distances = np.sum(np.abs(hard[:, None, :] - M[None, :, :]), axis=2)
    else:
        raise ValueError(
            f"Unknown decoding method {method!r}. "
            "Choose from: 'euclidean', 'l1', 'bce', 'hamming'."
        )

    preds = np.argmin(distances, axis=1).astype(np.int64)
    return preds, distances
