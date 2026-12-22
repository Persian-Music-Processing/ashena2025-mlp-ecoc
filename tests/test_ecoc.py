"""Unit tests for Exhaustive & GF(2) BCH ECOC matrices and decoders."""

import numpy as np
import pytest

from mlp_ecoc.ecoc import (
    build_bch_code_matrix,
    build_code_matrix,
    build_exhaustive_code_matrix,
    code_matrix_stats,
    decode_ecoc,
)


def test_exhaustive_matrix_k7_properties():
    mat = build_exhaustive_code_matrix(7)
    assert mat.shape == (7, 63)
    assert set(np.unique(mat)).issubset({0, 1})

    stats = code_matrix_stats(mat)
    assert stats["unique_rows"] == 7
    assert stats["constant_columns"] == 0
    assert stats["min_hamming_dist"] == 32
    assert stats["max_hamming_dist"] == 32
    assert stats["error_correction_capacity"] == 15

    # Ensure no two columns are identical or complements of each other.
    seen = set()
    for j in range(mat.shape[1]):
        col = tuple(int(x) for x in mat[:, j])
        comp = tuple(1 - int(x) for x in mat[:, j])
        assert col not in seen
        assert comp not in seen
        seen.add(col)


@pytest.mark.parametrize(
    "code_bits,expected_min_dist",
    [
        (6, 2),
        (7, 3),
        (8, 4),
        (16, 8),
    ],
)
def test_bch_matrices_table6_lengths(code_bits: int, expected_min_dist: int):
    mat = build_bch_code_matrix(7, code_length=code_bits, seed=42)
    assert mat.shape == (7, code_bits)
    assert set(np.unique(mat)).issubset({0, 1})

    stats = code_matrix_stats(mat)
    assert stats["unique_rows"] == 7
    assert stats["constant_columns"] == 0
    assert stats["min_hamming_dist"] >= expected_min_dist


@pytest.mark.parametrize("decoder", ["euclidean", "l1", "bce", "hamming"])
def test_decode_ecoc_recovers_clean_and_noisy_exhaustive(decoder: str):
    mat = build_code_matrix(7, matrix_type="exhaustive")
    # Clean probabilities (slightly soft).
    probs = np.where(mat == 1, 0.92, 0.08)
    preds, dists = decode_ecoc(probs, mat, method=decoder)
    assert dists.shape == (7, 7)
    assert np.array_equal(preds, np.arange(7))

    # Flip 10 bits (< t=15) on every codeword and verify full error correction.
    rng = np.random.default_rng(123)
    corrupted = probs.copy()
    for c in range(7):
        flip_idx = rng.choice(63, size=10, replace=False)
        corrupted[c, flip_idx] = 1.0 - corrupted[c, flip_idx]
    preds_noisy, _ = decode_ecoc(corrupted, mat, method=decoder)
    assert np.array_equal(preds_noisy, np.arange(7))


def test_decode_invalid_method_raises():
    mat = build_exhaustive_code_matrix(4)
    probs = np.full((2, mat.shape[1]), 0.5)
    with pytest.raises(ValueError, match="Unknown decoding method"):
        decode_ecoc(probs, mat, method="cosine")
