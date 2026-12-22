"""PyTorch reproduction of Ashena & Ghaderi (2025) MLP-ECOC Dastgah classifier."""

from .constants import (
    CANONICAL_DASTGAHS,
    MICM_CLASS_ALIASES,
    NAVA_DASTGAH_ID_TO_NAME,
    NAVA_INSTRUMENT_ID_TO_NAME,
)
from .ecoc import (
    build_bch_code_matrix,
    build_code_matrix,
    build_exhaustive_code_matrix,
    code_matrix_stats,
    decode_ecoc,
)
from .models import BinaryMLP, MLPECOCEnsemble, SharedMLP

__version__ = "0.1.0"

__all__ = [
    "CANONICAL_DASTGAHS",
    "MICM_CLASS_ALIASES",
    "NAVA_DASTGAH_ID_TO_NAME",
    "NAVA_INSTRUMENT_ID_TO_NAME",
    "BinaryMLP",
    "MLPECOCEnsemble",
    "SharedMLP",
    "build_bch_code_matrix",
    "build_code_matrix",
    "build_exhaustive_code_matrix",
    "code_matrix_stats",
    "decode_ecoc",
]
