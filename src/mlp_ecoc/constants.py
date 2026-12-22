"""Canonical class names, dataset ID mappings, and filename aliases."""

from __future__ import annotations

# Canonical class ordering matching Table 5 and Figures 6, 8, 9 of Ashena & Ghaderi (2025).
CANONICAL_DASTGAHS: list[str] = [
    "Shour",
    "Segah",
    "Mahoor",
    "Homayoun",
    "Rast-Panjgah",
    "Nava",
    "Chahargah",
]

DASTGAH_TO_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(CANONICAL_DASTGAHS)
}

# Verified against NAVA Tables 2, 3, and 4 and Kaggle `amiraliaraghi/nava-persian-music-dataset`.
# Filename pattern: Data/{instrument_id}_{dastgah_id}_{artist_id}_{track_id}.mp3
NAVA_INSTRUMENT_ID_TO_NAME: dict[int, str] = {
    0: "Tar",
    1: "Kamancheh",
    2: "Santur",
    3: "Setar",
    4: "Ney",
}

NAVA_DASTGAH_ID_TO_NAME: dict[int, str] = {
    0: "Shour",
    1: "Segah",
    2: "Mahoor",
    3: "Homayoun",
    4: "Rast-Panjgah",
    5: "Nava",
    6: "Chahargah",
}

# Lowercase alias map covering NAVA, MICM Class.txt, and common transliteration variants.
DASTGAH_ALIASES: dict[str, str] = {
    "shour": "Shour",
    "shur": "Shour",
    "shor": "Shour",
    "segah": "Segah",
    "se-gah": "Segah",
    "se_gah": "Segah",
    "mahoor": "Mahoor",
    "mahour": "Mahoor",
    "mahur": "Mahoor",
    "homayoun": "Homayoun",
    "homayun": "Homayoun",
    "rast-panjgah": "Rast-Panjgah",
    "rastpanjgah": "Rast-Panjgah",
    "rast_panjgah": "Rast-Panjgah",
    "rast panjgah": "Rast-Panjgah",
    "nava": "Nava",
    "chahargah": "Chahargah",
    "chahar-gah": "Chahargah",
    "chahar_gah": "Chahargah",
    "chahargāh": "Chahargah",
}

# Verified from Kaggle `sabermalek/iranian-traditional-music` -> `Music/Dastgah/Class.txt`.
# Kept explicitly for documentation and fallback validation.
MICM_CLASS_ALIASES: dict[int, str] = {
    0: "Shour",
    1: "Homayoun",
    2: "Mahoor",
    3: "Segah",
    4: "Chahargah",
    5: "Rast-Panjgah",
    6: "Nava",
}

FEATURE_DIMS: dict[str, int] = {
    "mfcc": 13,
    "chroma": 24,
    "mel": 128,
}

DEFAULT_FEATURE_ORDER: tuple[str, ...] = ("mfcc", "chroma", "mel")


def canonicalize_dastgah(raw_name: str) -> str:
    """Normalize a raw Dastgah label string to its canonical form."""
    cleaned = raw_name.strip().lower()
    if cleaned in DASTGAH_ALIASES:
        return DASTGAH_ALIASES[cleaned]
    for alias, canonical in DASTGAH_ALIASES.items():
        if alias in cleaned:
            return canonical
    raise ValueError(f"Unknown Dastgah label: {raw_name!r}")
