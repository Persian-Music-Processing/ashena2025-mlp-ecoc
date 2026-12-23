"""Audio feature extraction, dataset label parsing, JSON caching, and normalization."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
import re
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tqdm import tqdm

from .constants import (
    CANONICAL_DASTGAHS,
    DASTGAH_TO_INDEX,
    DEFAULT_FEATURE_ORDER,
    NAVA_DASTGAH_ID_TO_NAME,
    NAVA_INSTRUMENT_ID_TO_NAME,
    canonicalize_dastgah,
)
from .utils import load_json, save_json

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
# Some NAVA tracks end in .mp3.mp3, so Path.stem still contains one suffix.
_NAVA_FILENAME_RE = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)(?:\.mp3)?$", re.IGNORECASE)


def extract_track_features(
    audio_path: str | Path,
    sr: int = 22050,
    hop_length: int = 512,
    n_mfcc: int = 13,
    n_mels: int = 128,
    n_chroma: int = 24,
    chroma_method: str = "cqt",
    mel_db: bool = True,
    mel_db_ref: str | float = "max",
    return_matrices: bool = False,
) -> dict[str, Any]:
    """Extract time-averaged MFCC, Mel spectrogram, and 24-bin microtonal chroma features.

    Follows Section 5.2 of Ashena & Ghaderi (2025) with principled defaults documented
    in docs/reproduction_notes.md.
    """
    y, actual_sr = librosa.load(str(audio_path), sr=sr, mono=True)
    if y.size == 0:
        raise ValueError(f"Empty audio signal: {audio_path}")

    # 1. MFCC (13 coefficients)
    mfcc_mat = librosa.feature.mfcc(y=y, sr=actual_sr, n_mfcc=n_mfcc, hop_length=hop_length)
    mfcc_vec = np.mean(mfcc_mat, axis=1).astype(np.float32)

    # 2. Mel Spectrogram (128 bands)
    mel_power = librosa.feature.melspectrogram(
        y=y, sr=actual_sr, n_mels=n_mels, hop_length=hop_length
    )
    if mel_db:
        ref_val: Any = np.max if str(mel_db_ref).lower() == "max" else float(mel_db_ref)
        mel_mat = librosa.power_to_db(mel_power, ref=ref_val)
    else:
        mel_mat = mel_power
    mel_vec = np.mean(mel_mat, axis=1).astype(np.float32)

    # 3. Microtonal 24-bin Chroma
    cm = chroma_method.strip().lower()
    if cm == "cqt":
        chroma_mat = librosa.feature.chroma_cqt(
            y=y,
            sr=actual_sr,
            hop_length=hop_length,
            n_chroma=n_chroma,
            bins_per_octave=n_chroma,
        )
    elif cm == "stft":
        chroma_mat = librosa.feature.chroma_stft(
            y=y,
            sr=actual_sr,
            hop_length=hop_length,
            n_chroma=n_chroma,
        )
    else:
        raise ValueError(f"Unknown chroma_method: {chroma_method!r} (expected 'cqt' or 'stft')")
    chroma_vec = np.mean(chroma_mat, axis=1).astype(np.float32)

    # Guard against NaN/Inf from degenerate silence tracks.
    for name, arr in (("mfcc", mfcc_vec), ("mel", mel_vec), ("chroma", chroma_vec)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in extracted {name} features for {audio_path}")

    out: dict[str, Any] = {
        "mfcc": mfcc_vec,
        "chroma": chroma_vec,
        "mel": mel_vec,
        "duration_sec": float(len(y) / actual_sr),
        "sr": int(actual_sr),
    }
    if return_matrices:
        out["matrices"] = {
            "mfcc": mfcc_mat,
            "chroma": chroma_mat,
            "mel": mel_mat,
        }
    return out


def infer_label_from_path(audio_path: str | Path) -> dict[str, Any]:
    """Infer canonical Dastgah label (and optional NAVA metadata) from a file path.

    Handles:
    1. Numeric NAVA pattern: `{inst}_{dastgah}_{artist}_{track}.mp3`
    2. Textual filenames or parent directories containing a Dastgah name/alias
       (e.g., `Shur_01.mp3`, `Rastpanjgah/track.wav`).
    """
    p = Path(audio_path)
    stem = p.stem
    m = _NAVA_FILENAME_RE.match(stem)
    if m:
        inst_id, dast_id, artist_id, track_id = (int(g) for g in m.groups())
        if dast_id in NAVA_DASTGAH_ID_TO_NAME:
            dastgah = NAVA_DASTGAH_ID_TO_NAME[dast_id]
            return {
                "dastgah": dastgah,
                "label": DASTGAH_TO_INDEX[dastgah],
                "instrument": NAVA_INSTRUMENT_ID_TO_NAME.get(inst_id, f"unknown_{inst_id}"),
                "artist_id": artist_id,
                "track_id": track_id,
            }
        raise ValueError(f"Invalid Dastgah ID in NAVA filename: {audio_path}")

    # Never interpret a dataset directory such as nava-persian-music-dataset
    # as a class when the numeric filename is malformed.
    if re.match(r"^\d+_\d+_", stem):
        raise ValueError(f"Malformed NAVA filename: {audio_path}")

    # Try textual alias matching on filename, then parent directory names.
    candidates = [stem, p.parent.name, p.parent.parent.name]
    for cand in candidates:
        if not cand:
            continue
        try:
            dastgah = canonicalize_dastgah(cand)
            return {"dastgah": dastgah, "label": DASTGAH_TO_INDEX[dastgah]}
        except ValueError:
            continue

    raise ValueError(f"Could not infer Dastgah label from path: {audio_path}")


def _parse_kv_pairs(txt_path: Path) -> list[tuple[str, str]]:
    """Parse MICM alternating-line text files (`key\\nvalue\\n...`)."""
    lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) % 2 != 0:
        raise ValueError(f"Expected even number of lines in {txt_path}, got {len(lines)}")
    return [(lines[i], lines[i + 1]) for i in range(0, len(lines), 2)]


def discover_micm_tracks(data_dir: str | Path) -> list[tuple[Path, dict[str, Any]]]:
    """Discover and deduplicate MICM audio tracks using `Music/Dastgah/Class.txt` & `Label.txt`.

    The public Kaggle MICM archive (`sabermalek/iranian-traditional-music`) contains
    duplicate trees (`Data/` and `s/`); this loader deduplicates strictly by track ID.
    """
    root = Path(data_dir)
    class_files = sorted(root.rglob("Dastgah/Class.txt"))
    label_files = sorted(root.rglob("Dastgah/Label.txt"))
    if not class_files or not label_files:
        raise FileNotFoundError(
            f"Could not find Dastgah/Class.txt and Dastgah/Label.txt under {root}"
        )

    class_pairs = _parse_kv_pairs(class_files[0])
    id_to_canonical = {cid: canonicalize_dastgah(name) for name, cid in class_pairs}

    label_pairs = _parse_kv_pairs(label_files[0])
    track_to_dastgah: dict[str, str] = {}
    for track_id, cid in label_pairs:
        track_to_dastgah[track_id.strip()] = id_to_canonical[cid.strip()]

    # Index audio files once, preferring paths without the duplicate `s/` prefix.
    found_audio: dict[str, Path] = {}
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        # Filenames look like `000001.mp3.wav` -> strip all suffixes to get `000001`.
        base_id = fp.name.split(".")[0]
        if base_id not in track_to_dastgah:
            continue
        if base_id not in found_audio:
            found_audio[base_id] = fp
        else:
            rel_parts = fp.relative_to(root).parts
            cur_parts = found_audio[base_id].relative_to(root).parts
            if "s" in cur_parts and "s" not in rel_parts:
                found_audio[base_id] = fp

    records: list[tuple[Path, dict[str, Any]]] = []
    for tid in sorted(found_audio):
        dastgah = track_to_dastgah[tid]
        records.append(
            (
                found_audio[tid],
                {
                    "dastgah": dastgah,
                    "label": DASTGAH_TO_INDEX[dastgah],
                    "track_id": tid,
                },
            )
        )
    return records


def discover_audio_tracks(
    data_dir: str | Path,
    dataset: str = "nava",
) -> list[tuple[Path, dict[str, Any]]]:
    """Discover labeled audio tracks for NAVA, MICM, or a generic folder layout."""
    ds = dataset.strip().lower()
    if ds == "micm":
        return discover_micm_tracks(data_dir)

    root = Path(data_dir)
    records: list[tuple[Path, dict[str, Any]]] = []
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        try:
            meta = infer_label_from_path(fp)
            records.append((fp, meta))
        except ValueError:
            logger.warning("Skipping file with unrecognized label: %s", fp)
    return records


def _extract_one(args: tuple[str, str, dict[str, Any], dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    fp_str, root_str, meta, kwargs = args
    try:
        feats = extract_track_features(fp_str, **kwargs)
        rel_path = str(Path(fp_str).relative_to(root_str))
        rec = {
            "path": rel_path,
            "mfcc": [float(v) for v in feats["mfcc"]],
            "chroma": [float(v) for v in feats["chroma"]],
            "mel": [float(v) for v in feats["mel"]],
            "duration_sec": feats["duration_sec"],
            **meta,
        }
        return rec, None
    except Exception as exc:  # noqa: BLE001
        return None, {"path": fp_str, "error": str(exc)}


def build_feature_json(
    data_dir: str | Path,
    output_json: str | Path,
    dataset: str = "nava",
    sr: int = 22050,
    hop_length: int = 512,
    n_mfcc: int = 13,
    n_mels: int = 128,
    n_chroma: int = 24,
    chroma_method: str = "cqt",
    mel_db: bool = True,
    mel_db_ref: str | float = "max",
    max_tracks: int | None = None,
    num_workers: int = 1,
) -> dict[str, Any]:
    """Extract features for an entire dataset directory and cache them to JSON."""
    tracks = discover_audio_tracks(data_dir, dataset=dataset)
    if max_tracks is not None:
        tracks = tracks[:max_tracks]
    if not tracks:
        raise RuntimeError(f"No labeled audio tracks found under {data_dir} (dataset={dataset})")

    root = Path(data_dir)
    kwargs = {
        "sr": sr,
        "hop_length": hop_length,
        "n_mfcc": n_mfcc,
        "n_mels": n_mels,
        "n_chroma": n_chroma,
        "chroma_method": chroma_method,
        "mel_db": mel_db,
        "mel_db_ref": mel_db_ref,
    }
    tasks = [(str(fp), str(root), meta, kwargs) for fp, meta in tracks]

    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    if num_workers and num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_extract_one, t) for t in tasks]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Extracting {dataset.upper()} features ({num_workers}w)",
            ):
                rec, err = fut.result()
                if rec is not None:
                    records.append(rec)
                elif err is not None:
                    logger.warning("Failed to extract %s: %s", err["path"], err["error"])
                    skipped.append(err)
        records.sort(key=lambda r: r["path"])
    else:
        for t in tqdm(tasks, desc=f"Extracting {dataset.upper()} features"):
            rec, err = _extract_one(t)
            if rec is not None:
                records.append(rec)
            elif err is not None:
                logger.warning("Failed to extract %s: %s", err["path"], err["error"])
                skipped.append(err)

    payload = {
        "metadata": {
            "dataset": dataset,
            "classes": CANONICAL_DASTGAHS,
            "n_records": len(records),
            "n_skipped": len(skipped),
            "sr": sr,
            "hop_length": hop_length,
            "n_mfcc": n_mfcc,
            "n_mels": n_mels,
            "n_chroma": n_chroma,
            "chroma_method": chroma_method,
            "mel_db": mel_db,
            "mel_db_ref": str(mel_db_ref),
        },
        "records": records,
        "skipped": skipped,
    }
    save_json(payload, output_json, indent=2)
    return payload


def load_feature_json(
    json_path: str | Path,
    feature_subset: list[str] | tuple[str, ...] = DEFAULT_FEATURE_ORDER,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, slice]]:
    """Load cached JSON features into X, y, metadata list, and per-block column slices."""
    payload = load_json(json_path)
    records = payload["records"]
    if not records:
        raise ValueError(f"Feature JSON contains no records: {json_path}")

    if payload.get("metadata", {}).get("dataset") == "nava":
        for record in records:
            filename = record["path"].replace("\\", "/").split("/")[-1]
            if _NAVA_FILENAME_RE.fullmatch(Path(filename).stem):
                if infer_label_from_path(filename)["label"] != int(record["label"]):
                    raise ValueError(
                        f"NAVA label mismatch for {filename}. Regenerate the feature cache "
                        "or rebuild its labels from the numeric filenames before training."
                    )

    subset = [f.strip().lower() for f in feature_subset]
    valid = {"mfcc", "chroma", "mel"}
    for name in subset:
        if name not in valid:
            raise ValueError(f"Unknown feature block {name!r}; expected subset of {valid}")

    blocks: list[np.ndarray] = []
    slices: dict[str, slice] = {}
    cursor = 0
    for name in subset:
        arr = np.asarray([r[name] for r in records], dtype=np.float32)
        blocks.append(arr)
        slices[name] = slice(cursor, cursor + arr.shape[1])
        cursor += arr.shape[1]

    X = np.concatenate(blocks, axis=1)
    y = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
    meta = [{k: v for k, v in r.items() if k not in valid} for r in records]
    return X, y, meta, slices


class PerFeatureNormalizer:
    """Fits an independent scaler per feature block on training data only (Fig. 1)."""

    def __init__(self, method: str = "standard") -> None:
        m = method.strip().lower()
        if m not in ("standard", "minmax", "none"):
            raise ValueError(f"Unknown normalization method: {method!r}")
        self.method = m
        self.scalers: dict[str, Any] = {}
        self.feature_slices: dict[str, slice] = {}

    def fit(self, X: np.ndarray, feature_slices: dict[str, slice]) -> "PerFeatureNormalizer":
        self.feature_slices = dict(feature_slices)
        self.scalers = {}
        if self.method == "none":
            return self
        for name, sl in self.feature_slices.items():
            scaler = StandardScaler() if self.method == "standard" else MinMaxScaler()
            scaler.fit(X[:, sl])
            self.scalers[name] = scaler
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.method == "none":
            return np.asarray(X, dtype=np.float32)
        out = np.empty_like(X, dtype=np.float32)
        for name, sl in self.feature_slices.items():
            out[:, sl] = self.scalers[name].transform(X[:, sl]).astype(np.float32)
        return out

    def fit_transform(self, X: np.ndarray, feature_slices: dict[str, slice]) -> np.ndarray:
        return self.fit(X, feature_slices).transform(X)

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "method": self.method,
            "slices": {k: [s.start, s.stop] for k, s in self.feature_slices.items()},
            "scalers": {},
        }
        for name, scaler in self.scalers.items():
            if self.method == "standard":
                state["scalers"][name] = {
                    "mean": scaler.mean_.tolist(),
                    "scale": scaler.scale_.tolist(),
                    "var": scaler.var_.tolist(),
                }
            elif self.method == "minmax":
                state["scalers"][name] = {
                    "scale": scaler.scale_.tolist(),
                    "min": scaler.min_.tolist(),
                    "data_min": scaler.data_min_.tolist(),
                    "data_max": scaler.data_max_.tolist(),
                }
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "PerFeatureNormalizer":
        norm = cls(method=state["method"])
        norm.feature_slices = {k: slice(v[0], v[1]) for k, v in state["slices"].items()}
        for name, params in state.get("scalers", {}).items():
            if norm.method == "standard":
                sc = StandardScaler()
                sc.mean_ = np.asarray(params["mean"], dtype=np.float64)
                sc.scale_ = np.asarray(params["scale"], dtype=np.float64)
                sc.var_ = np.asarray(params["var"], dtype=np.float64)
                sc.n_features_in_ = sc.mean_.shape[0]
                norm.scalers[name] = sc
            elif norm.method == "minmax":
                sc = MinMaxScaler()
                sc.scale_ = np.asarray(params["scale"], dtype=np.float64)
                sc.min_ = np.asarray(params["min"], dtype=np.float64)
                sc.data_min_ = np.asarray(params["data_min"], dtype=np.float64)
                sc.data_max_ = np.asarray(params["data_max"], dtype=np.float64)
                sc.n_features_in_ = sc.scale_.shape[0]
                norm.scalers[name] = sc
        return norm
