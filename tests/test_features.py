"""Unit tests for audio feature extraction, label parsing, MICM deduplication, and scaling."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mlp_ecoc.features import (
    PerFeatureNormalizer,
    build_feature_json,
    discover_micm_tracks,
    extract_track_features,
    infer_label_from_path,
    load_feature_json,
)


def _write_sine_wav(path: Path, freq: float = 440.0, duration: float = 2.0, sr: int = 44100) -> Path:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sig = 0.4 * np.sin(2.0 * np.pi * freq * t) + 0.1 * np.sin(2.0 * np.pi * freq * 1.5 * t)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), sig.astype(np.float32), sr)
    return path


@pytest.mark.parametrize("chroma_method", ["cqt", "stft"])
def test_extract_track_features_shapes_and_finite(tmp_path: Path, chroma_method: str):
    wav = _write_sine_wav(tmp_path / "0_0_01_00.wav")
    out = extract_track_features(
        wav,
        sr=22050,
        hop_length=512,
        n_mfcc=13,
        n_mels=128,
        n_chroma=24,
        chroma_method=chroma_method,
        mel_db=True,
        return_matrices=True,
    )
    assert out["sr"] == 22050
    assert out["mfcc"].shape == (13,)
    assert out["mel"].shape == (128,)
    assert out["chroma"].shape == (24,)
    assert np.all(np.isfinite(out["mfcc"]))
    assert np.all(np.isfinite(out["mel"]))
    assert np.all(np.isfinite(out["chroma"]))
    assert out["matrices"]["chroma"].shape[0] == 24
    assert out["matrices"]["mel"].shape[0] == 128
    assert out["matrices"]["mfcc"].shape[0] == 13


@pytest.mark.parametrize(
    "path_str,expected_dastgah,expected_label",
    [
        ("Data/0_0_07_00.mp3", "Shour", 0),
        ("Data/1_1_02_03.mp3", "Segah", 1),
        ("Data/2_2_15_09.mp3", "Mahoor", 2),
        ("Data/3_3_08_01.mp3", "Homayoun", 3),
        ("Data/4_4_00_10.mp3", "Rast-Panjgah", 4),
        ("Data/2_5_23_04.mp3", "Nava", 5),
        ("Data/4_6_30_00.mp3", "Chahargah", 6),
        ("Shur/track_01.wav", "Shour", 0),
        ("Rastpanjgah_solo.mp3", "Rast-Panjgah", 4),
        ("mahur_tar_05.wav", "Mahoor", 2),
        ("homayun/sample.mp3", "Homayoun", 3),
    ],
)
def test_infer_label_from_path(path_str: str, expected_dastgah: str, expected_label: int):
    meta = infer_label_from_path(path_str)
    assert meta["dastgah"] == expected_dastgah
    assert meta["label"] == expected_label


@pytest.mark.parametrize("d_id,name", [(3, "Homayoun"), (4, "Rast-Panjgah")])
def test_nava_double_extension(d_id, name):
    meta = infer_label_from_path(f"nava-persian-music-dataset/Data/0_{d_id}_03_0.mp3.mp3")
    assert meta == {
        "label": d_id, "dastgah": name, "instrument": "Tar", "artist_id": 3, "track_id": 0
    }


@pytest.mark.parametrize("filename", ["0_9_03_0.mp3", "0_3_03_bad.mp3"])
def test_invalid_numeric_filename_does_not_inherit_nava(filename):
    with pytest.raises(ValueError):
        infer_label_from_path(f"nava-persian-music-dataset/Data/{filename}")


def test_reject_stale_nava_cache(tmp_path):
    cache = tmp_path / "stale.json"
    cache.write_text(json.dumps({
        "metadata": {"dataset": "nava"},
        "records": [{"path": "Data/0_3_03_0.mp3.mp3", "label": 5}],
    }))
    with pytest.raises(ValueError, match="NAVA label mismatch"):
        load_feature_json(cache)


def test_discover_micm_tracks_deduplicates_and_remaps(tmp_path: Path):
    # Create MICM Class.txt / Label.txt with MICM's non-canonical IDs.
    meta_dir = tmp_path / "Music" / "Dastgah"
    meta_dir.mkdir(parents=True)
    (meta_dir / "Class.txt").write_text(
        "Shour\n0\nHomayoun\n1\nMahour\n2\nSegah\n3\nChahargah\n4\nRastpanjgah\n5\nNava\n6\n",
        encoding="utf-8",
    )
    (meta_dir / "Label.txt").write_text(
        "000001\n1\n000002\n3\n000003\n5\n",  # Homayoun(3), Segah(1), Rast-Panjgah(4)
        encoding="utf-8",
    )
    # Create duplicate trees `Data/` and `s/`.
    for tid in ("000001", "000002", "000003"):
        _write_sine_wav(tmp_path / "Data" / "Music" / "SoundSamples" / f"{tid}.mp3.wav", duration=0.5)
        _write_sine_wav(tmp_path / "s" / "Data" / "Music" / "SoundSamples" / f"{tid}.mp3.wav", duration=0.5)

    tracks = discover_micm_tracks(tmp_path)
    assert len(tracks) == 3
    by_id = {m["track_id"]: (p, m) for p, m in tracks}
    assert by_id["000001"][1]["label"] == 3  # Homayoun canonical ID
    assert by_id["000002"][1]["label"] == 1  # Segah canonical ID
    assert by_id["000003"][1]["label"] == 4  # Rast-Panjgah canonical ID
    assert "s" not in by_id["000001"][0].relative_to(tmp_path).parts


def test_build_load_json_and_normalizer_roundtrip(tmp_path: Path):
    data_dir = tmp_path / "nava" / "Data"
    for i, d_id in enumerate((0, 1, 2)):
        _write_sine_wav(data_dir / f"0_{d_id}_01_0{i}.wav", freq=220.0 * (i + 1), duration=1.0)

    out_json = tmp_path / "features.json"
    payload = build_feature_json(data_dir, out_json, dataset="nava", sr=22050, hop_length=512)
    assert payload["metadata"]["n_records"] == 3

    X, y, meta, slices = load_feature_json(out_json, feature_subset=["mfcc", "chroma", "mel"])
    assert X.shape == (3, 165)
    assert y.tolist() == [0, 1, 2]
    assert slices == {"mfcc": slice(0, 13), "chroma": slice(13, 37), "mel": slice(37, 165)}
    assert len(meta) == 3

    norm = PerFeatureNormalizer("standard")
    X_scaled = norm.fit_transform(X, slices)
    assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-4)

    restored = PerFeatureNormalizer.from_state_dict(norm.state_dict())
    assert np.allclose(restored.transform(X), X_scaled, atol=1e-6)
