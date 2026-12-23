"""Unit & smoke tests for PyTorch MLP-ECOC models and training pipeline (synthetic data only)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mlp_ecoc.ecoc import build_code_matrix
from mlp_ecoc.models import BinaryMLP, MLPECOCEnsemble, SharedMLP, count_parameters
from mlp_ecoc.training import artist_splits, train_and_evaluate
from mlp_ecoc.utils import set_seed


def _synthetic_dataset(n_per_class: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_classes = 7
    X_list, y_list = [], []
    for c in range(n_classes):
        center = rng.normal(0.0, 2.5, size=(165,))
        X_list.append(center + rng.normal(0.0, 0.8, size=(n_per_class, 165)))
        y_list.append(np.full(n_per_class, c, dtype=np.int64))
    X = np.concatenate(X_list, axis=0).astype(np.float32)
    y = np.concatenate(y_list, axis=0)
    slices = {"mfcc": slice(0, 13), "chroma": slice(13, 37), "mel": slice(37, 165)}
    return X, y, slices


def test_exact_parameter_counts():
    b_mlp = BinaryMLP(input_dim=165, hidden1=165, hidden2=32)
    assert count_parameters(b_mlp) == 32735

    s_mlp = SharedMLP(input_dim=165, n_bits=63, hidden1=165, hidden2=32)
    assert count_parameters(s_mlp) == 34781

    x = torch.randn(4, 165)
    p_b = b_mlp.predict_proba(x)
    p_s = s_mlp.predict_proba(x)
    assert p_b.shape == (4,)
    assert p_s.shape == (4, 63)
    assert torch.all((p_b >= 0.0) & (p_b <= 1.0))
    assert torch.all((p_s >= 0.0) & (p_s <= 1.0))


def test_artist_splits_keep_all_three_partitions_disjoint():
    X, y, slices = _synthetic_dataset(n_per_class=15)
    artists = np.tile(np.arange(15), 7)
    seen = []
    for train, val, test in artist_splits(y, artists, 5, 42):
        a, b, c = (set(artists[idx]) for idx in (train, val, test))
        assert a.isdisjoint(b) and a.isdisjoint(c) and b.isdisjoint(c)
        assert sorted(np.concatenate([train, val, test])) == list(range(len(y)))
        seen.extend(test)
    assert sorted(seen) == list(range(len(y)))
    cfg = {"model": {"mode": "shared"}, "training": {"cv_folds": 5, "epochs": 1}}
    result = train_and_evaluate(X, y, slices, cfg, artist_ids=artists)
    assert result["split_mode"] == "artist_grouped_cv_5fold"
    assert sum(f["test"] for f in result["fold_sizes"]) == len(y)
    with pytest.raises(ValueError, match="Artist CV"):
        train_and_evaluate(X, y, slices, {}, artist_ids=artists)


@pytest.mark.parametrize("mode,matrix_type,bits", [("independent", "bch", 7), ("shared", "exhaustive", 63)])
def test_ensemble_fit_predict_save_load_smoke(
    tmp_path: Path, mode: str, matrix_type: str, bits: int
):
    set_seed(42)
    X, y, _ = _synthetic_dataset(n_per_class=8, seed=7)
    code_mat = build_code_matrix(7, matrix_type=matrix_type, code_bits=bits)
    ens = MLPECOCEnsemble(input_dim=165, code_matrix=code_mat, mode=mode, device="cpu")
    histories = ens.fit(X, y, X_val=X[:14], y_val=y[:14], epochs=2, batch_size=16, lr=0.005)
    assert len(histories) == (bits if mode == "independent" else 1)
    assert len(histories[0]["train_loss"]) == 2
    assert len(histories[0]["val_loss"]) == 2

    preds, probs, dists = ens.predict(X, decoder="euclidean")
    assert preds.shape == (len(y),)
    assert probs.shape == (len(y), bits)
    assert dists.shape == (len(y), 7)

    ckpt_path = tmp_path / f"ens_{mode}.pt"
    ens.save(ckpt_path, extra_metadata={"tag": "smoke"})
    loaded, meta = MLPECOCEnsemble.load(ckpt_path, device="cpu")
    assert meta["tag"] == "smoke"
    preds2, _, _ = loaded.predict(X, decoder="euclidean")
    assert np.array_equal(preds, preds2)


def test_train_and_evaluate_holdout_smoke(tmp_path: Path):
    X, y, slices = _synthetic_dataset(n_per_class=10, seed=11)
    cfg = {
        "seed": 42,
        "features": {"subset": ["mfcc", "chroma", "mel"], "normalization": "standard"},
        "ecoc": {"matrix": "bch", "code_bits": 7, "decoder": "euclidean"},
        "model": {"hidden1": 32, "hidden2": 16, "dropout": 0.0, "mode": "independent"},
        "training": {
            "lr": 0.005,
            "epochs": 3,
            "batch_size": 16,
            "test_size": 0.2,
            "val_size": 0.2,
            "cv_folds": 1,
            "device": "cpu",
        },
        "output": {"save_model": True, "save_plots": True},
    }
    res = train_and_evaluate(X, y, slices, cfg, output_dir=tmp_path / "run")
    assert res["split_mode"] == "holdout_80_20"
    assert 0.0 <= res["accuracy"] <= 1.0
    assert (tmp_path / "run" / "metrics.json").exists()
    assert (tmp_path / "run" / "classification_report.csv").exists()
    assert (tmp_path / "run" / "model.pt").exists()
    assert (tmp_path / "run" / "confusion_matrix_raw.png").exists()
    assert (tmp_path / "run" / "loss_curves.png").exists()
