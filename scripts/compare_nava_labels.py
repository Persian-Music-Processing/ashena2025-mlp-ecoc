"""Measure the NAVA label fix with identical track IDs, initialization and batches."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from mlp_ecoc.ecoc import build_exhaustive_code_matrix
from mlp_ecoc.features import PerFeatureNormalizer, load_feature_json
from mlp_ecoc.models import MLPECOCEnsemble
from mlp_ecoc.training import split_holdout
from mlp_ecoc.utils import load_json, save_json, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("corrected", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    X, clean, meta, slices = load_feature_json(args.corrected)
    records = load_json(args.original)["records"]
    if [r["path"] for r in records] != [r["path"] for r in meta]:
        raise ValueError("Both caches must contain the same tracks in the same order")
    old = np.array([r["label"] for r in records])
    wrong = old != clean
    idx = np.arange(len(old))
    train, val, test, *_ = split_holdout(idx, old, seed=42)

    def counts(tr, va, te):
        return {k: int(wrong[s].sum()) for k, s in zip(("train", "val", "test"), (tr, va, te))}

    report = {"holdout": counts(train, val, test), "folds": []}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (pool, te) in enumerate(cv.split(idx, old)):
        tr, va = train_test_split(pool, test_size=0.2, stratify=old[pool], random_state=42 + i)
        report["folds"].append(counts(tr, va, te))

    norm = PerFeatureNormalizer()
    x_train = norm.fit_transform(X[train], slices)
    x_val, x_test = norm.transform(X[val]), norm.transform(X[test])
    report["n_test"] = len(test)
    predictions = []
    for name, y in (("original_training", old), ("corrected_training", clean)):
        set_seed(42)
        model = MLPECOCEnsemble(X.shape[1], build_exhaustive_code_matrix(7), device="cpu")
        model.fit(x_train, y[train], X_val=x_val, y_val=clean[val], epochs=20, batch_size=32, lr=0.001)
        pred, _, _ = model.predict(x_test, decoder="euclidean")
        predictions.append(pred)
        report[name] = {
            "correct_vs_original": int((pred == old[test]).sum()),
            "correct_vs_corrected": int((pred == clean[test]).sum()),
        }
    before, after = [p == clean[test] for p in predictions]
    report["gained"] = int((~before & after).sum())
    report["lost"] = int((before & ~after).sum())
    save_json(report, args.output)
    print(report)


if __name__ == "__main__":
    main()
