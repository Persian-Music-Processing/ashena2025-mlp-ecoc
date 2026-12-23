"""Training, cross-validation, evaluation, and ablation runners."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from .constants import CANONICAL_DASTGAHS
from .ecoc import build_code_matrix, code_matrix_stats
from .features import PerFeatureNormalizer, load_feature_json
from .models import MLPECOCEnsemble
from .plotting import plot_confusion_matrix, plot_ecoc_loss_curves
from .utils import dict_rows_to_markdown, get_device, save_json, set_seed


def split_holdout(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split into stratified train/val/test matching Sec. 5.4.2 (64/16/20 effective)."""
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    if val_size > 0.0:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=val_size,
            stratify=y_train_full,
            random_state=seed,
        )
    else:
        X_train, y_train = X_train_full, y_train_full
        X_val = np.empty((0, X.shape[1]), dtype=X.dtype)
        y_val = np.empty((0,), dtype=y.dtype)
    return X_train, X_val, X_test, y_train, y_val, y_test


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> tuple[dict[str, Any], np.ndarray]:
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return (
        {
            "accuracy": acc,
            "accuracy_pct": round(acc * 100.0, 2),
            "macro_f1": float(report_dict["macro avg"]["f1-score"]),
            "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
            "n_samples": int(len(y_true)),
            "classification_report": report_dict,
        },
        cm,
    )


def _save_report_csv(report_dict: dict[str, Any], out_path: Path) -> None:
    df = pd.DataFrame(report_dict).transpose()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)


def artist_splits(y: np.ndarray, artists: np.ndarray, folds: int, seed: int):
    """Keep artist IDs disjoint across fit, validation and test (20% inner target)."""
    if folds < 2 or len(artists) != len(y) or len(np.unique(artists)) < folds:
        raise ValueError("Artist CV needs at least two folds and one artist per fold")
    outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for i, (pool, test) in enumerate(outer.split(y, y, artists)):
        if len(np.unique(artists[pool])) < 5:
            raise ValueError("Need at least five training artists for inner validation")
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + i)
        fit, val = next(inner.split(y[pool], y[pool], artists[pool]))
        yield pool[fit], pool[val], test


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    feature_slices: dict[str, slice],
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    class_names: list[str] | None = None,
    artist_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run training and evaluation using either holdout split (cv_folds=1) or stratified CV."""
    names = class_names or CANONICAL_DASTGAHS
    n_classes = len(names)
    seed = int(config.get("seed", 42))
    set_seed(seed)

    feat_cfg = config.get("features", {})
    ecoc_cfg = config.get("ecoc", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    out_cfg = config.get("output", {})

    normalization = feat_cfg.get("normalization", "standard")
    matrix_type = ecoc_cfg.get("matrix", "exhaustive")
    code_bits = ecoc_cfg.get("code_bits", None)
    decoder = ecoc_cfg.get("decoder", "euclidean")

    hidden1 = int(model_cfg.get("hidden1", X.shape[1]))
    hidden2 = int(model_cfg.get("hidden2", 32))
    dropout = float(model_cfg.get("dropout", 0.0))
    mode = model_cfg.get("mode", "independent")

    epochs = int(train_cfg.get("epochs", 20))
    batch_size = int(train_cfg.get("batch_size", 32))
    lr = float(train_cfg.get("lr", 0.001))
    test_size = float(train_cfg.get("test_size", 0.2))
    val_size = float(train_cfg.get("val_size", 0.2))
    cv_folds = int(train_cfg.get("cv_folds", 1))
    device = get_device(train_cfg.get("device", "auto"))

    code_matrix = build_code_matrix(
        n_classes=n_classes,
        matrix_type=matrix_type,
        code_bits=code_bits,
        seed=seed,
    )
    cm_stats = code_matrix_stats(code_matrix)

    save_dir = Path(output_dir) if output_dir is not None else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    if artist_ids is not None and (cv_folds < 2 or val_size != 0.2):
        raise ValueError("Artist CV requires multiple folds and val_size=0.2")
    if cv_folds <= 1:
        X_tr, X_va, X_te, y_tr, y_va, y_te = split_holdout(
            X, y, test_size=test_size, val_size=val_size, seed=seed
        )
        normalizer = PerFeatureNormalizer(method=normalization)
        X_tr_n = normalizer.fit_transform(X_tr, feature_slices)
        X_va_n = normalizer.transform(X_va) if len(X_va) > 0 else None
        X_te_n = normalizer.transform(X_te)

        ens = MLPECOCEnsemble(
            input_dim=X.shape[1],
            code_matrix=code_matrix,
            hidden1=hidden1,
            hidden2=hidden2,
            dropout=dropout,
            mode=mode,
            device=device,
        )
        histories = ens.fit(
            X_tr_n,
            y_tr,
            X_val=X_va_n,
            y_val=y_va if X_va_n is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )
        y_pred, _, _ = ens.predict(X_te_n, decoder=decoder)
        metrics, conf_mat = _compute_metrics(y_te, y_pred, names)
        metrics["split_mode"] = "holdout_80_20"
        metrics["fold_accuracies_pct"] = [metrics["accuracy_pct"]]
        total_params = ens.total_params
        per_clf_params = ens.per_classifier_params
        final_ens = ens
        final_norm = normalizer
        final_histories = histories
    else:
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        oof_true = np.empty_like(y)
        oof_pred = np.empty_like(y)
        fold_accs: list[float] = []
        final_ens = None
        final_norm = None
        final_histories: list[dict[str, list[float]]] = []

        if artist_ids is None:
            splits = ((pool, None, test) for pool, test in skf.split(X, y))
        else:
            splits = artist_splits(y, artist_ids, cv_folds, seed)
        fold_sizes = []
        for fold_idx, (tr_full_idx, va_idx, te_idx) in enumerate(splits):
            set_seed(seed + fold_idx)
            X_tr_full, y_tr_full = X[tr_full_idx], y[tr_full_idx]
            X_te, y_te = X[te_idx], y[te_idx]
            if va_idx is not None:
                X_tr, y_tr = X_tr_full, y_tr_full
                X_va, y_va = X[va_idx], y[va_idx]
                fold_sizes.append(dict(train=len(y_tr), val=len(y_va), test=len(y_te)))
            elif val_size > 0.0:
                X_tr, X_va, y_tr, y_va = train_test_split(
                    X_tr_full,
                    y_tr_full,
                    test_size=val_size,
                    stratify=y_tr_full,
                    random_state=seed + fold_idx,
                )
            else:
                X_tr, y_tr = X_tr_full, y_tr_full
                X_va, y_va = None, None

            normalizer = PerFeatureNormalizer(method=normalization)
            X_tr_n = normalizer.fit_transform(X_tr, feature_slices)
            X_va_n = normalizer.transform(X_va) if X_va is not None else None
            X_te_n = normalizer.transform(X_te)

            ens = MLPECOCEnsemble(
                input_dim=X.shape[1],
                code_matrix=code_matrix,
                hidden1=hidden1,
                hidden2=hidden2,
                dropout=dropout,
                mode=mode,
                device=device,
            )
            histories = ens.fit(
                X_tr_n,
                y_tr,
                X_val=X_va_n,
                y_val=y_va,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
            )
            preds, _, _ = ens.predict(X_te_n, decoder=decoder)
            oof_true[te_idx] = y_te
            oof_pred[te_idx] = preds
            fold_accs.append(round(float(accuracy_score(y_te, preds)) * 100.0, 2))
            if fold_idx == 0:
                final_ens = ens
                final_norm = normalizer
                final_histories = histories

        metrics, conf_mat = _compute_metrics(oof_true, oof_pred, names)
        metrics["split_mode"] = f"stratified_cv_{cv_folds}fold"
        if artist_ids is not None:
            metrics["split_mode"] = f"artist_grouped_cv_{cv_folds}fold"
            metrics["fold_sizes"] = fold_sizes
        metrics["fold_accuracies_pct"] = fold_accs
        metrics["mean_fold_acc_pct"] = round(float(np.mean(fold_accs)), 2)
        metrics["std_fold_acc_pct"] = round(float(np.std(fold_accs)), 2)
        assert final_ens is not None and final_norm is not None
        total_params = final_ens.total_params
        per_clf_params = final_ens.per_classifier_params

    results: dict[str, Any] = {
        **metrics,
        "ecoc": cm_stats,
        "model": {
            "mode": mode,
            "input_dim": int(X.shape[1]),
            "hidden1": hidden1,
            "hidden2": hidden2,
            "dropout": dropout,
            "per_classifier_params": int(per_clf_params),
            "total_params": int(total_params),
        },
        "decoder": decoder,
        "normalization": normalization,
        "device": str(device),
        "confusion_matrix": conf_mat.tolist(),
    }

    if save_dir is not None:
        save_json(results, save_dir / "metrics.json")
        _save_report_csv(results["classification_report"], save_dir / "classification_report.csv")
        if out_cfg.get("save_model", True):
            final_ens.save(
                save_dir / "model.pt",
                extra_metadata={
                    "normalizer": final_norm.state_dict(),
                    "feature_subset": list(feature_slices.keys()),
                    "classes": names,
                    "config": config,
                },
            )
        if out_cfg.get("save_plots", True):
            plot_confusion_matrix(
                conf_mat,
                names,
                save_dir / "confusion_matrix_raw.png",
                title=f"Confusion Matrix (Acc: {results['accuracy_pct']:.2f}%)",
                normalize=False,
            )
            plot_confusion_matrix(
                conf_mat,
                names,
                save_dir / "confusion_matrix_normalized.png",
                title=f"Normalized Confusion Matrix (Acc: {results['accuracy_pct']:.2f}%)",
                normalize=True,
            )
            if final_histories:
                plot_ecoc_loss_curves(
                    final_histories,
                    save_dir / "loss_curves.png",
                )

    return results


def run_table6_ablation(
    features_json: str | Path,
    base_config: dict[str, Any],
    grid: list[dict[str, Any]],
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    """Run Table 6 ablation sweep: ECOC matrix types/bits x second-layer neuron counts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    subset = base_config.get("features", {}).get("subset", ["mfcc", "chroma", "mel"])
    X, y, _, slices = load_feature_json(features_json, feature_subset=subset)

    rows: list[dict[str, Any]] = []
    for entry in grid:
        cfg = copy.deepcopy(base_config)
        cfg["ecoc"]["matrix"] = entry["matrix"]
        cfg["ecoc"]["code_bits"] = entry["code_bits"]
        cfg["model"]["hidden2"] = entry["hidden2"]
        cfg["output"]["save_model"] = False
        cfg["output"]["save_plots"] = False
        res = train_and_evaluate(X, y, slices, cfg, output_dir=None)
        rows.append(
            {
                "matrix": entry["matrix"],
                "code_bits": entry["code_bits"],
                "hidden2": entry["hidden2"],
                "d_min": res["ecoc"]["min_hamming_dist"],
                "total_params": res["model"]["total_params"],
                "reproduced_acc_pct": res["accuracy_pct"],
                "paper_acc_pct": entry.get("paper_acc", ""),
            }
        )

    pd.DataFrame(rows).to_csv(out / "table6_ablation.csv", index=False)
    (out / "table6_ablation.md").write_text(dict_rows_to_markdown(rows), encoding="utf-8")
    save_json(rows, out / "table6_ablation.json")
    return rows


def run_table7_ablation(
    features_json: str | Path,
    base_config: dict[str, Any],
    grid: list[dict[str, Any]],
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    """Run Table 7 ablation sweep across all 7 non-empty feature subsets."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for entry in grid:
        feats = entry["features"]
        X, y, _, slices = load_feature_json(features_json, feature_subset=feats)
        cfg = copy.deepcopy(base_config)
        cfg["features"]["subset"] = feats
        cfg["output"]["save_model"] = False
        cfg["output"]["save_plots"] = False
        res = train_and_evaluate(X, y, slices, cfg, output_dir=None)
        rows.append(
            {
                "feature_set": entry["name"],
                "input_dim": int(X.shape[1]),
                "reproduced_acc_pct": res["accuracy_pct"],
                "macro_f1": res["macro_f1"],
                "paper_acc_pct": entry.get("paper_acc", ""),
            }
        )

    pd.DataFrame(rows).to_csv(out / "table7_ablation.csv", index=False)
    (out / "table7_ablation.md").write_text(dict_rows_to_markdown(rows), encoding="utf-8")
    save_json(rows, out / "table7_ablation.json")
    return rows
