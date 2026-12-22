#!/usr/bin/env python3
"""CLI to evaluate a saved MLP-ECOC checkpoint on a cached JSON feature dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from mlp_ecoc.constants import CANONICAL_DASTGAHS
from mlp_ecoc.features import PerFeatureNormalizer, load_feature_json
from mlp_ecoc.models import MLPECOCEnsemble
from mlp_ecoc.plotting import plot_confusion_matrix
from mlp_ecoc.utils import get_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved MLP-ECOC checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--features-json", type=str, required=True)
    parser.add_argument(
        "--decoder",
        type=str,
        default="euclidean",
        choices=["euclidean", "l1", "bce", "hamming"],
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs/eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    ens, meta = MLPECOCEnsemble.load(args.checkpoint, device=device)
    classes = meta.get("classes", CANONICAL_DASTGAHS)
    subset = meta.get("feature_subset", ["mfcc", "chroma", "mel"])
    normalizer = PerFeatureNormalizer.from_state_dict(meta["normalizer"])

    X, y, _, _ = load_feature_json(args.features_json, feature_subset=subset)
    X_n = normalizer.transform(X)
    preds, _, _ = ens.predict(X_n, decoder=args.decoder)

    labels = list(range(len(classes)))
    acc = float(accuracy_score(y, preds))
    report = classification_report(
        y, preds, labels=labels, target_names=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, preds, labels=labels)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "accuracy": acc,
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "n_samples": int(len(y)),
        "decoder": args.decoder,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }
    save_json(result, out_dir / "eval_metrics.json")
    pd.DataFrame(report).transpose().to_csv(out_dir / "eval_report.csv")
    plot_confusion_matrix(
        cm,
        classes,
        out_dir / "eval_cm_raw.png",
        title=f"Evaluation Confusion Matrix (Acc: {result['accuracy_pct']:.2f}%)",
        normalize=False,
    )
    plot_confusion_matrix(
        cm,
        classes,
        out_dir / "eval_cm_normalized.png",
        title=f"Normalized Evaluation CM (Acc: {result['accuracy_pct']:.2f}%)",
        normalize=True,
    )
    print(
        json.dumps(
            {
                "accuracy_pct": result["accuracy_pct"],
                "macro_f1": round(result["macro_f1"], 4),
                "n_samples": result["n_samples"],
                "output_dir": str(out_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
