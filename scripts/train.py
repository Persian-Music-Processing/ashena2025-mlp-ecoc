#!/usr/bin/env python3
"""CLI to train and evaluate the PyTorch MLP-ECOC model from cached JSON features."""

from __future__ import annotations

import argparse
import json

import numpy as np

from mlp_ecoc.features import load_feature_json
from mlp_ecoc.training import train_and_evaluate
from mlp_ecoc.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MLP-ECOC Dastgah classifier.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--features-json", type=str, required=True)
    parser.add_argument("--features", nargs="+", default=None, help="Subset of mfcc chroma mel")
    parser.add_argument("--matrix", type=str, default=None, choices=["exhaustive", "bch"])
    parser.add_argument("--code-bits", type=int, default=None)
    parser.add_argument("--hidden1", type=int, default=None)
    parser.add_argument("--hidden2", type=int, default=None)
    parser.add_argument("--mode", type=str, default=None, choices=["independent", "shared"])
    parser.add_argument(
        "--decoder",
        type=str,
        default=None,
        choices=["euclidean", "l1", "bce", "hamming"],
    )
    parser.add_argument(
        "--normalization",
        type=str,
        default=None,
        choices=["standard", "minmax", "none"],
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--cv-folds", type=int, default=None, help="1 for 80/20 holdout, 5 for CV")
    parser.add_argument("--group-by-artist", action="store_true", help="NAVA artist-disjoint CV")
    parser.add_argument("--device", type=str, default=None, help="e.g. cuda:0, cuda:1, cpu, auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--no-save-model", action="store_true")
    parser.add_argument("--no-save-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.features is not None:
        cfg.setdefault("features", {})["subset"] = args.features
    if args.normalization is not None:
        cfg.setdefault("features", {})["normalization"] = args.normalization
    if args.matrix is not None:
        cfg.setdefault("ecoc", {})["matrix"] = args.matrix
    if args.code_bits is not None:
        cfg.setdefault("ecoc", {})["code_bits"] = args.code_bits
    if args.decoder is not None:
        cfg.setdefault("ecoc", {})["decoder"] = args.decoder
    if args.hidden1 is not None:
        cfg.setdefault("model", {})["hidden1"] = args.hidden1
    if args.hidden2 is not None:
        cfg.setdefault("model", {})["hidden2"] = args.hidden2
    if args.mode is not None:
        cfg.setdefault("model", {})["mode"] = args.mode
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg.setdefault("training", {})["lr"] = args.lr
    if args.cv_folds is not None:
        cfg.setdefault("training", {})["cv_folds"] = args.cv_folds
    if args.device is not None:
        cfg.setdefault("training", {})["device"] = args.device
    if args.output_dir is not None:
        cfg.setdefault("output", {})["dir"] = args.output_dir
    if args.no_save_model:
        cfg.setdefault("output", {})["save_model"] = False
    if args.no_save_plots:
        cfg.setdefault("output", {})["save_plots"] = False

    subset = cfg.get("features", {}).get("subset", ["mfcc", "chroma", "mel"])
    X, y, meta, slices = load_feature_json(args.features_json, feature_subset=subset)
    artists = None
    if args.group_by_artist:
        if any(row.get("artist_id") is None for row in meta):
            raise ValueError("Artist CV requires an artist_id on every track")
        artists = np.array([row["artist_id"] for row in meta])
    out_dir = cfg.get("output", {}).get("dir", "outputs/default")

    results = train_and_evaluate(X, y, slices, cfg, output_dir=out_dir, artist_ids=artists)
    summary = {
        "split_mode": results["split_mode"],
        "accuracy_pct": results["accuracy_pct"],
        "macro_f1": round(results["macro_f1"], 4),
        "weighted_f1": round(results["weighted_f1"], 4),
        "n_samples": results["n_samples"],
        "ecoc_bits": results["ecoc"]["n_bits"],
        "ecoc_d_min": results["ecoc"]["min_hamming_dist"],
        "total_params": results["model"]["total_params"],
        "device": results["device"],
        "output_dir": out_dir,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
