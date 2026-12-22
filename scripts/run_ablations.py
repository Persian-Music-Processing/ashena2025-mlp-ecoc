#!/usr/bin/env python3
"""CLI to run Table 6 (ECOC x hidden2) and Table 7 (feature subset) ablations."""

from __future__ import annotations

import argparse

from mlp_ecoc.training import run_table6_ablation, run_table7_ablation
from mlp_ecoc.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Ashena & Ghaderi (2025) ablations.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ablations-config", type=str, default="configs/ablations.yaml")
    parser.add_argument("--features-json", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/ablations")
    parser.add_argument("--cv-folds", type=int, default=None)
    parser.add_argument("--mode", type=str, default=None, choices=["independent", "shared"])
    parser.add_argument("--device", type=str, default=None, help="e.g. cuda:0, cuda:1, cpu, auto")
    parser.add_argument("--only", type=str, default="all", choices=["all", "table6", "table7"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    abl = load_yaml(args.ablations_config)
    if args.cv_folds is not None:
        cfg.setdefault("training", {})["cv_folds"] = args.cv_folds
    if args.mode is not None:
        cfg.setdefault("model", {})["mode"] = args.mode
    if args.device is not None:
        cfg.setdefault("training", {})["device"] = args.device

    if args.only in ("all", "table6"):
        print("Running Table 6 ablation (ECOC matrix x second-layer neurons)...")
        rows6 = run_table6_ablation(
            args.features_json, cfg, abl["table6_matrix_and_neurons"], args.output_dir
        )
        print(f"Completed Table 6 ({len(rows6)} runs).")

    if args.only in ("all", "table7"):
        print("Running Table 7 ablation (feature subsets)...")
        rows7 = run_table7_ablation(
            args.features_json, cfg, abl["table7_feature_subsets"], args.output_dir
        )
        print(f"Completed Table 7 ({len(rows7)} runs).")


if __name__ == "__main__":
    main()
