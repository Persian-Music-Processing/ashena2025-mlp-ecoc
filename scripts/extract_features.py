#!/usr/bin/env python3
"""CLI to extract MFCC + 24-bin Chroma + Mel features into a JSON cache."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from mlp_ecoc.features import (
    build_feature_json,
    discover_audio_tracks,
    extract_track_features,
)
from mlp_ecoc.plotting import plot_chroma_samples, plot_mel_samples, plot_mfcc_samples
from mlp_ecoc.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract audio features (MFCC + Chroma + Mel) to a JSON file."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default="nava", choices=["nava", "micm", "generic"])
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--chroma-method", type=str, default=None, choices=["cqt", "stft"])
    parser.add_argument("--no-mel-db", action="store_true", help="Use raw linear Mel power.")
    parser.add_argument("--max-tracks", type=int, default=None, help="Optional limit for debugging.")
    parser.add_argument("--num-workers", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument(
        "--plot-dir",
        type=str,
        default=None,
        help="If set, saves Fig. 3–5 sample plots for Shour, Mahoor, and Nava.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    cfg = load_yaml(args.config)
    audio = cfg.get("audio", {})

    sr = int(audio.get("sr", 22050))
    hop_length = int(audio.get("hop_length", 512))
    n_mfcc = int(audio.get("n_mfcc", 13))
    n_mels = int(audio.get("n_mels", 128))
    n_chroma = int(audio.get("n_chroma", 24))
    chroma_method = args.chroma_method or audio.get("chroma_method", "cqt")
    mel_db = False if args.no_mel_db else bool(audio.get("mel_db", True))
    mel_db_ref = audio.get("mel_db_ref", "max")

    payload = build_feature_json(
        data_dir=args.data_dir,
        output_json=args.output_json,
        dataset=args.dataset,
        sr=sr,
        hop_length=hop_length,
        n_mfcc=n_mfcc,
        n_mels=n_mels,
        n_chroma=n_chroma,
        chroma_method=chroma_method,
        mel_db=mel_db,
        mel_db_ref=mel_db_ref,
        max_tracks=args.max_tracks,
        num_workers=args.num_workers,
    )
    meta = payload["metadata"]
    print(
        f"Saved {meta['n_records']} records (skipped {meta['n_skipped']}) -> {args.output_json}"
    )

    if args.plot_dir:
        target_dastgahs = ["Shour", "Mahoor", "Nava"]
        tracks = discover_audio_tracks(args.data_dir, dataset=args.dataset)
        chosen: dict[str, Path] = {}
        for fp, m in tracks:
            d = m["dastgah"]
            if d in target_dastgahs and d not in chosen:
                chosen[d] = fp
            if len(chosen) == len(target_dastgahs):
                break
        samples = []
        for d in target_dastgahs:
            if d not in chosen:
                continue
            out = extract_track_features(
                chosen[d],
                sr=sr,
                hop_length=hop_length,
                n_mfcc=n_mfcc,
                n_mels=n_mels,
                n_chroma=n_chroma,
                chroma_method=chroma_method,
                mel_db=mel_db,
                mel_db_ref=mel_db_ref,
                return_matrices=True,
            )
            samples.append({"dastgah": d, **out["matrices"]})
        if samples:
            pdir = Path(args.plot_dir)
            plot_chroma_samples(samples, pdir / "fig3_chroma_samples.png", sr=sr, hop_length=hop_length)
            plot_mel_samples(samples, pdir / "fig4_mel_samples.png", sr=sr, hop_length=hop_length)
            plot_mfcc_samples(samples, pdir / "fig5_mfcc_samples.png", sr=sr, hop_length=hop_length)
            print(f"Saved sample feature plots -> {pdir}")


if __name__ == "__main__":
    main()
