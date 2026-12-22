"""Headless unit tests for all plotting utilities (Figures 3–9)."""

from pathlib import Path

import numpy as np

from mlp_ecoc.constants import CANONICAL_DASTGAHS
from mlp_ecoc.plotting import (
    plot_chroma_samples,
    plot_confusion_matrix,
    plot_ecoc_loss_curves,
    plot_mel_samples,
    plot_mfcc_samples,
)


def test_all_plots_generate_nonempty_pngs(tmp_path: Path):
    rng = np.random.default_rng(0)
    samples = [
        {
            "dastgah": name,
            "chroma": rng.uniform(0, 1, size=(24, 40)),
            "mel": rng.uniform(-80, 0, size=(128, 40)),
            "mfcc": rng.normal(0, 10, size=(13, 40)),
        }
        for name in ("Shour", "Mahoor", "Nava")
    ]

    p3 = plot_chroma_samples(samples, tmp_path / "fig3.png")
    p4 = plot_mel_samples(samples, tmp_path / "fig4.png")
    p5 = plot_mfcc_samples(samples, tmp_path / "fig5.png")

    cm = np.eye(7, dtype=int) * 10 + 1
    p6 = plot_confusion_matrix(cm, CANONICAL_DASTGAHS, tmp_path / "fig6.png", normalize=False)
    p9 = plot_confusion_matrix(cm, CANONICAL_DASTGAHS, tmp_path / "fig9.png", normalize=True)

    histories = [
        {
            "train_loss": [0.6, 0.4, 0.25],
            "train_acc": [0.7, 0.85, 0.92],
            "val_loss": [0.55, 0.42, 0.3],
            "val_acc": [0.72, 0.82, 0.89],
        },
        {
            "train_loss": [0.65, 0.5, 0.38],
            "train_acc": [0.6, 0.72, 0.8],
            "val_loss": [0.62, 0.55, 0.48],
            "val_acc": [0.62, 0.7, 0.76],
        },
    ]
    p7 = plot_ecoc_loss_curves(histories, tmp_path / "fig7.png")

    for p in (p3, p4, p5, p6, p7, p9):
        assert p.exists()
        assert p.stat().st_size > 1000
