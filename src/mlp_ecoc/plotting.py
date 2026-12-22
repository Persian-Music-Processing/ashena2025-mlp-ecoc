"""Publication-style plots reproducing Figures 3–9 of Ashena & Ghaderi (2025)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa.display
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def plot_chroma_samples(
    samples: list[dict[str, Any]],
    output_path: str | Path,
    sr: int = 22050,
    hop_length: int = 512,
) -> Path:
    """Reproduce Fig. 3: 24-bin microtonal chroma plots for sample Dastgahs."""
    n = len(samples)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 3.8), squeeze=False)
    for ax, sample in zip(axes[0], samples):
        chroma = sample["chroma"]
        img = librosa.display.specshow(
            chroma,
            y_axis="chroma",
            x_axis="time",
            sr=sr,
            hop_length=hop_length,
            bins_per_octave=chroma.shape[0],
            ax=ax,
            cmap="coolwarm",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(f"Chroma (24-bin) — Dastgah {sample['dastgah']}", fontsize=10)
        fig.colorbar(img, ax=ax)
    fig.tight_layout()
    out = _ensure_parent(output_path)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mel_samples(
    samples: list[dict[str, Any]],
    output_path: str | Path,
    sr: int = 22050,
    hop_length: int = 512,
) -> Path:
    """Reproduce Fig. 4: Mel spectrogram plots (dB) for sample Dastgahs."""
    n = len(samples)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 3.8), squeeze=False)
    for ax, sample in zip(axes[0], samples):
        mel = sample["mel"]
        img = librosa.display.specshow(
            mel,
            y_axis="mel",
            x_axis="time",
            sr=sr,
            hop_length=hop_length,
            ax=ax,
            cmap="magma",
        )
        ax.set_title(f"Mel Spectrogram — Dastgah {sample['dastgah']}", fontsize=10)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    out = _ensure_parent(output_path)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mfcc_samples(
    samples: list[dict[str, Any]],
    output_path: str | Path,
    sr: int = 22050,
    hop_length: int = 512,
) -> Path:
    """Reproduce Fig. 5: 13-coefficient MFCC plots for sample Dastgahs."""
    n = len(samples)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 3.8), squeeze=False)
    for ax, sample in zip(axes[0], samples):
        mfcc = sample["mfcc"]
        img = librosa.display.specshow(
            mfcc,
            x_axis="time",
            sr=sr,
            hop_length=hop_length,
            ax=ax,
            cmap="coolwarm",
        )
        ax.set_ylabel("MFCC Coefficient Index")
        ax.set_title(f"MFCC — Dastgah {sample['dastgah']}", fontsize=10)
        fig.colorbar(img, ax=ax)
    fig.tight_layout()
    out = _ensure_parent(output_path)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
    normalize: bool = False,
) -> Path:
    """Reproduce Fig. 6, Fig. 8 (raw counts) or Fig. 9 (row-normalized recall)."""
    matrix = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
        matrix = matrix / row_sums
        fmt = ".2f"
        cbar_label = "Recall per Class"
    else:
        fmt = "d"
        matrix = np.rint(matrix).astype(int)
        cbar_label = "Count"

    fig, ax = plt.subplots(figsize=(8.0, 6.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": cbar_label},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.tight_layout()
    out = _ensure_parent(output_path)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ecoc_loss_curves(
    histories: list[dict[str, list[float]]],
    output_path: str | Path,
    title: str = "Loss and Validation Loss for Best, Worst, and Average Models",
) -> Path:
    """Reproduce Fig. 7: best, worst, and average train/val BCE loss curves."""
    if not histories:
        raise ValueError("Cannot plot empty training histories.")

    has_val = all(len(h.get("val_loss", [])) > 0 for h in histories)
    if has_val:
        scores = [h["val_loss"][-1] for h in histories]
        accs = [h["val_acc"][-1] * 100.0 for h in histories]
    else:
        scores = [h["train_loss"][-1] for h in histories]
        accs = [h["train_acc"][-1] * 100.0 for h in histories]

    best_idx = int(np.argmin(scores))
    worst_idx = int(np.argmax(scores))

    train_losses = np.asarray([h["train_loss"] for h in histories], dtype=np.float64)
    avg_train = train_losses.mean(axis=0)
    epochs = np.arange(1, train_losses.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    ax.plot(
        epochs,
        histories[best_idx]["train_loss"],
        color="green",
        label=f"Best Model Loss (Acc: {accs[best_idx]:.2f}%)",
    )
    if has_val:
        ax.plot(
            epochs,
            histories[best_idx]["val_loss"],
            color="green",
            linestyle="--",
            label=f"Best Model Val Loss (Acc: {accs[best_idx]:.2f}%)",
        )

    ax.plot(
        epochs,
        histories[worst_idx]["train_loss"],
        color="orange",
        label=f"Worst Model Loss (Acc: {accs[worst_idx]:.2f}%)",
    )
    if has_val:
        ax.plot(
            epochs,
            histories[worst_idx]["val_loss"],
            color="orange",
            linestyle="--",
            label=f"Worst Model Val Loss (Acc: {accs[worst_idx]:.2f}%)",
        )

    ax.plot(epochs, avg_train, color="blue", label="Average Loss")
    if has_val:
        val_losses = np.asarray([h["val_loss"] for h in histories], dtype=np.float64)
        ax.plot(epochs, val_losses.mean(axis=0), color="blue", linestyle="--", label="Average Val Loss")

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss (BCE)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = _ensure_parent(output_path)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
