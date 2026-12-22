"""PyTorch MLP-ECOC models matching Ashena & Ghaderi (2025) Sec. 5.4.

Provides:
- BinaryMLP: single binary classifier `D -> h1 (ReLU) -> h2 (ReLU) -> 1`.
  For default (D=165, h1=165, h2=32): exactly 32,735 trainable parameters.
- SharedMLP: optional shared-backbone multi-output variant `D -> h1 -> h2 -> L`.
  For default (D=165, h1=165, h2=32, L=63): exactly 34,781 trainable parameters.
- MLPECOCEnsemble: trains, evaluates, decodes, saves, and loads the full ensemble.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .ecoc import decode_ecoc


class BinaryMLP(nn.Module):
    """Feedforward binary classifier matching Fig. 1 / Sec. 5.4.1."""

    def __init__(
        self,
        input_dim: int,
        hidden1: int = 165,
        hidden2: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend(
            [
                nn.Linear(hidden1, hidden2),
                nn.ReLU(),
            ]
        )
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden2, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


class SharedMLP(nn.Module):
    """Optional shared-backbone multi-output MLP predicting all L ECOC bits jointly."""

    def __init__(
        self,
        input_dim: int,
        n_bits: int,
        hidden1: int = 165,
        hidden2: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend(
            [
                nn.Linear(hidden1, hidden2),
                nn.ReLU(),
            ]
        )
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden2, n_bits))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def count_parameters(module: nn.Module) -> int:
    """Count total trainable scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class MLPECOCEnsemble:
    """Trains and decodes an ensemble of binary MLPs over an ECOC code matrix."""

    def __init__(
        self,
        input_dim: int,
        code_matrix: np.ndarray,
        hidden1: int = 165,
        hidden2: int = 32,
        dropout: float = 0.0,
        mode: str = "independent",
        device: torch.device | str = "cpu",
    ) -> None:
        self.input_dim = int(input_dim)
        self.code_matrix = np.asarray(code_matrix, dtype=np.int64)
        self.n_classes, self.n_bits = self.code_matrix.shape
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        self.dropout = float(dropout)
        self.mode = mode.strip().lower()
        self.device = torch.device(device)

        if self.mode == "independent":
            self.models: list[nn.Module] = [
                BinaryMLP(self.input_dim, self.hidden1, self.hidden2, self.dropout).to(self.device)
                for _ in range(self.n_bits)
            ]
            self.shared_model: SharedMLP | None = None
        elif self.mode == "shared":
            self.models = []
            self.shared_model = SharedMLP(
                self.input_dim, self.n_bits, self.hidden1, self.hidden2, self.dropout
            ).to(self.device)
        else:
            raise ValueError(f"Unknown mode {mode!r} (expected 'independent' or 'shared')")

        self.histories: list[dict[str, list[float]]] = []

    @property
    def per_classifier_params(self) -> int:
        if self.mode == "independent":
            return count_parameters(self.models[0])
        assert self.shared_model is not None
        return count_parameters(self.shared_model)

    @property
    def total_params(self) -> int:
        if self.mode == "independent":
            return sum(count_parameters(m) for m in self.models)
        assert self.shared_model is not None
        return count_parameters(self.shared_model)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 20,
        batch_size: int = 32,
        lr: float = 0.001,
    ) -> list[dict[str, list[float]]]:
        """Train independent binary MLPs (or shared backbone) with Adam & BCEWithLogitsLoss."""
        X_tr_t = torch.tensor(X_train, dtype=torch.float32)
        Y_tr_bits = self.code_matrix[np.asarray(y_train, dtype=np.int64)]  # (N, L)
        has_val = X_val is not None and y_val is not None
        if has_val:
            X_va_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
            Y_va_bits = self.code_matrix[np.asarray(y_val, dtype=np.int64)]

        criterion = nn.BCEWithLogitsLoss()
        self.histories = []

        if self.mode == "independent":
            for bit_idx, model in enumerate(self.models):
                y_tr_col = torch.tensor(Y_tr_bits[:, bit_idx], dtype=torch.float32)
                loader = DataLoader(
                    TensorDataset(X_tr_t, y_tr_col),
                    batch_size=batch_size,
                    shuffle=True,
                )
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)
                hist: dict[str, list[float]] = {
                    "train_loss": [],
                    "train_acc": [],
                    "val_loss": [],
                    "val_acc": [],
                }
                if has_val:
                    y_va_col = torch.tensor(
                        Y_va_bits[:, bit_idx], dtype=torch.float32, device=self.device
                    )
                for _ in range(epochs):
                    model.train()
                    running_loss = 0.0
                    correct = 0
                    total = 0
                    for xb, yb in loader:
                        xb = xb.to(self.device)
                        yb = yb.to(self.device)
                        optimizer.zero_grad()
                        logits = model(xb)
                        loss = criterion(logits, yb)
                        loss.backward()
                        optimizer.step()
                        bs = xb.size(0)
                        running_loss += float(loss.item()) * bs
                        preds = (torch.sigmoid(logits) >= 0.5).float()
                        correct += int((preds == yb).sum().item())
                        total += bs
                    hist["train_loss"].append(running_loss / max(total, 1))
                    hist["train_acc"].append(correct / max(total, 1))

                    if has_val:
                        model.eval()
                        with torch.no_grad():
                            v_logits = model(X_va_t)
                            v_loss = float(criterion(v_logits, y_va_col).item())
                            v_preds = (torch.sigmoid(v_logits) >= 0.5).float()
                            v_acc = float((v_preds == y_va_col).float().mean().item())
                        hist["val_loss"].append(v_loss)
                        hist["val_acc"].append(v_acc)
                self.histories.append(hist)
        else:
            assert self.shared_model is not None
            y_tr_all = torch.tensor(Y_tr_bits, dtype=torch.float32)
            loader = DataLoader(
                TensorDataset(X_tr_t, y_tr_all),
                batch_size=batch_size,
                shuffle=True,
            )
            optimizer = torch.optim.Adam(self.shared_model.parameters(), lr=lr)
            hist = {
                "train_loss": [],
                "train_acc": [],
                "val_loss": [],
                "val_acc": [],
            }
            if has_val:
                y_va_all = torch.tensor(Y_va_bits, dtype=torch.float32, device=self.device)
            for _ in range(epochs):
                self.shared_model.train()
                running_loss = 0.0
                correct = 0
                total_bits = 0
                total_samples = 0
                for xb, yb in loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    optimizer.zero_grad()
                    logits = self.shared_model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optimizer.step()
                    bs = xb.size(0)
                    running_loss += float(loss.item()) * bs
                    preds = (torch.sigmoid(logits) >= 0.5).float()
                    correct += int((preds == yb).sum().item())
                    total_bits += yb.numel()
                    total_samples += bs
                hist["train_loss"].append(running_loss / max(total_samples, 1))
                hist["train_acc"].append(correct / max(total_bits, 1))

                if has_val:
                    self.shared_model.eval()
                    with torch.no_grad():
                        v_logits = self.shared_model(X_va_t)
                        v_loss = float(criterion(v_logits, y_va_all).item())
                        v_preds = (torch.sigmoid(v_logits) >= 0.5).float()
                        v_acc = float((v_preds == y_va_all).float().mean().item())
                    hist["val_loss"].append(v_loss)
                    hist["val_acc"].append(v_acc)
            self.histories.append(hist)

        return self.histories

    def predict_proba(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Return sigmoid probabilities of shape (n_samples, n_bits)."""
        X_t = torch.tensor(X, dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_t), batch_size=batch_size, shuffle=False)
        outputs: list[np.ndarray] = []

        if self.mode == "independent":
            for model in self.models:
                model.eval()
            with torch.no_grad():
                for (xb,) in loader:
                    xb = xb.to(self.device)
                    cols = [m.predict_proba(xb).cpu().numpy() for m in self.models]
                    outputs.append(np.stack(cols, axis=1))
        else:
            assert self.shared_model is not None
            self.shared_model.eval()
            with torch.no_grad():
                for (xb,) in loader:
                    xb = xb.to(self.device)
                    outputs.append(self.shared_model.predict_proba(xb).cpu().numpy())

        return np.concatenate(outputs, axis=0)

    def predict(
        self,
        X: np.ndarray,
        decoder: str = "euclidean",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict class indices, returning (preds, probs, distances)."""
        probs = self.predict_proba(X)
        preds, distances = decode_ecoc(probs, self.code_matrix, method=decoder)
        return preds, probs, distances

    def save(self, path: str | Path, extra_metadata: dict[str, Any] | None = None) -> Path:
        """Save ensemble architecture, ECOC matrix, weights, and histories."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        state: dict[str, Any] = {
            "input_dim": self.input_dim,
            "code_matrix": self.code_matrix,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
            "dropout": self.dropout,
            "mode": self.mode,
            "histories": self.histories,
            "extra_metadata": extra_metadata or {},
        }
        if self.mode == "independent":
            state["models"] = [m.state_dict() for m in self.models]
        else:
            assert self.shared_model is not None
            state["shared_model"] = self.shared_model.state_dict()
        torch.save(state, out)
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device | str = "cpu",
    ) -> tuple["MLPECOCEnsemble", dict[str, Any]]:
        """Load a saved MLPECOCEnsemble checkpoint and return (ensemble, extra_metadata)."""
        ckpt = torch.load(path, map_location=device, weights_only=False)
        ens = cls(
            input_dim=ckpt["input_dim"],
            code_matrix=ckpt["code_matrix"],
            hidden1=ckpt["hidden1"],
            hidden2=ckpt["hidden2"],
            dropout=ckpt.get("dropout", 0.0),
            mode=ckpt["mode"],
            device=device,
        )
        if ens.mode == "independent":
            for m, sd in zip(ens.models, ckpt["models"]):
                m.load_state_dict(sd)
        else:
            assert ens.shared_model is not None
            ens.shared_model.load_state_dict(ckpt["shared_model"])
        ens.histories = ckpt.get("histories", [])
        return ens, ckpt.get("extra_metadata", {})
