"""Evaluation and cross-validation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error


# Dataset (PyTorch)

class HousePriceDataset(Dataset):
    """PyTorch Dataset for House Prices data."""

    def __init__(self, X: np.ndarray, y: np.ndarray | None = None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = (
            torch.tensor(y, dtype=torch.float32).unsqueeze(1)
            if y is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


# Metrics

def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Logarithmic Error.

    Both inputs should be *raw* sale prices (not log-transformed).
    Negative predictions are clipped to 0 before taking the log.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_pred = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error (standard)."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# Evaluation helper

def evaluate_model(
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    label: str = "Model",
) -> dict[str, float]:
    """Print and return RMSE + RMSLE on raw (non-log) prices."""
    r = rmse(y_true_raw, y_pred_raw)
    rl = rmsle(y_true_raw, y_pred_raw)
    print(f"[{label}]  RMSE = {r:,.2f}   |   RMSLE = {rl:.5f}")
    return {"rmse": r, "rmsle": rl}


# XGBoost cross-validation

def cross_validate_xgb(
    model,
    X: np.ndarray | pd.DataFrame,
    y_log: np.ndarray | pd.Series,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Run k-fold CV for an sklearn-compatible model (e.g. XGBoost).

    Parameters
    ----------
    model   : sklearn-compatible estimator (must NOT have early_stopping_rounds)
    X       : feature matrix
    y_log   : log-transformed target
    n_splits: number of CV folds

    Returns
    -------
    dict with 'mean_rmse_log', 'std_rmse_log'
    (since we train on log target, RMSE on log target ≈ RMSLE on raw prices)
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    neg_mse_scores = cross_val_score(
        model, X, y_log, cv=kf, scoring="neg_mean_squared_error"
    )
    rmse_scores = np.sqrt(-neg_mse_scores)

    return {
        "mean_rmse_log": float(rmse_scores.mean()),
        "std_rmse_log": float(rmse_scores.std()),
    }


# PyTorch training loop

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader | None,
    *,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 20,
    verbose: int = 20,
    device: str = "cpu",
) -> dict:
    """Train a PyTorch model with early stopping.

    Parameters
    ----------
    model       : the neural network
    train_loader: DataLoader for training data
    valid_loader: DataLoader for validation data (required for early stopping)
    epochs      : maximum number of training epochs
    lr          : learning rate for Adam optimiser
    weight_decay: L2 regularisation strength
    patience    : early stopping patience (epochs without improvement)
    verbose     : print every N epochs (0 = silent)
    device      : 'cpu' or 'cuda'

    Returns
    -------
    dict with 'train_losses', 'valid_losses', 'best_epoch'
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )

    train_losses = []
    valid_losses = []
    best_valid_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        # --- Training phase ---
        model.train()
        running_loss = 0.0
        n_batches = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimiser.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimiser.step()
            running_loss += loss.item()
            n_batches += 1
        train_loss = running_loss / n_batches
        train_losses.append(train_loss)

        # --- Validation phase ---
        if valid_loader is not None:
            model.eval()
            val_running = 0.0
            val_batches = 0
            with torch.no_grad():
                for X_batch, y_batch in valid_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    preds = model(X_batch)
                    val_running += criterion(preds, y_batch).item()
                    val_batches += 1
            valid_loss = val_running / val_batches
            valid_losses.append(valid_loss)

            scheduler.step(valid_loss)

            # Early stopping
            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if verbose > 0 and epoch % verbose == 0:
                print(
                    f"Epoch {epoch:4d} | "
                    f"Train RMSE: {np.sqrt(train_loss):.5f} | "
                    f"Valid RMSE: {np.sqrt(valid_loss):.5f}"
                )

            if epochs_no_improve >= patience:
                if verbose > 0:
                    print(f"\nEarly stopping at epoch {epoch}. "
                          f"Best epoch: {best_epoch} "
                          f"(Valid RMSE: {np.sqrt(best_valid_loss):.5f})")
                break
        else:
            if verbose > 0 and epoch % verbose == 0:
                print(f"Epoch {epoch:4d} | Train RMSE: {np.sqrt(train_loss):.5f}")

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "train_losses": train_losses,
        "valid_losses": valid_losses,
        "best_epoch": best_epoch,
    }


# PyTorch prediction

def predict(
    model: nn.Module,
    data_loader: DataLoader,
    device: str = "cpu",
) -> np.ndarray:
    """Generate predictions from a trained PyTorch model."""
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in data_loader:
            X_batch = batch[0] if isinstance(batch, (list, tuple)) else batch
            X_batch = X_batch.to(device)
            preds = model(X_batch)
            predictions.append(preds.cpu().numpy())
    return np.concatenate(predictions).flatten()


# PyTorch cross-validation

def cross_validate_model(
    model_fn,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    patience: int = 20,
    device: str = "cpu",
) -> dict[str, float]:
    """Run k-fold CV with PyTorch models.

    Parameters
    ----------
    model_fn : callable that returns a fresh nn.Module (must be a factory
               function so each fold gets a newly initialised model)
    X        : feature matrix (numpy array, already scaled)
    y        : log-transformed target
    n_splits : number of CV folds
    seed     : random state for reproducibility

    Returns
    -------
    dict with 'mean_rmse_log', 'std_rmse_log'
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rmse_scores = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        train_ds = HousePriceDataset(X_tr, y_tr)
        val_ds = HousePriceDataset(X_val, y_val)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = model_fn()
        result = train_model(
            model, train_loader, val_loader,
            epochs=epochs, lr=lr, weight_decay=weight_decay,
            patience=patience, verbose=0, device=device,
        )

        # Predict on validation fold
        preds = predict(model, val_loader, device=device)
        fold_rmse = float(np.sqrt(np.mean((preds - y_val) ** 2)))
        rmse_scores.append(fold_rmse)
        print(f"  Fold {fold}: RMSE (log) = {fold_rmse:.5f}")

    return {
        "mean_rmse_log": float(np.mean(rmse_scores)),
        "std_rmse_log": float(np.std(rmse_scores)),
    }
