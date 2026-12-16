# urmc_nn_asgn/model_train.py

from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from urmc_nn_asgn.model import VisitCostNN
from urmc_nn_asgn.checkpoints import save_checkpoint


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_epoch(
    model: VisitCostNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Runs one epoch of training (if optimizer is provided) or evaluation."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(is_train):
        for x_cat, x_cont, y in loader:
            x_cat = x_cat.to(device)
            x_cont = x_cont.to(device)
            y = y.to(device)

            if is_train:
                optimizer.zero_grad()

            preds = model(x_cat, x_cont)
            loss = criterion(preds, y)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def train_model(
    model: VisitCostNN,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    checkpoint_path: str | Path,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    device: torch.device | None = None,
) -> tuple[VisitCostNN, pd.DataFrame]:
    """Trains VisitCostNN, saves the best eval checkpoint, and returns (model, history_df)."""
    device = device or get_device()
    model = model.to(device)

    # Initialize final linear bias to mean training target (helps log-cost converge faster)
    target_mean = train_loader.dataset.y.mean().item()
    nn.init.constant_(model.mlp[-1].bias, target_mean)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_eval_loss = float("inf")
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    print(f"Training on {device} | Active categoricals: {model.cat_cols or 'none'}")

    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        eval_loss = _run_epoch(model, eval_loader, criterion, device, optimizer=None)
        scheduler.step(eval_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "eval_loss": eval_loss,
            "lr": current_lr,
        })

        improved = eval_loss < best_eval_loss
        if improved:
            best_eval_loss = eval_loss
            epochs_without_improvement = 0
            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics={"train_loss": train_loss, "eval_loss": eval_loss},
            )
        else:
            epochs_without_improvement += 1

        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train MSE: {train_loss:.4f} | "
            f"Eval MSE: {eval_loss:.4f} | "
            f"LR: {current_lr:.1e}{marker}"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch} (best Eval MSE: {best_eval_loss:.4f}).")
            break

    return model, pd.DataFrame(history)