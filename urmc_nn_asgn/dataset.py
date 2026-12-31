# urmc_nn_asgn/dataset.py

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class VisitDataset(Dataset):
    """Tabular dataset supporting categorical features.
    
    Converts y to log y to improve fitting.
    
    """

    def __init__(
        self,
        X_path: str | Path,
        y_path: str | Path | None = None,
        cat_col_indices: dict[str, int] | None = None,
        active_cat_cols: list[str] | None = None,
        log_target: bool = True,
    ):
        self.log_target = log_target
        X = np.load(X_path)
        
        # If applicable, get y value and optionally log1p(y) transform
        if y_path is not None:
            y = np.load(y_path)
            if self.log_target:
                if np.any(y < 0):
                    raise ValueError("Target y contains negative values; cannot apply log1p.")
                y = np.log1p(y)
            self.y: torch.Tensor | None = torch.tensor(y, dtype=torch.float32)
        else:
            self.y = None

        cat_col_indices = cat_col_indices or {}

        # Use all columns if active_cat_cols not set
        if active_cat_cols is None:
            active_cat_cols = list(cat_col_indices.keys())

        unknown = set(active_cat_cols) - set(cat_col_indices.keys())
        if unknown:
            raise ValueError(f"Active categorical columns {unknown}"
                             "not found in cat_col_indices "
                             f"{list(cat_col_indices.keys())}.")

        # Exclude ALL categorical columns (active or inactive) from continuous features
        all_cat_positions = set(cat_col_indices.values())
        cont_positions = [i for i in range(X.shape[1]) if i not in all_cat_positions]
        self.x_cont = torch.tensor(X[:, cont_positions], dtype=torch.float32)

        # Slice only the requested active categorical columns in exact order
        if len(active_cat_cols) > 0:
            selected_positions = [cat_col_indices[col] for col in active_cat_cols]
            self.x_cat = torch.tensor(X[:, selected_positions], dtype=torch.long)
        else:
            self.x_cat = torch.empty((len(X), 0), dtype=torch.long)


    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_cat[idx], self.x_cont[idx], self.y[idx]