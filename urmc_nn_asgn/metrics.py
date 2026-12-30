# urmc_nn_asgn/metrics.py

import numpy as np
import torch

import pandas as pd

def _to_1d_numpy(arr: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float64).reshape(-1)



class RegressionMetrics:
    """Accumulates predictions/actuals per validation loop and computes log + dollar metrics."""

    def __init__(self, log_target: bool = True):
        self.log_target = log_target
        self.metrics_frame = pd.DataFrame()
        self.reset()

    def reset(self) -> None:
        self.metrics_frame = pd.DataFrame()

    def update(self, y_actual: torch.Tensor | np.ndarray,
               y_pred: torch.Tensor | np.ndarray,
               loss = None,
               train_loss = None,
               row_idx = None) -> None:
        
        actual = _to_1d_numpy(y_actual)
        pred = _to_1d_numpy(y_pred)

        if actual.shape != pred.shape:
            raise ValueError(f"Shape mismatch: y_actual {actual.shape} vs y_pred {pred.shape}")
        
        pair_stats = RegressionMetrics._metrics_log_nonlog(actual, pred, self.log_target)
        new_frame = pair_stats.to_frame().T
        if row_idx is not None:
            new_frame.index = [row_idx]
        
        if loss is not None:
            new_frame['loss'] = loss
        if train_loss is not None:
            new_frame['train_loss'] = train_loss

        self.metrics_frame = pd.concat([self.metrics_frame, new_frame],
                                       axis=0)
        
    def get_metrics(self):
        return self.metrics_frame
    
    @staticmethod
    def _get_str_format(stats_name) -> str:
        if stats_name.startswith('r2_') or stats_name.endswith('_log'):
            return '.4f'
        elif stats_name == 'mse_doll':
            return '.4f'
        else:
            return ',.0f'
        
    def display_str(self, iloc_idx = -1, stats_list = None,
                   join_str = ', ') -> str:
        
        if stats_list is None:
            if self.log_target:
                stats_list = ['mse_log', 'r2_log', 'medae_doll']
            else:
                stats_list = ['mse_doll', 'r2_doll', 'medae_doll']
        stats_fmt = [RegressionMetrics._get_str_format(s) for s in stats_list]
            
        this_stats_list = self.metrics_frame.iloc[iloc_idx][stats_list] \
            .to_list()
        
        
        this_stats_str = [f"{stats_list[i]}: {this_stats_list[i]:{stats_fmt[i]}}"
                          for i in range(0, len(stats_list))]
        
        return join_str.join(this_stats_str)

                           
    @staticmethod
    def _metrics_base(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
        """Get some metrics to compare predicted vs actual arrays"""
        errors = pred - actual
        abs_errors = np.abs(errors)
        sq_errors = errors ** 2

        mse = float(np.mean(sq_errors))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(abs_errors))
        medae = float(np.median(abs_errors))

        ss_res = float(np.sum(sq_errors))
        ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
        r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else 0.0

        return {
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "mae": mae,
            "medae": medae,
        }

    @staticmethod
    def _metrics_log_nonlog(actual: np.ndarray, pred: np.ndarray,
                           log_target: bool = True) -> dict[str, float]:
        """Get metrics for raw and log dollars (if log_target is True) """
        """if log_target is False, just get metrics for actuals"""

        if actual.size == 0:
            raise ValueError("Cannot compute metrics on empty arrays.")
        if actual.size != pred.size:
            raise ValueError("Metrics array size mismatch")

        if log_target:
            log_stats = RegressionMetrics._metrics_base(actual, pred)
            log_dict = {f"{k}_log":v for k, v in log_stats.items()}

            actual_dollars = np.expm1(actual)
            pred_dollars = np.clip(np.expm1(pred), a_min=0.0, a_max=None)
        else:
            log_dict = {}
            actual_dollars = actual
            pred_dollars = np.clip(pred, a_min=0.0, a_max=None)

        dollar_stats = RegressionMetrics._metrics_base(actual_dollars, pred_dollars)
        dollar_dict = {f"{k}_doll":v for k, v in dollar_stats.items()}
        
        this_stats_ser = pd.concat([pd.Series(log_dict),
                                    pd.Series(dollar_dict)])

        return this_stats_ser
    
    



def evaluate_dataset(model, loader, criterion, device, log_target: bool,
                     rm: RegressionMetrics | None = None, row_idx: int =None,
                     train_loss: float = None):
    model.eval()
    loss_sum = 0.0
    preds, targets = [], []

    with torch.no_grad():
        for x_cat, x_cont, y_log in loader:
            x_cat, x_cont, y_log = x_cat.to(device), x_cont.to(device), y_log.to(device)
            preds_log = model(x_cat, x_cont)

            loss_sum += criterion(preds_log, y_log).item() * len(y_log)
            preds.append(preds_log)
            targets.append(y_log)

    n_samples = len(loader.dataset)
    mean_loss = loss_sum / n_samples

    if rm is None:
        rm = RegressionMetrics(log_target=log_target)

    rm.update(y_actual=torch.cat(targets),
              y_pred=torch.cat(preds),
              loss=mean_loss,
              train_loss = train_loss,
              row_idx=row_idx)
    
    return mean_loss, rm