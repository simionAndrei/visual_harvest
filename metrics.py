from typing import Dict

import numpy as np
import pandas as pd


def compute_metrics_1d(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"MAE": mae, "RMSE": rmse, "R2": float(r2)}


def metrics_to_dataframe(
    model_name: str,
    metrics: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """
    metrics[param_name][metric_name] = value
    """
    rows = []
    for param, vals in metrics.items():
        rows.append(
            {
                "Model": model_name,
                "Parameter": param,
                "MAE": vals["MAE"],
                "RMSE": vals["RMSE"],
                "R2": vals["R2"],
            }
        )
    return pd.DataFrame(rows)


def print_metrics_table(model_name: str, metrics: Dict[str, Dict[str, float]]) -> None:
    df = metrics_to_dataframe(model_name, metrics)
    print(f"\n--- Validation metrics for {model_name} ---")
    print(df.to_string(index=False))


def save_metrics_csv(
    all_results: Dict[str, Dict[str, Dict[str, float]]],
    out_path: str,
) -> None:
    """
    all_results[model_name][param_name][metric_name] = value
    """
    import os

    rows = []
    for model, met in all_results.items():
        for param, vals in met.items():
            rows.append(
                {
                    "Model": model,
                    "Parameter": param,
                    "MAE": vals["MAE"],
                    "RMSE": vals["RMSE"],
                    "R2": vals["R2"],
                }
            )

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved metrics CSV to {out_path}")