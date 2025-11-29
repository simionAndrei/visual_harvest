from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset_regression import LettuceRegressionDataset
from regressor import FrozenEncoder, RegressionHead
from metrics import compute_metrics_1d, print_metrics_table, save_metrics_csv
from plots import TARGET_NAMES, save_scatter_plots


def make_dataloaders(
    root_dir: str = "data/",
    groundtruth_json: str = "GroundTruth_All_388_Images.json",
    batch_size: int = 32,
    val_ratio: float = 0.2,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, int, int]:
    dataset = LettuceRegressionDataset(root_dir, groundtruth_json)

    n_total = len(dataset)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    train_dataset, val_dataset = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, n_train, n_val


def compute_target_stats(train_loader, device):
    all_y = []
    for _, y in train_loader:
        all_y.append(y)
    y_all = torch.cat(all_y, dim=0).to(device)
    mean = y_all.mean(dim=0)
    std = y_all.std(dim=0) + 1e-8
    return mean, std

def evaluate_model(
    encoder: nn.Module,
    head: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    encoder.eval()
    head.eval()

    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)

            feats = encoder(x)
            preds_norm = head(feats)
            preds = preds_norm * target_std + target_mean

            all_true.append(y.cpu().numpy())
            all_pred.append(preds.cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)  # [N, 5]
    y_pred = np.concatenate(all_pred, axis=0)  # [N, 5]

    metrics: Dict[str, Dict[str, float]] = {}

    # per parameter metrics
    for i, name in enumerate(TARGET_NAMES):
        t = y_true[:, i]
        p = y_pred[:, i]
        metrics[name] = compute_metrics_1d(t, p)

    # aggregated metrics (mean of MAE, RMSE, R2 across all parameters)
    metrics["ALL"] = {
        "MAE": float(np.mean([metrics[p]["MAE"] for p in TARGET_NAMES])),
        "RMSE": float(np.mean([metrics[p]["RMSE"] for p in TARGET_NAMES])),
        "R2": float(np.mean([metrics[p]["R2"] for p in TARGET_NAMES])),
    }

    preds_dict = {"y_true": y_true, "y_pred": y_pred}
    return metrics, preds_dict


def train_regressor_for_model(
    display_name: str,
    model_type: str,
    checkpoint: Optional[str],
    root_dir: str = "data/",
    groundtruth_json: str = "GroundTruth_All_388_Images.json",
    batch_size: int = 32,
    epochs: int = 50,
    lr: float = 1e-3,
    device: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    train_loader, val_loader, n_train, n_val = make_dataloaders(
        root_dir=root_dir,
        groundtruth_json=groundtruth_json,
        batch_size=batch_size,
    )

    target_mean, target_std = compute_target_stats(train_loader, dev)
    encoder = FrozenEncoder(model_type, checkpoint).to(dev)
    head = RegressionHead(in_dim=512, out_dim=len(TARGET_NAMES)).to(dev)

    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    print(f"\n=== Training regressor for {display_name} (train {n_train}, val {n_val}) ===")

    for epoch in range(epochs):
        encoder.eval()
        head.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(dev)
            y = y.to(dev)

            with torch.no_grad():
                feats = encoder(x)

            y_norm = (y - target_mean) / target_std
            preds_norm = head(feats)
            loss = loss_fn(preds_norm, y_norm)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        epoch_loss = running_loss / n_train
        print(f"[{display_name}] Epoch {epoch + 1:03d}/{epochs} | train MSE: {epoch_loss:.4f}")

    # evaluation
    metrics, preds_dict = evaluate_model(encoder, head, val_loader, dev, target_mean, target_std)
    print_metrics_table(display_name, metrics)

    return metrics, preds_dict


def run_full_benchmark() -> None:
    """
    Trains and evaluates:
      - ImageNet pretrained encoder
      - SimCLR encoder
      - Barlow Twins encoder
    Saves:
      - regression_metrics.csv
      - scatter plots in results/
    """
    model_cfgs = [
        ("ImageNet", "imagenet", None),
        ("SimCLR", "simclr", "simclr_resnet18_lettuce.pth"),
        ("BarlowTwins", "barlow", "barlow_resnet18_lettuce.pth"),
    ]

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    all_preds: Dict[str, Dict[str, np.ndarray]] = {}

    for display_name, model_type, ckpt in model_cfgs:
        metrics, preds = train_regressor_for_model(
            display_name=display_name,
            model_type=model_type,
            checkpoint=ckpt,
            root_dir="data/",
            groundtruth_json="GroundTruth_All_388_Images.json",
            batch_size=32,
            epochs=50,
            lr=1e-3,
        )
        all_results[display_name] = metrics
        all_preds[display_name] = preds

    # save metrics and plots
    save_metrics_csv(all_results, out_path="results/regression_metrics.csv")
    save_scatter_plots(all_preds, out_dir="results")