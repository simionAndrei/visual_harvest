from typing import Dict

import numpy as np
import matplotlib.pyplot as plt
import os


TARGET_NAMES = [
    "FreshWeightShoot",
    "DryWeightShoot",
    "Height",
    "Diameter",
    "LeafArea",
]


def save_scatter_plots(
    all_preds: Dict[str, Dict[str, np.ndarray]],
    out_dir: str = "results",
) -> None:
    """
    all_preds[model]["y_true"] = [N, 5]
    all_preds[model]["y_pred"] = [N, 5]
    """
    os.makedirs(out_dir, exist_ok=True)

    for model, d in all_preds.items():
        y_true = d["y_true"]
        y_pred = d["y_pred"]

        for i, name in enumerate(TARGET_NAMES):
            t = y_true[:, i]
            p = y_pred[:, i]

            plt.figure()
            plt.scatter(t, p, alpha=0.6)
            min_v = min(float(t.min()), float(p.min()))
            max_v = max(float(t.max()), float(p.max()))
            plt.plot([min_v, max_v], [min_v, max_v])
            plt.xlabel(f"True {name}")
            plt.ylabel(f"Predicted {name}")
            plt.title(f"{model} - {name}")
            plt.tight_layout()

            fname = f"{model}_{name}_scatter.png".replace(" ", "_")
            path = os.path.join(out_dir, fname)
            plt.savefig(path)
            plt.close()

    print(f"Saved scatter plots to {out_dir}")