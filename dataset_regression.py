from pathlib import Path
import json
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class LettuceRegressionDataset(Dataset):
    """
    For downstream regression.
    Loads a *single* un-augmented RGB image + 5 regression targets.
    """

    def __init__(self, root_dir: str, groundtruth_json: str, image_size: int = 224):
        self.root_dir = Path(root_dir)
        self.rgb_dir = self.root_dir / "RGBImages"
        gt_path = self.root_dir / "GroundTruth" / groundtruth_json

        with open(gt_path, "r") as f:
            gt = json.load(f)

        measurements = gt["Measurements"]

        self.samples = []
        for image_id in sorted(measurements.keys()):
            info = measurements[image_id]
            self.samples.append({
                "id": image_id,
                "rgb_path": self.rgb_dir / info["RGB_Image"],
                "targets": torch.tensor([
                    float(info["FreshWeightShoot"]),
                    float(info["DryWeightShoot"]),
                    float(info["Height"]),
                    float(info["Diameter"]),
                    float(info["LeafArea"]),
                ], dtype=torch.float32),
            })

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s["rgb_path"]).convert("RGB")
        x = self.transform(img)
        y = s["targets"]  # 5-vector
        return x, y