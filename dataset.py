import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class SimCLRAugment:

    def __init__(self, image_size: int = 224):
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)],
                p=0.8
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            ),
        ])

    def __call__(self, x: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        v1 = self.transform(x)
        v2 = self.transform(x)
        return v1, v2


class LettuceSSLDataset(Dataset):
    """
    Self-supervised dataset for the lettuce greenhouse data.

    Folder layout:
        root/
          RGBImages/
            RGB_27.png, ...
          DepthImages/
            Depth_27.png, ...
          GroundTruth/
            GroundTruth_All_388_Images.json

    Returns:
        (view1, view2, meta_dict)

        meta_dict contains:
            - "id": e.g. "Image27"
            - "rgb_path", "depth_path"
            - "variety"
            - growth parameters (Fresh weight, Dry weight, Height, Diameter, Leaf area)
            - optionally a depth tensor if `return_depth=True`
    """
    def __init__(
        self,
        root_dir: str,
        groundtruth_json: str,
        transform: Optional[SimCLRAugment] = None,
        image_size: int = 224,
        return_depth: bool = False,
    ):
        self.root_dir = Path(root_dir)
        self.rgb_dir = self.root_dir / "RGBImages"
        self.depth_dir = self.root_dir / "DepthImages"

        gt_path = Path(groundtruth_json)
        if not gt_path.is_absolute():
            gt_path = self.root_dir / "GroundTruth" / groundtruth_json

        with open(gt_path, "r") as f:
            gt = json.load(f)

        measurements: Dict[str, Dict] = gt["Measurements"]

        self.samples: List[Dict] = []
        for image_id in sorted(measurements.keys()):
            info = measurements[image_id]

            rgb_name = info["RGB_Image"]
            depth_name = info["Depth_Information"]

            sample = {
                "id": image_id,
                "rgb_path": self.rgb_dir / rgb_name,
                "depth_path": self.depth_dir / depth_name,
                "variety": info["Variety"],
                "FreshWeightShoot": info["FreshWeightShoot"],
                "DryWeightShoot": info["DryWeightShoot"],
                "Height": info["Height"],
                "Diameter": info["Diameter"],
                "LeafArea": info["LeafArea"],
            }
            self.samples.append(sample)

        if len(self.samples) == 0:
            raise RuntimeError("No samples found in GroundTruth JSON.")

        self.return_depth = return_depth

        self.rgb_transform = transform if transform is not None else SimCLRAugment(
            image_size=image_size
        )
        
        self.depth_transform = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb(self, path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _load_depth(self, path: Path) -> torch.Tensor:
        depth_img = Image.open(path)
        depth_tensor = self.depth_transform(depth_img)  # shape [1, H, W]
        return depth_tensor

    def __getitem__(self, idx: int):
        s = self.samples[idx]

        rgb_img = self._load_rgb(s["rgb_path"])
        v1, v2 = self.rgb_transform(rgb_img)

        meta = {
            "id": s["id"],
            "rgb_path": str(s["rgb_path"]),
            "depth_path": str(s["depth_path"]),
            "variety": s["variety"],
            "FreshWeightShoot": float(s["FreshWeightShoot"]),
            "DryWeightShoot": float(s["DryWeightShoot"]),
            "Height": float(s["Height"]),
            "Diameter": float(s["Diameter"]),
            "LeafArea": float(s["LeafArea"]),
        }

        if self.return_depth:
            depth = self._load_depth(s["depth_path"])
            meta["depth"] = depth  # [1, H, W] tensor

        return v1, v2, meta


def build_lettuce_ssl_dataloader(
    root_dir: str,
    groundtruth_json: str = "GroundTruth_All_388_Images.json",
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle: bool = True,
    image_size: int = 224,
    return_depth: bool = False,
) -> DataLoader:
    dataset = LettuceSSLDataset(
        root_dir=root_dir,
        groundtruth_json=groundtruth_json,
        image_size=image_size,
        return_depth=return_depth,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    return loader