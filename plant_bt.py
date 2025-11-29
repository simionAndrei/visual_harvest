import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torch.utils.data import DataLoader


class ResNet18Encoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        backbone = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        backbone.fc = nn.Identity()   # 512-d features
        self.backbone = backbone
        self.out_dim = 512

    def forward(self, x):
        return self.backbone(x)


class BarlowProjector(nn.Module):
    """
    3-layer MLP, similar to the paper but smaller:
      512 -> 1024 -> 1024 -> proj_dim
    with BN and ReLU in between.
    """
    def __init__(self, in_dim: int, proj_dim: int = 128, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class BarlowTwinsModel(nn.Module):
    def __init__(self, proj_dim: int = 128, pretrained_backbone: bool = True):
        super().__init__()
        self.encoder = ResNet18Encoder(pretrained=pretrained_backbone)
        self.projector = BarlowProjector(self.encoder.out_dim, proj_dim=proj_dim)

    def forward(self, x):
        y = self.encoder(x)
        z = self.projector(y)
        return z


class BarlowTwinsLoss(nn.Module):

    def __init__(self, lambda_offdiag: float = 5e-3):
        super().__init__()
        self.lambda_offdiag = lambda_offdiag

    @staticmethod
    def off_diagonal(x: torch.Tensor) -> torch.Tensor:
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        z1, z2: [B, D] projections of two augmented batches
        """
        B, D = z1.shape

        z1_norm = (z1 - z1.mean(dim=0)) / (z1.std(dim=0) + 1e-9)
        z2_norm = (z2 - z2.mean(dim=0)) / (z2.std(dim=0) + 1e-9)

        # Cross-correlation matrix: [D, D]
        c = (z1_norm.T @ z2_norm) / B

        # On-diagonal: (c_ii - 1)^2
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()

        # Off-diagonal: c_ij^2
        off_diag = self.off_diagonal(c).pow_(2).sum()

        loss = on_diag + self.lambda_offdiag * off_diag
        return loss


@dataclass
class BarlowConfig:
    root_dir: str
    groundtruth_json: str = "GroundTruth_All_388_Images.json"
    batch_size: int = 64
    num_workers: int = 4
    image_size: int = 224
    epochs: int = 100
    lr: float = 1e-3
    proj_dim: int = 128
    lambda_offdiag: float = 5e-3
    pretrained_backbone: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    log_interval: int = 10
    out_path: str = "barlow_resnet18_lettuce.pth"


def train_barlow_twins(cfg: BarlowConfig):
    from dataset import build_lettuce_ssl_dataloader

    device = torch.device(cfg.device)

    dataloader: DataLoader = build_lettuce_ssl_dataloader(
        root_dir=cfg.root_dir,
        groundtruth_json=cfg.groundtruth_json,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        image_size=cfg.image_size,
        return_depth=False,
    )

    model = BarlowTwinsModel(
        proj_dim=cfg.proj_dim,
        pretrained_backbone=cfg.pretrained_backbone,
    ).to(device)

    criterion = BarlowTwinsLoss(lambda_offdiag=cfg.lambda_offdiag)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    model.train()
    global_step = 0

    for epoch in range(cfg.epochs):
        running_loss = 0.0

        for step, (x1, x2, meta) in enumerate(dataloader):
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            optimizer.zero_grad()

            z1 = model(x1)
            z2 = model(x2)

            loss = criterion(z1, z2)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            global_step += 1

            if (step + 1) % cfg.log_interval == 0:
                avg_loss = running_loss / cfg.log_interval
                print(
                    f"[Barlow] Epoch [{epoch+1}/{cfg.epochs}] "
                    f"Step [{step+1}/{len(dataloader)}] "
                    f"Loss: {avg_loss:.4f}"
                )
                running_loss = 0.0

        torch.save(
            {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg.__dict__,
            },
            cfg.out_path,
        )
        print(f"Saved Barlow Twins checkpoint to {cfg.out_path}")

    print("Barlow Twins training done.")
    return model


if __name__ == "__main__":
    cfg = BarlowConfig(
        root_dir="data/", 
        epochs=50,
        batch_size=32,
        lr=3e-4,
    )
    train_barlow_twins(cfg)