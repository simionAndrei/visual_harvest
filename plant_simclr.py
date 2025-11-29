import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet18


class ResNet18Encoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        backbone = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        backbone.fc = nn.Identity() # 512-d features
        self.backbone = backbone
        self.out_dim = 512

    def forward(self, x):
        return self.backbone(x)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int = 128, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)


class SimCLRModel(nn.Module):
    def __init__(self, proj_dim: int = 128, pretrained_backbone: bool = True):
        super().__init__()
        self.encoder = ResNet18Encoder(pretrained=pretrained_backbone)
        self.projector = ProjectionHead(self.encoder.out_dim, proj_dim=proj_dim)

    def forward(self, x):
        h = self.encoder(x)             # [B, 512]
        z = self.projector(h)           # [B, proj_dim]
        z = F.normalize(z, dim=1)       # normalize for cosine similarity
        return z


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, zis, zjs):
        """
        zis, zjs: projections of two augmented batches
            shape [B, D] each
        """
        batch_size = zis.shape[0]
        z = torch.cat([zis, zjs], dim=0)          # [2B, D]
        z = F.normalize(z, dim=1)

        # Cosine similarity matrix
        sim = torch.matmul(z, z.T) / self.temperature  # [2B, 2B]

        # Mask out self similarity
        diag_mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(diag_mask, -9e15)

        # For each sample i in 0..2B-1, its positive is:
        # i + B if i < B else i - B
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(0, batch_size, device=z.device),
        ], dim=0)

        loss = F.cross_entropy(sim, labels)
        return loss

@dataclass
class SimCLRConfig:
    root_dir: str
    groundtruth_json: str = "GroundTruth_All_388_Images.json"
    batch_size: int = 64
    num_workers: int = 4
    image_size: int = 224
    epochs: int = 100
    lr: float = 1e-3
    temperature: float = 0.5
    proj_dim: int = 128
    pretrained_backbone: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    log_interval: int = 10
    out_path: str = "simclr_resnet18_lettuce.pth"


def train_simclr(cfg: SimCLRConfig):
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

    model = SimCLRModel(
        proj_dim=cfg.proj_dim,
        pretrained_backbone=cfg.pretrained_backbone,
    ).to(device)

    criterion = NTXentLoss(temperature=cfg.temperature)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    global_step = 0
    model.train()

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
                    f"Epoch [{epoch+1}/{cfg.epochs}] "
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
        print(f"Saved checkpoint to {cfg.out_path}")

    print("Training done.")
    return model


if __name__ == "__main__":
    cfg = SimCLRConfig(
        root_dir="data/", 
        epochs=50,
        batch_size=32,
        lr=3e-4,
    )
    train_simclr(cfg)