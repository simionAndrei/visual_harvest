import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from dataset_regression import LettuceRegressionDataset


class RegressionHead(nn.Module):
    def __init__(self, in_dim=512, out_dim=5):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc(x)


class FrozenEncoder(nn.Module):
    """
    Loads a frozen ResNet18 encoder from:
      - SimCLR checkpoint
      - Barlow Twins checkpoint
      - ImageNet pretrained ResNet18
    Removes the classifier head.
    """
    def __init__(self, model_type: str, checkpoint_path: str = None):
        super().__init__()

        if model_type == "imagenet":
            print("Loading ImageNet pretrained ResNet18")
            m = resnet18(weights="IMAGENET1K_V1")
            m.fc = nn.Identity()
            self.encoder = m

        elif model_type in ("simclr", "barlow"):
            print(f"Loading frozen encoder from {model_type} checkpoint:", checkpoint_path)
            m = resnet18(weights=None)
            m.fc = nn.Identity()

            ckpt = torch.load(checkpoint_path, map_location="cpu")
            state = ckpt["state_dict"]

            # Only load encoder weights (keys start with encoder.)
            encoder_state = {k.replace("encoder.backbone.", ""): v
                             for k, v in state.items()
                             if "encoder.backbone." in k}
            m.load_state_dict(encoder_state, strict=False)
            self.encoder = m

        else:
            raise ValueError("model_type must be one of: imagenet, simclr, barlow")

        # Freeze
        for p in self.encoder.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.encoder(x)  # [B, 512]