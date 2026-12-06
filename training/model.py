import torch
from torch import nn
from torchvision import models

from training.config import IMAGENET_MEAN, IMAGENET_STD

SUPPORTED_ARCHITECTURES = (
    "mobilenet_v2",
    "mobilenet_v3_small",
    "resnet18",
    "efficientnet_b0",
)

WEIGHTS = {
    "mobilenet_v2": models.MobileNet_V2_Weights.IMAGENET1K_V1,
    "mobilenet_v3_small": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
}


class ImageNetNormalize(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def _replace_head(backbone: nn.Module, architecture: str, num_classes: int) -> None:
    if architecture in ("mobilenet_v2", "efficientnet_b0"):
        in_features = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Linear(in_features, num_classes)
    elif architecture == "mobilenet_v3_small":
        in_features = backbone.classifier[3].in_features
        backbone.classifier[3] = nn.Linear(in_features, num_classes)
    elif architecture == "resnet18":
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")


def create_model(
    architecture: str = "mobilenet_v2",
    num_classes: int = 37,
    pretrained: bool = True,
) -> nn.Sequential:
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture: {architecture}")

    weights = WEIGHTS[architecture] if pretrained else None
    backbone = models.get_model(architecture, weights=weights)

    for param in backbone.parameters():
        param.requires_grad = False
    _replace_head(backbone, architecture, num_classes)

    return nn.Sequential(ImageNetNormalize(), backbone)


def freeze_batch_norm(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(
            param.requires_grad for param in module.parameters()
        ):
            module.eval()


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)
