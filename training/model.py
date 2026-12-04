from training.config import IMAGENET_MEAN, IMAGENET_STD
import torch
from torch import nn
import timm


SUPPORTED_ARCHITECTURES = (
    "mobilenet_v2",
    "mobilenet_v3_small",
    "resnet18",
    "efficientnet_b0"
)


class ImageNetNormalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return(x - self.mean) / self.std

def create_model(architecture, num_classes, pretrained) -> nn.Module:
    backbone = timm.create_model(model_name = architecture, num_classes = num_classes, pretrained = True)

    for param in backbone.parameters():
        param.requires_grad = False


    if architecture == "mobilenet_v2" or architecture == "efficientnet_b0":
        for param in backbone.classifier[1].parameters():
            param.requires_grad = True

    elif architecture == "mobilenet_v3_small":
        for param in backbone.classifier[3].parameters():
            param.requires_grad = True

    elif architecture == "resnet18":
        for param in backbone.fc.parameters():
            param.requires_grad = True

    model = nn.Sequential(ImageNetNormalize(), backbone)

    return model
