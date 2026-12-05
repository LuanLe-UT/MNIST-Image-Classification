"""Torchvision ResNet18 with a ten-class MNIST classification head."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def create_model(pretrained=False):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model
