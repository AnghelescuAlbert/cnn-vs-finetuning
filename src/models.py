"""The three model families compared in this project."""
import torch.nn as nn
import torchvision.models as tvm


class MLP(nn.Module):
    """Flatten -> 3 x [Linear -> BatchNorm -> ReLU -> Dropout] -> Linear."""

    def __init__(self, input_dim, num_classes, dropout_p=0.4):
        super().__init__()
        layers, dims = [nn.Flatten()], [input_dim, 512, 256, 128]
        for d_in, d_out in zip(dims, dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.BatchNorm1d(d_out), nn.ReLU(inplace=True), nn.Dropout(dropout_p)]
        layers.append(nn.Linear(dims[-1], num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """4 conv blocks (32-64-128-256 filters) -> global average pooling -> one Linear.

    The first kernel is configurable: 5x5 for skin lesions (larger structures),
    3x3 for faces (fine local features). BatchNorm is optional for the ablation.
    """

    def __init__(self, num_classes, first_kernel=3, dropout_p=0.4, use_bn=True):
        super().__init__()

        def block(c_in, c_out, k):
            layers = [nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=not use_bn)]
            if use_bn:
                layers.append(nn.BatchNorm2d(c_out))
            return layers + [nn.ReLU(inplace=True)]

        self.features = nn.Sequential(
            *block(3, 32, first_kernel), nn.MaxPool2d(2),
            *block(32, 64, 3), nn.MaxPool2d(2),
            *block(64, 128, 3), nn.MaxPool2d(2),
            *block(128, 256, 3),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout_p), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def make_resnet18(num_classes, freeze_backbone=True, pretrained=True):
    """ImageNet ResNet-18 with a new classification head; optionally freeze the backbone."""
    model = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    for p in model.parameters():
        p.requires_grad = not freeze_backbone
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new head is always trainable
    return model
