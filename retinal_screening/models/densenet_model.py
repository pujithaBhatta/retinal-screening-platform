"""models/densenet_model.py -- DenseNet121 feature extractor (hybrid branch) and standalone baseline."""
import torch
import torch.nn as nn
import torchvision.models as models


class DenseNet121FeatureExtractor(nn.Module):
    """DenseNet121 `features` -> ReLU -> Global Average Pooling -> (B, 1024). ImageNet FC removed."""
    FEATURE_DIM = 1024

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = models.densenet121(weights=weights).features
        self.relu = nn.ReLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        return torch.flatten(self.gap(self.relu(self.features(x))), 1)

    def freeze(self):
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        kids = list(self.features.named_children())
        starts = [i for i, (name, _) in enumerate(kids) if name.startswith("denseblock")]
        n = min(max(n, 1), len(starts))
        cutoff = starts[-n]
        for i, (_, layer) in enumerate(kids):
            for p in layer.parameters():
                p.requires_grad = i >= cutoff


class DenseNet121Baseline(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.4, pretrained: bool = True):
        super().__init__()
        self.backbone = DenseNet121FeatureExtractor(pretrained)
        self.classifier = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.backbone(x))
