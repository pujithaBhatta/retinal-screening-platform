"""models/vgg16_model.py -- VGG16 feature extractor (hybrid branch) and standalone baseline."""
import torch
import torch.nn as nn
import torchvision.models as models


class VGG16FeatureExtractor(nn.Module):
    """VGG16 conv blocks -> Global Average Pooling -> (B, 512). ImageNet FC head removed."""
    FEATURE_DIM = 512

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = models.vgg16(weights=weights).features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        return torch.flatten(self.gap(self.features(x)), 1)

    def freeze(self):
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        """Each MaxPool2d ends a conv block; unfreeze everything after the n-th-from-last pool."""
        pools = [i for i, m in enumerate(self.features) if isinstance(m, nn.MaxPool2d)]
        n = min(max(n, 1), len(pools))
        cutoff = pools[-n - 1] if n < len(pools) else -1   # first layer of the n-th last block
        for i, layer in enumerate(self.features):
            for p in layer.parameters():
                p.requires_grad = i > cutoff


class VGG16Baseline(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.4, pretrained: bool = True):
        super().__init__()
        self.backbone = VGG16FeatureExtractor(pretrained)
        self.classifier = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.backbone(x))   # raw logits
