"""
models/hybrid_model.py -- VGG16 + DenseNet121 feature-level fusion.

  image -> VGG16 -> GAP -> (B,512) --+
                                     +-> concat (B,1536) -> Dense+ReLU+Dropout -> Dense(5) -> sigmoid
  image -> DenseNet121 -> GAP -> (B,1024)

WHY SIGMOID, NOT SOFTMAX: ODIR-5K is multi-label -- a patient can have DR and Cataract at once.
Softmax forces probabilities to sum to 1 (mutually exclusive classes). Sigmoid scores each of
the 5 diseases as an independent binary decision, so any combination can be positive. We train
on raw logits with BCEWithLogitsLoss (sigmoid fused with BCE for numerical stability) and apply
sigmoid explicitly only at inference time.
"""
import torch
import torch.nn as nn

from models.vgg16_model import VGG16FeatureExtractor
from models.densenet_model import DenseNet121FeatureExtractor


class HybridFusionModel(nn.Module):
    def __init__(self, num_classes: int, fusion_hidden_dim: int = 512, dropout: float = 0.4,
                 pretrained: bool = True):
        super().__init__()
        self.vgg_branch = VGG16FeatureExtractor(pretrained)
        self.densenet_branch = DenseNet121FeatureExtractor(pretrained)
        fused = VGG16FeatureExtractor.FEATURE_DIM + DenseNet121FeatureExtractor.FEATURE_DIM  # 1536
        self.classifier = nn.Sequential(nn.Linear(fused, fusion_hidden_dim), nn.ReLU(inplace=True),
                                        nn.Dropout(dropout), nn.Linear(fusion_hidden_dim, num_classes))

    def forward(self, x, return_features: bool = False):
        f_vgg = self.vgg_branch(x)          # (B, 512)  -- pooled BEFORE fusion, so shapes are compatible
        f_dense = self.densenet_branch(x)   # (B, 1024)
        f_fused = torch.cat([f_vgg, f_dense], dim=1)   # F_fused = [F_VGG16 || F_DenseNet121]
        logits = self.classifier(f_fused)
        return (logits, {"vgg": f_vgg, "densenet": f_dense, "fused": f_fused}) if return_features else logits

    def freeze_backbones(self):
        self.vgg_branch.freeze()
        self.densenet_branch.freeze()

    def unfreeze_for_finetuning(self, n_blocks: int):
        self.vgg_branch.unfreeze_last_n_blocks(n_blocks)
        self.densenet_branch.unfreeze_last_n_blocks(n_blocks)

    def predict_proba(self, x):
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

    def count_parameters(self):
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}
