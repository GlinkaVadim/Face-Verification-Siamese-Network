"""
Siamese Network for Face Verification.

Architecture overview
─────────────────────
                  ┌──────────────┐
  img1 ──────────►│              │──► emb1 ──┐
                  │ EmbeddingNet │           │
  img2 ──────────►│  (shared)    │──► emb2 ──┤
                  └──────────────┘           │
                                             ▼
                              [emb1 | emb2 | |emb1-emb2| | emb1⊙emb2]
                                             │
                                       ClassifierHead
                                             │
                                      p(same person)

Key improvements vs. baseline
──────────────────────────────
1. End-to-end fine-tuning  – backbone weights updated, not frozen
2. EfficientNetB0 backbone – smaller & more accurate than VGG16/ResNet50
3. Rich similarity vector  – 4× embedding dim (concat + diff + product)
4. L2-normalised embeddings – cosine-compatible, stable training
5. Learnable projection head with BN + Dropout for regularisation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ─────────────────────────────── embedding net ────────────────────────────────

class EmbeddingNet(nn.Module):
    """
    Pretrained CNN backbone + projection head → L2-normalised embedding.

    Parameters
    ----------
    backbone      : timm model name (e.g. 'efficientnet_b0')
    embedding_dim : output embedding dimensionality
    pretrained    : use ImageNet weights
    freeze_epochs : freeze backbone for the first N epochs (0 = never freeze)
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        embedding_dim: int = 256,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0
        )
        in_features = self.backbone.num_features

        self.projection = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self._init_projection()

    def _init_projection(self):
        for m in self.projection.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features  = self.backbone(x)
        embedding = self.projection(features)
        return F.normalize(embedding, p=2, dim=1)   # unit-norm → cosine-friendly


# ─────────────────────────────── classifier head ──────────────────────────────

class ClassifierHead(nn.Module):
    """
    MLP classifier on top of the concatenated similarity vector.
    Input dim = embedding_dim * 4.
    """

    def __init__(self, embedding_dim: int = 256, dropout: float = 0.4):
        super().__init__()
        d = embedding_dim * 4
        self.net = nn.Sequential(
            nn.Linear(d, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )
        self._init()

    def _init(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


# ─────────────────────────────── siamese network ─────────────────────────────

class SiameseNetwork(nn.Module):
    """
    Full Siamese Network: shared EmbeddingNet + ClassifierHead.

    Usage
    -----
    model = SiameseNetwork()
    prob  = model(img1, img2)          # forward pass → P(same person)
    sim   = model.cosine_sim(img1, img2)  # cosine similarity of embeddings
    emb   = model.get_embedding(img)   # single image embedding
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        embedding_dim: int = 256,
        pretrained: bool = True,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.embedding_net = EmbeddingNet(backbone, embedding_dim, pretrained)
        self.classifier    = ClassifierHead(embedding_dim, dropout)

    # ── parameter groups for differential learning rates ──────────────────────

    def param_groups(self, lr_backbone: float, lr_head: float):
        """Return parameter groups with separate LRs for backbone and head."""
        return [
            {"params": self.embedding_net.backbone.parameters(),    "lr": lr_backbone},
            {"params": self.embedding_net.projection.parameters(),  "lr": lr_head},
            {"params": self.classifier.parameters(),                "lr": lr_head},
        ]

    # ── forward passes ────────────────────────────────────────────────────────

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding_net(x)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        emb1 = self.get_embedding(img1)
        emb2 = self.get_embedding(img2)

        # Rich 4-part similarity vector
        diff     = torch.abs(emb1 - emb2)
        product  = emb1 * emb2
        combined = torch.cat([emb1, emb2, diff, product], dim=1)

        return self.classifier(combined)

    def cosine_sim(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        """Cosine similarity ∈ [-1, 1]; threshold ~ 0.5 for same person."""
        emb1 = self.get_embedding(img1)
        emb2 = self.get_embedding(img2)
        return F.cosine_similarity(emb1, emb2)

    # ── utility ───────────────────────────────────────────────────────────────

    def freeze_backbone(self, freeze: bool = True):
        for p in self.embedding_net.backbone.parameters():
            p.requires_grad = not freeze

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
