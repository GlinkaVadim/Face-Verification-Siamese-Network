"""
Loss functions for Siamese face-verification training.

CombinedLoss = α · BCE(label_smoothing) + (1-α) · ContrastiveLoss
  - BCE guides the classifier head directly.
  - ContrastiveLoss shapes the embedding space so same-person pairs
    cluster together and different-person pairs are pushed apart.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────── individual losses ───────────────────────────────

class BCELabelSmoothing(nn.Module):
    """
    Binary cross-entropy with label smoothing.
    smoothing=0.1 → targets clipped to [0.05, 0.95] instead of {0, 1}.
    Reduces over-confidence and improves calibration.
    """

    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_smooth = target * (1.0 - self.smoothing) + self.smoothing * 0.5
        return F.binary_cross_entropy(pred, target_smooth)


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss (Hadsell et al., 2006) on L2-normalised embeddings.

        L = y · d²  +  (1-y) · max(margin - d, 0)²

    where y=1 means same person, y=0 means different person.
    With L2-normalised embeddings d ∈ [0, 2], so margin=1.0 is a natural choice.
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        d = F.pairwise_distance(emb1, emb2, p=2)
        pos_loss = labels       * d.pow(2)
        neg_loss = (1 - labels) * F.relu(self.margin - d).pow(2)
        return (pos_loss + neg_loss).mean()


# ──────────────────────────── combined loss ───────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Weighted sum of BCE (classification loss) and ContrastiveLoss (metric loss).

    Parameters
    ----------
    alpha      : weight for BCE loss  (1-alpha for contrastive)
    smoothing  : label smoothing factor
    margin     : contrastive loss margin
    """

    def __init__(
        self,
        alpha: float = 0.7,
        smoothing: float = 0.1,
        margin: float = 1.0,
    ):
        super().__init__()
        self.alpha       = alpha
        self.bce         = BCELabelSmoothing(smoothing)
        self.contrastive = ContrastiveLoss(margin)

    def forward(
        self,
        pred: torch.Tensor,
        emb1: torch.Tensor,
        emb2: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        bce_loss  = self.bce(pred, labels)
        cont_loss = self.contrastive(emb1, emb2, labels)
        return self.alpha * bce_loss + (1.0 - self.alpha) * cont_loss
