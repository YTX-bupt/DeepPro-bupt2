import torch
import torch.nn as nn
import torch.nn.functional as F

class bceloss(nn.Module):
    def __init__(self):
        super(bceloss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, midpred, target):
        loss_mid = self.bce(midpred, target)
        return loss_mid

class SoftIoULoss(nn.Module):
    def __init__(self):
        super(SoftIoULoss, self).__init__()

    def forward(self, midpred, target):
        smooth = 1e-6
        midpred = torch.sigmoid(midpred)
        intersection = midpred * target
        intersection_sum = torch.sum(intersection, dim=(1,2,3))
        pred_sum = torch.sum(midpred, dim=(1,2,3))
        target_sum = torch.sum(target, dim=(1,2,3))
        loss_mid = (intersection_sum + smooth) / (pred_sum + target_sum - intersection_sum + smooth)
        loss_mid = 1 - torch.mean(loss_mid)
        return loss_mid 

class BCE_SoftIoU(nn.Module):
    def __init__(self, bce_weight=0.5, iou_weight=0.5):
        super().__init__()
        self.bce_w = bce_weight
        self.iou_w = iou_weight
        self.bce = bceloss()
        self.iou = SoftIoULoss()

    def forward(self, pred, target, *args, **kwargs):
        loss_bce = self.bce(pred, target)
        loss_iou = self.iou(pred, target)
        return self.bce_w * loss_bce + self.iou_w * loss_iou

class FocalBCE(nn.Module):
    """Focal Binary-Cross-Entropy loss working on logits.
    Args:
        alpha (float): balance factor for positive class.
        gamma (float): focusing parameter; larger → focus more on hard pixels.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Convert logits to probabilities
        prob = torch.sigmoid(pred_logits).clamp(min=1e-6, max=1 - 1e-6)
        # Positive and negative focal BCE terms
        pos_loss = -self.alpha * (1 - prob) ** self.gamma * target * torch.log(prob)
        neg_loss = -(1 - self.alpha) * prob ** self.gamma * (1 - target) * torch.log(1 - prob)
        loss = pos_loss + neg_loss
        return loss.mean()

class BCEFocalSoftIoU(nn.Module):
    """Combined loss = w_bce * FocalBCE + w_iou * SoftIoULoss."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0,
                 w_bce: float = 0.5, w_iou: float = 0.5):
        super().__init__()
        self.focal_bce = FocalBCE(alpha, gamma)
        self.soft_iou = SoftIoULoss()
        self.w_bce = w_bce
        self.w_iou = w_iou

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        loss_bce = self.focal_bce(pred_logits, target)
        loss_iou = self.soft_iou(pred_logits, target)
        return self.w_bce * loss_bce + self.w_iou * loss_iou