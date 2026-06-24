#!/usr/bin/env python3
import torch
import math
import torch.nn as nn
import torch

def LLoss(pred, target):
    """shape-level loss (方向+长度) from user snippet"""
    device = pred.device
    loss = torch.tensor(0.0, device=device)

    b, _, h, w = pred.shape  # pred (B,T,H,W) already squeezed per sample in code, but we will treat channel dim=pred dim 0.
    x_index = torch.arange(0, w, device=device).view(1, 1, w).repeat((1, h, 1)) / w
    y_index = torch.arange(0, h, device=device).view(1, h, 1).repeat((1, 1, w)) / h
    smooth = 1e-8
    for i in range(b):
        p = pred[i]
        t = target[i]
        pred_centerx = (x_index * p).mean()
        pred_centery = (y_index * p).mean()
        target_centerx = (x_index * t).mean()
        target_centery = (y_index * t).mean()
        const = 4.0 / (math.pi ** 2)
        angle_loss = const * torch.square(
            torch.arctan((pred_centery) / (pred_centerx + smooth)) - torch.arctan((target_centery) / (target_centerx + smooth))
        )
        pred_length = torch.sqrt(pred_centerx * pred_centerx + pred_centery * pred_centery + smooth)
        target_length = torch.sqrt(target_centerx * target_centerx + target_centery * target_centery + smooth)
        length_loss = (torch.min(pred_length, target_length)) / (torch.max(pred_length, target_length) + smooth)
        loss += (1 - length_loss + angle_loss) / b
    return loss

class SLSIoULoss(nn.Module):
    """Scale-Length-Shape IoU Loss as provided by user."""
    def __init__(self):
        super().__init__()

    def forward(self, pred_log, target, warm_epoch: int, epoch: int, with_shape: bool = True):
        pred = torch.sigmoid(pred_log)
        smooth = 0.0
        intersection = pred * target
        intersection_sum = torch.sum(intersection, dim=(1, 2, 3))
        pred_sum = torch.sum(pred, dim=(1, 2, 3))
        target_sum = torch.sum(target, dim=(1, 2, 3))
        dis = torch.pow((pred_sum - target_sum) / 2, 2)
        alpha = (torch.min(pred_sum, target_sum) + dis + smooth) / (torch.max(pred_sum, target_sum) + dis + smooth)
        iou = (intersection_sum + smooth) / (pred_sum + target_sum - intersection_sum + smooth)
        lloss = LLoss(pred, target)
        if epoch > warm_epoch:
            siou_loss = alpha * iou
            loss = 1 - siou_loss.mean() + lloss if with_shape else 1 - siou_loss.mean()
        else:
            loss = 1 - iou.mean()
        return loss 