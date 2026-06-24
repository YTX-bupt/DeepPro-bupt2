#!/usr/bin/env python
import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.layers.basic import STD_Resblock, SDifferenceConv
from networks.layers.TPro import TPro

# ---------------------------- CBAM Block Implementation ---------------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        # 3D aaptation: Use AdaptiveAvgPool3d and Conv1d for temporal consistency
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)

        self.fc = nn.Sequential(nn.Conv1d(in_planes, in_planes // ratio, 1, bias=False),
                               nn.ReLU(),
                               nn.Conv1d(in_planes // ratio, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, t, h, w = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c, 1)).view(b, c, 1, 1, 1)
        max_out = self.fc(self.max_pool(x).view(b, c, 1)).view(b, c, 1, 1, 1)
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        # For 3D, we'll perform attention over the spatial dimensions (H,W) for each time step
        # To do this efficiently, we can reshape
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, t, h, w = x.size()
        # Reshape to treat temporal dimension as batch dimension for spatial attention
        x_reshaped = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h, w)
        
        avg_out = torch.mean(x_reshaped, dim=1, keepdim=True)
        max_out, _ = torch.max(x_reshaped, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv1(y)
        
        # Reshape back to original 5D tensor shape
        spatial_attn = self.sigmoid(y).view(b, t, 1, h, w).permute(0, 2, 1, 3, 4)
        return spatial_attn

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x) # Apply channel attention
        x = x * self.sa(x) # Apply spatial attention
        return x

# ---------------------------- Main Detector Model ---------------------------
class detector(nn.Module):
    """
    Multi-Scale network with a no-downsampling branch and CBAM attention.
    Features are extracted at three different scales and fused progressively.
    """
    def __init__(self, num_classes, seqlen=100, out_len=100):
        super(detector, self).__init__()
        self.out_len = out_len

        # --- Input Layer ---
        # 使用带时序差分的卷积，提高运动敏感性
        self.conv_in = nn.Sequential(
            SDifferenceConv(in_channels=1, out_channels=8, kernel_size=(5, 7, 7), stride=(1, 1, 1), padding=(2, 3, 3)),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True)
        )

        # --- Branch 1: High-Resolution (No downsampling) ---
        self.branch1_res = STD_Resblock(8, 16)
        self.branch1_cbam = CBAM(16)

        # --- Branch 2: Mid-Resolution (x2 downsampling) ---
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.branch2_res = STD_Resblock(16, 32)
        # 追加 TPro 用于中分辨率时序建模
        self.TATT_mid = TPro(d_model=32, num_head=8, seqlen=seqlen, out_len=out_len)
        self.branch2_cbam = CBAM(32)

        # --- Branch 3: Low-Resolution (x4 downsampling) ---
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.branch3_res = STD_Resblock(32, 64)
        self.branch3_cbam = CBAM(64)
        
        # --- Temporal Processing on Low-Res Branch ---
        self.TATT = TPro(d_model=64, num_head=8, seqlen=seqlen, out_len=out_len)

        # --- Fusion Layers (U-Net style) ---
        self.fuse23_conv = nn.Sequential(
            nn.Conv3d(32 + 64, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True)
        )
        self.fuse123_conv = nn.Sequential(
            nn.Conv3d(16 + 32, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True)
        )

        # --- Final Prediction Layer ---
        self.final = nn.Conv3d(16, num_classes, kernel_size=1)

    def forward(self, seq_imgs):
        b, _, t, h, w = seq_imgs.size()

        # --- Feature Extraction ---
        feat_in = self.conv_in(seq_imgs)

        # Branch 1 (High-Res)
        feat_b1 = self.branch1_res(feat_in)
        feat_b1_attn = self.branch1_cbam(feat_b1) # (B, 16, T, H, W)

        # Branch 2 (Mid-Res)
        feat_p1 = self.pool1(feat_b1) # Pool from branch 1's output
        feat_b2 = self.branch2_res(feat_p1)
        # -------- 中分辨率 TPro --------
        # TPro expects (B,H,W,C,T) 输入，输出 (B,C,T,H,W)，直接使用即可
        feat_b2_tpro_in = feat_b2.permute(0, 3, 4, 1, 2).contiguous()
        feat_b2_tpro_out = self.TATT_mid(feat_b2_tpro_in)
        feat_b2_attn = self.branch2_cbam(feat_b2_tpro_out)  # (B,32,T,H/2,W/2)

        # Branch 3 (Low-Res)
        feat_p2 = self.pool2(feat_b2) # Pool from branch 2's output
        feat_b3 = self.branch3_res(feat_p2)
        feat_b3_attn = self.branch3_cbam(feat_b3) # (B, 64, T, H/4, W/4)
        
        # --- Temporal Processing ---
        # Reshape for TPro: (B, H, W, C, T)
        feat_b3_tpro_in = feat_b3_attn.permute(0, 3, 4, 1, 2).contiguous()
        feat_b3_fused = self.TATT(feat_b3_tpro_in)  # already (B,64,T,H/4,W/4)
        
        # --- Feature Fusion ---
        # Fuse B3 into B2
        # upsample only spatial dims, keep temporal dim T 不变
        tgt_H2, tgt_W2 = feat_b2_attn.shape[3], feat_b2_attn.shape[4]
        up_b3 = F.interpolate(feat_b3_fused, size=(feat_b3_fused.shape[2], tgt_H2, tgt_W2),
                               mode='trilinear', align_corners=False)
        fused_23 = self.fuse23_conv(torch.cat([up_b3, feat_b2_attn], dim=1))

        # Fuse (B2+B3) into B1
        tgt_H1, tgt_W1 = feat_b1_attn.shape[3], feat_b1_attn.shape[4]
        up_fused_23 = F.interpolate(fused_23, size=(fused_23.shape[2], tgt_H1, tgt_W1),
                                    mode='trilinear', align_corners=False)
        fused_all = self.fuse123_conv(torch.cat([up_fused_23, feat_b1_attn], dim=1))
        
        # --- Final Output ---
        seq_midout = self.final(fused_all)
        seq_midseg = seq_midout.squeeze(dim=1)  # (B, T, H, W)
        
        # Return fused features and final segmentation map to match training script
        return fused_all, seq_midseg

# ---------------------------- Loss Function Wrappers ---------------------------
# These are copied from the original file to ensure compatibility
class HAMloss(nn.Module):
    def __init__(self, alpha=[0.1667, 0.8333], gamma=2, MaxClutterNum=39, ProtectedArea=2):
        super(HAMloss, self).__init__()
        # Assuming HAM_loss is in this path, adjust if necessary
        from networks.losses.HAM_loss_MultiFrame import HAM_loss
        self.HAM = HAM_loss(gamma=gamma, alpha=alpha, MaxClutterNum=MaxClutterNum, ProtectedArea=ProtectedArea)

    def forward(self, midpred, target):
        b, t, h, w = midpred.size()
        input = midpred.view(b*t, h, w).unsqueeze(dim=1)
        target = target.view(b*t, h, w).unsqueeze(dim=1)
        loss_mid = self.HAM(input, target)
        return loss_mid

class HPMloss(nn.Module):
    def __init__(self, alpha=[0.1667, 0.8333], gamma=2, MaxClutterNum=39, ProtectedArea=2):
        super(HPMloss, self).__init__()
        # Assuming HPM_loss is in this path, adjust if necessary
        from networks.losses.HPM_loss_MultiFrame import HPM_loss
        self.HPM = HPM_loss(alpha=alpha, gamma=gamma, MaxClutterNum=MaxClutterNum, ProtectedArea=ProtectedArea)

    def forward(self, midpred, target):
        loss_mid = self.HPM(midpred, target)
        return loss_mid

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

# ------------------ 组合损失：BCE + SoftIoU ------------------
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