import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.layers.basic import TD_Resblock, STD_Resblock
from networks.layers.basic import TDifferenceConv, SDifferenceConv
from networks.layers.TPro import TPro
from networks.losses.HAM_loss_MultiFrame import HAM_loss
from networks.losses.HPM_loss_MultiFrame import HPM_loss

"""
DeepPro 主干网络
-----------------
用途：多帧红外小目标检测。
设计思想：
1. 先用 3D 卷积和时差残块 (TD_Resblock) 提取时间特征。
2. 三个尺度特征分别经过 TPro 做时序重加权。
3. 将三尺度上采样到原分辨率后 concat → 1×1×1 Conv 融合。
4. Kernel=1 的 3D Conv 输出逐帧二值图。(B,1,T,H,W) → squeeze 成 (B,T,H,W)。

优点：轻量、显存友好，依赖时序注意力而非单帧卷积。
"""

class detector(nn.Module):
    """DeepPro 检测器

    Args:
        num_classes (int): 输出类别数，此处=1 (前景/背景)。
        seqlen (int):      输入序列长度 T。
        out_len (int):     TPro 输出长度，一般与 T 相同。
    """
    def __init__(self, num_classes, seqlen=100, out_len=100):
        super(detector, self).__init__()
        self.out_len = out_len
        # self.pool1 = nn.AvgPool3d(kernel_size=(1,2,2), stride=(1,2,2))
        self.pool = nn.MaxPool3d(kernel_size=(1,2,2), stride=(1,2,2))   # 仅压缩空间尺寸
        self.conv_in = nn.Sequential(nn.Conv3d(in_channels=1, out_channels=8, kernel_size=(5,1,1), stride=(1,1,1), padding=(2,0,0)),
                                     nn.BatchNorm3d(8), nn.ReLU(inplace=True))   # 初始 3D 卷积，提低级特征
        self.layer1 = nn.Sequential(TD_Resblock(8, 16), TD_Resblock(16, 32))
        self.layer2 = nn.Sequential(self.pool, TD_Resblock(8, 16), TD_Resblock(16, 32))
        self.layer3 = nn.Sequential(self.pool, TD_Resblock(8, 16), self.pool, TD_Resblock(16, 32))

        self.TPro1 = TPro(d_model=32, num_head=4, seqlen=seqlen, out_len=out_len)
        def _sepconv(in_ch,out_ch):
            """(1,3,3) 深度可分离卷积 + BN + ReLU"""
            return nn.Sequential(
                nn.Conv3d(in_ch, in_ch, kernel_size=(1,3,3), padding=(0,1,1), groups=in_ch, bias=False),
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True)
            )

        self.conv_out1_1 = _sepconv(32, 8)
        self.TPro2 = TPro(d_model=32, num_head=4, seqlen=seqlen, out_len=out_len)
        self.conv_out1_2 = _sepconv(32, 8)
        self.TPro3 = TPro(d_model=32, num_head=4, seqlen=seqlen, out_len=out_len)
        self.conv_out1_3 = _sepconv(32, 8)
        self.conv_out2 = nn.Sequential(nn.Conv3d(in_channels=8*3, out_channels=8, kernel_size=(1,1,1), stride=(1,1,1), padding=(0,0,0)),
                                       nn.BatchNorm3d(8), nn.ReLU(inplace=True))
        self.final = nn.Conv3d(in_channels=8, out_channels=num_classes, kernel_size=(1,1,1), stride=(1,1,1), padding=(0,0,0))


    def forward(self, seq_imgs):  ## 1.415G
        """前向传播

        参数:
            seq_imgs: 形状 (B,1,T,H,W) 的输入序列

        返回:
            seq_feats:  融合后的特征 (B,C,T,H,W)  (供可视化)
            seq_midseg: 逐帧预测 (B,T,H,W)
        """
        _,_,_,h,w = seq_imgs.size()
        seq_feats = self.conv_in(seq_imgs)  ## 3.171G     [:, :, :29, :, :]
        # -------- 多尺度时差残块提特征 --------
        seq_feats1 = self.layer1(seq_feats)  ## 20.771G
        seq_feats2 = self.layer2(seq_feats)  ## 20.771G
        seq_feats3 = self.layer3(seq_feats)  ## 20.771G

        # -------- TPro 重加权时间信息 --------
        seq_feats1 = seq_feats1.permute(0, 3, 4, 1, 2)
        seq_feats1 = self.TPro1(seq_feats1)
        seq_feats1 = self.conv_out1_1(seq_feats1)
        seq_feats2 = seq_feats2.permute(0, 3, 4, 1, 2)
        seq_feats2 = self.TPro2(seq_feats2)
        seq_feats2 = self.conv_out1_2(seq_feats2)
        seq_feats3 = seq_feats3.permute(0, 3, 4, 1, 2)
        seq_feats3 = self.TPro3(seq_feats3)
        seq_feats3 = self.conv_out1_3(seq_feats3)

        # -------- 上采样 + 融合 --------
        b,c,t,h1,w1 = seq_feats1.size()
        _,_,_,h2,w2 = seq_feats2.size()
        _,_,_,h3,w3 = seq_feats3.size()
        seq_feats1 = F.interpolate(seq_feats1.reshape(b,c*t, h1,w1), size=(h,w), mode="bilinear", align_corners=True).reshape(b,c, t, h,w)
        seq_feats2 = F.interpolate(seq_feats2.reshape(b,c*t, h2,w2), size=(h,w), mode="bilinear", align_corners=True).reshape(b,c, t, h,w)
        seq_feats3 = F.interpolate(seq_feats3.reshape(b,c*t, h3,w3), size=(h,w), mode="bilinear", align_corners=True).reshape(b,c, t, h,w)
        seq_feats = self.conv_out2(torch.cat([seq_feats1, seq_feats2, seq_feats3], dim=1))
        seq_midout = self.final(seq_feats)
        seq_midseg = seq_midout.squeeze(dim=1)    ## b, t, h, w

        return seq_feats, seq_midseg
'''
   3D Conv (5×1×1)
                       │
           ┌───────────┴───────────┐
         layer1               layer2 (+pool)               layer3 (+两级pool)
   (TD_Resblock×2)      (MaxPool→TD_Resblock×2)      (MaxPool×2→TD_Resblock×1)
           │                    │                             │
        TPro1               TPro2                        TPro3
           │                    │                             │
    1×1×1 Conv8          1×1×1 Conv8                  1×1×1 Conv8
           └─────Upsample到原尺寸并 Concatenate───────┘
                        │
                 1×1×1 Conv8
                        │
                 1×1×1 Conv1  → squeeze → 输出
'''

class HAMloss(nn.Module):
    def __init__(self, alpha=[0.1667, 0.8333], gamma=2, MaxClutterNum=39, ProtectedArea=2):
        super(HAMloss, self).__init__()
        self.HAM = HAM_loss(alpha=alpha, gamma=gamma, MaxClutterNum=MaxClutterNum, ProtectedArea=ProtectedArea)

    def forward(self, midpred, target):

        b, t, h, w = midpred.size()
        # input = midpred.view(b*t, h, w).unsqueeze(dim=1)
        # target = target.view(b*t, h, w).unsqueeze(dim=1)
        loss_mid = self.HAM(midpred, target)

        return loss_mid



class HPMloss(nn.Module):
    def __init__(self, alpha=[0.1667, 0.8333], gamma=2, MaxClutterNum=39, ProtectedArea=2):
        super(HPMloss, self).__init__()
        self.HPM = HPM_loss(alpha=alpha, gamma=gamma, MaxClutterNum=MaxClutterNum, ProtectedArea=ProtectedArea)

    def forward(self, midpred, target):

        b, t, h, w = midpred.size()
        # input = midpred.view(b*t, h, w).unsqueeze(dim=1)
        # target = target.view(b*t, h, w).unsqueeze(dim=1)
        loss_mid = self.HPM(midpred, target)

        return loss_mid



class bceloss(nn.Module):
    def __init__(self):
        super(bceloss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, midpred, target):
        loss_mid = self.bce(midpred, target)

        return loss_mid



class SoftLoUloss(nn.Module):
    def __init__(self):
        super(SoftLoUloss, self).__init__()

    def forward(self, midpred, target):
        smooth = 0.00
        midpred = torch.sigmoid(midpred)
        intersection = midpred * target

        intersection_sum = torch.sum(intersection, dim=(1,2,3))
        pred_sum = torch.sum(midpred, dim=(1,2,3))
        target_sum = torch.sum(target, dim=(1,2,3))
        loss_mid = (intersection_sum + smooth) / \
               (pred_sum + target_sum - intersection_sum + smooth)

        loss_mid = 1 - torch.mean(loss_mid)

        return loss_mid



# if __name__ == '__main__':
#     import  torch
#     model = generator(1)
#     seq_imgs = torch.rand(1, 100, 512, 512)
#     (model(seq_imgs))
