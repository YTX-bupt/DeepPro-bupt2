import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parameter import Parameter
from torch.nn import init
from torch.nn.modules.utils import _triple, _reverse_repeat_tuple
import math

"""
basic.py
--------
本文件包含 DeepPro 使用的底层卷积与残块：
1. TDifferenceConv / SDifferenceConv  : 对 3D 卷积核做时间差或空间梯度转换，突出运动/边缘。
2. TD_Resblock / STD_Resblock        : 基于上述差分卷积的 3D 残差块。

这些层在保持空间分辨率的同时，引入显式的差分先验以强化小目标特征。
"""

class TDifferenceConv(nn.Module):
    """时间差卷积

    核心思想：对常规 3D 卷积权重沿时间维做二阶差分，
    等价于在特征层面计算 I(t) - 0.5·(I(t+1)+I(t-1))，突出运动信息。"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros'):
        super(TDifferenceConv, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _triple(kernel_size)       # kernel_size*kernel_size [3,3]
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        self.dilation = _triple(dilation)
        self.groups = groups
        self.padding_mode = padding_mode
        if isinstance(self.padding, str):
            self._reversed_padding_repeated_twice = [0, 0] * len(kernel_size)
            if padding == 'same':
                for d, k, i in zip(dilation, kernel_size, range(len(kernel_size) - 1, -1, -1)):
                    total_padding = d * (k - 1)
                    left_pad = total_padding // 2
                    self._reversed_padding_repeated_twice[2 * i] = left_pad
                    self._reversed_padding_repeated_twice[2 * i + 1] = (total_padding - left_pad)
        else:
            self._reversed_padding_repeated_twice = _reverse_repeat_tuple(self.padding, 2)
        self.weight = Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))  # [out_channels, in_channels, 3, 3, 3]
        if bias:
            self.bias = Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()


    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)


    def forward(self, input):
        diff_weight = self.weight.clone()
        t = self.weight.size(2)
        for ti in range(t):
            diff_weight[:, :, ti, :, :] = 2 * self.weight[:, :, ti, :, :] - self.weight[:, :, min(ti+1, t-1), :, :] - \
                                          self.weight[:, :, max(ti - 1, 0), :, :]
        if self.padding_mode != "zeros":
            return F.conv3d(F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode),
                            diff_weight, self.bias, self.stride, _triple(0), self.dilation, self.groups)
        return F.conv3d(input, diff_weight, self.bias, self.stride, self.padding, self.dilation, self.groups)



class SDifferenceConv(nn.Module):
    """空间梯度卷积

    将中心像素权重替换为周围权重之和，实现 Laplacian 类空间梯度，
    用于增强细粒度边缘。"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros'):
        super(SDifferenceConv, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _triple(kernel_size)       # kernel_size*kernel_size [3,3]
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        self.dilation = _triple(dilation)
        self.groups = groups
        self.padding_mode = padding_mode
        if isinstance(self.padding, str):
            self._reversed_padding_repeated_twice = [0, 0] * len(kernel_size)
            if padding == 'same':
                for d, k, i in zip(dilation, kernel_size, range(len(kernel_size) - 1, -1, -1)):
                    total_padding = d * (k - 1)
                    left_pad = total_padding // 2
                    self._reversed_padding_repeated_twice[2 * i] = left_pad
                    self._reversed_padding_repeated_twice[2 * i + 1] = (total_padding - left_pad)
        else:
            self._reversed_padding_repeated_twice = _reverse_repeat_tuple(self.padding, 2)
        self.weight = Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))  # [out_channels, in_channels, 3, 3, 3]
        if bias:
            self.bias = Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()


    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)


    def forward(self, input):
        grad_weight = -self.weight.clone()
        hw = self.weight.size(-1)
        grad_weight[:, :, :, int((hw-1)/2), int((hw-1)/2)] = torch.sum(self.weight, dim=[3,4])

        if self.padding_mode != "zeros":
            return F.conv3d(F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode),
                            grad_weight, self.bias, self.stride, _triple(0), self.dilation, self.groups)
        return F.conv3d(input, grad_weight, self.bias, self.stride, self.padding, self.dilation, self.groups)



class STD_Resblock(nn.Module):
    """空间-时间差分残块 (3D)

    先用 TDifferenceConv 提取时间梯度，再用 SDifferenceConv 强调空间梯度，
    最后 1×1×1 Conv 调整通道并做残差相加。"""
    def __init__(self, in_channels, out_channels, stride=(1,1,1)):
        super(STD_Resblock, self).__init__()
        self.conv1 = TDifferenceConv(in_channels, out_channels, kernel_size=(3,3,3), stride=stride, padding=(2,1,1), dilation=(2,1,1))
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # self.relu = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = SDifferenceConv(out_channels, out_channels, kernel_size=(3,3,3), padding=(1,2,2), dilation=(1,2,2))
        self.bn2 = nn.BatchNorm3d(out_channels)
        # self.pool = nn.MaxPool3d(stride, stride=stride)
        self.conv3 = nn.Conv3d(out_channels, out_channels, kernel_size=(1,1,1))
        self.bn3 = nn.BatchNorm3d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=(1,1,1), stride=stride),
                nn.BatchNorm3d(out_channels))
        else:
            self.shortcut = None


    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = self.relu(out)
        return out



class TD_Resblock(nn.Module):
    """仅基于时间差分的 3D 残块。"""
    def __init__(self, in_channels, out_channels, stride=(1,1,1)):
        super(TD_Resblock, self).__init__()
        self.conv1 = TDifferenceConv(in_channels, out_channels, kernel_size=(3,1,1), stride=stride, padding=(2,0,0), dilation=(2,1,1))
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # self.relu = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=(3,1,1), padding=(1,0,0))
        self.bn2 = nn.BatchNorm3d(out_channels)
        # self.pool = nn.MaxPool3d(stride, stride=stride)
        self.conv3 = nn.Conv3d(out_channels, out_channels, kernel_size=(1,1,1))
        self.bn3 = nn.BatchNorm3d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=(1,1,1), stride=stride),
                nn.BatchNorm3d(out_channels))
        else:
            self.shortcut = None


    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = self.relu(out)
        return out




