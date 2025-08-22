import math

from os.path import join as pjoin
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeAndExcitation(nn.Module):
    def __init__(self, channel,
                 reduction=16, activation=nn.ReLU(inplace=True)):
        super(SqueezeAndExcitation, self).__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, kernel_size=1),
            activation,
            nn.Conv2d(channel // reduction, channel, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weighting = F.adaptive_avg_pool2d(x, 1)
        weighting = self.fc(weighting)
        y = x * weighting
        return y


class SqueezeAndExciteFusionAdd(nn.Module):
    def __init__(self, channels_in, activation=nn.ReLU(inplace=True)):
        super(SqueezeAndExciteFusionAdd, self).__init__()

        self.se_rgb = SqueezeAndExcitation(channels_in,
                                           activation=activation)
        self.se_depth = SqueezeAndExcitation(channels_in,
                                             activation=activation)

    def forward(self, rgb, depth):
        rgb = self.se_rgb(rgb)
        depth = self.se_depth(depth)
        out = rgb + depth
        return out


def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW."""
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


class StdConv2d(nn.Conv2d):

    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=3, stride=stride,
                     padding=1, bias=bias, groups=groups)


def conv1x1(cin, cout, stride=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=1, stride=stride,
                     padding=0, bias=bias)


class PreActBottleneck(nn.Module):
    """Pre-activation (v2) bottleneck block.
    """

    def __init__(self, cin, cout=None, cmid=None, stride=1):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout // 4

        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv1 = conv1x1(cin, cmid, bias=False)
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv2 = conv3x3(cmid, cmid, stride, bias=False)  # Original code has it on conv1!!
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv3 = conv1x1(cmid, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)

        if (stride != 1 or cin != cout):
            # Projection also with pre-activation according to paper.
            self.downsample = conv1x1(cin, cout, stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x):

        # Residual branch
        residual = x
        if hasattr(self, 'downsample'):
            residual = self.downsample(x)
            residual = self.gn_proj(residual)

        # Unit's branch
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))

        y = self.relu(residual + y)
        return y

    def load_from(self, weights, n_block, n_unit):
        conv1_weight = np2th(weights[pjoin(n_block, n_unit, "conv1/kernel").replace("\\", "/")], conv=True)
        conv2_weight = np2th(weights[pjoin(n_block, n_unit, "conv2/kernel").replace("\\", "/")], conv=True)
        conv3_weight = np2th(weights[pjoin(n_block, n_unit, "conv3/kernel").replace("\\", "/")], conv=True)

        gn1_weight = np2th(weights[pjoin(n_block, n_unit, "gn1/scale").replace("\\", "/")])
        gn1_bias = np2th(weights[pjoin(n_block, n_unit, "gn1/bias").replace("\\", "/")])

        gn2_weight = np2th(weights[pjoin(n_block, n_unit, "gn2/scale").replace("\\", "/")])
        gn2_bias = np2th(weights[pjoin(n_block, n_unit, "gn2/bias").replace("\\", "/")])

        gn3_weight = np2th(weights[pjoin(n_block, n_unit, "gn3/scale").replace("\\", "/")])
        gn3_bias = np2th(weights[pjoin(n_block, n_unit, "gn3/bias").replace("\\", "/")])

        self.conv1.weight.copy_(conv1_weight)
        self.conv2.weight.copy_(conv2_weight)
        self.conv3.weight.copy_(conv3_weight)

        self.gn1.weight.copy_(gn1_weight.view(-1))
        self.gn1.bias.copy_(gn1_bias.view(-1))

        self.gn2.weight.copy_(gn2_weight.view(-1))
        self.gn2.bias.copy_(gn2_bias.view(-1))

        self.gn3.weight.copy_(gn3_weight.view(-1))
        self.gn3.bias.copy_(gn3_bias.view(-1))

        if hasattr(self, 'downsample'):
            proj_conv_weight = np2th(weights[pjoin(n_block, n_unit, "conv_proj/kernel").replace("\\", "/")], conv=True)
            proj_gn_weight = np2th(weights[pjoin(n_block, n_unit, "gn_proj/scale").replace("\\", "/")])
            proj_gn_bias = np2th(weights[pjoin(n_block, n_unit, "gn_proj/bias").replace("\\", "/")])

            self.downsample.weight.copy_(proj_conv_weight)
            self.gn_proj.weight.copy_(proj_gn_weight.view(-1))
            self.gn_proj.bias.copy_(proj_gn_bias.view(-1))


class ResNetV2(nn.Module):
    """Implementation of Pre-activation (v2) ResNet mode."""

    def __init__(self, block_units, width_factor):
        super().__init__()
        width = int(64 * width_factor)
        self.width = width

        self.root = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(4, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
            # ('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=0))
        ]))

        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width, cout=width * 4, cmid=width))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 4, cout=width * 4, cmid=width)) for i in
                 range(2, block_units[0] + 1)],
            ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width * 4, cout=width * 8, cmid=width * 2, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 8, cout=width * 8, cmid=width * 2)) for i in
                 range(2, block_units[1] + 1)],
            ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width * 8, cout=width * 16, cmid=width * 4, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 16, cout=width * 16, cmid=width * 4)) for i in
                 range(2, block_units[2] + 1)],
            ))),
        ]))

    def forward(self, x):
        features = []
        b, c, in_size, _ = x.size()
        x = self.root(x)
        features.append(x)
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(x)
        for i in range(len(self.body) - 1):
            x = self.body[i](x)
            right_size = int(in_size / 4 / (i + 1))
            if x.size()[2] != right_size:
                pad = right_size - x.size()[2]
                assert pad < 3 and pad > 0, "x {} should {}".format(x.size(), right_size)
                feat = torch.zeros((b, x.size()[1], right_size, right_size), device=x.device)
                feat[:, :, 0:x.size()[2], 0:x.size()[3]] = x[:]
            else:
                feat = x
            features.append(feat)
        x = self.body[-1](x)
        return x, features[::-1]


## Sobel算子提取边缘梯度
class SobelEdgeExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # 水平 Sobel 卷积核
        sobel_x = torch.tensor([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        # 垂直 Sobel 卷积核
        sobel_y = torch.tensor([[1, 2, 1],
                                [0, 0, 0],
                                [-1, -2, -1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, x):
        # x: [B, 1, H, W]  → DSM 单通道输入
        grad_x = F.conv2d(x, self.sobel_x, padding=1)
        grad_y = F.conv2d(x, self.sobel_y, padding=1)
        edge = torch.sqrt(grad_x ** 2 + grad_y ** 2)  # 梯度幅值
        edge = edge / (edge.max() + 1e-6)  # 归一化
        return edge  # shape: [B,1,H,W]


## 可学习边界注意力模块
class LearnableEdgeAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, kernel_size=3, padding=1),
            nn.Sigmoid()  # 输出注意力 mask
        )

    def forward(self, x):
        # x: [B, C, H, W]
        edge_mask = self.attn(x)  # shape: [B,1,H,W]
        return edge_mask


## sobel边界提取和引导融合
class EdgeGuidedFusion(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.sobel_edge = SobelEdgeExtractor()
        self.learn_atten = LearnableEdgeAttention(in_channels)

    def forward(self, decoder_feat, dsm):
        """
        decoder_feat: [B, C, H, W] - 解码器输出
        dsm: [B, 1, H, W] - DSM 高程图
        """
        edge_from_dsm = self.sobel_edge(dsm)  # [B,1,H,W]
        edge_from_feat = self.learn_atten(decoder_feat)  # [B,1,H,W]

        edge_mask = torch.sigmoid(edge_from_dsm + edge_from_feat)  # 引导 mask
        guided_feat = decoder_feat * (1 + edge_mask)  # 特征增强

        return guided_feat, edge_mask  # 也可以返回 edge_mask 用于可视化或监督


class eca_block(nn.Module):
    def __init__(self, channel, b=1, gamma=2):
        super(eca_block, self).__init__()
        kernel_size = int(abs((math.log(channel, 2) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)  ## [B, C, 1, 1]
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)  ## [B, Channels_in, Length]
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)

        return y
## 多尺度eca融合
class MultiKernelECA(nn.Module):
    def __init__(self, channel, kernel_sizes=[3, 5, 7]):
        super(MultiKernelECA, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)  # [B, C, 1, 1]
        self.convs = nn.ModuleList([
            nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False) for k in kernel_sizes
        ])
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        y = self.gap(x)
        y = y.squeeze(-1).transpose(-1, -2) # [B, 1, C] for 1D conv
        # x = self.gap(x).view(b, 1, c)  # [B, 1, C] for 1D conv

        # 多尺度卷积注意力
        attn_list = [conv(y) for conv in self.convs]
        attn = sum(attn_list) / len(attn_list)  # 平均融合
        # attn = self.sigmoid(attn).view(b, c, 1, 1)  # [B, C, 1, 1]
        attn = attn.transpose(-1, -2).unsqueeze(-1) # [B, C, 1, 1]
        attn = self.sigmoid(attn)

        return attn

class Mlp1(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


## 浅层特征融合模块
class SFFM(nn.Module):
    def __init__(self, in_channels):
        super(SFFM, self).__init__()
        self.in_channel = in_channels
        # self.eca_x = eca_block(channel=self.in_channel)
        # self.eca_y = eca_block(channel=self.in_channel)

        self.eca_x = MultiKernelECA(channel=self.in_channel)
        self.eca_y = MultiKernelECA(channel=self.in_channel)

        self.mlp_x = Mlp1(in_features=self.in_channel * 2, out_features=self.in_channel)
        self.mlp_y = Mlp1(in_features=self.in_channel * 2, out_features=self.in_channel)
        self.sigmoid = nn.Sigmoid()

        self.mlp = Mlp1(in_features=in_channels, out_features=in_channels)
        self.conv1 = nn.Sequential(
            nn.Conv2d(self.in_channel * 2, self.in_channel, kernel_size=1, padding=0),
            nn.BatchNorm2d(self.in_channel),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, padding=1),
            nn.BatchNorm2d(self.in_channel),
            nn.ReLU(inplace=True)
        )

    def forward(self, rgb, dsm):
        # Fusion-Stage-1 ECA Channel Attention
        w_rgb = self.eca_x(rgb)
        w_dsm = self.eca_y(dsm)
        N, C, H, W = w_rgb.shape

        w_rgb = torch.flatten(w_rgb, 1)
        w_dsm = torch.flatten(w_dsm, 1)

        fw = torch.concat([w_rgb, w_dsm], 1)

        # Fusion-Stage-2 MLP
        fw_rgb = self.mlp_x(fw)
        fw_rgb = self.sigmoid(fw_rgb.reshape([N, self.in_channel, H, W]))

        fw_dsm = self.mlp_y(fw)
        fw_dsm = self.sigmoid(fw_dsm.reshape([N, self.in_channel, H, W]))

        # Gating-Stage
        out_rgb = rgb * fw_rgb
        out_dsm = dsm * fw_dsm
        # concat拼接
        #f = torch.cat((out_rgb, out_dsm), 1)
        # f = self.conv1(f)
        # f = self.conv2(f)
        f = out_rgb + out_dsm
        return f


class FuseResNetV2(nn.Module):
    """Implementation of Pre-activation (v2) ResNet mode."""

    def __init__(self, block_units, width_factor):
        super().__init__()
        width = int(64 * width_factor)
        self.width = width
        self.activation = nn.ReLU(inplace=True)

        self.root = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(3, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
            # ('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=0))
        ]))

        self.rootd = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(1, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
            # ('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=0))
        ]))
        ## 浅层特征提取（门控）
        self.sffm_layer0 = SFFM(in_channels=64)
        self.sffm_layer1 = SFFM(in_channels=256)
        self.sffm_layer2 = SFFM(in_channels=512)
        self.sffm_layer3 = SFFM(in_channels=1024)
        ## 浅层特征提取（se模块）
        self.se_layer0 = SqueezeAndExciteFusionAdd(
            64, activation=self.activation)
        self.se_layer1 = SqueezeAndExciteFusionAdd(
            256,
            activation=self.activation)
        self.se_layer2 = SqueezeAndExciteFusionAdd(
            512,
            activation=self.activation)
        self.se_layer3 = SqueezeAndExciteFusionAdd(
            1024,
            activation=self.activation)

        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width, cout=width * 4, cmid=width))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 4, cout=width * 4, cmid=width)) for i in
                 range(2, block_units[0] + 1)],
            ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width * 4, cout=width * 8, cmid=width * 2, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 8, cout=width * 8, cmid=width * 2)) for i in
                 range(2, block_units[1] + 1)],
            ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width * 8, cout=width * 16, cmid=width * 4, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 16, cout=width * 16, cmid=width * 4)) for i in
                 range(2, block_units[2] + 1)],
            ))),
        ]))

        self.bodyd = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width, cout=width * 4, cmid=width))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 4, cout=width * 4, cmid=width)) for i in
                 range(2, block_units[0] + 1)],
            ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width * 4, cout=width * 8, cmid=width * 2, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 8, cout=width * 8, cmid=width * 2)) for i in
                 range(2, block_units[1] + 1)],
            ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width * 8, cout=width * 16, cmid=width * 4, stride=2))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width * 16, cout=width * 16, cmid=width * 4)) for i in
                 range(2, block_units[2] + 1)],
            ))),
        ]))

    def forward(self, x, y):
        SFFM = True
        # SE = True
        features = []
        features_for_edge = []
        b, c, in_size, _ = x.size()
        #print("width:", self.width)
        x = self.root(x)  # 64*128
        y = self.rootd(y)  # 64*128
        # 特征第一层
        features_for_edge.append(x + y)
        if SFFM:
            x = self.sffm_layer0(x, y)
            # x = self.se_layer0(x, y)
        features.append(x)
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(x)  # 64*63 降尺寸 后面的resnet第一层不降尺寸
        y = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(y)  # 64*63
        for i in range(len(self.body) - 1):
            x = self.body[i](x)  # 256*63, 512*32
            y = self.bodyd[i](y)  # 256*63, 512*32
            right_size = int(in_size / 4 / (i + 1))

            if SFFM:
                if i == 0:
                    #第二层的特征 用于边缘引导
                    edge = x + y
                    if edge.size()[2] != right_size:
                        pad = right_size - edge.size()[2]
                        assert pad < 3 and pad > 0, "x {} should {}".format(edge.size(), right_size)
                        feat_edge = torch.zeros((b, edge.size()[1], right_size, right_size), device=edge.device)
                        feat_edge[:, :, 0:edge.size()[2], 0:edge.size()[3]] = edge[:]
                    features_for_edge.append(feat_edge)

                    x1 = self.sffm_layer1(x, y)
                    #x = self.se_layer1(x, y)
                if i == 1:
                    x1 = self.sffm_layer2(x, y)
                    #x = self.se_layer2(x, y)

            if x1.size()[2] != right_size:
                pad = right_size - x1.size()[2]
                assert pad < 3 and pad > 0, "x {} should {}".format(x1.size(), right_size)
                feat = torch.zeros((b, x1.size()[1], right_size, right_size), device=x1.device)
                feat[:, :, 0:x1.size()[2], 0:x1.size()[3]] = x1[:]
            else:
                feat = x1
            features.append(feat)
        x = self.body[-1](x)  # 1024*16
        y = self.bodyd[-1](y)  # 1024*16
        if SFFM:
            x = self.sffm_layer3(x, y)
        return x, y, features[::-1], features_for_edge
