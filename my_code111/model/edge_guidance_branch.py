import torch
from torch import nn
from torchvision.models.resnet import Bottleneck


class EdgeGuidanceBranch(nn.Module):
    """Edge Guidance Module
    """

    def __init__(self, config):
        super().__init__()
        in_1_channels = config.edge_channels[0]
        in_2_channels = config.edge_channels[1]
        out_edge_channels = config.egm[0]
        out_channels = config.egm[1]

        self.input_conv_1 = nn.Sequential(
            nn.Conv2d(in_1_channels, out_edge_channels, kernel_size=1, bias=False),  # 1x1
            nn.BatchNorm2d(out_edge_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_edge_channels, out_edge_channels, kernel_size=3, padding=1, bias=False),  # 3x3
            nn.BatchNorm2d(out_edge_channels),
            nn.ReLU(inplace=True),
        )

        self.input_conv_2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear'),
            nn.Conv2d(in_2_channels, out_edge_channels, kernel_size=1, bias=False),  # 1x1
            nn.BatchNorm2d(out_edge_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_edge_channels, out_edge_channels, kernel_size=3, padding=1, bias=False),  # 3x3
            nn.BatchNorm2d(out_edge_channels),
            nn.ReLU(inplace=True),
        )

        self.output_edge_conv = nn.Sequential(
            nn.Conv2d(2 * out_edge_channels, out_edge_channels, kernel_size=1, bias=False),  # 1x1
            nn.BatchNorm2d(out_edge_channels),
            # nn.ReLU(inplace=True), # No ReLU because of incoming softmax
            nn.Softmax(dim=1)
        )

        self.output_conv = nn.Sequential(
            nn.Conv2d(2 * out_edge_channels, out_channels, kernel_size=1, bias=False),  # 1x1
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_1, x_2):
        input_conv_1 = self.input_conv_1(x_1)
        input_conv_2 = self.input_conv_2(x_2)
        input_conv = torch.cat((input_conv_1, input_conv_2), dim=1)
        output_edge = self.output_conv(input_conv)
        output_edge_pre = self.output_edge_conv(input_conv)
        return output_edge_pre, output_edge

