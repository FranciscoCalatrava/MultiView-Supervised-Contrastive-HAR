# ╔═════════════════════════════════╗
# ║ Environment Variable Integration ║
# ╚═════════════════════════════════╝
import os
import sys

# Replace 'ENV_VAR_NAME' with the actual name of your environment variable
DATA_PATH = os.getenv('CONTRASTIVE_DATA_ROOT')
ROOT_PATH = os.getenv('CONTRASTIVE_ROOT')

if ROOT_PATH is not None:
    sys.path.append(ROOT_PATH)
else:
    print("Environment variable not found.")

# ╔═════════════════════════════════╗
# ║ Other Packages initialization   ║
# ╚═════════════════════════════════╝

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.init as init
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

# Make sure to define these modules or import them from your file.
class GatedResidualBlock(nn.Module):
    def __init__(self, feature_dim):
        super(GatedResidualBlock, self).__init__()
        self.fc_gate = nn.Linear(feature_dim * 2, feature_dim)
    
    def forward(self, h_individual, h_common):
        concat_features = torch.cat([h_individual, h_common], dim=-1)
        gate = torch.sigmoid(self.fc_gate(concat_features))
        z = h_individual + gate * h_common
        return z

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, 
                 kernel_size=3, stride=1, padding=1, bias=False):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            groups=in_channels,  
            bias=bias
        )
        self.bn_depth = nn.BatchNorm2d(in_channels)
        
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, 
            kernel_size=1, 
            stride=1, 
            padding=0, 
            bias=bias
        )
        self.bn_point = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn_depth(x)
        x = self.relu(x)

        x = self.pointwise(x)
        x = self.bn_point(x)
        x = self.relu(x)

        return x

class BottleneckConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels, 
                 kernel_size=(1,3), stride=1, padding=(0,1)):
        super(BottleneckConv, self).__init__()
        self.conv_reduce = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_reduce = nn.BatchNorm2d(mid_channels)

        self.conv_main = nn.Conv2d(mid_channels, mid_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn_main = nn.BatchNorm2d(mid_channels)

        self.conv_expand = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_expand = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv_reduce(x)
        x = self.bn_reduce(x)
        x = self.relu(x)

        x = self.conv_main(x)
        x = self.bn_main(x)
        x = self.relu(x)

        x = self.conv_expand(x)
        x = self.bn_expand(x)
        x = self.relu(x)

        return x

class SpecializedEncoderCNN(nn.Module):
    def __init__(self, d, num_classes):
        super(SpecializedEncoderCNN, self).__init__()

        self.gated_residual = GatedResidualBlock(128)

        # Replace conv3 with DepthwiseSeparableConv (40 -> 32)
        self.dw_sep3 = DepthwiseSeparableConv(
            in_channels=40, 
            out_channels=32, 
            kernel_size=(1,3), 
            stride=1, 
            padding=(0,1), 
            bias=False
        )

        # Bottleneck layers:
        # bottleneck4: 32 -> 64
        self.bottleneck4 = BottleneckConv(
            in_channels=32,  
            out_channels=64,
            mid_channels=32,
            kernel_size=(1,3),
            stride=1,
            padding=(0,1)
        )

        # bottleneck5: 64 -> 128
        self.bottleneck5 = BottleneckConv(
            in_channels=64,  
            out_channels=128,
            mid_channels=48,  
            kernel_size=(1,3),
            stride=1,
            padding=(0,1)
        )

        # Rename the second bottleneck5 to bottleneck5_2: 128 -> 256
        self.bottleneck5_2 = BottleneckConv(
            in_channels=128,  
            out_channels=256,
            mid_channels=48,  
            kernel_size=(1,3),
            stride=1,
            padding=(0,1)
        )

        # Conv Layer 4
        self.conv6 = nn.Conv2d(256, 512, kernel_size=(d, 1), stride=1, padding=0)
        self.relu6 = nn.ReLU(inplace=False)
        self.norm6 = nn.BatchNorm2d(512)

        # # bottleneck6: 256 -> 512
        # self.bottleneck6 = BottleneckConv(
        #     in_channels=256,  
        #     out_channels=512,
        #     mid_channels=48,  
        #     kernel_size=(d,1),
        #     stride=1,
        #     padding=(0,1)
        # )

        self.adpavgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512, 128)

    def forward(self, x,features):
        x = self.dw_sep3(x)         # Output: 32 channels
        x = self.bottleneck4(x)     # Output: 64 channels
        x = self.bottleneck5(x)     # Output: 128 channels
        x = self.bottleneck5_2(x)   # Output: 256 channels
        x = self.relu6(self.norm6(self.conv6(x)))
        x = self.adpavgpool(x)      # (B, 512, 1, 1)
        x = torch.squeeze(x)        # (B, 512) -- be cautious with squeeze; if batch size is 1, use x.view(x.size(0), -1) instead.
        x = self.linear(x)          # (B, 128)
        z = self.gated_residual(x, features)

        return z