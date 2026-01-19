
# ------------------------------------------------------------
# This file defines a multi-input classification model:
#   Inputs:
#     1) RGB image   
#     2) Sobel/edge  
#     3) Histogram  
#   Pipeline:
#     - Concatenate RGB + edge -> 4-channel tensor
#     - Apply a chosen fusion module (IdentityFusion / LiteAFNet / AlphaBlendNet)
#     - Feed into a modified ResNet-50 
# ------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50


class IdentityFusion(nn.Module):
    def forward(self, x):
        return x


#Lightweight spatial attention module
class LiteAFNet(nn.Module):
    #- Use a 1x1 convolution to produce a single-channel attention map (B,1,H,W).
    #- Apply sigmoid to map attention values into [0, 1].
    #- Multiply the attention map with the input feature map (broadcasting over channels).
    def __init__(self, channels: int):
        super().__init__()
        self.conv_attn = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        a = self.sigmoid(self.conv_attn(x)) 
        return x * a


class AlphaBlendNet(nn.Module):

    #- Learn a single scalar alpha (after sigmoid -> [0,1]).
    #  - Blend per-pixel:
    #     blended_rgb = alpha * edge_as_rgb + (1-alpha) * rgb
    #- Concatenate blended_rgb with the original edge channel -> 4 channels again.

    def __init__(self, channels: int = 4):
        super().__init__()
        assert channels >= 4, "AlphaBlendNet assumes at least 4 channels (RGB + edge)."
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        rgb = x[:, 0:3, :, :]
        edge = x[:, 3:4, :, :]

        alpha = torch.sigmoid(self.alpha)  
        edge_rgb = edge.repeat(1, 3, 1, 1)  

        blended_rgb = alpha * edge_rgb + (1.0 - alpha) * rgb
        out = torch.cat([blended_rgb, edge], dim=1)  

        return out



class CustomResNet50(nn.Module):

#Inputs:
#    - sobel
#    - image
#    - histo
# Steps:
#    1) Concatenate image and sobel
#    2) Histogram gating:
#        - Convert histo into 4 scalars 
#        - Multiply x by these scalars
#    3) Apply fusion module 
#    4) Feed into ResNet-50 backbone whose conv1 is modified to accept 4 channels
#        and whose final fc outputs num_classes logits.
#fusion_type options:
#    - "none"    : no additional fusion 
#    - "light"   : LiteAFNet 
#    - "dynamic" : AlphaBlendNet 
    def __init__(self, num_classes: int, fusion_type: str = "none"):
        super().__init__()


        self.num_classes = num_classes
        self.fused_channels = 4
        self.fusion_type = fusion_type

        self.hist_fc = nn.Sequential(
            nn.Linear(256, 128, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.fused_channels, bias=True),
            nn.Sigmoid(), 
        )

        backbone = resnet50(weights=None)  

        old_conv1 = backbone.conv1
        backbone.conv1 = nn.Conv2d(
            in_channels=self.fused_channels,
            out_channels=old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=old_conv1.bias is not None,
        )
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)

        self.backbone = backbone

        if fusion_type == "none":
            self.fusion = IdentityFusion()
        elif fusion_type == "light":
            self.fusion = LiteAFNet(self.fused_channels)
        elif fusion_type == "dynamic":
            self.fusion = AlphaBlendNet(self.fused_channels)
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

    def forward(self, image: torch.Tensor, sobel: torch.Tensor, histo: torch.Tensor):
 
        x = torch.cat([image, sobel], dim=1)  

        if histo.dim() == 1:
            histo = histo.unsqueeze(0) 
        hist_scale = self.hist_fc(histo)         
        hist_scale = hist_scale.view(-1, 4, 1, 1)  

        x = x * hist_scale  

        x = self.fusion(x)

        out = self.backbone(x)  

        return out
