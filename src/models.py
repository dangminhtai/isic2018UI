from torch import nn
import torch
import torch.nn.functional as F
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights, efficientnet_b0, EfficientNet_B0_Weights

class ConvBNAct(nn.Sequential):
    def __init__(self,in_ch,out_ch,kernel_size=3):
        padding=kernel_size//2
        super().__init__(
            nn.Conv2d(in_ch,out_ch,kernel_size,padding=padding,bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )


class DoubleConv(nn.Sequential):
    def __init__(self,in_ch,out_ch):
        super().__init__(ConvBNAct(in_ch,out_ch),ConvBNAct(out_ch,out_ch))


class EfficientNetB3Encoder(nn.Module):
    """Feature pyramid: H/2, H/4, H/8, H/16, H/32."""
    capture_indices=(1,2,3,5,8)
    channels=(24,32,48,136,1536)

    def __init__(self, pretrained=False):
        super().__init__()
        weights=EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        self.features=efficientnet_b3(weights=weights).features

    def forward(self,x):
        outputs=[]
        for i,stage in enumerate(self.features):
            x=stage(x)
            if i in self.capture_indices:
                outputs.append(x)
        if len(outputs)!=5:
            raise RuntimeError(f'Expected 5 EfficientNet-B3 feature maps, got {len(outputs)}')
        return outputs


class UpBlock(nn.Module):
    def __init__(self,in_ch,skip_ch,out_ch):
        super().__init__()
        self.conv=DoubleConv(in_ch+skip_ch,out_ch)

    def forward(self,x,skip):
        x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        return self.conv(torch.cat([x,skip],dim=1))


class EfficientNetB3UNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder=EfficientNetB3Encoder(pretrained)
        self.center=DoubleConv(1536,256)
        self.up4=UpBlock(256,136,160)
        self.up3=UpBlock(160,48,96)
        self.up2=UpBlock(96,32,64)
        self.up1=UpBlock(64,24,48)
        self.head=nn.Conv2d(48,1,1)

    def _decode(self,x):
        f1,f2,f3,f4,f5=self.encoder(x)
        h=self.center(f5)
        h=self.up4(h,f4)
        h=self.up3(h,f3)
        h=self.up2(h,f2)
        h=self.up1(h,f1)
        logits=self.head(h)
        return F.interpolate(logits,size=x.shape[-2:],mode='bilinear',align_corners=False), (f5,h)

    def forward(self, x):
        return self._decode(x)[0]

    def forward_features(self, x):
        return self._decode(x)



class B0Encoder(EfficientNetB3Encoder):
    channels = (16, 24, 40, 112, 1280)

    def __init__(self, pretrained=False):
        nn.Module.__init__(self)
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = efficientnet_b0(weights=weights).features


class Separable(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            ConvBNAct(in_channels, out_channels, 1),
        )


class LightUp(UpBlock):
    def __init__(self, in_channels, skip_channels, out_channels):
        nn.Module.__init__(self)
        self.conv = nn.Sequential(
            ConvBNAct(in_channels + skip_channels, out_channels, 1),
            Separable(out_channels, out_channels),
        )


class EfficientNetB0UNet(EfficientNetB3UNet):
    def __init__(self, pretrained=False):
        nn.Module.__init__(self)
        self.encoder = B0Encoder(pretrained)
        self.center = ConvBNAct(1280, 128, 1)
        self.up4 = LightUp(128, 112, 96)
        self.up3 = LightUp(96, 40, 64)
        self.up2 = LightUp(64, 24, 40)
        self.up1 = LightUp(40, 16, 24)
        self.head = nn.Conv2d(24, 1, 1)
