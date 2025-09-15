import torch.nn as nn

class DownsamplingBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownsamplingBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.block(x)

class UpsamplingBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpsamplingBlock, self).__init__()
        self.convA = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2)
        )
        self.convB = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(out_channels)
        )
        self.convC = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x, concat_with):
        # x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x = self.convA(x)
        # x = torch.cat([x, concat_with], dim=1)
        # x = self.convB(x)
        x = self.convC(x)
        return x

class Model(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(Model, self).__init__()
        self.down1 = DownsamplingBlock(in_channels, 32)
        self.down2 = DownsamplingBlock(32, 64)
        self.down3 = DownsamplingBlock(64, 128)
        self.down4 = DownsamplingBlock(128, 256)

        self.pool = nn.MaxPool2d(2, return_indices=True)
        self.unpool = nn.MaxUnpool2d(2)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2)
        )

        self.up1 = UpsamplingBlock(512, 256)
        self.up2 = UpsamplingBlock(256, 128)
        self.up3 = UpsamplingBlock(128, 64)
        self.up4 = UpsamplingBlock(64, 32)

        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=3, padding=1)
        self.activation = nn.Softplus()

    def forward(self, x):
        c1 = self.down1(x)
        p1, ind1 = self.pool(c1)

        c2 = self.down2(p1)
        p2, ind2 = self.pool(c2)

        c3 = self.down3(p2)
        p3, ind3 = self.pool(c3)

        c4 = self.down4(p3)
        p4, ind4 = self.pool(c4)

        bn = self.bottleneck(p4)

        u1 = self.up1(bn, c4)
        u1 = self.unpool(u1, ind4)
        u2 = self.up2(u1, c3)
        u2 = self.unpool(u2, ind3)
        u3 = self.up3(u2, c2)
        u3 = self.unpool(u3, ind2)
        u4 = self.up4(u3, c1)
        u4 = self.unpool(u4, ind1)

        out = self.final_conv(u4)
        output = self.activation(out)
        
        # print(output.shape)
        return output
        # return nn.functional.normalize(output, dim = 0)
        # return (output - output.min())/(output.max() - output.min())
        # return self._normalize_depth(output)