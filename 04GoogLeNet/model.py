import torch
from torch import nn
from torchsummary import summary

class Inception(nn.Module):
    def __init__(self, in_channels, c1, c2, c3, c4):
        super(Inception, self).__init__()
        self.ReLU = nn.ReLU()

        # 路径 1：单个 1×1 卷积
        self.p1_1 = nn.Conv2d(in_channels=in_channels, out_channels=c1, kernel_size=1)

        # 路径 2：1×1 降通道，接 3×3 卷积（padding=1 保持尺寸）
        self.p2_1 = nn.Conv2d(in_channels=in_channels, out_channels=c2[0], kernel_size=1)
        self.p2_2 = nn.Conv2d(in_channels=c2[0], out_channels=c2[1], kernel_size=3, padding=1)

        # 路径 3：1×1 降通道，接 5×5 卷积（padding=2 保持尺寸）
        self.p3_1 = nn.Conv2d(in_channels=in_channels, out_channels=c3[0], kernel_size=1)
        self.p3_2 = nn.Conv2d(in_channels=c3[0], out_channels=c3[1], kernel_size=5, padding=2)

        # 路径 4：3×3 最大池化（stride=1 保持尺寸），接 1×1 卷积
        self.p4_1 = nn.MaxPool2d(kernel_size=3, padding=1, stride=1)
        self.p4_2 = nn.Conv2d(in_channels=in_channels, out_channels=c4, kernel_size=1)

    def forward(self, x):
        p1 = self.ReLU(self.p1_1(x))
        p2 = self.ReLU(self.p2_2(self.ReLU(self.p2_1(x))))
        p3 = self.ReLU(self.p3_2(self.ReLU(self.p3_1(x))))
        p4 = self.ReLU(self.p4_2(self.p4_1(x)))
        return torch.cat(tensors=(p1, p2, p3, p4), dim=1)

class GoogLeNet(nn.Module):
    def __init__(self):
        super(GoogLeNet, self).__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        self.b2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=192, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        self.b3 = nn.Sequential(
            Inception(192, 64, (96, 128), (16, 32), 32),  # 3a：192 → 256
            Inception(256, 128, (128, 192), (32, 96), 64),  # 3b：256 → 480
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        self.b4 = nn.Sequential(
            Inception(480, 192, (96, 208), (16, 48), 64),  # 4a：480  → 512
            Inception(512, 160, (112, 224), (24, 64), 64),  # 4b：512  → 512
            Inception(512, 128, (128, 256), (24, 64), 64),  # 4c：512  → 512
            Inception(512, 112, (128, 288), (32, 64), 64),  # 4d：512  → 528
            Inception(528, 256, (160, 320), (32, 128), 128),  # 4e：528  → 832
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        self.b5 = nn.Sequential(
            Inception(832, 256, (160, 320), (32, 128), 128),  # 5a：832  → 832
            Inception(832, 384, (192, 384), (48, 128), 128),  # 5b：832  → 1024
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_features=1024, out_features=10)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.b1(x)          # [B,3,224,224]   → [B,64,56,56]
        x = self.b2(x)          # [B,64,56,56]    → [B,192,28,28]
        x = self.b3(x)          # [B,192,28,28]   → [B,480,14,14]
        x = self.b4(x)          # [B,480,14,14]   → [B,832,7,7]
        x = self.b5(x)          # [B,832,7,7]     → [B,1024,4,4]
        x = self.avgpool(x)     # [B,1024,4,4]    → [B,1024,1,1]
        x = self.flatten(x)     # [B,1024,1,1]    → [B,1024]
        x = self.fc(x)          # [B,1024]        → [B,10]
        return x

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GoogLeNet().to(device)
    summary(model, input_size=(1, 224, 224))