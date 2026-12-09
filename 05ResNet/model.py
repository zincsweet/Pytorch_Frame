import torch
import torch.nn as nn
from torchsummary import summary

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_channels, planes, stride=1, downsample=None):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        # bias=False:卷积后紧跟BN，BN的beta已经承担了偏置的作用，再用bias相当于重复做了，还多了3*3*C个参数
        self.conv1 = nn.Conv2d(in_channels,planes,kernel_size=3,stride=stride,padding=1,bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # 第二个卷积的 stride 固定为 1，padding 固定为 1，若这里也 stride=2，尺寸会被压两次（56→28→14），而旁路只压一次
        self.conv2 = nn.Conv2d(planes,planes,kernel_size=3,stride=1,padding=1,bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample    # 形状/通道不一致时由 _make_layer 传入，否则为 None

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        # [B, 64, 56, 56] -> conv1(s=2) -> [B, 128, 28, 28] -> bn1 -> relu
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)   # 1×1 卷积(stride 与主路一致) + BN
            # [B, 64, 56, 56] -> 1×1(s=2) -> [B, 128, 28, 28] -> bn
        out = out + identity
        return self.relu(out)               # 相加之后才做第二次激活


class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_channels, planes, stride=1, downsample=None):
        super().__init__()
        width = planes * self.expansion  # 本块的最终输出通道
        # 第 1 个 1×1 只改通道，不动尺寸（stride=1, padding=0）
        self.conv1 = nn.Conv2d(in_channels, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # 第 2 个 3×3 承担降采样：stride 放这里，这样 1×1 的通道变换和空间下采样解耦，downsample 分支也好对齐
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        # 第 3 个 1×1 升维到 4 倍
        self.conv3 = nn.Conv2d(planes, width, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))        # 第三个 BN 后不接 ReLU
        if self.downsample is not None:
            identity = self.downsample(x)      # 1×1(s=stride) + BN，把通道和尺寸一次补齐
        out = out + identity
        return self.relu(out)

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super().__init__()
        self.inplanes = 64
        # stem：224 -> 112 -> 56，四层里没有任何残差连接
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 四个 stage：通道 64->128->256->512，尺寸 56->28->14->7
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # 括号里的 (1,1) 不能省
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        """拼一个 stage：首个块负责改尺寸/通道，其余块原样堆叠。"""
        downsample = None
        # 三个触发条件合并成一行：要降采样，或者通道数要变
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        # 只有第一个块需要 stride 和 downsample
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion  # 之后的块以本块输出为输入
        for _ in range(1, blocks):
            # 后面 blocks-1 个块：stride=1、downsample=None，形状不变
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        # [B, 3, 224, 224]
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))  # [B, 64, 56, 56]
        x = self.layer1(x)  # [B,  64, 56, 56]  两层通道数不变
        x = self.layer2(x)  # [B, 128, 28, 28]  每段首块降采样
        x = self.layer3(x)  # [B, 256, 14, 14]
        x = self.layer4(x)  # [B, 512,  7, 7]
        x = self.avgpool(x)  # [B, 512,  1, 1]
        x = torch.flatten(x, 1)  # [B, 512]
        return self.fc(x)  # [B, num_classes]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(BasicBlock, [2,2,2,2], num_classes=10)
    model.to(device)
    summary(model, input_size=(1, 224, 224))