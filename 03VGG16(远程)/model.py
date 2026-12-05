import torch
from torch import nn
from torchsummary import summary

# 论文 Table 1 的配置 D（VGG16）：数字 = 3×3 卷积的输出通道数，'M' = 最大池化
cfg_D = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M',
         512, 512, 512, 'M', 512, 512, 512, 'M']


def make_layers(cfg, in_channels=1):
    """按配置表把卷积块串成 Sequential，省掉手写 13 遍 Conv2d。"""
    layers = []
    for v in cfg:
        if v == 'M':
            # 2×2、步长 2：每条边折半，通道数不变
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            # kernel=3 + padding=1 + stride=1 ⇒ 分辨率不变，只换通道数
            layers.append(nn.Conv2d(in_channels, v, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            in_channels = v            # 本层输出通道就是下一层的输入通道
    return nn.Sequential(*layers)


class VGG16(nn.Module):
    def __init__(self, num_classes=10, in_channels=1):
        super().__init__()
        # 第一段：特征提取。[B, in_channels, 224, 224] → [B, 512, 7, 7]
        self.features = make_layers(cfg_D, in_channels)
        # 第二段：分类头。25088 是 512×7×7 展平后的维数
        self.classifier = nn.Sequential(
            nn.Flatten(),                      # [B, 512, 7, 7] → [B, 25088]
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),                 # 只在 train() 模式下生效；课程版没写，按论文补上
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes),
        )
        self.init_weights()

    def init_weights(self):
        """遍历所有子模块，只处理带参数的层；在 __init__ 末尾调用 self.init_weights()。"""
        for m in self.modules():  # 递归遍历，能进到 features / classifier 内部
            if isinstance(m, nn.Conv2d):
                # 卷积层：ReLU 之前用 Kaiming 正态。mode='fan_out' 让反向的梯度方差更稳
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:  # 判断存在性：有些层会写 bias=False
                    nn.init.constant_(m.bias, 0)  # 置 0 只是初值，之后照常被梯度更新
            elif isinstance(m, nn.Linear):
                # 全连接层：均值 0、标准差 0.01 的正态，课程约定俗成的写法
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)      # [B, 3, 224, 224] → [B, 512, 7, 7]
        x = self.classifier(x)    # [B, 512, 7, 7] → [B, 10]
        return x

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VGG16().to(device)
    summary(model, input_size=(1, 224, 224))
