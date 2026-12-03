import torch
import torch.nn as nn
from torchsummary import summary

class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        self.relu = nn.ReLU(inplace=True)  # 论文明说用 ReLU，不是 sigmoid
        self.c1 = nn.Conv2d(1, 96, 11, stride=4)  # [B,1,227,227] → [B,96,55,55]
        self.s2 = nn.MaxPool2d(3, 2)  # → [B,96,27,27]
        self.c3 = nn.Conv2d(96, 256, 5, padding=2)  # → [B,256,27,27]
        self.s4 = nn.MaxPool2d(3, 2)  # → [B,256,13,13]
        self.c5 = nn.Conv2d(256, 384, 3, padding=1)  # → [B,384,13,13]
        self.c6 = nn.Conv2d(384, 384, 3, padding=1)  # → [B,384,13,13]
        self.c7 = nn.Conv2d(384, 256, 3, padding=1)  # → [B,256,13,13]
        self.s8 = nn.MaxPool2d(3, 2)  # → [B,256,6,6]
        self.flatten = nn.Flatten()  # → [B,9216]
        self.drop = nn.Dropout(0.5)
        self.f1 = nn.Linear(6 * 6 * 256, 4096)
        self.f2 = nn.Linear(4096, 4096)
        self.f3 = nn.Linear(4096, 10)  # 输出层不接激活

    def forward(self, x):
        x = self.relu(self.c1(x))
        x = self.s2(x)
        x = self.relu(self.c3(x))
        x = self.s4(x)
        x = self.relu(self.c5(x))
        x = self.relu(self.c6(x))
        x = self.relu(self.c7(x))
        x = self.s8(x)
        x = self.flatten(x)
        x = self.relu(self.f1(x))
        x = self.drop(x)
        x = self.relu(self.f2(x))
        x = self.drop(x)
        x = self.f3(x)
        return x

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlexNet().to(device)
    print(summary(model, input_size=(1, 227, 227)))
