import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
import matplotlib
import os
if not os.environ.get("DISPLAY"): matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch import nn
import time
import copy
import pandas as pd
import torch.utils.data as Data
from model import ResNet, BasicBlock


def train_val_data_process():
    TRAIN_DIR = "./data/train"
    # 定义处理数据集的方法变量
    train_transform = transforms.Compose([transforms.Resize((224, 224)),
                                          transforms.ToTensor(),
                                          transforms.Normalize(mean=[0.17263502, 0.15147281, 0.14267276],
                                                               std=[0.07360361, 0.06215812, 0.05929757])
                                          ])
    train_dataset = ImageFolder(TRAIN_DIR, transform=train_transform)

    train_data, val_data = Data.random_split(
        train_dataset,
        [round(0.8*len(train_dataset)), round(0.2*len(train_dataset))]
    )
    train_loader = Data.DataLoader(
        dataset=train_data,
        batch_size=256,
        shuffle=True,
        num_workers=3
    )
    val_loader = Data.DataLoader(
        dataset=val_data,
        batch_size=256,
        shuffle=False,
        num_workers=3
    )
    return train_loader, val_loader

def train_model_process(model, train_loader, val_loader, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    model = model.to(device)

    # ⑥ 记录用的容器
    train_loss_all, train_acc_all, val_loss_all, val_acc_all = [], [], [], []
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())  # 先存一份初始参数，防止一轮都没提升
    since = time.time()

    for epoch in range(num_epochs):
        # ----- 训练 -----
        model.train()
        train_loss, train_corrects, train_num = 0.0, 0, 0
        for step, (b_x, b_y) in enumerate(train_loader):
            b_x, b_y = b_x.to(device), b_y.to(device)
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            loss = criterion(output, b_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * b_x.size(0)
            train_corrects += torch.sum(pre_lab == b_y)
            train_num += b_x.size(0)

        # ----- 验证 -----
        model.eval()
        val_loss, val_corrects, val_num = 0.0, 0, 0
        with torch.no_grad():
            for step, (b_x, b_y) in enumerate(val_loader):
                b_x, b_y = b_x.to(device), b_y.to(device)
                output = model(b_x)
                pre_lab = torch.argmax(output, dim=1)
                loss = criterion(output, b_y)
                val_loss += loss.item() * b_x.size(0)
                val_corrects += torch.sum(pre_lab == b_y)
                val_num += b_x.size(0)

        train_loss_all.append(train_loss / train_num)
        train_acc_all.append(train_corrects.double().item() / train_num)
        val_loss_all.append(val_loss / val_num)
        val_acc_all.append(val_corrects.double().item() / val_num)

        if val_acc_all[-1] > best_acc:
            best_acc = val_acc_all[-1]
            best_model_wts = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch + 1:2d}/{num_epochs} | "
              f"train_loss: {train_loss_all[-1]:.4f} | "
              f"train_acc: {train_acc_all[-1]:.4f} | "
              f"val_loss: {val_loss_all[-1]:.4f} | "
              f"val_acc: {val_acc_all[-1]:.4f}")

    time_elapsed = time.time() - since
    print(f"训练和验证耗费的时间 {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")

    os.makedirs("./model", exist_ok=True)
    torch.save(best_model_wts, "./model/best_model.pth")

    train_process = pd.DataFrame(data={
        "epoch": range(num_epochs),
        "train_loss_all": train_loss_all,
        "train_acc_all": train_acc_all,
        "val_loss_all": val_loss_all,
        "val_acc_all": val_acc_all,
    })
    return train_process

def plot_loss_acc(train_process):
    """左图 loss、右图 acc；train 红圆点，val 蓝方块。"""
    plt.figure(figsize=(12, 4))
    for i, (t, v, ylab) in enumerate(
            [("train_loss_all", "val_loss_all", "loss"),
            ("train_acc_all", "val_acc_all", "acc")], 1):
        plt.subplot(1, 2, i)
        plt.plot(train_process["epoch"], train_process[t], "ro-", label=f"train_{ylab}")
        plt.plot(train_process["epoch"], train_process[v], "bs-", label=f"val_{ylab}")
        plt.title(f"{ylab}")
        plt.legend()
        plt.xlabel("epoch")
        plt.ylabel(ylab)
    plt.tight_layout()
    os.makedirs("./show", exist_ok=True)
    plt.savefig("./show/loss_acc.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

if __name__ == '__main__':
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=2)
    train_loader, val_loader = train_val_data_process()
    train_process = train_model_process(model, train_loader, val_loader, num_epochs=30)
    plot_loss_acc(train_process)
