import torch
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from model import ResNet, BasicBlock


def test_data_process():
    test_data = FashionMNIST(
        root="./data",
        train=False,          # ① 官方那 1 万张测试集
        transform=transforms.Compose([transforms.Resize(size=224),
                                      transforms.ToTensor()]),
        download=True,
    )
    test_dataloader = Data.DataLoader(
        dataset=test_data,
        batch_size=1,         # ② 逐张推理用 1；批量算指标用 32
        shuffle=False,        # 测试集不打乱，打印顺序才对得上
        num_workers=0,
    )
    return test_dataloader

def test_model_process(model, test_dataloader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    test_corrects = 0.0
    test_num = 0
    with torch.no_grad():
        for test_x, test_y in test_dataloader:
            test_x = test_x.to(device)
            test_y = test_y.to(device)
            output = model(test_x)
            pre_lab = torch.argmax(output, dim=1)
            test_corrects += torch.sum(pre_lab == test_y)
            test_num += test_x.size(0)

    test_acc = test_corrects.double().item() / test_num
    print(f"测试集上的准确率为 {test_acc * 100:.2f}%")
    return test_acc

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=10)
    model.load_state_dict(torch.load("./model/best_model.pth", map_location=device))
    test_dataloader = test_data_process()
    test_acc = test_model_process(model, test_dataloader)