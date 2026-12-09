import torch
from torchvision import transforms
from model import ResNet, BasicBlock
from PIL import Image

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=2)
    model.load_state_dict(torch.load("./model/best_model.pth", map_location=device))
    model.to(device)

    transform = transforms.Compose([transforms.Resize((224, 224)),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean=[0.17263502, 0.15147281, 0.14267276],
                                                               std=[0.07360361, 0.06215812, 0.05929757])
                                         ])
    image = Image.open("unmask_apply.png").convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # [1,3,224,224]
    image = image.to(device)

    model.eval()
    with torch.no_grad():
        output = model(image)
        pred = output.argmax(dim=1)

    classes = ['mask', 'unmask']
    print(classes[pred.item()])