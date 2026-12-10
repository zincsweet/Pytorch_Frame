import torch
from torchvision import transforms
from model import ResNet, BasicBlock
from PIL import Image

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=5)
    model.load_state_dict(torch.load("./model/best_model.pth", map_location=device))
    model.to(device)

    transform = transforms.Compose([transforms.Resize((224, 224)),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean=[0.04206815, 0.04280969, 0.04413873],
                                                               std=[0.03315933, 0.034333, 0.03628065])
                                         ])
    image = Image.open("basmati (5).jpg").convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # [1,3,224,224]
    image = image.to(device)

    model.eval()
    with torch.no_grad():
        output = model(image)
        pred = output.argmax(dim=1)

    classes = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']
    print(classes[pred.item()])