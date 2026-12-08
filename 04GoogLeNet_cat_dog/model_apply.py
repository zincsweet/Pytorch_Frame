import torch
from torchvision import transforms
from model import GoogLeNet
from PIL import Image

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GoogLeNet()
    model.load_state_dict(torch.load("./model/best_model.pth", map_location=device))
    model.to(device)


    transform = transforms.Compose([transforms.Resize((224, 224)),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean=[0.162, 0.151, 0.138], std=[0.058, 0.052, 0.047])
                                    ])
    image = Image.open("dog_apply.png").convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # [1,3,224,224]
    image = image.to(device)

    model.eval()
    with torch.no_grad():
        output = model(image)  # [1,2]
        pred = output.argmax(dim=1)  # 张量([0 或 1])

    classes = ["cat", "dog"]
    print(classes[pred.item()])