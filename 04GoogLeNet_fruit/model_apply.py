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
                                         transforms.Normalize(mean=[0.22890999, 0.1963964, 0.14335695],
                                                              std=[0.09950233, 0.07996743, 0.06593084])
                                         ])
    image = Image.open("grape_apply.png").convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # [1,3,224,224]
    image = image.to(device)

    model.eval()
    with torch.no_grad():
        output = model(image)  # [1,2,3,4,5]
        pred = output.argmax(dim=1)  # 张量([0,1,2,3,4])

    classes = ['apple', "banana", "grape", "orange", "pear"]
    print(classes[pred.item()])