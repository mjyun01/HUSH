import torch 
import torch.nn as nn  
import torch.optim as optim 
from torchvision import transforms, datasets  
from torch.utils.data import DataLoader, random_split
from torchvision import models 
import argparse
from pim_utils_cor_clean import QLinear_COR, Conv2dAsLinear

dataset_path = '/data/ImageNet/'
parser = argparse.ArgumentParser(description='Argparse Tutorial')

parser.add_argument('--cell', type=str, default='R2')
parser.add_argument('--sub', type=int,   default=512)
parser.add_argument('--ADC',     type=float, default=32)
parser.add_argument('--mode',     type=str, default='cor')

args    = parser.parse_args()

dataset_path = '/data/ImageNet/'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pretrained_alexnet = models.alexnet(pretrained=True)

def load_data(data_dir):

    transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize the image to 224x224 pixels
    transforms.ToTensor(),  # Convert the image to a tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize with ImageNet mean and std
    ])

    trainset = datasets.ImageFolder(root=data_dir + 'train', transform=transform)
    testset = datasets.ImageFolder(root=data_dir + 'val', transform=transform)
    print("len testset", len(testset))
    train_size = int(0.8 * len(trainset))
    val_size = len(trainset) - train_size
    train_subset, val_subset = random_split(trainset, [train_size, val_size])

    trainloader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=4)
    valloader = DataLoader(val_subset, batch_size=128, shuffle=False, num_workers=4)
    testloader = torch.utils.data.DataLoader(testset, batch_size=384, shuffle=False, num_workers=3)

    return trainloader, valloader, testloader

def test_accuracy(net, data_dir):
    file_path = './results/AlexNet.txt' 
    _, _, testloader = load_data(data_dir)
    correct = 0
    total = 0
    print("====================================================")
    print("cell information") 
    print("mode is", args.mode)
    print("cell type", args.cell)
    print("subArray", args.sub)
    print("ADC precision", args.ADC)
    print("====================================================")
    with torch.no_grad():
        for data in testloader: 
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item() 
            print("current score for epoch", total, "is", correct/total)

    with open(file_path, 'a') as f:
        f.write("================cell information================\n") 
        f.write("mode is " + args.mode + "\n") 
        f.write("cell type " + args.cell + "\n") 
        f.write("subArray " + str(args.sub) + "\n") 
        f.write("ADC precision " + str(args.ADC) + "\n") 
        f.write("current score for data " + str(total) + " is " + str(correct/total) + "\n") 
        f.write("================inference done================\n") 
    f.close()
    print("====================================================")
    print("cell information") 
    print("mode is", args.mode)
    print("cell type", args.cell)
    print("subArray", args.sub)
    print("ADC precision", args.ADC)
    print("current score for data", total, "is", correct/total)
    print("====================================================")
    return correct / total

class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            Conv2dAsLinear(64, 192, kernel_size=5, padding=2,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            Conv2dAsLinear(192, 384, kernel_size=3, padding=1,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode),
            nn.ReLU(inplace=True),
            Conv2dAsLinear(384, 256, kernel_size=3, padding=1,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode),
            nn.ReLU(inplace=True),
            Conv2dAsLinear(256, 256, kernel_size=3, padding=1,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            QLinear_COR(256 * 6 * 6, 4096,
                        subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            QLinear_COR(4096, 4096,
                        subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode),
            nn.ReLU(inplace=True),
            QLinear_COR(4096, num_classes,
                        subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

alexnet = AlexNet(num_classes=1000).to(device)
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    alexnet = nn.DataParallel(alexnet)

pretrained_dict = pretrained_alexnet.state_dict()
custom_dict = alexnet.module.state_dict() if isinstance(alexnet, nn.DataParallel) else alexnet.state_dict()

alexnet.eval()
for name, param in pretrained_dict.items(): 
    if name in custom_dict:
        if param.shape == custom_dict[name].shape:
            custom_dict[name].copy_(param)
        else:
            print(f"Shape mismatch for layer {name}: {param.shape} vs {custom_dict[name].shape}")
    else : 
        print(name)
        print("no layer in custom dict", name )

if isinstance(alexnet, nn.DataParallel):
    alexnet.module.load_state_dict(custom_dict)
else:
    alexnet.load_state_dict(custom_dict)

for name, module in alexnet.named_modules() : 
    if isinstance(module, Conv2dAsLinear) : 
        module.initialize_weight() 

test_acc = test_accuracy(alexnet, dataset_path) 
