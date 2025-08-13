
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np
from torchvision import transforms
from pim_utils_cor_row import QLinear_COR, Conv2dAsLinear
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

torch.autograd.set_detect_anomaly(True)

parser = argparse.ArgumentParser(description='Argparse Tutorial')

parser.add_argument('--cell', type=str, default='R2')
parser.add_argument('--sub', type=int,   default=512)
parser.add_argument('--ADC', type=float, default=20)
parser.add_argument('--mode', type=str, default='err')
parser.add_argument('--path', type=str, default='./pretrained_model.pt')

args    = parser.parse_args()


class LeNet_5(nn.Module):
    def __init__(self):
        super(LeNet_5,self).__init__()
        self.c1 = Conv2dAsLinear(1,6,5,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        self.maxpool1 = nn.MaxPool2d(2)
        self.c2 = Conv2dAsLinear(6,16,5,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        self.maxpool2 = nn.MaxPool2d(2)
        self.c3 = Conv2dAsLinear(16,120,5,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        self.n1 = QLinear_COR(120,84,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        self.relu = nn.ReLU()
        self.n2 = QLinear_COR(84,10,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)

    def forward(self,x):
        x = self.c1(x)
        x = self.relu(x)
        x = self.maxpool1(x)
        x = self.c2(x)
        x = self.relu(x)
        x = self.maxpool2(x)
        x = self.c3(x)
        x = self.relu(x)
        x = torch.flatten(x,1)
        x = self.n1(x)
        x = self.relu(x)
        x = self.n2(x) 
        return x

USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")

DOWNLOAD_ROOT = os.path.join(os.pardir,"MNIST_data")

dataset_1 = datasets.MNIST(root=DOWNLOAD_ROOT,train=True,transform=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor()]),download=True)
dataset_2 = datasets.MNIST(root=DOWNLOAD_ROOT,train=False,transform=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor()]),download=True)

BATCH_SIZE = 128
train_loader = DataLoader(dataset_1, batch_size=BATCH_SIZE, shuffle=True,drop_last=True)
test_loader = DataLoader(dataset_2, batch_size=BATCH_SIZE, shuffle=True,drop_last=True)

LOAD = True
LEARNING_RATE = 0.001
SEED = 5718
torch.manual_seed(SEED)
if device == 'cuda':
    torch.cuda.manual_seed_all(SEED)
model = LeNet_5().to(device)

PATH = os.path.join(args.path)
check = torch.load(PATH)
#model.load_state_dict(check["model"])
custom_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
model.eval()

for name, param in check["model"].items(): 
    if name in custom_dict:
        if param.shape == custom_dict[name].shape:
            custom_dict[name].copy_(param)
        else:
            print(f"Shape mismatch for layer {name}: {param.shape} vs {custom_dict[name].shape}")
    else : 
        print(name)
        print("no layer in custom dict", name )

if isinstance(model, nn.DataParallel):
    model.module.load_state_dict(custom_dict)
else:
    model.load_state_dict(custom_dict)

for name, module in model.named_modules() : 
    if isinstance(module, Conv2dAsLinear) : 
        module.initialize_weight() 

correct = 0
total = 0

file_path = './results/LeNet_k16.txt' 

with torch.no_grad():
    for data in test_loader:
        images, labels = data
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    with open(file_path, 'a') as f:
        f.write("================cell information================\n") 
        f.write("mode is " + args.mode + "\n") 
        f.write("cell type " + args.cell + "\n") 
        f.write("subArray " + str(args.sub) + "\n") 
        f.write("ADC precision " + str(args.ADC) + "\n") 
        f.write("current score for data " + str(total) + " is " + str(correct/total) + "\n") 
        f.write("path" + str(args.path) + "\n") 
        f.write("================inference done================\n") 
    f.close()
    print("====================================================")
    print("cell information") 
    print("mode is", args.mode)
    print("path is", args.path)
    print("cell type", args.cell)
    print("subArray", args.sub)
    print("ADC precision", args.ADC)
    print("current score for data", total, "is", correct/total)
    print("====================================================")
 