import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np
from torchvision import transforms
from pim_utils_cor_clean import QLinear_COR, Conv2dAsLinear
import os
import argparse
import warnings

warnings.filterwarnings('ignore')
USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")

parser = argparse.ArgumentParser(description='Argparse Tutorial')

parser.add_argument('--cell', type=str, default='R2')
parser.add_argument('--sub', type=int,   default=512)
parser.add_argument('--ADC', type=float, default=20)
parser.add_argument('--mode', type=str, default='err')
parser.add_argument('--path', type=str, default='/home/mjyun/Neuro/Inference_pytorch/log/VGG8.pth')
args    = parser.parse_args()

PATH = args.path
check = torch.load(PATH) 

BATCH_SIZE = 128
train_dataset = datasets.CIFAR10(root="./data/", train=True, download=True, 
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]))
test_dataset = datasets.CIFAR10(root="./data/",  train=False, download=True, 
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]))

train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

class VGG8(nn.Module):
    def __init__(self):
        super(VGG8,self).__init__()
        self.c1 = Conv2dAsLinear(3,128,3, padding=1, 
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        self.maxpool1 = nn.MaxPool2d(2)
        self.c2 = Conv2dAsLinear(128,128,3,padding=1, 
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        self.maxpool2 = nn.MaxPool2d(2)
        self.c3 = Conv2dAsLinear(128,256,3,padding=1, 
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
    
        self.c4 = Conv2dAsLinear(256,256,3,padding=1, 
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)

        self.c5 = Conv2dAsLinear(256,512,3,padding=1, 
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        
        self.c6 = Conv2dAsLinear(512,512,3,padding=1, 
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        
        self.n1 = QLinear_COR(8192,1024,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        self.n2 = QLinear_COR(1024,10,
                           subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)
        self.relu = nn.ReLU()

    def forward(self,x):
        x = self.c1(x)
        x = self.relu(x)
        x = self.c2(x)
        x = self.relu(x)
        x = self.maxpool2(x)
        x = self.c3(x)
        x = self.relu(x)
        x = self.c4(x)
        x = self.relu(x)
        x = self.maxpool2(x)
        x = self.c5(x)
        x = self.relu(x)
        x = self.c6(x)
        x = self.relu(x)
        x = self.maxpool2(x)
        x = torch.flatten(x,1)
        x = self.n1(x)
        x = self.relu(x)
        x = self.n2(x) 
        return x

model = VGG8().to(device)
custom_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()

for name, param in check.items(): 
    for name in custom_dict : 
        if param.shape == custom_dict[name].shape:
            custom_dict[name].copy_(param)
            #print(name, param.shape)
model.eval()

if isinstance(model, nn.DataParallel):
    model.module.load_state_dict(custom_dict)
else:
    model.load_state_dict(custom_dict)

for name, module in model.named_modules() : 
    if isinstance(module, Conv2dAsLinear) : 
        module.initialize_weight() 

correct = 0
total = 0
print("len testset", len(test_dataset))

file_path = './results/VGG8_k16.txt' 

with torch.no_grad():
    print("====================================================")
    print("cell information") 
    print("mode is", args.mode)
    print("cell type", args.cell)
    print("subArray", args.sub)
    print("ADC precision", args.ADC)
    for data in test_loader:
        images, labels = data
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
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
        f.write("path" + str(args.path) + "\n") 
        f.write("================inference done================\n") 
    f.close()
    print("====================================================")
    print("cell information") 
    print("mode is", args.mode)
    print("cell type", args.cell)
    print("subArray", args.sub)
    print("ADC precision", args.ADC)
    print("current score for data", total, "is", correct/total)
    print("path is", args.path)
    print("====================================================")
      