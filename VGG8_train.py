import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np
from torchvision import transforms
from pim_utils_train import QConv_Train, QLinear_Train
import os
import argparse
import warnings

warnings.filterwarnings('ignore')
USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")


PATH = '/home/mjyun/Neuro/Inference_pytorch/log/VGG8.pth'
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
        self.c1 = QConv_Train(3,128,3, padding=1)
        self.maxpool1 = nn.MaxPool2d(2)
        self.c2 = QConv_Train(128,128,3,padding=1)
        self.maxpool2 = nn.MaxPool2d(2)
        self.c3 = QConv_Train(128,256,3,padding=1)
        self.c4 = QConv_Train(256,256,3,padding=1)
        self.c5 = QConv_Train(256,512,3,padding=1)
        self.c6 = QConv_Train(512,512,3,padding=1)

        self.n1 = QLinear_Train(8192,1024)
        self.n2 = QLinear_Train(1024,10)
        self.relu = nn.ReLU() 
        self.sigmoid = nn.Sigmoid()
        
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
custom_dict = model.state_dict()

for name, param in check.items(): 
    for name in custom_dict : 
        if param.shape == custom_dict[name].shape:
            custom_dict[name].copy_(param)
model.load_state_dict(custom_dict)
optimizer = optim.SGD(model.parameters(), lr=0.001)
loss_function = nn.CrossEntropyLoss()
epoch = 0 
max_acc = 0

while epoch < 20:
    cost = 0
    for image, label in train_loader:  
        optimizer.zero_grad()
        predicted = model.forward(image.to(device) )  
        loss = loss_function(predicted, label.to(device)) 
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step() 
        cost+=loss 
    with torch.no_grad():
        total = 0
        correct = 0
        for image, label in test_loader:
            out = model(image.to(device))
            _,predict = torch.max(out.data, 1)
            total += label.size(0)
            correct += (predict==label.to(device)).sum() 
            
    average_cost = cost/BATCH_SIZE
    accuracy = 100*correct/total
    if(accuracy > max_acc) : 
        max_acc = accuracy
        torch.save(model.state_dict(), './model_weight/VGG_PCRAM_2b.pt')

    epoch+=1
    print("epoch : {} | loss : {:.6f}" .format(epoch, average_cost))
    print("Accuracy : {:.2f}".format(accuracy))
    print("---------------------")