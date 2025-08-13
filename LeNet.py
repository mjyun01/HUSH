
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.optim as optim
import torchvision
import numpy as np
from torchvision import transforms
from utils_dy import Conv2dAsLinear 
from pim_utils_train import QConv_Train, QLinear_Train
import os
torch.autograd.set_detect_anomaly(True)

class LeNet_5(nn.Module):
    def __init__(self):
        super(LeNet_5,self).__init__()
        self.c1 = QConv_Train(1,6,5)
        self.maxpool1 = nn.MaxPool2d(2)
        self.c2 = QConv_Train(6,16,5)
        self.maxpool2 = nn.MaxPool2d(2)
        self.c3 = QConv_Train(16,120,5)
        self.n1 = QLinear_Train(120,84)
        self.relu = nn.ReLU()
        self.n2 = QLinear_Train(84,10)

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
dataset_1_loader = DataLoader(dataset_1, batch_size=BATCH_SIZE, shuffle=True,drop_last=True)
dataset_2_loader = DataLoader(dataset_2, batch_size=BATCH_SIZE, shuffle=True,drop_last=True)

LOAD = True
LEARNING_RATE = 0.001
SEED = 5718
torch.manual_seed(SEED)
if device == 'cuda':
    torch.cuda.manual_seed_all(SEED)
model = LeNet_5().to(device)

model.zero_grad()
loss_function = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(),lr=LEARNING_RATE)
TOTAL_BATCH = len(dataset_1_loader)
EPOCHS = 120
loss_list = []
accuracy_list = []
epoch = 0

PATH = os.path.join("pretrained_model.pt")
if LOAD:
    check = torch.load(PATH)
    model.load_state_dict(check["model"])
    epoch = check["epoch"]
    accuracy_list = check["accuracy list"]
    loss_list = check["loss list"]
    optimizer.load_state_dict(check["optimizer"])
  

while epoch < EPOCHS:
    cost = 0
    for image, label in dataset_1_loader:  
        optimizer.zero_grad()
        predicted = model.forward(image.to(device) ) 
 
        loss = loss_function(predicted, label.to(device))
        loss.backward()
        optimizer.step() 
        cost+=loss 
    with torch.no_grad():
        total = 0
        correct = 0
        for image, label in dataset_2_loader:
            out = model(image.to(device))
            _,predict = torch.max(out.data, 1)
            total += label.size(0)
            correct += (predict==label.to(device)).sum() 
            
    average_cost = cost/TOTAL_BATCH
    accuracy = 100*correct/total
    if(accuracy > accuracy_list[-1]) : 
        torch.save({"epoch":epoch,"loss list":loss_list,"accuracy list":accuracy_list,"model":model.state_dict(),"optimizer":optimizer.state_dict()}, './model_weight/LeNet_4b_2_UF.pt')
    loss_list.append(average_cost.cpu().detach().numpy())
    accuracy_list.append(accuracy.cpu())
    epoch+=1
    print("epoch : {} | loss : {:.6f}" .format(epoch, average_cost))
    print("Accuracy : {:.2f}".format(accuracy))
    print("---------------------")

    


 