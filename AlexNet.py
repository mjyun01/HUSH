import os 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch 
import torchvision  
import torch.nn as nn  
import torch.optim as optim 
import torch.nn.functional as F  
from PIL import Image
from torchvision import transforms, datasets  
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models 
from torch.utils.tensorboard import SummaryWriter

#writer = SummaryWriter()

from pim_utils import QLinear_IDEAL, QConv_IDEAL, QConv_BASIC, QLinear_BASIC, QConv_TRAIN, QLinear_Train
from pim_utils_cor import QLinear_COR, QConv_COR
from utils_dy import Conv2dAsLinear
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
    testloader = torch.utils.data.DataLoader(testset, batch_size=512, shuffle=False, num_workers=4)

    return trainloader, valloader, testloader

def test_accuracy(net, data_dir):
    _, _, testloader = load_data(data_dir)
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader: 
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item() 
            print("current score for epoch", total, "is", correct/total)
            #exit()
    return correct / total

class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            Conv2dAsLinear(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            Conv2dAsLinear(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            Conv2dAsLinear(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            Conv2dAsLinear(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            QLinear_COR(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            QLinear_COR(4096, 4096 ),
            nn.ReLU(inplace=True),
            QLinear_COR(4096, num_classes ),
        )

    def forward(self, x):
        #print("cnn")
        x = self.features(x)
        x = torch.flatten(x, 1)
        #print("classifier")
        x = self.classifier(x)
        return x

def train(net, data_dir):
    '''net = AlexNet(num_classes=1000).to(device)

    pretrained_dict = pretrained_alexnet.state_dict()
    custom_dict = net.state_dict()

    for name, param in pretrained_dict.items():
        if name in custom_dict:
            if param.shape == custom_dict[name].shape:
                custom_dict[name].copy_(param)
            else:
                print(f"Shape mismatch for layer {name}: {param.shape} vs {custom_dict[name].shape}")

    net.load_state_dict(custom_dict)
    print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
    print("=============pretrained model loading done ===========")
    print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")

    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)'''

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters())
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10 )

    trainloader, valloader, _ = load_data(data_dir)

    for epoch in range(10):
        net.train()
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            #writer.add_scalar("Loss/train", loss, epoch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()

        net.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        with torch.no_grad():
            for data in valloader:
                images, labels = data
                images, labels = images.to(device), labels.to(device)
                outputs = net(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_loss /= len(valloader)
        val_accuracy = correct / total

        print("epoch", epoch, "val_acc", val_accuracy)
    test_acc = test_accuracy(net, dataset_path)
    print("Best trial test set accuracy: {}".format(test_acc))
    torch.save(net.state_dict(), '/home/mjyun/PIM/')

alexnet = AlexNet(num_classes=1000).to(device)
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    alexnet = nn.DataParallel(alexnet)

pretrained_dict = pretrained_alexnet.state_dict()
custom_dict = alexnet.module.state_dict() if isinstance(alexnet, nn.DataParallel) else alexnet.state_dict()
#train(alexnet, dataset_path) 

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
print("Best trial test set accuracy: {}".format(test_acc))

#train(dataset_path)


