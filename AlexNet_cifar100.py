import os 
import torch 
import torch.nn as nn  
import torch.optim as optim 
import torch.nn.functional as F  
from PIL import Image
from torchvision import transforms, datasets  
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models 
from torch.optim.lr_scheduler import _LRScheduler

dataset_path = '/data/cifar-100-python/'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pretrained_alexnet = models.alexnet(pretrained=True)
 

def load_data(data_dir):

    cifar100_transform = transforms.Compose([
        #transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], 
                             std=[0.2675, 0.2565, 0.2761])
    ])

    trainset = datasets.CIFAR100(root="./data/", train=True, download=True, transform=cifar100_transform)
    testset = datasets.CIFAR100(root="./data/",  train=False, download=True , transform=cifar100_transform)
    print("len testset", len(testset))
    train_size = int(0.8 * len(trainset))
    val_size = len(trainset) - train_size
    train_subset, val_subset = random_split(trainset, [train_size, val_size])

    trainloader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=4)
    valloader = DataLoader(val_subset, batch_size=4096, shuffle=False, num_workers=4)
    testloader = torch.utils.data.DataLoader(testset, batch_size=4096, shuffle=False, num_workers=4)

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
 
    return correct / total

class AlexNet(nn.Module):
    def __init__(self, num_classes=100):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 192, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout( ),
            nn.Linear(256, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout( ),
            nn.Linear(4096, 4096 ),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes ),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class WarmUpLR(_LRScheduler):
    def __init__(self, optimizer, total_iters, last_epoch=-1):

        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [base_lr * self.last_epoch / (self.total_iters + 1e-8) for base_lr in self.base_lrs]
    
def train(net, data_dir):
     
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60,120, 160], gamma=0.2)
    warmup_scheduler = WarmUpLR(optimizer, iter_per_epoch * args.warm) 

    trainloader, valloader, _ = load_data(data_dir)

    for epoch in range(150):
        net.train()
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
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
    torch.save(net.state_dict(), '/home/mjyun/PIM/cifar100.pt')


alexnet = AlexNet(num_classes=100).to(device)
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    alexnet = nn.DataParallel(alexnet)

'''pretrained_dict = pretrained_alexnet.state_dict()
custom_dict = alexnet.module.state_dict() if isinstance(alexnet, nn.DataParallel) else alexnet.state_dict()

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
    alexnet.load_state_dict(custom_dict)'''

train(alexnet, dataset_path) 
#alexnet.eval()
#test_acc = test_accuracy(alexnet, dataset_path)
#print("Best trial test set accuracy: {}".format(test_acc))
#torch.save(alexnet.state_dict(), "/home/mjyun/PIM/cifar100.pt'")


