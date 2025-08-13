import torch 
import torch.nn as nn  
import torch.optim as optim 
from torchvision import transforms, datasets  
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import _LRScheduler
from pim_utils_cor_clean import QLinear_COR, Conv2dAsLinear
import argparse

parser = argparse.ArgumentParser(description='Argparse Tutorial')

parser.add_argument('--cell', type=str, default='I2')
parser.add_argument('--sub', type=int,   default=512)
parser.add_argument('--ADC', type=float, default=20)
parser.add_argument('--mode', type=str, default='err')
args    = parser.parse_args()

dataset_path = '/data/cifar-100-python/'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#pretrained_resnet = models.resnet18( weights=ResNet18_Weights.DEFAULT )

def test_accuracy(net, data_dir):
    file_path = './results/ResNet_cifar100.txt' 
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
 
def load_data(data_dir):

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], 
                             std=[0.2675, 0.2565, 0.2761])
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], 
                             std=[0.2675, 0.2565, 0.2761])
    ])
    trainset = datasets.CIFAR100(root="./data/", train=True, download=True, transform=train_transform)
    testset = datasets.CIFAR100(root="./data/",  train=False, download=True , transform=test_transform)
    print("len testset", len(testset))
    train_size = int(0.8 * len(trainset))
    val_size = len(trainset) - train_size
    train_subset, val_subset = random_split(trainset, [train_size, val_size])

    trainloader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=4)
    valloader = DataLoader(val_subset, batch_size=4096, shuffle=False, num_workers=4)
    testloader = torch.utils.data.DataLoader(testset, batch_size=1024, shuffle=False, num_workers=4)

    return trainloader, valloader, testloader

class BasicBlock(nn.Module):

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
        super().__init__()

        #residual function
        self.residual_function = nn.Sequential(
            Conv2dAsLinear(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            Conv2dAsLinear(out_channels, out_channels * BasicBlock.expansion, kernel_size=3, padding=1, bias=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode),
            nn.BatchNorm2d(out_channels * BasicBlock.expansion)
        )

        #shortcut
        self.shortcut = nn.Sequential()

        #the shortcut output dimension is not the same with residual function
        #use 1*1 convolution to match the dimension
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                Conv2dAsLinear(in_channels, out_channels * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False
                               , subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode ),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))

class BottleNeck(nn.Module):
    """Residual block for resnet over 50 layers

    """
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
        super().__init__()
        self.residual_function = nn.Sequential(
            Conv2dAsLinear(in_channels, out_channels, kernel_size=1, bias=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            Conv2dAsLinear(out_channels, out_channels, stride=stride, kernel_size=3, padding=1, bias=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            Conv2dAsLinear(out_channels, out_channels * BottleNeck.expansion, kernel_size=1, bias=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=modee),
            nn.BatchNorm2d(out_channels * BottleNeck.expansion),
        )

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels * BottleNeck.expansion:
            self.shortcut = nn.Sequential(
                Conv2dAsLinear(in_channels, out_channels * BottleNeck.expansion, stride=stride, kernel_size=1, bias=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode),
                nn.BatchNorm2d(out_channels * BottleNeck.expansion)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))

class ResNet(nn.Module):

    def __init__(self, block, num_block, num_classes=100, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
        super().__init__()

        self.in_channels = 64

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True))
        self.conv2_x = self._make_layer(block, 64, num_block[0], 1, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.conv3_x = self._make_layer(block, 128, num_block[1], 2, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.conv4_x = self._make_layer(block, 256, num_block[2], 2, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.conv5_x = self._make_layer(block, 512, num_block[3], 2, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = QLinear_COR(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
  
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):
        output = self.conv1(x)
        output = self.conv2_x(output)
        output = self.conv3_x(output)
        output = self.conv4_x(output)
        output = self.conv5_x(output)
        output = self.avg_pool(output)
        output = output.view(output.size(0), -1)
        output = self.fc(output)

        return output

def resnet18():
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=100, subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode)

resnet = resnet18().to(device)
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    resnet = nn.DataParallel(resnet)

pretrained_dict = torch.load('./resnet18_cifar100.pth')
custom_dict = resnet.module.state_dict() if isinstance(resnet, nn.DataParallel) else resnet.state_dict()
for name, param in pretrained_dict.items():
    if name in custom_dict:
        if param.shape == custom_dict[name].shape:
            custom_dict[name].copy_(param)
        else:
            print(f"Shape mismatch for layer {name}: {param.shape} vs {custom_dict[name].shape}")
    else:
        print(f"Skipping layer {name} as it is not found in custom dict")

if isinstance(resnet, nn.DataParallel):
    resnet.module.load_state_dict(custom_dict)
else:
    resnet.load_state_dict(custom_dict)

for name, module in resnet.named_modules() : 
    if isinstance(module, Conv2dAsLinear) : 
        module.initialize_weight() 
'''if isinstance(resnet, nn.DataParallel):
    resnet.module.load_state_dict(torch.load('./resnet18_cifar100.pth'))
else:
    resnet.load_state_dict(torch.load('./resnet18_cifar100.pth'))
for name, module in resnet.named_modules() : 
    if isinstance(module, Conv2dAsLinear) : 
        module.initialize_weight() 

print("model load done")
#train(resnet, dataset_path)'''
test_acc = test_accuracy(resnet, dataset_path)
print("Best trial test set accuracy: {}".format(test_acc))

#train(dataset_path)


