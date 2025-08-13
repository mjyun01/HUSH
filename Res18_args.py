import torch 
import torch.nn as nn  
from torchvision import models 
from torchvision.models import ResNet18_Weights
from pim_utils_cor_clean import QLinear_COR, Conv2dAsLinear
from utils_dy import test_accuracy
import argparse
from torchvision import transforms, datasets  
from torch.utils.data import DataLoader, random_split
import argparse

parser = argparse.ArgumentParser(description='Argparse Tutorial')

parser.add_argument('--cell', type=str, default='I2')
parser.add_argument('--sub', type=int,   default=64)
parser.add_argument('--ADC', type=float, default=20)
parser.add_argument('--mode', type=str, default='err')
args    = parser.parse_args()
dataset_path = '/data/ImageNet/'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pretrained_resnet = models.resnet18( weights=ResNet18_Weights.DEFAULT )
data_transform = ResNet18_Weights.DEFAULT.transforms()

def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
    
    return Conv2dAsLinear(in_planes, out_planes, kernel_size=3, stride=stride, padding=dilation, groups=groups, bias=False, dilation=dilation, 
                           subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)


def conv1x1(in_planes, out_planes, stride=1, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
    return Conv2dAsLinear(in_planes, out_planes, kernel_size=1, stride=stride, bias=False, 
                           subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)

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
    file_path = './results/ResNet.txt' 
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

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self.conv1 = conv3x3(inplanes, planes, stride, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode) 
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):

    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        self.conv1 = conv1x1(inplanes, width, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nn.Module):

    def __init__(self, block, num_classes=1000,  groups=1, width_per_group=64, norm_layer=None, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1

        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False) 

        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, 2, stride=2, dilate=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.layer2 = self._make_layer(block, 128, 2, stride=2, dilate=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.layer3 = self._make_layer(block, 256, 2, stride=2, dilate=False, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.layer4 = self._make_layer(block, 512, 2, stride=2, dilate=False,subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = QLinear_COR(512 * block.expansion, num_classes,subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False, subArray=512, ADCprecision=15, cell_type='F4', mode='cor'):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation, norm_layer, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer, subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode))

        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.conv1(x)
 
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


resnet = ResNet(BasicBlock, subArray=args.sub, ADCprecision=args.ADC, cell_type=args.cell, mode=args.mode).to(device)
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    resnet = nn.DataParallel(resnet)

pretrained_dict = pretrained_resnet.state_dict()
custom_dict = resnet.module.state_dict() if isinstance(resnet, nn.DataParallel) else resnet.state_dict()

resnet.eval()
for name, param in pretrained_dict.items(): 
    if name in custom_dict:
        if param.shape == custom_dict[name].shape:
            custom_dict[name].copy_(param)
        else:
            print(f"Shape mismatch for layer {name}: {param.shape} vs {custom_dict[name].shape}")
    else : 
        print(name)
        print("no layer in custom dict", name )

if isinstance(resnet, nn.DataParallel):
    resnet.module.load_state_dict(custom_dict)
else:
    resnet.load_state_dict(custom_dict)

for name, module in resnet.named_modules() : 
    if isinstance(module, Conv2dAsLinear) : 
        module.initialize_weight() 

print("model load done")
test_acc = test_accuracy(resnet, dataset_path) 


