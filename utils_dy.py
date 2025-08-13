import torch 
import torch.nn as nn 
from torchvision import transforms, datasets  
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F
from pim_utils import QConv_BASIC, QLinear_BASIC 
from pim_utils_cor import QLinear_COR, QConv_COR 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Conv2dAsLinear(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(Conv2dAsLinear, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.unfold = nn.Unfold(kernel_size=self.kernel_size, stride=self.stride, padding=self.padding, dilation=self.dilation)
        
        self.in_features = in_channels * kernel_size * kernel_size
        self.out_features = out_channels
        
        self.linear = QLinear_COR(in_features=self.in_features, out_features=self.out_features)


    def initialize_weight(self) : 
        self.linear.weight = nn.Parameter(self.weight.view(self.out_features, self.in_features)) 
        print("Conv to Linear initialized!!")

    def forward(self, x):
        B, C_in, H, W = x.shape 
        H_out = (H + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        W_out = (W + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1 

        x_unf = self.unfold(x)   
        
        x_unf = x_unf.transpose(1, 2)   
        x_linear = self.linear(x_unf)  
        
        x_linear = x_linear.transpose(1, 2)  
        
        x_fold = x_linear.view(B, self.out_features, H_out, W_out)
        return x_fold


class Conv2dAsLinearGroup(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super(Conv2dAsLinearGroup, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.unfold = nn.Unfold(kernel_size=self.kernel_size, stride=self.stride, padding=self.padding, dilation=self.dilation)
        
        self.in_features = in_channels * kernel_size * kernel_size  // groups
        self.out_features = out_channels // groups
        self.groups = groups

        # Initialize a single Linear layer
        self.linear = nn.Linear(self.in_features , self.out_features * self.groups, bias=bias)

    def initialize_weight(self):
        weight = self.weight.data.contiguous()
        self.linear.weight = nn.Parameter(weight.view(self.out_features, -1)) 
        if self.bias is not None : 
            self.linear.bias = nn.Parameter(self.bias)
        print("Group Conv to Linear initialized!!")

    def forward(self, x):
        B, C_in, H, W = x.shape
        H_out = (H + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        W_out = (W + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1

        x_unf = self.unfold(x)
        x_unf = x_unf.view(B, self.groups, self.in_features, -1) 
        
        x_out = [] 
        for i in range (self.groups) : 
            x_group = x_unf[:, i, :, :].transpose(1,2)  

            tmp_weight = self.weight.data[i*self.out_features:(i+1)*self.out_features, :, :, :].view(self.out_features, -1)
            x_group = F.linear ( x_group, tmp_weight, bias = self.bias )
            x_out.append(x_group.transpose(1,2))  

        x_out = torch.cat(x_out, dim=1) 
        x_out = x_out.view(B, self.out_features * self.groups, H_out, W_out)
        return x_out
    

def load_data(data_dir, data_transformer):


    trainset = datasets.ImageFolder(root=data_dir + 'train', transform=data_transformer)
    testset = datasets.ImageFolder(root=data_dir + 'val', transform=data_transformer)
    print("len testset", len(testset))
    cal_size = int(0.1 * len(trainset))
    print("len calib dataset", cal_size)
    train_size = len(trainset) - cal_size
    train_subset, calib_subset = random_split(trainset, [train_size, cal_size])

    trainloader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=1)
    calibloader = DataLoader(calib_subset, batch_size=128, shuffle=False, num_workers=1)
    testloader = DataLoader(testset, batch_size=128, shuffle=False, num_workers=1)

    return trainloader, calibloader, testloader

def test_accuracy(net, data_dir, data_transform):
    net.eval()
    _, _, testloader = load_data(data_dir, data_transform)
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
            print(correct/total)
    
    return correct / total

def one_hot_encoding(label) : 
    

    one_hot_label = F.one_hot(label, num_classes=10)
    

    return one_hot_label 