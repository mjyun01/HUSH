
import torch 
import torch.nn as nn  
from torchvision import models 
from torchvision.models import MobileNet_V2_Weights
from utils_dy import test_accuracy, Conv2dAsLinearGroup, Conv2dAsLinear

dataset_path = '/data/ImageNet/'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pretrained_mobilenet = models.mobilenet_v2( MobileNet_V2_Weights.DEFAULT )
data_transform = MobileNet_V2_Weights.DEFAULT.transforms()

def _make_divisible(v, divisor, min_value=None):

    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1, norm_layer=None):
        padding = (kernel_size - 1) // 2
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
            
        super(ConvBNReLU, self).__init__(
            Conv2dAsLinearGroup(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False),
            norm_layer(out_planes),
            nn.ReLU6(inplace=True)
        ) 


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, norm_layer=None):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            # pw
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1, norm_layer=norm_layer))
        layers.extend([
            # dw
            ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim, norm_layer=norm_layer),
            # pw-linear
            Conv2dAsLinear(hidden_dim, oup, 1, 1, 0, bias=False),
            norm_layer(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(self,
                 num_classes=1000,
                 width_mult=1.0,
                 inverted_residual_setting=None,
                 round_nearest=8,
                 block=None,
                 norm_layer=None):

        super(MobileNetV2, self).__init__()

        if block is None:
            block = InvertedResidual

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        input_channel = 32
        last_channel = 1280

        if inverted_residual_setting is None:
            inverted_residual_setting = [
                # t, c, n, s
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 160, 3, 2],
                [6, 320, 1, 1],
            ]

        input_channel = _make_divisible(input_channel * width_mult, round_nearest)
        self.last_channel = _make_divisible(last_channel * max(1.0, width_mult), round_nearest)
        features = [ConvBNReLU(3, input_channel, stride=2, norm_layer=norm_layer)]
        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(block(input_channel, output_channel, stride, expand_ratio=t, norm_layer=norm_layer))
                input_channel = output_channel
        features.append(ConvBNReLU(input_channel, self.last_channel, kernel_size=1, norm_layer=norm_layer))
        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.last_channel, num_classes),
        )

    def forward(self, x):
        #print("custom!")
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1).reshape(x.shape[0], -1)
        x = self.classifier(x)
        #print("one done")
        return x

mobilenet = MobileNetV2().to(device)

if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    mobilenet = nn.DataParallel(mobilenet)

pretrained_dict = pretrained_mobilenet.state_dict()
custom_dict = mobilenet.module.state_dict() if isinstance(mobilenet, nn.DataParallel) else mobilenet.state_dict()


mobilenet.eval()
for name, param in pretrained_dict.items(): 
    if name in custom_dict:
        if param.shape == custom_dict[name].shape:
            custom_dict[name].copy_(param)
        else:
            print(f"Shape mismatch for layer {name}: {param.shape} vs {custom_dict[name].shape}")
    else : 
        print("no layer in custom dict", name )


if isinstance(mobilenet, nn.DataParallel):
    mobilenet.module.load_state_dict(custom_dict)
else:
    mobilenet.load_state_dict(custom_dict)

for name, module in mobilenet.named_modules() : 
    if isinstance(module, Conv2dAsLinear) :  
        module.initialize_weight() 
    elif isinstance(module, Conv2dAsLinearGroup) :  
        module.initialize_weight() 

test_acc = test_accuracy(mobilenet, dataset_path, data_transform)
print("ImageNet-1k Top-1 Test Accuracy (%): {}".format(test_acc))

#train(dataset_path)


