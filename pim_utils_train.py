import torch
import torch.nn as nn
import random
import torch.nn.functional as F
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class QLinear_Train(nn.Linear):
    def __init__(self, in_features, out_features, wl_input =8, wl_weight=8, cellBit=2):
        super(QLinear_Train, self).__init__(in_features, out_features)
        self.wl_weight = wl_weight
        self.wl_input = wl_input
        self.cellBit = cellBit

        self.conduction = torch.tensor( [0.732824427480916, 1.84351145038167, 3.48091603053435, 5.83969465648854]).to(device)
        self.vari = torch.tensor([0.131679389312975, 0.206106870229007, 0.305343511450382, 0.227099236641222]).to(device)

    def forward(self, input): 
        self.conduction = self.conduction.to(device)
        self.vari = self.vari.to(device)
        bitActivation = int(self.wl_input)
        bitWeight = int(self.wl_weight)
        cellRange = 2**self.cellBit
        dummyP = torch.zeros_like(self.weight)
        linear_bias = self.bias.to(device) 
        upper = self.conduction[-1]
        lower = self.conduction[0]

        sa = (2**bitActivation-1)/(2 * torch.max(torch.abs(input))) 
        sw = (2**bitWeight-1)/(2 * torch.max(torch.abs(self.weight))) 

        input = input * sa
        weight = self.weight * sw 
        
        inputQ = torch.clip( torch.round(input),  -1*2**(bitActivation-1) , 2**(bitActivation-1)-1  ).to(device)
        weightQ = torch.clip( torch.round(weight), -1*2**(bitWeight-1) , 2**(bitWeight-1)-1  ).to(device) 
        
        '''unfav_min = -96
        unfav_max = -33
        unfav_mean = (unfav_min + unfav_max) /2 

        weightQ = torch.where( (weightQ >= unfav_min ) &  (weightQ <= unfav_mean ), unfav_min-1 , weightQ )
        weightQ = torch.where( (weightQ <= unfav_max ) &  (weightQ >= unfav_mean ), unfav_max+1 , weightQ )'''
        
        weight = weightQ / ( (2**bitWeight) )  
        weight_C = torch.zeros_like(weight)
        X_decimal = torch.round( (2**bitWeight)*(weight+0.5) ) 
        for k in range (int(bitWeight/self.cellBit)) : 
            scaler = cellRange**k
            if( k==0 ) : 
                dummyP[:,:] = (cellRange/(cellRange-1))*(cellRange-1)*(upper+lower)/2   
            else : 
                dummyP[:,:] = (cellRange-1)*(upper+lower)/2 # (0+3)/2 

            remainder = torch.fmod(X_decimal, cellRange) 
            remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
            remainderQ =  self.conduction[remainder].to(device) 

            for t in range (0, 2**int(self.cellBit)) : 
                Variance_Array = torch.normal(0., torch.full(remainderQ.size(), self.vari[t], device='cuda'))
                remainderQ = torch.where( remainder == t, remainderQ + Variance_Array, remainderQ)
            remainderQ *=(cellRange-1)  
            X_decimal = torch.round((X_decimal-remainder)/(cellRange))
            weight_C += scaler* ( remainderQ - dummyP ) / (upper-lower) 

        output = F.linear(inputQ, weight_C)
        output = output / (sa*sw)  + linear_bias.view(1, -1)

        return output
    
class QConv_Train(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, wl_input =8,wl_weight=8, cellBit=2):
        super(QConv_Train, self).__init__(in_channels, out_channels, kernel_size,stride, padding, dilation, groups)
        self.wl_weight = wl_weight
        self.wl_input = wl_input
        self.cellBit = cellBit

        self.conduction = torch.tensor( [0.732824427480916, 1.84351145038167, 3.48091603053435, 5.83969465648854]).to(device)
        self.vari = torch.tensor([0.131679389312975, 0.206106870229007, 0.305343511450382, 0.227099236641222]).to(device)

    def forward(self, input): 
        self.conduction = self.conduction.to(device)
        self.vari = self.vari.to(device)

        bitActivation = int(self.wl_input)
        bitWeight = int(self.wl_weight)
        cellRange = 2**self.cellBit
        dummyP = torch.zeros_like(self.weight)
        conv_bias = self.bias.to(device)
        upper = self.conduction[-1]
        lower = self.conduction[0]

        sa = (2**bitActivation-1)/(2 * torch.max(torch.abs(input))) 
        sw = (2**bitWeight-1)/(2 * torch.max(torch.abs(self.weight))) 
        input = input * sa
        weight = self.weight * sw 
        
        inputQ = torch.clip( torch.round(input),  -1*2**(bitActivation-1) , 2**(bitActivation-1)-1  ).to(device)
        weightQ = torch.clip( torch.round(weight), -1*2**(bitWeight-1) , 2**(bitWeight-1)-1  ).to(device) 

        '''unfav_min = -96
        unfav_max = -33
        unfav_mean = (unfav_min + unfav_max) /2 

        weightQ = torch.where( (weightQ >= unfav_min ) &  (weightQ <= unfav_mean ), unfav_min-1 , weightQ )
        weightQ = torch.where( (weightQ <= unfav_max ) &  (weightQ >= unfav_mean ), unfav_max+1 , weightQ )'''

        weight = weightQ / ( (2**bitWeight) )  
        weight_C = torch.zeros_like(weight)
        X_decimal = torch.round( (2**bitWeight)*(weight+0.5) ) 
        
        for k in range (int(bitWeight/self.cellBit)) : 
            scaler = cellRange**k
            if( k==0 ) : 
                dummyP[:,:] = (cellRange/(cellRange-1))*(cellRange-1)*(upper+lower)/2   
            else : 
                dummyP[:,:] = (cellRange-1)*(upper+lower)/2 # (0+3)/2 

            remainder = torch.fmod(X_decimal, cellRange) 
            remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
            remainderQ =  self.conduction[remainder].to(device) 

            for t in range (0, 2**int(self.cellBit)) : 
                Variance_Array = torch.normal(0., torch.full(remainderQ.size(), self.vari[t], device='cuda'))
                remainderQ = torch.where( remainder == t, remainderQ + Variance_Array, remainderQ)
            remainderQ *=(cellRange-1)  
            X_decimal = torch.round((X_decimal-remainder)/(cellRange))
            weight_C += scaler* ( remainderQ - dummyP ) / (upper-lower) 
            

        output = F.conv2d(inputQ, weight_C, self.bias, self.stride, self.padding, self.dilation, self.groups)
        output = output / (sa*sw) + conv_bias.view(1, -1, 1, 1)            
        return output