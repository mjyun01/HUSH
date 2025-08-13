import torch
import torch.nn as nn
import torch.nn.functional as F
from utee import wage_initializer,wage_quantizer
#from torch._jit_internal import weak_script_method
import numpy as np
import csv 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def get_ratio( input_tensor ) :  
    f = open("./ratio_record.csv", "a")
    writer = csv.writer(f)
    shape = input_tensor.shape 
    num_ones = torch.sum(input_tensor, dim=1) 
    print(num_ones)
    num_ones = num_ones.flatten()  / shape[1]
    print(shape) 
    print(num_ones) 
    exit()
    #writer.writerows([shape, num_ones])
class QConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=False,logger = None,clip_weight = False,wage_init=False,quantize_weight= False,clip_output =False,quantize_output = False,
                 wl_input =8,wl_activate=8,wl_error=8,wl_weight= 8,inference=1,onoffratio=10,cellBit=1,subArray=512,ADCprecision=5,vari=0,t=0,v=0,detect=0,target=0,debug = 0, name = 'Qconv', model = None):
        super(QConv2d, self).__init__(in_channels, out_channels, kernel_size,
                                      stride, padding, dilation, groups, bias)
        self.logger = logger
        self.clip_weight = clip_weight
        self.wage_init = wage_init
        self.quantize_weight = quantize_weight
        self.clip_output = clip_output
        self.debug = debug
        self.wl_weight = wl_weight
        self.quantize_output = quantize_output
        self.wl_activate = wl_activate
        self.wl_error = wl_error
        self.wl_input = wl_input
        self.inference = inference
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision
        self.vari = vari
        self.t = t
        self.v = v
        self.detect = detect
        self.target = target
        self.name = name
        self.model = model
        # weight changing during initialization, limited to (-(1-a) ~ (1-a))
        self.scale  = wage_initializer.wage_init_(self.weight, self.wl_weight, factor=1.0)
        self.conduction = torch.tensor( [6.40e-08/3.04e-06, 2.95e-07/3.04e-06, 4.8e-07/3.04e-06, 6.79e-07/3.04e-06, 8.97e-07/3.04e-06, 1.10e-06/3.04e-06, 
                           1.31e-06/3.04e-06, 1.5e-06/3.04e-06, 1.65e-06/3.04e-06, 1.84e-06/3.04e-06, 2.04e-06/3.04e-06, 2.22e-06/3.04e-06, 
                           2.44e-06/3.04e-06, 2.67e-06/3.04e-06, 2.85e-06/3.04e-06, 3.04e-06/3.04e-06])
        self.vari = torch.tensor( [3.79e-09/3.04e-06, 1.40e-09/3.04e-06, 2.2e-09/3.04e-06 , 4.28e-09/3.04e-06,
        5.23e-09/3.04e-06, 3.45e-09/3.04e-06 , 3.56e-09/3.04e-06 , 6.13e-09/3.04e-06, 
        6.08e-09/3.04e-06, 4.99e-09/3.04e-06 , 5.29e-09/3.04e-06 , 6.98e-09/3.04e-06, 
        6.81e-09/3.04e-06, 5.83e-09/3.04e-06 , 5.76e-09/3.04e-06 , 9.27e-09/3.04e-06 ])
    #@weak_script_method
    def forward(self, input):
        cellRange = 2**self.cellBit   # cell precision is 4
        self.conduction = self.conduction.to(device)
        self.vari = self.vari.to(device)
        conduction_ideal = torch.zeros_like(self.conduction)
        scale = (self.conduction[-1]-self.conduction[0]) / (cellRange-1)
        for i in range(cellRange) :
            conduction_ideal[i] = self.conduction[0] + i*scale 
        weight = wage_quantizer.QW(self.weight, self.wl_weight)  
        outputOrignal= F.conv2d(input, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        #print(outputOrignal)
        bitWeight = int(self.wl_weight)
        bitActivation = int(self.wl_input)

        if self.inference == 1 :
            upper = self.conduction[-1] 
            lower = self.conduction[0]
        
            output = torch.zeros_like(outputOrignal)
            del outputOrignal
            
            # Now consider on/off ratio
            dummyP = torch.zeros_like(weight)
            dummyP[:,:,:,:] = (upper+lower)/2
            
            for i in range (self.weight.shape[2]):
                for j in range (self.weight.shape[3]):
                    # need to divide to different subArray
                    numSubArray = int(weight.shape[1]/self.subArray)
                    # cut into different subArrays
                    if numSubArray == 0:
                        mask = torch.zeros_like(weight)
                        mask[:,:,i,j] = 1
                        inputQ = torch.round((2**bitActivation - 1)/1 * (input-0) + 0) 

                        outputIN = torch.zeros_like(output)
                        for z in range(bitActivation):
                            inputB = torch.fmod(inputQ, 2) 
                            inputB_positive = (inputB==1.0).float()
                            inputB_negative = (inputB==-1.0).float() 

                            #get_ratio(inputB)
                            inputQ = torch.round((inputQ-inputB)/2)
                            outputP = torch.zeros_like(output)
                            # after get the spacial kernel, need to transfer floating weight [-1, 1] to binarized ones
                            X_decimal = torch.round((2**bitWeight - 1)/2 * (weight+1) + 0)*mask
                            outputD = torch.zeros_like(output)

                            for k in range (int(bitWeight/self.cellBit)):
                                remainder = torch.fmod(X_decimal, cellRange)*mask                                
                                X_decimal = torch.round((X_decimal-remainder)/cellRange)*mask
                                remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
                                remainderQ = self.conduction[remainder].to(device)

                                '''for t in range (0, 2**int(self.cellBit)) : 
                                    Variance_Array = torch.normal(0., torch.full(remainderQ.size(), self.vari[t], device='cuda'))
                                    remainderQ = torch.where( remainder == t, remainderQ + Variance_Array, remainderQ)'''
                                remainder_ideal = conduction_ideal[remainder]

                                outputPartial_positive = F.conv2d(inputB_positive, remainder_ideal*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)  
                                outputPartial_negative = F.conv2d(inputB_negative, remainder_ideal*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)   

                                outputPartial = outputPartial_positive - outputPartial_negative 
                                outputDummyPartial= F.conv2d(inputB, dummyP*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)

                                # Add ADC quanization effects here !!!
                                outputPartialQ = wage_quantizer.LinearQuantizeOut(outputPartial, self.ADCprecision)
                                outputDummyPartialQ = wage_quantizer.LinearQuantizeOut(outputDummyPartial, self.ADCprecision)

                                scaler = cellRange**k
                                outputP = outputP + outputPartialQ*(cellRange-1)*scaler*2/(upper-lower)
                                outputD = outputD + outputDummyPartialQ*(cellRange-1)*scaler*2/(upper-lower)
                            scalerIN = 2**z
                            outputIN = outputIN + (outputP - outputD)*scalerIN
                        output = output + outputIN/(2**bitActivation)
                    else:
                        # quantize input into binary sequence
                        inputQ = torch.round((2**bitActivation - 1)*input)
                        outputIN = torch.zeros_like(output)
                        for z in range(bitActivation):
                            inputB = torch.fmod(inputQ, 2)
                            inputQ = torch.round((inputQ-inputB)/2)
                            outputP = torch.zeros_like(output)
                            for s in range(numSubArray):
                                mask = torch.zeros_like(weight)
                                mask[:,(s*self.subArray):(s+1)*self.subArray, i, j] = 1
                                # after get the spacial kernel, need to transfer floating weight [-1, 1] to binarized ones
                                X_decimal = torch.round((2**bitWeight - 1)/2 * (weight+1) + 0)*mask
                                outputSP = torch.zeros_like(output)
                                outputD = torch.zeros_like(output)
                                for k in range (int(bitWeight/self.cellBit)):
                                    remainder = torch.fmod(X_decimal, cellRange)*mask
                                    # retention
                                    remainder = wage_quantizer.Retention(remainder,self.t,self.v,self.detect,self.target)
                                    X_decimal = torch.round((X_decimal-remainder)/cellRange)*mask
                                    remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
                                    remainderQ = self.conduction[remainder].to(device)
                                    remainder_ideal = conduction_ideal[remainder]

                                    '''for t in range (0, 2**int(self.cellBit)) : 
                                        Variance_Array = torch.normal(0., torch.full(remainderQ.size(), self.vari[t], device='cuda'))
                                        remainderQ = torch.where( remainder == t, remainderQ + Variance_Array, remainderQ)'''

                                    outputPartial= F.conv2d(inputB, remainder_ideal*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)
                                    outputDummyPartial= F.conv2d(inputB, dummyP*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)

                                    # Add ADC quanization effects here !!!
                                    outputPartialQ = wage_quantizer.LinearQuantizeOut(outputPartial, self.ADCprecision)
                                    outputDummyPartialQ = wage_quantizer.LinearQuantizeOut(outputDummyPartial, self.ADCprecision)
                                    scaler = cellRange**k 
                                    outputSP = outputSP + outputPartialQ*scaler*(cellRange-1)*2/(upper-lower)
                                    outputD = outputD + outputDummyPartialQ*(cellRange-1)*scaler*2/(upper-lower)
                                # !!! Important !!! the dummy need to be multiplied by a ratio
                                outputSP = outputSP - outputD  # minus dummy column
                                outputP = outputP + outputSP
                            scalerIN = 2**z
                            outputIN = outputIN + outputP*scalerIN
                        output = output + outputIN/(2**bitActivation)
            output = output/(2**bitWeight)   # since weight range was convert from [-1, 1] to [-256, 256]

        else:
            # original WAGE QCov2d
            weight1 = self.weight * self.scale + (self.weight - self.weight * self.scale).detach()
            weight = weight1 + (wage_quantizer.Q(weight1,self.wl_weight) -weight1).detach()
            weight = wage_quantizer.Retention(weight,self.t,self.v,self.detect,self.target)
            output= F.conv2d(input, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        output = output/self.scale
        output = wage_quantizer.WAGEQuantizer_f(output, self.wl_activate, self.wl_error)
        print(output)
        return output


class QLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False,logger = None,clip_weight = False,wage_init=False,quantize_weight= False,clip_output =False,quantize_output = False,
	             wl_input =8,wl_activate=8,wl_error=8,wl_weight= 8,inference=1,onoffratio=10,cellBit=1,subArray=128,ADCprecision=5,vari=0,t=0,v=0,detect=0,target=0,debug = 0, name ='Qlinear', model = None):
        super(QLinear, self).__init__(in_features, out_features, bias)
        self.logger = logger
        self.clip_weight = clip_weight
        self.wage_init = wage_init
        self.quantize_weight = quantize_weight
        self.clip_output = clip_output
        self.debug = debug
        self.wl_weight = wl_weight
        self.quantize_output = quantize_output
        self.wl_activate = wl_activate
        self.wl_input = wl_input
        self.wl_error = wl_error
        self.inference = inference
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision
        self.vari = vari
        self.t = t
        self.v = v
        self.detect = detect
        self.target = target
        self.name = name
        self.model = model
        self.scale  = wage_initializer.wage_init_(self.weight, self.wl_weight, factor=1.0)
        self.conduction = torch.tensor( [6.40e-08/3.04e-06, 2.95e-07/3.04e-06, 4.8e-07/3.04e-06, 6.79e-07/3.04e-06, 8.97e-07/3.04e-06, 1.10e-06/3.04e-06, 
                           1.31e-06/3.04e-06, 1.5e-06/3.04e-06, 1.65e-06/3.04e-06, 1.84e-06/3.04e-06, 2.04e-06/3.04e-06, 2.22e-06/3.04e-06, 
                           2.44e-06/3.04e-06, 2.67e-06/3.04e-06, 2.85e-06/3.04e-06, 3.04e-06/3.04e-06])
        self.vari = torch.tensor( [3.79e-09/3.04e-06, 1.40e-09/3.04e-06, 2.2e-09/3.04e-06 , 4.28e-09/3.04e-06,
        5.23e-09/3.04e-06, 3.45e-09/3.04e-06 , 3.56e-09/3.04e-06 , 6.13e-09/3.04e-06, 
        6.08e-09/3.04e-06, 4.99e-09/3.04e-06 , 5.29e-09/3.04e-06 , 6.98e-09/3.04e-06, 
        6.81e-09/3.04e-06, 5.83e-09/3.04e-06 , 5.76e-09/3.04e-06 , 9.27e-09/3.04e-06 ])
    #@weak_script_method
    def forward(self, input):

        cellRange = 2**self.cellBit   # cell precision is 4
        self.conduction = self.conduction.to(device)
        self.vari = self.vari.to(device)
        conduction_ideal = torch.zeros_like(self.conduction)
        scale = (self.conduction[-1]-self.conduction[0]) / (cellRange-1)
        for i in range(cellRange) :
            conduction_ideal[i] = self.conduction[0] + i*scale 

        self.conduction = self.conduction.to(device)
        weight = wage_quantizer.Q(self.weight,self.wl_weight)
        outputOrignal = F.linear(input, weight, self.bias)
        output = torch.zeros_like(outputOrignal)

        bitWeight = int(self.wl_weight)
        bitActivation = int(self.wl_input)

        if self.inference == 1 and self.model=='VGG8':
            # set parameters for Hardware Inference
            onoffratio = self.onoffratio
            upper = self.conduction[-1] 
            lower = self.conduction[0]
        
            output = torch.zeros_like(outputOrignal)
            cellRange = 2**self.cellBit   # cell precision is 4
            # Now consider on/off ratio
            dummyP = torch.zeros_like(weight)
            dummyP[:,:] = (upper+lower)/2
            # need to divide to different subArray
            numSubArray = int(weight.shape[1]/self.subArray)

            if numSubArray == 0:
                mask = torch.zeros_like(weight)
                mask[:,:] = 1
                # quantize input into binary sequence
                inputQ = torch.round((2**bitActivation - 1)*input)
                outputIN = torch.zeros_like(outputOrignal)
                for z in range(bitActivation):
                    inputB = torch.fmod(inputQ, 2)
                    inputQ = torch.round((inputQ-inputB)/2)
                    # after get the spacial kernel, need to transfer floating weight [-1, 1] to binarized ones
                    X_decimal = torch.round((2**bitWeight - 1)/2 * (weight+1) + 0)*mask
                    outputP = torch.zeros_like(outputOrignal)
                    outputD = torch.zeros_like(outputOrignal)
                    for k in range (int(bitWeight/self.cellBit)):
                        remainder = torch.fmod(X_decimal, cellRange)*mask
                        # retention
                        remainder = wage_quantizer.Retention(remainder,self.t,self.v,self.detect,self.target)
                        X_decimal = torch.round((X_decimal-remainder)/cellRange)*mask
                        remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
                        remainderQ = self.conduction[remainder].to(device)
 
                        '''for t in range (0, 2**int(self.cellBit)) : 
                            Variance_Array = torch.normal(0., torch.full(remainderQ.size(), self.vari[t], device='cuda'))
                            remainderQ = torch.where( remainder == t, remainderQ + Variance_Array, remainderQ)'''

                        remainder_ideal = conduction_ideal[remainder]
                        test_input_tensor = torch.ones_like(inputB) 
                        outputPartial= F.linear(inputB, remainderQ*mask, self.bias)
                        outputDummyPartial= F.linear(inputB, dummyP*mask, self.bias)
                        
                        # Add ADC quanization effects here !!!
                        outputPartialQ = wage_quantizer.LinearQuantizeOut(outputPartial, self.ADCprecision)
                        outputDummyPartialQ = wage_quantizer.LinearQuantizeOut(outputDummyPartial, self.ADCprecision)
                        scaler = cellRange**k
                        outputP = outputP + outputPartialQ*(cellRange-1)*scaler*2/(upper-lower)
                        outputD = outputD + outputDummyPartialQ*(cellRange-1)*scaler*2/(upper-lower)
                    scalerIN = 2**z
                    outputIN = outputIN + (outputP - outputD)*scalerIN
                output = output + outputIN/(2**bitActivation)
            else:
                inputQ = torch.round((2**bitActivation - 1)/1 * (input-0) + 0)
                outputIN = torch.zeros_like(outputOrignal)
                for z in range(bitActivation):
                    inputB = torch.fmod(inputQ, 2)
                    inputQ = torch.round((inputQ-inputB)/2)
                    outputP = torch.zeros_like(outputOrignal)
                    for s in range(numSubArray):
                        mask = torch.zeros_like(weight)
                        mask[:,(s*self.subArray):(s+1)*self.subArray] = 1
                        # after get the spacial kernel, need to transfer floating weight [-1, 1] to binarized ones
                        X_decimal = torch.round((2**bitWeight - 1)/2 * (weight+1) + 0)*mask
                        outputSP = torch.zeros_like(outputOrignal)
                        outputD = torch.zeros_like(outputOrignal)
                        for k in range (int(bitWeight/self.cellBit)):
                            remainder = torch.fmod(X_decimal, cellRange)*mask
                            # retention
                            remainder = wage_quantizer.Retention(remainder,self.t,self.v,self.detect,self.target)
                            X_decimal = torch.round((X_decimal-remainder)/cellRange)*mask
                            remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
                            remainderQ = self.conduction[remainder].to(device)

                            Variance_Array = torch.zeros_like(remainderQ, dtype=torch.float) 
                            '''for t in range (0, 2**int(self.cellBit)) : 
                                Variance_Array = torch.normal(0., torch.full(remainderQ.size(), self.vari[t], device='cuda'))
                                remainderQ = torch.where( remainder == t, remainderQ + Variance_Array, remainderQ)'''

                            remainder_ideal = conduction_ideal[remainder]
                        
                            outputPartial= F.linear(inputB, remainder_ideal*mask, self.bias)
                            outputDummyPartial= F.linear(inputB, dummyP*mask, self.bias)

                            # Add ADC quanization effects here !!!
                            outputPartialQ = wage_quantizer.LinearQuantizeOut(outputPartial, self.ADCprecision)
                            outputDummyPartialQ = wage_quantizer.LinearQuantizeOut(outputDummyPartial, self.ADCprecision)
                            scaler = cellRange**k
                            outputSP = outputSP + outputPartialQ*(cellRange-1)*scaler*2/(upper-lower)
                            outputD = outputD + outputDummyPartialQ*(cellRange-1)*scaler*2/(upper-lower)
                        outputSP = outputSP - outputD  # minus dummy column
                        outputP = outputP + outputSP
                    scalerIN = 2**z
                    outputIN = outputIN + outputP*scalerIN
                output = output + outputIN/(2**bitActivation)
            output = output/(2**bitWeight)

        else:
            # original WAGE QCov2d
            weight1 = self.weight * self.scale + (self.weight - self.weight * self.scale).detach()
            weight = weight1 + (wage_quantizer.Q(weight1,self.wl_weight) -weight1).detach()
            weight = wage_quantizer.Retention(weight,self.t,self.v,self.detect,self.target)
            output = F.linear(input, weight, self.bias)
        
        output = output/self.scale
        output = wage_quantizer.WAGEQuantizer_f(output,self.wl_activate, self.wl_error)
        
        return output

