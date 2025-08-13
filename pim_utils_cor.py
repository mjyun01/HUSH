################################ 10. 2.67. 10

import torch
import torch.nn as nn
import torch.nn.functional as F
from utee import wage_initializer,wage_quantizer
import json
#from torch._jit_internal import weak_script_method
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#device = 'cpu'
input_ratio_list = {}

def get_ratio_conv(input_tensor) : 
    num_ones = (torch.sum(input_tensor, dim=1) / input_tensor.shape[1]).flatten() 
    shape = input_tensor.shape 
    if( len(shape) == 4) : 
        [B, C, H, W] = input_tensor.shape
        ratio = num_ones.view(B, 1, H , W)
    if( len(shape) == 3) : 
        [B, Seq, C_in] = input_tensor.shape
        ratio = num_ones.view(B, 1, -1)
    if( len(shape) == 2) : 
        [B, C_in] = input_tensor.shape
        ratio = num_ones.view(B, 1)
    #ratio = torch.where(ratio>0.1, ratio, 0.0)
    return ratio

def get_ratio(input_tensor) : 
    num_ones = (torch.sum(input_tensor, dim=1) / input_tensor.shape[1]).flatten() 
    shape = input_tensor.shape 
    if( len(shape) == 4) : 
        [B, C, H, W] = input_tensor.shape
        ratio = num_ones.view(B, 1, H , W)
    if( len(shape) == 3) : 
        [B, Seq, C_in] = input_tensor.shape
        num_ones = (torch.sum(input_tensor, dim=2) / input_tensor.shape[2]) 
        ratio = num_ones.view(B, Seq, 1)
    if( len(shape) == 2) : 
        [B, C_in] = input_tensor.shape
        ratio = num_ones.view(B, 1)
    #ratio = torch.where(ratio>0.1, ratio, 0.0)
    return ratio

def ADC(input_tensor, ADC_precision, max_value) :  
    sa = (2**ADC_precision-1)/( 2*max_value ) 
    input_tensor = input_tensor * sa 
    ADC_out = torch.clip( torch.round(input_tensor), (-1)*2**(ADC_precision-1), 2**(ADC_precision-1)-1  ) / sa
    return ADC_out

class QLinear_COR(nn.Linear):
    def __init__(self, in_features, out_features, 
	             wl_input =8,wl_activate=32,wl_error=32,wl_weight=8, onoffratio=10510,cellBit=2,subArray=512, ADCprecision=32):
        super(QLinear_COR, self).__init__(in_features, out_features)
        self.wl_weight = wl_weight
        self.wl_activate = wl_activate
        self.wl_input = wl_input
        self.wl_error = wl_error
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision
        self.conduction = torch.tensor( [2.0 , 67.0 , 134.0, 200.0 ]).to(device)
        self.vari = torch.tensor([0.8, 16.6, 23.1, 18.6 ]).to(device)

    def forward(self, input):
        self.conduction = self.conduction.to(device)
        self.vari = self.vari.to(device)
        linear_bias = self.bias.to(device) 
        self.bais = None

        cellRange = 2**self.cellBit   # cell precision is 4
        bitActivation = int(self.wl_input)
        bitWeight = int(self.wl_weight)

        conduction_ideal = torch.zeros_like(self.conduction)
        scale = (self.conduction[-1]-self.conduction[0]) / (cellRange-1)
        for i in range(cellRange) :
            conduction_ideal[i] = self.conduction[0] + i*scale 

        outputOrignal = F.linear(input, self.weight, self.bias)

        output = torch.zeros_like(outputOrignal)
        
        upper = conduction_ideal[-1]
        lower = conduction_ideal[0]
        #print(upper, lower)
        
        dummyP = torch.zeros_like(self.weight)
        dummyP[:,:] = (cellRange)*(upper+lower)/2
        
        if (torch.max(torch.abs(input)!=0)) : 
            sa = (2**bitActivation-1)/(2 * torch.max(torch.abs(input))) 
        else : 
            sa = 1.0
        sw = (2**bitWeight-1)/(2 * torch.max(torch.abs(self.weight))) 
        
        input = input * sa
        weight = self.weight * sw 
        inputQ = torch.clip( torch.round(input),  -1*2**(bitActivation-1) , 2**(bitActivation-1)-1  )
        weightQ = torch.clip( torch.round(weight), -1*2**(bitWeight-1) , 2**(bitWeight-1)-1  ) 
        weight = weightQ / ( (2**bitWeight) )  
        numSubArray = int(weight.shape[1]/self.subArray) # [channel_in / subarray size]
        #print("num subarray is", numSubArray)
        if numSubArray == 0 : 
            for z in range(bitActivation) : 
                inputB = torch.fmod(inputQ, 2) 
                inputB_positive = (inputB==1.0).float()
                inputB_negative = (inputB==-1.0).float() 

                inputQ = torch.round((inputQ-inputB)/2)
                X_decimal = torch.round( (2**bitWeight)*(weight+0.5) ) # decimal   
                outputP = torch.zeros_like(outputOrignal)
                outputD = torch.zeros_like(outputOrignal) 
                for k in range (int(bitWeight/self.cellBit)) :
                    scaler = cellRange**k
                    if( k==0 ) : 
                        dummyP[:,:] = (cellRange/(cellRange-1))*(cellRange-1)*(upper+lower)/2   
                    else : 
                        dummyP[:,:] = (cellRange-1)*(upper+lower)/2 #  

                    remainder = torch.fmod(X_decimal, cellRange)
                    remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
                    remainderQ =  self.conduction[remainder].to(device)

                    for t in range (0, 2**int(self.cellBit)) : 
                        Variance_Array = torch.normal(0., torch.full(remainderQ.size(), self.vari[t], device='cuda'))
                        remainderQ = torch.where( remainder == t, remainderQ + Variance_Array, remainderQ)

                    remainderQ *= (cellRange - 1)
                    X_decimal = torch.round((X_decimal-remainder)/(cellRange))  

                    remainder_ideal = conduction_ideal[remainder].to(device)*(cellRange-1) 
                    test_input_tensor = torch.ones_like(inputB)  
                    answer_output = F.linear(test_input_tensor, remainder_ideal )/(upper-lower)
                    calib_output = ADC( F.linear(test_input_tensor, remainderQ )/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1) )

                    if(len(calib_output.shape)==3):
                        error_correction = ( calib_output - answer_output )[0, :, :].view(1, answer_output.shape[1], answer_output.shape[2]) 
                    else: 
                        error_correction = ( calib_output - answer_output )[0, :].view(1, answer_output.shape[1]) 

                    num_one_pos = get_ratio(inputB_positive) 
                    num_one_neg = get_ratio(inputB_negative)     
                    outputPartial_positive = F.linear(inputB_positive, remainderQ ) 
                    outputPartial_negative = F.linear(inputB_negative, remainderQ ) 
                    outputPartial_error = outputPartial_positive - outputPartial_negative 
                    outputPartialD_ADC = ADC( F.linear(inputB, dummyP)/(upper-lower) , self.ADCprecision, self.subArray*(cellRange-1))
                    outputPartial_error_ADC = ADC( outputPartial_error/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1)) 

                    outputPartial_cor_ADC = outputPartial_error_ADC  - num_one_pos*error_correction + num_one_neg*error_correction
                                        
                    outputD += scaler*outputPartialD_ADC  #conductance                    
                    outputP += scaler*outputPartial_error_ADC
                outputP -= outputD
                
                scalerIN = 2**z
                output += scalerIN*outputP 

        else : 
            if(weight.shape[1]%self.subArray==0 ) : 
                pass 
            else : 
                numSubArray+=1
        
            for z in range(bitActivation) : 
                inputB = torch.fmod(inputQ, 2) 
                inputB_positive = (inputB==1.0).float()
                inputB_negative = (inputB==-1.0).float() 
                inputQ = torch.round((inputQ-inputB)/2)
                outputP = torch.zeros_like(outputOrignal)
                
                for s in range(numSubArray):
                    mask = torch.zeros_like(weight) 
                    end = min( weight.shape[1], (s+1)*self.subArray)
                    mask[:,(s*self.subArray):end] = 1 
        
                    X_decimal = torch.round( (2**bitWeight)*(weight+0.5) )*mask # whole decimal weight array 
                    outputSP = torch.zeros_like(outputOrignal)
                    outputD = torch.zeros_like(outputOrignal) 
                    # 1 subarray 
                    for k in range (int(bitWeight/self.cellBit)) :
                        scaler = cellRange**k          
                        if( k==0 ) : 
                            dummyP[:,:] = (cellRange/(cellRange-1))*(cellRange-1)*(upper+lower)/2   
                        else : 
                            dummyP[:,:] = (cellRange-1)*(upper+lower)/2 #  

                        remainder = torch.fmod(X_decimal, cellRange) 
                        remainder = torch.tensor(remainder , dtype = torch.long ).to(device) 
                        remainderQ =  self.conduction[remainder].to(device)

                        for t in range (0, 2**int(self.cellBit)) : 
                            Variance_Array = torch.normal(0., torch.full(remainderQ.size(), self.vari[t], device='cuda'))
                            remainderQ = torch.where( remainder == t, remainderQ + Variance_Array, remainderQ)

                        remainderQ *= (cellRange - 1) # conductance subarray 
                        X_decimal = torch.round((X_decimal-remainder)/(cellRange))*mask   

                        remainder_ideal = conduction_ideal[remainder].to(device)*(cellRange-1) 
                        test_input_tensor = torch.ones_like(inputB) 
                        answer_output = F.linear(test_input_tensor, remainder_ideal*mask    )/(upper-lower)
                        calib_output = ADC( F.linear(test_input_tensor, remainderQ*mask  )/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1) )

                        if(len(calib_output.shape)==3):
                            error_correction = ( calib_output - answer_output )[0, :, :].view(1, answer_output.shape[1], answer_output.shape[2]) 
                            num_one_pos = get_ratio(inputB_positive[:, :, (s*self.subArray):end]) 
                            num_one_neg = get_ratio(inputB_negative[:, :, (s*self.subArray):end]) 

                        else: 
                            error_correction = ( calib_output - answer_output )[0, :].view(1, answer_output.shape[1]) 
                            num_one_pos = get_ratio(inputB_positive[:, (s*self.subArray):end]) 
                            num_one_neg = get_ratio(inputB_negative[:, (s*self.subArray):end]) 

                        outputPartial_positive = F.linear(inputB_positive, remainderQ*mask ) 
                        outputPartial_negative = F.linear(inputB_negative, remainderQ*mask )
                        outputPartial_error = outputPartial_positive - outputPartial_negative 

                        outputPartialD_ADC = ADC( F.linear(inputB, dummyP*mask)/(upper-lower) , self.ADCprecision, self.subArray*(cellRange-1))
                        outputPartial_error_ADC = ADC( outputPartial_error/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1)) 

                        outputPartial_cor_ADC = outputPartial_error_ADC  - num_one_pos*error_correction + num_one_neg*error_correction
                        outputPartial_real = F.linear(inputB, remainder_ideal*mask )/(upper-lower)
                        #print("after correction", torch.sum(torch.abs(outputPartial_cor_ADC - outputPartial_real)))
                        #print("before correction", torch.sum(torch.abs(outputPartial_error_ADC - outputPartial_real))) 

                        outputD += scaler*outputPartialD_ADC  #conductance                    
                        outputSP += scaler*outputPartial_error_ADC
                    outputSP -= outputD 
                    outputP += outputSP
                scalerIN = 2**z
                output += scalerIN*outputP 
        
        output = output / (sa*sw) +linear_bias.view(1, -1)  
        #print("output score", torch.sum(torch.abs(output-outputOrignal)).item())
        #print("quantization parameter", sa, sw.item())
        return output
         
class QConv_COR(nn.Conv2d):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, 
	             wl_input =8,wl_activate=32,wl_error=32,wl_weight=8, onoffratio=100,cellBit=2,subArray=512, ADCprecision=20):
        super(QConv_COR, self).__init__(in_channels, out_channels, kernel_size,
                                      stride, padding, dilation, groups)
        self.wl_weight = wl_weight
        self.wl_activate = wl_activate
        self.wl_input = wl_input
        self.wl_error = wl_error
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision
        self.conduction = torch.tensor( [2.0 , 67.0 , 134.0, 200.0 ]).to(device)
        self.vari = torch.tensor([0.8, 16.6, 23.1, 18.6 ]).to(device)
        self.in_features = in_channels * kernel_size * kernel_size
        self.out_features = out_channels
        self.unfold = nn.Unfold(kernel_size=self.kernel_size, stride=self.stride, padding=self.padding, dilation=self.dilation)
         

    def forward(self, input): 

        linear_weight = nn.Parameter(self.weight.view(self.out_features, self.in_features)) 
        bitActivation = int(self.wl_input)
        bitWeight = int(self.wl_weight)
        outputOrignal = F.conv2d(input.to(device), self.weight.to(device), self.bias, self.stride, self.padding, self.dilation, self.groups)
        output = torch.zeros_like(outputOrignal).to(device)
 
        upper = self.conduction[-1]
        lower = self.conduction[0]

        cellRange = 2**self.cellBit   # cell precision is 4
        dummyP = torch.zeros_like(self.weight).to(device)

        conduction_ideal = torch.zeros_like(self.conduction)
        scale = (self.conduction[-1]-self.conduction[0]) / (cellRange-1)
        conduction_ideal = self.conduction[0] + torch.arange(cellRange).to(device) * scale 

        sa = (2**bitActivation-1)/(2 * torch.max(torch.abs(input))) 
        sw = (2**bitWeight-1)/(2 * torch.max(torch.abs(linear_weight))) 
        input = input * sa
        weight = linear_weight * sw 
        
        conv_bias = self.bias.to(device)
        self.bais = None

        inputQ = torch.clip( torch.round(input),  -1*2**(bitActivation-1) , 2**(bitActivation-1)-1  ).to(device)
        weightQ = torch.clip( torch.round(weight), -1*2**(bitWeight-1) , 2**(bitWeight-1)-1  ).to(device) 
 
        numSubArray = int(weight.shape[1]/self.subArray)
        inputQ_unfold = self.unfold(inputQ).transpose(1, 2)   
        weight = weightQ / ( (2**bitWeight) ) 
        
        if numSubArray == 0 : 
            for z in range(bitActivation) : 
                inputB_unfold = torch.fmod(inputQ_unfold, 2)
                inputB = torch.fmod(inputQ, 2)
                inputB_positive = (inputB_unfold==1.0).float()
                inputB_negative = (inputB_unfold==-1.0).float() 

                inputQ_unfold = torch.round((inputQ_unfold-inputB_unfold)/2)
                inputQ = torch.round((inputQ -inputB )/2)
                outputP = torch.zeros_like(output)
                
                X_decimal = torch.round( (2**bitWeight)*(weight+0.5) ) 
                outputP = torch.zeros_like(outputOrignal)
                outputD = torch.zeros_like(outputOrignal) 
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

                    remainder_ideal = conduction_ideal[remainder]*(cellRange-1)  
                    test_input_tensor = torch.ones_like(inputQ_unfold) 
                    answer_output = F.linear(test_input_tensor, remainder_ideal).transpose(1,2) /(upper-lower)
                    calib_output = ADC( F.linear(test_input_tensor, remainderQ).transpose(1,2)/(upper-lower), self.ADCprecision , self.subArray*(cellRange-1) )
                
                    error_correction = ( calib_output - answer_output )[0, :, 0 ].view(1, -1, 1)
                    
                    num_one_pos = get_ratio_conv(inputB_positive.transpose(1,2)) 
                    num_one_neg = get_ratio_conv(inputB_negative.transpose(1,2)) 
                    
                    conv_pos = F.linear(inputB_positive, remainderQ ).transpose(1,2)
                    conv_neg = F.linear(inputB_negative, remainderQ ).transpose(1,2) 
                    outputPartial_error = conv_pos - conv_neg 

                    outputpartialD_ADC = ADC( F.conv2d(inputB, dummyP,  stride=self.stride, padding=self.padding)/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1) )
                    outputPartial_error_ADC = ADC( outputPartial_error/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1)) 
                    outputPartial_cor_ADC = outputPartial_error_ADC  - num_one_pos*error_correction + num_one_neg*error_correction
                    outputPartial_cor_ADC = outputPartial_cor_ADC.view(output.shape)  

                    outputD += scaler* outputpartialD_ADC
                    outputP += scaler* outputPartial_cor_ADC
                outputP -= outputD 
                scalerIN = 2**z
                output += scalerIN*outputP 
        else :     
            if(weight.shape[1]%self.subArray==0 ) : 
                pass 
            else : 
                numSubArray+=1 

            for z in range(bitActivation) : 
                inputB_unfold = torch.fmod(inputQ_unfold, 2)
                inputB = torch.fmod(inputQ, 2)
                inputB_positive = (inputB_unfold==1.0).float()
                inputB_negative = (inputB_unfold==-1.0).float() 

                inputQ_unfold = torch.round((inputQ_unfold-inputB_unfold)/2)
                inputQ = torch.round((inputQ -inputB )/2)
                outputP = torch.zeros_like(output)
                
                for s in range(numSubArray): 
                    mask = torch.zeros_like(weight) 
                    mask_D = torch.zeros_like(dummyP) 
                    end = min( weight.shape[1], (s+1)*self.subArray)
                    mask[:,(s*self.subArray):end] = 1  


                    X_decimal = torch.round( (2**bitWeight)*(weight+0.5) ) 
                    outputSP = torch.zeros_like(outputOrignal)
                    outputD = torch.zeros_like(outputOrignal) 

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
                        X_decimal = torch.round((X_decimal-remainder)/(cellRange))*mask

                        remainder_ideal = conduction_ideal[remainder]*(cellRange-1)  
                        test_input_tensor = torch.ones_like(inputQ_unfold) 
                        answer_output = F.linear(test_input_tensor, remainder_ideal*mask).transpose(1,2) /(upper-lower)
                        calib_output = ADC( F.linear(test_input_tensor, remainderQ*mask).transpose(1,2)/(upper-lower), self.ADCprecision , self.subArray*(cellRange-1) )
                    
                        error_correction = ( calib_output - answer_output )[0, :, 0 ].view(1, -1, 1)
                        
                        num_one_pos = get_ratio_conv(inputB_positive.transpose(1,2)[:, (s*self.subArray):end]) 
                        num_one_neg = get_ratio_conv(inputB_negative.transpose(1,2)[:, (s*self.subArray):end]) 
                        
                        conv_pos = F.linear(inputB_positive, remainderQ*mask ).transpose(1,2)
                        conv_neg = F.linear(inputB_negative, remainderQ*mask ).transpose(1,2) 
                        outputPartial_error = conv_pos - conv_neg 

                        outputpartialD_ADC = ADC( F.conv2d(inputB, dummyP*mask,  stride=self.stride, padding=self.padding)/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1) )
                        outputPartial_error_ADC = ADC( outputPartial_error/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1)) 
                        outputPartial_cor_ADC = outputPartial_error_ADC  - num_one_pos*error_correction + num_one_neg*error_correction
                        outputPartial_cor_ADC = outputPartial_cor_ADC.view(output.shape)  

                        outputD += scaler* outputpartialD_ADC
                        outputSP += scaler* outputPartial_cor_ADC
                    outputSP -= outputD 
                    outputP += outputSP 
                scalerIN = 2**z
                output += scalerIN*outputP 
        output = output / (sa*sw) + conv_bias.view(1, -1, 1, 1)
        #print("==============original output============")
        #print(outputOrignal)
        #print("==============PIM output============")
        #print(output)
        #print("==========================================")
        return output
    