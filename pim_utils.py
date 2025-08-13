import torch
import torch.nn as nn
import random
import torch.nn.functional as F

seed = 5718
random.seed(seed) 
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import time 


def ADC(input_tensor, ADC_precision, max_value) :  
    sa = (2**ADC_precision-1)/( 2*max_value ) 
    input_tensor = input_tensor * sa 
    ADC_out = torch.clip( torch.round(input_tensor), (-1)*2**(ADC_precision-1), 2**(ADC_precision-1)-1  ) / sa
    return ADC_out



class QConv_IDEAL(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, 
	             wl_input =8,wl_activate=32,wl_error=32,wl_weight=6, onoffratio=100,cellBit=3,subArray=512, ADCprecision=13):
        super(QConv_IDEAL, self).__init__(in_channels, out_channels, kernel_size,
                                      stride, padding, dilation, groups)
        self.wl_weight = wl_weight
        self.wl_activate = wl_activate
        self.wl_input = wl_input
        self.wl_error = wl_error
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision

    def forward(self, input):
        bitActivation = int(self.wl_input)
        bitWeight = int(self.wl_weight)
        outputOrignal = F.conv2d(input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        output = torch.zeros_like(outputOrignal)
 
        #del outputOrignal
        onoffratio = self.onoffratio
        upper = 1
        lower = 1/onoffratio

        cellRange = 2**self.cellBit   # cell precision is 4
        dummyP = torch.zeros_like(self.weight)

        sa = (2**bitActivation-1)/(2 * torch.max(torch.abs(input))) 
        sw = (2**bitWeight-1)/(2 * torch.max(torch.abs(self.weight))) 
        input = input * sa
        weight = self.weight * sw 
        
        conv_bias = self.bias 
        self.bais = None
        inputQ = torch.clip( torch.round(input),  -1*2**(bitActivation-1) , 2**(bitActivation-1)-1  )
        weightQ = torch.clip( torch.round(weight), -1*2**(bitWeight-1) , 2**(bitWeight-1)-1  ) 

        for z in range(bitActivation) : 
            weight = weightQ / ( (2**bitWeight) )  
            
            weight_tmp = torch.zeros_like(weight)
            
            inputB = torch.fmod(inputQ, 2) 
            inputB_positive = (inputB==1.0).float()
            inputB_negative = (inputB==-1.0).float() 

            inputQ = torch.round((inputQ-inputB)/2)
            outputP = torch.zeros_like(output)
             
            X_decimal = torch.round( (2**bitWeight)*(weight+0.5) ) # decimal    
            
            for k in range (int(bitWeight/self.cellBit)) : 
                scaler = cellRange**k
                if( k==0 ) : 
                    dummyP[:,:] = (cellRange/(cellRange-1))*(cellRange-1)*(upper+lower)/2   
                else : 
                    dummyP[:,:] = (cellRange-1)*(upper+lower)/2 # (0+3)/2 

                remainder = torch.fmod(X_decimal, cellRange)  
                remainderQ = (upper-lower)*(remainder-0)+(cellRange)*lower 
 
                X_decimal = torch.round((X_decimal-remainder)/(cellRange)) 
                self.bais = torch.zeros_like(self.bias)
                conv_pos = F.conv2d(inputB_positive, remainderQ, stride=self.stride, padding=self.padding)
                conv_neg = F.conv2d(inputB_negative, remainderQ, stride=self.stride, padding=self.padding)
                 
                conv_pos = torch.round(2**self.ADCprecision * conv_pos) / 2**self.ADCprecision
                conv_neg = torch.round(2**self.ADCprecision * conv_neg) / 2**self.ADCprecision
                outputPartial = conv_pos - conv_neg
                #exit()
                outputD = F.conv2d(inputB, dummyP,  stride=self.stride, padding=self.padding) #conductance
                weight_tmp += scaler* ( remainderQ - dummyP ) / (upper-lower) 
                outputP += scaler*( outputPartial - outputD)/  (upper-lower)  
            scalerIN = 2**z
            output += scalerIN*outputP 
        #print("=================================================")
        output = output / (sa*sw) + conv_bias.view(1, -1, 1, 1)
        #print(output[0])


        return output  

class QLinear_IDEAL(nn.Linear):
    def __init__(self, in_features, out_features,
	             wl_input =8,wl_activate=32,wl_error=32,wl_weight=6, onoffratio=100, cellBit=3,subArray=512, ADCprecision=13):
        super(QLinear_IDEAL, self).__init__(in_features, out_features)
        self.wl_weight = wl_weight
        self.wl_activate = wl_activate
        self.wl_input = wl_input
        self.wl_error = wl_error
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision

    def forward(self, input):
        bitActivation = int(self.wl_input)
        bitWeight = int(self.wl_weight)
        linear_bias = self.bias 
        self.bais = None
        outputOrignal = F.linear(input, self.weight, self.bias)  
        output = torch.zeros_like(outputOrignal)
        del outputOrignal
        onoffratio = self.onoffratio
        upper = 1
        lower = 1/onoffratio

        cellRange = 2**self.cellBit   # cell precision is 4
        dummyP = torch.zeros_like(self.weight)
        dummyP[:,:] = (cellRange)*(upper+lower)/2

        sa = (2**bitActivation-1)/(2 * torch.max(torch.abs(input))) 
        sw = (2**bitWeight-1)/(2 * torch.max(torch.abs(self.weight))) 
        input = input * sa
        weight = self.weight * sw 
        inputQ = torch.clip( torch.round(input),  -1*2**(bitActivation-1) , 2**(bitActivation-1)-1  )
        weightQ = torch.clip( torch.round(weight), -1*2**(bitWeight-1) , 2**(bitWeight-1)-1  ) 
        outputreal= F.linear(inputQ, weightQ, self.bias) / (sa*sw) + linear_bias.view(1, -1)
        #print(weightQ)
        for z in range(bitActivation) : 
            weight = weightQ / ( (2**bitWeight) )  
            weight_tmp = torch.zeros_like(weight)
            
            inputB = torch.fmod(inputQ, 2) 
            inputB_positive = (inputB==1.0).float()
            inputB_negative = (inputB==-1.0).float() 

            inputQ = torch.round((inputQ-inputB)/2)
            outputP = torch.zeros_like(output)
             
            X_decimal = torch.round( (2**bitWeight)*(weight+0.5) ) # decimal    
            
            for k in range (int(bitWeight/self.cellBit)) : 
                scaler = cellRange**k
                if( k!=0 ) : 
                    dummyP[:,:] = (cellRange-1)*(upper+lower)/2 + (lower) 
                else : 
                    dummyP[:,:] = (cellRange)*(upper+lower)/2
                remainder = torch.fmod(X_decimal, cellRange)  
                remainderQ = (upper-lower)*(remainder-0)+(cellRange)*lower 
                X_decimal = torch.round((X_decimal-remainder)/(cellRange)) 
 
                outputPartial= F.linear(inputB_positive, remainderQ ) -  F.linear(inputB_negative, remainderQ ) #conductance
                outputPartial = torch.round(2**self.ADCprecision * outputPartial) / 2**self.ADCprecision
                outputD = F.linear(inputB, dummyP) #conductance
                
                weight_tmp += scaler* ( remainderQ - dummyP ) / (upper-lower) 
                outputP += scaler*( outputPartial - outputD)/  (upper-lower)  

            scalerIN = 2**z
            output += scalerIN*outputP 
        output = output / (sa*sw) + linear_bias.view(1, -1)

        return output
    
class QLinear_BASIC(nn.Linear):
    def __init__(self, in_features, out_features, 
	             wl_input =8,wl_activate=32,wl_error=32,wl_weight=8, onoffratio=10510,cellBit=2,subArray=512, ADCprecision=15):
        super(QLinear_BASIC, self).__init__(in_features, out_features)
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
        
        sa = (2**bitActivation-1)/(2 * torch.max(torch.abs(input))) 
        sw = (2**bitWeight-1)/(2 * torch.max(torch.abs(self.weight))) 
        
        input = input * sa
        weight = self.weight * sw 
        inputQ = torch.clip( torch.round(input),  -1*2**(bitActivation-1) , 2**(bitActivation-1)-1  )
        weightQ = torch.clip( torch.round(weight), -1*2**(bitWeight-1) , 2**(bitWeight-1)-1  ) 
        weight = weightQ / ( (2**bitWeight) )  
        numSubArray = int(weight.shape[1]/self.subArray) # [channel_in / subarray size]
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
 
                    outputPartial_positive = F.linear(inputB_positive, remainderQ ) 
                    outputPartial_negative = F.linear(inputB_negative, remainderQ )
                    outputPartial_error = outputPartial_positive - outputPartial_negative 

                    outputPartialD_ADC = ADC( F.linear(inputB, dummyP)/(upper-lower) , self.ADCprecision, self.subArray*(cellRange-1))
                    outputPartial_error_ADC = ADC( outputPartial_error/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1)) 
                                        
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

                        outputPartial_positive = F.linear(inputB_positive, remainderQ*mask ) 
                        outputPartial_negative = F.linear(inputB_negative, remainderQ*mask )
                        outputPartial_error = outputPartial_positive - outputPartial_negative 

                        outputPartialD_ADC = ADC( F.linear(inputB, dummyP*mask)/(upper-lower) , self.ADCprecision, self.subArray*(cellRange-1))
                        outputPartial_error_ADC = ADC( outputPartial_error/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1)) 

                        outputD += scaler*outputPartialD_ADC  #conductance                    
                        outputSP += scaler*outputPartial_error_ADC
                    outputSP -= outputD 
                    outputP += outputSP
                scalerIN = 2**z
                output += scalerIN*outputP 

        output = output / (sa*sw) +linear_bias.view(1, -1)  
 
        return output
         
class QConv_BASIC(nn.Conv2d):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, 
	             wl_input =8,wl_activate=32,wl_error=32,wl_weight=8, onoffratio=100,cellBit=3,subArray=512, ADCprecision=10):
        super(QConv_BASIC, self).__init__(in_channels, out_channels, kernel_size,
                                      stride, padding, dilation, groups)
        self.wl_weight = wl_weight
        self.wl_activate = wl_activate
        self.wl_input = wl_input
        self.wl_error = wl_error
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision
        self.conduction = torch.tensor( [0.216071690451678, 0.231672877398186, 0.248570021969962, 0.268924672959044, 0.292906483604935, 0.320657770874465, 0.354814311966678, 0.396906596191028]).to(device)
        self.vari = torch.tensor([0.0325401110854737, 0.00163175859712294, 0.00184473824056957, 0.00227509992960209, 0.00267606908019308, 0.00353225221174326, 0.00415859930090508, 0.00487075040479209]).to(device)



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
        
        inputQ_unfold = self.unfold(inputQ).transpose(1, 2)   
        for z in range(bitActivation) : 
            weight = weightQ / ( (2**bitWeight) )  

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

                conv_pos = F.linear(inputB_positive, remainderQ ).transpose(1,2)
                conv_neg = F.linear(inputB_negative, remainderQ ).transpose(1,2) 
                outputPartial_error = conv_pos - conv_neg 

                outputpartialD_ADC = ADC( F.conv2d(inputB, dummyP,  stride=self.stride, padding=self.padding)/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1) )
                outputPartial_error_ADC = ADC( outputPartial_error/(upper-lower), self.ADCprecision, self.subArray*(cellRange-1)) 

                outputD += scaler* outputpartialD_ADC
                outputP += scaler* outputPartial_error_ADC.view(output.shape)    
            outputP -= outputD 
            scalerIN = 2**z
            output += scalerIN*outputP 
        output = output / (sa*sw) + conv_bias.view(1, -1, 1, 1)
 
        return output