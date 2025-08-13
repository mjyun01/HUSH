
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def process_error_correction(factor, error_correction, cellRange, conduction, vari, upper, lower, device, bitslice):

    error_correction_Q = torch.clip(torch.round(error_correction * factor), -1 * (cellRange**bitslice- 1), (cellRange**bitslice - 1)) # value
    remainder_origin = torch.abs(torch.tensor(error_correction_Q, dtype=torch.long)).to(device) 
    error_correction_final =0 
    for i in range (bitslice) : 
        remainder = torch.fmod( remainder_origin, cellRange )
        remainder_Q = conduction[remainder].to(device)
        remainder_origin -= remainder * (cellRange**i)
        for t in range(0, cellRange):
            Variance_Array = torch.normal(0., torch.full(remainder_Q.size(), vari[t], device='cuda'))
            remainder_Q = torch.where(remainder == t, remainder_Q + Variance_Array, remainder_Q) # conductance

        error_correction_final += torch.where(error_correction_Q >= 0, (remainder_Q-lower)*(cellRange-1) / (upper - lower), -(remainder_Q-lower)*(cellRange-1)/ (upper - lower)) * (cellRange**i)

    return error_correction_final

def calculate_k_MSB(num_encoding):
    k_MSB = torch.where(num_encoding >= 4, 1.0, 0.0)
    num_encoding -= k_MSB * 4.0

    k_MSB1 = torch.where(num_encoding >= 2, 1.0, 0.0)
    num_encoding -= k_MSB1 * 2.0

    k_MSB2 = torch.where(num_encoding >= 1, 1.0, 0.0)
    num_encoding -= k_MSB2 * 1.0 
    
    '''k_MSB3 = torch.where(num_encoding >= 1, 1.0, 0.0)
    num_encoding -= k_MSB3 * 1.0

    k_MSB4 = torch.where(num_encoding >= 2, 1.0, 0.0)
    num_encoding -= k_MSB4 * 2.0

    k_MSB5 = torch.where(num_encoding >= 1, 1.0, 0.0)'''

    return k_MSB, k_MSB1, k_MSB2 

def calculate_error(num_encoding,  error_correction_1_8, error_correction_2_8, error_correction_4_8):
    '''k_MSB, k_MSB1, k_MSB2, k_MSB3, k_MSB4, k_MSB5 = calculate_k_MSB(num_encoding)
    error = (error_correction_1_64 * k_MSB5 + 
             error_correction_1_32 * k_MSB4 + 
             error_correction_1_16 * k_MSB3 + 
             error_correction_1_8 * k_MSB2 + 
             error_correction_2_8 * k_MSB1 + 
             error_correction_4_8 * k_MSB)'''
    k_MSB, k_MSB1, k_MSB2 = calculate_k_MSB(num_encoding)
    error = ( error_correction_1_8 * k_MSB2 + 
             error_correction_2_8 * k_MSB1 + 
             error_correction_4_8 * k_MSB)
    return error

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
    return  ratio 

def ADC(input_tensor, ADC_precision, max_value) :  
    sa = (2**ADC_precision-1)/( 2*max_value ) 
    input_tensor = input_tensor * sa 
    ADC_out = torch.clip( torch.round(input_tensor), (-1)*2**(ADC_precision-1), 2**(ADC_precision-1)-1  ) / sa
    return ADC_out

F4_conduction = torch.tensor( [2.11e-08/2.82e-06, 9.58e-08/2.82e-06, 1.96e-07/2.82e-06, 3.44e-07/2.82e-06, 5.43e-07/2.82e-06, 
                          7.54e-07/2.82e-06, 9.81e-07/2.82e-06, 1.18e-06/2.82e-06, 1.40e-06/2.82e-06, 1.61e-06/2.82e-06, 
                          1.84e-06/2.82e-06, 2.08e-06/2.82e-06, 2.31e-06/2.82e-06, 2.49e-06/2.82e-06, 2.66e-06/2.82e-06, 2.82e-06/2.82e-06]) 
F4_vari = torch.tensor([3.48e-09/2.82e-06, 1.44e-09/2.82e-06 ,2.93e-09/2.82e-06 ,3.76e-09/2.82e-06, 
        3.42e-09/2.82e-06, 4.17e-09/2.82e-06 , 2.51e-09/2.82e-06 , 3.18e-09/2.82e-06,
        4.94e-09/2.82e-06, 8.94e-09/2.82e-06, 7.80e-09/2.82e-06 , 8.60e-09/2.82e-06 , 
        7.15e-09/2.82e-06, 4.50e-09/2.82e-06, 5.0e-09/2.82e-06, 4.02e-09/2.82e-06])

M3_conduction = torch.tensor([0.216071690451678, 0.231672877398186, 0.248570021969962, 0.268924672959044, 0.292906483604935, 0.320657770874465, 0.354814311966678, 0.396906596191028])
M3_vari = torch.tensor([0.0325401110854737, 0.00163175859712294, 0.00184473824056957, 0.00227509992960209, 0.00267606908019308, 0.00353225221174326, 0.00415859930090508, 0.00487075040479209])

I2_conduction = torch.tensor( [1.0, 11.0, 21.0, 31.0]) 
I2_vari = torch.tensor( [0.0, 0.0, 0.0, 0.0]) 

R2_conduction = torch.tensor( [2.0 , 67.0 , 134.0, 200.0 ])
R2_vari = torch.tensor([0.8, 16.6, 23.1, 18.6 ])

P2_conduction = torch.tensor([0.732824427480916, 1.84351145038167, 3.48091603053435, 5.83969465648854])
P2_vari = torch.tensor([0.131679389312975, 0.206106870229007, 0.305343511450382, 0.227099236641222])

F2_conduction = torch.tensor( [8.42e-08/3.07e-07, 1.64e-07/3.07e-07, 2.39e-07/3.07e-07, 3.07e-07/3.07e-07])
F2_vari = torch.tensor([1.09e-09/3.07e-07, 1.89e-09/3.07e-07, 2.72e-09/3.07e-07, 7.32e-09/3.07e-07])
    
class QLinear_COR(nn.Linear):
    def __init__(self, in_features, out_features, 
	             wl_input=8, wl_weight=8, subArray=512, ADCprecision=20, cell_type='I2', mode='cor'):
        super(QLinear_COR, self).__init__(in_features, out_features)
        self.wl_weight = wl_weight
        self.wl_input = wl_input
        self.subArray = subArray
        self.ADCprecision = ADCprecision 
        self.cell_type = cell_type 
        self.mode = mode
        if (self.cell_type =='F4') : 
            self.conduction = F4_conduction.to(device)
            self.vari = F4_vari.to(device) 
            self.cellBit = 4
        elif (self.cell_type =='I2') : 
            self.conduction = I2_conduction.to(device)
            self.vari = I2_vari.to(device) 
            self.cellBit = 2
        elif (self.cell_type =='R2') : 
            self.conduction = R2_conduction.to(device)
            self.vari = R2_vari.to(device) 
            self.cellBit = 2
        elif (self.cell_type =='P2') : 
            self.conduction = P2_conduction.to(device)
            self.vari = P2_vari.to(device) 
            self.cellBit = 2
        elif (self.cell_type =='M3') : 
            self.conduction = M3_conduction.to(device)
            self.vari = M3_vari.to(device) 
            self.cellBit = 3
        elif (self.cell_type =='F2') : 
            self.conduction = F2_conduction.to(device)
            self.vari = F2_vari.to(device) 
            self.cellBit = 2
        else : 
            print("wrong!")
            print(self.cell_type) 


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

        outputOriginal = F.linear(input, self.weight, self.bias)
        output = torch.zeros_like(outputOriginal)
        #del outputOriginal
        upper = self.conduction[-1]
        lower = self.conduction[0]
        
        dummyP = torch.zeros_like(self.weight)
        sa = (2**bitActivation-1)/(2 * torch.max(torch.abs(input))) if torch.max(torch.abs(input)) != 0 else 1.0
        sw = (2**bitWeight-1)/(2 * torch.max(torch.abs(self.weight))) 
        
        input = input * sa
        weight = self.weight * sw 
        inputQ = torch.clip( torch.round(input),  -1*2**(bitActivation-1) , 2**(bitActivation-1)-1  )
        weightQ = torch.clip( torch.round(weight), -1*2**(bitWeight-1) , 2**(bitWeight-1)-1  ) 
        weight = weightQ / ( (2**bitWeight) )  

        numSubArray = int(weight.shape[1]/self.subArray)  
        numSubArray += 1 if numSubArray == 0 or weight.shape[1] % self.subArray != 0 else 0
        

        for z in range(bitActivation) : 
            inputB = torch.fmod(inputQ, 2) 
            inputB_positive = (inputB==1.0).float()
            inputB_negative = (inputB==-1.0).float() 
            inputQ = torch.round((inputQ-inputB)/2)
            outputP = torch.zeros_like(outputOriginal)
            
            for s in range(numSubArray):
                mask = torch.zeros_like(weight) 
                end = min( weight.shape[1], (s+1)*self.subArray)
                mask[:,(s*self.subArray):end] = 1 
    
                X_decimal = torch.round( (2**bitWeight)*(weight+0.5) )*mask # whole decimal weight array 
                outputSP = torch.zeros_like(outputOriginal)
                outputD = torch.zeros_like(outputOriginal) 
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

                    #error_correction_1_64 = process_error_correction(1/64, error_correction, cellRange, self.conduction, self.vari, upper, lower, device, 1) 
                    #error_correction_1_32 = process_error_correction(1/32, error_correction, cellRange, self.conduction, self.vari, upper, lower, device, 1) 
                    #error_correction_1_16 = process_error_correction(1/16, error_correction, cellRange, self.conduction, self.vari, upper, lower, device, 3) 
                    error_correction_1_8 = process_error_correction(1/8, error_correction, cellRange, self.conduction, self.vari, upper, lower, device, 3) 
                    error_correction_2_8 = process_error_correction(2/8, error_correction, cellRange, self.conduction, self.vari, upper, lower, device, 3) 
                    error_correction_4_8 = process_error_correction(4/8, error_correction, cellRange, self.conduction, self.vari, upper, lower, device, 3)  
 
                    num_one_pos_encoding = torch.round(num_one_pos*8) 
                    num_one_neg_encoding = torch.round(num_one_neg*8) 

                    pos_error = calculate_error(num_one_pos_encoding,  error_correction_1_8, error_correction_2_8, error_correction_4_8) 
                    neg_error = calculate_error(num_one_neg_encoding,  error_correction_1_8, error_correction_2_8, error_correction_4_8) 

                    outputPartial_cor_ADC = outputPartial_error_ADC  - pos_error +  neg_error

                    outputD += scaler*outputPartialD_ADC  #conductance         
                    if (self.mode == 'cor') :            
                        outputSP += scaler*outputPartial_cor_ADC 
                    else : 
                        outputSP += scaler*outputPartial_error_ADC 
                outputSP -= outputD 
                outputP += outputSP
            scalerIN = 2**z
            output += scalerIN*outputP 
        
        output = output / (sa*sw) +linear_bias.view(1, -1)  
        return output



class Conv2dAsLinear(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, subArray=512, ADCprecision=32, cell_type='F4', mode='cor'):
        super(Conv2dAsLinear, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.unfold = nn.Unfold(kernel_size=self.kernel_size, stride=self.stride, padding=self.padding, dilation=self.dilation)
        self.in_features = in_channels * kernel_size * kernel_size
        self.out_features = out_channels
        self.linear = QLinear_COR(in_features=self.in_features, out_features=self.out_features, 
                                subArray=subArray, ADCprecision=ADCprecision, cell_type=cell_type, mode=mode)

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