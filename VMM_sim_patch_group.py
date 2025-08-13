import torch 
import random
import torch.nn as nn 
import torch.nn.functional as F 
import numpy as np
import matplotlib.pyplot as plt
import warnings 
import sys 
warnings.filterwarnings('ignore')
sys.path.append("/home/mjyun/Neuro/Inference_pytorch/")

from util import create_tensor_with_ratio


def MAE(X, Y) : 
    mse = torch.mean(torch.abs(X-Y))
    return mse.item()
 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#### parameter setting ####
import argparse 

parser = argparse.ArgumentParser(description='Argparse Tutorial')

subarray_size = 512
W_bits = 2
CellBit = 2
cellRange = 2**CellBit

parser.add_argument('--ratio_1',     type = float, default=0.5)
args    = parser.parse_args()
one_ratio = args.ratio_1

### 4bit cell, initial 

print( "============== simulation information ================" )
print(" W_bits =", CellBit)
#print(" vari = ", vari )
print(" Array Size = ", subarray_size) 
print(" one_ratio = ",  one_ratio)
print( "======================================================" )

#############Conductance information ###############
cond_real = torch.tensor( [1.0, 11.0, 21.0, 31.0 ]).to(device)
vari = [0.0, 0.0, 0.0, 0.0] 
upper = cond_real[-1] 
lower = cond_real[0]

cond_ideal = torch.zeros_like(cond_real)
scale = (upper-lower) / (cellRange-1)
cond_ideal = lower + torch.arange(cellRange).to(device) * scale 

############# Weight matrix generation ###############
W_sample = torch.randint ( low = -1*2**(W_bits-1), high = 2**(W_bits-1), size=(subarray_size , subarray_size) ).float().to(device)
weightQ = torch.clip( torch.round(W_sample), -1*2**(W_bits-1) , 2**(W_bits-1)-1  ).to(device)  
weight = weightQ / ( 2**W_bits )
W_decimal = torch.round ((2**W_bits) * (weight + 0.5 )) 

remainder = torch.fmod(W_decimal, cellRange)  
remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
G_ideal = cond_ideal[remainder].to(device)  
G_real = cond_real[remainder].to(device)  

Variance_Array = torch.normal(0., torch.full(W_sample.size(), 2.0)).to(device)
G_real += Variance_Array 
#################### ideal output ######################
dummyP = torch.zeros_like(W_sample) 
dummyP[:, :] = (upper + lower )/ 2


for i in range (subarray_size) : 
    mae_list = list()
    ############# input vector generation ###############
    one_ratio = i/subarray_size
    V_calib = torch.ones(subarray_size).to(device)  
    V_in = create_tensor_with_ratio(subarray_size, one_ratio).to(device)  

    test_output = torch.matmul(V_in.float(), weight.float()) 

    I_ideal_calib = V_calib.float()@G_ideal 
    I_real_calib = V_calib.float()@G_real 

    E = I_ideal_calib - I_real_calib 
    #################### real multiplication ######################
    I_ideal = V_in.float()@G_ideal
    I_real = V_in.float()@G_real 
    I_cor = torch.zeros_like(test_output)
    p=4
    for G in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] : 
        group_size = subarray_size//G
        I_cor = torch.zeros_like(test_output)
        offset = torch.zeros_like( test_output )
        for i in range (G) : 
            V_calib = torch.zeros(subarray_size).to(device)
            k = p*torch.round( torch.mean( V_in[ 0, i*group_size : (i+1)*group_size  ].float() ) ) /p
            V_calib[ i*group_size : (i+1)*group_size ] = 1.0 
            I_ideal_calib = V_calib.float()@G_ideal 
            I_real_calib = V_calib.float()@G_real  
            E = I_ideal_calib - I_real_calib
            offset += k*E 
        I_cor = I_real + offset
        mae = MAE(I_cor, I_ideal) / (upper-lower)
        mae_list.append(mae.item())

    print(mae_list)