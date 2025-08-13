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
W_bits = 4
CellBit = 4
cellRange = 2**CellBit

parser.add_argument('--ratio_1',     type = float, default=0.5)
parser.add_argument('--quant_k',     type = float, default=2)
args    = parser.parse_args()
one_ratio = args.ratio_1
quant_k = args.quant_k
### 4bit cell, initial 

# print( "============== simulation information ================" )
# print(" W_bits =", CellBit)
# #print(" vari = ", vari )
# print(" Array Size = ", subarray_size) 
# print(" one_ratio = ",  one_ratio)
# print( "======================================================" )

#############Conductance information ###############
cond_real =   torch.tensor( [2.11e-08/2.82e-06, 9.58e-08/2.82e-06, 1.96e-07/2.82e-06, 3.44e-07/2.82e-06, 5.43e-07/2.82e-06, 
                          7.54e-07/2.82e-06, 9.81e-07/2.82e-06, 1.18e-06/2.82e-06, 1.40e-06/2.82e-06, 1.61e-06/2.82e-06, 
                          1.84e-06/2.82e-06, 2.08e-06/2.82e-06, 2.31e-06/2.82e-06, 2.49e-06/2.82e-06, 2.66e-06/2.82e-06, 2.82e-06/2.82e-06]).to(device)
vari =  torch.tensor([3.48e-09/2.82e-06, 1.44e-09/2.82e-06 ,2.93e-09/2.82e-06 ,3.76e-09/2.82e-06, 
        3.42e-09/2.82e-06, 4.17e-09/2.82e-06 , 2.51e-09/2.82e-06 , 3.18e-09/2.82e-06,
        4.94e-09/2.82e-06, 8.94e-09/2.82e-06, 7.80e-09/2.82e-06 , 8.60e-09/2.82e-06 , 
        7.15e-09/2.82e-06, 4.50e-09/2.82e-06, 5.0e-09/2.82e-06, 4.02e-09/2.82e-06]).to(device)
upper = cond_real[-1] 
lower = cond_real[0]

cond_ideal = torch.zeros_like(cond_real)
scale = (upper-lower) / (cellRange-1)
cond_ideal = lower + torch.arange(cellRange).to(device) * scale 
############# input vector generation ###############
V_calib = torch.ones(subarray_size).to(device)  
############# Weight matrix generation ###############

W_sample = torch.randint ( low = -1*2**(W_bits-1), high = 2**(W_bits-1), size=(subarray_size , subarray_size) ).float().to(device)
weightQ = torch.clip( torch.round(W_sample), -1*2**(W_bits-1) , 2**(W_bits-1)-1  ).to(device)  
weight = weightQ / ( 2**W_bits )
W_decimal = torch.round ((2**W_bits) * (weight + 0.5 )) 
 
############# mapping into conductance ################ 

remainder = torch.fmod(W_decimal, cellRange)  
remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
G_ideal = cond_ideal[remainder].to(device)  
G_real = cond_real[remainder].to(device)  

Variance_Array = torch.zeros( [2**int(CellBit), subarray_size, subarray_size] , dtype=torch.float).to(device)
for t in range (0, 2**int(CellBit)) : 
    Variance_Array[t] = torch.normal(0., torch.full(W_sample.size(), vari[t]))
    G_real = torch.where(remainder == t, G_real + Variance_Array[t], G_real) 

#G_real += Variance_Array 

#################### ideal output ######################
dummyP = torch.zeros_like(W_sample) 
dummyP[:, :] = (upper + lower )/ 2
MAE_ALL =0 
for p in torch.arange (0.0, 1.0+1/512, 1/512) : 
    one_ratio = p
    V_in = create_tensor_with_ratio(subarray_size, one_ratio).to(device)  
    test_output = torch.matmul(V_in.float(), weight.float()) 

    I_ideal_calib = V_calib.float()@G_ideal 
    I_real_calib = V_calib.float()@G_real 

    E = I_real_calib - I_ideal_calib  
#################### real multiplication ######################

 
    I_dummy = ( V_in.float()@dummyP )
    I_ideal = V_in.float()@G_ideal
    I_real = V_in.float()@G_real 
 
    I_cor = torch.zeros_like(test_output)  
    k = torch.round(p*quant_k)/quant_k
    I_cor = I_real - k*E 
    mae = MAE(I_cor, I_ideal) / (upper-lower)
    MAE_ALL += mae 

print(MAE_ALL/512)

    