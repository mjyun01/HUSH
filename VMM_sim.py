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
############# input vector generation ###############
V_calib = torch.ones(subarray_size).to(device)  
V_in = create_tensor_with_ratio(subarray_size, one_ratio).to(device)  
############# Weight matrix generation ###############
#W_sample = torch.randn(subarray_size , subarray_size).to(device) 
#sw = (2**W_bits-1)/(2 * torch.max(torch.abs(W_sample)))  
# weight = W_sample * sw 
W_sample = torch.randint ( low = -1*2**(W_bits-1), high = 2**(W_bits-1), size=(subarray_size , subarray_size) ).float().to(device)
weightQ = torch.clip( torch.round(W_sample), -1*2**(W_bits-1) , 2**(W_bits-1)-1  ).to(device)  
weight = weightQ / ( 2**W_bits )
W_decimal = torch.round ((2**W_bits) * (weight + 0.5 )) 

if(subarray_size) < 16 : 
    print("============V_IN=============")
    print(V_in)
    print("============weightQ=============")
    print(weightQ)
 
    print("============weight=============")
    print(weight)
    print("============ideal answer========")
    print(V_in.float()@weight)
############# mapping into conductance ################ 

remainder = torch.fmod(W_decimal, cellRange)  
remainder = torch.tensor(remainder , dtype = torch.long ).to(device)
G_ideal = cond_ideal[remainder].to(device)  
G_real = cond_real[remainder].to(device)  

Variance_Array = torch.normal(2., torch.full(W_sample.size(), 2.0)).to(device)
G_real += Variance_Array 

'''Variance_Array = torch.zeros( [2**int(CellBit), subarray_size, subarray_size] , dtype=torch.float).to(device)
for t in range (0, 2**int(CellBit)) : 
    Variance_Array[t] = torch.normal(0., torch.full(W_sample.size(), vari[t]))
    G_real = torch.where(remainder == t, G_real + Variance_Array[t], G_real) '''
    #print(G_real)
#################### ideal output ######################
dummyP = torch.zeros_like(W_sample) 
dummyP[:, :] = (upper + lower )/ 2
test_output = torch.matmul(V_in.float(), weight.float()) 

I_ideal_calib = V_calib.float()@G_ideal 
I_real_calib = V_calib.float()@G_real 

E = I_ideal_calib - I_real_calib 
if(subarray_size) < 16 : 
    print("============correction vector E=============")
    print(E)
#################### real multiplication ######################
I_dummy = ( V_in.float()@dummyP )
I_ideal = V_in.float()@G_ideal
I_real = V_in.float()@G_real 

if(subarray_size) < 16 : 
    # print("============V_IN=============")
    # print(V_in)
    print("============G_real=============")
    print(G_real)
    print("============ideal answer========")
    print(I_ideal)


I_cor = torch.zeros_like(test_output)

for k in [0.25, 0.50, 0.75] : 
    I_cor = I_real + k*E 
    if(subarray_size) < 2 : 
        print( )
        print("============I_cor========")
   
        print(I_cor)
    
    mae = MAE(I_cor, I_ideal) / (upper-lower)
    print("k is ", k, ": mae is :", mae) 

 