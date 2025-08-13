import torch 
subarray_size = 512 


for p in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] : 
    for i in range (subarray_size) : 
        ############# input vector generation ###############
        one_ratio = i/subarray_size
        k = round(p*one_ratio) / p 
        print("p is ", p, "k is ", k)
