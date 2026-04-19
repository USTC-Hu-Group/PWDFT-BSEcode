#!/bin/python
import numpy as np
import time

n_exciton = 10
nv = 499
nc = 499
nbse = nv * nc

print('Do DFT')
dftvec_list = []
for i in range(160):
    start = time.perf_counter()
    dftdata = np.loadtxt(f"DFTX{i}").flatten()
    dftvec_tmp = dftdata[2:].reshape(-1, nv+nc, order='F')
    dftvec_list.append(dftvec_tmp)
    end = time.perf_counter()
    print(f"读取DFTX{i}耗时: {end - start:.6f} 秒")
dftvec=np.concatenate(dftvec_list, axis=0)

#DFT
for col_idx in range(dftvec.shape[1]):
    column_data = dftvec[:, col_idx]
    filename = f"wavefun_{col_idx+1}.txt"
    np.savetxt(filename, column_data, fmt='%.20f')
    print(f"已保存 {filename}")
'''
print('do BSE')
bsevec_list = []
for i in range(32):
    start = time.perf_counter()
    bsedata = np.loadtxt(f"BSEX{i}").flatten()
    bsevec_tmp = bsedata[2:].reshape(-1, nbse, order='F')
    bsevec_list.append(bsevec_tmp)
    end = time.perf_counter()
    print(f"读取BSEX{i}耗时: {end - start:.6f} 秒")
bsevec=np.concatenate(bsevec_list, axis=0)
#BSE
for col_idx in range(n_exciton):
    column_data = bsevec[:, col_idx]         
    filename = f"exciton_{col_idx+1}.txt"  
    np.savetxt(filename, column_data, fmt='%.20f')
    print(f"已保存 {filename}")
'''
