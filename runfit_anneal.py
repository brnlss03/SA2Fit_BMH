import numpy as np
import fitpotential as fit
import random
import pandas as pd
import sys

log_file = open('outputA.log', 'w')
sys.stdout = log_file

result_file1 = open('result1.txt', 'w')
result_file2 = open('result2.txt', 'w')

atom_number = 50
step_number = 10000
T = T_init = 100000 #退火温度
dT = 0.998 #降温速率
#W-W, W-O, W-Na, O-O, Na-O, Na-Na
BMH_arrayb = np.array([[11,12,13,22,23,33],#"pair"0
[1.50475322,3.17023298,4.24108499,6.67908666,8.93517113,11.9533234],#"A"1
[158.204902,324.768902,72.9495484,666.697668,149.753543,33.6376214],#"C"2
[727.530179,1004.55807,59.7570578,1387.07224,82.5112641,4.90825819],#"D"3
[2.20341693,1.23305008,1.27722449,0.262683236,0.306857645,0.351032053],#"sigma"4
[29.5178346,14.0284345,0.373631117,12.401519,0.721329571,0.250142831]]) #"rou"5
Buck_arrayb = np.array([[11,12,13,22,23,33], #"pair"0
            [115.367,54.788,42.380,24.154,19.391,15.568], #"A"1
            [22.951,4.750,0.934,0.983,0.193,0.038], #"C"2
            [0.351,0.368,0.333,0.386,0.348,0.317]]) #"rou"3
PIM_arrayb = np.array([[11,12,13,22,23,33], #"pair"0
           [15,400,10,100,57.7,54.5], #"Bij"1
           [3,1.8,3,1.53,1.55,1.56], #"aerfaij"2
           [47.7,97.22,34.8,222.26,50.14,25.38], #"Cij6"3
           [100,600,94.6,7455.5,272.3,89.5], #"Cij8"4
           [1.5,1.5,1.5,1.7,1.5,1.5], #"bij6"5
           [1,1,1,1.7,1,1], #"bij8"6
           [0,1.258,0,0,1.46,0], #"bij4"7
           [0,1,0,0,2.8,0]]) #"cij4"8
PIM_alphaib = np.array([[0.5000,0.0020,0.4300]])
#变化范围，代表上限（与原参数的比例）
BMH_range = np.array([[0], #"pair"0
           [1], #"A"1
           [0.5], #"C"2
           [0.5], #"D"3
           [0.01], #"sigma"4
           [0.1]]) #"rou"5
Buck_range = np.array([[0], #"pair"0
            [1], #"A"1
            [0.5], #"C"2
            [0.1]]) #"rou"3
PIM_range = np.array([[0], #"pair"0
           [1], #"Bij"1
           [0.5], #"aerfaij"2
           [0.5], #"Cij6"3
           [0.5], #"Cij8"4
           [0.01], #"bij6"5
           [0.01], #"bij8"6
           [0.1], #"bij4"7
           [0.1]]) #"cij4"8
#alpbai_range = np.array([[1]])
r_cut = 50

atom_xyz = np.load('xyz.npy')
atom_list = np.load('atom_list.npy')
total_energy = np.load('total_energy.npy')
box = np.load('box.npy')
rmse_BMH = [[],[]]

min1 = min2 = 100
BMH_arrayf = BMH_arrayb
BMH_array = BMH_arrayb
rows_BMH, cols_BMH = BMH_arrayb.shape
Buck_arrayf = Buck_arrayb
Buck_array = Buck_arrayb
rows_Buck, cols_Buck = Buck_arrayb.shape

r, rv = fit.xyz2r(atom_xyz, atom_number, step_number, box, r_cut)
pair_list = fit.atom2pair(atom_list, atom_number, step_number)
pair_number = fit.pair(atom_number)

rel_AIMDE = fit.relative_potential(total_energy)
step = 0
i_BMH = i_Buck = i_PIM = 0 
for k in range(250):
    T_init *= 0.9
    T = T_init
    while T > 0.001:
        """
        模拟退火算法拟合参数
        """
        BMH_energy = fit.BMH_potential(r[:,k*100*pair_number:(k+1)*100*pair_number], pair_list[:,k*100*pair_number:(k+1)*100*pair_number], atom_number, 100, BMH_array)
        print("BMH_potential为：", np.average(BMH_energy),
          "AIMD_potential为：", np.average(total_energy))
        rel_BMHE = fit.relative_potential(BMH_energy)
        rmse_BMH[0].append(fit.rmse(rel_AIMDE[:,k*100:(k+1)*100], rel_BMHE))
        print(
            "BMHAD:", rmse_BMH[0][step]
            )
        if k > 0:
            accept_chance1 = np.exp(-1000*((rmse_BMH[0][step]*1)-(rmse_BMH[0][i_BMH]*1))/2/T)
            if random.random() < accept_chance1:
                BMH_arrayf = BMH_array
                i_BMH = step
                print("BMH执行更改")
            if rmse_BMH[0][k] < min1:
                result_file1.write(np.array2string(BMH_arrayf) + '\n')
                min1 = rmse_BMH[k]
        BMH_array = fit.randomize_parameters(BMH_arrayb, BMH_arrayf, T, T_init, BMH_range)
        BMH_array = fit.BMH_exlaw(BMH_array)
        step += 1
        print("第", step, "次循环完成，现在温度为：", T)
        sys.stdout.flush()
        result_file1.flush()
        result_file2.flush()
        T *= dT

print(
    "BMH:", BMH_arrayf
    )

sys.stdout = sys.__stdout__
log_file.close()