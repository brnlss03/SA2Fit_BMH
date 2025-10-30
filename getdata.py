import pandas as pd
import numpy as np
import re
import fitpotential as fit

atom_number = 50
step_number = 10000
r_cut = 20

atom_xyz = np.zeros((3, atom_number*step_number))
atom_list = np.zeros((2, atom_number*step_number))
total_energy = np.zeros((1, step_number))
atom_force = np.zeros((3, atom_number*step_number))
box = np.zeros((3,1))
i_xyz = i_list = i_energy = i_force = start = 0

charge_dict = {"W":[6], "O":[-2], "Na":[1]}
file_path_log = '../6Na2WO4-2WO3-20000.log'
file_path_pos = '../6Na2WO4-2WO3-20000-pos-1.xyz'

with open(file_path_log, 'r') as file:
    for line in file:
        if re.match(r'\s+CELL\| Vector a \[angstrom\]:\s+(-?\d+\.\d{3})\s+(-?\d+\.\d{3})\s+(-?\d+\.\d{3})\s+\|a\| =\s+(-?\d+\.\d{6})\s+',line):
            box_length = line.split()
            box[0,0] = box_length[9]
        if re.match(r'\s+CELL\| Vector b \[angstrom\]:\s+(-?\d+\.\d{3})\s+(-?\d+\.\d{3})\s+(-?\d+\.\d{3})\s+\|b\| =\s+(-?\d+\.\d{6})\s+',line):
            box_length = line.split()
            box[1,0] = box_length[9]
        if re.match(r'\s+CELL\| Vector c \[angstrom\]:\s+(-?\d+\.\d{3})\s+(-?\d+\.\d{3})\s+(-?\d+\.\d{3})\s+\|c\| =\s+(-?\d+\.\d{6})\s+',line):
            box_length = line.split()
            box[2,0] = box_length[9]
        if re.search(r'MD_INI', line):
            start = 1
        if re.search(r'ENERGY\| Total FORCE_EVAL \( QS \) energy \[a\.u\.\]:\s+(-?\d+\.\d+)', line) and start == 1:
            total_energy[0,i_energy] = float(re.search(r'ENERGY\| Total FORCE_EVAL \( QS \) energy \[a\.u\.\]:\s+(-?\d+\.\d+)', line).group(1))
            i_energy += 1
            print("第",i_energy ,"步，读取总能量为：", float(re.search(r'ENERGY\| Total FORCE_EVAL \( QS \) energy \[a\.u\.\]:\s+(-?\d+\.\d+)', line).group(1)))
        if re.match(r"\s+\d+\s+\d{1}\s+\w+\s+(-?\d+\.\d{8})\s+(-?\d+\.\d{8})\s+(-?\d+\.\d{8})", line) and start == 1:
            split = line.split()
            atom_list[0,i_list] = split[1]
            atom_list[1,i_list] = charge_dict[split[2]][0]
            i_list += 1
            atom_force[0,i_force] = split[3]
            atom_force[1,i_force] = split[4]
            atom_force[2,i_force] = split[5]
            i_force += 1
        if i_energy == step_number and i_list == step_number*atom_number and i_force == step_number*atom_number:
            break

start = 0
with open(file_path_pos, 'r') as file:
    for line in file:
        if re.search(r' i =        1', line):
            start = 1
        if re.match(r'\s+(\w+)\s+(-?\d+\.\d{10})\s+(-?\d+\.\d{10})\s+(-?\d+\.\d{10})', line) and start == 1:
            split = line.split()
            atom_xyz[0,i_xyz] = split[1]
            atom_xyz[1,i_xyz] = split[2]
            atom_xyz[2,i_xyz] = split[3]
            i_xyz += 1
            print("第",i_xyz/atom_number ,"步", line)
        if i_xyz ==  atom_number*step_number:
            break

# 计算初始 RMSE
r, rv = fit.xyz2r(atom_xyz, atom_number, step_number, box, r_cut)
pair_list = fit.atom2pair(atom_list, atom_number, step_number)
rel_AIMDE = fit.relative_potential(total_energy)
pair_number = int(fit.pair(atom_number))

#随机打乱原矩阵
shuffled_matrix1 = np.eye(step_number)
np.random.shuffle(shuffled_matrix1)
block = np.ones((pair_number,pair_number))
pair_list1 = np.zeros_like(pair_list)
r1 = np.zeros_like(r)
rel_AIMDE = np.dot(rel_AIMDE,shuffled_matrix1)
for i in range(step_number):
    for j in range(step_number):
        if shuffled_matrix1[i,j] == 1:
            pair_list1[:,i*pair_number:(i+1)*pair_number] = pair_list[:,j*pair_number:(j+1)*pair_number]
            r1[:,i*pair_number:(i+1)*pair_number] = r[:,j*pair_number:(j+1)*pair_number]
r = r1
pair_list = pair_list1

np.save('rel_AIMDE.npy', rel_AIMDE)
np.save('pair_list.npy', pair_list)
np.save('r.npy', r)