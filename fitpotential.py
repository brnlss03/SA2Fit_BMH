import numpy as np
from itertools import combinations
import math
from sympy import symbols, diff

#需要预设的参数
#atom_number = 
#step_number = 

#一些物理量的数值
e_q = 1
e_m = 2.718281828459

#阶乘公式
def factorial(n):
    """
    定义阶乘公式, 如3!=3*2*1, 0!=1
    """
    equ_result = np.ones_like(n)
    for i in range(len(n)):
        if n[i] != 0:
            equ_result[i] = np.prod(np.arange(1, n[i]+1))
        else:
            equ_result[i] = 1
    return equ_result

def rmse(y_true, y_pred):
    """
    求解rmse, 第一个AIMD数据, 第二个计算数据
    """
    #print(y_pred[:,1], y_true[:,1])
    return np.sqrt(np.mean((y_pred - y_true)**2))

def periodic_distance(coordi, coordj, box):
    """
    计算周期性边界下原子间的距离
    """
    delta = np.array(coordj) - np.array(coordi)
    box_size = box[0,:]
    for dim in range(3):  # 对于每个维度
        if np.abs(delta[dim]) > 0.5 * box_size[dim]:
            delta[dim] -= np.sign(delta[dim]) * box_size[dim]
    return delta  

#原子数量获得相互作用数量
def pair(n): 
    """
    统计原子对数量, n个原子, 原子对数(n-1)+(n-2)+...+1
    """
    equ_sum = 0
    for i in range(n):
        equ_sum += i
    return equ_sum

#参数pair化
def dict2array(c_dict, pair_list, atom_number, step_number):
    """
    势函数参数根据atom_xyz中顺序(1-2、1-3...1-n...2-n...(n-1)-n), 按step依次排布
    """
    pair_number = pair(atom_number)
    key_number = c_dict.shape[0]
    c_array= np.zeros((key_number, pair_number*step_number))
    for k in range(pair_number*step_number):
        for i in range(c_dict.shape[1]):
            if pair_list[0,k] == c_dict[0,i]:
                c_array[:,k] = c_dict[:,i] 
    #print("c_dict.shape =", c_dict.shape)
    return c_array

def dict2arrayi(c_dict, atom_list, atom_number, step_number):
    """
    极化率alphai更改矩阵格式, 根据atom
    """
    key_number = c_dict.shape[0]
    c_array= np.zeros((key_number, atom_number*step_number))
    for line in range(atom_list.shape[1]):
        i = int(atom_list[0,line]-1)
        c_array[0,line] = c_dict[0,i]
    return c_array

#坐标转为原子间距
def xyz2r(atom_xyz, atom_number, step_number, box, r_cut):
    """
    求原子间距离, r代表sqrt(x^2+y^2+z^2), rv代表向量(x,y,z)
    向量方向i-->j
    顺序也是(1-2、1-3...1-n...2-n...(n-1)-n), 按step依次排布
    """
    pair_number = pair(atom_number)
    r = np.zeros((1,pair_number*step_number))
    rv = rv1 = np.zeros((3, pair_number*step_number))
    for k in range(step_number):
        coordinates = atom_xyz[:,(atom_number*k):(atom_number*(k+1))]
        index = 0
        for (i, j) in combinations(range(atom_number), 2):
            rv1[:, index+k*pair(atom_number)] = periodic_distance(coordinates[:, i],coordinates[:, j], box.T)
            r1 = np.linalg.norm(rv1[:, index+k*pair(atom_number)])
            if r1 <= r_cut:
                rv[:, index+k*pair(atom_number)] = rv1[:, index+k*pair(atom_number)]
                r[0, index+k*pair(atom_number)] = r1
            else:
                rv[:, index+k*pair(atom_number)] = np.array(('inf','inf','inf'))
                r[0, index+k*pair(atom_number)] = 'inf'
            #print(rv[:, index+k*pair(atom_number)])
            index += 1
    return r, rv  # 返回两个值

#原子列表长度与r一致
def atom2pair(atom_list, atom_number, step_number):
    """
    原本atom_list中第一行代表原子种类, 第二行代表对应电荷
    现转为第一行代表原子对类型(i-1)*10+(j-1), 第二、三行分别代表i和j的电荷
    顺序也是(1-2、1-3...1-n...2-n...(n-1)-n), 按step依次排布
    """
    pair_number = pair(atom_number)
    pair_list = np.zeros((3, pair_number*step_number))
    for k in range(step_number):
        coordinates = atom_list[:,(atom_number*k):(atom_number*(k+1))]
        index = 0
        for (i, j) in combinations(range(atom_number), 2):
            if coordinates[0, i] <= coordinates[0, j]:
                pair_list[0, index+k*pair(atom_number)] = coordinates[0, i]*10 + coordinates[0, j]
            else:
                pair_list[0, index+k*pair(atom_number)] = coordinates[0, j]*10 + coordinates[0, i]
            pair_list[1, index+k*pair(atom_number)] = coordinates[1, i]
            pair_list[2, index+k*pair(atom_number)] = coordinates[1, j]
            index += 1
    #print(pair_list[0,:])
    return pair_list

def relative_potential(potential_array):
    """
    绝对能量到相对能量
    """
    ab_potential = potential_array[0,0]
    #print(ab_potential)
    #rows, cols = potential_array.shape
    #ab_matrix = np.full((rows, cols),ab_potential)
    rel_potential = potential_array - ab_potential
    return rel_potential


def randomize_parameters(init_array, now_array, temp_now, temp_init, limits):
    """
    防止随机改变参数中的固定值, 并根据温度调整变化幅度
    """
    mask = np.ones_like(init_array, dtype=bool)
    mask[0, :] = False
    mask[init_array == 0] = False
    rows, cols = init_array.shape
    change_range = np.vstack([limits[:,0]]*cols).T * init_array * np.log10(temp_now+8)
    random_changes = np.random.uniform(-1, 1, init_array.shape).round(3) * change_range
    new_array = now_array + random_changes * mask
    new_array = np.abs(new_array)
    return new_array

def min_row(matrix):
    """
    找到最大值所在的行数
    """
    max_val = np.max(matrix)  # 找到矩阵中的最小值
    min_indices = np.where(matrix == max_val)  # 找到最小值的索引
    min_rows = min_indices[0]  # 获取最小值所在的行数
    return min_rows

def BMH_exlaw(BMH_array):
    BMH_array[1:4,1] = (BMH_array[1:4,0]*BMH_array[1:4,3])**(1/2)
    BMH_array[1:4,2] = (BMH_array[1:4,0]*BMH_array[1:4,5])**(1/2)
    BMH_array[1:4,4] = (BMH_array[1:4,3]*BMH_array[1:4,5])**(1/2)
    BMH_array[4,1] = (BMH_array[4,0]+BMH_array[4,3])/2
    BMH_array[4,2] = (BMH_array[4,0]+BMH_array[4,5])/2
    BMH_array[4,4] = (BMH_array[4,3]+BMH_array[4,5])/2
    BMH_array[5,1] = 1/(1/5/BMH_array[5,0]+4/5/BMH_array[5,3])
    BMH_array[5,2] = 1/(1/3/BMH_array[5,0]+2/3/BMH_array[5,5])
    BMH_array[5,4] = 1/(2/3/BMH_array[5,3]+1/3/BMH_array[5,5])
    return BMH_array

#定义BMH势函数
def BMH_potential(r, pair_list, atom_number, step_number, BMH_array): #array、array、int、int、dict
    """
    求解BMH的势能, 需要原子种类与电荷原始文件, 读取的原始坐标文件, 体系总原子数, 要处理的文件总模拟步数, BMH所需的原始参数
    """
    potential_array = np.zeros((1, step_number))
    pair_number = pair(atom_number)
    BMH_dict = dict2array(BMH_array, pair_list, atom_number, step_number)
    Uc = np.nan_to_num(e_q**2*pair_list[1, :] * pair_list[2, :]/r)
    Ud = np.nan_to_num(-(BMH_dict[2,:])/np.power(r,6) + (BMH_dict[3,:])/np.power(r,8))
    Ur = np.nan_to_num((BMH_dict[1,:])*np.exp(((BMH_dict[4,:])-r)/(BMH_dict[5,:])))
    for step in range(step_number):
        Ucharge = Uc[0,step*pair_number:(step+1)*pair_number].sum()
        Udispersion = Ud[0,step*pair_number:(step+1)*pair_number].sum()
        Urepulsion = Ur[0,step*pair_number:(step+1)*pair_number].sum()
        #print(Ucharge,Udispersion,Urepulsion)
        Energy = Ucharge + Udispersion + Urepulsion
        potential_array[0, step] = Energy
    return potential_array

def BMH_force(r, rv, pair_list, atom_number, step_number, BMH_array):
    """
    求解BMH下每个原子的受力, 需要原子种类与电荷原始文件, 读取的原始坐标文件, 体系总原子数, 要处理的文件总模拟步数, BMH所需的原始参数
    """
    force_array = np.zeros((3, step_number*atom_number))
    pair_number = pair(atom_number)
    BMH_dict = dict2array(BMH_array, pair_list, atom_number, step_number)
    Fc = np.zeros((3, step_number*pair_number))
    Fd = np.zeros((3, step_number*pair_number))
    Fr = np.zeros((3, step_number*pair_number))
    for i in range(3):
        Fc[i,:] = np.nan_to_num(e_q**2*pair_list[1, :] * pair_list[2, :]/np.power(rv[i,:],2))
        Fd[i,:] = np.nan_to_num(-6*(BMH_dict[2,:])/np.power(rv[i,:],7) + 8*(BMH_dict[3,:])/np.power(rv[i,:],9))
        Fr[i,:] = np.nan_to_num((BMH_dict[1,:])/(BMH_dict[5,:])*np.exp((BMH_dict[4,:]-rv[i,:])/(BMH_dict[5,:])))
    for k in range(step_number):
        index = 0
        for (i, j) in combinations(range(atom_number), 2):
            force_array[:,(atom_number*k+i)] += Fc[:,index+k*pair_number] + Fd[:,index+k*pair_number] + Fr[:,index+k*pair_number]
            #print(Fr[:,index+k*pair_number])
            force_array[:,(atom_number*k+j)] -= Fc[:,index+k*pair_number] + Fd[:,index+k*pair_number] + Fr[:,index+k*pair_number]
            index += 1
    return force_array