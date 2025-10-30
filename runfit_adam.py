import numpy as np
import fitpotential as fit
import pandas as pd
import sys
import matplotlib.pyplot as plt

# 日志文件
log_file = open('output3.log', 'w')
sys.stdout = log_file

# 结果文件
result_file1 = open('result13.txt', 'w')

# 参数初始化
atom_number = 50
step_number = 10000
r_cut = 20
batch = 10

# 加载数据
rel_AIMDE = np.load('rel_AIMDE.npy')
pair_list = np.load('pair_list.npy')
r = np.load('r.npy')

# 初始化参数
BMH_arrayb =np.array([[11,12,13,22,23,33], #"pair"0
           [0.0096907,0.0077528,0.0096907,0.0058149,0.0077528,0.0096907], #"A"1
           [0.55737,1.10098,0.14655,2.85567,0.25690,0.03853], #"C"2
           [0.55049,1.67441,0.10051,5.73428,0.31883,0.01835], #"D"3
           [2.926,3.048,2.633,3.17,2.755,2.34], #"sigma"4
           [0.337,0.337,0.327,0.337,0.317,0.317]]) #"rou"5

# 初始化 Adam 参数
learning_rate = 0.01
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-6

# 初始化变量
BMH_array = BMH_arrayb.copy()
m_BMH = np.zeros_like(BMH_array)
v_BMH = np.zeros_like(BMH_array)

# 计算初始 RMSE
#r, rv = fit.xyz2r(atom_xyz, atom_number, step_number, box, r_cut)
#pair_list = fit.atom2pair(atom_list, atom_number, step_number)
#rel_AIMDE = fit.relative_potential(total_energy)
pair_number = int(fit.pair(atom_number))

#随机打乱原矩阵
shuffled_matrix1 = np.eye(step_number)
np.random.shuffle(shuffled_matrix1)
block = np.ones((pair_number,pair_number))
pair_list1 = np.zeros_like(pair_list)
r1 = np.zeros_like(r)
rel_AIMDE1 = np.dot(rel_AIMDE,shuffled_matrix1)
for i in range(step_number):
    for j in range(step_number):
        if shuffled_matrix1[i,j] == 1:
            pair_list1[:,i*pair_number:(i+1)*pair_number] = pair_list[:,j*pair_number:(j+1)*pair_number]
            r1[:,i*pair_number:(i+1)*pair_number] = r[:,j*pair_number:(j+1)*pair_number]
r = r1
pair_list = pair_list1

# 存储 RMSE 用于可视化
rmse_BMH_history = []
#rmse_Buck_history = []
step = 0
# Adam 优化
rmse_BMH = 15
rmse_before = 10
for k in range(int(step_number/batch)):
    # 计算当前能量和 RMSE
    #while rmse_BMH >= rmse_before:
    while rmse_BMH > 0.03:
        step += 1
        BMH_energy = fit.BMH_potential(r[:,k*batch*pair_number:(k+1)*batch*pair_number], pair_list[:,k*batch*pair_number:(k+1)*batch*pair_number], atom_number, batch, BMH_array)
        
        rel_BMHE = fit.relative_potential(BMH_energy)
        
        rmse_BMH = fit.rmse(rel_AIMDE[:,k*batch:(k+1)*batch], rel_BMHE)
        
        rmse_BMH_history.append(rmse_BMH)
    
        # 打印当前 RMSE
        print(f"Step {step}: BMH RMSE = {rmse_BMH}")
    
        # 计算梯度（数值梯度近似）
        def compute_gradient(array, potential_func, batch, delta=1e-5):
            gradient = np.zeros_like(array)
            for i in range(array.shape[0]):
                for j in range(array.shape[1]):
                    array[i, j] += delta
                    energy_plus = potential_func(r[:,k*batch*pair_number:(k+1)*batch*pair_number], pair_list[:,k*batch*pair_number:(k+1)*batch*pair_number], atom_number, batch, array)
                    rel_plus = fit.relative_potential(energy_plus)
                    rmse_plus = fit.rmse(rel_AIMDE[:,k*batch:(k+1)*batch], rel_plus)
                    
                    array[i, j] -= 2 * delta
                    energy_minus = potential_func(r[:,k*batch*pair_number:(k+1)*batch*pair_number], pair_list[:,k*batch*pair_number:(k+1)*batch*pair_number], atom_number, batch, array)
                    rel_minus = fit.relative_potential(energy_minus)
                    rmse_minus = fit.rmse(rel_AIMDE[:,k*batch:(k+1)*batch], rel_minus)
                
                    array[i, j] += delta  # 恢复原值
                    gradient[i, j] = (rmse_plus - rmse_minus) / (2 * delta)
            return gradient
    
        grad_BMH = compute_gradient(BMH_array, fit.BMH_potential, batch)
    
        # Adam 更新
        m_BMH = beta1 * m_BMH + (1 - beta1) * grad_BMH
        v_BMH = beta2 * v_BMH + (1 - beta2) * (grad_BMH ** 2)
        m_hat_BMH = m_BMH / (1 - beta1 ** (k + 1))
        v_hat_BMH = v_BMH / (1 - beta2 ** (k + 1))
        BMH_array -= np.nan_to_num(learning_rate * m_hat_BMH / (np.sqrt(v_hat_BMH) + epsilon))
        BMH_array[5,:] = np.abs(BMH_array[5,:])
        sys.stdout.flush()
    # 保存结果
    result_file1.write(np.array2string(BMH_array) + '\n')
    result_file1.flush()
    energy_all = fit.BMH_potential(r, pair_list, atom_number, step_number, BMH_array)
    rel_all = fit.relative_potential(energy_all)
    rmse_all = fit.rmse(rel_AIMDE, rel_all)
    print(f"第{k}个batch收敛结束, 总RMSE={rmse_all}")
    rmse_before = rmse_BMH

result_file1.write(np.array2string(BMH_array) + '\n')

# 可视化 RMSE
plt.plot(rmse_BMH_history, label="BMH RMSE")
plt.xlabel("Step")
plt.ylabel("RMSE")
plt.legend()
plt.title("Training Process")
plt.savefig("training_curve.png")
plt.show()

# 关闭文件
log_file.close()
result_file1.close()
sys.stdout = sys.__stdout__