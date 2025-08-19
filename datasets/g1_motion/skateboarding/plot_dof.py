import numpy as np
import joblib
import matplotlib.pyplot as plt
import json
from isaacgym.torch_utils import *
motion_path = 'datasets/g1_motion/skateboarding/push_and_mount/skateboarding_with_board_and_task_label1.txt'


######################## read data from txt ######################3
with open(motion_path, 'r') as f:
    motion_data = json.load(f)
# 创建示例数据 - 1000行×23列的数组
data = torch.tensor(motion_data['Frames'], dtype=torch.float32)

# 99 = root_pos(3) + root_rot(4) + dof_pos(23) + key_pos_local(12) + root_vel_local(3) + root_ang_vel_local(3) + dof_vel(23) + key_vel_local(12) + key_rot_local(16)
pos = data[:170, 0:3]  # 假设第8到36列是23个关节的DOF数据
vel_ = torch.zeros_like(pos, dtype=torch.float32)  # 初始化速度数组
vel_[:-1] = (pos[1:, ]  - pos[:-1, ]  )/0.02
vel_[-1] = vel_[-2]  # 最后一行速度与倒数第二行相同
vel = data[:170, 42:45]  
print(vel[:,2]<0)
print(sum(vel[:,2]<0))
rot_quat = data[:170, 3:7]  # 假设第4到7列是四元数数据
vel = quat_rotate(rot_quat, vel)  

plot_data = torch.cat((vel_, vel), dim=1)  # 合并位置和速度数据

plot_data = data[:, [71]]



##################### read data from pkl #########################
motion_data_path = '/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/recorded_motion_from_host/2025-08-09_17-08-22_g1_amp_vae_multi_task.pkl'
with open(motion_data_path, 'rb') as f:
    motion_data_dict = joblib.load(f)
# motion_data = motion_data_dict['motion0']
first_key = next(iter(motion_data_dict))
motion_data = motion_data_dict[first_key] 
key_body_vel = motion_data['key_body_vel']  
# breakpoint()
left_ankle_vel = np.linalg.norm(key_body_vel[:, :3], axis=1, keepdims=True)
# right_ankle_vel_z = key_body_vel[:, [5]]
left_ankle_force = motion_data['left_ankle_force']
# right_ankle_force = motion_data['right_ankle_force']
left_ankle_force = np.linalg.norm(left_ankle_force[:, :3], axis=1, keepdims=True)
plot_data = torch.tensor(np.stack((left_ankle_vel[:500], left_ankle_force[:500]/1000), axis=1), dtype=torch.float32)
# plot_data = left_ankle_force_z[:499]



################# plot the data ########################
# 创建图形
plt.figure(figsize=(12, 6))  # 设置图形大小

# 绘制23条线
for i in range(plot_data.shape[1]):  # 遍历每一列
    plt.plot(plot_data[:, i], label=f'Line {i+1}')  # 绘制第i条线并添加图例标签

for x_pos in range(0, plot_data.shape[0], 5):  # 从 0 到 999，步长 5
    plt.axvline(x=x_pos, color='gray', linestyle=':', linewidth=0.3, alpha=0.5)  # 灰色细虚线

# 添加图例
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # 将图例放在图形外侧

# 添加标题和坐标轴标签
plt.title('23 Lines with 1000 Points Each')
plt.xlabel('Point Index')
plt.ylabel('Value')

# 调整布局防止图例被遮挡
plt.tight_layout()

# 显示图形
plt.show()