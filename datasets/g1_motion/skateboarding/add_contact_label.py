import numpy as np
import json


def quaternion_to_rpy(q):
    """
    将四元数（xyzw顺序）转换为RPY角（Roll, Pitch, Yaw），支持批量处理。
    
    参数:
        q: 四元数数组，shape=(..., 4)，最后一维顺序为[x, y, z, w]。
    
    返回:
        roll, pitch, yaw: 欧拉角（弧度），形状均为(...,)。
    """
    # 提取四元数分量（支持批量）
    x, y, z, w = np.moveaxis(q, -1, 0)  # 将最后一维移到第0维
    
    # 计算Roll (φ)
    roll = np.arctan2(2 * (w * x + y * z), 
                      1 - 2 * (x**2 + y**2))
    
    # 计算Pitch (θ)
    pitch = np.arcsin(2 * (w * y - z * x))
    
    # 计算Yaw (ψ)
    yaw = np.arctan2(2 * (w * z + x * y), 
                     1 - 2 * (y**2 + z**2))
    
    return roll, pitch, yaw

def dict_to_string(a):
    res = "{\n"
    # 缩进
    indent = 0
    # 当前的遍历的位置
    index = 0
    # 当前字典(json数据) 的可迭代长度
    keyLen = len(a.keys())

    # print("a.keys():", a.keys())

    for i in a:
        # 得到当前值
        info = a[i]
        # 获取到当前值的类型
        dataTp = type(info)
        # 给末尾添加的额外元素
        endStr = ",\n"
        # 如果当前值是数组, 需要特殊处理
        if dataTp == list:
            # 判断数组的第一个元素是否是 二维数组,这里只实现 二维数组的方法, 一维数组直接写入, 其他多维的数组方法同理
            # 实现的功能是保存 用二维数组渲染的游戏地图, 所以子元素的类型都一致,只用判断一个就行
            if type(info[0]) == list:
                info = "[\n"
                lIndex = 0
                # 属于更下一级的子元素, 缩进需要再进一步
                indent = 2
                for ci in a[i]:
                    # print("ci:", ci)
                    # print("a[i]:", a[i])
                    # 判断是否到了迭代的末尾, 末尾的数据就不用加 逗号和换行了
                    if lIndex == len(a[i]) -1:
                        endStr = ""
                    # else:
                    info += " "*indent+f"{ci}{endStr}"

                    # print("info:", info)
                    # 遍历位置+1
                    lIndex += 1
                    
                info += "\n]"
                endStr = ",\n"
                #  结束二维数组的处理之后, 将缩进改回来
                indent = 0
        # 根据当前行的数据类型判断是否需要 加上双引号包裹起来
        if dataTp != dict and dataTp != list:
            info = f'"{info}"'

        if index == keyLen -1:
            endStr = ""
        # 将当前行的最终数据追加到res
        res += " "*indent+f'"{i}": {info}{endStr}'
        index += 1

    res += "\n}"
    return res

# for 29dof g1
# 111 = root_pos(3) + root_rot(4) + dof_pos(29) + key_pos_local(12) + root_vel_local(3) + root_ang_vel_local(3) + dof_vel(29) + key_vel_local(12) + key_rot_local(16)
# cols_to_remove = [19, 20, 21, 26, 27, 28] # left and right wrist pitch roll yaw for 29 dof g1
motion_path = 'datasets/g1_motion/skateboarding/recorded_motion_from_host/converted_txt_for_amp/mount_on_board_record_with_board4.txt'
motion_path = 'datasets/g1_motion/skateboarding/step_onto_board/0-step_onto_board_test.txt'
with open(motion_path, 'r') as f:
    motion_data = json.load(f)
motions = np.array(motion_data['Frames'])
num_frames = motions.shape[0]

# new_motions = motions.copy()
cols_to_remove = [26, 27, 28, 33, 34, 35, 73, 74, 75, 80, 81, 82] # left and right wrist dof & dof_vel
new_motions = np.delete(motions, cols_to_remove, axis=1)

# new_motions = np.concatenate([motions[:, [i]] for i in range(motions.shape[1]) if i not in cols_to_remove], axis=-1)

new_motions[:, 27] -=  0.1
motions = new_motions.copy()


# base_quat = motions[:, 3:7]
# roll, pitch, yaw = quaternion_to_rpy(base_quat)

# hip_pitch = motions[:, 13]
# knee_pitch = motions[:, 16]


# motions[:, 17] = np.round(-hip_pitch - knee_pitch - pitch, 5)

# right_ankle_pitch = motions[:, 17]
# right_ankle_vel = (right_ankle_pitch[1:] - right_ankle_pitch[:-1]) / np.float32([motion_data['FrameDuration']])
# right_ankle_vel = np.concatenate((right_ankle_vel, right_ankle_vel[[-1]]), axis=0)

# motions[:, 64] = np.round(right_ankle_vel, 5)

# right_foot_on_floor = np.zeros((num_frames, 1), dtype=bool)
# right_foot_on_board = np.ones((num_frames, 1), dtype=bool)

# # manually annotate the contact labels for the right foot, only for this specific motion
# left_foot_on_floor = np.concatenate((np.ones((28, 1)), np.zeros((23, 1)), np.ones((8, 1)), np.zeros((24, 1)), np.ones((8, 1)), np.zeros((17, 1))), axis=0)
# left_foot_on_board = np.zeros((num_frames, 1), dtype=bool)

# contact_labels = np.concatenate((left_foot_on_floor, left_foot_on_board, right_foot_on_floor, right_foot_on_board), axis=1)

# motions = np.concatenate((motions, contact_labels), axis=1)
task_labels = np.zeros((num_frames, 2), dtype=int)  # hot key encoding for task labels
task_labels[:, 1] = 1  # task 0: push   task 1: mount
motions = np.concatenate((motions, task_labels), axis=1)
print("motions.shape:", motions.shape)
motion_data['Frames'] = motions.tolist()
output_path = 'datasets/g1_motion/skateboarding/step_onto_board/0-step_onto_board_23dof.txt'
with open(output_path, 'w') as f:
    f.write(dict_to_string(motion_data))
print(f"Contact labels added and saved to {output_path}")