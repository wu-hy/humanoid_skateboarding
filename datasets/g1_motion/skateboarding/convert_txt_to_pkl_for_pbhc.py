import numpy as np
import json
from scipy.spatial.transform import Rotation as sRot
import torch
import joblib

# 111 = root_pos(3) + root_rot(4) + dof_pos(29) + key_pos_local(12) + root_vel_local(3) + root_ang_vel_local(3) + dof_vel(29) + key_vel_local(12) + key_rot_local(16)
motion_path = '/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/mount_on_board/0-mount_on_board_own4.txt'
with open(motion_path, 'r') as f:
    motion_data = json.load(f)
motions = np.array(motion_data['Frames'], dtype=np.float32)
# motions = motions[:,:-11]
root_trans_offset = motions[:, 0:3]

# manually adjust motion data
# root_trans_offset[:,2] += 0.05  ###########
# root_trans_offset[:,1] = 0.0  ########## set y to 0.0
# root_trans_offset[:,0] = 0.0  ########## set x to 0.0
root_rot_quat = motions[:, 3:7]
# root_quat_original = sRot.from_quat(root_rot_quat)
# rot_cw_z = sRot.from_euler('z', -np.pi/2, degrees=False)
# root_rot_quat = rot_cw_z * root_quat_original
# root_rot_quat = root_rot_quat.as_quat().astype(np.float32)
dof_pos = motions[:, 7:36]
key_pos_local = motions[:, 36:48]
root_vel_local = motions[:, 48:51]
root_ang_vel_local = motions[:, 51:54]
dof_vel = motions[:, 54:83]
key_vel_local = motions[:, 83:95]
key_rot_local = motions[:, 95:111]
selected_dof_pos = torch.tensor(dof_pos)
selected_dof_vel = torch.tensor(dof_vel)
cols_to_remove = [19, 20, 21, 26, 27, 28] # left and right wrist pitch roll yaw
selected_dof_pos = torch.cat([selected_dof_pos[:, [i]] for i in range(dof_pos.shape[1]) if i not in cols_to_remove], dim=-1) # 23 dof lock wrist
selected_dof_vel = torch.cat([selected_dof_vel[:, [i]] for i in range(dof_vel.shape[1]) if i not in cols_to_remove], dim=-1)
contact_mask = np.zeros((motions.shape[0], 2), dtype=bool)


# 23 dof g1 lock wrist
dof_axis = torch.tensor([
        [0, 1, 0], # 0
        [1, 0, 0], # 1
        [0, 0, 1], # 2
        [0, 1, 0], # 3
        [0, 1, 0], # 4
        [1, 0, 0], # 5
        [0, 1, 0], # 6
        [1, 0, 0], # 7
        [0, 0, 1], # 8
        [0, 1, 0], # 9
        [0, 1, 0], # 10
        [1, 0, 0], # 11
        [0, 0, 1], # 12
        [1, 0, 0], # 13
        [0, 1, 0], # 14
        [0, 1, 0], # 15
        [1, 0, 0], # 16
        [0, 0, 1], # 17
        [0, 1, 0], # 18
        [0, 1, 0], # 19
        [1, 0, 0], # 20
        [0, 0, 1], # 21
        [0, 1, 0]]) # 22
dof_pose_aa = dof_axis * selected_dof_pos.unsqueeze(-1)  # (N, 23, 3)
root_rot_aa = sRot.from_quat(root_rot_quat).as_rotvec().astype(np.float32)  # (N, 3)
pose_aa = torch.cat([torch.tensor(root_rot_aa).unsqueeze(1), dof_pose_aa, torch.zeros(dof_pose_aa.shape[0], 5, 3)], dim=1)  # assume num_augment_joint 5


data_dump = {
            "root_trans_offset": root_trans_offset,
            "pose_aa": pose_aa.squeeze().numpy(),
            "dof": selected_dof_pos.squeeze().detach().numpy(),
            "root_rot": root_rot_quat.squeeze(),
            # "smpl_joints": joints_dump,  (required when running vis_q_mj.py red markers at joints as reference in the original smpl motion)
            "fps": 30,
            "contact_mask": contact_mask
        }

dumped_file = 'datasets/g1_motion/skateboarding/0-mount_on_board_own4.pkl'
all_data = {}
all_data['0-mount_on_board_own4'] = data_dump
print(dumped_file)
joblib.dump(all_data, dumped_file)