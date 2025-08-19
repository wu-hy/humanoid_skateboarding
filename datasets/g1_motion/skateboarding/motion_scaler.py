import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp
import joblib
import matplotlib.pyplot as plt
import torch

# 23 dof g1 lock wrist
dof_axis = np.array([
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0]], dtype=np.float32)

class MotionScaler:
    def __init__(self, motion_data=None, speed_factor=1.0, output_path=None):
        self.motion_data = motion_data
        self.original_fps = motion_data['fps']
        self.original_dt = 1.0 / self.original_fps
        self.speed_factor = speed_factor
        self.n_frames = motion_data['root_trans_offset'].shape[0]
        self.root_pos = motion_data['root_trans_offset']
        self.output_path = output_path
        # self.root_lin_vel = motion_data['root_lin_vel']
        self.root_rot = motion_data['root_rot']
        self.root_lin_vel = motion_data['root_lin_vel']
        self.root_ang_vel = motion_data['root_ang_vel']
        self.dof_pos = motion_data['dof']
        self.dof_vel = motion_data['dof_vel']
        self.key_body_pos = motion_data['key_body_pos']
        self.key_body_rot = motion_data['key_body_rot']
        self.key_body_vel = motion_data['key_body_vel']
        self.board_root_pos = motion_data['board_root_pos']
        self.board_root_rot = motion_data['board_root_rot']
        self.original_time = (self.n_frames - 1) / self.original_fps
        self.original_timesteps = np.linspace(0, self.n_frames - 1, self.n_frames) / self.original_fps
        # breakpoint()

    def quat_diff_to_ang_vel(self, quaternions, dt):
        """
        向量化实现的四元数差分计算角速度
        """
        # 归一化四元数
        quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
        
        # 初始化角速度数组
        ang_vel = np.zeros((len(quaternions), 3))
        
        # 计算相对四元数 (q[i+1] ⊗ q[i]^-1)
        q_inv = np.zeros_like(quaternions)
        q_inv[:, 0] = quaternions[:, 0]  # 实部
        q_inv[:, 1:] = -quaternions[:, 1:]  # 虚部
        
        # 中间点使用中心差分
        q_rel = Rotation.from_quat(quaternions[2:]) * Rotation.from_quat(q_inv[:-2])
        ang_vel[1:-1] = q_rel.as_rotvec() / (2 * dt)
        
        # 起点使用前向差分
        q_rel = Rotation.from_quat(quaternions[1]) * Rotation.from_quat(q_inv[0])
        ang_vel[0] = q_rel.as_rotvec() / dt
        
        # 终点使用后向差分
        q_rel = Rotation.from_quat(quaternions[-1]) * Rotation.from_quat(q_inv[-2])
        ang_vel[-1] = q_rel.as_rotvec() / dt
        
        return ang_vel

    def pos_diff_to_vel(self, positions, dt):
        """
        向量化实现的中心差分计算速度
        """
        n = len(positions)
        vel = np.zeros_like(positions)

        # 中间点使用中心差分
        vel[1:-1] = (positions[2:] - positions[:-2]) / (2.0 * dt)

        # 起点使用前向差分
        vel[0] = (positions[1] - positions[0]) / dt

        # 终点使用后向差分
        vel[-1] = (positions[-1] - positions[-2]) / dt

        return vel

    def _interpolate_position(self, positions, lin_velocities=None):
        if self.speed_factor < 1.0:  # Slow down the motion
            new_num_frames = int(self.n_frames / self.speed_factor)
            new_timesteps = np.linspace(0, self.original_time, new_num_frames)
            if lin_velocities is None:
                # 计算线速度
                lin_velocities = self.pos_diff_to_vel(positions, self.original_dt)

            # 使用 CubicHermiteSpline 插值
            interp = CubicHermiteSpline(self.original_timesteps, positions, lin_velocities)
            return interp(new_timesteps)
    
    def _interpolate_rotation(self, quaternions):
        if self.speed_factor < 1.0:
            new_num_frames = int(self.n_frames / self.speed_factor)
            new_timesteps = np.linspace(0, self.original_time, new_num_frames)
            rotations = Rotation.from_quat(quaternions[:, [3, 0, 1, 2]])  # Convert to scipy Rotation format (w, x, y, z)
            slerp = Slerp(self.original_timesteps, rotations)
            return slerp(new_timesteps).as_quat()[:, [1, 2, 3, 0]]  # Convert back to (x, y, z, w) format
    
    def _interpolate_dof(self, dof_pos, dof_vel=None):
        if self.speed_factor < 1.0:
            new_num_frames = int(self.n_frames / self.speed_factor)
            new_timesteps = np.linspace(0, self.original_time, new_num_frames)
            if dof_vel is None:
                # 计算关节速度
                dof_vel = self.pos_diff_to_vel(dof_pos, self.original_dt)
            # 使用 CubicHermiteSpline 插值
            interp = CubicHermiteSpline(self.original_timesteps, dof_pos, dof_vel)
            return interp(new_timesteps)
    
    def interpolate_velocities(self, velocities):
        """
        hard code for 2x interpolation
        args:
            velocities: original velocity, shape (N, D)

        returns:
            new_velocities: velocitiy after interpolation, shape (2N, D)
        """
        N, D = velocities.shape
        
        original_velocities_half = velocities / 2
        
        interpolated = (velocities[:-1] + velocities[1:]) / 4
        interpolated = np.vstack([interpolated, interpolated[-1]]) # Repeat the last interpolated value to match the size
        
        new_velocities = np.zeros((2 * N, D))
        
        new_velocities[0::2] = original_velocities_half  
        new_velocities[1::2] = interpolated              
        
        if N > 1:
            new_velocities[-1] = original_velocities_half[-1]
        
        return new_velocities

        
    def scale_motion(self):
        if self.speed_factor < 1.0:
            new_num_frames = int(self.n_frames / self.speed_factor)
            scaled_positions = self._interpolate_position(self.root_pos).astype(np.float32)
            assert scaled_positions.shape[0] == new_num_frames, f"Scaled positions shape mismatch: {scaled_positions.shape[0]} != {new_num_frames}"
            scaled_rotations = self._interpolate_rotation(self.root_rot).astype(np.float32)
            scaled_dof_pos = self._interpolate_dof(self.dof_pos).astype(np.float32)
            scaled_key_body_pos = np.zeros((new_num_frames, 12), dtype=np.float32) # two ankles and two wrists
            scaled_key_body_pos[:, 0:3] = self._interpolate_position(self.key_body_pos[:, 0:3]).astype(np.float32)
            scaled_key_body_pos[:, 3:6] = self._interpolate_position(self.key_body_pos[:, 3:6]).astype(np.float32)
            scaled_key_body_rot = np.zeros((new_num_frames, 16), dtype=np.float32)
            scaled_key_body_rot[:, 0:4] = self._interpolate_rotation(self.key_body_rot[:, 0:4]).astype(np.float32)
            scaled_key_body_rot[:, 4:8] = self._interpolate_rotation(self.key_body_rot[:, 4:8]).astype(np.float32)

            # scaled_lin_vel = self.pos_diff_to_vel(scaled_positions, self.original_dt).astype(np.float32)
            # scaled_ang_vel = self.quat_diff_to_ang_vel(scaled_rotations, self.original_dt).astype(np.float32)
            scaled_lin_vel = self.interpolate_velocities(self.root_lin_vel).astype(np.float32)
            scaled_ang_vel = self.interpolate_velocities(self.root_ang_vel).astype(np.float32)
            
            # scaled_dof_vel = self.pos_diff_to_vel(scaled_dof_pos, self.original_dt).astype(np.float32)
            scaled_dof_vel = self.interpolate_velocities(self.dof_vel).astype(np.float32)
            scaled_key_body_vel = np.zeros((new_num_frames, 12), dtype=np.float32)
            # scaled_key_body_vel[:, 0:3] = self.pos_diff_to_vel(scaled_key_body_pos[:, 0:3], self.original_dt).astype(np.float32)
            # scaled_key_body_vel[:, 3:6] = self.pos_diff_to_vel(scaled_key_body_pos[:, 3:6], self.original_dt).astype(np.float32)
            scaled_key_body_vel[:, 0:3] = self.interpolate_velocities(self.key_body_vel[:, 0:3]).astype(np.float32)
            scaled_key_body_vel[:, 3:6] = self.interpolate_velocities(self.key_body_vel[:, 3:6]).astype(np.float32)

            ### board state in global frame
            scaled_board_root_pos = self._interpolate_position(self.board_root_pos).astype(np.float32)
            scaled_board_root_rot = self._interpolate_rotation(self.board_root_rot).astype(np.float32)
            # scaled_board_root_vel = self.pos_diff_to_vel(scaled_board_root_pos, self.original_dt).astype(np.float32)
            # scaled_board_root_ang_vel = self.quat_diff_to_ang_vel(scaled_board_root_rot, self.original_dt).astype(np.float32)
            scaled_board_root_vel = self.interpolate_velocities(self.motion_data['board_root_vel']).astype(np.float32)
            scaled_board_root_ang_vel = self.interpolate_velocities(self.motion_data['board_root_ang_vel']).astype(np.float32)

            root_rot_aa = Rotation.from_quat(scaled_rotations).as_rotvec().astype(np.float32)
            dof_pose_aa = dof_axis * np.expand_dims(scaled_dof_pos, axis=2)
            pose_aa = np.concatenate([root_rot_aa[:, np.newaxis,:], dof_pose_aa, np.zeros((dof_pose_aa.shape[0], 3, 3), dtype=np.float32)], axis=1) # assume num_augment_joint 3
            # breakpoint()
            data_dump = {
            "root_trans_offset": scaled_positions,
            "root_rot": scaled_rotations,
            "root_lin_vel": scaled_lin_vel,
            "root_ang_vel": scaled_ang_vel,
            "pose_aa": pose_aa,
            "dof": scaled_dof_pos,
            "dof_vel": scaled_dof_vel,
            "key_body_pos": scaled_key_body_pos,
            "key_body_rot": scaled_key_body_rot,
            "key_body_vel": scaled_key_body_vel,
            "board_root_pos": scaled_board_root_pos,
            "board_root_rot": scaled_board_root_rot,
            "board_root_vel": scaled_board_root_vel,
            "board_root_ang_vel": scaled_board_root_ang_vel,
            # "smpl_joints": joints_dump, # only used for visualization, not used in mimic training
            "fps": self.original_fps,
            }

            # print data shape for debugging
            print(f"Scaled data shapes:")
            for key, value in data_dump.items():
                if key != 'fps':
                    print(f"  {key}: {value.shape}")
            print(f"  fps: {data_dump['fps']}")
            all_data = {}
            all_data['motion0'] = data_dump
            print(self.output_path)
            print(f'original num frames: {self.n_frames}, scaled num frames: {scaled_positions.shape[0]}')
            joblib.dump(all_data, self.output_path)

            # plot_data = torch.cat((torch.tensor(scaled_ang_vel[:,[1]]), torch.tensor(test_ang_vel[:,[1]]), torch.tensor(test_ang_vel2[:,[1]])), dim=1)
            # plt.figure(figsize=(12, 6))  # 设置图形大小

            # 绘制23条线
            # for i in range(plot_data.shape[1]):  # 遍历每一列
            #     plt.plot(plot_data[:, i], label=f'Line {i+1}')  # 绘制第i条线并添加图例标签
            # plt.plot(self.root_ang_vel[:, 1], label='original_ang_vel')
            # # 添加图例
            
            # for i in range(scaled_ang_vel.shape[1]):
            #     plt.plot(scaled_ang_vel[:, i], label=f'scaled_ang_vel_{i+1}')
            # for i in range(test_ang_vel.shape[1]):
            #     plt.plot(test_ang_vel[:, i], label=f'test_ang_vel_{i+1}')
            # for i in range(self.root_ang_vel.shape[1]):
            #     plt.plot(self.root_ang_vel[:, i], label=f'original_ang_vel_{i+1}')

            # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # 将图例放在图形外侧
            # # 添加标题和坐标轴标签
            # plt.title('23 Lines with 1000 Points Each')
            # plt.xlabel('Point Index')
            # plt.ylabel('Value')

            # # 调整布局防止图例被遮挡
            # plt.tight_layout()

            # # 显示图形
            # plt.show()
        else:
            return self.motion_data
        
if __name__ == "__main__":
    # dt does not change, more interpolation frames are added
    # speed_factor < 1.0 means slow down the motion, motion duration increases
    motion_data_path = '/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/recorded_motion_from_host/2025-07-24_15-49-38_g1_amp_mount_on_board.pkl'
    output_path = '/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/recorded_motion_from_host/2025-07-24_15-49-38_g1_amp_mount_on_board_2slow.pkl'
    with open(motion_data_path, 'rb') as f:
        motion_data_dict = joblib.load(f)
    # motion_data = motion_data_dict['motion0']
    first_key = next(iter(motion_data_dict))
    motion_data = motion_data_dict[first_key] 

    scaler = MotionScaler(motion_data, speed_factor=0.5, output_path=output_path)
    scaler.scale_motion()
    
    print("Scaled motion data saved successfully.")