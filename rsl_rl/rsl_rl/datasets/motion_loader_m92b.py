import os
import glob
import json
import logging

import torch
import numpy as np
from pybullet_utils import transformations

from rsl_rl.utils import utils
from rsl_rl.datasets import pose3d
from rsl_rl.datasets import motion_util

from isaacgym.torch_utils import *

class AMPLoaderM92b:

    POS_SIZE = 3
    ROT_SIZE = 4
    JOINT_POS_SIZE = 20  # num_dof
    TAR_TOE_POS_LOCAL_SIZE = 12 # wrist and ankle pos
    LINEAR_VEL_SIZE = 3
    ANGULAR_VEL_SIZE = 3
    JOINT_VEL_SIZE = 20
    TAR_TOE_VEL_LOCAL_SIZE = 12
    TAR_TOE_ROT_LOCAL_SIZE = 16 # wrist and ankle rot
    BOARD_STATE_SIZE = 13 # root_pos, root_rot, root_vel, root_ang_vel

    ROOT_POS_START_IDX = 0
    ROOT_POS_END_IDX = ROOT_POS_START_IDX + POS_SIZE

    ROOT_ROT_START_IDX = ROOT_POS_END_IDX
    ROOT_ROT_END_IDX = ROOT_ROT_START_IDX + ROT_SIZE

    JOINT_POSE_START_IDX = ROOT_ROT_END_IDX
    JOINT_POSE_END_IDX = JOINT_POSE_START_IDX + JOINT_POS_SIZE

    TAR_TOE_POS_LOCAL_START_IDX = JOINT_POSE_END_IDX
    TAR_TOE_POS_LOCAL_END_IDX = TAR_TOE_POS_LOCAL_START_IDX + TAR_TOE_POS_LOCAL_SIZE

    LINEAR_VEL_START_IDX = TAR_TOE_POS_LOCAL_END_IDX
    LINEAR_VEL_END_IDX = LINEAR_VEL_START_IDX + LINEAR_VEL_SIZE

    ANGULAR_VEL_START_IDX = LINEAR_VEL_END_IDX
    ANGULAR_VEL_END_IDX = ANGULAR_VEL_START_IDX + ANGULAR_VEL_SIZE

    JOINT_VEL_START_IDX = ANGULAR_VEL_END_IDX
    JOINT_VEL_END_IDX = JOINT_VEL_START_IDX + JOINT_VEL_SIZE

    TAR_TOE_VEL_LOCAL_START_IDX = JOINT_VEL_END_IDX
    TAR_TOE_VEL_LOCAL_END_IDX = TAR_TOE_VEL_LOCAL_START_IDX + TAR_TOE_VEL_LOCAL_SIZE

    TAR_TOE_ROT_LOCAL_START_IDX = TAR_TOE_VEL_LOCAL_END_IDX
    TAR_TOE_ROT_LOCAL_END_IDX = TAR_TOE_ROT_LOCAL_START_IDX + TAR_TOE_ROT_LOCAL_SIZE

    BOARD_STATE_START_IDX = TAR_TOE_ROT_LOCAL_END_IDX
    BOARD_STATE_END_IDX = BOARD_STATE_START_IDX + BOARD_STATE_SIZE


    def __init__(
            self,
            device,
            time_between_frames,
            data_dir='',
            preload_transitions=False,
            num_preload_transitions=2000000,
            motion_files=glob.glob('datasets/hemera_motion/lateral_back_walk/*'), # 改为需要模仿的数据集文件，获取文件夹中的所有文件路径，并将这些路径保存在 motion_files 列表中
            obs_dim = 59,
            obs_type = 0,
            num_amp_history_steps = 2,
            num_tasks = 2
            ):
        """Expert dataset provides AMP observations from Dog mocap dataset.

        time_between_frames: Amount of time in seconds between transition.
        """
        self.device = device
        self.time_between_frames = time_between_frames
        self.obs_dim = obs_dim
        self.obs_type = obs_type
        self.num_amp_history_steps = num_amp_history_steps
        self.num_tasks = num_tasks
        
        # Values to store for each trajectory.
        self.trajectories = []
        self.trajectories_full = []
        self.trajectory_names = []
        self.trajectory_idxs = []
        self.trajectory_lens = []  # Traj length in seconds.
        self.trajectory_weights = []
        self.trajectory_frame_durations = []
        self.trajectory_num_frames = []
        self.trajectory_task_ids = []
        self.reference_states_list = [] # length: num_motions
        self.reference_states = [] # length: num_tasks

        for i, motion_file in enumerate(motion_files):
            motion_name = motion_file.split('.')[0]
            self.trajectory_names.append(motion_name)
            with open(motion_file, "r") as f:
                motion_json = json.load(f)
                motion_data = np.array(motion_json["Frames"])
                task_id = int(motion_json["TaskID"])
                # task_id = 1
                self.trajectory_task_ids.append(task_id)
                print("motion_data:", motion_data.shape)
                print("task_id:", task_id)
                nan_mask = np.isnan(motion_data)
                nan_mask_sum = np.sum(nan_mask)
                if nan_mask_sum > 0:
                    print("nan_mask_sum:", nan_mask_sum)
                # motion_data = self.reorder_from_pybullet_to_isaac(motion_data)
                # Normalize and standardize quaternions.
                for f_i in range(motion_data.shape[0]):
                    root_rot = AMPLoaderM92b.get_root_rot(motion_data[f_i])
                    root_rot = pose3d.QuaternionNormalize(root_rot)
                    root_rot = motion_util.standardize_quaternion(root_rot)
                    motion_data[
                        f_i,
                        AMPLoaderM92b.POS_SIZE:
                            (AMPLoaderM92b.POS_SIZE +
                             AMPLoaderM92b.ROT_SIZE)] = root_rot
                
                # Remove first 7 observation dimensions (root_pos and root_orn).
                self.trajectories.append(torch.tensor(
                    motion_data[:, AMPLoaderM92b.ROOT_ROT_END_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX ],
                    dtype=torch.float32, device=device))
                
                ## add task labels
                traj_full = torch.tensor(
                        motion_data[:, :AMPLoaderM92b.JOINT_VEL_END_IDX],
                        dtype=torch.float32, device=device)
                task_labels = torch.tensor(
                        motion_data[:, -self.num_tasks:],  # Assuming last self.num_tasks columns are task labels,
                        dtype=torch.float32, device=device)
                traj_with_task_label = torch.cat((traj_full, task_labels), dim=1)
                self.trajectories_full.append(traj_with_task_label)
                # self.trajectories_full.append(torch.tensor(
                #         motion_data[:, :AMPLoaderM92b.JOINT_VEL_END_IDX],
                #         dtype=torch.float32, device=device))

                humanoid_states = torch.cat([
                    torch.tensor(motion_data[:, AMPLoaderM92b.ROOT_POS_START_IDX:AMPLoaderM92b.ROOT_POS_END_IDX], dtype=torch.float32, device=device),
                    torch.tensor(motion_data[:, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX], dtype=torch.float32, device=device),
                    torch.tensor(motion_data[:, AMPLoaderM92b.LINEAR_VEL_START_IDX:AMPLoaderM92b.LINEAR_VEL_END_IDX], dtype=torch.float32, device=device),
                    torch.tensor(motion_data[:, AMPLoaderM92b.ANGULAR_VEL_START_IDX:AMPLoaderM92b.ANGULAR_VEL_END_IDX], dtype=torch.float32, device=device),
                    torch.tensor(motion_data[:, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_POSE_END_IDX], dtype=torch.float32, device=device),
                    torch.tensor(motion_data[:, AMPLoaderM92b.JOINT_VEL_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX], dtype=torch.float32, device=device),
                ], dim=-1)

                board_states = torch.tensor(
                    motion_data[:, AMPLoaderM92b.BOARD_STATE_START_IDX:AMPLoaderM92b.BOARD_STATE_END_IDX],
                    dtype=torch.float32, device=device)
                # breakpoint()
                self.reference_states_list.append(torch.cat((humanoid_states, board_states), dim=-1))

                self.trajectory_idxs.append(i)
                self.trajectory_weights.append(
                    float(motion_json["MotionWeight"]))
                frame_duration = float(motion_json["FrameDuration"])
                self.trajectory_frame_durations.append(frame_duration)
                traj_len = (motion_data.shape[0] - 1) * frame_duration
                self.trajectory_lens.append(traj_len)
                self.trajectory_num_frames.append(float(motion_data.shape[0]))

            print(f"Loaded {traj_len}s. motion from {motion_file}.")
            print("self.trajectories:", self.trajectories[i].shape)
            print("self.trajectory_weights:", self.trajectory_weights)
        
        # Trajectory weights are used to sample some trajectories more than others.
        self.trajectory_weights = torch.tensor(torch.tensor(self.trajectory_weights, device=self.device) / sum(self.trajectory_weights), device=self.device, dtype=torch.float32)
        self.trajectory_frame_durations = torch.tensor(self.trajectory_frame_durations, device=self.device)
        self.trajectory_lens = torch.tensor(self.trajectory_lens, device=self.device)
        self.trajectory_num_frames = np.array(self.trajectory_num_frames)
        self.trajectory_num_frames_torch = torch.tensor(self.trajectory_num_frames, device=self.device) # TODO: change all param to torch

        for i in range(self.num_tasks):
            traj_ids = np.where(np.array(self.trajectory_task_ids) == i)[0]
            self.reference_states.append(
                    torch.cat([self.reference_states_list[j] for j in traj_ids], dim=0))
        # breakpoint()
        self.trajectories_full_stack = torch.cat(self.trajectories_full)
        lengths_shifted = self.trajectory_num_frames_torch.roll(1)
        lengths_shifted[0] = 0
        self.length_starts = lengths_shifted.cumsum(0).int()

        # Preload transitions.
        self.preload_transitions = preload_transitions
        if self.preload_transitions:
            print(f'Preloading {num_preload_transitions} transitions')
            traj_idxs = self.weighted_traj_idx_sample_batch(num_preload_transitions)
            times = self.traj_time_sample_batch(traj_idxs)
            self.preloaded_s = self.get_full_frame_at_time_batch(traj_idxs, times)
            self.preloaded_s_next = self.get_full_frame_at_time_batch(traj_idxs, times + self.time_between_frames)
            self.preloaded_s_hist = self.get_full_frame_hist_at_time_batch(traj_idxs, times)
            print(f'Finished preloading')
            print("preloaded_s:", self.preloaded_s.shape)
            print("preloaded_s_next:", self.preloaded_s_next.shape)
            print("preloaded_s_hist:", self.preloaded_s_hist.shape)

        self.all_trajectories_full = torch.vstack(self.trajectories_full)

    def reorder_from_pybullet_to_isaac(self, motion_data):
        """Convert from PyBullet ordering to Isaac ordering.

        Rearranges leg and joint order from PyBullet [FR, FL, RR, RL] to
        IsaacGym order [FL, FR, RL, RR].
        """
        root_pos = AMPLoaderM92b.get_root_pos_batch(motion_data)
        root_rot = AMPLoaderM92b.get_root_rot_batch(motion_data)
        joint_pos = AMPLoaderM92b.get_joint_pose_batch(motion_data)
        foot_pos = AMPLoaderM92b.get_tar_toe_pos_local_batch(motion_data)
        lin_vel = AMPLoaderM92b.get_linear_vel_batch(motion_data)
        ang_vel = AMPLoaderM92b.get_angular_vel_batch(motion_data)
        joint_vel = AMPLoaderM92b.get_joint_vel_batch(motion_data)
        foot_vel = AMPLoaderM92b.get_tar_toe_vel_local_batch(motion_data)
        contact_labels = motion_data[:, -4:]  # Assuming last 4 columns are contact labels

        return np.hstack(
            [root_pos, root_rot, joint_pos, foot_pos, lin_vel, ang_vel,
             joint_vel, foot_vel, contact_labels])

    def weighted_traj_idx_sample(self):
        """Get traj idx via weighted sampling."""
        traj_idx = torch.multinomial(self.trajectory_weights, num_samples=1, replacement=True)
        traj_idxs = traj_idxs.to(torch.long)
        return traj_idx

    def weighted_traj_idx_sample_batch(self, size):
        """Batch sample traj idxs."""
        traj_idxs = torch.multinomial(self.trajectory_weights, num_samples=size, replacement=True)
        traj_idxs = traj_idxs.to(torch.long)
        return traj_idxs

    def traj_time_sample(self, traj_idx):
        """Sample random time for traj."""
        subst = self.time_between_frames + self.trajectory_frame_durations[traj_idx]
        return max(
            0, (self.trajectory_lens[traj_idx] * np.random.uniform() - subst))

    def traj_time_sample_batch(self, traj_idxs):
        """Sample random time for multiple trajectories."""
        subst = self.time_between_frames + self.trajectory_frame_durations[traj_idxs]
        time_samples = self.trajectory_lens[traj_idxs] * torch.rand(len(traj_idxs), device=self.device) - subst
        return torch.max(torch.zeros_like(time_samples), time_samples)

    def slerp(self, val0, val1, blend):
        return (1.0 - blend) * val0 + blend * val1

    def get_trajectory_lens(self, traj_idxs):
        return self.trajectory_lens[traj_idxs]

    def get_trajectory(self, traj_idx):
        """Returns trajectory of AMP observations."""
        return self.trajectories_full[traj_idx]

    def get_frame_at_time(self, traj_idx, time):
        """Returns frame for the given trajectory at the specified time."""
        p = float(time) / self.trajectory_lens[traj_idx]
        n = self.trajectories[traj_idx].shape[0]
        idx_low, idx_high = int(np.floor(p * n)), int(np.ceil(p * n))
        frame_start = self.trajectories[traj_idx][idx_low]
        frame_end = self.trajectories[traj_idx][idx_high]
        blend = p * n - idx_low
        return self.slerp(frame_start, frame_end, blend)

    def get_frame_at_time_batch(self, traj_idxs, times):
        """Returns frame for the given trajectory at the specified time."""
        p = times / self.trajectory_lens[traj_idxs]
        n = self.trajectory_num_frames[traj_idxs]
        idx_low, idx_high = np.floor(p * n).astype(np.int), np.ceil(p * n).astype(np.int)
        all_frame_starts = torch.zeros(len(traj_idxs), self.observation_dim, device=self.device)
        all_frame_ends = torch.zeros(len(traj_idxs), self.observation_dim, device=self.device)
        for traj_idx in set(traj_idxs): # TODO: delete for loop
            trajectory = self.trajectories[traj_idx]
            traj_mask = traj_idxs == traj_idx
            all_frame_starts[traj_mask] = trajectory[idx_low[traj_mask]]
            all_frame_ends[traj_mask] = trajectory[idx_high[traj_mask]]
        blend = torch.tensor(p * n - idx_low, device=self.device, dtype=torch.float32).unsqueeze(-1)
        return self.slerp(all_frame_starts, all_frame_ends, blend)

    def get_full_frame_at_time(self, traj_idx, time):
        """Returns full frame for the given trajectory at the specified time."""
        p = float(time) / self.trajectory_lens[traj_idx]
        n = self.trajectories_full[traj_idx].shape[0]
        idx_low, idx_high = int(np.floor(p * n)), int(np.ceil(p * n))
        frame_start = self.trajectories_full[traj_idx][idx_low]
        frame_end = self.trajectories_full[traj_idx][idx_high]
        blend = p * n - idx_low
        return self.blend_frame_pose(frame_start, frame_end, blend)

    def get_full_frame_at_time_batch(self, traj_idxs, times):
        p = times / self.trajectory_lens[traj_idxs]
        p = torch.clamp(p, 0.0, 1.0)
        n = self.trajectory_num_frames_torch[traj_idxs]

        phase = (p * n).to(device=self.device, dtype=torch.float32)
        idx_low = torch.floor(phase).long() + self.length_starts[traj_idxs]
        idx_high = torch.min(torch.ceil(phase).long(), (n - 1).to(device=self.device)).long() + self.length_starts[traj_idxs]
        all_frame_pos_starts = self.trajectories_full_stack[idx_low, AMPLoaderM92b.ROOT_POS_START_IDX:AMPLoaderM92b.ROOT_POS_END_IDX]
        all_frame_pos_ends = self.trajectories_full_stack[idx_high, AMPLoaderM92b.ROOT_POS_START_IDX:AMPLoaderM92b.ROOT_POS_END_IDX]
        all_frame_rot_starts = self.trajectories_full_stack[idx_low, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]
        all_frame_rot_ends = self.trajectories_full_stack[idx_high, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]
        all_frame_amp_starts = self.trajectories_full_stack[idx_low, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]
        all_frame_amp_ends = self.trajectories_full_stack[idx_high, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]
        blend = (phase - torch.floor(phase).long()).to(device=self.device, dtype=torch.float32).unsqueeze(-1)

        pos_blend = self.slerp(all_frame_pos_starts, all_frame_pos_ends, blend)
        rot_blend = utils.slerp(all_frame_rot_starts, all_frame_rot_ends, blend)
        amp_blend = self.slerp(all_frame_amp_starts, all_frame_amp_ends, blend)

        task_labels = self.trajectories_full_stack[idx_low, -2:]  # Assuming last 2 columns are task labels

        # contact_labels = torch.zeros(
        #     len(traj_idxs), 4, device=self.device, dtype=torch.float32)
        # process contact labels
        # for i in range(4):
        #     mask = self.trajectories_full_stack[idx_low, -4 + i] == self.trajectories_full_stack[idx_high, -4 + i]
        #     contact_labels[mask, i] = self.trajectories_full_stack[idx_low[mask], -4 + i] # 0, 0 -> 0 ,  1, 1 -> 1  ,  else 0

        return torch.cat([pos_blend, rot_blend, amp_blend, task_labels], dim=-1)

    def get_frame(self):
        """Returns random frame."""
        traj_idx = self.weighted_traj_idx_sample()
        sampled_time = self.traj_time_sample(traj_idx)
        return self.get_frame_at_time(traj_idx, sampled_time)

    def get_full_frame(self):
        """Returns random full frame."""
        traj_idx = self.weighted_traj_idx_sample()
        sampled_time = self.traj_time_sample(traj_idx)
        return self.get_full_frame_at_time(traj_idx, sampled_time)

    def get_full_frame_batch(self, num_frames):
        if self.preload_transitions:
            idxs = np.random.choice(
                self.preloaded_s.shape[0], size=num_frames)
            return self.preloaded_s[idxs]
        else:
            traj_idxs = self.weighted_traj_idx_sample_batch(num_frames)
            times = self.traj_time_sample_batch(traj_idxs)
            return self.get_full_frame_at_time_batch(traj_idxs, times)

    def blend_frame_pose(self, frame0, frame1, blend):
        """Linearly interpolate between two frames, including orientation.

        Args:
            frame0: First frame to be blended corresponds to (blend = 0).
            frame1: Second frame to be blended corresponds to (blend = 1).
            blend: Float between [0, 1], specifying the interpolation between
            the two frames.
        Returns:
            An interpolation of the two frames.
        """

        root_pos0, root_pos1 = AMPLoaderM92b.get_root_pos(frame0), AMPLoaderM92b.get_root_pos(frame1)
        root_rot0, root_rot1 = AMPLoaderM92b.get_root_rot(frame0), AMPLoaderM92b.get_root_rot(frame1)
        joints0, joints1 = AMPLoaderM92b.get_joint_pose(frame0), AMPLoaderM92b.get_joint_pose(frame1)
        tar_toe_pos_0, tar_toe_pos_1 = AMPLoaderM92b.get_tar_toe_pos_local(frame0), AMPLoaderM92b.get_tar_toe_pos_local(frame1)
        linear_vel_0, linear_vel_1 = AMPLoaderM92b.get_linear_vel(frame0), AMPLoaderM92b.get_linear_vel(frame1)
        angular_vel_0, angular_vel_1 = AMPLoaderM92b.get_angular_vel(frame0), AMPLoaderM92b.get_angular_vel(frame1)
        joint_vel_0, joint_vel_1 = AMPLoaderM92b.get_joint_vel(frame0), AMPLoaderM92b.get_joint_vel(frame1)

        blend_root_pos = self.slerp(root_pos0, root_pos1, blend)
        blend_root_rot = transformations.quaternion_slerp(
            root_rot0.cpu().numpy(), root_rot1.cpu().numpy(), blend)
        blend_root_rot = torch.tensor(
            motion_util.standardize_quaternion(blend_root_rot),
            dtype=torch.float32, device=self.device)
        blend_joints = self.slerp(joints0, joints1, blend)
        blend_tar_toe_pos = self.slerp(tar_toe_pos_0, tar_toe_pos_1, blend)
        blend_linear_vel = self.slerp(linear_vel_0, linear_vel_1, blend)
        blend_angular_vel = self.slerp(angular_vel_0, angular_vel_1, blend)
        blend_joints_vel = self.slerp(joint_vel_0, joint_vel_1, blend)

        return torch.cat([
            blend_root_pos, blend_root_rot, blend_joints, blend_tar_toe_pos,
            blend_linear_vel, blend_angular_vel, blend_joints_vel])
    
    def get_reference_state_batch(self, task_id, num_envs):
        """Returns reference state for the given task."""
        if task_id < 0 or task_id >= self.num_tasks:
            raise ValueError(f"Invalid task_id: {task_id}. Must be in range [0, {self.num_tasks - 1}].")
        idxs = np.random.choice(
                self.reference_states[task_id].shape[0], size=num_envs)
        return self.reference_states[task_id][idxs]

    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        """Generates a batch of AMP transitions."""
        for _ in range(num_mini_batch):
            if self.preload_transitions:
                idxs = np.random.choice(
                    self.preloaded_s.shape[0], size=mini_batch_size)
                selected_s = self.preloaded_s_hist[idxs, ...]
                selected_s = selected_s.reshape(mini_batch_size*self.num_amp_history_steps, -1)
                ############# G1 ##############
                if self.obs_dim == 59 and self.obs_type == 2:
                    amp_obs_data = AMPLoaderM92b.get_amp_observation_from_preloaded_59_g1(selected_s)
                elif self.obs_dim == 70 and self.obs_type == 2:
                    amp_obs_data = AMPLoaderM92b.get_amp_observation_from_preloaded_70_g1(selected_s)
                
                elif self.obs_dim == 74 and self.obs_type == 2: # 跌倒爬起的加载观测数据
                    amp_obs_data = AMPLoaderM92b.get_amp_observation_from_preloaded_74_g1(selected_s)
                elif self.obs_dim == 61 and self.obs_type == 2: # skateboarding with task label
                    amp_obs_data = AMPLoaderM92b.get_amp_observation_from_preloaded_with_task_label(selected_s)
                ############# Hemera ##############
                elif self.obs_type == 0:
                    amp_obs_data = AMPLoaderM92b.get_amp_observation_from_preloaded(selected_s)
                else:
                    print("amp obs dim", self.obs_dim, "not implemented")
                    exit()
                amp_obs_data = amp_obs_data.reshape(mini_batch_size, -1)
            else:
                traj_idxs = self.weighted_traj_idx_sample_batch(mini_batch_size)
                times = self.traj_time_sample_batch(traj_idxs)
                selected_s = self.get_full_frame_hist_at_time_batch(traj_idxs, times)
                selected_s = selected_s.reshape(mini_batch_size*self.num_amp_history_steps, -1)

                amp_obs_data = AMPLoaderM92b.get_amp_observation_from_preloaded(selected_s)
                amp_obs_data = amp_obs_data.reshape(mini_batch_size, -1)

            # yield s, s_next, s_hist_bk
            yield amp_obs_data

    def get_full_frame_hist_at_time_batch(self, traj_idxs, times):
        # clip times, times should be in the range [0, end-truncate_time], 
        # truncate_time = num_amp_history_steps * time_between_frames
        truncate_time = self.time_between_frames * (self.num_amp_history_steps - 2)
        start_times = times - truncate_time
        start_times = torch.max(torch.zeros_like(start_times, device=self.device), start_times)
        start_times = torch.tensor(start_times, device=self.device, dtype=torch.float32).unsqueeze(1)
        times_step = torch.arange(0, (self.num_amp_history_steps) * self.time_between_frames, self.time_between_frames, device=self.device).unsqueeze(0)
        time_idxs = start_times + times_step
        time_idxs = time_idxs.view(-1)

        traj_idxs = torch.tensor(traj_idxs, device=self.device, dtype=torch.long)
        traj_idxs = torch.tile(traj_idxs.unsqueeze(-1), [1, self.num_amp_history_steps])
        traj_idxs = traj_idxs.view(-1)
        preloaded_s_hist = self.get_full_frame_at_time_batch(traj_idxs, time_idxs)
        return preloaded_s_hist.reshape(len(times), self.num_amp_history_steps, -1)
    
    @staticmethod
    def set_joint_pos_size(size):
        AMPLoaderM92b.JOINT_POS_SIZE = size
        AMPLoaderM92b.JOINT_VEL_SIZE = size

        AMPLoaderM92b.ROOT_POS_START_IDX = 0
        AMPLoaderM92b.ROOT_POS_END_IDX = AMPLoaderM92b.ROOT_POS_START_IDX + AMPLoaderM92b.POS_SIZE

        AMPLoaderM92b.ROOT_ROT_START_IDX = AMPLoaderM92b.ROOT_POS_END_IDX
        AMPLoaderM92b.ROOT_ROT_END_IDX = AMPLoaderM92b.ROOT_ROT_START_IDX + AMPLoaderM92b.ROT_SIZE

        AMPLoaderM92b.JOINT_POSE_START_IDX = AMPLoaderM92b.ROOT_ROT_END_IDX
        AMPLoaderM92b.JOINT_POSE_END_IDX = AMPLoaderM92b.JOINT_POSE_START_IDX + AMPLoaderM92b.JOINT_POS_SIZE

        AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX = AMPLoaderM92b.JOINT_POSE_END_IDX
        AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX = AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX + AMPLoaderM92b.TAR_TOE_POS_LOCAL_SIZE

        AMPLoaderM92b.LINEAR_VEL_START_IDX = AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX
        AMPLoaderM92b.LINEAR_VEL_END_IDX = AMPLoaderM92b.LINEAR_VEL_START_IDX + AMPLoaderM92b.LINEAR_VEL_SIZE

        AMPLoaderM92b.ANGULAR_VEL_START_IDX = AMPLoaderM92b.LINEAR_VEL_END_IDX
        AMPLoaderM92b.ANGULAR_VEL_END_IDX = AMPLoaderM92b.ANGULAR_VEL_START_IDX + AMPLoaderM92b.ANGULAR_VEL_SIZE

        AMPLoaderM92b.JOINT_VEL_START_IDX = AMPLoaderM92b.ANGULAR_VEL_END_IDX
        AMPLoaderM92b.JOINT_VEL_END_IDX = AMPLoaderM92b.JOINT_VEL_START_IDX + AMPLoaderM92b.JOINT_VEL_SIZE

        AMPLoaderM92b.TAR_TOE_VEL_LOCAL_START_IDX = AMPLoaderM92b.JOINT_VEL_END_IDX
        AMPLoaderM92b.TAR_TOE_VEL_LOCAL_END_IDX = AMPLoaderM92b.TAR_TOE_VEL_LOCAL_START_IDX + AMPLoaderM92b.TAR_TOE_VEL_LOCAL_SIZE

        AMPLoaderM92b.TAR_TOE_ROT_LOCAL_START_IDX = AMPLoaderM92b.TAR_TOE_VEL_LOCAL_END_IDX
        AMPLoaderM92b.TAR_TOE_ROT_LOCAL_END_IDX = AMPLoaderM92b.TAR_TOE_ROT_LOCAL_START_IDX + AMPLoaderM92b.TAR_TOE_ROT_LOCAL_SIZE

        AMPLoaderM92b.BOARD_STATE_START_IDX = AMPLoaderM92b.TAR_TOE_ROT_LOCAL_END_IDX
        AMPLoaderM92b.BOARD_STATE_END_IDX = AMPLoaderM92b.BOARD_STATE_START_IDX + AMPLoaderM92b.BOARD_STATE_SIZE

    @property
    def observation_dim(self):
        """Size of AMP observations."""
        # return self.trajectories[0].shape[1] + 1
        return self.obs_dim

    def num_motions(self):
        return len(self.trajectory_names)

    def get_root_pos(pose):
        return pose[AMPLoaderM92b.ROOT_POS_START_IDX:AMPLoaderM92b.ROOT_POS_END_IDX]

    def get_root_pos_batch(poses):
        return poses[:, AMPLoaderM92b.ROOT_POS_START_IDX:AMPLoaderM92b.ROOT_POS_END_IDX]

    def get_root_rot(pose):
        return pose[AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]

    def get_root_rot_batch(poses):
        return poses[:, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]

    def get_joint_pose(pose):
        return pose[AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_POSE_END_IDX]

    def get_joint_pose_batch(poses):
        return poses[:, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_POSE_END_IDX]

    def get_tar_toe_pos_local(pose):
        return pose[AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX]

    def get_tar_toe_pos_local_batch(poses):
        return poses[:, AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX]

    def get_linear_vel(pose):
        return pose[AMPLoaderM92b.LINEAR_VEL_START_IDX:AMPLoaderM92b.LINEAR_VEL_END_IDX]

    def get_linear_vel_batch(poses):
        return poses[:, AMPLoaderM92b.LINEAR_VEL_START_IDX:AMPLoaderM92b.LINEAR_VEL_END_IDX]

    def get_angular_vel(pose):
        return pose[AMPLoaderM92b.ANGULAR_VEL_START_IDX:AMPLoaderM92b.ANGULAR_VEL_END_IDX]  

    def get_angular_vel_batch(poses):
        return poses[:, AMPLoaderM92b.ANGULAR_VEL_START_IDX:AMPLoaderM92b.ANGULAR_VEL_END_IDX]  

    def get_joint_vel(pose):
        return pose[AMPLoaderM92b.JOINT_VEL_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]

    def get_joint_vel_batch(poses):
        return poses[:, AMPLoaderM92b.JOINT_VEL_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]  

    def get_tar_toe_vel_local(pose):
        return pose[AMPLoaderM92b.TAR_TOE_VEL_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_VEL_LOCAL_END_IDX]

    def get_tar_toe_vel_local_batch(poses):
        return poses[:, AMPLoaderM92b.TAR_TOE_VEL_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_VEL_LOCAL_END_IDX]

    def get_amp_observation_from_preloaded(preloaded_data):
        dof_pos = preloaded_data[:, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_POSE_END_IDX]
        key_pos = preloaded_data[:, AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX]
        local_root_vel = preloaded_data[:, AMPLoaderM92b.LINEAR_VEL_START_IDX:AMPLoaderM92b.LINEAR_VEL_END_IDX]
        local_root_ang_vel = preloaded_data[:, AMPLoaderM92b.ANGULAR_VEL_START_IDX:AMPLoaderM92b.ANGULAR_VEL_END_IDX]
        dof_vel = preloaded_data[:, AMPLoaderM92b.JOINT_VEL_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]
        local_root_h = preloaded_data[:, AMPLoaderM92b.ROOT_POS_START_IDX + 2:AMPLoaderM92b.ROOT_POS_START_IDX + 3]
        local_root_rot = preloaded_data[:, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]

        # selected_dof_pos = torch.cat([dof_pos[:, :12], dof_pos[:, 12:13], dof_pos[:, 15:16], dof_pos[:, 16:17], dof_pos[:, 19:20]], dim=-1)
        # selected_dof_vel = torch.cat([dof_vel[:, :12], dof_vel[:, 12:13], dof_vel[:, 15:16], dof_vel[:, 16:17], dof_vel[:, 19:20]], dim=-1)
        # selected_dof_pos = dof_pos[:, :12]
        # selected_dof_vel = dof_vel[:, :12]
        selected_dof_pos = dof_pos
        selected_dof_vel = dof_vel
        selected_key_pos = key_pos[:, :6]

        s = torch.cat([selected_dof_pos, selected_key_pos, local_root_vel, local_root_ang_vel, selected_dof_vel, local_root_h], dim = -1)
        return s

    def get_amp_observation_from_preloaded_59_g1(preloaded_data):
        dof_pos = preloaded_data[:, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_POSE_END_IDX]
        key_pos = preloaded_data[:, AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX]
        local_root_vel = preloaded_data[:, AMPLoaderM92b.LINEAR_VEL_START_IDX:AMPLoaderM92b.LINEAR_VEL_END_IDX]
        local_root_ang_vel = preloaded_data[:, AMPLoaderM92b.ANGULAR_VEL_START_IDX:AMPLoaderM92b.ANGULAR_VEL_END_IDX]
        dof_vel = preloaded_data[:, AMPLoaderM92b.JOINT_VEL_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]
        local_root_h = preloaded_data[:, AMPLoaderM92b.ROOT_POS_START_IDX + 2:AMPLoaderM92b.ROOT_POS_START_IDX + 3]
        local_root_rot = preloaded_data[:, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]

        # selected_dof_pos = torch.cat([dof_pos[:, :12], dof_pos[:, 12:13], dof_pos[:, 15:16], dof_pos[:, 16:17], dof_pos[:, 19:20]], dim=-1)
        # selected_dof_vel = torch.cat([dof_vel[:, :12], dof_vel[:, 12:13], dof_vel[:, 15:16], dof_vel[:, 16:17], dof_vel[:, 19:20]], dim=-1)
        # selected_dof_pos = dof_pos[:, :12]
        # selected_dof_vel = dof_vel[:, :12]


        selected_dof_pos = dof_pos
        selected_dof_vel = dof_vel
        # cols_to_remove = [19, 20, 21, 26, 27, 28] # left and right wrist pitch roll yaw
        # selected_dof_pos = torch.cat([selected_dof_pos[:, [i]] for i in range(dof_pos.shape[1]) if i not in cols_to_remove], dim=-1) # 23 dof lock wrist
        # selected_dof_vel = torch.cat([selected_dof_vel[:, [i]] for i in range(dof_vel.shape[1]) if i not in cols_to_remove], dim=-1)
        
        selected_key_pos = key_pos[:, :6]

        # s = torch.cat([selected_dof_pos, selected_key_pos, local_root_ang_vel, selected_dof_vel], dim = -1)
        s = torch.cat([selected_dof_pos, selected_key_pos, local_root_vel, local_root_ang_vel, selected_dof_vel, local_root_h], dim = -1)
        return s
    
    def get_amp_observation_from_preloaded_with_task_label(preloaded_data):
        dof_pos = preloaded_data[:, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_POSE_END_IDX]
        key_pos = preloaded_data[:, AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX]
        local_root_vel = preloaded_data[:, AMPLoaderM92b.LINEAR_VEL_START_IDX:AMPLoaderM92b.LINEAR_VEL_END_IDX]
        local_root_ang_vel = preloaded_data[:, AMPLoaderM92b.ANGULAR_VEL_START_IDX:AMPLoaderM92b.ANGULAR_VEL_END_IDX]
        dof_vel = preloaded_data[:, AMPLoaderM92b.JOINT_VEL_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]
        local_root_h = preloaded_data[:, AMPLoaderM92b.ROOT_POS_START_IDX + 2:AMPLoaderM92b.ROOT_POS_START_IDX + 3]
        local_root_rot = preloaded_data[:, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]

        task_labels = preloaded_data[:, -2:]  # Assuming task labels are the last 2 elements

        # selected_dof_pos = torch.cat([dof_pos[:, :12], dof_pos[:, 12:13], dof_pos[:, 15:16], dof_pos[:, 16:17], dof_pos[:, 19:20]], dim=-1)
        # selected_dof_vel = torch.cat([dof_vel[:, :12], dof_vel[:, 12:13], dof_vel[:, 15:16], dof_vel[:, 16:17], dof_vel[:, 19:20]], dim=-1)
        # selected_dof_pos = dof_pos[:, :12]
        # selected_dof_vel = dof_vel[:, :12]
        selected_dof_pos = dof_pos
        selected_dof_vel = dof_vel
        selected_key_pos = key_pos[:, :6]  # ankle position

        # cols_to_remove = [4, 5, 10, 11] # Adjust these indices based on your specific requirements,  here for ankle pitch and roll
        # selected_dof_pos = torch.cat([selected_dof_pos[:, [i]] for i in range(selected_dof_pos.shape[1]) if i not in cols_to_remove], dim=-1) # 25 dof left
        # selected_dof_vel = torch.cat([selected_dof_vel[:, [i]] for i in range(selected_dof_vel.shape[1]) if i not in cols_to_remove], dim=-1)
        # breakpoint()
        # s = torch.cat([selected_dof_pos, selected_key_pos, local_root_ang_vel, selected_dof_vel], dim = -1)
        s = torch.cat([selected_dof_pos, selected_key_pos, local_root_vel, local_root_ang_vel, selected_dof_vel, local_root_h, task_labels], dim = -1)
        return s

    def get_amp_observation_from_preloaded_70_g1(preloaded_data):
        dof_pos = preloaded_data[:, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_POSE_END_IDX]
        key_pos = preloaded_data[:, AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX]
        local_root_vel = preloaded_data[:, AMPLoaderM92b.LINEAR_VEL_START_IDX:AMPLoaderM92b.LINEAR_VEL_END_IDX]
        local_root_ang_vel = preloaded_data[:, AMPLoaderM92b.ANGULAR_VEL_START_IDX:AMPLoaderM92b.ANGULAR_VEL_END_IDX]
        dof_vel = preloaded_data[:, AMPLoaderM92b.JOINT_VEL_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]
        local_root_h = preloaded_data[:, AMPLoaderM92b.ROOT_POS_START_IDX + 2:AMPLoaderM92b.ROOT_POS_START_IDX + 3]
        local_root_rot = preloaded_data[:, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]

        gravity_vec = torch.tensor([0, 0, -1], device=key_pos.device, dtype=torch.float).repeat((local_root_rot.shape[0], 1))
        projected_gravity = quat_rotate_inverse(local_root_rot, gravity_vec)

        # selected_dof_pos = torch.cat([dof_pos[:, :12], dof_pos[:, 12:13], dof_pos[:, 15:16], dof_pos[:, 16:17], dof_pos[:, 19:20]], dim=-1)
        # selected_dof_vel = torch.cat([dof_vel[:, :12], dof_vel[:, 12:13], dof_vel[:, 15:16], dof_vel[:, 16:17], dof_vel[:, 19:20]], dim=-1)
        # selected_dof_pos = dof_pos[:, :12]
        # selected_dof_vel = dof_vel[:, :12]
        selected_dof_pos = dof_pos
        selected_dof_vel = dof_vel
        selected_key_pos = key_pos[:, :6]

        s = torch.cat([selected_dof_pos, selected_key_pos, local_root_vel, local_root_ang_vel, selected_dof_vel, local_root_h, projected_gravity], dim = -1)
        return s

    def get_amp_observation_from_preloaded_74_g1(preloaded_data):
        dof_pos = preloaded_data[:, AMPLoaderM92b.JOINT_POSE_START_IDX:AMPLoaderM92b.JOINT_POSE_END_IDX]
        key_pos = preloaded_data[:, AMPLoaderM92b.TAR_TOE_POS_LOCAL_START_IDX:AMPLoaderM92b.TAR_TOE_POS_LOCAL_END_IDX]
        local_root_vel = preloaded_data[:, AMPLoaderM92b.LINEAR_VEL_START_IDX:AMPLoaderM92b.LINEAR_VEL_END_IDX]
        local_root_ang_vel = preloaded_data[:, AMPLoaderM92b.ANGULAR_VEL_START_IDX:AMPLoaderM92b.ANGULAR_VEL_END_IDX]
        dof_vel = preloaded_data[:, AMPLoaderM92b.JOINT_VEL_START_IDX:AMPLoaderM92b.JOINT_VEL_END_IDX]
        local_root_h = preloaded_data[:, AMPLoaderM92b.ROOT_POS_START_IDX + 2:AMPLoaderM92b.ROOT_POS_START_IDX + 3]
        local_root_rot = preloaded_data[:, AMPLoaderM92b.ROOT_ROT_START_IDX:AMPLoaderM92b.ROOT_ROT_END_IDX]

        gravity_vec = torch.tensor([0, 0, -1], device=key_pos.device, dtype=torch.float).repeat((local_root_rot.shape[0], 1))
        projected_gravity = quat_rotate_inverse(local_root_rot, gravity_vec)

        # selected_dof_pos = torch.cat([dof_pos[:, :12], dof_pos[:, 12:13], dof_pos[:, 15:16], dof_pos[:, 16:17], dof_pos[:, 19:20]], dim=-1)
        # selected_dof_vel = torch.cat([dof_vel[:, :12], dof_vel[:, 12:13], dof_vel[:, 15:16], dof_vel[:, 16:17], dof_vel[:, 19:20]], dim=-1)
        # selected_dof_pos = dof_pos[:, :12]
        # selected_dof_vel = dof_vel[:, :12]
        selected_dof_pos = dof_pos
        selected_dof_vel = dof_vel
        selected_key_pos = key_pos[:, :6]

        s = torch.cat([selected_dof_pos, selected_key_pos, local_root_vel, local_root_ang_vel, selected_dof_vel, local_root_h, projected_gravity], dim = -1)
        return s