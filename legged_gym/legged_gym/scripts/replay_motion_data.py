"""Replay AMP trajectories."""
import cv2
from legged_gym import LEGGED_GYM_ROOT_DIR
import os
import glob

from isaacgym import gymapi, gymtorch
from legged_gym.envs import *
from legged_gym.utils import get_args

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import numpy as np
import torch
from FramesViewer.viewer import Viewer
import FramesViewer.utils as fv_utils
from rsl_rl.datasets.motion_loader_m92b import AMPLoaderM92b
import time

MOTION_FILE = glob.glob('/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/step_onto_board/0-step_onto_board_23dof.txt')
# MOTION_FILE = glob.glob('/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/only_push/skateboarding2.txt')
# MOTION_FILE = glob.glob('/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/0-skateboarding2_gui2_g1_29.txt')
# MOTION_FILE = glob.glob('/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/push_and_mount/skateboarding_with_board_and_task_label2.txt')
def play(args):
    gym = gymapi.acquire_gym()
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # override some parameters for testing

    for k in env_cfg.control.stiffness.keys():
        env_cfg.control.stiffness[k] = 0.0
    for k in env_cfg.control.damping.keys():
        env_cfg.control.damping[k] = 0.0
    env_cfg.sim.dt = 0.0001
    env_cfg.control.decimation = 1
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)
    
    env_cfg.env.amp_motion_files = MOTION_FILE

    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)

    # video recording setup
    video_duration = 10
    # breakpoint()
    num_frames = int(video_duration / env.dt)
    print(f"gathering {num_frames} frames")
    video = None

    # frame viewer setup
    # fv = Viewer()
    # fv.start()

    t = 0.0             # time of the current trajectory
    traj_idx = 0        # trajectory index
    last_time = time.time()

    print("================Start==============")
    while traj_idx < len(env.amp_loader.trajectory_lens):
        motion_dt = env.amp_loader.trajectory_frame_durations[traj_idx]
        motion_dt = motion_dt.cpu().numpy()
        motion_len = env.amp_loader.trajectory_lens[traj_idx]

        if (t + motion_dt*2) >= motion_len:
            traj_idx += 1
            t = 0
            if traj_idx >= len(env.amp_loader.trajectory_lens):
                # continue loop
                traj_idx = 0
                t = 0
        else:
            t += motion_dt

        env_ids = torch.arange(env.num_envs, device=env.device)

        # get frame from motion data
        traj_idx_t = torch.tensor([traj_idx], dtype=torch.int64, device=env.device)
        time_t = torch.tensor([t], dtype=torch.float32, device=env.device)
        full_frame_at_time_batch = env.amp_loader.get_full_frame_at_time_batch(traj_idx_t, time_t)
        root_pos = AMPLoaderM92b.get_root_pos_batch(full_frame_at_time_batch)
        root_orn = AMPLoaderM92b.get_root_rot_batch(full_frame_at_time_batch)

        env.root_states[env_ids, :3] = root_pos
        env.root_states[env_ids, 3:7] = root_orn
        env.root_states[env_ids, 7:10] = quat_rotate(
            root_orn,
            AMPLoaderM92b.get_linear_vel_batch(full_frame_at_time_batch),
        )
        env.root_states[env_ids, 10:13] = quat_rotate(
            root_orn,
            AMPLoaderM92b.get_angular_vel_batch(full_frame_at_time_batch),
        )
        # print('-----------------------------------')
        # print(AMPLoaderM92b.get_angular_vel_batch(full_frame_at_time_batch),)
        # print(quat_rotate(
        #     root_orn,
        #     AMPLoaderM92b.get_angular_vel_batch(full_frame_at_time_batch),
        # ))

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        env.gym.set_actor_root_state_tensor_indexed(
            env.sim,
            gymtorch.unwrap_tensor(env.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

        dof_pos = AMPLoaderM92b.get_joint_pose_batch(full_frame_at_time_batch)
        dof_vel = AMPLoaderM92b.get_joint_vel_batch(full_frame_at_time_batch)
        selected_dof_pos = dof_pos
        selected_dof_vel = dof_vel
        # cols_to_remove = [19, 20, 21, 26, 27, 28] # left and right wrist pitch roll yaw
        # selected_dof_pos = torch.cat([selected_dof_pos[:, [i]] for i in range(dof_pos.shape[1]) if i not in cols_to_remove], dim=-1) # 23 dof lock wrist
        # selected_dof_vel = torch.cat([selected_dof_vel[:, [i]] for i in range(dof_vel.shape[1]) if i not in cols_to_remove], dim=-1)
        env.dof_pos[env_ids] = selected_dof_pos
        env.dof_vel[env_ids] = selected_dof_vel
        # env.dof_pos[env_ids] = AMPLoaderM92b.get_joint_pose_batch(full_frame_at_time_batch)
        # env.dof_vel[env_ids] = AMPLoaderM92b.get_joint_vel_batch(full_frame_at_time_batch)

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        env.gym.set_dof_state_tensor_indexed(
            env.sim,
            gymtorch.unwrap_tensor(env.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )
        # contact_label = full_frame_at_time_batch[0, -4:]
        # left_foot_on_floor = contact_label[0].bool()
        # left_foot_on_board = contact_label[1].bool()
        # right_foot_on_floor = contact_label[2].bool()
        # right_foot_on_board = contact_label[3].bool()
        # # breakpoint()
        # left_foot_indices = 7
        # right_foot_indices = 14
        

        # if right_foot_on_floor:
        #     gym.set_rigid_body_color(env.envs[0], 0, right_foot_indices, gymapi.MESH_VISUAL,
        #                                     gymapi.Vec3(0., 1., 0.)) # green
        # if right_foot_on_board:
        #     gym.set_rigid_body_color(env.envs[0], 0, right_foot_indices, gymapi.MESH_VISUAL,
        #                                     gymapi.Vec3(0., 0., 1.)) # blue
        # if left_foot_on_floor:
        #     gym.set_rigid_body_color(env.envs[0], 0, left_foot_indices, gymapi.MESH_VISUAL,
        #                                     gymapi.Vec3(0., 1., 0.))
        # if left_foot_on_board:
        #     gym.set_rigid_body_color(env.envs[0], 0, left_foot_indices, gymapi.MESH_VISUAL,
        #                                     gymapi.Vec3(0., 0., 1.))
        # if ~right_foot_on_floor and ~right_foot_on_board:
        #     gym.set_rigid_body_color(env.envs[0], 0, right_foot_indices, gymapi.MESH_VISUAL,
        #                                     gymapi.Vec3(1., 0., 0.))
        # if ~left_foot_on_floor and ~left_foot_on_board:
        #     gym.set_rigid_body_color(env.envs[0], 0, left_foot_indices, gymapi.MESH_VISUAL,
        #                                     gymapi.Vec3(1., 0., 0.))

        # physics step
        actions = torch.zeros((env_cfg.env.num_envs, env.num_actions), device=env.sim_device)
        env.step(actions.detach())
        # breakpoint()
        sleep_time = (motion_dt * SLOWDOWN_RATIO - time.time() + last_time)
        if sleep_time < 0:
            sleep_time = 0
        time.sleep(sleep_time)
        # print("sleep_time:", sleep_time)
        last_time = time.time()

        # get observations from agent
        amp_observations = env.get_whole_amp_observations()
        foot_pos_amp = AMPLoaderM92b.get_tar_toe_pos_local_batch(full_frame_at_time_batch)
        amp_foot_obs = amp_observations[0, env.num_dofs : env.num_dofs + 12]

        # data_dof_pos = dof_pos[0].cpu().numpy()
        # data_dof_pos_pose = fv_utils.make_pose(data_dof_pos, np.zeros(23,))
        # fv.pushFrame(data_dof_pos_pose, "dof_pos")
        root_pos = root_pos[0].cpu().numpy()
        data_root_pos_pose = fv_utils.make_pose(root_pos, np.zeros(3,))
        # fv.pushFrame(data_root_pos_pose, "root_pos")
        # data_left_foot_pos = foot_pos_amp[0, 0:3].cpu().numpy()
        # data_right_foot_pos = foot_pos_amp[0, 3:6].cpu().numpy()
        # data_left_foot_pose = fv_utils.make_pose(data_left_foot_pos, np.array([0, 0, 0]))
        # data_right_foot_pose = fv_utils.make_pose(data_right_foot_pos, np.array([0, 0, 0])
        #                                           )
        # data_left_hand_pos = foot_pos_amp[0, 6:9].cpu().numpy()
        # data_right_hand_pos = foot_pos_amp[0, 9:12].cpu().numpy()
        # data_left_hand_pose = fv_utils.make_pose(data_left_hand_pos, np.array([0, 0, 0]))
        # data_right_hand_pose = fv_utils.make_pose(data_right_hand_pos, np.array([0, 0, 0]))

        # obs_left_foot_pos = amp_foot_obs[0:3].cpu().numpy()
        # obs_right_foot_pos = amp_foot_obs[3:6].cpu().numpy()
        # obs_left_foot_pose = fv_utils.make_pose(obs_left_foot_pos, np.array([0, 0, 0]))
        # obs_right_foot_pose = fv_utils.make_pose(obs_right_foot_pos, np.array([0, 0, 0]))
        # obs_left_hand_pos = amp_foot_obs[6:9].cpu().numpy()
        # obs_right_hand_pos = amp_foot_obs[9:12].cpu().numpy()
        # obs_left_hand_pose = fv_utils.make_pose(obs_left_hand_pos, np.array([0, 0, 0]))
        # obs_right_hand_pose = fv_utils.make_pose(obs_right_hand_pos, np.array([0, 0, 0]))

        # fv.pushFrame(data_left_foot_pose, "left_foot")
        # fv.pushFrame(data_right_foot_pose, "right_foot")
        # fv.pushFrame(obs_left_foot_pose, "left_foot_obs")
        # fv.pushFrame(obs_right_foot_pose, "right_foot_obs")
        # fv.pushFrame(data_left_hand_pose, "left_hand")
        # fv.pushFrame(data_right_hand_pose, "right_hand")
        # fv.pushFrame(obs_left_hand_pose, "left_hand_obs")
        # fv.pushFrame(obs_right_hand_pose, "right_hand_obs")

        dof_pos_data = AMPLoaderM92b.get_joint_pose_batch(full_frame_at_time_batch)
        dof_pos_obs = amp_observations[0, 0:env.num_dofs]


        root_pos_data = AMPLoaderM92b.get_root_pos_batch(full_frame_at_time_batch)
        root_height_data = root_pos_data[:, 2]
        root_height_obs = amp_observations[0, -1]



        dof_vel_data = AMPLoaderM92b.get_joint_vel_batch(full_frame_at_time_batch)
        dof_vel_obs = amp_observations[0, env.num_dofs+12+3+3 : env.num_dofs+12+3+3 + env.num_dofs]


        base_lin_vel_data = AMPLoaderM92b.get_linear_vel_batch(full_frame_at_time_batch)
        base_lin_vel_obs = amp_observations[0, env.num_dofs+12 : env.num_dofs+12 + 3]


        base_ang_vel_data = AMPLoaderM92b.get_angular_vel_batch(full_frame_at_time_batch)
        base_ang_vel_obs = amp_observations[0, env.num_dofs+12+3 : env.num_dofs+12+3 + 3]
        # breakpoint()



    print("===============Done!!!===============")

if __name__ == "__main__":
    SLOWDOWN_RATIO = 1
    args = get_args()
    play(args)
