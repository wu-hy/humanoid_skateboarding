"""Replay AMP trajectories."""
import cv2
from legged_gym import LEGGED_GYM_ROOT_DIR
import os
import glob
import json
import joblib

from isaacgym import gymapi, gymtorch
from legged_gym.envs import *
from legged_gym.utils import get_args

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

from legged_gym.utils.math import (
    quat_rotate,
    euler_xyz_to_quat,
    quat_apply_yaw,
    quat_apply_yaw_inverse,
    quat_mul_yaw_inverse,
    quat_conjugate,
    quat_apply,
    quat_mul,
    quat_to_euler_xyz,
    quat_to_rot6d,
    quat_to_angle_axis,
    torch_rand_float,
    quat_conjugate,
)

import numpy as np
import torch
from FramesViewer.viewer import Viewer
import FramesViewer.utils as fv_utils
from rsl_rl.datasets.motion_loader_m92b import AMPLoaderM92b
import time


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


# 99 = root_pos(3) + root_rot(4) + dof_pos(23) + key_pos_local(12) + root_vel_local(3) + root_ang_vel_local(3) + dof_vel(23) + key_vel_local(12) + key_rot_local(16)
# MOTION_FILE = glob.glob('/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/tt_huabang_from_xi_dong_local_yaw_frame.txt')
# MOTION_FILE = glob.glob('/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/mount_on_board/0-mount_on_board_own4.txt')
MOTION_FILE = glob.glob('/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/0-skateboarding2_gui2_g1_29.txt')
# MOTION_FILE = glob.glob('/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/None_20250707_162258_1x1000-179.txt')
def play(args):

    gym = gymapi.acquire_gym()
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    for k in env_cfg.control.stiffness.keys():
        env_cfg.control.stiffness[k] = 0.0
    for k in env_cfg.control.damping.keys():
        env_cfg.control.damping[k] = 0.0
    env_cfg.sim.dt = 0.001
    env_cfg.control.decimation = 1
    # override some parameters for testing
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
    # motion_path = '/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/0-skateboarding2_gui2_g1_29.txt'
    # with open(motion_path, 'r') as f:
    #     motion_data = json.load(f)
    # # 创建示例数据 - 1000行×23列的数组
    # motion_data = torch.tensor(motion_data['Frames'], dtype=torch.float32, device=env.device)
    # dof = motion_data[:, 7:30]  # 假设第8到36列是23个关节的DOF数据
    # dof_vel = motion_data[:, 48:71]
    # root_pos = motion_data[:, 0:3]
    # root_rot = motion_data[:, 3:7]
    # root_vel = motion_data[:, 42:45]
    # root_ang_vel = motion_data[:, 45:48]

    motion_path = '/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/recorded_motion_from_host/2025-07-24_15-49-38_g1_amp_mount_on_board_2slow.pkl'
    motion_data_dict = joblib.load(motion_path)
    first_key = next(iter(motion_data_dict))
    motion_data = motion_data_dict[first_key]  # Assuming the first key contains the motion data
    root_pos = torch.tensor(motion_data['root_trans_offset'], dtype=torch.float32, device=env.device)
    root_rot = torch.tensor(motion_data['root_rot'], dtype=torch.float32, device=env.device)
    dof = torch.tensor(motion_data['dof'], dtype=torch.float32, device=env.device)
    root_vel = torch.tensor(motion_data['root_lin_vel'], dtype=torch.float32, device=env.device)
    root_ang_vel = torch.tensor(motion_data['root_ang_vel'], dtype=torch.float32, device=env.device)
    dof_vel = torch.tensor(motion_data['dof_vel'], dtype=torch.float32, device=env.device)

    key_body_pos = torch.tensor(motion_data['key_body_pos'], dtype=torch.float32, device=env.device)
    key_body_rot = torch.tensor(motion_data['key_body_rot'], dtype=torch.float32, device=env.device)
    key_body_vel = torch.tensor(motion_data['key_body_vel'], dtype=torch.float32, device=env.device)


    #  board state in global frame
    board_root_pos = torch.tensor(motion_data['board_root_pos'], dtype=torch.float32, device=env.device)
    board_root_rot = torch.tensor(motion_data['board_root_rot'], dtype=torch.float32, device=env.device)
    board_root_vel = torch.tensor(motion_data['board_root_vel'], dtype=torch.float32, device=env.device)
    board_root_ang_vel = torch.tensor(motion_data['board_root_ang_vel'], dtype=torch.float32, device=env.device)
    n_frame = dof.shape[0]
    # breakpoint()


    # frame viewer setup
    # fv = Viewer()
    # fv.start()

    t = 0.0             # time of the current trajectory
    traj_idx = 0        # trajectory index
    last_time = time.time()

    print("================Start==============")
    # while traj_idx < len(env.amp_loader.trajectory_lens):
    #     motion_dt = env.amp_loader.trajectory_frame_durations[traj_idx]
    #     motion_dt = motion_dt.cpu().numpy()
    #     motion_len = env.amp_loader.trajectory_lens[traj_idx]

    #     if (t + motion_dt*2) >= motion_len:
    #         traj_idx += 1
    #         t = 0
    #         if traj_idx >= len(env.amp_loader.trajectory_lens):
    #             # continue loop
    #             traj_idx = 0
    #             t = 0
    #     else:
    #         t += motion_dt
    # for i in range(n_frame):
    for i in range(1):
        # env_ids = torch.arange(env.num_envs, device=env.device)
        env_ids = torch.tensor([0], device=env.device)  # only one env for testing
        # get frame from motion data
        # traj_idx_t = torch.tensor([traj_idx], dtype=torch.int64, device=env.device)
        # time_t = torch.tensor([t], dtype=torch.float32, device=env.device)
        # full_frame_at_time_batch = env.amp_loader.get_full_frame_at_time_batch(traj_idx_t, time_t)
        # root_pos = AMPLoaderM92b.get_root_pos_batch(full_frame_at_time_batch)
        # root_orn = AMPLoaderM92b.get_root_rot_batch(full_frame_at_time_batch)

        env.root_states[env_ids, :3] = root_pos[i]
        env.root_states[env_ids, 3:7] = root_rot[i]
        env.root_states[env_ids, 7:10] = root_vel[i]
        env.root_states[env_ids, 10:13] =  root_ang_vel[i]
        # print(env.root_states[env_ids, 10:13])

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        env.gym.set_actor_root_state_tensor_indexed(
            env.sim,
            gymtorch.unwrap_tensor(env.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

        # dof_pos = AMPLoaderM92b.get_joint_pose_batch(full_frame_at_time_batch)
        # dof_vel = AMPLoaderM92b.get_joint_vel_batch(full_frame_at_time_batch)
        # selected_dof_pos = dof_pos
        # selected_dof_vel = dof_vel
        # cols_to_remove = [19, 20, 21, 26, 27, 28] # left and right wrist pitch roll yaw
        # selected_dof_pos = torch.cat([selected_dof_pos[:, [i]] for i in range(dof_pos.shape[1]) if i not in cols_to_remove], dim=-1) # 23 dof lock wrist
        # selected_dof_vel = torch.cat([selected_dof_vel[:, [i]] for i in range(dof_vel.shape[1]) if i not in cols_to_remove], dim=-1)
        env.dof_pos[env_ids] = dof[i]
        env.dof_vel[env_ids] = dof_vel[i]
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
        sleep_time = (0.02 * SLOWDOWN_RATIO - time.time() + last_time)
        if sleep_time < 0:
            sleep_time = 0
        time.sleep(sleep_time)
        # print("sleep_time:", sleep_time)
        last_time = time.time()

        # get observations from agent
        # amp_observations = env.get_whole_amp_observations()
        # foot_pos_amp = AMPLoaderM92b.get_tar_toe_pos_local_batch(full_frame_at_time_batch)
        # amp_foot_obs = amp_observations[0, env.num_dofs : env.num_dofs + 12]

        # data_dof_pos = dof_pos[0].cpu().numpy()
        # data_dof_pos_pose = fv_utils.make_pose(data_dof_pos, np.zeros(23,))
        # fv.pushFrame(data_dof_pos_pose, "dof_pos")
        # root_pos = root_pos[0].cpu().numpy()
        # data_root_pos_pose = fv_utils.make_pose(root_pos, np.zeros(3,))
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

        # dof_pos_data = AMPLoaderM92b.get_joint_pose_batch(full_frame_at_time_batch)
        # dof_pos_obs = amp_observations[0, 0:env.num_dofs]


        # root_pos_data = AMPLoaderM92b.get_root_pos_batch(full_frame_at_time_batch)
        # root_height_data = root_pos_data[:, 2]
        # root_height_obs = amp_observations[0, -1]



        # dof_vel_data = AMPLoaderM92b.get_joint_vel_batch(full_frame_at_time_batch)
        # dof_vel_obs = amp_observations[0, env.num_dofs+12+3+3 : env.num_dofs+12+3+3 + env.num_dofs]


        # base_lin_vel_data = AMPLoaderM92b.get_linear_vel_batch(full_frame_at_time_batch)
        # base_lin_vel_obs = amp_observations[0, env.num_dofs+12 : env.num_dofs+12 + 3]


        # base_ang_vel_data = AMPLoaderM92b.get_angular_vel_batch(full_frame_at_time_batch)
        # base_ang_vel_obs = amp_observations[0, env.num_dofs+12+3 : env.num_dofs+12+3 + 3]
        # breakpoint()
    save_motion_clip =  True
    start_index = 7032
    end_index = 7175
    save_folder = '/home/nuc/projects/HOI/HoST/datasets/g1_motion/skateboarding/recorded_motion_from_host/converted_txt_for_amp'
    motion_name = 'mount_on_board_record_with_board4'
    save_path = os.path.join(save_folder, f"{motion_name}.txt")
    if save_motion_clip:
        new_motion_dict = {}
        # necessary information
        new_motion_dict["LoopMode"] = "Wrap"
        new_motion_dict["FrameDuration"] = 1.0 / 50  # gym 50 FPS
        new_motion_dict["EnableCycleOffsetPosition"] = True
        new_motion_dict["EnableCycleOffsetRotation"] = True
        new_motion_dict["MotionWeight"] = 1.0
        print("source_motion.fps", 50)

        root_pos_clip = root_pos[start_index:end_index].cpu()
        root_lin_vel_global_clip = root_vel[start_index:end_index].cpu()
        root_ang_vel_global_clip = root_ang_vel[start_index:end_index].cpu()
        root_rot_clip = root_rot[start_index:end_index].cpu()
        dof_pos_clip = dof[start_index:end_index].cpu()
        dof_vel_clip = dof_vel[start_index:end_index].cpu()
        key_body_pos_global_clip = key_body_pos[start_index:end_index].cpu()
        key_body_vel_global_clip = key_body_vel[start_index:end_index].cpu()
        key_body_rot_global_clip = key_body_rot[start_index:end_index].cpu()

        board_root_pos_global_clip = board_root_pos[start_index:end_index].cpu()
        board_root_rot_global_clip = board_root_rot[start_index:end_index].cpu()
        board_root_vel_global_clip = board_root_vel[start_index:end_index].cpu()
        board_root_ang_vel_global_clip = board_root_ang_vel[start_index:end_index].cpu()

        n_frames = dof_pos_clip.shape[0]
        print("n_frames:", n_frames)


        # convert to local frame
        root_lin_vel_local = quat_rotate_inverse(root_rot_clip, root_lin_vel_global_clip) # w last
        root_ang_vel_local = quat_rotate_inverse(root_rot_clip, root_ang_vel_global_clip)

        key_body_pos_local = torch.zeros((n_frames, 12)) # 3 for each foot (left and right), 6 reserved for other key body (wrist_yaw, hand)
        key_body_pos_local[:, 0:3] = quat_rotate_inverse(root_rot_clip, key_body_pos_global_clip[:, 0:3] - root_pos_clip[:, :]) # left foot
        key_body_pos_local[:, 3:6] = quat_rotate_inverse(root_rot_clip, key_body_pos_global_clip[:, 3:6] - root_pos_clip[:, :]) # right foot

        key_body_vel_local = torch.zeros((n_frames, 12))
        key_body_vel_local[:, 0:3] = quat_rotate_inverse(root_rot_clip, key_body_vel_global_clip[:, 0:3]) # left foot
        key_body_vel_local[:, 3:6] = quat_rotate_inverse(root_rot_clip, key_body_vel_global_clip[:, 3:6]) # right foot

        key_body_rot_local = torch.zeros((n_frames, 16))
        key_body_rot_local[:, 0:4] = quat_mul(quat_conjugate(root_rot_clip), key_body_rot_global_clip[:, 0:4]) # left foot
        key_body_rot_local[:, 4:8] = quat_mul(quat_conjugate(root_rot_clip), key_body_rot_global_clip[:, 4:8]) # right foot

        # dof_vel = torch.zeros((n_frames, 23)) 
        # dof_vel[:-1, :] = (dof_pos_clip[1:, :] - dof_pos_clip[:-1, :]) / new_motion_dict["FrameDuration"] # assuming 50 FPS
        # dof_vel[-1, :] = dof_vel[-2, :]  # last frame velocity is the same as the second last frame

        # 112 = root_pos(3) + root_rot(4) + dof_pos(23) + key_pos(12) + root_vel(3) + root_ang_vel(3) + dof_vel(23) + key_vel(12) + key_rot(16) + board_root_pos(3) + board_root_rot(4) + board_root_vel(3) + board_root_ang_vel(3)
        # board state in global frame !!!!!!!!!
        new_motion_data = torch.cat([root_pos_clip, root_rot_clip, dof_pos_clip, key_body_pos_local, root_lin_vel_local, root_ang_vel_local, dof_vel_clip, key_body_vel_local, key_body_rot_local,
                                     board_root_pos_global_clip, board_root_rot_global_clip, board_root_vel_global_clip, board_root_ang_vel_global_clip], dim=-1)
        print("new_motion_data.shape:", new_motion_data.shape)

        new_motion_data_list = new_motion_data.numpy().tolist()
        new_motion_data_np = np.round(new_motion_data_list, 5)
        new_motion_data_list = new_motion_data_np.tolist()

        new_motion_dict["Frames"] = new_motion_data_list
        new_motion_str = dict_to_string(new_motion_dict)
        with open(save_path, "w") as f:
            f.write(new_motion_str)
        print(f"Converted motion data saved to {save_path}")


    print("===============Done!!!===============")

if __name__ == "__main__":
    SLOWDOWN_RATIO = 1
    args = get_args()
    play(args)
