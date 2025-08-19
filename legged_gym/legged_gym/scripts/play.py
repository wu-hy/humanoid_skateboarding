import sys
from legged_gym import LEGGED_GYM_ROOT_DIR
import os
import joblib
from datetime import datetime

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger

import torch
import time

import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from multiprocessing import Process, Value


def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 100)
    env_cfg.terrain.num_rows = 4
    env_cfg.terrain.num_cols = 4
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.control.action_scale = 0.25
    env_cfg.curriculum.pull_force = False
    env_cfg.env.test = True

    env_cfg.env.amp_num_preload_transitions = 1

    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()

    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, env_cfg=env_cfg, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', 'exported')
    os.makedirs(path, exist_ok=True)
    # path = os.path.join(path, 'policy_12.pt') # 导出模型的名称
    export_policy_as_jit(ppo_runner.alg.actor_critic, path)
    print('Exported policy as jit script to: ', path)
    if args.record_motion:
        motions_for_saving = {'root_trans_offset':[], 'pose_aa':[], 'dof':[], 'root_rot':[], 'root_lin_vel':[], 'root_ang_vel':[], 
                              'dof_vel':[], 'key_body_pos':[], 'key_body_rot':[], 'key_body_vel':[],
                              'board_root_pos':[], 'board_root_rot':[], 'board_root_vel':[], 'board_root_ang_vel':[],
                              'left_ankle_force':[], 'right_ankle_force':[]}

    logger = Logger(env.dt)
    for i in range(10*int(env.max_episode_length)):

        result = env.gym.fetch_results(env.sim, True)
        actions = policy(obs.detach())
        # breakpoint()
        # if train_cfg.runner_class_name == 'AMPOnPolicyRunner' or train_cfg.runner_class_name == 'AMPVAEOnPolicyRunner':.
        if 'AMP' in train_cfg.runner_class_name :
            obs, _, rews, dones, infos, _, _ = env.step(actions.detach())
        else: # OnPolicyRunner
            obs, _, rews, dones, infos = env.step(actions.detach()) 
        if dones[0]:
            print(f'reset at {i} step')
        if args.record_motion:

            # only save the first env
            root_trans = env.humanoid_root_state[0, :3].cpu()
            root_trans -= env.env_origins[0, :3].cpu()  # offset to origin
            root_rot = env.humanoid_root_state[0, 3:7].cpu()
            dof_pos = env.dof_pos[0].cpu()
            dof_vel = env.dof_vel[0].cpu()
            root_lin_vel = env.root_states[0, 7:10].cpu()  
            root_ang_vel = env.root_states[0, 10:13].cpu()

            left_foot_pos = env.rigid_body_states[0, env.left_ankle_indices, :3].squeeze(-2).cpu()
            right_foot_pos = env.rigid_body_states[0, env.right_ankle_indices, :3].squeeze(-2).cpu()
            left_foot_vel = env.rigid_body_states[0, env.left_ankle_indices, 7:10].squeeze(-2).cpu()
            right_foot_vel = env.rigid_body_states[0, env.right_ankle_indices, 7:10].squeeze(-2).cpu()
            left_foot_rot = env.rigid_body_states[0, env.left_ankle_indices, 3:7].squeeze(-2).cpu()
            right_foot_rot = env.rigid_body_states[0, env.right_ankle_indices, 3:7].squeeze(-2).cpu()
            key_body_pos = torch.cat([left_foot_pos, right_foot_pos])
            key_body_rot = torch.cat([left_foot_rot, right_foot_rot])
            key_body_vel = torch.cat([left_foot_vel, right_foot_vel])

            board_root_pos = env.obj_root_state[0, :3].cpu()
            board_root_rot = env.obj_root_state[0, 3:7].cpu()
            board_root_vel = env.obj_root_state[0, 7:10].cpu()
            board_root_ang_vel = env.obj_root_state[0, 10:13].cpu()

            left_ankle_force_z = env.contact_forces[0, env.left_ankle_indices, :].squeeze(-2).cpu()
            right_ankle_force_z = env.contact_forces[0, env.right_ankle_indices, :].squeeze(-2).cpu()

            motions_for_saving['root_trans_offset'].append(root_trans)
            motions_for_saving['pose_aa'].append(root_rot)
            motions_for_saving['dof'].append(dof_pos)
            motions_for_saving['root_rot'].append(root_rot)
            # motions_for_saving['action'].append(actions)
            # motions_for_saving['terminate'].append(dones)
            motions_for_saving['root_lin_vel'].append(root_lin_vel)
            motions_for_saving['root_ang_vel'].append(root_ang_vel)
            motions_for_saving['dof_vel'].append(dof_vel)
            # motions_for_saving['contact_mask'].append(contact_mask)
            motions_for_saving['key_body_pos'].append(key_body_pos)
            motions_for_saving['key_body_rot'].append(key_body_rot)
            motions_for_saving['key_body_vel'].append(key_body_vel)

            motions_for_saving['board_root_pos'].append(board_root_pos)
            motions_for_saving['board_root_rot'].append(board_root_rot)
            motions_for_saving['board_root_vel'].append(board_root_vel)
            motions_for_saving['board_root_ang_vel'].append(board_root_ang_vel)

            motions_for_saving['left_ankle_force'].append(left_ankle_force_z)
            motions_for_saving['right_ankle_force'].append(right_ankle_force_z)
            
    
    if args.record_motion:
        dump_data = {}
        # num_frames = len(motions_for_saving['dof'])
        keys_to_save = motions_for_saving.keys()

        # motion_key = f"all_motion{self.num_envs}" 
        # dump_data[motion_key] = {
        #     key: self.saved_motion_dict[key] for key in keys_to_save
        # }
        # dump_data[motion_key]['fps'] = 1 / self.dt
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # save_folder = f"../datasets/g1_motion/skateboarding/recorded_motion_from_host/{timestamp}"
        # os.makedirs(save_folder, exist_ok=True)
        save_path = f"../datasets/g1_motion/skateboarding/recorded_motion_from_host/{timestamp}_{args.task}.pkl"

        # print("self._motion_episode_length=", self._motion_episode_length)
        # breakpoint()
        saved_motion_dict = {}
        for k, v in motions_for_saving.items():
            saved_motion_dict[k] = torch.stack(v).numpy()
            print("DEBUG: ",k,saved_motion_dict[k].shape, saved_motion_dict[k].dtype)


        # env pos offset for the first env is [0, 0, 0]
        # saved_motion_dict['root_trans_offset'] -= env.env_origins.cpu().numpy().reshape(-1, 1, 3)[0] # we only save the first env
        # saved_motion_dict['key_body_pos'] -= env.env_origins.cpu().numpy().reshape(-1, 1, 3)[0] 
        # saved_motion_dict['board_root_pos'] -= env.env_origins.cpu().numpy().reshape(-1, 1, 3)[0]

        motion_key = f"motion{i}" 
        dump_data[motion_key] = {
            key: saved_motion_dict[key] for key in keys_to_save
        }
        dump_data[motion_key]['fps'] = 1 / env.dt

        joblib.dump(dump_data, save_path, compress=3)

        print(f"Saved motion data to {save_path}")

if __name__ == '__main__':
    MOVE_CAMERA = True
    args = get_args()
    play(args)
