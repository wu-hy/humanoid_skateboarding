from legged_gym import LEGGED_GYM_ROOT_DIR, envs
import time
from warnings import WarningMessage
import numpy as np
import os
import copy

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import Tensor
from typing import Tuple, Dict

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.math import wrap_to_pi
from legged_gym.utils.terrain import Terrain
from legged_gym.utils.isaacgym_utils import get_euler_xyz as get_euler_xyz_in_tensor
from legged_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg
from rsl_rl.datasets.motion_loader_m92b import AMPLoaderM92b
from legged_gym.envs.base.ref_state_buffer import RefStateBuffer

from legged_gym.envs.g1.g1_utils import (
    MotionLib, 
    load_imitation_dataset,
    compute_residual_observations,
    tolerance
)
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


class LeggedRobot(BaseTask):
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False
        self._parse_cfg(self.cfg)
        self.num_real_dofs = cfg.env.num_dofs
        self.num_amp_obs = cfg.env.num_amp_observations
        self.num_amp_history_steps = cfg.env.num_amp_history_steps
        AMPLoaderM92b.set_joint_pos_size(23)
        self.obs_amp_type = cfg.env.obs_amp_type

        # multi-task related
        self.task_probs = cfg.env.task_probs
        self.num_tasks = len(self.task_probs)

        # seperate all env to style group
        style_sizes = [int(p * cfg.env.num_envs) for p in cfg.env.task_probs[:-1]]
        style_sizes.append(cfg.env.num_envs - sum(style_sizes))
        assert sum(style_sizes) == cfg.env.num_envs
        print("task_probs:", self.task_probs)
        print("task_sizes:", style_sizes)  # env num for each task
        env_idx = torch.arange(cfg.env.num_envs, device=sim_device)
        self.task_idx = torch.split(env_idx, style_sizes)
        # self.style_idx = {}
        # self.style_idx[0] = env_idx[:2480]
        # self.style_idx[1] = env_idx[2480:]
        # set style color
        self.task_color = {}
        for i in range(self.num_tasks):
            self.task_color[i] = np.random.uniform(0.0, 1.0, size=3)

        # 0: task0, 1: task1, 2: task2 ...
        self.env_task_flag = torch.zeros(cfg.env.num_envs, device=sim_device, dtype=torch.long) # task idx for each env
        for i in range(self.num_tasks):
            self.env_task_flag[self.task_idx[i]] = i


        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        self.num_one_step_obs = self.cfg.env.num_one_step_observations #if not self.cfg.env.add_force else self.cfg.env.num_one_step_observations + 1
        self.num_one_step_privileged_obs = self.cfg.env.num_one_step_privileged_observations
        self.history_length = self.cfg.env.num_history_length
        self.num_actor_obs = self.cfg.env.num_actor_observations
        self.proprioceptive_obs_length = self.num_one_step_obs * self.history_length
        self.critic_privileged_obs_length = self.num_one_step_privileged_obs * self.history_length

        self.amp_loader = AMPLoaderM92b(motion_files=self.cfg.env.amp_motion_files, device=self.device, time_between_frames=self.dt, preload_transitions=True, num_preload_transitions= self.cfg.env.amp_num_preload_transitions,
                                            obs_dim=self.num_amp_obs, obs_type=self.obs_amp_type, num_amp_history_steps=self.num_amp_history_steps, num_tasks=self.num_tasks)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done = True
        self.unactuated_time = self.cfg.env.unactuated_timesteps
        self.unactuated_time *= 0.02 / self.dt
        self.is_gaussian = cfg.rewards.is_gaussian

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        # step physics and render each frame
        self.render()
        # breakpoint()
        for _ in range(self.cfg.control.decimation):
            self.actions *= self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time 
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)

            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            # self.obj_root_state[:, 8] = 0.  # set the object root state y velocity to 0
            # self.obj_root_state[:, 12] = 0.
            # self.gym.refresh_actor_root_state_tensor(self.sim)

            self.gym.simulate(self.sim)
            if self.cfg.env.test:
                elapsed_time = self.gym.get_elapsed_time(self.sim)
                sim_time = self.gym.get_sim_time(self.sim)
                if sim_time-elapsed_time>0:
                    time.sleep(sim_time-elapsed_time)
            
            # vertical pulling force
            if self.cfg.curriculum.pull_force:
                force_tensor = torch.zeros([self.num_envs, self.num_bodies, 3], device=self.device)
                force_tensor[:, self.base_indices, 2] = self.force 

                force_tensor *= (self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time).unsqueeze(1)
                if not self.cfg.curriculum.no_orientation:
                    force_tensor *= (self.projected_gravity[:, 2] < -0.8).unsqueeze(1).unsqueeze(1)
                force_tensor = gymtorch.unwrap_tensor(force_tensor)
                self.gym.apply_rigid_body_force_tensors(self.sim, force_tensor)

            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.dof_pos[:] = self.dof_states[:, self.humanoid_dof_indices, 0]
            self.dof_vel[:] = self.dof_states[:, self.humanoid_dof_indices, 1]
            self.obj_dof_pos[:] = self.dof_states[:, self.obj_dof_indices, 0]
            self.obj_dof_vel[:] = self.dof_states[:, self.obj_dof_indices, 1]
        reset_env_ids, terminal_amp_states = self.post_physics_step()
        # return clipped obs, clipped states (None), rewards, dones and infos
        # breakpoint()
        # print(self.dof_pos[0])
        # print(self.projected_gravity[0])
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras, reset_env_ids, terminal_amp_states
        
    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations 
            calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.real_episode_length_buf += 1

        self.last_episode_length_buf = self.episode_length_buf.clone()

        mask = self.real_episode_length_buf > 13
        self._phase[mask] = torch.fmod(self._phase[mask] + self.dt * self.cfg.rewards.phase_freq, 1.0)

        # prepare quantities
        self.base_pos[:] = self.humanoid_root_state[:, 0:3]
        self.base_quat[:] = self.humanoid_root_state[:, 3:7]
        self.rpy[:] = get_euler_xyz_in_tensor(self.base_quat[:])
        self.init_rpy = None
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.humanoid_root_state[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.humanoid_root_state[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        

        self.obj_base_pos[:] = self.obj_root_state[:, 0:3]
        self.obj_base_quat[:] = self.obj_root_state[:, 3:7]
        self.obj_rpy[:] = get_euler_xyz_in_tensor(self.obj_base_quat[:])
        self.obj_base_lin_vel[:] = quat_rotate_inverse(self.obj_base_quat, self.obj_root_state[:, 7:10])
        self.obj_base_ang_vel[:] = quat_rotate_inverse(self.obj_base_quat, self.obj_root_state[:, 10:13])
        self.obj_projected_gravity[:] = quat_rotate_inverse(self.obj_base_quat, self.gravity_vec)
        

        self._post_physics_step_callback()

        self.left_foot_on_floor_count[self._foot_contact_flag_filtered[:, 1]] += 1
        self.left_foot_on_floor_count[~self._foot_contact_flag_filtered[:, 1]] = 0

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        # print("env_ids", env_ids)
        terminal_amp_states = self.get_amp_observations()[env_ids]
        self.reset_idx(env_ids)
        self.compute_observations() # in some cases a simulation step might be required to refresh some obs (for example body positions)
        # self.store_ref_state()

        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.humanoid_root_state[:, 7:13]
        self.last_last_dof_pos[:] = self.last_dof_pos[:]
        self.last_dof_pos[:] = self.dof_pos[:]

        return env_ids, terminal_amp_states
    
    def get_task_idx(self):
        return self.task_idx

    def seperate_env_idx_to_task_group(self, env_ids):
        task_env_idx = []
        for i in range(self.num_tasks):
            task_i_env_idx = self.task_idx[i][torch.isin(self.task_idx[i], env_ids)]
            task_env_idx.append(task_i_env_idx)
        return task_env_idx

    def seperate_env_idx_to_task_group2(self, env_ids):
        num_envs = env_ids.shape[0]
        

        task_probs = torch.tensor(self.task_probs, 
                                dtype=torch.float32, 
                                device=self.device)
        

        task_choices = torch.multinomial(task_probs, num_envs, replacement=True)
        

        self.env_task_flag[env_ids] = task_choices
        
        # to be reset env ids separated by tasks
        task_env_idx = []  # list of tensors, each tensor contains env ids for a specific task
        for i in range(self.num_tasks):
            task_i_env_idx = torch.where(self.env_task_flag[env_ids] == i)[0]
            task_env_idx.append(env_ids[task_i_env_idx])
        
        # refresh all task idx
        self.task_idx = []  # list[torch.Tensor], each tensor contains env ids for a specific task
        for i in range(self.num_tasks):
            task_i_idx = torch.where(self.env_task_flag[:] == i)[0]
            self.task_idx.append(task_i_idx)
        
        return task_env_idx
 

    def check_termination(self):
        """ Check if environments need to be reset
        """
        

        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        # print("reset_buf1", self.reset_buf)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length 
        self.reset_buf |= self.time_out_buf
        # print("reset_buf2", self.reset_buf)
        self.dof_vel_out = (torch.abs(self.dof_vel.max(dim=1).values) > self.cfg.curriculum.dof_vel_limit) & (self.real_episode_length_buf > self.unactuated_time)
        self.reset_buf |= self.dof_vel_out

        # self.base_vel_out = (torch.norm(self.base_lin_vel[:, :3], dim=-1) > self.cfg.curriculum.base_vel_limit) & (self.real_episode_length_buf > self.unactuated_time)
        # self.reset_buf |= self.base_vel_out

        # check if robot is falling
        self.fallen = (self.base_pos[:, 2] < 0.3) & (self.real_episode_length_buf > self.unactuated_time)
        self.reset_buf |= self.fallen
        # print("reset_buf3", self.reset_buf)
        # print("fallen", self.fallen)

        # no_contact = (torch.abs(self.contact_forces[:, self.obj_base_indices, 2].squeeze(-1).clone()) < 0.1) & (self.real_episode_length_buf > 50)
        # self.reset_buf |= no_contact

        standing = (-self.projected_gravity[:, 2] < 0.7) & (self.real_episode_length_buf > self.unactuated_time)
        self.reset_buf |= standing 

        left_foot_on_floor = self.left_foot_on_floor_count > 150
        self.reset_buf |= left_foot_on_floor
        # print("reset_buf4", self.reset_buf)

    def reset(self):
        """ Reset all robots"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        if self.cfg.env.include_history_steps is not None:
            self.obs_buf_history.reset(
                torch.arange(self.num_envs, device=self.device),
                self.obs_buf[torch.arange(self.num_envs, device=self.device)])
        obs, privileged_obs, _, _, _, _, _ = self.step(torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs, privileged_obs

    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return

        self.extras["episode"] = {}
        self.extras['episode']['base_height'] = self.headheight[env_ids].mean()

        # reset robot states
        task_env_idx = self.seperate_env_idx_to_task_group(env_ids)
        task_env_idx_dict = {'default': [], 'rsi':[]}
        rsi_state_list = []
        for i in range(self.num_tasks):
            rand_perm = torch.randperm(len(task_env_idx[i]))
            rsi_env_num = int(self.cfg.init_state.rsi_prob * len(task_env_idx[i]))
            rsi_idxs = rand_perm[:rsi_env_num]
            default_idxs = rand_perm[rsi_env_num:]
            task_env_idx_dict['default'].append(task_env_idx[i][default_idxs])
            task_env_idx_dict['rsi'].append(task_env_idx[i][rsi_idxs])
            rsi_states = self.amp_loader.get_reference_state_batch(i, len(rsi_idxs))
            rsi_state_list.append(rsi_states)
        # print(task_env_idx_dict['rsi'])
        # breakpoint()
        # print('humanoid_ref_state', rsi_state_list[0][0, :13])
        # print('object_ref_state', rsi_state_list[0][0, -13:])
        
        env_ids_default = torch.cat(task_env_idx_dict['default'], dim=0)
        if len(env_ids_default) > 0:
            self._reset_dofs(task_env_idx_dict['default'])
            self._reset_root_states(task_env_idx_dict['default'])
        env_ids_rsi = torch.cat(task_env_idx_dict['rsi'], dim=0)
        if len(env_ids_rsi) > 0:
            self._reset_dofs_rsi(task_env_idx_dict['rsi'], rsi_state_list)
            self._reset_root_states_rsi(task_env_idx_dict['rsi'], rsi_state_list)
        if len(env_ids) > 0:
            self._refresh_states_tensor(env_ids)

        self._check_feet_contact()
        # self.update_force_curriculum(env_ids)
        self._update_gliding_reward_curriculum(env_ids)

        self._phase[env_ids] = 0.

        # reset buffers
        self.last_actions[env_ids] = 0.
        self.last_last_actions[env_ids] = 0.
        self.last_last_dof_pos[env_ids] = 0
        self.last_dof_pos[env_ids] = 0
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.real_episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.old_headheight[env_ids] = 0
        self.headheight[env_ids] = 0
        self.feet_ori[env_ids] = 0
        # fill extras
        self.delay_buffer[:, env_ids, :] = 0.
        self.left_foot_on_floor_count[env_ids] = 0.

        self._update_average_episode_length(env_ids)
        
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
    
        # self._reset_motions(env_ids)
        self.extras['episode']["force"] = self.force.mean()
        self.extras['episode']['action_scale'] = self.action_rescale
        self.extras['episode']['min_glide_vel'] = self.min_glide_vel

        # reset randomized prop
        if self.cfg.domain_rand.randomize_kp:
            self.Kp_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.kp_range[0], self.cfg.domain_rand.kp_range[1], (len(env_ids), self.num_dofs), device=self.device)
        if self.cfg.domain_rand.randomize_kd:
            self.Kd_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.kd_range[0], self.cfg.domain_rand.kd_range[1], (len(env_ids), self.num_dofs), device=self.device)
        if self.cfg.domain_rand.randomize_actuation_offset:
            self.actuation_offset[env_ids] = torch_rand_float(self.cfg.domain_rand.actuation_offset_range[0], self.cfg.domain_rand.actuation_offset_range[1], (len(env_ids), self.num_dof), device=self.device) * self.torque_limits.unsqueeze(0)
        if self.cfg.domain_rand.randomize_motor_strength:
            self.motor_strength[env_ids] = torch_rand_float(self.cfg.domain_rand.motor_strength_range[0], self.cfg.domain_rand.motor_strength_range[1], (len(env_ids), self.num_dof), device=self.device)
        if self.cfg.domain_rand.delay:
            self.delay_idx[env_ids] = torch.randint(low=0, high=self.cfg.domain_rand.max_delay_timesteps, size=(len(env_ids), ), device=self.device)

    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        if not self.is_gaussian:
            raise NotImplementedError
        else:
            self.rew_buf[:, :] = 0
            task_group_index = self.reward_groups.index('task')
            self.rew_buf[:, task_group_index] = 1
            for i in range(len(self.reward_functions)):
                name = self.reward_names[i]
                rew = self.reward_functions[i]() * self.reward_scales[name]
                if len(rew.shape) == 2 and rew.shape[1] == 1:
                    rew = rew.squeeze(1)
                self.rew_buf[:, task_group_index] *= rew # follow "Learning to Get Up"
                self.episode_sums[name] += rew

        for i in range(len(self.constraints)):
            name = self.constraint_names[i]
            reward_group_name = name.split('_')[0]
            rew = self.constraints[i]() * self.constraints_scales[name]
            task_group_index = self.reward_groups.index(reward_group_name)

            self.rew_buf[:, task_group_index] += rew
            self.episode_sums[name] += rew
            if self.cfg.constraints.only_positive_rewards:
                self.rew_buf[:, task_group_index] = torch.clip(self.rew_buf[:, task_group_index], min=0.)

        if "termination" in self.constraints_scales:
            rew = self._reward_termination() * self.constraints_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

        for rg in self.reward_groups:
            idx = self.reward_groups.index(rg)
            self.episode_sums[rg] = self.rew_buf[:, idx]

    def compute_observations(self):
        """ Computes observations
        """

        # generate task hot key
        for task_id in range(self.num_tasks):
            one_hot = torch.zeros(self.num_tasks, device=self.device)
            one_hot[task_id] = 1
            
            self.task_hot_key[self.task_idx[task_id], :] = one_hot.repeat(len(self.task_idx[task_id]), 1)

        forward = quat_apply(self.base_quat, self.forward_vec)
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        heading = wrap_to_pi(heading).unsqueeze(1)

        obj_pos_local = self.obj_base_pos - self.base_pos

        sin_phase = torch.sin(2. * torch.pi * self._phase).unsqueeze(-1)
        cos_phase = torch.cos(2. * torch.pi * self._phase).unsqueeze(-1)

        current_obs = torch.cat(( 
                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                self.projected_gravity,
                                self.dof_pos * self.obs_scales.dof_pos,
                                self.dof_vel * self.obs_scales.dof_vel,
                                self.actions,
                                # self.base_lin_vel * self.obs_scales.lin_vel, #[:,[0]] 
                                heading,
                                sin_phase,
                                cos_phase,
                                self.task_hot_key,
                                # self._foot_contact_flag_filtered,
                                # self.action_rescale + (torch.rand_like(self.action_rescale) - 0.5) * 0.05,
                                ),dim=-1)
        # print(f'vel_x', self.base_lin_vel[:3,0])
        # breakpoint()

        current_privileged_obs = torch.cat((
                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                self.projected_gravity,
                                self.dof_pos * self.obs_scales.dof_pos,
                                self.dof_vel * self.obs_scales.dof_vel,
                                self.actions,
                                self.base_lin_vel * self.obs_scales.lin_vel, #[:,[0]] 
                                heading,
                                sin_phase,
                                cos_phase,
                                self.task_hot_key,
                                self._foot_contact_flag_filtered,
                                obj_pos_local,
                                self.obj_rpy,
                                self.obj_base_lin_vel,
                                self.obj_base_ang_vel,                  
                                # self.action_rescale + (torch.rand_like(self.action_rescale) - 0.5) * 0.05,
                                ), dim=-1)
        if self.add_noise:
            current_obs += (2 * torch.rand_like(current_obs) - 1) * self.noise_scale_vec

        # current_obs *= self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time
        # self.obs_buf = torch.cat((self.obs_buf[:, self.num_one_step_obs:self.proprioceptive_obs_length], current_obs), dim=-1)
        self.privileged_obs_buf = torch.cat((self.privileged_obs_buf[:, self.num_one_step_privileged_obs:self.critic_privileged_obs_length], current_privileged_obs), dim=-1)

        self.obs_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None], 
            torch.cat([current_obs] * (self.history_length), dim=-1),
            torch.cat([
                self.obs_buf[:, self.num_one_step_obs:self.proprioceptive_obs_length],
                current_obs
            ], dim=-1)
        )

        self.privileged_obs_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None], 
            torch.cat([current_privileged_obs] * (self.history_length), dim=-1),
            torch.cat([
                self.privileged_obs_buf[:, self.num_one_step_privileged_obs:self.critic_privileged_obs_length],
                current_privileged_obs
            ], dim=-1)
        )

    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2 # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()

    def _create_trimesh(self):
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        # """
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size 
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)   
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    #------------- Callbacks --------------
    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        if self.cfg.domain_rand.randomize_friction:
            if env_id==0:
                # prepare friction randomization
                friction_range = self.cfg.domain_rand.friction_range
                self.friction_coeffs = torch_rand_float(friction_range[0], friction_range[1], (self.num_envs,1), device=self.device)

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
    
        if self.cfg.domain_rand.randomize_restitution:
            if env_id==0:
                # prepare restitution randomization
                restitution_range = self.cfg.domain_rand.restitution_range
                self.restitution_coeffs = torch_rand_float(restitution_range[0], restitution_range[1], (self.num_envs,1), device=self.device)

            for s in range(len(props)):
                props[s].restitution = self.restitution_coeffs[env_id]

        return props
    
    def _process_obj_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        # if self.cfg.domain_rand.randomize_friction:
        #     if env_id==0:
        #         # prepare friction randomization
        #         friction_range = self.cfg.domain_rand.friction_range
        #         self.friction_coeffs = torch_rand_float(friction_range[0], friction_range[1], (self.num_envs,1), device=self.device)

        #     for s in range(len(props)):
        #         props[s].friction = self.friction_coeffs[env_id]
    
        # if self.cfg.domain_rand.randomize_restitution:
        #     if env_id==0:
        #         # prepare restitution randomization
        #         restitution_range = self.cfg.domain_rand.restitution_range
        #         self.restitution_coeffs = torch_rand_float(restitution_range[0], restitution_range[1], (self.num_envs,1), device=self.device)

        #     for s in range(len(props)):
        #         props[s].restitution = self.restitution_coeffs[env_id]
        
        # currently simplified
        
        # skateboard 
        props[0].friction = 5

        # skateboard wheels
        for s in range(1, len(props)):
            props[s].friction = 1
            props[s].rolling_friction = 0.0

        for s in range(len(props)):
            props[s].restitution = 0.5

        return props

    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # hard limits
                self.dof_pos_limits[i, 0] = self.dof_pos_limits[i, 0] * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = self.dof_pos_limits[i, 1] * self.cfg.rewards.soft_dof_pos_limit
        return props

    def _process_rigid_body_props(self, props, env_id):
        # randomize base mass
        if self.cfg.domain_rand.randomize_payload_mass:
            props[self.torso_link_index].mass = self.default_rigid_body_mass[self.torso_link_index] + self.payload[env_id, 0]

        if self.cfg.domain_rand.randomize_com_displacement:
            props[self.torso_link_index].com = self.default_com_torso + gymapi.Vec3(self.com_displacement[env_id, 0], self.com_displacement[env_id, 1], self.com_displacement[env_id, 2])
        
        if self.cfg.domain_rand.randomize_link_mass:
            rng = self.cfg.domain_rand.link_mass_range
            for i in range(0, len(props)):
                if i == self.torso_link_index:
                    pass
                scale = np.random.uniform(rng[0], rng[1])
                props[i].mass = scale * self.default_rigid_body_mass[i]

        return props
    
    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        # 
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        # if self.cfg.domain_rand.push_robots and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0) and self.episode_length_buf.to(torch.float32).mean()> 0.7 * self.max_episode_length:
        #     self._push_robots()
        if self.cfg.domain_rand.push_robots and self.push_phase and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()
        self._check_feet_contact()

    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        #pd controller
        actions_scaled = actions * self.action_rescale
    
        self.joint_pos_target = self.dof_pos + actions_scaled
        torques = torch.zeros(self.num_envs, self.num_dof+self.num_obj_dof, dtype=torch.float, device=self.device, requires_grad=False)
        if self.cfg.domain_rand.delay:
            self.delay_buffer = torch.concat((self.delay_buffer[1:], actions_scaled.unsqueeze(0)), dim=0)
            self.joint_pos_target = self.dof_pos + self.delay_buffer[self.delay_idx, torch.arange(len(self.delay_idx)), :]
        else:
            self.joint_pos_target = self.dof_pos + actions_scaled

        # self.joint_pos_target = self.init_dof_pos_list[0] + actions_scaled # same init/default dof pos for all tasks
        # torques = torch.zeros(self.num_envs, self.num_dof+self.num_obj_dof, dtype=torch.float, device=self.device, requires_grad=False)
        # if self.cfg.domain_rand.delay:
        #     self.delay_buffer = torch.concat((self.delay_buffer[1:], actions_scaled.unsqueeze(0)), dim=0)
        #     self.joint_pos_target = self.init_dof_pos_list[0] + self.delay_buffer[self.delay_idx, torch.arange(len(self.delay_idx)), :]
        # else:
        #     self.joint_pos_target = self.init_dof_pos_list[0] + actions_scaled

        control_type = self.cfg.control.control_type
        if control_type=="P":
            torques[:, self.humanoid_dof_indices] = self.p_gains * self.Kp_factors * (self.joint_pos_target - self.dof_pos) - self.d_gains *  self.Kd_factors * self.dof_vel
        elif control_type=="V":
            torques[:, self.humanoid_dof_indices] = self.p_gains*(actions_scaled - self.dof_vel) - self.d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            torques[:, self.humanoid_dof_indices] = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        torques[:, self.humanoid_dof_indices] = self.motor_strength *  torques[:, self.humanoid_dof_indices] + self.actuation_offset
        torques[:, self.humanoid_dof_indices] = torch.clip(torques[:, self.humanoid_dof_indices] , -self.torque_limits, self.torque_limits)
        
        return torques

    def _reset_dofs(self, task_env_idx):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        dof_upper = self.dof_pos_limits[:, 1].view(1, -1)
        dof_lower = self.dof_pos_limits[:, 0].view(1, -1)
        
        env_ids = torch.cat(task_env_idx, dim=0)
        if self.cfg.domain_rand.randomize_initial_joint_pos:
            for i in range(self.num_tasks):
                # default state initialization
                init_dof_pos = self.init_dof_pos_list[i] * torch_rand_float(self.cfg.domain_rand.initial_joint_pos_scale[0], self.cfg.domain_rand.initial_joint_pos_scale[1], (len(task_env_idx[i]), self.num_dof), device=self.device)
                init_dof_pos += torch_rand_float(self.cfg.domain_rand.initial_joint_pos_offset[0], self.cfg.domain_rand.initial_joint_pos_offset[1], (len(task_env_idx[i]), self.num_dof), device=self.device)

                # init_dos_pos = self.init_dof_pos_list[i] * torch_rand_float(self.cfg.domain_rand.initial_joint_pos_scale[0], self.cfg.domain_rand.initial_joint_pos_scale[1], (len(task_env_idx[i]), self.num_dof), device=self.device)
                # init_dos_pos += torch_rand_float(self.cfg.domain_rand.initial_joint_pos_offset[0], self.cfg.domain_rand.initial_joint_pos_offset[1], (len(task_env_idx[i]), self.num_dof), device=self.device)
                self.dof_pos[task_env_idx[i]] = torch.clip(init_dof_pos, dof_lower, dof_upper)
        else:
            # self.dof_pos[env_ids] = self.init_dof_pos_list[i] * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device) + int(self.cfg.domain_rand.random_pose) * torch_rand_float(-1, 1, (len(env_ids), self.num_dof), device=self.device) 
            for i in range(self.num_tasks):
                init_dof_pos = self.init_dof_pos_list[i]
                self.dof_pos[task_env_idx[i]] = torch.clip(init_dof_pos, dof_lower, dof_upper)
            self.dof_vel[env_ids] = 0.

        self.dof_vel[env_ids] = 0.
        self.obj_dof_pos[env_ids] = 0.
        self.obj_dof_vel[env_ids] = 0.

        # env_ids_int32 = env_ids.to(dtype=torch.int32)
        env_ids_int32 = self._humanoid_actor_ids[env_ids]
        obj_env_ids_int32 = self._obj_actor_ids[env_ids]
        combined_ids = torch.sort(torch.cat((env_ids_int32, obj_env_ids_int32), dim=0))[0]
     
        self.dof_states[:, self.humanoid_dof_indices, 0] = self.dof_pos
        self.dof_states[:, self.humanoid_dof_indices, 1] = self.dof_vel
        self.dof_states[:, self.obj_dof_indices, 0] = self.obj_dof_pos
        self.dof_states[:, self.obj_dof_indices, 1] = self.obj_dof_vel
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(combined_ids), len(combined_ids))
        

    def _reset_dofs_rsi(self, task_env_idx, rsi_state_list):
        """ Resets DOF position and velocities of selected environmments
            Positions are set to the RSI reference state.

        Args:
            env_ids (List[int]): Environemnt ids
        """

        env_ids = torch.cat(task_env_idx, dim=0)
        for i in range(self.num_tasks):
            rsi_states = rsi_state_list[i]
            rsi_dof_pos = rsi_states[:, 13:13+self.num_dof]
            rsi_dof_vel = rsi_states[:, 13+self.num_dof:13+2*self.num_dof]
            self.dof_pos[task_env_idx[i]] = rsi_dof_pos
            self.dof_vel[task_env_idx[i]] = rsi_dof_vel
            self.obj_dof_pos[task_env_idx[i]] = 0.
            self.obj_dof_vel[task_env_idx[i]] = 0.


        # env_ids_int32 = env_ids.to(dtype=torch.int32)
        env_ids_int32 = self._humanoid_actor_ids[env_ids]
        obj_env_ids_int32 = self._obj_actor_ids[env_ids]
        combined_ids = torch.sort(torch.cat((env_ids_int32, obj_env_ids_int32), dim=0))[0]
     
        self.dof_states[:, self.humanoid_dof_indices, 0] = self.dof_pos
        self.dof_states[:, self.humanoid_dof_indices, 1] = self.dof_vel
        self.dof_states[:, self.obj_dof_indices, 0] = self.obj_dof_pos
        self.dof_states[:, self.obj_dof_indices, 1] = self.obj_dof_vel

        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(combined_ids), len(combined_ids))

    def _reset_root_states(self, task_env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        env_ids = torch.cat(task_env_ids, dim=0)
        # base position
        if self.custom_origins:
            self.humanoid_root_state[env_ids, :] = self.base_init_state
            self.humanoid_root_state[env_ids, :3] += self.env_origins[env_ids]
            self.humanoid_root_state[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        else:
            for i in range(self.num_tasks):
                env_ids_i = task_env_ids[i]
                self.humanoid_root_state[env_ids_i, :] = self.base_init_state_list[i]
                # self.humanoid_root_state[env_ids_i, :3] += self.env_origins[env_ids_i]
                # self.humanoid_root_state[env_ids_i, :2] += torch_rand_float(-1., 1., (len(env_ids_i), 2), device=self.device)
            # self.humanoid_root_state[env_ids, :] = self.base_init_state
            self.humanoid_root_state[env_ids, :3] += self.env_origins[env_ids]
        
        for i in range(self.num_tasks):
            self.obj_root_state[task_env_ids[i], :] = self.obj_init_state_list[i]
        # self.obj_root_state[env_ids, :] = self.obj_init_state
        self.obj_root_state[env_ids, :3] += self.env_origins[env_ids]
        # print(f"humanoid_root_state0: {self.humanoid_root_state[:, :3]}")
        # print(f"humanoid_root_state1: {self.root_states[[0,2], :3]}")
        # print(f"obj_root_state0: {self.obj_root_state[:, :3]}")
        # print(f"reset_root_state1: {self.root_states[1, :3]}")
        # import ipdb; ipdb.set_trace()
        # self.root_states[[1,3], :3] = 1.5

        # env_ids_int32 = env_ids.to(dtype=torch.int32)
        env_ids_int32 = self._humanoid_actor_ids[env_ids]
        obj_env_ids_int32 = self._obj_actor_ids[env_ids]
        combined_ids = torch.sort(torch.cat((env_ids_int32, obj_env_ids_int32), dim=0))[0]

        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(combined_ids), len(combined_ids))
        
    def _reset_root_states_rsi(self, task_env_ids, rsi_state_list):
        """ Resets ROOT states position and velocities of selected environmments using the RSI reference state.
        Args:
            env_ids (List[int]): Environemnt ids
        """
        env_ids = torch.cat(task_env_ids, dim=0)
        # base position
        for i in range(self.num_tasks):
            env_ids_i = task_env_ids[i]
            rsi_humanoid_root_state_local = rsi_state_list[i][:, :13]
            rsi_humanoid_root_pos = rsi_humanoid_root_state_local[:, :3]
            rsi_humanoid_root_pos += self.env_origins[env_ids_i]
            # rsi_humanoid_root_pos[:,1] += 1.0
            rsi_humanoid_root_rot = rsi_humanoid_root_state_local[:, 3:7]
            rsi_humanoid_root_lin_vel = quat_rotate(rsi_humanoid_root_rot, rsi_humanoid_root_state_local[:, 7:10])
            rsi_humanoid_root_ang_vel = quat_rotate(rsi_humanoid_root_rot, rsi_humanoid_root_state_local[:, 10:13])
            # rsi_humanoid_root_ang_vel = torch.zeros_like(rsi_humanoid_root_lin_vel)
            rsi_humanoid_root_state = torch.cat((rsi_humanoid_root_pos, rsi_humanoid_root_rot, rsi_humanoid_root_lin_vel, rsi_humanoid_root_ang_vel), dim=1)

            rsi_obj_root_state = rsi_state_list[i][:, -13:] # obj states were stored in global frame
            rsi_obj_root_state[:, :3] += self.env_origins[env_ids_i]
            # rsi_obj_root_state[:, 7] = 2.0

            self.humanoid_root_state[env_ids_i, :] = rsi_humanoid_root_state
            self.obj_root_state[env_ids_i, :] = rsi_obj_root_state

        # env_ids_int32 = env_ids.to(dtype=torch.int32)
        env_ids_int32 = self._humanoid_actor_ids[env_ids]
        obj_env_ids_int32 = self._obj_actor_ids[env_ids]
        combined_ids = torch.sort(torch.cat((env_ids_int32, obj_env_ids_int32), dim=0))[0]

        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(combined_ids), len(combined_ids))
        
    def _refresh_states_tensor(self, env_ids):
        env_ids_int32 = self._humanoid_actor_ids[env_ids]
        obj_env_ids_int32 = self._obj_actor_ids[env_ids]
        combined_ids = torch.sort(torch.cat((env_ids_int32, obj_env_ids_int32), dim=0))[0]
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                        gymtorch.unwrap_tensor(self.dof_state),
                                        gymtorch.unwrap_tensor(combined_ids), len(combined_ids))
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(combined_ids), len(combined_ids))
        
    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        # self.humanoid_root_state[:, 7:10] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 3), device=self.device) # lin vel x/y
        rand_vel = torch_rand_float(-max_vel, max_vel, (self.num_envs,), device=self.device)
        self.humanoid_root_state[:, 7] = rand_vel
        # self.obj_root_state[:, 7] = rand_vel
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    # def update_force_curriculum(self, env_ids):
    #     if torch.mean(self.old_headheight[env_ids]) > self.cfg.curriculum.threshold_height:
    #         self.force[env_ids] = (self.force[env_ids] - 20).clamp(0, np.inf)
    #         self.action_rescale[env_ids] = (self.action_rescale[env_ids] - 0.02).clamp(0.25, np.inf)

    def _update_gliding_reward_curriculum(self, env_ids):
        '''
        update the min gliding reward based on the reward
        '''
        env_task_0 = self.task_idx[0][torch.isin(self.task_idx[0], env_ids)]
        mean_episodic_glide_reward = torch.mean(self.episode_sums['task_board_glide'][env_task_0])
        # print(f"mean_episodic_glide_reward: {mean_episodic_glide_reward}, min_glide_vel: {self.min_glide_vel}")
        if mean_episodic_glide_reward / self.max_episode_length > 0.7 * self.cfg.rewards.scales.task_board_glide:
            self.min_glide_vel = torch.clip(self.min_glide_vel + 0.1, min=self.cfg.rewards.min_glide_vel, max=self.cfg.rewards.max_glide_vel-0.1)

    def _update_average_episode_length(self, env_ids):
        num = len(env_ids)
        current_average_episode_length = torch.mean(self.last_episode_length_buf[env_ids], dtype=torch.float)
        
        self.average_episode_length = self.average_episode_length * (1 - num / self.num_compute_average_epl) + current_average_episode_length * (num / self.num_compute_average_epl)
    
    def _check_feet_contact(self):
        """ 
        Check if the feet are in contact with the ground or board
        """
        contact_force_right_foot = self.contact_forces[:, self.right_foot_indices, 2].squeeze(1).clone()
        contact_force_left_foot = self.contact_forces[:, self.left_foot_indices, 2].squeeze(1).clone()
        board_contact_force = self.contact_forces[:, self.obj_base_indices, 2].squeeze(1).clone()
        right_foot_height = self.rigid_body_states[:, self.right_foot_indices, 2].squeeze(1).clone()
        right_toe_height = self.rigid_body_states[:, self.right_toe_indices, 2].squeeze(1).clone()
        left_foot_height = self.rigid_body_states[:, self.left_foot_indices, 2].squeeze(1).clone()
        left_toe_height = self.rigid_body_states[:, self.left_toe_indices, 2].squeeze(1).clone()
        board_height = self.rigid_body_states[:, self.obj_base_indices, 2].squeeze(1).clone()
        # print("------------------------------")
        # print(f"contact_force_right_foot: {contact_force_right_foot[0]}")
        # print(f"contact_force_left_foot: {contact_force_left_foot[0]}")


        # TODO the heights here need to be fine tuned, auxiliary point for the toe?
        # check if the right foot is in contact with the ground
        right_foot_on_floor = (torch.abs(contact_force_right_foot) > 5) & (right_foot_height < 0.1) & (right_toe_height < 0.05)

        # check if the left foot is in contact with the ground
        left_foot_on_floor = (torch.abs(contact_force_left_foot) > 5) & (left_foot_height < 0.1) & (left_toe_height < 0.05)

        # check if the right foot is in contact with the board
        right_foot_on_board = (torch.abs(contact_force_right_foot > 5)) & (right_foot_height > 0.12) & (right_toe_height > 0.12)

        # check if the left foot is in contact with the board
        left_foot_on_board = (torch.abs(contact_force_left_foot > 5)) & (left_foot_height > 0.12) & (left_toe_height > 0.12)

        self._foot_contact_flag = torch.stack((right_foot_on_floor, left_foot_on_floor, right_foot_on_board, left_foot_on_board), dim=-1)
        self._foot_contact_flag_filtered = torch.logical_or(self._foot_contact_flag, self._last_foot_contact_flag)
        self._last_foot_contact_flag = self._foot_contact_flag



        # here only the first environment is visualized
        # green for ground contact, blue for board contact, red for no contact
        if right_foot_on_floor[0]:
            self.gym.set_rigid_body_color(self.envs[0], 0, self.right_foot_indices, gymapi.MESH_VISUAL,
                                            gymapi.Vec3(0., 1., 0.)) # green
        if right_foot_on_board[0]:
            self.gym.set_rigid_body_color(self.envs[0], 0, self.right_foot_indices, gymapi.MESH_VISUAL,
                                            gymapi.Vec3(0., 0., 1.)) # blue
        if left_foot_on_floor[0]:
            self.gym.set_rigid_body_color(self.envs[0], 0, self.left_foot_indices, gymapi.MESH_VISUAL,
                                            gymapi.Vec3(0., 1., 0.))
        if left_foot_on_board[0]:
            self.gym.set_rigid_body_color(self.envs[0], 0, self.left_foot_indices, gymapi.MESH_VISUAL,
                                            gymapi.Vec3(0., 0., 1.))
        if ~right_foot_on_floor[0] and ~right_foot_on_board[0]:
            self.gym.set_rigid_body_color(self.envs[0], 0, self.right_foot_indices, gymapi.MESH_VISUAL,
                                            gymapi.Vec3(1., 0., 0.))
        if ~left_foot_on_floor[0] and ~left_foot_on_board[0]:
            self.gym.set_rigid_body_color(self.envs[0], 0, self.left_foot_indices, gymapi.MESH_VISUAL,
                                            gymapi.Vec3(1., 0., 0.))
    # def _visulize_feet_contact(self):
    #     """ Visualize the feet contact with the ground or board
    #     """

    #     return 
    # def task_transition(self, task_idx, env_ids):
    #     """ Transition to a new task.
    #         Resets the DOFs and root states of the environments belonging to the task.
    #     Args:
    #         task_idx (int): Task index
    #     """
    #     # print(f"task transition to {task_idx}")
    #     task_env_idx = self.task_idx[task_idx]
    #     self._reset_dofs(task_env_idx)
    #     self._reset_root_states(task_env_idx)
    #     self.store_ref_state()
    #     self._refresh_states_tensor(task_env_idx)

    def store_ref_state(self):

        idx_task_0 = self.task_idx[0]
        
        vel_condition = self.obj_root_state[idx_task_0, 7] > 1.2 # board velocity condition
        left_ankle_height = self.rigid_body_states[idx_task_0, self.left_ankle_indices, 2].clone()
        
        left_toe_height = self.rigid_body_states[idx_task_0, self.left_toe_indices, 2].clone()
        left_foot_height = torch.min(left_ankle_height, left_toe_height)
        foot_height_condition = left_foot_height > 0.03 # left foot height condition

        humanoid_root_state = self.humanoid_root_state[idx_task_0, :].clone()
        obj_root_state = self.obj_root_state[idx_task_0, :].clone()
        # humanoid_dof_state = 
        humanoid_dof_pos = self.dof_pos[idx_task_0]
        humanoid_dof_vel = self.dof_vel[idx_task_0]
        obj_dof_pos = self.obj_dof_pos[idx_task_0]
        obj_dof_vel = self.obj_dof_vel[idx_task_0]

        ref_humanoid_root_state = humanoid_root_state[vel_condition & foot_height_condition, :].clone()
        ref_obj_root_state = obj_root_state[vel_condition & foot_height_condition, :].clone()
        ref_humanoid_dof_pos = humanoid_dof_pos[vel_condition & foot_height_condition, :].clone()
        ref_humanoid_dof_vel = humanoid_dof_vel[vel_condition & foot_height_condition, :].clone()
        ref_obj_dof_pos = obj_dof_pos[vel_condition & foot_height_condition, :].clone()
        ref_obj_dof_vel = obj_dof_vel[vel_condition & foot_height_condition, :].clone()

        ref_states = torch.cat((ref_humanoid_root_state, ref_obj_root_state, ref_humanoid_dof_pos, ref_humanoid_dof_vel, ref_obj_dof_pos, ref_obj_dof_vel), dim=-1)
        if ref_states.shape[0] > 0:
            # print(f"ref_state shape: {ref_state.shape}")
            # print(f"ref_state: {ref_state[0]}")
            self.ref_state_buffer.insert(ref_states)
        # else:
        #     print("No reference state found, skipping storing reference state.")

        return

    def get_reconstruction_observations(self):
        """ Get the reconstruction observations for the VAE module.
        """
        reconstruction_obs = torch.cat(( 
                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                self.projected_gravity,
                                self.dof_pos * self.obs_scales.dof_pos,
                                self.dof_vel * self.obs_scales.dof_vel,
                                self.actions,
                                self._foot_contact_flag_filtered,
                                # self.action_rescale + (torch.rand_like(self.action_rescale) - 0.5) * 0.05,
                                ),dim=-1)
        return reconstruction_obs
    
    def get_body_vel_observations(self):
        """ Get the body velocities of the humanoid.
        """
        return self.base_lin_vel

    def get_amp_history_observations(self):
        current_amp_obs = self.get_amp_observations()
        # the latest obs is placed on the end
        self.amp_obs_buf = torch.cat([self.amp_obs_buf[:, 1:].clone(), current_amp_obs[:, None, :].clone()], dim=1)
        amp_obs_flat = self.amp_obs_buf.view(-1, self.num_amp_obs * self.num_amp_history_steps)
        return amp_obs_flat
    
    
    def get_whole_amp_observations(self):
        joint_pos = self.dof_pos
        foot_pos_global = self.rigid_body_states[:, self.key_body_indices, 0:3]
        foot_pos_to_base_global = foot_pos_global - self.root_states[:, 0:3].unsqueeze(1)
        foot_pos_local = torch.zeros([foot_pos_to_base_global.shape[0], 12], device=self.device)
        foot_pos_local[:, 0:3] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 0, :].squeeze(1) - self.root_states[:, 0:3])
        foot_pos_local[:, 3:6] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 1, :].squeeze(1) - self.root_states[:, 0:3])
        foot_pos_local[:, 6:9] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 2, :].squeeze(1) - self.root_states[:, 0:3])
        foot_pos_local[:, 9:12] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 3, :].squeeze(1) - self.root_states[:, 0:3])
        
        base_lin_vel = self.base_lin_vel
        base_ang_vel = self.base_ang_vel
        joint_vel = self.dof_vel
        z_pos = self.root_states[:, 2:3]
        return torch.cat((joint_pos, foot_pos_local, base_lin_vel, base_ang_vel, joint_vel, z_pos), dim=-1)


    def get_amp_observations(self):
        if self.cfg.env.num_amp_observations == 75:
            # return self.get_amp_observations_old()
            return self.get_amp_observations_with_contact()
        elif self.cfg.env.num_amp_observations == 61:
            return self.get_amp_observations_with_task_label()
        elif self.cfg.env.num_amp_observations == 70:
            return self.get_amp_observations_70()
        elif self.cfg.env.num_amp_observations == 59: # 使用之前的观测函数
            return self.get_amp_observations_old()
        elif self.cfg.env.num_amp_observations == 74: # 跌倒爬起的观测数据
            return self.get_amp_observations_74()
        else:
            print("Error: num_amp_observations not supported")
            exit()

    def get_amp_observations_old(self):
        joint_pos = self.dof_pos
        foot_pos_global = self.rigid_body_states[:, self.key_body_indices, 0:3]
        foot_pos_to_base_global = foot_pos_global - self.humanoid_root_state[:, 0:3].unsqueeze(1)
        foot_pos_local = torch.zeros([foot_pos_to_base_global.shape[0], 12], device=self.device)
        foot_pos_local[:, 0:3] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 0, :].squeeze(1) - self.humanoid_root_state[:, 0:3])
        foot_pos_local[:, 3:6] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 1, :].squeeze(1) - self.humanoid_root_state[:, 0:3])
        foot_pos_local[:, 6:9] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 2, :].squeeze(1) - self.humanoid_root_state[:, 0:3])
        foot_pos_local[:, 9:12] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 3, :].squeeze(1) - self.humanoid_root_state[:, 0:3])
        
        base_lin_vel = self.base_lin_vel
        base_ang_vel = self.base_ang_vel
        joint_vel = self.dof_vel
        if self.cfg.terrain.measure_heights:
            z_pos = torch.mean(self.humanoid_root_state[:, 2].unsqueeze(1) - self.measured_heights, dim=1).unsqueeze(1)
        else:
            z_pos = self.humanoid_root_state[:, 2:3]

        # selected_joint_pos = torch.cat([joint_pos[:, :12], joint_pos[:, 12:13], joint_pos[:, 15:16], joint_pos[:, 16:17], joint_pos[:, 19:20]], dim=-1)
        # selected_joint_vel = torch.cat([joint_vel[:, :12], joint_vel[:, 12:13], joint_vel[:, 15:16], joint_vel[:, 16:17], joint_vel[:, 19:20]], dim=-1)
        # selected_joint_pos = joint_pos[:, :12]
        # selected_joint_vel = joint_vel[:, :12]
        selected_joint_pos = joint_pos
        selected_joint_vel = joint_vel
        selected_key_pos = foot_pos_local[:, :6]

        return torch.cat((selected_joint_pos, selected_key_pos, base_lin_vel, base_ang_vel, selected_joint_vel, z_pos), dim=-1)
        # return torch.cat((selected_joint_pos, selected_key_pos,  base_ang_vel, selected_joint_vel, z_pos), dim=-1)

    def get_amp_observations_with_task_label(self):
        joint_pos = self.dof_pos
        foot_pos_global = self.rigid_body_states[:, self.key_body_indices, 0:3]
        foot_pos_to_base_global = foot_pos_global - self.humanoid_root_state[:, 0:3].unsqueeze(1)
        foot_pos_local = torch.zeros([foot_pos_to_base_global.shape[0], 12], device=self.device)
        foot_pos_local[:, 0:3] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 0, :].squeeze(1) - self.humanoid_root_state[:, 0:3])
        foot_pos_local[:, 3:6] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 1, :].squeeze(1) - self.humanoid_root_state[:, 0:3])
        foot_pos_local[:, 6:9] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 2, :].squeeze(1) - self.humanoid_root_state[:, 0:3])
        foot_pos_local[:, 9:12] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 3, :].squeeze(1) - self.humanoid_root_state[:, 0:3])
        
        base_lin_vel = self.base_lin_vel
        base_ang_vel = self.base_ang_vel
        joint_vel = self.dof_vel
        if self.cfg.terrain.measure_heights:
            z_pos = torch.mean(self.humanoid_root_state[:, 2].unsqueeze(1) - self.measured_heights, dim=1).unsqueeze(1)
        else:
            z_pos = self.humanoid_root_state[:, 2:3]

        # selected_joint_pos = torch.cat([joint_pos[:, :12], joint_pos[:, 12:13], joint_pos[:, 15:16], joint_pos[:, 16:17], joint_pos[:, 19:20]], dim=-1)
        # selected_joint_vel = torch.cat([joint_vel[:, :12], joint_vel[:, 12:13], joint_vel[:, 15:16], joint_vel[:, 16:17], joint_vel[:, 19:20]], dim=-1)
        # selected_joint_pos = joint_pos[:, :12]
        # selected_joint_vel = joint_vel[:, :12]
        selected_joint_pos = joint_pos
        selected_joint_vel = joint_vel
        selected_key_pos = foot_pos_local[:, :6]

        # cols_to_remove = [4, 5, 10, 11] # Adjust these indices based on your specific requirements,  here for ankle pitch and roll
        # selected_joint_pos = torch.cat([joint_pos[:, [i]] for i in range(joint_pos.shape[1]) if i not in cols_to_remove], dim=-1) # 25 dof left
        # selected_joint_vel = torch.cat([joint_vel[:, [i]] for i in range(joint_vel.shape[1]) if i not in cols_to_remove], dim=-1)

        # breakpoint()
        return torch.cat((selected_joint_pos, selected_key_pos, base_lin_vel, base_ang_vel, selected_joint_vel, z_pos, self.task_hot_key), dim=-1)
        # return torch.cat((selected_joint_pos, selected_key_pos,  base_ang_vel, selected_joint_vel, z_pos), dim=-1)

    def get_amp_observations_74(self):
        joint_pos = self.dof_pos
        foot_pos_global = self.rigid_state[:, self.key_body_indices, 0:3]
        foot_pos_to_base_global = foot_pos_global - self.root_states[:, 0:3].unsqueeze(1)
        foot_pos_local = torch.zeros([foot_pos_to_base_global.shape[0], 12], device=self.device)
        foot_pos_local[:, 0:3] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 0, :].squeeze(1) - self.root_states[:, 0:3])
        foot_pos_local[:, 3:6] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 1, :].squeeze(1) - self.root_states[:, 0:3])
        foot_pos_local[:, 6:9] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 2, :].squeeze(1) - self.root_states[:, 0:3])
        foot_pos_local[:, 9:12] = quat_rotate_inverse(self.base_quat, foot_pos_global[:, 3, :].squeeze(1) - self.root_states[:, 0:3])
        
        base_lin_vel = self.base_lin_vel
        base_ang_vel = self.base_ang_vel
        joint_vel = self.dof_vel
        if self.cfg.terrain.measure_heights:
            z_pos = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1).unsqueeze(1)
        else:
            z_pos = self.root_states[:, 2:3]

        # selected_joint_pos = torch.cat([joint_pos[:, :12], joint_pos[:, 12:13], joint_pos[:, 15:16], joint_pos[:, 16:17], joint_pos[:, 19:20]], dim=-1)
        # selected_joint_vel = torch.cat([joint_vel[:, :12], joint_vel[:, 12:13], joint_vel[:, 15:16], joint_vel[:, 16:17], joint_vel[:, 19:20]], dim=-1)
        # selected_joint_pos = joint_pos[:, :12]
        # selected_joint_vel = joint_vel[:, :12]
        selected_joint_pos = joint_pos
        selected_joint_vel = joint_vel
        selected_key_pos = foot_pos_local[:, :6]
        return torch.cat((selected_joint_pos, selected_key_pos, base_lin_vel, base_ang_vel, selected_joint_vel, z_pos, self.projected_gravity), dim=-1)

    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        start_index = 6
        noise_vec = torch.zeros(self.num_one_step_obs, device=self.device)# if not self.cfg.env.add_force else torch.zeros(start_index + 3 * self.num_actions + 1, device=self.device)
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[0:3] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[3:6] = noise_scales.gravity * noise_level

        noise_vec[start_index:start_index+self.num_real_dofs] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[start_index+self.num_real_dofs:start_index+2*self.num_real_dofs] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[start_index+2*self.num_real_dofs:start_index+3*self.num_actions] = 0. # previous actions

        return noise_vec

    #----------------------------------------
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        
        # create some wrapper tensors for different slices
        self.root_states = gymtorch.wrap_tensor(actor_root_state) #2 actors: 1 humanoid + 1 skateboard
        num_actors = self.root_states.shape[0] // self.num_envs
        self._humanoid_actor_ids = num_actors * torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        self._obj_actor_ids = self._humanoid_actor_ids + 1
        self.humanoid_root_state = self.root_states.view(self.num_envs, num_actors, 13)[:, 0, :]
        self.obj_root_state = self.root_states.view(self.num_envs, num_actors, 13)[:, 1, :]
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        # breakpoint()
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state).view(self.num_envs, self.num_bodies+self.num_obj_bodies, 13)
        # self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        # self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.dof_pos = self.dof_state.view(self.num_envs, -1, 2)[..., self.humanoid_dof_indices, 0] # humanoid dof pos
        self.dof_vel = self.dof_state.view(self.num_envs, -1, 2)[..., self.humanoid_dof_indices, 1] # humanoid dof vel
        self.obj_dof_pos = self.dof_state.view(self.num_envs, -1, 2)[..., self.obj_dof_indices, 0] # object dof pos
        self.obj_dof_vel = self.dof_state.view(self.num_envs, -1, 2)[..., self.obj_dof_indices, 1] # object dof vel
        self.dof_states = self.dof_state.view(self.num_envs, -1, 2)
        self.base_quat = self.humanoid_root_state[:, 3:7]
        self.rpy = get_euler_xyz_in_tensor(self.base_quat)
        self.base_pos = self.humanoid_root_state[:self.num_envs, 0:3]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis
        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_quat = self.rigid_body_states[:, self.feet_indices, 3:7]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]

        self.obj_base_pos = self.obj_root_state[:, 0:3]
        self.obj_base_quat = self.obj_root_state[:, 3:7]
        self.obj_rpy = get_euler_xyz_in_tensor(self.obj_base_quat)


        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_dofs+self.num_obj_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.humanoid_root_state[:, 7:13])
        self.last_dof_pos = torch.zeros_like(self.dof_pos)
        self.last_last_dof_pos = torch.zeros_like(self.dof_pos)
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False) # x vel, y vel, yaw vel, heading
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,) # TODO change this
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.left_foot_air_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.humanoid_root_state[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.humanoid_root_state[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.obj_base_lin_vel = quat_rotate_inverse(self.obj_base_quat, self.obj_root_state[:, 7:10])
        self.obj_base_ang_vel = quat_rotate_inverse(self.obj_base_quat, self.obj_root_state[:, 10:13])
        self.obj_projected_gravity = quat_rotate_inverse(self.obj_base_quat, self.gravity_vec)
        self.old_headheight = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.headheight = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.feet_ori = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.force = self.cfg.curriculum.force * torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.action_rescale = self.cfg.control.action_scale * torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.delay_buffer = torch.zeros(self.cfg.domain_rand.max_delay_timesteps, self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.amp_obs_buf = torch.zeros((self.num_envs, self.num_amp_history_steps, self.num_amp_obs), device=self.device, dtype=torch.float)

        self.ref_state_buffer = RefStateBuffer(self.num_envs, 2, self.num_dofs + self.num_obj_dof, device=self.device)  # 2 for 2 actors

        # buffers for the feet contact
        self._foot_contact_flag = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device, requires_grad=False)
        self._last_foot_contact_flag = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device, requires_grad=False)
        self._foot_contact_flag_filtered = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device, requires_grad=False)

        self.push_phase = 0

        self.min_glide_vel = torch.tensor(self.cfg.rewards.min_glide_vel, device=self.device, requires_grad=False)
        self.max_glide_vel = torch.tensor(self.cfg.rewards.max_glide_vel, device=self.device, requires_grad=False)

        self._phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)

        self.average_episode_length = 0. 
        self.last_episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float, requires_grad=False)
        self.num_compute_average_epl = self.cfg.rewards.num_compute_average_epl

        self.left_foot_on_floor_count = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

        self.task_hot_key = torch.zeros(self.num_envs, self.num_tasks, dtype=torch.float, device=self.device, requires_grad=False)

        # joint positions offsets and PD gains
        # self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.target_dof_pos = torch.zeros(self.num_envs, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)

        # different initial dof positions for each task
        # self.cfg.init_state.init_joint_angles  list[list[float]]: list of lists with initial joint angles for each task
        self.init_dof_pos_list = []
        for i in range(self.num_tasks):
            init_dof_pos = torch.zeros(self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False)
            for j in range(self.num_dofs):
                name = self.dof_names[j]
                angle = self.cfg.init_state.default_joint_angles[i][name]
                init_dof_pos[j] = angle
            self.init_dof_pos_list.append(init_dof_pos)
        for j in range(self.num_tasks):
            for i in range(self.num_dofs):
                name = self.dof_names[i]
                # angle = self.cfg.init_state.default_joint_angles[name]
                # self.default_dof_pos[i] = angle
                self.target_dof_pos[self.task_idx[j], i] = self.cfg.init_state.target_joint_angles[j][name]
                found = False

                for dof_name in self.cfg.control.stiffness.keys():
                    if dof_name in name:
                        self.p_gains[i] = self.cfg.control.stiffness[dof_name] 
                        self.d_gains[i] = self.cfg.control.damping[dof_name]
                        found = True
                if not found:
                    self.p_gains[i] = 0.
                    self.d_gains[i] = 0.
                    if self.cfg.control.control_type in ["P", "V"]:
                        print(f"PD gain of joint {name} were not defined, setting them to zero")
        # self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

        #randomize kp, kd, motor strength
        self.Kp_factors = torch.ones(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False)
        self.Kd_factors = torch.ones(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False)
        self.actuation_offset = torch.zeros(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False)
        self.height_noise_offset = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.motor_strength = torch.ones(self.num_envs, self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False)

        if self.cfg.domain_rand.randomize_kp:
            self.Kp_factors = torch_rand_float(self.cfg.domain_rand.kp_range[0], self.cfg.domain_rand.kp_range[1], (self.num_envs, self.num_dofs), device=self.device)
        if self.cfg.domain_rand.randomize_kd:
            self.Kd_factors = torch_rand_float(self.cfg.domain_rand.kd_range[0], self.cfg.domain_rand.kd_range[1], (self.num_envs, self.num_dofs), device=self.device)
        if self.cfg.domain_rand.randomize_actuation_offset:
            self.actuation_offset = torch_rand_float(self.cfg.domain_rand.actuation_offset_range[0], self.cfg.domain_rand.actuation_offset_range[1], (self.num_envs, self.num_dof), device=self.device) * self.torque_limits.unsqueeze(0)
        if self.cfg.domain_rand.randomize_motor_strength:
            self.motor_strength = torch_rand_float(self.cfg.domain_rand.motor_strength_range[0], self.cfg.domain_rand.motor_strength_range[1], (self.num_envs, self.num_dofs), device=self.device)
        if self.cfg.domain_rand.randomize_payload_mass:
            self.payload = torch_rand_float(self.cfg.domain_rand.payload_mass_range[0], self.cfg.domain_rand.payload_mass_range[1], (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.randomize_com_displacement:
            self.com_displacement = torch_rand_float(self.cfg.domain_rand.com_displacement_range[0], self.cfg.domain_rand.com_displacement_range[1], (self.num_envs, 3), device=self.device)
            self.com_displacement[:, 0] = self.com_displacement[:, 0] * 4
            self.com_displacement[:, 1] = self.com_displacement[:, 1] * 4
            self.com_displacement[:, 2] = self.com_displacement[:, 2] * 2
        if self.cfg.domain_rand.delay:
            self.delay_idx = torch.randint(low=0, high=self.cfg.domain_rand.max_delay_timesteps, size=(self.num_envs,), device=self.device)

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= 1 #self.dt
        
        for key in list(self.constraints_scales.keys()):
            scale = self.constraints_scales[key]
            if scale==0:
                self.constraints_scales.pop(key) 
            else:
                self.constraints_scales[key] *= self.dt

        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + '_'.join(name.split('_')[1:])
            self.reward_functions.append(getattr(self, name))

        self.constraints = []
        self.constraint_names = []
        for name, scale in self.constraints_scales.items():
            # import ipdb; ipdb.set_trace()
            self.constraint_names.append(name)
            name = '_reward_' + '_'.join(name.split('_')[1:])
            self.constraints.append(getattr(self, name))        

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}
        for name in self.constraint_names:
            self.episode_sums[name] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment, 
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # load object asset
        obj_asset = self._load_object_asset()
        self.num_obj_dof = self.gym.get_asset_dof_count(obj_asset)
        obj_rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(obj_asset)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s and 'auxiliary' not in s]
        penalized_contact_names = []
        # import ipdb; ipdb.set_trace()
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])
        
        # load obj asset names
        obj_names = self.gym.get_asset_rigid_body_names(obj_asset)
        self.num_obj_bodies = len(obj_names)


        # set robot init state
        self.base_init_state_list = []
        for i in range(self.num_tasks):
            base_init_state = self.cfg.init_state.pos[i] + self.cfg.init_state.rot[i] + self.cfg.init_state.lin_vel[i] + self.cfg.init_state.ang_vel[i]
            base_init_state_torch = to_torch(base_init_state, device=self.device, requires_grad=False)
            self.base_init_state_list.append(base_init_state_torch)
        start_pose = gymapi.Transform()
        # start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        # set object init state
        self.obj_init_state_list = []
        for i in range(self.num_tasks):
            obj_init_state = self.cfg.init_state.obj_pos[i] + self.cfg.init_state.obj_rot[i] + self.cfg.init_state.obj_lin_vel[i] + self.cfg.init_state.obj_ang_vel[i]
            obj_init_state_torch = to_torch(obj_init_state, device=self.device, requires_grad=False)
            self.obj_init_state_list.append(obj_init_state_torch)
        obj_start_pose = gymapi.Transform()
        # object_start_pose.p = gymapi.Vec3(*self.object_init_state[:3])

        self.default_rigid_body_mass = torch.zeros(self.num_bodies, dtype=torch.float, device=self.device, requires_grad=False)
        self.torso_link_index = body_names.index("torso_link")

        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.obj_actor_handles = []
        self.envs = []

        if self.cfg.domain_rand.randomize_payload_mass:
            self.payload = torch_rand_float(self.cfg.domain_rand.payload_mass_range[0], self.cfg.domain_rand.payload_mass_range[1], (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.randomize_com_displacement:
            self.com_displacement = torch_rand_float(self.cfg.domain_rand.com_displacement_range[0], self.cfg.domain_rand.com_displacement_range[1], (self.num_envs, 3), device=self.device)
            self.com_displacement[:, 0] = self.com_displacement[:, 0] * 4
            self.com_displacement[:, 1] = self.com_displacement[:, 1] * 4
            self.com_displacement[:, 2] = self.com_displacement[:, 2] * 2

        for i in range(self.num_envs):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

            obj_pos = self.env_origins[i].clone() 
            obj_pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            obj_start_pose.p = gymapi.Vec3(*obj_pos)
                
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)

            obj_rigid_shape_props = self._process_obj_rigid_shape_props(obj_rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(obj_asset, obj_rigid_shape_props)
            obj_actor_handle = self.gym.create_actor(env_handle, obj_asset, obj_start_pose, self.cfg.asset.obj_name, i, self.cfg.asset.self_collisions, 0)

            if i == 0:
                # self.default_com = copy.deepcopy(body_props[0].com)
                self.default_com_torso = copy.deepcopy(body_props[self.torso_link_index].com)
                for j in range(len(body_props)):
                    self.default_rigid_body_mass[j] = body_props[j].mass
            
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)
            self.obj_actor_handles.append(obj_actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

        left_shoulder_names = [s for s in body_names if self.cfg.asset.left_shoulder_name in s and 'keyframe' not in s]
        right_shoulder_names = [s for s in body_names if self.cfg.asset.right_shoulder_name in s and 'keyframe' not in s]
        self.left_shoulder_indices = torch.zeros(len(left_shoulder_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(left_shoulder_names)):
            self.left_shoulder_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], left_shoulder_names[i])
        self.right_shoulder_indices = torch.zeros(len(right_shoulder_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(right_shoulder_names)):
            self.right_shoulder_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], right_shoulder_names[i])

        left_foot_names = [s for s in body_names if self.cfg.asset.left_foot_name in s and 'keyframe' not in s and 'auxiliary' not in s]
        right_foot_names = [s for s in body_names if self.cfg.asset.right_foot_name in s and 'keyframe' not in s and 'auxiliary' not in s]
        self.left_foot_indices = torch.zeros(len(left_foot_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(left_foot_names)):
            self.left_foot_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], left_foot_names[i])

        self.right_foot_indices = torch.zeros(len(right_foot_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(right_foot_names)):
            self.right_foot_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], right_foot_names[i])

        base_name = [s for s in body_names if self.cfg.asset.base_name in s]
        self.base_indices = torch.zeros(len(base_name), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(base_name)):
            self.base_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], base_name[i])

        # import ipdb; ipdb.set_trace()
        left_knee_names = [s for s in body_names if self.cfg.asset.left_knee_name in s and 'keyframe' not in s]
        right_knee_names = [s for s in body_names if self.cfg.asset.right_knee_name in s and 'keyframe' not in s]
        self.left_knee_indices = torch.zeros(len(left_knee_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(left_knee_names)):
            self.left_knee_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], left_knee_names[i])
        self.right_knee_indices = torch.zeros(len(right_knee_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(right_knee_names)):
            self.right_knee_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], right_knee_names[i])

        self.knee_joint_indices = torch.zeros(len(self.cfg.asset.knee_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.knee_joints)):
            self.knee_joint_indices[i] = self.dof_names.index(self.cfg.asset.knee_joints[i])

        self.ankle_joint_indices = torch.zeros(len(self.cfg.asset.ankle_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.ankle_joints)):
            self.ankle_joint_indices[i] = self.dof_names.index(self.cfg.asset.ankle_joints[i])

        self.waist_joint_indices = torch.zeros(len(self.cfg.asset.waist_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.waist_joints)):
            self.waist_joint_indices[i] = self.dof_names.index(self.cfg.asset.waist_joints[i])

        self.keyframe_names = [s for s in body_names if self.cfg.asset.keyframe_name in s]
        self.keyframe_indices = torch.zeros(len(self.keyframe_names), dtype=torch.long, device=self.device)
        for i, name in enumerate(self.keyframe_names):
            self.keyframe_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        self.head_names = [s for s in body_names if self.cfg.asset.head_name in s]
        # import ipdb; ipdb.set_trace()
        self.head_indices = torch.zeros(len(self.head_names), dtype=torch.long, device=self.device)
        for i, name in enumerate(self.head_names):
            self.head_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        self.left_hip_joint_indices = torch.zeros(len(self.cfg.asset.left_hip_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.left_hip_joints)):
            self.left_hip_joint_indices[i] = self.dof_names.index(self.cfg.asset.left_hip_joints[i])
            
        self.right_hip_joint_indices = torch.zeros(len(self.cfg.asset.right_hip_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.right_hip_joints)):
            self.right_hip_joint_indices[i] = self.dof_names.index(self.cfg.asset.right_hip_joints[i])
            
        self.hip_joint_indices = torch.cat((self.left_hip_joint_indices, self.right_hip_joint_indices))

        self.left_hip_roll_joint_indices = torch.zeros(len(self.cfg.asset.left_hip_roll_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.left_hip_roll_joints)):
            self.left_hip_roll_joint_indices[i] = self.dof_names.index(self.cfg.asset.left_hip_roll_joints[i])
            
        self.right_hip_roll_joint_indices = torch.zeros(len(self.cfg.asset.right_hip_roll_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.right_hip_roll_joints)):
            self.right_hip_roll_joint_indices[i] = self.dof_names.index(self.cfg.asset.right_hip_roll_joints[i])
            
        self.hip_roll_joint_indices = torch.cat((self.left_hip_roll_joint_indices, self.right_hip_roll_joint_indices))

        self.left_knee_joint_indices = torch.zeros(len(self.cfg.asset.left_knee_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.left_knee_joints)):
            self.left_knee_joint_indices[i] = self.dof_names.index(self.cfg.asset.left_knee_joints[i])
            
        self.right_knee_joint_indices = torch.zeros(len(self.cfg.asset.right_knee_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.right_knee_joints)):
            self.right_knee_joint_indices[i] = self.dof_names.index(self.cfg.asset.right_knee_joints[i])


        self.left_hip_pitch_joint_indices = torch.zeros(len(self.cfg.asset.left_hip_pitch_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.left_hip_pitch_joints)):
            self.left_hip_pitch_joint_indices[i] = self.dof_names.index(self.cfg.asset.left_hip_pitch_joints[i])
            
        self.right_hip_pitch_joint_indices = torch.zeros(len(self.cfg.asset.right_hip_pitch_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.right_hip_pitch_joints)):
            self.right_hip_pitch_joint_indices[i] = self.dof_names.index(self.cfg.asset.right_hip_pitch_joints[i])
            
        self.hip_pitch_joint_indices = torch.cat((self.left_hip_pitch_joint_indices, self.right_hip_pitch_joint_indices))

        self.all_hip_joint_indices = torch.cat([self.hip_pitch_joint_indices, self.hip_roll_joint_indices, self.hip_joint_indices])

        self.left_shoulder_roll_joint_indices = torch.zeros(len(self.cfg.asset.left_shoulder_roll_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.left_shoulder_roll_joints)):
            self.left_shoulder_roll_joint_indices[i] = self.dof_names.index(self.cfg.asset.left_shoulder_roll_joints[i])
            
        self.right_shoulder_roll_joint_indices = torch.zeros(len(self.cfg.asset.right_shoulder_roll_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.right_shoulder_roll_joints)):
            self.right_shoulder_roll_joint_indices[i] = self.dof_names.index(self.cfg.asset.right_shoulder_roll_joints[i])

        self.shoulder_roll_joint_indices = torch.cat((self.left_shoulder_roll_joint_indices, self.right_shoulder_roll_joint_indices))

        self.left_arm_joint_indices = torch.zeros(len(self.cfg.asset.left_arm_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.left_arm_joints)):
            self.left_arm_joint_indices[i] = self.dof_names.index(self.cfg.asset.left_arm_joints[i])
            
        self.right_arm_joint_indices = torch.zeros(len(self.cfg.asset.right_arm_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.right_arm_joints)):
            self.right_arm_joint_indices[i] = self.dof_names.index(self.cfg.asset.right_arm_joints[i])

        self.humanoid_dof_indices = torch.zeros(len(self.cfg.asset.g1_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.g1_joints)):
            self.humanoid_dof_indices[i] = self.dof_names.index(self.cfg.asset.g1_joints[i])

        # import ipdb; ipdb.set_trace()
        self.upper_body_joint_indices = torch.cat([self.right_arm_joint_indices, self.left_arm_joint_indices, self.waist_joint_indices])
        self.lower_body_joint_indices = torch.cat([self.all_hip_joint_indices, self.knee_joint_indices, self.ankle_joint_indices])

        left_upper_body_names = []
        for target_name in self.cfg.asset.left_upper_body_names:
            for source_name in body_names:
                if target_name in source_name and 'keyframe' not in source_name and 'aux' not in source_name:
                    left_upper_body_names.append(source_name)
        self.left_upper_body_indices = torch.zeros(len(left_upper_body_names), dtype=torch.long, device=self.device)
        self.left_upper_body_names = left_upper_body_names
        for i, name in enumerate(left_upper_body_names):
            self.left_upper_body_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        
        right_upper_body_names = []
        for target_name in self.cfg.asset.right_upper_body_names:
            for source_name in body_names:
                if target_name in source_name and 'keyframe' not in source_name and 'aux' not in source_name:
                    right_upper_body_names.append(source_name)
        self.right_upper_body_indices = torch.zeros(len(right_upper_body_names), dtype=torch.long, device=self.device)
        self.right_upper_body_names = right_upper_body_names
        for i, name in enumerate(right_upper_body_names):
            self.right_upper_body_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        left_lower_body_names = []
        for target_name in self.cfg.asset.left_lower_body_names:
            for source_name in body_names:
                if target_name in source_name and 'keyframe' not in source_name and 'aux' not in source_name:
                    left_lower_body_names.append(source_name)
        self.left_lower_body_indices = torch.zeros(len(left_lower_body_names), dtype=torch.long, device=self.device)
        self.left_lower_body_names = left_lower_body_names
        for i, name in enumerate(left_lower_body_names):
            self.left_lower_body_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        right_lower_body_names = []
        for target_name in self.cfg.asset.right_lower_body_names:
            for source_name in body_names:
                if target_name in source_name and 'keyframe' not in source_name and 'aux' not in source_name:
                    right_lower_body_names.append(source_name)
        self.right_lower_body_indices = torch.zeros(len(right_lower_body_names), dtype=torch.long, device=self.device)
        self.right_lower_body_names = right_lower_body_names
        for i, name in enumerate(right_lower_body_names):
            self.right_lower_body_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        left_ankle_names = []
        for target_name in self.cfg.asset.left_ankle_names:
            for source_name in body_names:
                if target_name in source_name and 'keyframe' not in source_name:
                    left_ankle_names.append(source_name)
        self.left_ankle_indices = torch.zeros(len(left_ankle_names), dtype=torch.long, device=self.device)
        self.left_ankle_names = left_ankle_names
        for i, name in enumerate(left_ankle_names):
            self.left_ankle_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        right_ankle_names = []
        for target_name in self.cfg.asset.right_ankle_names:
            for source_name in body_names:
                if target_name in source_name and 'keyframe' not in source_name:
                    right_ankle_names.append(source_name)
        self.right_ankle_indices = torch.zeros(len(right_ankle_names), dtype=torch.long, device=self.device)
        self.right_ankle_names = right_ankle_names
        for i, name in enumerate(right_ankle_names):
            self.right_ankle_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        
        key_body_names = []
        for name in self.cfg.asset.key_body_name:
            key_body_names.extend([s for s in body_names if name in s])
        self.key_body_indices = torch.zeros(len(key_body_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(key_body_names)):
            self.key_body_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], key_body_names[i])

        self.left_toe_indices = torch.zeros(len(self.cfg.asset.left_toe_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.left_toe_names)):
            self.left_toe_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], self.cfg.asset.left_toe_names[i])
        
        self.right_toe_indices = torch.zeros(len(self.cfg.asset.right_toe_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.right_toe_names)):
            self.right_toe_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], self.cfg.asset.right_toe_names[i])

        obj_base_name = [s for s in self.cfg.asset.obj_base_name]
        self.obj_base_indices = torch.zeros(len(obj_base_name), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(obj_base_name)):
            self.obj_base_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.obj_actor_handles[0], obj_base_name[i])
        
        self.obj_dof_indices = torch.zeros(len(self.cfg.asset.obj_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.obj_joints)):
            self.obj_dof_indices[i] = self.gym.find_actor_dof_handle(self.envs[0], self.obj_actor_handles[0], self.cfg.asset.obj_joints[i])

    def _load_object_asset(self): 
        asset_path = self.cfg.asset.obj_file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.angular_damping = 0.01
        asset_options.linear_damping = 0.01
        asset_options.max_angular_velocity = 100.0 #85.0#*6
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
        asset_options.collapse_fixed_joints = True
        # asset_options.vhacd_enabled = True
        # asset_options.vhacd_params.max_convex_hulls = 1
        # asset_options.vhacd_params.max_num_vertices_per_ch = 64
        # asset_options.vhacd_params.resolution = 300000
        # asset_options.vhacd_params.max_convex_hulls = 10
        # asset_options.disable_gravity = True
        # asset_options.fix_base_link = True

        object_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)

        return object_asset

    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
        """
      
        self.custom_origins = False
        self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
        # create a grid of robots
        num_cols = np.floor(np.sqrt(self.num_envs))
        num_rows = np.ceil(self.num_envs / num_cols)
        xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
        spacing = self.cfg.env.env_spacing
        self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
        self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
        self.env_origins[:, 2] = 0.

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.constraints_scales = class_to_dict(self.cfg.constraints.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
     
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws target body position and orientation
        """
        self.gym.clear_lines(self.viewer)
        self._refresh_tensor_state()
        terrain_sphere = gymutil.WireframeSphereGeometry(0.02, 5, 5, None, color=(1, 1, 0))
        marker_sphere = gymutil.WireframeSphereGeometry(0.03, 5, 5, None, color=(0, 1, 1))
        axes_geom = gymutil.AxesGeometry(scale=0.2)

        for i in range(self.num_envs):
            base_pos = self.base_pos[i].cpu().numpy()

            motion_body_pos = self.motion_dict["keyframe_pos"][i].clone()
            motion_body_pos = motion_body_pos.cpu().numpy()
            motion_body_quat = self.motion_dict["keyframe_quat"][i].cpu().numpy()

            for j in range(len(self.keyframe_indices)):
                x, y, z = motion_body_pos[j, 0], motion_body_pos[j, 1], motion_body_pos[j, 2]
                a, b, c, d = motion_body_quat[j, 0], motion_body_quat[j, 1], motion_body_quat[j, 2], motion_body_quat[j, 3]
                target_sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=gymapi.Quat(a, b, c, d))
                gymutil.draw_lines(marker_sphere, self.gym, self.viewer, self.envs[i], target_sphere_pose)
                gymutil.draw_lines(axes_geom, self.gym, self.viewer, self.envs[i], target_sphere_pose)

    def _refresh_tensor_state(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        
    #-----------------------------task rewards-----------------------------
    # def _reward_orientation(self):
    #     base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase1
    #     reward = tolerance(-self.projected_gravity[:, 2], [self.cfg.rewards.orientation_threshold, np.inf], 1., 0.05) #-1 
    #     # print(f"projected gravity: {self.projected_gravity[:2, 2]}")
    #     # print(f"obj root state: {self.obj_root_state[0, :3]}")
    #     # print(f"obj base state: {self.rigid_body_states[0, 27, :3]}")
    #     # print(f"obj_root_state0: {self.humanoid_root_state[1, :3]}")
    #     # print(f"obj_root_state1: {self.root_states[2, :3]}")
    #     return reward

    def _reward_head_height(self):
        self.headheight = self.rigid_body_states[:, self.head_indices, 2].squeeze(1).clone()
        # feet_height = self.rigid_body_states[:, self.feet_indices, 2].clone().mean(-1).unsqueeze(-1)
        # head_height -= feet_height
        # print(f"head height: {head_height[:2]}")
        # print(f"base height: {self.base_pos[:2, 2]}")
        reward = tolerance(self.headheight, (self.cfg.rewards.target_head_height-0.2, self.cfg.rewards.target_head_height+0.2), self.cfg.rewards.target_head_margin, 0.1)
        
        return reward
    
    def _reward_board_stand(self):
        # left_foot_height = self.rigid_body_states[:, self.left_foot_indices, 2].clone()
        # right_foot_height = self.rigid_body_states[:, self.right_foot_indices, 2].clone()
        # board_height = self.rigid_body_states[:, self.obj_base_indices, 2].clone()
        # left_foot_standing = self.contact_forces[:, self.left_foot_indices, 2].clone() < 20
        # print(f"diff: {right_foot_height[:3]- board_height[:3]}")
        # print('----------------------------------------------')
        # print(f"right foot height: {right_foot_height[:3]}")
        # print(f"board height: {board_height[:3]}")
        # print(f"left foot height: {left_foot_height[:3]}")
        # print(f"mean: {right_foot_height.mean() - board_height.mean()}")
        # reward = tolerance(left_foot_height, (self.cfg.rewards.target_left_foot_height, np.inf), self.cfg.rewards.target_left_foot_margin, 0.6)

        # left_foot_height = self.rigid_body_states[:, self.left_foot_indices, 2].clone()
        # reward_1 = tolerance(left_foot_height, (self.cfg.rewards.target_left_foot_height, np.inf), self.cfg.rewards.target_left_foot_margin, 0.6)
        reward = torch.ones(self.num_envs, dtype=torch.float64, device=self.device, requires_grad=False)

        right_foot_height = self.rigid_body_states[:, self.right_foot_indices, 2].clone()
        reward1_1 = tolerance(right_foot_height, (self.cfg.rewards.target_right_foot_height, 0.21), self.cfg.rewards.target_right_foot_margin, 0.6)

        contact_force_foot = self.contact_forces[:, self.right_foot_indices, 2].squeeze(-1).clone()
        contact_force_board = self.contact_forces[:, self.obj_base_indices, 2].squeeze(-1).clone()
        board_up = (-self.obj_projected_gravity[:, 2] > 0.95)
        standing = (contact_force_foot > self.cfg.rewards.smallest_board_contact_force )& (contact_force_board < -self.cfg.rewards.smallest_board_contact_force) & board_up # bool



        # contact_force_foot = self.contact_forces[:, self.right_foot_indices, 2].squeeze(-1).clone()
        # contact_force_board = self.contact_forces[:, self.obj_base_indices, 2].squeeze(-1).clone()
        # board_up = (-self.obj_projected_gravity[:, 2] > 0.95)
        # standing = (contact_force_foot > self.cfg.rewards.smallest_board_contact_force )& (contact_force_board < -self.cfg.rewards.smallest_board_contact_force) & board_up # bool
        


        ############################# task 1: push #############################
        # encourage the robot to put more weight on the board
        reward1_1 = tolerance(contact_force_foot, (150, np.inf), 50, 0.5)
        self.push_phase = 1
        if self.push_phase:
            reward1_1 = tolerance(contact_force_foot, (50, np.inf), 50, 0.3)
        
            vel_board = self.rigid_body_states[:, self.obj_base_indices, 7:10].squeeze(1).clone()
            vel_board_local = quat_rotate_inverse(self.base_quat, vel_board)

            vel_foot = self.rigid_body_states[:, self.right_foot_indices, 7:10].squeeze(1).clone()
            vel_foot_local = quat_rotate_inverse(self.base_quat, vel_foot)

            # reward for no slip
            vel_diff_x = vel_board_local[:, 0] - vel_foot_local[:, 0]
            reward1_2 = tolerance(vel_diff_x, (-0.01, 0.01), 0.05, 0.2)

            reward_task_1 = 0.5 * reward1_1 + 0.5 * reward1_2
        

        ############################# task 2: mount #############################

            left_ankle_height = self.rigid_body_states[:, self.left_ankle_indices, 2].squeeze(1).clone()
            left_toe_height = self.rigid_body_states[:, self.left_toe_indices, 2].squeeze(1).clone()
            left_foot_height = torch.min(left_ankle_height, left_toe_height)
            reward2_1 = tolerance(left_foot_height, (0.13, 0.15), 0.08, 0.3)

            reward2_2 = self._foot_contact_flag_filtered[:, 3].clone() # left foot contact with the board

            reward_task_2 = 0.8 * reward2_1 + 0.2 * reward2_2
            reward[self.task_idx[0]] = reward_task_1[self.task_idx[0]]
            reward[self.task_idx[1]] = reward_task_2[self.task_idx[1]]
            # print("-----------------------------")
            # print(f"Task 1_1 rewards: {reward1_1[self.task_idx[0]]}")
            # print(f"Task 1_2 rewards: {reward1_2[self.task_idx[0]]}")
            # print(f"Task 1 rewards: {reward_task_1[self.task_idx[0]]}")
            # print(f"Task 2_1 rewards: {reward2_1[self.task_idx[1]]}")
            # print(f"Task 2_2 rewards: {reward2_2[self.task_idx[1]]}")
            # print(f"Task 2 rewards: {reward_task_2[self.task_idx[1]]}")

        # reward_2 = tolerance(-contact_force_board, (self.cfg.rewards.smallest_board_contact_force, np.inf), 10, 0.2)
        # reward = 0.5 * reward_1.squeeze(-1) + 0.5 * reward_2 * standing

        # print('-------------------------------------')
        # print(f'contact_force_foot: {contact_force_foot[:2]}')
        # print(f'contact_force_board: {contact_force_board[:2]}')
        # print(f'board_up: {board_up[:2]}')
        # print(f'standing: {standing[:2]}')
        # print(f'reward_2: {reward_2[:2]}')
        # breakpoint()
        # print(f"contact force: {self.contact_forces[0, :, 2]}")
        # contact_force_foot = self.contact_forces[:, self.feet_indices, 2].clone()
        # contact_force_foot = torch.min(contact_force_foot, dim=1)[0]
        # contact_force_board = self.contact_forces[:, self.obj_base_indices, 2].squeeze(-1).clone()
        # board_up = (-self.obj_projected_gravity[:, 2] > 0.95)
        # standing = (contact_force_foot > 20 )& (contact_force_board < -self.cfg.rewards.smallest_board_contact_force) & board_up # bool
        # reward = tolerance(-contact_force_board, (20, np.inf), 10, 0.2)

        # print('-------------------')
        # print('root _state:', self.root_states[0, :3])
        # print('pelvis _state:', self.rigid_body_states[0, 0, :3])
        # print('base state:', self.rigid_body_states[0, self.base_indices[0], :3])

        # print(f"Task 1 rewards: {reward_task_1[self.task_idx[0]].mean().item()}")
        # print(f"Task 2 rewards: {reward_task_2[self.task_idx[1]].mean().item()}")
        # print('board stand reward:', reward.mean().item())
        return  reward * standing
    
    def _reward_orientation_alignment(self):
        reward = torch.ones(self.num_envs, dtype=torch.float64, device=self.device, requires_grad=False)
        humanoid_yaw = self.rpy[:, 2].clone()
        object_yaw = self.obj_rpy[:, 2].clone()
        yaw_diff_1 = humanoid_yaw - object_yaw
        right_foot_quat = self.rigid_body_states[:, self.right_foot_indices, 3:7].squeeze(1).clone()
        right_foot_rpy = get_euler_xyz_in_tensor(right_foot_quat[:])
        right_foot_yaw = right_foot_rpy[:, 2].clone()
        yaw_diff_2 = right_foot_yaw - object_yaw
        left_foot_quat = self.rigid_body_states[:, self.left_foot_indices, 3:7].squeeze(1).clone()
        left_foot_rpy = get_euler_xyz_in_tensor(left_foot_quat[:])
        left_foot_yaw = left_foot_rpy[:, 2].clone()
        yaw_diff_3 = left_foot_yaw - object_yaw
        reward_1 = tolerance(yaw_diff_1, (0, 0.3), 0.2, 0.5)
        reward_2 = tolerance(yaw_diff_2, (0, 0.3), 0.2, 0.5)
        # reward_3 = tolerance(object_yaw, (0, 0.2), 0.1, 0.5)
        reward1_3 = tolerance(yaw_diff_3, (0, 0.3), 0.2, 0.5)
        # reward1_3 = tolerance(object_yaw, (0, 0.2), 0.1, 0.5)
        reward_task_1 = 0.3 * reward_1 + 0.3 * reward_2 + 0.4 * reward1_3

        # humanoid_yaw = self.rpy[:, 2].clone()
        # object_yaw = self.obj_rpy[:, 2].clone()
        # yaw_diff_1 = humanoid_yaw - object_yaw 
        # left_foot_quat = self.rigid_body_states[:, self.left_foot_indices, 3:7].squeeze().clone()
        # left_foot_rpy = get_euler_xyz_in_tensor(left_foot_quat[:])
        # left_foot_yaw = left_foot_rpy[:, 2].clone()
        # yaw_diff_2 = left_foot_yaw - object_yaw
        # reward_1 = tolerance(yaw_diff_1, (0, 0.3), 0.2, 0.5)
        # reward_2 = tolerance(yaw_diff_2, (0, 0.3), 0.2, 0.5)
        
        reward_task_2 = torch.ones(self.num_envs, dtype=torch.float64, device=self.device, requires_grad=False)
        # print('-------------------------------------')
        # print(f'humanoid_yaw: {humanoid_yaw[:2]}')
        # print(f'left_foot_yaw: {left_foot_yaw[:2]}')
        # print(f'object_yaw: {object_yaw[:2]}')
        # print(f'yaw_diff_1: {yaw_diff_1[:2]}')
        # print(f'yaw_diff_2: {yaw_diff_2[:2]}')
        # print(f'reward: {reward[:2]}')
        reward[self.task_idx[0]] = reward_task_1[self.task_idx[0]]
        reward[self.task_idx[1]] = reward_task_2[self.task_idx[1]]
        return reward
    
    # def _reward_foot_position(self):

    #     left_foot_pos = self.rigid_body_states[:, self.left_foot_indices, :3].clone()
    #     board_pos = self.rigid_body_states[:, self.obj_base_indices, :3].clone()
    #     pos_diff = torch.norm(left_foot_pos - board_pos, dim=-1)
    #     reward = tolerance(pos_diff, (0, 0.1), 0.05, 0.2)
    #     return reward

    def _reward_board_glide(self):
        reward = torch.ones(self.num_envs, dtype=torch.float64, device=self.device)
        # TODO simplified phase change
        if self.average_episode_length > 250:
            self.push_phase = 1
        if self.push_phase:
            vel_board = self.rigid_body_states[:, self.obj_base_indices, 7:10].squeeze(1).clone()
            # print("vel_board:", vel_board[:4])
            # vel_board_local = quat_rotate_inverse(self.base_quat, vel_board)
            # reward = tolerance(vel_board_local[:, 0], (0.5, 1), 0.5, 0.3)

            # use the global velocity of the board
            # reward_1 = tolerance(vel_board[:, 0], (1, 2), 1, 0.3)
            reward_1 = tolerance(vel_board[:, 0], (self.min_glide_vel, self.max_glide_vel), self.min_glide_vel, 0.3)

            # two feet should not be too far apart while pushing
            # left_foot_pos = self.rigid_body_states[:, self.left_foot_indices, :2].clone()
            # right_foot_pos = self.rigid_body_states[:, self.right_foot_indices, :2].clone()
            # feet_distances = torch.norm(left_foot_pos - right_foot_pos, dim=-1).squeeze()
            # reward_2 = tolerance(feet_distances, [0.1, 0.7], 0.1, 0.3)

            reward[self.task_idx[0]] = reward_1[self.task_idx[0]]
            
        return reward
    
    def _reward_periodic_gait(self):

        reward = torch.ones(self.num_envs, dtype=torch.float64, device=self.device)

        ############################# task 1: push #############################
        left_foot_force_phase = smooth_phase_indicator(phase=self._phase, ratio=self.cfg.rewards.stance_ratio).to(torch.float64)
        left_foot_contact_force = self.contact_forces[:, self.left_foot_indices, :].squeeze(1).clone()
        # left_foot_contact_force = torch.sum(torch.square(left_foot_contact_force), dim=-1)
        left_foot_contact_force = torch.norm(left_foot_contact_force, dim=-1)
        # left_foot_swing_reward = left_foot_force_phase * torch.exp(-left_foot_contact_force / self.cfg.rewards.foot_force_sigma)
        left_foot_swing_reward = left_foot_force_phase * tolerance(left_foot_contact_force, (0, 20), 10, 0.3)
        # active_stance_command = torch.norm(self.commands[:, 0:2], dim=1) < self.cfg.commands.stance_command_vel_delta
        # not_active_stance_command = ~active_stance_command
        # _reward_periodic_foot_force = not_active_stance_command * left_foot_swing_reward 

        left_foot_vel_phase = 1 - left_foot_force_phase
        left_foot_vel = self.rigid_body_states[:, self.left_foot_indices, 7:10].squeeze(1).clone()
        # left_foot_vel = torch.sum(torch.square(left_foot_vel), dim=-1)
        left_foot_vel = torch.norm(left_foot_vel, dim=-1)

        # active_stance_command = torch.norm(self.commands[:, 0:3], dim=1) < self.cfg.commands.stance_command_vel_delta
        # not_active_stance_command = ~active_stance_command

        # left_foot_phase = left_foot_vel_phase.squeeze(-1) * not_active_stance_command + 0.5 * active_stance_command
        # left_foot_stance_reward = left_foot_vel_phase * torch.exp(-left_foot_vel / self.cfg.rewards.foot_vel_sigma)
        left_foot_stance_reward = left_foot_vel_phase * tolerance(left_foot_vel, (0, 0.2), 0.2, 0.3) #   (0, 0.1), 0.1, 0.3
        # _reward_periodic_foot_vel = left_foot_stance_reward
        reward_task_1 = left_foot_swing_reward + left_foot_stance_reward

        
        reward[self.task_idx[0]] = reward_task_1[self.task_idx[0]]

        return reward
    
    def _reward_foot_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        # contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        # contact_filt = torch.logical_or(contact, self.last_contacts) 
        # self.last_contacts = contact
        left_foot_on_floor = self._foot_contact_flag_filtered[:, 1].clone()
        first_contact = (self.left_foot_air_time > 0.) * left_foot_on_floor
        self.left_foot_air_time += self.dt
        # Record the air time of the first contact
        # self.last_feet_air_time[first_contact] = self.feet_air_time[first_contact]
        rew_airTime = torch.sum((self.left_foot_air_time - 0.5) * first_contact, dim=1) # reward only on first contact with the ground
        # rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
        self.left_foot_air_time *= ~left_foot_on_floor
        return rew_airTime

    #-----------------------------regularization rewards-----------------------------
    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_smoothness(self):
        # second order smoothness
        return torch.sum(torch.square(self.actions - self.last_actions - self.last_actions + self.last_last_actions), dim=1)

    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques[:, self.humanoid_dof_indices]), dim=1)

    def _reward_joint_power(self):
        #Penalize high power
        return torch.sum(torch.abs(self.dof_vel) * torch.abs(self.torques[:, self.humanoid_dof_indices]), dim=1) 

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_joint_tracking_error(self):
        return torch.sum(torch.square(self.joint_pos_target - self.dof_pos), dim=-1)

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques[:, self.humanoid_dof_indices]) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)


    #-----------------------------style rewards-----------------------------
    def _reward_waist_deviation(self):
        waist_dof = self.dof_pos[:, self.waist_joint_indices]
        # reward = torch.mean((torch.abs(waist_dof) > 0.3).float(), dim=-1)
        reward = torch.sum(torch.abs(waist_dof), dim=-1)
        return reward

    def _reward_hip_yaw_deviation(self):
        hip_yaw_dof = self.dof_pos[:, self.hip_joint_indices]
        reward = (torch.max(torch.abs(self.dof_pos[:, self.hip_joint_indices]), dim=-1)[0] > 1.4) | (torch.min(torch.abs(self.dof_pos[:, self.hip_joint_indices]), dim=-1)[0] > 0.9)
        return reward

    def _reward_hip_roll_deviation(self):
        hip_roll_dof = self.dof_pos[:, self.hip_roll_joint_indices]
        reward = (torch.max(torch.abs(self.dof_pos[:, self.hip_roll_joint_indices]), dim=-1)[0] >  1.4) | (torch.min(torch.abs(self.dof_pos[:, self.hip_roll_joint_indices]), dim=-1)[0] > 0.9)
        return reward

    def _reward_shoulder_roll_deviation(self):
        hip_roll_dof = self.dof_pos[:, self.shoulder_roll_joint_indices]
        reward = (self.dof_pos[:, self.shoulder_roll_joint_indices[0]] < -0.02) | (self.dof_pos[:, self.shoulder_roll_joint_indices[1]] > 0.02)
        return reward

    def _reward_left_foot_displacement(self):
        base_xy = self.humanoid_root_state[:, :2].clone()
        left_foot_xy = self.rigid_body_states[:, self.left_foot_indices, :2].squeeze(1)
        mse_error = torch.sum(torch.square(base_xy - left_foot_xy), dim=-1).clamp(0.3, np.inf)
        reward = torch.exp(mse_error * self.cfg.rewards.left_foot_displacement_sigma) *  (self.rigid_body_states[:, self.left_foot_indices, 2] < 0.3).squeeze(1)

        standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return reward * standup

    def _reward_right_foot_displacement(self):
        base_xy = self.humanoid_root_state[:, :2].clone()
        right_foot_xy = self.rigid_body_states[:, self.right_foot_indices, :2].squeeze(1)
        mse_error = torch.sum(torch.square(base_xy - right_foot_xy), dim=-1).clamp(0.3, np.inf)
        reward = torch.exp(mse_error * self.cfg.rewards.right_foot_displacement_sigma) * (self.rigid_body_states[:, self.right_foot_indices, 2] < 0.3).squeeze(1)

        standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return reward * standup

    def _reward_knee_deviation(self):
        hip_roll_dof = self.dof_pos[:, self.knee_joint_indices]
        reward = (torch.max(torch.abs(self.dof_pos[:, self.knee_joint_indices]), dim=-1)[0] > 2.85) | (torch.min(self.dof_pos[:, self.knee_joint_indices], dim=-1)[0] < -0.06)
        return reward

    def _reward_shank_orientation(self):
        left_knee_pos = self.rigid_body_states[:, self.left_knee_indices, :3].clone()
        right_knee_pos = self.rigid_body_states[:, self.right_knee_indices, :3].clone()
        left_foot_pos = self.rigid_body_states[:, self.left_foot_indices, :3].clone()
        right_foot_pos = self.rigid_body_states[:, self.right_foot_indices, :3].clone()

        left_feet_orientation = (left_knee_pos - left_foot_pos)[:, :, 2] / torch.norm(left_knee_pos - left_foot_pos, dim=-1)
        right_feet_orientation = (right_knee_pos - right_foot_pos)[:, :, 2] / torch.norm(right_knee_pos - right_foot_pos, dim=-1)

        feet_orientation = torch.mean(torch.concat([left_feet_orientation, right_feet_orientation], dim=-1), dim=-1)

        base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase1
        reward = tolerance(feet_orientation, [0.8, np.inf], 1, 0.1) * base_height#.unsqueeze(1) 

        if self.cfg.constraints.post_task:
            standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
            reward = reward * ~standup + torch.ones_like(reward) * standup
        return reward 

    def _reward_ground_parallel(self):
        left_ankle_pos = self.rigid_body_states[:, self.left_ankle_indices, 2].clone() * 10
        right_ankle_pos = self.rigid_body_states[:, self.right_ankle_indices, 2].clone() * 10
        var = left_ankle_pos.var(1) + right_ankle_pos.var(1)
        var = torch.mean(torch.concat([left_ankle_pos.var(1).view(-1, 1), right_ankle_pos.var(1).view(-1, 1)], dim=-1), dim=-1)
        reward = var < 0.05

        if self.cfg.constraints.post_task:
            standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
            reward = reward * ~standup + torch.ones_like(reward) * standup
        return reward

    def _reward_feet_distance(self):
        left_foot_pos = self.rigid_body_states[:, self.left_foot_indices, :3].clone()
        right_foot_pos = self.rigid_body_states[:, self.right_foot_indices, :3].clone()
        feet_distances = torch.norm(left_foot_pos - right_foot_pos, dim=-1)
        reward = tolerance(feet_distances, [0, 0.4], 0.38, 0.05)
        return (feet_distances > 0.9).squeeze(1)

    def _reward_style_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase1
        return torch.exp(torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1) * -2) * base_height
 
    #--------------------------post-task rewards-----------------------------
    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return torch.exp(torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1) * -2) * base_height
    
    def _reward_ang_vel_z(self):
        # Penalize z axis base angular velocity
        base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return torch.exp(torch.square(self.base_ang_vel[:, 2]) * -2) * base_height

    def _reward_lin_vel_xy(self):
        # Penalize z axis base linear velocity
        base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        # print('-----------------')
        # print(f'base_lin_vel: {self.base_lin_vel[0, :2]}')
        return torch.exp(torch.sum(torch.square(self.base_lin_vel[:, :2]), dim=1) * -5) * base_height

    def _reward_feet_height_var(self):
        left_foot_height = self.rigid_body_states[:, self.left_foot_indices, 2].clone() * 10
        right_foot_height = self.rigid_body_states[:, self.right_foot_indices, 2].clone() * 10
        feet_distance = torch.abs(left_foot_height - right_foot_height).squeeze(1).clamp(0.2, np.inf)
        standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return torch.exp(feet_distance * -2) * standup
    
    def _reward_target_upper_dof_pos(self):
        mse = torch.sum(torch.square(self.dof_pos[:, self.upper_body_joint_indices] - self.target_dof_pos[:, self.upper_body_joint_indices]), dim=-1)
        standup =self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        reward = torch.exp(mse * self.cfg.rewards.target_dof_pos_sigma) 
        reward = reward * standup
        return reward
    
    def _reward_target_lower_dof_pos(self):
        mse = torch.sum(torch.square(self.dof_pos[:, self.lower_body_joint_indices] - self.target_dof_pos[:, self.lower_body_joint_indices]), dim=-1)
        standup =self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        reward = torch.exp(mse * self.cfg.rewards.target_dof_pos_sigma) 
        reward = reward * standup
        return reward
    
    def _reward_target_orientation(self):
        # Penalize non flat base orientation
        standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return torch.exp(torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1) * -5) * standup

    def _reward_target_base_height(self):
        # Penalize base height away from target
        base_height = self.humanoid_root_state[:, 2]
        standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return torch.exp(torch.abs(base_height - self.cfg.rewards.base_height_target) * - 20) * standup
    
def smooth_phase_indicator(phase, offset=0, ratio=0.5, kappa=0.01):
    # offset: left leg is 0, right leg is 0.5, Noting that the offset should > 0
    # ratio = 0.5: stance time / whole period
    # kappa = 0.02: the larger the kappa, the smoother the curve
    smoothing_cdf_start = torch.distributions.normal.Normal(0,kappa).cdf

    a = smoothing_cdf_start(phase + offset)
    b = 1 - smoothing_cdf_start(phase - ratio + offset)
    c = smoothing_cdf_start(phase - 1 + offset)
    d = 1 - smoothing_cdf_start(phase - ratio - 1 + offset)
    return 1.0 - (a * b + c * d)