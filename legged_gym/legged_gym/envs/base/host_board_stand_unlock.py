from legged_gym import LEGGED_GYM_ROOT_DIR, envs
import time
from warnings import WarningMessage
import numpy as np
import os
import copy
import random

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

        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        self.num_one_step_obs = self.cfg.env.num_one_step_observations #if not self.cfg.env.add_force else self.cfg.env.num_one_step_observations + 1
        self.actor_history_length = self.cfg.env.num_actor_history
        self.actor_proprioceptive_obs_length = self.num_one_step_obs * self.actor_history_length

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
        left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        # breakpoint()
        for _ in range(self.cfg.control.decimation):
            self.actions *= self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time 
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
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
            self.dof_pos[:] = self.dof_states[:, :, 0]
            self.dof_vel[:] = self.dof_states[:, :, 1]
            self.obj_dof_pos[:] = self.dof_states[:, -4:, 0]
            self.obj_dof_vel[:] = self.dof_states[:, -4:, 1]
        self.post_physics_step()
        # return clipped obs, clipped states (None), rewards, dones and infos
        # breakpoint()
        # print(self.dof_pos[0])
        # print(self.projected_gravity[0])
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras
        
    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations 
            calls self._draw_debug_vis() if needed
        """
        # self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.real_episode_length_buf += 1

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

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        # print("env_ids", env_ids)
        self.reset_idx(env_ids)
        self.compute_observations() # in some cases a simulation step might be required to refresh some obs (for example body positions)

        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.humanoid_root_state[:, 7:13]
        self.last_last_dof_pos[:] = self.last_dof_pos[:]
        self.last_dof_pos[:] = self.dof_pos[:]
        
        self.last_obj_dof_vel[:] = self.obj_dof_vel[:]
        # self.init_reset_buffer.roll(shifts=1, dims=1)
        # self.init_reset_buffer[:, -1, :13] = self.humanoid_root_state
        # self.init_reset_buffer[:, -1, 13: 13+len(self.cfg.asset.g1_joints)] = self.dof_pos[:]
        # self.init_reset_buffer[:, -1, 13+len(self.cfg.asset.g1_joints): 13+len(self.cfg.asset.g1_joints)*2] = self.dof_vel[:]
        # self.init_reset_buffer[:, -1, 13+len(self.cfg.asset.g1_joints)*2: 13+len(self.cfg.asset.g1_joints)*2+13] = self.obj_root_state[:]
        # self.init_reset_buffer[:, -1, 13+len(self.cfg.asset.g1_joints)*2+13: 13+len(self.cfg.asset.g1_joints)*2+13+len(self.cfg.asset.obj_joints)] = self.obj_dof_pos[:]
        # self.init_reset_buffer[:, -1, 13+len(self.cfg.asset.g1_joints)*2+13+len(self.cfg.asset.obj_joints):] = self.obj_dof_vel[:]
        

    def check_termination(self):
        """ Check if environments need to be reset
        """

        
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length 
        self.reset_buf |= self.time_out_buf

        self.dof_vel_out = (torch.abs(self.dof_vel.max(dim=1).values) > self.cfg.curriculum.dof_vel_limit) & (self.real_episode_length_buf > self.unactuated_time)
        self.reset_buf |= self.dof_vel_out

        self.base_vel_out = (torch.norm(self.base_lin_vel[:, :3], dim=-1) > self.cfg.curriculum.base_vel_limit) & (self.real_episode_length_buf > self.unactuated_time)
        self.reset_buf |= self.base_vel_out

        # check if robot is falling
        self.fallen = (self.base_pos[:, 2] < 0.3) & (self.real_episode_length_buf > self.unactuated_time)
        self.reset_buf |= self.fallen
        
        right_foot_pos = self.rigid_body_states[:, self.right_foot_indices, :2].clone()
        broad_pos = self.obj_base_pos[:, :2].clone()
        right_x_out_broad = torch.abs(right_foot_pos[:, 0, 0] - broad_pos[:, 0]) > 0.35
        right_y_out_broad = torch.abs(right_foot_pos[:, 0, 1] - broad_pos[:, 1]) > 0.125
        out_broad = right_x_out_broad | right_y_out_broad
        self.reset_buf |= out_broad & (self.real_episode_length_buf > self.unactuated_time)
        # contact_force_foot = self.contact_forces[:, self.right_foot_indices, 2].squeeze(-1).clone() + self.contact_forces[:, self.left_foot_indices, 2].squeeze(-1).clone()
        # contact_force_board = torch.abs(self.contact_forces[:, self.obj_base_indices, 2].squeeze(-1).clone())
        # fall_board = (contact_force_board <= 0.05 ) & (self.real_episode_length_buf > 50) 
        # self.reset_buf |= fall_board
        # print("fallen", self.fallen)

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
        self.extras['episode']['base_height'] = self.old_headheight[env_ids].mean()

        # reset robot states
        motion_id = random.randint(0, 99)
        # motion_id = 99
        init_idx = torch.randint(0, 2, (len(env_ids),))
        self._reset_dofs(env_ids, motion_id, init_idx)
        self._reset_root_states(env_ids, motion_id, init_idx)
        
        # self.update_force_curriculum(env_ids)
        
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
        self.max_headheight[env_ids] = 0
        self.feet_ori[env_ids] = 0
        # fill extras
        self.delay_buffer[:, env_ids, :] = 0.
        obj_vel = torch.norm(self.obj_root_state[env_ids, :2], dim=-1, p=2, keepdim=True)
        self.obj_vel[env_ids, :] = obj_vel
        
        
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
    
        # self._reset_motions(env_ids)
        self.extras['episode']["force"] = self.force.mean()
        self.extras['episode']['action_scale'] = self.action_rescale

        # reset randomized prop
        if self.cfg.domain_rand.randomize_kp:
            self.Kp_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.kp_range[0], self.cfg.domain_rand.kp_range[1], (len(env_ids), self.num_dofs), device=self.device)
        if self.cfg.domain_rand.randomize_kd:
            self.Kd_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.kd_range[0], self.cfg.domain_rand.kd_range[1], (len(env_ids), self.num_dofs), device=self.device)
        if self.cfg.domain_rand.randomize_actuation_offset:
            self.actuation_offset[env_ids] = torch_rand_float(self.cfg.domain_rand.actuation_offset_range[0], self.cfg.domain_rand.actuation_offset_range[1], (len(env_ids), self.num_dof), device=self.device) * self.torque_limits.unsqueeze(0)[:, self.humanoid_dof_indices]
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
            # self.rew_buf[:, task_group_index] = 1
            for i in range(len(self.reward_functions)):
                name = self.reward_names[i]
                rew = self.reward_functions[i]() * self.reward_scales[name]
                if len(rew.shape) == 2 and rew.shape[1] == 1:
                    rew = rew.squeeze(1)
                self.rew_buf[:, task_group_index] += rew # follow "Learning to Get Up"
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
            # print(task_group_index, self.rew_buf[:, task_group_index])
        if "termination" in self.constraints_scales:
            rew = self._reward_termination() * self.constraints_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

        for rg in self.reward_groups:
            idx = self.reward_groups.index(rg)
            self.episode_sums[rg] = self.rew_buf[:, idx]
        # print(self.rew_buf)
    def compute_observations(self):
        """ Computes observations
        """
        waist_dof = self.dof_pos[:, self.waist_joint_indices].clone()
        base_quat = self.base_quat.clone()
        
        joint_quat = euler_to_quaternion(waist_dof[:, 2], waist_dof[:, 1], waist_dof[:, 0])  # (num_envs, 4)
        body_quat = quaternion_multiply(base_quat, joint_quat)
        body_gravity = quat_rotate_inverse(body_quat, self.gravity_vec)
        
        g1_mass = self.body_mass.sum(dim=-1, keepdim=False).reshape(self.num_envs, 1).repeat(1, 3)

        
        g1_mass_list = self.body_mass.reshape(self.num_envs, -1, 1).repeat(1, 1, 3)
        
        gravity_pos = torch.sum((self.rigid_body_states[:, :self.num_bodies, :3] + self.body_origins) * g1_mass_list, dim=1, keepdim=False) / g1_mass
        
        # base_rot_mat = quaternion_to_matrix(base_quat)  # 需实现（见下文）
    
        # # 将关节欧拉角转换为旋转矩阵
        # joint_rot_mat = euler_to_matrix(waist_dof[:, 2], waist_dof[:, 1], waist_dof[:, 0])
        
        # # 组合旋转: R_body = R_base @ R_joint
        # body_rot_mat = torch.bmm(base_rot_mat, joint_rot_mat)
        
       
        # # 将旋转矩阵转回四元数（Isaac Gym 使用）
        # body_quat_mat = matrix_to_quaternion(body_rot_mat)  # 需实现（见下文）
        # body_gravity_mat = quat_rotate_inverse(body_quat_mat, self.gravity_vec)
        ################################### gravity of root only #####################  81 + 12 + 3

        current_obs = torch.cat(( 
                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                self.projected_gravity,
                                # body_gravity,
                                self.dof_pos[:, self.humanoid_dof_indices] * self.obs_scales.dof_pos,
                                self.dof_vel[:, self.humanoid_dof_indices] * self.obs_scales.dof_vel,
                                self.actions,
                                # self.action_rescale + (torch.rand_like(self.action_rescale) - 0.5) * 0.05,
                                ),dim=-1)
        
        ################################### gravity of root and body #####################  81 + 12 + 3 + 3
        # current_obs = torch.cat(( 
        #                         self.base_ang_vel  * self.obs_scales.ang_vel,
        #                         self.base_lin_vel  * self.obs_scales.lin_vel,
        #                         self.projected_gravity,
        #                         body_gravity,
                                
        #                         self.dof_pos * self.obs_scales.dof_pos,
        #                         self.dof_vel * self.obs_scales.dof_vel,
        #                         self.actions,
        #                         # self.action_rescale + (torch.rand_like(self.action_rescale) - 0.5) * 0.05,
        #                         ),dim=-1)
        
        ################################### quat of root and body ##################### 81 + 12 + 4 + 4
        # current_obs = torch.cat(( 
        #                         self.base_ang_vel  * self.obs_scales.ang_vel,
        #                         self.projected_gravity,
        #                         self.dof_pos * self.obs_scales.dof_pos,
        #                         self.dof_vel * self.obs_scales.dof_vel,
                                
        #                         self.actions,
        #                         self.base_lin_vel  * self.obs_scales.lin_vel,
        #                         body_quat,
        #                         self.obj_root_state,
        #                         ),dim=-1)
        # print(f'current_obs', current_obs[0])
        # breakpoint()
        if self.add_noise:
            current_obs += (2 * torch.rand_like(current_obs) - 1) * self.noise_scale_vec

        current_obs *= self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time
        self.obs_buf = torch.cat((self.obs_buf[:, self.num_one_step_obs:self.actor_proprioceptive_obs_length], current_obs), dim=-1)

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
            props[s].friction = 0.5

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
        if self.cfg.domain_rand.push_robots and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0) and self.episode_length_buf.to(torch.float32).mean()> 0.7 * self.max_episode_length:
            self._push_robots()
        # self._push_obj()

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
    
        # self.joint_pos_target = self.dof_pos[:, self.humanoid_dof_indices] + actions_scaled
        torques = torch.zeros(self.num_envs, self.num_dof + 4, dtype=torch.float, device=self.device, requires_grad=False)
        if self.cfg.domain_rand.delay:
            self.delay_buffer = torch.concat((self.delay_buffer[1:], actions_scaled.unsqueeze(0)), dim=0)
            self.joint_pos_target = self.dof_pos[:, self.humanoid_dof_indices] + self.delay_buffer[self.delay_idx, torch.arange(len(self.delay_idx)), :]
        else:
            self.joint_pos_target = self.dof_pos[:, self.humanoid_dof_indices] + actions_scaled

        control_type = self.cfg.control.control_type
        if control_type=="P":
            torques[:, self.humanoid_dof_indices] = self.p_gains * self.Kp_factors * (self.joint_pos_target - self.dof_pos[:, self.humanoid_dof_indices]) - self.d_gains *  self.Kd_factors * self.dof_vel[:, self.humanoid_dof_indices]
        elif control_type=="V":
            torques[:, self.humanoid_dof_indices] = self.p_gains*(actions_scaled - self.dof_vel[:, self.humanoid_dof_indices]) - self.d_gains*(self.dof_vel[:, self.humanoid_dof_indices] - self.last_dof_vel[:, self.humanoid_dof_indices])/self.sim_params.dt
        elif control_type=="T":
            torques[:, self.humanoid_dof_indices] = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        torques[:, self.humanoid_dof_indices] = self.motor_strength *  torques[:, self.humanoid_dof_indices] + self.actuation_offset
        torques[:, self.humanoid_dof_indices] = torch.clip(torques[:, self.humanoid_dof_indices] , -self.torque_limits[self.humanoid_dof_indices], self.torque_limits[self.humanoid_dof_indices])
        # print(torques.shape)

        return torques

    def _reset_dofs(self, env_ids, motion_id, init_idx):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        
        dof_upper = self.dof_pos_limits[:, 1].view(1, -1)[:, self.humanoid_dof_indices]
        dof_lower = self.dof_pos_limits[:, 0].view(1, -1)[:, self.humanoid_dof_indices]
        dof_pos_humanoid = self.dof_pos[:, self.humanoid_dof_indices]
        if self.cfg.domain_rand.randomize_initial_joint_pos:
            init_dos_pos = self.default_dof_pos[:, init_idx, :] * torch_rand_float(self.cfg.domain_rand.initial_joint_pos_scale[0], self.cfg.domain_rand.initial_joint_pos_scale[1], (len(env_ids), self.num_dof), device=self.device)
            init_dos_pos += torch_rand_float(self.cfg.domain_rand.initial_joint_pos_offset[0], self.cfg.domain_rand.initial_joint_pos_offset[1], (len(env_ids), self.num_dof), device=self.device)
            dof_pos_humanoid[env_ids] = torch.clip(init_dos_pos, dof_lower, dof_upper)
        else:
            dof_pos_humanoid[env_ids] = self.default_dof_pos[:,init_idx, :] * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device) + int(self.cfg.domain_rand.random_pose) * torch_rand_float(-1, 1, (len(env_ids), self.num_dof), device=self.device) 
        self.dof_pos[:, self.humanoid_dof_indices] = dof_pos_humanoid
        self.dof_vel[env_ids] = 0.
        self.obj_dof_pos[env_ids] = 0.
        self.obj_dof_vel[env_ids] = 0.
        # print(self.obj_dof_vel[env_ids])
        self.last_obj_dof_vel[env_ids] = 0.

        # env_ids_int32 = env_ids.to(dtype=torch.int32)
        env_ids_int32 = self._humanoid_actor_ids[env_ids]
        obj_env_ids_int32 = self._obj_actor_ids[env_ids]
        combined_ids = torch.sort(torch.cat((env_ids_int32, obj_env_ids_int32), dim=0))[0]
     
        # self.dof_pos[env_ids] = self.init_reset_buffer[env_ids, motion_id, 13: 13+len(self.cfg.asset.g1_joints)]
        # self.dof_vel[env_ids] = self.init_reset_buffer[env_ids, motion_id, 13+len(self.cfg.asset.g1_joints): 13+len(self.cfg.asset.g1_joints)*2]
        # self.obj_dof_pos[env_ids] = self.init_reset_buffer[env_ids, motion_id, 13+len(self.cfg.asset.g1_joints)*2+13: 13+len(self.cfg.asset.g1_joints)*2+13+len(self.cfg.asset.obj_joints)]
        # self.obj_dof_vel[env_ids] = self.init_reset_buffer[env_ids, motion_id, 13+len(self.cfg.asset.g1_joints)*2+13+len(self.cfg.asset.obj_joints):]
        
        self.dof_states[:, :, 0] = self.dof_pos
        self.dof_states[:, :, 1] = self.dof_vel
        self.dof_states[:, -4:, 0] = self.obj_dof_pos
        self.dof_states[:, -4:, 1] = self.obj_dof_vel
        # print(self.dof_state)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(combined_ids), len(combined_ids))

    def _reset_root_states(self, env_ids, motion_id, init_idx):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position
        if self.custom_origins:
            self.humanoid_root_state[env_ids, :] = self.base_init_state[init_idx]
            self.humanoid_root_state[env_ids, :3] += self.env_origins[env_ids]
            self.humanoid_root_state[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        else:
            self.humanoid_root_state[env_ids, :] = self.base_init_state[init_idx]
            self.humanoid_root_state[env_ids, :3] += self.env_origins[env_ids]
        
        self.obj_root_state[env_ids, :] = self.obj_init_state
        self.obj_root_state[env_ids, :3] += self.env_origins[env_ids]
        self.obj_root_state[env_ids, 7] = 0.

        # self.humanoid_root_state[env_ids, :] = self.init_reset_buffer[env_ids, motion_id, :13]
        # self.obj_root_state[env_ids, :] = self.init_reset_buffer[env_ids, motion_id, 13+len(self.cfg.asset.g1_joints)*2: 13+len(self.cfg.asset.g1_joints)*2+13]
        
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
        
    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.humanoid_root_state[:, 7:10] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 3), device=self.device) # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))
    
    def _push_obj(self, env_ids=None):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        # max_vel = self.cfg.domain_rand.max_push_vel_xy
        
        # trans_vel = (self.episode_length_buf % 80 == 0)
        # raise_vel = self.obj_vel[:, 0] < 3
        # envs_raise_vel =  trans_vel * raise_vel
        # descend_vel = (self.obj_vel[:, 0] == 3)
        # envs_descend_vel = trans_vel * descend_vel
        # self.obj_vel[envs_raise_vel, :] += 1
        # self.obj_vel[envs_descend_vel, :] -= 1
        
        if all(self.time_out_buf) and self.obj_vel_init[0, 0] <= 1.5:
            self.obj_vel_init[:, 0] += 0.1

        # c1 = self.obj_vel[:, 0] < 1.4
        # c2 = self.episode_length_buf == 10
        # raise_vel =  c1 & c2
        # # raise_vel = c1obj_vel
        # obj_vel = torch.norm(self.obj_root_state[:, 7:9], dim=-1, p=2, keepdim=True)
        
        # obj_vel_x = torch.abs(self.obj_root_state[:, 7:8] / obj_vel)
        # obj_vel_y = torch.abs(self.obj_root_state[:, 8:9] / obj_vel)
        # self.obj_vel[raise_vel, 0] += 0.02

        # # print(trans_envs)
        # # rand_vel = torch.randint(low=0, high=2, size=(self.num_envs, 1), device=self.device) * 2 - 1
        
        # self.obj_root_state[:, 7:8] = self.obj_vel * obj_vel_x
        # self.obj_root_state[:, 8:9] = self.obj_vel * obj_vel_y
        self.humanoid_root_state[self.episode_length_buf == 2, 7] = self.obj_vel_init[self.episode_length_buf == 2, 0]  # set humanoid root state to a fixed velocity at episode length 10
        self.obj_root_state[self.episode_length_buf == 2, 7] = self.obj_vel_init[self.episode_length_buf == 2, 0] * 2
        # print(self.obj_root_state[self.episode_length_buf == 2, 7], self.root_states[:, 7])
        # self.humanoid_root_state[:, 7:10] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 3), device=self.device) # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))
    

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
        # com_pos = self.gym.BodyFlags(self.sim)
        # print(com_pos)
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
        
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        # breakpoint()
        # self.num_obj_bodies = 5
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state).view(self.num_envs, -1, 13)
        # self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        # self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.dof_pos = self.dof_state.view(self.num_envs, -1, 2)[..., :, 0] # humanoid dof pos
        self.dof_vel = self.dof_state.view(self.num_envs, -1, 2)[..., :, 1] # humanoid dof vel
        
        self.obj_dof_pos = self.dof_state.view(self.num_envs, -1, 2)[..., -4:, 0] # object dof pos
        self.obj_dof_vel = self.dof_state.view(self.num_envs, -1, 2)[..., -4:, 1] # object dof vel
        
        self.dof_states = self.dof_state.view(self.num_envs, -1, 2)
        self.base_quat = self.humanoid_root_state[:, 3:7]
        self.rpy = get_euler_xyz_in_tensor(self.base_quat)
        self.base_pos = self.humanoid_root_state[:self.num_envs, 0:3]
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis
        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_quat = self.rigid_body_states[:, self.feet_indices, 3:7]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]
        
        self.obj_root_state = self.root_states.view(self.num_envs, num_actors, 13)[:, 1, :]
        self.obj_base_pos = self.root_states.view(self.num_envs, num_actors, 13)[:, 1, :3]
        self.obj_base_quat = self.root_states.view(self.num_envs, num_actors, 13)[:, 1, 3:7]
        
        
        self.obj_rpy = get_euler_xyz_in_tensor(self.obj_base_quat)
        
        self.target_rigid_body_state = self.rigid_body_states.clone()

        self.num_obj_dof = 4
        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_dofs + 4, dtype=torch.float, device=self.device, requires_grad=False)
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
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.humanoid_root_state[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.humanoid_root_state[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.obj_base_lin_vel = quat_rotate_inverse(self.obj_base_quat, self.obj_root_state[:, 7:10])
        self.obj_base_ang_vel = quat_rotate_inverse(self.obj_base_quat, self.obj_root_state[:, 10:13])
        self.obj_projected_gravity = quat_rotate_inverse(self.obj_base_quat, self.gravity_vec)
        self.old_headheight = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.max_headheight = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.feet_ori = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.force = self.cfg.curriculum.force * torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.action_rescale = self.cfg.control.action_scale * torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False).unsqueeze(1)
        self.delay_buffer = torch.zeros(self.cfg.domain_rand.max_delay_timesteps, self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        
        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.cfg.init_state.num_init_pose, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.target_dof_pos = torch.zeros(self.cfg.init_state.num_target_pose, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.cfg.init_state.num_init_pose):
            k = 0
            for j in range(self.num_dofs):
                name = self.dof_names[j]
                if name not in self.cfg.init_state.default_joint_angles[i]:
                    continue
                
                self.default_dof_pos[i][k] = self.cfg.init_state.default_joint_angles[i][name]
                self.target_dof_pos[i, j] = self.cfg.init_state.target_joint_angles[i][name]
                found = False
                for dof_name in self.cfg.control.stiffness.keys():
                    if dof_name in name:
                        self.p_gains[k] = self.cfg.control.stiffness[dof_name] 
                        self.d_gains[k] = self.cfg.control.damping[dof_name]
                        found = True
                if not found:
                    self.p_gains[k] = 0.
                    self.d_gains[k] = 0.
                    if self.cfg.control.control_type in ["P", "V"]:
                        print(f"PD gain of joint {name} were not defined, setting them to zero")
                k += 1
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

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
            self.actuation_offset = torch_rand_float(self.cfg.domain_rand.actuation_offset_range[0], self.cfg.domain_rand.actuation_offset_range[1], (self.num_envs, self.num_dof), device=self.device) * self.torque_limits.unsqueeze(0)[:, self.humanoid_dof_indices] # scale by torque limits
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
            
        self.obj_vel = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_obj_dof_vel = torch.zeros_like(self.obj_dof_vel)
        self.obj_vel_init = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.obj_vel_init[:, 0] = 0.5
        # self.obj_dof_vel_init = self.obj_dof_vel.clone()
        
        # self.obj_dof_vel_init[:, :] += 220.
        
        # init_reset_buffer = torch.zeros(self.num_envs, 13+len(self.cfg.asset.g1_joints)*2+13+len(self.cfg.asset.obj_joints)*2, dtype=torch.float, device=self.device, requires_grad=False)
        
        
        # dof_upper = self.dof_pos_limits[:, 1].view(1, -1)
        # dof_lower = self.dof_pos_limits[:, 0].view(1, -1)
        
        # if self.cfg.domain_rand.randomize_initial_joint_pos:
        #     init_dos_pos = self.default_dof_pos[:, torch.randint(0, self.cfg.init_state.num_init_pose, (self.num_envs,)), :] * torch_rand_float(self.cfg.domain_rand.initial_joint_pos_scale[0], self.cfg.domain_rand.initial_joint_pos_scale[1], (self.num_envs, self.num_dof - 4), device=self.device)
        #     init_dos_pos += torch_rand_float(self.cfg.domain_rand.initial_joint_pos_offset[0], self.cfg.domain_rand.initial_joint_pos_offset[1], (self.num_envs, self.num_dof - 4), device=self.device)
        #     init_reset_buffer[:, 13: 13+len(self.cfg.asset.g1_joints)] = torch.clip(init_dos_pos, dof_lower[:, self.humanoid_dof_indices], dof_upper[:, self.humanoid_dof_indices])
        # else:
        #     init_reset_buffer[:, 13: 13+len(self.cfg.asset.g1_joints)] = self.default_dof_pos[:, torch.randint(0, self.cfg.init_state.num_init_pose, (self.num_envs,)), :] * torch_rand_float(0.5, 1.5, (self.num_envs, self.num_dof), device=self.device) + int(self.cfg.domain_rand.random_pose) * torch_rand_float(-1, 1, (self.num_envs, self.num_dof - 4), device=self.device) 


        # init_reset_buffer[:, :13] = self.base_init_state

        # init_reset_buffer[:, :3] += self.env_origins
        # if self.custom_origins:
        #     init_reset_buffer[:, :2] += torch_rand_float(-1., 1., (self.num_envs, 2), device=self.device) # xy position within 1m of the center
            
        
        # init_reset_buffer[:, 13+len(self.cfg.asset.g1_joints)*2: 13+len(self.cfg.asset.g1_joints)*2+13] = self.obj_init_state
        # init_reset_buffer[:, 13+len(self.cfg.asset.g1_joints)*2: 13+len(self.cfg.asset.g1_joints)*2+3] += self.env_origins
        
        # self.init_reset_buffer = init_reset_buffer.reshape(self.num_envs, 1, -1).repeat(1, 100, 1)
        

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
        if self.cfg.init_state.num_init_pose > 1:
            base_init_state_list = []
            for i in range(self.cfg.init_state.num_init_pose):
                init_state = self.cfg.init_state.init_state_list[i]
                base_init_state_list.append(init_state['pos'] + init_state['rot'] + init_state['lin_vel'] + init_state['ang_vel'])
        else:    
            base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[0, :3])

        # set object init state
        obj_init_state_list = self.cfg.init_state.obj_pos + self.cfg.init_state.obj_rot + self.cfg.init_state.obj_lin_vel + self.cfg.init_state.obj_ang_vel
        self.obj_init_state = to_torch(obj_init_state_list, device=self.device, requires_grad=False)
        obj_start_pose = gymapi.Transform()
        obj_start_pose.p = gymapi.Vec3(*self.obj_init_state[:3])

        self.default_rigid_body_mass = torch.zeros(self.num_bodies, dtype=torch.float, device=self.device, requires_grad=False)
        self.torso_link_index = body_names.index("torso_link")

        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.obj_actor_handles = []
        self.envs = []
        body_mass = []
        body_origins = []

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

            obj_pos = self.env_origins[i].clone() + self.obj_init_state[:3]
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
            
            # shape_props = self.gym.get_actor_rigid_shape_properties(env_handle, obj_actor_handle)
            # # 修改所有形状的摩擦属性
            # for prop in shape_props:
            #     prop.friction = 4.0
            #     prop.rolling_friction = 0.1
            # self.gym.set_actor_rigid_shape_properties(env_handle, obj_actor_handle, shape_props)

            if i == 0:
                # self.default_com = copy.deepcopy(body_props[0].com)
                self.default_com_torso = copy.deepcopy(body_props[self.torso_link_index].com)
                for j in range(len(body_props)):
                    self.default_rigid_body_mass[j] = body_props[j].mass
            body_mass.append([prop.mass for prop in body_props])
            
            body_origins.append([[prop.com.x, prop.com.y, prop.com.z] for prop in body_props])
            
            body_props = self._process_rigid_body_props(body_props, i)


            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)
            self.obj_actor_handles.append(obj_actor_handle)

        self.body_mass = torch.from_numpy(np.array(body_mass)).to(dtype=torch.float16).to(device=self.device)
        self.body_origins = torch.from_numpy(np.array(body_origins)).to(dtype=torch.float16).to(device=self.device)
        
        g1_bodies_name = [s for s in body_names if s in self.cfg.asset.g1_bodies_name and 'auxiliary' not in s]
        self.g1_bodies_indices = torch.zeros(len(self.cfg.asset.g1_bodies_name), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.g1_bodies_name)):
            self.g1_bodies_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], g1_bodies_name[i])
            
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


        left_foot_point_names = [s for s in body_names if  s in self.cfg.asset.left_foot_point_names and 'keyframe' not in s and 'auxiliary' not in s]
        right_foot_point_names = [s for s in body_names if s in self.cfg.asset.right_foot_point_names and 'keyframe' not in s and 'auxiliary' not in s]
        self.right_foot_point_indices = torch.zeros(len(right_foot_point_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(right_foot_point_names)):
            self.right_foot_point_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], right_foot_point_names[i])
            
        self.left_foot_point_indices = torch.zeros(len(left_foot_point_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(left_foot_point_names)):
            self.left_foot_point_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], left_foot_point_names[i])
        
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

        # self.left_wrist_joint_indices = torch.zeros(len(self.cfg.asset.left_wrist_joints), dtype=torch.long, device=self.device, requires_grad=False)
        # for i in range(len(self.cfg.asset.left_wrist_joints)):
        #     self.left_wrist_joint_indices[i] = self.dof_names.index(self.cfg.asset.left_wrist_joints[i])

        # self.right_wrist_joint_indices = torch.zeros(len(self.cfg.asset.right_wrist_joints), dtype=torch.long, device=self.device, requires_grad=False)
        # for i in range(len(self.cfg.asset.right_wrist_joints)):
        #     self.right_wrist_joint_indices[i] = self.dof_names.index(self.cfg.asset.right_wrist_joints[i])

        self.humanoid_dof_indices = torch.zeros(len(self.cfg.asset.g1_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.g1_joints)):
            self.humanoid_dof_indices[i] = self.dof_names.index(self.cfg.asset.g1_joints[i])

        # import ipdb; ipdb.set_trace()
        self.upper_body_joint_indices = torch.cat([self.right_arm_joint_indices, self.left_arm_joint_indices])
        self.lower_body_joint_indices = torch.cat([self.all_hip_joint_indices, self.knee_joint_indices, self.ankle_joint_indices, self.waist_joint_indices])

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

        self.obj_dof_indices = torch.zeros(len(self.cfg.asset.obj_joints), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(self.cfg.asset.obj_joints)):
            self.obj_dof_indices[i] = self.gym.find_actor_dof_handle(self.envs[0], self.obj_actor_handles[0], self.cfg.asset.obj_joints[i])

        obj_base_indices = []
        for target_name in self.cfg.asset.obj_base_name:
            for source_name in obj_names:
                if target_name in source_name and 'keyframe' not in source_name:
                    obj_base_indices.append(source_name)
        self.right_ankle_indices = torch.zeros(len(obj_base_indices), dtype=torch.long, device=self.device)
        self.obj_base_indices = torch.zeros(len(obj_base_indices), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(obj_base_indices)):
            self.obj_base_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.obj_actor_handles[0], name)
        
        # self.obj_dof_indices = torch.zeros(len(self.cfg.asset.obj_joints), dtype=torch.long, device=self.device, requires_grad=False)
        # for i in range(len(self.cfg.asset.obj_joints)):
        #     self.obj_dof_indices[i] = self.gym.find_actor_dof_handle(self.envs[0], self.obj_actor_handles[0], self.cfg.asset.obj_joints[i])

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
        asset_options.fix_base_link = False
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
        # print("self.max_episode_length", self.max_episode_length)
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
        
           
#---------------------------------------------------------------------------------------------task rewards------------------------------------------------------------------------------------------------
    def _reward_orientation(self):
        if not self.is_gaussian:
            mse_error = torch.sum(torch.square(self.projected_gravity - torch.tensor([0, 0 ,1], device=self.device)), dim=-1)
            reward = torch.exp(mse_error/self.cfg.rewards.orientation_sigma) * (self.humanoid_root_state[:, 2] > 0.4)
        else:
            reward = tolerance(-self.projected_gravity[:, 2], [self.cfg.rewards.orientation_threshold, np.inf], 0.05, 0.1)
            # print(-self.projected_gravity[:, 2])
            # print(self.episode_length_buf)
            # head_height = self.rigid_body_states[:, self.head_indices, 2].clone()
            # unfall_down = (head_height) > 1.25
            
            # waist_dof = self.dof_pos[:, self.waist_joint_indices].clone()
            # base_quat = self.base_quat.clone()
            
            # joint_quat = euler_to_quaternion(waist_dof[:, 2], waist_dof[:, 1], waist_dof[:, 0])  # (num_envs, 4)
            # body_quat = quaternion_multiply(base_quat, joint_quat)
            # body_gravity = quat_rotate_inverse(body_quat, self.gravity_vec)

            # reward1 = tolerance(torch.abs(body_gravity[:, 2]), (0.92, 1.0), 0.2, 0.001)
            # punishment1 = (torch.exp(torch.norm(0.90 + body_gravity[:, 2:3], p=1, dim=-1, keepdim=False) )- 1) * -1
            # p1 = body_gravity[:, 2] > - 0.90

            # abs_body_rpy = torch.abs(get_euler_xyz_in_tensor(body_quat))
            # reward2 = tolerance(abs_body_rpy[:, 0], [0, 0.03], 0.01, 0.001)

            # return reward1 * reward2 * unfall_down.reshape(-1) + punishment1 * p1
            return reward


    def _reward_head_height(self):
        if not self.is_gaussian:
            head_height = self.rigid_body_states[:, self.head_indices, 2].clone()
            return head_height.squeeze(1).clamp(0, 1)
        
        else:
            head_height = self.rigid_body_states[:, self.head_indices, 2].clone()
            reward1 = tolerance(head_height, (self.cfg.rewards.target_head_height, np.inf), self.cfg.rewards.target_head_margin, 0.001)
            reward2 = (torch.exp(torch.abs(head_height - 1.30) * 5) - 1) * -1
            delta_max_headheight = head_height - self.max_headheight
            delta_headheight = head_height - self.old_headheight
            self.max_headheight = torch.max(torch.cat((head_height, self.old_headheight), dim=1), dim=1)[0].unsqueeze(-1)
            self.old_headheight = head_height
            unfall_down = (head_height) > 1.30
            fall_down = (head_height) <= 1.30
            # print(self.humanoid_root_state[:, 2])

            return reward1 * unfall_down + reward2 * fall_down
        
    def _reward_diff_feet(self):
        
        left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        left_post = self.rigid_body_states[:, self.left_foot_indices, :3].clone()[:, 0, :3]
        right_post = self.rigid_body_states[:, self.right_foot_indices, :3].clone()[:, 0, :3]
        # print(self.left_foot_point_indices)
        diff_feet = right_post - left_post
        # print(diff_feet)
        diff_feet[:, 0] -= 0.2428
        # diff_feet[:, 1] += 0.0143
        # print(diff_feet)
        # print(right_post[:, 2])
        # print(diff_feet)
        # breakpoint()
        # left_post[:, 2] -= 0.1650
        # print(torch.norm(diff_feet, p=1, dim=-1, keepdim=False))
        reward = torch.exp(torch.norm(diff_feet[:, 2:3], p=1, dim=-1, keepdim=False) * -20)
        # print(diff_feet)
        return reward
    
    def _reward_termination(self):
        
        remain_time_ratio = 1 - self.episode_length_buf / self.max_episode_length 
        reward_time_out = torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        reward_time_in = torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False) * -1 * remain_time_ratio
        holded_time_out = self.time_out_buf.clone()
        unholded_time_out = self.reset_buf * torch.logical_not(holded_time_out)
        # print(reward_time_out * holded_time_out + reward_time_in * unholded_time_out)
        return reward_time_out * holded_time_out + reward_time_in * unholded_time_out
    
    
    def _reward_feet_pos(self):

        # print(reward)
        right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        reward = tolerance(left_point_post[:, 0], [0.135, 0.16], 0.01, 0.001) *tolerance(left_point_post[:, 1], [0.135, 0.16], 0.01, 0.001)
        # reward = tolerance(left_point_post[:, 0], [0.135, 0.16], 0.01, 0.001) *tolerance(left_point_post[:, 1], [0.145, 0.16], 0.01, 0.001)\
        #     * tolerance(right_point_post[:, 0], [0.135, 0.16], 0.01, 0.001) * tolerance(right_point_post[:, 1], [0.145, 0.16], 0.01, 0.001)
        # print(reward)
        return reward
    
    def _reward_left_foot_pos(self):
        left_foot_state = self.rigid_body_states[:, self.left_foot_indices].squeeze(1).clone()
        right_foot_state = self.rigid_body_states[:, self.right_foot_indices].squeeze(1).clone()
        left_foot_pos = left_foot_state[:, :3]
        right_foot_pos = right_foot_state[:, :3]
        right_foot_quat = right_foot_state[:, 3:7]

        left_foot_pos_local = quat_rotate_inverse(right_foot_quat, left_foot_pos - right_foot_pos)
        pos_diff = torch.abs(left_foot_pos_local[:, 1])
        reward = tolerance(pos_diff, (0, 0.02), 0.02, 0.3)
        return reward
    
    def _reward_board_touch(self):
        right_foot_force = torch.abs(self.contact_forces[:, self.right_foot_indices, 2].squeeze(-1).clone())
        left_foot_force = torch.abs(self.contact_forces[:, self.left_foot_indices, 2].squeeze(-1).clone())
        
        reward1 = tolerance(right_foot_force, (200, np.inf), 50, 0.01) * tolerance(left_foot_force, (200, np.inf), 50, 0.01)
        reward2 = torch.exp(0.1*(150 - right_foot_force) / 150) * torch.exp(0.1*(150 - left_foot_force) / 150) * -1
        reward3 = torch.exp(0.1*(right_foot_force - 600) / 600) * torch.exp(0.1*(left_foot_force - 600) / 600) * -1
        untouch1 = right_foot_force < 150
        untouch2 = left_foot_force < 150
        touch_too1 = right_foot_force >= 650
        touch_too2 = left_foot_force >= 650

        left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        # print(right_point_post)
        
        left_touch_point1 = left_point_post[:, 0] >= 0.17
        left_touch_point2 = left_point_post[:, 1] >= 0.17
        left_touch_point =  left_touch_point1 + left_touch_point2
        
        right_touch_post1 = right_point_post[:, 0] >= 0.17
        right_touch_post2 = right_point_post[:, 1] >= 0.17
        right_touch_post =  right_touch_post1 + right_touch_post2
        
        untouch11 = right_touch_post + untouch1
        untouch22 = left_touch_point + untouch2
        
        untouch = untouch11 + untouch22
        touch_too = touch_too1 + touch_too2
        touch_well = torch.logical_not(untouch + touch_too)
        reward_two = reward1 * touch_well + reward2 * untouch + reward3 * touch_too
        
        # touch_well = torch.logical_not(untouch)
        # print(right_foot_force, left_foot_force)
        # return reward1 * touch_well + reward2 * untouch + reward3 * touch_too
        c1 = self.episode_length_buf <= 100
        c2 = self.episode_length_buf > 100
        head_height = self.rigid_body_states[:, self.head_indices, 2].clone()
        unfall_down = (head_height) > 1.20
        c22 = c2 * unfall_down.reshape(-1)
        
        left_foot_style = tolerance(left_foot_force, (0, 30), 20, 0.01)
        right_foot_style = tolerance(right_point_post[:, 0], (0.145, 0.16), 0.05, 0.01) * tolerance(right_point_post[:, 1], (0.145, 0.16), 0.05, 0.01)
        
        reward_one_1 = left_foot_style + right_foot_style
        # print(reward_two * c1 + c22 * reward_one_1)
        
        return reward_two * c1 + c22 * reward_one_1
    
    def _reward_orientation_alignment(self):
        ######################### 8 #################################
        # humanoid_yaw = self.rpy[:, 2].clone()
        
        # waist_dof = self.dof_pos[:, self.waist_joint_indices].clone()
        # base_quat = self.base_quat.clone()
        # joint_quat = euler_to_quaternion(waist_dof[:, 2], waist_dof[:, 1], waist_dof[:, 0])  # (num_envs, 4)
        # body_quat = quaternion_multiply(base_quat, joint_quat)
        # body_rpy = get_euler_xyz_in_tensor(body_quat)
        
        # object_yaw = self.obj_rpy[:, 2].clone()
        
        # yaw_diff_1 = torch.abs(humanoid_yaw - object_yaw)
        # reward1 = tolerance(yaw_diff_1, (0, 0.05), 0.05, 0.01)
        
        # yaw_diff_2 = torch.abs(body_rpy[:, 2] - object_yaw)
        # reward2 = tolerance(yaw_diff_2, (0, 0.15), 0.05, 0.01)
        
        ######################### 9 #################################
        humanoid_yaw = self.rpy[:, 2].clone()
        
        waist_dof = self.dof_pos[:, self.waist_joint_indices].clone()
        base_quat = self.base_quat.clone()
        joint_quat = euler_to_quaternion(waist_dof[:, 2], waist_dof[:, 1], waist_dof[:, 0])  # (num_envs, 4)
        body_quat = quaternion_multiply(base_quat, joint_quat)
        body_rpy = get_euler_xyz_in_tensor(body_quat)
        
        object_yaw = self.obj_rpy[:, 2].clone()
        
        yaw_diff_1 = torch.abs(humanoid_yaw - object_yaw)
        reward1 = tolerance(yaw_diff_1, (0, 0.3), 0.1, 0.01)
        
        yaw_diff_2 = torch.abs(body_rpy[:, 2] - object_yaw)
        reward2 = tolerance(yaw_diff_2, (0, 0.05), 0.05, 0.01)
        # tolerance(yaw_diff_2, (0, 0.02), 0.03, 0.001)
        
        out_yaw1_1 = yaw_diff_1 >= 0.4
        # out_yaw1_2 = yaw_diff_1 <= 1.17
        out_yaw1 = out_yaw1_1
        in_yaw1 = torch.logical_not(out_yaw1)
        
        out_yaw2_1 = yaw_diff_2 >= 0.1
        # out_yaw2_2 = yaw_diff_2 <= 1.47
        out_yaw2 = out_yaw2_1
        in_yaw2 = torch.logical_not(out_yaw2)
        
        punishment_yaw_1 = (torch.exp(yaw_diff_1 - 0.4) - 1) * -1
        punishment_yaw_2 = (torch.exp(yaw_diff_2 - 0.1) - 1) * -1
        # print((0.5 * (reward1 * in_yaw_1) + (reward2 * in_yaw_2) * 0.5  + punishment_yaw_1 * out_yaw_1 + punishment_yaw_2 * out_yaw_2)[0])
        # print(0.5 * (reward1 * in_yaw1) + (reward2 * in_yaw2) * 0.5  + punishment_yaw_1 * out_yaw1 + punishment_yaw_2 * out_yaw2)
        
        return 0.5 * (reward1 * in_yaw1) + (reward2 * in_yaw2) * 0.5  + punishment_yaw_1 * out_yaw1 + punishment_yaw_2 * out_yaw2

    def _reward_gravity(self):
        # print(self.body_mass.shape)
        g1_mass = self.body_mass[:, self.g1_bodies_indices].sum(dim=-1, keepdim=False).reshape(self.num_envs, 1).repeat(1, 3)
        
        g1_mass_list = self.body_mass[:, self.g1_bodies_indices].reshape(self.num_envs, -1, 1).repeat(1, 1, 3)
        
        g1_body_com = self.rigid_body_states[:, self.g1_bodies_indices, :3] + self.body_origins[:, self.g1_bodies_indices]
        
        gravity_pos = torch.sum((g1_body_com) * g1_mass_list, dim=1, keepdim=False) / g1_mass
        # print(gravity_pos, self.humanoid_root_state[:, :3])
        
        def generate_local_vertices(x, y):
            # 局部坐标系的四个顶点（绕z轴对称）
            return torch.tensor([
                [-x/2, -y/2, 0],   # 下
                [x/2, y/2, 0],  # 上
            ]).reshape(1, 2, 3).repeat(self.num_envs, 1, 1).to(device=self.device)
        
        def generate_local_vertices_xy(x, y):
            # 局部坐标系的四个顶点（绕z轴对称）
            return torch.tensor([
                [-x/2, -y/2, 0],   # 左下
                [x/2, -y/2, 0],  # 左上
                [x/2, y/2, 0],   # 右下
                [-x/2, y/2, 0],  # 右上
            ]).reshape(1, 4, 3).repeat(self.num_envs, 1, 1).to(device=self.device)
        
        def transform_to_world(local_vertices, positions, quat):
            # 四元数转旋转矩阵
            rot_mat = quaternion_to_matrix(quat)
            # 转换到世界坐标（忽略z轴）
            rotated_vertices = torch.einsum("bij,bkj->bki", rot_mat, local_vertices)
            world_vertices = rotated_vertices[:, :, :2] + positions.repeat(1, rotated_vertices.shape[1], 1)

            return world_vertices[:, :, :2]

        def compute_quad_centroid(quads):
            """
            计算四边形的几何中心（顶点坐标的平均值）
            
            Args:
                quads: 四边形顶点坐标，形状为 (4, 2) 或 (B, 4, 2)
            
            Returns:
                centroids: 几何中心坐标，形状为 (2,) 或 (B, 2)
            """
            if quads.dim() == 2:
                quads = quads.unsqueeze(0)  # 添加批次维度 (1, 4, 2)
            
            # 计算顶点坐标的平均值
            centroids = torch.mean(quads, dim=1)
            
            return centroids
        
        def batch_clockwise_sort(points):
            """
            对多个批次的四个点进行顺时针排序，使其构成凸四边形
            
            参数:
                points: 形状为 [batch_size, 4, 2] 的 torch.Tensor，表示多个批次的四个点坐标
            
            返回:
                sorted_points: 顺时针排序后的点，形状为 [batch_size, 4, 2]
            """
            # 计算每个批次中四个点的中心点
            center = points.mean(dim=1, keepdim=True)  # [batch_size, 1, 2]
            
            # 计算每个点相对于中心的向量
            vectors = points - center  # [batch_size, 4, 2]
            
            # 计算角度（使用 atan2，注意 y 在前 x 在后）
            # vectors[..., 1] 是 y 分量，vectors[..., 0] 是 x 分量
            angles = torch.atan2(vectors[..., 1], vectors[..., 0])  # [batch_size, 4]
            
            # 按角度降序排序（顺时针方向）
            # 对每个批次内的点独立排序
            _, sorted_indices = torch.sort(angles, dim=-1, descending=True)  # [batch_size, 4]
            
            # 使用 gather 函数按排序索引重新排列点
            # 扩展维度以匹配 points 的维度
            sorted_indices_exp = sorted_indices.unsqueeze(-1).expand(-1, -1, 2)  # [batch_size, 4, 2]
            
            # 按排序索引收集点
            sorted_points = torch.gather(points, 1, sorted_indices_exp)
            
            return sorted_points
        
        right_foot_force = torch.abs(self.contact_forces[:, self.right_foot_indices, 2].squeeze(-1).clone())
        left_foot_force = torch.abs(self.contact_forces[:, self.left_foot_indices, 2].squeeze(-1).clone())
        left_foot_pos = self.rigid_body_states[:, self.left_foot_indices, :2] + self.body_origins[:, self.left_foot_indices, :2]
        right_foot_pos = self.rigid_body_states[:, self.right_foot_indices, :2] + self.body_origins[:, self.right_foot_indices, :2]
        foot_point_x = generate_local_vertices(0.17, 0.06)
        
        left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        foot1_vertices = transform_to_world(foot_point_x, left_foot_pos, self.rigid_body_states[:, self.left_foot_indices, 3:7])
        foot2_vertices = transform_to_world(foot_point_x, right_foot_pos, self.rigid_body_states[:, self.right_foot_indices, 3:7])
        
        # left_touch_point1 = left_point_post[:, 0] <= 0.155
        # left_touch_point2 = left_point_post[:, 1] <= 0.155
        # left_touch_point =  left_touch_point1 + left_touch_point2
        
        # right_touch_post1 = right_point_post[:, 0] <= 0.155
        # right_touch_post2 = right_point_post[:, 1] <= 0.155
        # right_touch_post =  right_touch_post1 + right_touch_post2
        
        # print(right_touch_post, left_touch_point)
        left_touch_force = left_foot_force >= 50
        right_touch_force = right_foot_force >= 50
        # print(torch.abs(self.contact_forces[0, self.left_foot_indices, :].squeeze(-1).clone()))
        # left_touch = left_touch_point * left_touch_force
        # right_touch = right_touch_post * right_touch_force
        left_touch = left_touch_force
        right_touch = right_touch_force
        
        left_untouch = torch.logical_not(left_touch)

        right_untouch = torch.logical_not(right_touch)
        
        
        
        # print(right_foot_force, left_foot_force)
        
        foot_point_xy = generate_local_vertices_xy(0.17, 0.06)
        foot1_vertices_xy = transform_to_world(foot_point_xy, left_foot_pos, self.rigid_body_states[:, self.left_foot_indices, 3:7])
        foot2_vertices_xy = transform_to_world(foot_point_xy, right_foot_pos, self.rigid_body_states[:, self.right_foot_indices, 3:7])
        
        foot_vertices = torch.cat((foot1_vertices, foot2_vertices), dim=1)
        foot_vertices[left_touch * right_untouch] = foot1_vertices_xy[left_touch * right_untouch]
        foot_vertices[left_untouch * right_touch] = foot2_vertices_xy[left_untouch * right_touch] 
        
        
        
        # foot_point_xy = generate_local_vertices_xy(0.17, 0.06)
        # foot2_vertices_xy = transform_to_world(foot_point_xy, right_foot_pos, self.rigid_body_states[:, self.right_foot_indices, 3:7])
        # foot_vertices = foot2_vertices_xy
        
        all_points = foot_vertices
        all_points = batch_clockwise_sort(foot_vertices)
        in_quad = point_in_quad_winding(gravity_pos[:, :2], all_points)
        out_quad = torch.logical_not(in_quad)
        centroids = compute_quad_centroid(all_points)
        reward1 = torch.exp(torch.norm(gravity_pos[:, :2] - centroids[:, :], dim=-1, p=1, keepdim=False)*-20)
        reward2 = torch.zeros_like(reward1)
        reward2 = -1
        reward1[left_untouch * right_untouch] = -1
        
        # zmp_pos= calculate_zmp(self.rigid_body_states[:, :self.num_bodies, :3], )
        
        # print(right_foot_force)
        
        
        # touch_well = right_touch_post * right_touch_force
        # torch_bad = torch.logical_not(touch_well)
        
        # c1 = in_quad * touch_well
        # c2 = torch.logical_not(c1)
        # print(reward1 * in_quad  + reward2 * out_quad)
        reward = reward1 * in_quad  + reward2 * out_quad
        # print(in_quad, gravity_pos[:, :2], right_foot_pos[:, 0, :])
        # reward = reward1 * c1  + reward2 * c2
        # print(self.dof_pos[0, self.humanoid_dof_indices])
        
        def _draw_zmp(draw=False):
            if not draw: return
            cols1 = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
            cols2 = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
            
            self.gym.clear_lines(self.viewer)

                
            g_pos = gravity_pos[:, :3]
            starts = g_pos
            ends = g_pos.clone()
            ends[:, 2] = 0
            verts = torch.cat([starts, ends], dim=-1).cpu().numpy()
            for i, env_ptr in enumerate(self.envs):
                curr_verts = verts[i]
                curr_verts = curr_verts.reshape([1, 6])
                self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, cols1)
                
            g_pos = gravity_pos[:, :3]
            starts = g_pos
            ends = g_pos.clone()
            ends[:, 1] += 1
            verts = torch.cat([starts, ends], dim=-1).cpu().numpy()
            for i, env_ptr in enumerate(self.envs):
                curr_verts = verts[i]
                curr_verts = curr_verts.reshape([1, 6])
                self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, cols1)
                
            g_pos = gravity_pos[:, :3]
            starts = g_pos
            ends = g_pos.clone()
            ends[:, 0] += 1
            verts = torch.cat([starts, ends], dim=-1).cpu().numpy()
            for i, env_ptr in enumerate(self.envs):
                curr_verts = verts[i]
                curr_verts = curr_verts.reshape([1, 6])
                self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, cols1)
            
            ap = torch.zeros_like(gravity_pos[:, :3].reshape(-1, 1, 3). repeat(1, 4, 1))
            ap[:, :, 2] = 0.5
            ap[:, :, :2] = all_points
            for j in range(4):
                starts = ap[:, j, :]
                ends = ap[:, (j+1)%4, :]
                verts = torch.cat([starts, ends], dim=-1).cpu().numpy()
                for i, env_ptr in enumerate(self.envs):
                    curr_verts = verts[i]
                    curr_verts = curr_verts.reshape([1, 6])
                    self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, cols2)
            
        _draw_zmp(False)
        # print(reward)
        return reward

#-------------------------------------------------------------------------------------regularization rewards------------------------------------------------------------------------------------------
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
        return torch.sum(torch.abs(self.dof_vel[:, self.humanoid_dof_indices]) * torch.abs(self.torques[:, self.humanoid_dof_indices]), dim=1) 

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel[:, self.humanoid_dof_indices]), dim=1)

    def _reward_joint_tracking_error(self):
        return torch.sum(torch.square(self.joint_pos_target - self.dof_pos[:, self.humanoid_dof_indices]), dim=-1)

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos[:, self.humanoid_dof_indices] - self.dof_pos_limits[self.humanoid_dof_indices, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos[:, self.humanoid_dof_indices] - self.dof_pos_limits[self.humanoid_dof_indices, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        return torch.sum((torch.abs(self.dof_vel[:, self.humanoid_dof_indices]) - self.dof_vel_limits[self.humanoid_dof_indices]*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques[:, self.humanoid_dof_indices]) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)


#-----------------------------------------------------------------------------------------style rewards------------------------------------------------------------------------------------
    def _reward_waist_deviation(self):
        waist_dof = self.dof_pos[:, self.waist_joint_indices]
        # reward = torch.mean((torch.abs(waist_dof) > 0.3).float(), dim=-1)
        reward = torch.sum(torch.abs(waist_dof), dim=-1)
        return reward
    
    def _reward_wrist_deviation(self):
        left_wrist_dof = self.dof_pos[:, self.left_wrist_joint_indices]
        right_wrist_dof = self.dof_pos[:, self.right_wrist_joint_indices]
        reward = torch.sum(torch.abs(left_wrist_dof), dim=-1) + torch.sum(torch.abs(right_wrist_dof), dim=-1)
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
 
#-------------------------------------------------------------------------------------------------post-task rewards----------------------------------------------------------------------------------------
    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        
        # head_height = self.rigid_body_states[:, self.head_indices, 2].clone().reshape(-1)
        # base_height  = head_height > self.cfg.rewards.target_head_height_phase2
        # left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        # right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        
        # left_touch_point1 = left_point_post[:, 0] > 0.135
        # left_touch_point2 = left_point_post[:, 1] > 0.135
        # left_touch_point =  left_touch_point1 + left_touch_point2
        
        # right_touch_post1 = right_point_post[:, 0] > 0.135
        # right_touch_post2 = right_point_post[:, 1] > 0.135
        # right_touch_post =  right_touch_post1 + right_touch_post2
        # base_height = left_touch_point * right_touch_post
        # print(self.humanoid_root_state[:, 2])
        # print(torch.exp(torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1) * -2))
        return torch.exp(torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1) * -2) * base_height
    
    def _reward_ang_vel_z(self):
        # Penalize z axis base angular velocity
        base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return torch.exp(torch.square(self.base_ang_vel[:, 2]) * -2) * base_height

    def _reward_lin_vel_xy(self):
        # Penalize z axis base linear velocity
        # head_height = self.rigid_body_states[:, self.head_indices, 2].clone().reshape(-1)
        # base_height  = head_height > self.cfg.rewards.target_head_height_phase2
        
        base_height = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        # print('-----------------')
        # print(f'base_lin_vel: {self.base_lin_vel[0, :2]}')
        # left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        # right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        
        # left_touch_point1 = left_point_post[:, 0] > 0.135
        # left_touch_point2 = left_point_post[:, 1] > 0.135
        # left_touch_point =  left_touch_point1 + left_touch_point2
        
        # right_touch_post1 = right_point_post[:, 0] > 0.135
        # right_touch_post2 = right_point_post[:, 1] > 0.135
        # right_touch_post =  right_touch_post1 + right_touch_post2
        # base_height = left_touch_point * right_touch_post
        return torch.exp(torch.sum(torch.square(self.base_lin_vel[:, :2]), dim=1) * -5) * base_height

    def _reward_feet_height_var(self):
        left_foot_height = self.rigid_body_states[:, self.left_foot_indices, 2].clone() * 10
        right_foot_height = self.rigid_body_states[:, self.right_foot_indices, 2].clone() * 10
        feet_distance = torch.abs(left_foot_height - right_foot_height).squeeze(1).clamp(0.2, np.inf)
        standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        return torch.exp(feet_distance * -2) * standup
    
    def _reward_target_upper_dof_pos(self):
        mse = torch.sum(torch.square(self.dof_pos[:, self.upper_body_joint_indices] - self.target_dof_pos[0:1, self.upper_body_joint_indices].repeat(self.num_envs, 1)), dim=-1)
        standup = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        # print(self.humanoid_root_state[:, 2])
        # breakpoint()
        # head_height = self.rigid_body_states[:, self.head_indices, 2].clone().reshape(-1)
        # standup  = head_height > self.cfg.rewards.target_head_height_phase2
        # left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        # right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        
        # left_touch_point1 = left_point_post[:, 0] > 0.135
        # left_touch_point2 = left_point_post[:, 1] > 0.135
        # left_touch_point =  left_touch_point1 + left_touch_point2
        
        # right_touch_post1 = right_point_post[:, 0] > 0.135
        # right_touch_post2 = right_point_post[:, 1] > 0.135
        # right_touch_post =  right_touch_post1 + right_touch_post2
        # standup = left_touch_point * right_touch_post
        reward = torch.exp(mse * self.cfg.rewards.target_dof_pos_sigma) 
        # print(reward)
        return reward * standup
    
    def _reward_target_lower_dof_pos(self):
        mse = torch.sum(torch.square(self.dof_pos[:, self.lower_body_joint_indices] - self.target_dof_pos[0:1, self.lower_body_joint_indices].repeat(self.num_envs, 1)), dim=-1)
        standup =self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        
        # left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        # right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        
        # left_touch_point1 = left_point_post[:, 0] > 0.135
        # left_touch_point2 = left_point_post[:, 1] > 0.135
        # left_touch_point =  left_touch_point1 + left_touch_point2
        
        # right_touch_post1 = right_point_post[:, 0] > 0.135
        # right_touch_post2 = right_point_post[:, 1] > 0.135
        # right_touch_post =  right_touch_post1 + right_touch_post2
        # standup = left_touch_point * right_touch_post
        # head_height = self.rigid_body_states[:, self.head_indices, 2].clone().reshape(-1)
        # standup  = head_height > self.cfg.rewards.target_head_height_phase2
        
        reward = torch.exp(mse * self.cfg.rewards.target_dof_pos_sigma) 
        # print(reward)
        return reward * standup
    
    def _reward_target_orientation(self):
        # Penalize non flat base orientation
        standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3
        base_quat = self.base_quat.clone()
        
        waist_dof = self.dof_pos[:, self.waist_joint_indices].clone()
        joint_quat = euler_to_quaternion(waist_dof[:, 2], waist_dof[:, 1], waist_dof[:, 0])  # (num_envs, 4)
        body_quat = quaternion_multiply(base_quat, joint_quat)
        body_gravity = quat_rotate_inverse(body_quat, self.gravity_vec)
        # print(torch.exp(torch.sum(torch.square(body_gravity[:, :2]), dim=1) * -5) * standup)
        return torch.exp(torch.sum(torch.square(body_gravity[:, :2]), dim=1) * -5) * standup

    def _reward_target_base_height(self):
        # Penalize base height away from target
        # base_height = self.humanoid_root_state[:, 2]
        # left_point_post = self.rigid_body_states[:, self.left_foot_point_indices, 2].clone()
        # right_point_post = self.rigid_body_states[:, self.right_foot_point_indices, 2].clone()
        
        # left_touch_point1 = left_point_post[:, 0] > 0.135
        # left_touch_point2 = left_point_post[:, 1] > 0.135
        # left_touch_point =  left_touch_point1 + left_touch_point2
        
        # right_touch_post1 = right_point_post[:, 0] > 0.135
        # right_touch_post2 = right_point_post[:, 1] > 0.135
        # right_touch_post =  right_touch_post1 + right_touch_post2
        
        # head_height = self.rigid_body_states[:, self.head_indices, 2].clone().reshape(-1)
        # standup  = head_height > self.cfg.rewards.target_head_height_phase2
        base_height = self.humanoid_root_state[:, 2]
        # print(base_height)
        standup  = self.humanoid_root_state[:, 2] > self.cfg.rewards.target_base_height_phase3

        # standup = left_touch_point * right_touch_post
        # print(torch.exp(torch.abs(base_height - self.cfg.rewards.target_head_height_phase3) * - 20) )
        # return torch.exp(torch.abs(base_height - self.cfg.rewards.target_head_height_phase3) * - 20) * standup
        # print(base_height)
        # breakpoint()
        # print(tolerance(base_height, [self.cfg.rewards.target_head_height_phase3, np.inf], 0.1, 0.01) * standup)
        return tolerance(base_height, [self.cfg.rewards.target_head_height_phase3, np.inf], 0.1, 0.01) * standup
    
def euler_to_quaternion(pitch, roll, yaw):
    """
    将欧拉角 (pitch, roll, yaw) 转换为四元数 (x, y, z, w)
    输入:
        pitch: (N,) 俯仰角（绕Y轴旋转）
        roll:  (N,) 翻滚角（绕X轴旋转）
        yaw:   (N,) 偏航角（绕Z轴旋转）
    返回:
        quat: (N, 4) [x, y, z, w]
    """
    # 计算半角
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    
    # 计算四元数分量 (注意顺序变化)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    
    # 返回 [x, y, z, w]（Isaac Gym 格式）
    return torch.stack([x, y, z, w], dim=-1)

def quaternion_multiply(q1, q2):
    """
    批量四元数乘法 (Hamilton 乘积)
    q1: (N, 4) [x, y, z, w]
    q2: (N, 4) [x, y, z, w]
    返回: (N, 4) [x, y, z, w]
    """
    x1, y1, z1, w1 = q1.unbind(dim=-1)
    x2, y2, z2, w2 = q2.unbind(dim=-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack([x, y, z, w], dim=-1)

def quaternion_to_matrix(quat):
    """
    四元数 [x, y, z, w] 转旋转矩阵 (批量处理)
    输入: (N, 4)
    返回: (N, 3, 3)
    """
    x, y, z, w = quat.unbind(dim=-1)
    tx = 2.0 * x
    ty = 2.0 * y
    tz = 2.0 * z
    twx = tx * w
    twy = ty * w
    twz = tz * w
    txx = tx * x
    txy = ty * x
    txz = tz * x
    tyy = ty * y
    tyz = tz * y
    tzz = tz * z
    
    rot_mat = torch.stack([
        1 - (tyy + tzz), txy - twz, txz + twy,
        txy + twz, 1 - (txx + tzz), tyz - twx,
        txz - twy, tyz + twx, 1 - (txx + tyy)
    ], dim=-1).view(-1, 3, 3)
    
    return rot_mat

def euler_to_matrix(pitch, roll, yaw):
    """
    将欧拉角 (pitch, roll, yaw) 转换为旋转矩阵 (批量处理)
    输入:
        pitch: (N,) 俯仰角（绕Y轴）
        roll:  (N,) 翻滚角（绕X轴）
        yaw:   (N,) 偏航角（绕Z轴）
    返回:
        rot_mat: (N, 3, 3)
    """
    # 预计算三角函数
    cp = torch.cos(pitch)
    sp = torch.sin(pitch)
    cr = torch.cos(roll)
    sr = torch.sin(roll)
    cy = torch.cos(yaw)
    sy = torch.sin(yaw)

    # 计算旋转矩阵元素
    rot_mat = torch.zeros((len(pitch), 3, 3), device=pitch.device)
    rot_mat[:, 0, 0] = cy * cp
    rot_mat[:, 0, 1] = cy * sp * sr - sy * cr
    rot_mat[:, 0, 2] = cy * sp * cr + sy * sr
    rot_mat[:, 1, 0] = sy * cp
    rot_mat[:, 1, 1] = sy * sp * sr + cy * cr
    rot_mat[:, 1, 2] = sy * sp * cr - cy * sr
    rot_mat[:, 2, 0] = -sp
    rot_mat[:, 2, 1] = cp * sr
    rot_mat[:, 2, 2] = cp * cr

    return rot_mat
def matrix_to_quaternion(rot_mat):
    """
    旋转矩阵转四元数 [x, y, z, w] (批量处理)
    输入: (N, 3, 3)
    返回: (N, 4)
    """
    trace = rot_mat[:, 0, 0] + rot_mat[:, 1, 1] + rot_mat[:, 2, 2]
    qw = torch.sqrt(1 + trace) / 2
    qx = (rot_mat[:, 2, 1] - rot_mat[:, 1, 2]) / (4 * qw)
    qy = (rot_mat[:, 0, 2] - rot_mat[:, 2, 0]) / (4 * qw)
    qz = (rot_mat[:, 1, 0] - rot_mat[:, 0, 1]) / (4 * qw)
    return torch.stack([qx, qy, qz, qw], dim=-1)


def point_in_quad_winding(point: torch.Tensor, quad: torch.Tensor) -> torch.Tensor:
    """
    使用缠绕数法判断每个点是否在其对应的四边形内部（批量处理）
    
    参数:
        point: 点坐标，形状为 (B, 2)
        quad: 四边形顶点，形状为 (B, 4, 2)，顶点必须按顺序排列
    
    返回:
        布尔张量，形状为 (B,)，表示每个点是否在其对应的四边形内部
    """
    # 确保浮点类型
    point = point.float()
    quad = quad.float()
    
    # 检查点是否在顶点上 [B, 4]
    on_vertex = (point.unsqueeze(1) == quad).all(dim=2)  # [B, 4]
    on_vertex = on_vertex.any(dim=1)  # [B]
    
    # 获取边的起点和终点 [B, 4, 2]
    edges_start = quad  # [B, 4, 2]
    edges_end = torch.roll(quad, shifts=-1, dims=1)  # 循环连接最后一个顶点到第一个顶点
    
    # 计算边向量 [B, 4, 2]
    edge_vec = edges_end - edges_start
    
    # 计算点到边起点的向量 [B, 4, 2]
    point_vec = point.unsqueeze(1) - edges_start  # [B, 1, 2] - [B, 4, 2] → [B, 4, 2]
    
    # 计算叉积 [B, 4]
    cross = edge_vec[..., 0] * point_vec[..., 1] - edge_vec[..., 1] * point_vec[..., 0]
    
    # 获取点的 y 坐标 [B]
    y_point = point[..., 1]
    
    # 判断边是否与水平射线相交 [B, 4]
    y_start = edges_start[..., 1]  # [B, 4]
    y_end = edges_end[..., 1]  # [B, 4]
    is_up_cross = (y_start <= y_point.unsqueeze(1)) & (y_end > y_point.unsqueeze(1))  # [B, 4]
    is_down_cross = (y_start > y_point.unsqueeze(1)) & (y_end <= y_point.unsqueeze(1))  # [B, 4]
    
    # 计算缠绕数增量 [B, 4]
    up_increment = is_up_cross & (cross > 0)  # 左侧 + 向上穿越 → 缠绕数+1
    down_increment = is_down_cross & (cross < 0)  # 右侧 + 向下穿越 → 缠绕数-1
    
    # 总缠绕数 [B]
    winding = up_increment.sum(dim=1) - down_increment.sum(dim=1)  # 沿边维度求和
    
    # 判断点是否在内部（缠绕数非零或在顶点上）
    is_inside = (winding != 0) | on_vertex  # [B]
    
    return is_inside

def calculate_zmp(positions, accelerations, masses, g=9.81):
    """
    计算多刚体系统的零力矩点(ZMP)
    
    参数:
        positions: 各连杆质心位置 (batch_size, n_links, 3) [m]
        accelerations: 各连杆加速度 (batch_size, n_links, 3) [m/s²]
        masses: 各连杆质量 (batch_size, n_links) [kg]
        g: 重力加速度 [m/s²], 默认为9.81
        
    返回:
        zmp: ZMP坐标 (batch_size, 2) [x, y]
    """
    # 确保输入为浮点数
    positions = positions.float()
    accelerations = accelerations.float()
    masses = masses.float()
    
    # 提取z分量和加速度
    z = positions[..., 2]  # (batch_size, n_links)
    z_ddot = accelerations[..., 2]  # (batch_size, n_links)
    x_ddot = accelerations[..., 0]  # (batch_size, n_links)
    y_ddot = accelerations[..., 1]  # (batch_size, n_links)
    
    # 计算关键项
    z_term = z_ddot + g  # (batch_size, n_links)
    denominator = torch.sum(masses * z_term, dim=-1)  # (batch_size)
    
    # 避免除以零（添加小量）
    epsilon = 1e-6
    denominator = torch.where(torch.abs(denominator) < epsilon, 
                             torch.sign(denominator) * epsilon, 
                             denominator)
    
    # 计算分子项
    # x方向: m_i * [x_i*(z_ddot_i + g) - z_i*x_ddot_i]
    num_x = masses * (positions[..., 0] * z_term - z * x_ddot)
    
    # y方向: m_i * [y_i*(z_ddot_i + g) - z_i*y_ddot_i]
    num_y = masses * (positions[..., 1] * z_term - z * y_ddot)
    
    # 求和
    sum_num_x = torch.sum(num_x, dim=-1)  # (batch_size)
    sum_num_y = torch.sum(num_y, dim=-1)  # (batch_size)
    
    # 计算ZMP
    p_x = sum_num_x / denominator
    p_y = sum_num_y / denominator
    
    return torch.stack([p_x, p_y], dim=-1)  # (batch_size, 2)

