# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage
from rsl_rl.storage.replay_buffer import ReplayBuffer

class AMPPPO:
    actor_critic: ActorCritic
    def __init__(self,
                 actor_critic,
                 reward_group_weights,
                 discriminator,
                 amp_data,
                 amp_normalizer,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 bounds_loss_coef = 10.,
                 disc_coef=5.,
                 disc_logit_reg = 0.05,
                 disc_grad_penalty = 0.2,
                 disc_weight_decay = 0.0001,
                 disc_loss_type = "amp4hw",
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 amp_replay_buffer_size=100000,
                 min_std=None,
                 sym_loss = False,
                 obs_use_swing_stance = False,
                 include_history_steps = None,
                 obs_permutation = None,
                 act_permutation = None,
                 sym_coef = 1.0,
                 value_smoothness_coef=0.1,
                 smoothness_upper_bound=1.0,
                 smoothness_lower_bound=0.0,
                 ):

        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.min_std = min_std

        # Discriminator components
        self.discriminator = discriminator
        self.discriminator.to(self.device)
        self.amp_transition = RolloutStorage.Transition()
        self.amp_storage = ReplayBuffer(
            discriminator.input_dim, amp_replay_buffer_size, device)
        self.amp_data = amp_data
        self.amp_normalizer = amp_normalizer

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later

        # Optimizer for policy and discriminator.
        params = [
            {'params': self.actor_critic.parameters(), 'name': 'actor_critic'},
            {'params': self.discriminator.trunk.parameters(),
             'weight_decay': 10e-4, 'name': 'amp_trunk'},
            {'params': self.discriminator.amp_linear.parameters(),
             'weight_decay': 10e-2, 'name': 'amp_head'}]
        self.optimizer = optim.Adam(params, lr=learning_rate)
        self.transition = RolloutStorage.Transition()
        self.reward_group_weights = reward_group_weights

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.bounds_loss_coef = bounds_loss_coef  # 10.
        self.disc_coef = disc_coef
        self.disc_logit_reg = disc_logit_reg  # 0.05
        self.disc_grad_penalty = disc_grad_penalty  # 0.2 5
        self.disc_weight_decay = disc_weight_decay
        self.disc_loss_type = disc_loss_type
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss


        self.value_smoothness_coef = value_smoothness_coef
        self.smoothness_upper_bound = smoothness_upper_bound
        self.smoothness_lower_bound = smoothness_lower_bound

        # Symetry parameters
        self.sym_loss = sym_loss
        self.obs_use_swing_stance = obs_use_swing_stance
        self.sym_coef = sym_coef
        self.include_history_steps = include_history_steps
        if self.sym_loss:
            self.act_perm_mat = torch.zeros((len(act_permutation), len(act_permutation))).cuda()
            for i, perm in enumerate(act_permutation):
                self.act_perm_mat[int(abs(perm))][i] = torch.sign(torch.tensor(perm, device=self.device)) 
            obs_permutation_stack = []
            if self.include_history_steps is not None:
                history_steps = self.include_history_steps
            else:
                history_steps = 1  # only one frame
            for i in range(history_steps):
                for p in obs_permutation:
                    obs_permutation_stack.append(torch.sign(torch.tensor(p, device=self.device))*(abs(p)+i*len(obs_permutation)))  

            if self.obs_use_swing_stance:  # run
                self.obs_perm_mat = torch.zeros((len(obs_permutation_stack)+1, len(obs_permutation_stack))).cuda()
                for i in range(history_steps):
                    self.obs_perm_mat[len(obs_permutation_stack)][len(obs_permutation) * i + len(obs_permutation)-3] = 1   # swing
                    self.obs_perm_mat[len(obs_permutation_stack)][len(obs_permutation) * i + len(obs_permutation)-2] = 1   # stance
            else:   
                self.obs_perm_mat = torch.zeros((len(obs_permutation_stack), len(obs_permutation_stack))).cuda()
            for i, perm in enumerate(obs_permutation_stack):
                self.obs_perm_mat[int(abs(perm))][i] = torch.sign(torch.tensor(perm, device=self.device))

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, num_critics):
        self.storage = RolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, num_critics, self.reward_group_weights, self.device)

    def test_mode(self):
        self.actor_critic.test()
    
    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs, amp_obs):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values

        aug_obs, aug_critic_obs = obs.detach(), critic_obs.detach()
        # print("aug_obs:", aug_obs.shape)
        self.transition.actions = self.actor_critic.act(aug_obs).detach()
        self.transition.values = self.actor_critic.evaluate(aug_critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        self.amp_transition.observations = amp_obs
        return self.transition.actions
    
    def process_env_step(self, rewards, dones, infos, amp_obs):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        not_done_idxs = (dones == False).nonzero().squeeze()
        self.amp_storage.insert(
            self.amp_transition.observations, amp_obs)

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.amp_transition.clear()
        self.actor_critic.reset(dones)
    
    def compute_returns(self, last_critic_obs):
        aug_last_critic_obs = last_critic_obs.detach()
        last_values = self.actor_critic.evaluate(aug_last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_amp_loss = 0
        mean_grad_pen_loss = 0
        mean_policy_pred = 0
        mean_expert_pred = 0
        mean_sym_loss = 0
        mean_smooth_loss = 0

        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        amp_policy_generator = self.amp_storage.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env //
                self.num_mini_batches)
        amp_expert_generator = self.amp_data.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env //
                self.num_mini_batches)
        for sample, sample_amp_policy, sample_amp_expert in zip(generator, amp_policy_generator, amp_expert_generator):
                # import ipdb; ipdb.set_trace()
                obs_batch, critic_obs_batch,  next_obs_batch, cont_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
                    old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch = sample
                aug_obs_batch = obs_batch.detach()
                self.actor_critic.act(aug_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                aug_critic_obs_batch = critic_obs_batch.detach()
                value_batch = self.actor_critic.evaluate(aug_critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)

                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate


                # Surrogate loss
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                surrogate = -torch.squeeze(advantages_batch) * ratio
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                                1.0 + self.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                # bound loss
                soft_bound = 1.0
                mu_loss_high = torch.maximum(mu_batch - soft_bound,
                                            torch.tensor(0, device=self.device)) ** 2  # 输出张量中对应元素较大的值
                mu_loss_low = torch.minimum(mu_batch + soft_bound, torch.tensor(0, device=self.device)) ** 2
                b_loss = (mu_loss_low + mu_loss_high).sum(axis=-1)
        
                # Discriminator loss.
                policy_state, policy_next_state = sample_amp_policy
                expert_hist_state = sample_amp_expert

                policy_state_unnorm = torch.clone(policy_next_state)
                expert_state_unnorm = torch.clone(expert_hist_state)

                if self.amp_normalizer is not None:
                    with torch.no_grad():
                        policy_next_state = self.amp_normalizer.normalize_torch(policy_next_state, self.device)
                        expert_hist_state = self.amp_normalizer.normalize_torch(expert_hist_state, self.device)

                policy_d = self.discriminator(policy_next_state)
                expert_d = self.discriminator(expert_hist_state)

                if self.disc_loss_type == "amp4hw":
                    expert_loss = torch.nn.MSELoss()(
                        expert_d, torch.ones(expert_d.size(), device=self.device))
                    policy_loss = torch.nn.MSELoss()(
                        policy_d, -1 * torch.ones(policy_d.size(), device=self.device))
                elif self.disc_loss_type == "ase":
                    expert_loss = torch.nn.BCEWithLogitsLoss()(expert_d, torch.ones_like(expert_d))
                    policy_loss = torch.nn.BCEWithLogitsLoss()(policy_d, torch.zeros_like(policy_d))
                else:
                    raise ValueError("Invalid discriminator loss function.")
                amp_loss = 0.5 * (expert_loss + policy_loss)

                # logit reg
                logit_weights = self.discriminator.get_disc_logit_weights()
                disc_logit_loss = torch.sum(torch.square(logit_weights))
                amp_loss += self.disc_logit_reg * disc_logit_loss  # self._disc_logit_reg: 0.05

                # weight decay
                disc_weights = self.discriminator.get_disc_weights()
                disc_weights = torch.cat(disc_weights, dim=-1)
                disc_weight_decay = torch.sum(torch.square(disc_weights))
                amp_loss += self.disc_weight_decay * disc_weight_decay

                grad_pen_loss = self.discriminator.compute_grad_pen(
                    sample_amp_expert, lambda_=self.disc_grad_penalty)
                
                if self.obs_use_swing_stance:
                    num_rows, num_cols = obs_batch.shape
                    obs_batch_expand = torch.zeros(num_rows, num_cols + 1, device=self.device)
                    obs_batch_expand[:, :-1] = obs_batch.clone()
                    one_column = torch.ones(num_rows, 1)
                    obs_batch_expand[:, -1:] = one_column
                else:
                    obs_batch_expand = obs_batch.clone()
                
                #sym loss

                # sym loss
                sym_loss = torch.tensor(0.0).cuda()
                if self.sym_loss:
                    mirror_obs = torch.matmul(obs_batch_expand, self.obs_perm_mat)
                    mirror_act = self.actor_critic.actor(mirror_obs)
                    m_mirror_act = torch.matmul(mirror_act,self.act_perm_mat)
                    sym_loss = (mu_batch-m_mirror_act).pow(2).mean()

                # Compute total loss.
                loss = (
                    surrogate_loss +
                    self.bounds_loss_coef * b_loss.mean()+
                    self.value_loss_coef * value_loss -
                    self.entropy_coef * entropy_batch.mean() +
                    self.disc_coef * amp_loss + self.disc_coef * grad_pen_loss + self.sym_coef * sym_loss)

                # Smooth loss
                # epsilon = self.smoothness_lower_bound / (self.smoothness_upper_bound - self.smoothness_lower_bound)
                # policy_smooth_coef = self.smoothness_upper_bound * epsilon; value_smooth_coef = self.value_smoothness_coef * policy_smooth_coef

                # mix_weights = cont_batch * (torch.rand_like(cont_batch) - 0.5) * 2.0
                # mix_obs_batch = obs_batch + mix_weights * (next_obs_batch - obs_batch)

                # policy_smooth_loss = torch.square(torch.norm(mu_batch - self.actor_critic.act_inference(mix_obs_batch), dim=-1)).mean()
                # value_smooth_loss = torch.square(torch.norm(value_batch - self.actor_critic.evaluate(mix_obs_batch), dim=-1)).mean()
                # smooth_loss = policy_smooth_coef * policy_smooth_loss + value_smooth_coef * value_smooth_loss
                # with torch.inference_mode():
                #     action_smoothness = torch.norm(mu_batch - self.actor_critic.act_inference(next_obs_batch), dim=-1).mean()

                # loss += smooth_loss

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                if not self.actor_critic.fixed_std and self.min_std is not None:
                    self.actor_critic.std.data = self.actor_critic.std.data.clamp(min=self.min_std)

                if self.amp_normalizer is not None:
                    self.amp_normalizer.update(policy_state_unnorm)
                    self.amp_normalizer.update(expert_state_unnorm)

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_amp_loss += amp_loss.item()
                mean_grad_pen_loss += grad_pen_loss.item()
                mean_policy_pred += policy_d.mean().item()
                mean_expert_pred += expert_d.mean().item()
                mean_sym_loss += sym_loss.item()
                # mean_smooth_loss += smooth_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_amp_loss /= num_updates
        mean_grad_pen_loss /= num_updates
        mean_policy_pred /= num_updates
        mean_expert_pred /= num_updates
        mean_sym_loss /= num_updates
        # mean_smooth_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_amp_loss, mean_grad_pen_loss, mean_policy_pred, mean_expert_pred, mean_sym_loss, mean_smooth_loss
