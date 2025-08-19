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
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal, kl_divergence


from rsl_rl.modules import ActorCriticVAE
from rsl_rl.storage import RolloutStorage, RolloutStorageVAE
from rsl_rl.storage.replay_buffer import ReplayBuffer

class AMPVAEPPO(nn.Module):  #
    actor_critic: ActorCriticVAE
    def __init__(self,
                 actor_critic,
                 reward_group_weights,
                 discriminator,
                 amp_data,
                 amp_normalizer,
                 num_critics=1,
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
                 vae_loss_coef=1.0,
                 recons_obs_weight=[1.0],
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 amp_replay_buffer_size=100000,
                 min_std=None,
                 train_discriminator = True,
                 **kwargs,
                 ):
        super(AMPVAEPPO, self).__init__()
        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.min_std = min_std
        self.train_discriminator = train_discriminator
        self.num_critics = num_critics

        # Discriminator components
        self.discriminator = discriminator
        self.discriminator.to(self.device)
        self.amp_transition = RolloutStorageVAE.Transition()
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
        self.transition = RolloutStorageVAE.Transition()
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
        self.vae_loss_coef = vae_loss_coef
        self.recons_obs_weight = torch.tensor(recons_obs_weight, device=self.device)


    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, reconstruction_obs_shape, action_shape, num_critics=1):
        self.storage = RolloutStorageVAE(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, reconstruction_obs_shape, action_shape, num_critics, self.reward_group_weights, device=self.device)

    def test_mode(self):
        self.actor_critic.test()
    
    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs, amp_obs, body_vel):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values

        aug_obs, aug_critic_obs, body_vel = obs.detach(), critic_obs.detach(), body_vel.detach()
        # print("aug_obs:", aug_obs.shape)
        self.transition.actions = self.actor_critic.act(aug_obs).detach()
        self.transition.values = self.actor_critic.evaluate(aug_critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        self.transition.body_vel = body_vel
        # self.transition.reconstruction_observations = aug_rec_obs
        self.amp_transition.observations = amp_obs
        # TO: mirror hidden states
        return self.transition.actions

    def process_env_step(self, reconstruction_obs, rewards, dones, infos, amp_obs):
        self.transition.reconstruction_observations = reconstruction_obs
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
        # mean_value_loss_separate = [0] * self.num_critics
        mean_vae_loss = 0
        mean_recons_obs_loss = 0
        mean_recons_vel_loss = 0
        mean_kl_loss = 0
        mean_surrogate_loss = 0
        mean_amp_loss = 0
        mean_grad_pen_loss = 0
        mean_policy_pred = 0
        mean_expert_pred = 0
        # mean_sym_loss = 0
        # mean_reconstruction_loss = 0
        # mean_moe_loss = 0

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

            obs_batch, critic_obs_batch, rec_obs_batch, body_vel_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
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


            # vae loss
            recons_obs_loss = torch.tensor(0.0).cuda()
            reconstruction_obs, z, mu, log_var, body_vel = self.actor_critic.vae_estimator.forward(aug_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            reconstruction_target = rec_obs_batch.detach()
            if masks_batch is not None:
                reconstruction_target = reconstruction_target.transpose(1, 0)[masks_batch.transpose(1, 0)].view(-1, reconstruction_target.shape[0], reconstruction_target.shape[-1]).transpose(1, 0)
            # recons_obs_loss = (reconstruction_obs - reconstruction_target).pow(2).mean(0) * self.recons_obs_weight
            # recons_obs_loss = recons_obs_loss.mean()
            recons_obs_loss = F.mse_loss(reconstruction_obs, reconstruction_target) * self.recons_obs_weight
            # recons_vel_loss = F.mse_loss(body_vel, aug_obs_batch[:, -self.actor_critic.num_proprio:], reduction='mean')
            body_vel_target = body_vel_batch.detach()
            recons_vel_loss = F.mse_loss(body_vel, body_vel_target)
            kl_div = 0.5 * torch.sum(mu.pow(2) + log_var.exp() - log_var - 1, dim=-1)
            kl_div = torch.mean(kl_div)
            kl_div_a = kl_divergence(Normal(mu_batch, sigma_batch), Normal(torch.zeros_like(mu_batch), torch.ones_like(sigma_batch))).mean() # false ??
            
            vae_loss = recons_obs_loss + recons_vel_loss + 0.1 * kl_div + 0.3 * kl_div_a  


            # bound loss
            b_loss = torch.tensor(0.0).cuda()
            if self.bounds_loss_coef > 1e-6:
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
            
            loss = (
                surrogate_loss +
                self.bounds_loss_coef * b_loss.mean()+
                self.value_loss_coef * value_loss -
                self.entropy_coef * entropy_batch.mean() +
                self.disc_coef * amp_loss + self.disc_coef * grad_pen_loss +
                self.vae_loss_coef * vae_loss)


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
            mean_vae_loss += vae_loss.item()
            mean_recons_obs_loss += recons_obs_loss.item()
            mean_recons_vel_loss += recons_vel_loss.item()
            mean_kl_loss += kl_div.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_amp_loss += amp_loss.item()
            mean_grad_pen_loss += grad_pen_loss.item()
            mean_policy_pred += policy_d.mean().item()
            mean_expert_pred += expert_d.mean().item()



        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_vae_loss /= num_updates
        mean_recons_obs_loss /= num_updates
        mean_recons_vel_loss /= num_updates
        mean_kl_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_amp_loss /= num_updates
        mean_grad_pen_loss /= num_updates
        mean_policy_pred /= num_updates
        mean_expert_pred /= num_updates

        self.storage.clear()

        return mean_value_loss, mean_vae_loss, mean_recons_obs_loss, mean_recons_vel_loss, mean_kl_loss, mean_surrogate_loss, mean_amp_loss, mean_grad_pen_loss, mean_policy_pred, mean_expert_pred
