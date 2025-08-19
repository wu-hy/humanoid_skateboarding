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
import numpy as np

import torch
import torch.nn as nn
from torch.distributions import Normal

class CENet(nn.Module):
    def __init__(self,  input_dim,
                        output_dim,
                        num_latent,
                        encoder_hidden_dims=[256, 256, 256],
                        decoder_hidden_dims=[256, 256, 256],
                        activation='relu',
                        **kwargs):
        if kwargs:
            print("CENet.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super(CENet, self).__init__()

        activation = get_activation(activation)

        # Encoder
        encoder_layers = []
        encoder_layers.append(nn.Linear(input_dim, encoder_hidden_dims[0]))
        encoder_layers.append(activation)
        for l in range(len(encoder_hidden_dims) - 1):
            encoder_layers.append(nn.Linear(encoder_hidden_dims[l], encoder_hidden_dims[l + 1]))
            encoder_layers.append(activation)
        self.encoder = nn.Sequential(*encoder_layers)

        self.fc_mu = nn.Linear(encoder_hidden_dims[-1], num_latent)
        self.fc_var = nn.Linear(encoder_hidden_dims[-1], num_latent)
        self.fc_vel = nn.Linear(encoder_hidden_dims[-1], 3)

        # Decoder
        decoder_layers = []
        decoder_layers.append(nn.Linear(num_latent+3, decoder_hidden_dims[0])) # 3 for root velocity
        decoder_layers.append(activation)
        for l in range(len(decoder_hidden_dims)):
            if l == len(decoder_hidden_dims) - 1:
                decoder_layers.append(nn.Linear(decoder_hidden_dims[l], output_dim))
            else:
                decoder_layers.append(nn.Linear(decoder_hidden_dims[l], decoder_hidden_dims[l + 1]))
                decoder_layers.append(activation)
        self.decoder = nn.Sequential(*decoder_layers)

        print(f"VAE Encoder MLP: {self.encoder}")
        print(f"VAE Decoder MLP: {self.decoder}")

        # Context noise
        # self.std = nn.Parameter(init_noise_std * torch.ones(num_context))
        # self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]


    def encode(self, observations):
        result = self.encoder(observations)
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        vel = self.fc_vel(result)

        return [mu,log_var,vel]

    def get_latent(self,input):
        mu,log_var,vel = self.encode(input)
        # z = self.reparameterize(mu, log_var) # do not sample
        return mu,vel

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def forward(self, input, **kwargs):
        mu,log_var,vel = self.encode(input)
        z = self.reparameterize(mu, log_var)
        latent = torch.cat((vel,z),dim=-1)
        return  [self.decode(latent),z, mu, log_var, vel]

    # def encode(self, observations):
    #     self.update_distribution(observations)
    #     return self.distribution.sample()
    
    # def get_contexts_log_prob(self, context):
    #     return self.distribution.log_prob(context).sum(dim=-1)

    
    # def encoder_inference(self, observations):
    #     encoder_mean = self.encoder(observations)
    #     return encoder_mean

    def decode(self, context):
        observations = self.decoder(context)
        return observations
    



def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
