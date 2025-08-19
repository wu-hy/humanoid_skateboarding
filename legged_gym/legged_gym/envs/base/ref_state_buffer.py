import torch
import numpy as np

class RefStateBuffer:
    def __init__(self, buffer_size, num_actor, num_dof, device):

        self.buffer_size = buffer_size
        self.device = device

        self.ref_state_dim = num_actor * 13 + num_dof * 2 # 13 = 3d pos + 4d rot + 3d vel + 3d ang vel +  dof pos + dof vel

        self.ref_state_buf = torch.zeros(self.buffer_size, self.ref_state_dim, device=self.device, dtype=torch.float)

        self.step = 0
        self.num_samples = 0

    def insert(self, states):
        """Add new states to memory."""
        
        num_states = states.shape[0]
        start_idx = self.step
        end_idx = self.step + num_states
        if end_idx > self.buffer_size:
            self.ref_state_buf[self.step:self.buffer_size] = states[:self.buffer_size - self.step]
            self.ref_state_buf[:end_idx - self.buffer_size] = states[self.buffer_size - self.step:]
        else:
            self.ref_state_buf[start_idx:end_idx] = states

        self.num_samples = min(self.buffer_size, max(end_idx, self.num_samples))
        self.step = (self.step + num_states) % self.buffer_size


    def sample_ref_states(self, mini_batch_size):
        sample_idxs = np.random.choice(self.num_samples, size=mini_batch_size)
        return self.ref_state_buf[sample_idxs].to(self.device)


