import torch
import torch.nn as nn
from torchdiffeq import odeint
from torch import vmap


class ODEF(nn.Module):
    def __init__(self, latent_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, t, z):
        """
        Args:
            t: scalar or tensor of shape [batch, 1] or [batch]
            z: tensor of shape [batch, latent_dim]
        Returns:
            Tensor of shape [batch, latent_dim]
        """
        # Ensure z is 2D
        if z.dim() == 1:
            z = z.unsqueeze(0)  # [1, latent_dim]

        # Ensure t is shape [batch, 1]
        if isinstance(t, float) or len(t.shape) == 0:
            t = torch.tensor([[t]], dtype=z.dtype, device=z.device)
        elif len(t.shape) == 1:
            t = t.unsqueeze(1)  # [batch, 1]

        return self.net(torch.cat([z, t], dim=-1))


class NeuralODEBlock(nn.Module):
    def __init__(self, latent_dim, hidden_dim=128, solver='rk4'):
        super().__init__()
        self.odefunc = ODEF(latent_dim, hidden_dim)
        self.solver = solver

    def forward(self, z0, t0, t_target):
        """
        Args:
            z0: Tensor of shape [batch, latent_dim] (initial latent)
            t0: Tensor of shape [batch]
            t_target: Tensor of shape [batch]
        Returns:
            Tensor of shape [batch, latent_dim] (latent at t_target)
        """

        B, P, D = z0.shape
        z0_flat = z0.reshape(B * P, D)
        t0_flat = t0[:, None].expand(B, P).reshape(-1)     # [B*P]
        t_target_flat = t_target[:, None].expand(B, P).reshape(-1)

        z_target_list = []
        for i in range(B * P):
            t_pair = torch.tensor([t0_flat[i], t_target_flat[i]], device=z0.device)
            z_traj = odeint(self.odefunc, z0_flat[i], t_pair, method=self.solver)  # [2, D]
            z_target_list.append(z_traj[1])

        z_target_flat = torch.stack(z_target_list, dim=0)  # [B*P, D]
        return z_target_flat.reshape(B, P, D)
