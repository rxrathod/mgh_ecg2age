import torch
import torch.nn as nn
from torchdiffeq import odeint


class LatentODEFunc(nn.Module):
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, t, z_aug):
        z, t_input = z_aug[:, :-1], z_aug[:, -1:]
        zt = torch.cat([z, t_input], dim=-1)
        dzdt = self.net(zt)
        return torch.cat([dzdt, torch.zeros_like(t_input)], dim=-1)  # dt/dt = 0


class LatentODEBlock(nn.Module):
    def __init__(self, latent_dim=768, hidden_dim=256, solver="rk4"):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.odefunc = LatentODEFunc(latent_dim, hidden_dim)
        self.solver = solver

    def forward(self, z0, t0, t_target):
        """
        z0: Tensor [B, D]          - initial latent state
        t0, t_target: Tensor [B]   - initial and target times
        returns: Tensor [B, D]     - latent state at t_target
        """
        if t0.dim() == 2:
            t0 = t0.view(-1)
        if t_target.dim() == 2:
            t_target = t_target.view(-1)

        assert z0.dim() == 2 and t0.dim() == 1 and t_target.dim() == 1, "Input dimensions mismatch"
        B = z0.size(0)

        # Standardized ODE time from 0 to 1
        t_tensor = torch.tensor([0.0, 1.0], device=z0.device, dtype=z0.dtype)

        # Compute delta_t = t_target - t0, and augment z0 with 0 for time input
        delta_t = (t_target - t0).unsqueeze(1)  # [B, 1]
        z0_aug = torch.cat([z0, torch.zeros_like(delta_t)], dim=-1)  # [B, D+1]

        def ode_wrapper(t_scalar, state):
            batch_dt = t_scalar * delta_t  # [B, 1]
            return self.odefunc(None, torch.cat([state[:, :-1], batch_dt], dim=-1))

        zt_aug = odeint(ode_wrapper, z0_aug, t_tensor, method=self.solver)  # [2, B, D+1]
        z_target = zt_aug[1][:, :-1]  # final latent without time
        return z_target
