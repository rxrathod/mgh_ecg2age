# Full PyTorch Model: ECG-BERT + Neural ODE + Age Regressor
# State-of-the-art model for ECG-based age prediction with longitudinal dynamics

import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint as odeint

# ------------------------
# ECG-BERT Patch Encoder
# ------------------------
class ECGPatchEmbed(nn.Module):
    def __init__(self, input_channels=12, patch_size=50, embed_dim=128):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):  # (B, C=12, T)
        x = self.patch_embed(x)  # (B, D, N_patches)
        return x.transpose(1, 2)  # (B, N_patches, D)


class ECGTransformerEncoder(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, num_layers=4):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=256, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):  # (B, N, D)
        x = x.transpose(0, 1)  # (N, B, D)
        x = self.transformer(x)  # (N, B, D)
        return x.transpose(0, 1).mean(dim=1)  # (B, D)


# ------------------------
# Neural ODE Function
# ------------------------
class AdvancedODEFunc(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, 64),
            nn.Softplus(),
            nn.Linear(64, 64),
            nn.Softplus(),
            nn.Linear(64, latent_dim)
        )
        self.nfe = 0

    def forward(self, t, z):
        self.nfe += 1
        t_expanded = torch.full((z.size(0), 1), t, device=z.device)
        zt = torch.cat([z, t_expanded], dim=1)
        return self.net(zt)


# ------------------------
# ECG Decoder (optional)
# ------------------------
class ECGDecoder(nn.Module):
    def __init__(self, latent_dim=128, output_channels=12, output_length=1000):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * (output_length // 8))
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, output_channels, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 128, -1)
        return self.decoder(x)


# ------------------------
# Age Regressor Head
# ------------------------
class AgeRegressor(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, z):
        return self.head(z).squeeze(1)  # (B,)


# ------------------------
# Full Model Wrapper
# ------------------------
class ECGAgeODEModel(nn.Module):
    def __init__(self, input_channels=12, patch_size=50, embed_dim=128, output_length=1000):
        super().__init__()
        self.patch_embed = ECGPatchEmbed(input_channels, patch_size, embed_dim)
        self.transformer = ECGTransformerEncoder(embed_dim)
        self.ode_func = AdvancedODEFunc(embed_dim)
        self.decoder = ECGDecoder(embed_dim, input_channels, output_length)
        self.age_head = AgeRegressor(embed_dim)

    def forward(self, ecg_input, t0, t1):
        x = self.patch_embed(ecg_input)
        z0 = self.transformer(x)
        t = torch.stack([t0, t1]).float().to(ecg_input.device)
        z_pred = odeint(self.ode_func, z0, t)[1]
        ecg_pred = self.decoder(z_pred)
        age_pred = self.age_head(z0)

        return {
            'z0': z0,
            'z_pred': z_pred,
            'ecg_pred': ecg_pred,
            'age_pred': age_pred
        }
