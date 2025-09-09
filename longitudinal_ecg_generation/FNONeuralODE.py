import torch
import torch.nn as nn
import torch.fft

class SpectralResNetBlock(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.act = nn.ReLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        residual = x
        out = self.act(self.conv1(x))
        out = self.conv2(out)
        return self.act(out + residual)

class FNOResNetBlock(nn.Module):
    def __init__(self, latent_dim, modes=16, width=128, num_res_blocks=2, kernel_size=3):
        super().__init__()
        self.latent_dim = latent_dim
        self.modes = modes
        self.width = width

        self.fc0 = nn.Linear(latent_dim + 1, self.width)

        self.spectral_resnet = nn.Sequential(
            *[SpectralResNetBlock(self.width, kernel_size=kernel_size) for _ in range(num_res_blocks)]
        )

        self.fc1 = nn.Linear(self.width, latent_dim)

    def forward(self, z0, t0, t_target):
        """
        Args:
            z0: Tensor [B, P, D] initial latent embedding
            t0: Tensor [B] initial times
            t_target: Tensor [B] target times
        Returns:
            Tensor [B, P, D] latent embedding at target time
        """
        B, P, D = z0.shape

        P_pad = 2 ** (P - 1).bit_length()  # Closest power of two (512 here)

        # Ensure t0 and t_target are tensors
        if isinstance(t0, (int, float)):
            t0 = torch.full((B,), t0, device=z0.device, dtype=z0.dtype)
        if isinstance(t_target, (int, float)):
            t_target = torch.full((B,), t_target, device=z0.device, dtype=z0.dtype)
        # Time difference as input feature
        delta_t = (t_target - t0).unsqueeze(-1).unsqueeze(-1).expand(B, P, 1)  # [B, P, 1]
        x = torch.cat([z0, delta_t], dim=-1)  # [B, P, D+1]

        if P_pad != P:
            pad_amount = P_pad - P
            x = torch.nn.functional.pad(x, (0, 0, 0, pad_amount), mode='constant', value=0)

        # Project into higher dimension
        x = self.fc0(x)  # [B, P, width]

        # Permute for spectral convolution [B, width, P]
        x = x.permute(0, 2, 1)

        # Fourier transform along the patch dimension
        x_ft = torch.fft.rfft(x, dim=-1)  # [B, width, modes]

        # Keep only first 'modes' modes
        x_ft = x_ft[:, :, :self.modes]

        # Spectral ResNet blocks (learnable weights in frequency domain)
        x_ft_real = self.spectral_resnet(x_ft.real)
        x_ft_imag = self.spectral_resnet(x_ft.imag)

        # Reconstruct complex representation
        x_ft = x_ft_real.type(torch.complex64) + 1j * x_ft_imag.type(torch.complex64)

        # Inverse Fourier transform
        x = torch.fft.irfft(x_ft, n=P_pad)  # [B, width, P]

        # Remove padding
        if P_pad != P:
            x = x[:, :, :P]
            
        # Permute back to original shape
        x = x.permute(0, 2, 1)  # [B, P, width]

        # Final projection to latent_dim
        z_target = self.fc1(x)  # [B, P, D]

        return z_target
    
'''
# Testing the FNOResNetBlock
batch_size = 4
latent_dim = 768
patches = 501

t0 = 25
t_target = 50

z0 = torch.randn(batch_size, patches, latent_dim)  # e.g., output from ECGTransformerEncoder
fno_resnet_block = FNOResNetBlock(latent_dim)

z_pred = fno_resnet_block(z0, t0, t_target)
print("Predicted latent at t=50:", z_pred.shape)  # Should output: [4, 501, 768]
'''