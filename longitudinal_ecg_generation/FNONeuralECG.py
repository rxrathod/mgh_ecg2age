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

class FNOResNetBlockECG(nn.Module):
    def __init__(self, signal_dim=12, modes=64, width=64, num_res_blocks=2, kernel_size=3):
        super().__init__()
        self.signal_dim = signal_dim
        self.modes = modes
        self.width = width

        self.fc0 = nn.Linear(signal_dim + 1, self.width)  # Add delta_t

        self.spectral_resnet = nn.Sequential(
            *[SpectralResNetBlock(self.width, kernel_size=kernel_size) for _ in range(num_res_blocks)]
        )

        self.fc1 = nn.Linear(self.width, signal_dim)

    def forward(self, ecg, t0, t_target):
        """
        ecg: [B, L, C] where L=5000, C=12
        t0, t_target: [B]
        returns: [B, L, C]
        """
        B, L, C = ecg.shape
        delta_t = (t_target - t0).view(B, 1, 1).expand(B, L, 1)
        x = torch.cat([ecg, delta_t], dim=-1)  # [B, L, C+1]

        L_pad = 2 ** (L - 1).bit_length()
        if L_pad != L:
            x = nn.functional.pad(x, (0, 0, 0, L_pad - L))

        x = self.fc0(x)             # [B, L_pad, width]
        x = x.permute(0, 2, 1)      # [B, width, L_pad]

        x_ft = torch.fft.rfft(x, dim=-1)
        # x_ft = x_ft[:, :, :self.modes]

        x_real = self.spectral_resnet(x_ft.real)
        x_imag = self.spectral_resnet(x_ft.imag)
        x_ft = x_real.type(torch.complex64) + 1j * x_imag.type(torch.complex64)

        x = torch.fft.irfft(x_ft, n=L_pad)
        x = x[:, :, :L]  # Remove padding
        x = x.permute(0, 2, 1)  # [B, L, width]

        return self.fc1(x)  # [B, L, C]
