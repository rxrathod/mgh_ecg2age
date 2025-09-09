# ecg_ode_model.py

import torch
import torch.nn as nn
from ECGBertEncoder import ECGTransformerEncoder
from NeuralODE import NeuralODEBlock


class ECGNeuralODEModel(nn.Module):
    def __init__(self,
                 input_dim=12,
                 hidden_dim=768,
                 encoder_layers=12,
                 encoder_heads=12,
                 patch_size=10,
                 max_len=5000,
                 ode_hidden_dim=128,
                 ode_solver='rk4'):
        super().__init__()

        # ECG Transformer Encoder (BERT-style)
        self.encoder = ECGTransformerEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=encoder_layers,
            num_heads=encoder_heads,
            patch_size=patch_size,
            max_len=max_len
        )

        # Neural ODE for latent dynamics
        self.ode_block = NeuralODEBlock(
            latent_dim=hidden_dim,
            hidden_dim=ode_hidden_dim,
            solver=ode_solver
        )

    def forward(self, x, t0, t_target):
        """
        Args:
            x: ECG input tensor of shape [batch_size, seq_len, input_dim]
            t0: float or tensor, initial age of the ECG
            t_target: float or tensor, target age to generate

        Returns:
            z_pred: predicted latent embedding at age t_target
        """
        z0, _ = self.encoder(x)  # extract CLS token embedding
        z_pred = self.ode_block(z0, t0, t_target)
        return z_pred


if __name__ == '__main__':
    batch_size = 4
    seq_len = 5000
    channels = 12
    t0 = 25.0
    t_target = 50.0

    x = torch.randn(batch_size, seq_len, channels)
    model = ECGNeuralODEModel()
    z_pred = model(x, t0, t_target)

    print("Predicted latent at t=50:", z_pred.shape)  # [4, 768]
