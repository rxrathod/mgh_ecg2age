import torch
import torch.nn as nn

class ECGDecoderHead(nn.Module):
    def __init__(self, embedding_dim=768, patch_size=10, num_leads=12):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, patch_size * num_leads)  # 10 * 12 = 120
        )

        self.patch_size = patch_size
        self.num_leads = num_leads
        self._init_weights()
        
    def _init_weights(self):
        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        """
        Args:
            x: [B, num_patches, embedding_dim] or [num_patches, embedding_dim]
        Returns:
            recon: [B, num_patches, patch_size, num_leads]
        """
        B, N, D = x.shape
        recon = self.decoder(x)
        recon = recon.view(B, N, self.patch_size, self.num_leads)
        return recon
