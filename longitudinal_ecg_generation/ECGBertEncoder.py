import torch
import torch.nn as nn
import math

class ECGPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -math.log(10000.0) / d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape: [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class ECGTransformerEncoder(nn.Module):
    def __init__(self, input_dim=12, hidden_dim=128, num_layers=12, num_heads=12, patch_size=10, max_len=2000):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_encoding = ECGPositionalEncoding(hidden_dim, max_len=max_len)

        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, batch_first=True,
                                                   dim_feedforward=3072)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x: [batch_size, seq_len, input_dim]
        x = x.permute(0, 2, 1)  # [B, C, L]
        x = self.patch_embed(x)  # [B, hidden_dim, L_patch]
        x = x.permute(0, 2, 1)  # [B, L_patch, hidden_dim]

        B, L, H = x.shape
        cls_token = self.cls_token.expand(B, -1, -1)  # [B, 1, H]
        x = torch.cat([cls_token, x], dim=1)  # prepend [CLS]
        x = self.pos_encoding(x)
        x = self.encoder(x)
        x = self.norm(x)
        z_cls, z_tokens = x[:, 0], x[:, 1:]
        return z_cls, z_tokens
    

'''
batch_size = 4
seq_len = 5000
channels = 12

x = torch.randn(batch_size, seq_len, channels)
encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768)
z_cls, z_tokens = encoder(x)

print("CLS embedding:", z_cls.shape)       # [4, 128]
print("Token embeddings:", z_tokens.shape) # [4, ~500, 128]
'''
