#best_model_384_2.pt
import torch
import torch.nn as nn
import math
import numpy as np

class ECGPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -math.log(10000.0) / d_model
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class MetadataEncoder(nn.Module):
    def __init__(self, hidden_dim=384):
        super().__init__()
        self.gender_emb = nn.Embedding(3, 8)  # 'M', 'F', 'Other/Unknown' → 0, 1, 2
        self.scalar_proj = nn.Linear(3, hidden_dim - 8)  # 3 floats → projection

    def forward(self, batch_metadata):
        gender_map = {'M': 0, 'F': 1, 'Unknown': 2}
        genders = torch.tensor(
            [gender_map.get(m.get("gender", "Unknown"), 2) for m in batch_metadata],
            dtype=torch.long,
            device=self.scalar_proj.weight.device
        )
        gender_emb = self.gender_emb(genders)  # [B, 8]

        scalars = torch.tensor([
            [m.get("qrsduration_md", np.nan), m.get("qtcorrected_md", np.nan), m.get("ventricularrate_md", np.nan)]
            for m in batch_metadata
        ], dtype=torch.float32, device=self.scalar_proj.weight.device)

        scalars[torch.isnan(scalars)] = 0.0  # replace NaNs with zeros

        scalar_embed = self.scalar_proj(scalars)  # [B, D-8]
        return torch.cat([gender_emb, scalar_embed], dim=-1)  # [B, D]


class ECGEncoder(nn.Module):
    def __init__(self, input_dim=12, hidden_dim=384, patch_size=10, num_layers=6, num_heads=8, dropout=0.1):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_enc = ECGPositionalEncoding(hidden_dim, max_len=5000)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

    def forward(self, x):
        # x: [B, 12, 5000]
        x = x.permute(0, 2, 1) 
        x = self.patch_embed(x)             # [B, D, L]
        x = x.permute(0, 2, 1)              # [B, L, D]
        x = self.pos_enc(x)                 # + positional encoding
        return self.encoder(x)              # [B, L, D]


class ECGAgeTranslator(nn.Module):
    def __init__(self, input_dim=12, hidden_dim=384, patch_size=5, num_layers=8, num_heads=8, dropout=0.2):
        super().__init__()
        self.encoder = ECGEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout
        )

        mean_age= 56.646779586449625 #61.21
        std_age=13.226902511089573 # 16.30

        '''
        init_val = torch.full((1, 1, hidden_dim), fill_value=mean_age / std_age)
        self.age_query = nn.Parameter(init_val)
        '''
        # Example: if your age range is 0–100 and bucket size is 1 year
        self.num_age_buckets = 101
        self.age_embed = nn.Embedding(self.num_age_buckets, hidden_dim)
        self.age_selector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, self.num_age_buckets),
            nn.Softmax(dim=-1)
        )
        #self.age_query = nn.Parameter(torch.randn(1, 1, hidden_dim))  # [1, 1, D]
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1)
        )
        self.metadata_encoder = MetadataEncoder(hidden_dim=hidden_dim)


    def forward(self, ecg, metadata = None):
        # ecg: [B, 12, 5000]
        x = self.encoder(ecg)                      # [B, L, D]

        if metadata is not None:
            meta_vec = self.metadata_encoder(metadata).unsqueeze(1)  # [B, 1, D]
            x = torch.cat([x, meta_vec], dim=1)  # Append metadata token to sequence: [B, L+1, D]

        B = x.size(0)
        #q = self.age_query.expand(B, -1, -1)       # [B, 1, D]
        ecg_summary = x.mean(dim=1)  # [B, D]
        weights = self.age_selector(ecg_summary)                # [B, K]
        age_basis = self.age_embed.weight                       # [K, D]
        q = torch.matmul(weights, age_basis).unsqueeze(1)       # [B, 1, D]

        attended, _ = self.cross_attn(q, x, x)     # [B, 1, D]
        pred = self.head(attended.squeeze(1))      # [B, 1] → [B]
        return pred.squeeze(-1)
