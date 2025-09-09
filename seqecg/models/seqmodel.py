import torch
import torch.nn as nn
import torch.nn.functional as F

class ECGConvEncoder(nn.Module):
    def __init__(self, in_channels=12, emb_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.project = nn.Linear(128, emb_dim)

    def forward(self, x):  # x: [B*N, 5000, 12]
        x = x.transpose(1, 2)  # [B*N, 12, 5000]
        x = self.net(x)       # [B*N, 128, 1]
        x = x.squeeze(-1)     # [B*N, 128]
        return self.project(x)  # [B*N, emb_dim]

class ECGSequenceTransformer(nn.Module):
    def __init__(self, ecg_emb_dim=128, n_heads=4, n_layers=4, dropout=0.1, max_len=2000):
        super().__init__()
        self.ecg_encoder = ECGConvEncoder(in_channels=12, emb_dim=ecg_emb_dim)
        self.pos_embed = nn.Embedding(max_len, ecg_emb_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=ecg_emb_dim,
            nhead=n_heads,
            dim_feedforward=512,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.regression_head = nn.Sequential(
            nn.Linear(ecg_emb_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, ecg_tensor, age_mask):
        """
        ecg_tensor: [B, 100, N_max, 5000, 12]
        age_mask:   [B, 100, N_max]  (bool)
        """
        B, T, N, L, C = ecg_tensor.shape

        # Flatten for encoding
        ecg_flat = ecg_tensor.view(B * T * N, L, C)  # [B*T*N, 5000, 12]
        encoded = self.ecg_encoder(ecg_flat)         # [B*T*N, D]
        encoded = encoded.view(B, T, N, -1)          # [B, T, N, D]

        # Aggregate per age bin (mean of valid ECGs)
        mask = age_mask.unsqueeze(-1)                # [B, T, N, 1]
        encoded = encoded * mask                     # zero out invalid
        sum_embeddings = encoded.sum(dim=2)          # [B, T, D]
        count = mask.sum(dim=2).clamp(min=1e-6)      # [B, T, 1]
        avg_embeddings = sum_embeddings / count      # [B, T, D]

        # Build positional embeddings for age bins
        pos_ids = torch.arange(T, device=ecg_tensor.device).unsqueeze(0).expand(B, T)  # [B, T]
        pos_emb = self.pos_embed(pos_ids)           # [B, T, D]
        x = avg_embeddings + pos_emb                # [B, T, D]

        # Create transformer attention mask (True = ignore)
        time_mask = (count.squeeze(-1) == 0)         # [B, T] → True where no ECGs

        out = self.transformer(x, src_key_padding_mask=time_mask)  # [B, T, D]
        pred = self.regression_head(out).squeeze(-1)  # [B, T]

        return pred, ~time_mask  # return predictions and valid positions
    
class ECGAGETransformer(nn.Module):
    def __init__(self, max_ecgs, age_dim):
        super().__init__()
        self.encoder = BertEncoder()
    def forward(self, x):
        return self.embedding(x)

B, max_ecgs, age_dim = 8, 400, 100
ecg_depth = 10
ecg_tensor = torch.randn(B, age_dim, ecg_depth, 5000, 12)
model = ECGAGETransformer(max_ecgs, age_dim)
print(model(ecg_tensor).shape)
'''
# Parameters
B = 2               # batch size
T = 100             # age bins
N_max = 5           # max ECGs per age bin
L = 5000            # ECG length
C = 12              # ECG leads
D = 128             # embedding dim

# Generate synthetic ECG data
# ECGs: [B, 100, 5, 5000, 12]
ecg_tensor = torch.randn(B, T, N_max, L, C)

# Random mask: True where ECG exists
age_mask = torch.rand(B, T, N_max) > 0.5  # ~50% sparsity

# Initialize model
model = ECGSequenceTransformer(ecg_emb_dim=D)

# Run forward pass
with torch.no_grad():
    pred_ages, valid_mask = model(ecg_tensor, age_mask)

# Output shapes
print("Predicted ages shape: ", pred_ages.shape)  # [B, T]
print("Valid positions shape:", valid_mask.shape)  # [B, T]

# Inspect a sample
print("Predicted ages (sample 0):\n", pred_ages[0])
print("Valid mask (sample 0):\n", valid_mask[0])
'''