# models.py
import math
from typing import Tuple, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------
# Positional Encoding
# ------------------------------
class ECGPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -math.log(10000.0) / d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        return x + self.pe[:, : x.size(1)]


# ------------------------------
# ECG Encoder
# Input : ecg [B, 5000, 12]
# Output: tokens [B, L, D] where L = 5000 // patch_size
# ------------------------------
class ECGEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 384,
        patch_size: int = 10,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size

        # Conv expects [B, C, T]; dataloader gives [B, T, C]
        self.patch_embed = nn.Conv1d(input_dim, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_enc = ECGPositionalEncoding(hidden_dim, max_len=5000)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

    def forward(self, ecg: torch.Tensor) -> torch.Tensor:
        # ecg: [B, 5000, 12] -> [B, 12, 5000]
        x = ecg.permute(0, 2, 1)
        x = self.patch_embed(x)              # [B, D, L]
        x = x.permute(0, 2, 1)               # [B, L, D]
        x = self.pos_enc(x)                  # + positional encoding
        return self.encoder(x)               # [B, L, D]


# ------------------------------
# Age embedding expanded to token grid
# Input : ages [B, 1]
# Output: age_tokens [B, L, D] (matches encoder output)
# ------------------------------
class ContinuousAgeEmbeddingTokens(nn.Module):
    def __init__(self, d_model: int, mean_age: float = 56.65, std_age: float = 13.23):
        super().__init__()
        self.register_buffer("age_mean", torch.tensor(float(mean_age)))
        self.register_buffer("age_std", torch.tensor(float(std_age)))
        self.mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    @torch.no_grad()
    def set_stats(self, mean_age: float, std_age: float):
        self.age_mean.fill_(float(mean_age))
        self.age_std.fill_(float(std_age))

    def forward(self, ages: torch.Tensor, L: int) -> torch.Tensor:
        """
        ages: [B, 1]  (float years)
        L: token length from encoder (5000 // patch)
        returns: [B, L, D]
        """
        if ages.dim() == 1:
            ages = ages.unsqueeze(-1)  # [B,1]
        e = self.mlp(ages)                                     # [B, D]
        e = e.unsqueeze(1).expand(-1, L, -1)                # [B, L, D]
        return e


# ------------------------------
# Gaussian regression head
# ------------------------------
class GaussianHead(nn.Module):
    def __init__(self, d_model: int, hidden: Optional[int] = None):
        super().__init__()
        hidden = hidden or d_model
        self.ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.GELU(),
        )
        self.mu = nn.Linear(hidden, 1)
        self.logvar = nn.Linear(hidden, 1)

    def forward(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.ff(u)
        mu = self.mu(h).squeeze(-1)       # [B]
        logvar = self.logvar(h).squeeze(-1)
        return mu, logvar


# ------------------------------
# Teacher (uses age tokens, simple add)
# ------------------------------
class TeacherAgePredictor(nn.Module):
    """
    ECG → tokens X [B,L,D]
    Age → tokens A [B,L,D]
    Fuse: X + A
    Pool → U [B,D]
    Head → (mu_T, logvar_T)
    """
    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 384,
        patch_size: int = 5,
        num_layers: int = 8,
        num_heads: int = 8,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = ECGEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.age_tokens = ContinuousAgeEmbeddingTokens(hidden_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = GaussianHead(hidden_dim, hidden=hidden_dim)
        self.fuse_proj = nn.Linear(2 * hidden_dim, hidden_dim)

    @torch.no_grad()
    def set_age_stats(self, mean_age: float, std_age: float):
        self.age_tokens.set_stats(mean_age, std_age)

    def forward(self, ecg: torch.Tensor, ages: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        ecg : [B, 5000, 12]
        ages: [B, 1]
        """
        X = self.encoder(ecg)                 # [B, L, D]
        B, L, D = X.shape
        A = self.age_tokens(ages, L)          # [B, L, D]
        #X = X + A                              # fuse
        X = torch.cat([X, A], dim=-1)     # [B, L, 2D]
        X = self.fuse_proj(X)  

        U = self.pool(X.transpose(1, 2)).squeeze(-1)  # [B, D]
        mu, logvar = self.head(U)
        feats = {"tokens": X, "pooled": U}
        return mu, logvar, feats


# ------------------------------
# Student (no age input; deploy this)
# ------------------------------
class StudentAgePredictor(nn.Module):
    """
    No age input.
    Builds a deterministic ECG-conditioned prior embedding via
    a learned basis mixture, fuses with pooled ECG features,
    and predicts Gaussian age.
    """
    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 384,
        patch_size: int = 5,
        num_layers: int = 8,
        num_heads: int = 8,
        dropout: float = 0.2,
        basis_size: int = 101,
    ):
        super().__init__()
        self.encoder = ECGEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.age_basis = nn.Embedding(basis_size, hidden_dim)  # [K,D]
        self.age_selector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, basis_size),
            nn.Softmax(dim=-1),
        )

        self.fuse = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = GaussianHead(hidden_dim, hidden=hidden_dim)

    def forward(self, ecg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        ecg : [B, 5000, 12]
        """
        X = self.encoder(ecg)                                   # [B, L, D]
        X_pool = self.pool(X.transpose(1, 2)).squeeze(-1)       # [B, D]

        w = self.age_selector(X_pool)                           # [B, K]
        Ehat = w @ self.age_basis.weight                        # [B, D]

        U = self.fuse(torch.cat([X_pool, Ehat], dim=-1))        # [B, D]
        mu, logvar = self.head(U)

        feats = {"tokens": X, "pooled": X_pool, "prior": Ehat, "fused": U, "weights": w}
        return mu, logvar, feats

'''
# ---- Example usage ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- hyperparams (mirror your models.py) -----
hidden_dim = 384
patch_size = 5
num_layers = 8
num_heads = 8
dropout = 0.2
basis_size = 101

# ----- make models -----
teacher = TeacherAgePredictor(
    input_dim=12,
    hidden_dim=hidden_dim,
    patch_size=patch_size,
    num_layers=num_layers,
    num_heads=num_heads,
    dropout=dropout,
).to(device)

student = StudentAgePredictor(
    input_dim=12,
    hidden_dim=hidden_dim,
    patch_size=patch_size,
    num_layers=num_layers,
    num_heads=num_heads,
    dropout=dropout,
    basis_size=basis_size,
).to(device)

# (Optional) set teacher age normalization if you know dataset stats
teacher.set_age_stats(mean_age=56.65, std_age=13.23)

# ----- fake batch matching your dataloader output -----
B = 4
ecg = torch.randn(B, 5000, 12, device=device)  # [B, 5000, 12]
age = torch.empty(B, 1, device=device).uniform_(20.0, 85.0)  # [B, 1] float years

# ----- forward passes -----
teacher.eval()
student.eval()
with torch.no_grad():
    # Teacher sees age (training-time model; you won't deploy it)
    mu_T, logvar_T, feats_T = teacher(ecg, age)           # [B], [B]
    std_T = (0.5 * logvar_T).exp()                         # [B]

    # Student does NOT see age (this is your deployable model)
    mu_S, logvar_S, feats_S = student(ecg)                 # [B], [B]
    std_S = (0.5 * logvar_S).exp()                         # [B]

# ----- print outputs -----
print("=== Teacher outputs (training-time only) ===")
print("mu_T (predicted age years):", mu_T.detach().cpu().numpy())
print("std_T (uncertainty, years):", std_T.detach().cpu().numpy())

print("\n=== Student outputs (deploy this) ===")
print("mu_S (predicted age years):", mu_S.detach().cpu().numpy())
print("std_S (uncertainty, years):", std_S.detach().cpu().numpy())

# If you want to mimic your real dataloader dict:
batch = {
    "ecg": ecg,          # [B, 5000, 12]
    "age": age,          # [B, 1]
    "file_path": ["fake_a", "fake_b", "fake_c", "fake_d"],
    "metadata": None,
}

with torch.no_grad():
    mu_S2, logvar_S2, _ = student(batch["ecg"])
print("\nStudent prediction from dict batch:", mu_S2.detach().cpu().numpy())

# quick shape sanity
print("\nShapes:")
print("Teacher mu / logvar:", mu_T.shape, logvar_T.shape)
print("Student mu / logvar:", mu_S.shape, logvar_S.shape)

# param counts (optional)
def count_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f"\nTrainable params — Teacher: {count_params(teacher):,} | Student: {count_params(student):,}")
'''
