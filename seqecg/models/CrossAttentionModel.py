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


'''# best_model_384_2_guided.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


# -------------------------
# Positional Encoding
# -------------------------
class ECGPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -math.log(10000.0) / d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


# -------------------------
# Metadata Encoder (unchanged)
# -------------------------
class MetadataEncoder(nn.Module):
    def __init__(self, hidden_dim=384):
        super().__init__()
        self.gender_emb = nn.Embedding(3, 8)  # 'M', 'F', 'Unknown' → 0/1/2
        self.scalar_proj = nn.Linear(3, hidden_dim - 8)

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

        scalars[torch.isnan(scalars)] = 0.0
        scalar_embed = self.scalar_proj(scalars)  # [B, D-8]
        return torch.cat([gender_emb, scalar_embed], dim=-1)  # [B, D]


# -------------------------
# ECG Encoder (unchanged)
# -------------------------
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
        x = x.permute(0, 2, 1)          # [B, 5000, 12]
        x = self.patch_embed(x)         # [B, D, L]
        x = x.permute(0, 2, 1)          # [B, L, D]
        x = self.pos_enc(x)
        return self.encoder(x)          # [B, L, D]


# -------------------------
# Guided ECGAgeTranslator
# -------------------------
class ECGAgeTranslator(nn.Module):
    def __init__(
        self,
        input_dim=12,
        hidden_dim=384,
        patch_size=5,
        num_layers=8,
        num_heads=8,
        dropout=0.2,
        min_age=0,
        max_age=100,
        bucket_size=1,
        selector_temp=1.5,    # temperature for selector softmax
        learnable_temp=False   # set True to learn temperature
    ):
        super().__init__()
        self.encoder = ECGEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout
        )

        # --- Age prototype bank ---
        self.min_age = min_age
        self.max_age = max_age
        self.bucket_size = bucket_size
        self.num_age_buckets = (max_age - min_age) // bucket_size + 1  # e.g., 0..100 -> 101
        self.age_embed = nn.Embedding(self.num_age_buckets, hidden_dim)

        # --- Deeper age selector MLP ---
        self.selector_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.num_age_buckets)
        )

        # temperature (softmax sharpness)
        if learnable_temp:
            self.selector_log_temp = nn.Parameter(torch.log(torch.tensor(selector_temp, dtype=torch.float32)))
        else:
            self.register_buffer("selector_temp_const", torch.tensor(selector_temp, dtype=torch.float32))
            self.selector_log_temp = None

        # cross-attention
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)
        self.post_attn_dropout = nn.Dropout(dropout)

        # Residual concatenation: [attended || ecg_summary] -> head
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, 1)
        )

        self.metadata_encoder = MetadataEncoder(hidden_dim=hidden_dim)

    # ------------- helpers -------------
    def _softmax_with_temp(self, logits):
        if self.selector_log_temp is not None:
            temp = self.selector_log_temp.exp().clamp(0.5, 5.0)  # keep in a sane range
        else:
            temp = self.selector_temp_const
        return F.softmax(logits / temp, dim=-1)

    def age_to_bucket(self, ages: torch.Tensor):
        """
        ages: [B] float, in years
        returns: [B] long bucket ids
        """
        ids = torch.floor((ages - self.min_age) / self.bucket_size).long()
        ids = torch.clamp(ids, 0, self.num_age_buckets - 1)
        return ids

    def gaussian_targets(self, ages: torch.Tensor, sigma_years: float = 3.0):
        """
        Build smooth target distributions over buckets centered at true age.
        ages: [B] float (years)
        returns: [B, K] soft targets summing to 1
        """
        device = ages.device
        B = ages.shape[0]
        K = self.num_age_buckets
        # centers of buckets in years
        bucket_vals = torch.arange(self.min_age, self.max_age + 1, self.bucket_size, device=device).float()
        # [B, K] squared distance (in years^2)
        d2 = (ages.unsqueeze(1) - bucket_vals.unsqueeze(0)) ** 2
        # Gaussian (unnormalized)
        tgt = torch.exp(-0.5 * d2 / (sigma_years ** 2))
        # normalize
        tgt = tgt / (tgt.sum(dim=1, keepdim=True) + 1e-8)
        return tgt

    # ------------- forward -------------
    def forward(self, ecg, metadata=None, return_aux=False):
        """
        Returns:
            pred: [B] age prediction (scalar)
            aux (optional): dict with 'weights' [B,K], 'attended' [B,D], 'ecg_summary' [B,D]
        """
        x = self.encoder(ecg)  # [B, L, D]

        if metadata is not None:
            meta_vec = self.metadata_encoder(metadata).unsqueeze(1)  # [B,1,D]
            x = torch.cat([x, meta_vec], dim=1)  # [B, L+1, D]

        ecg_summary = x.mean(dim=1)  # [B, D]
        logits = self.selector_mlp(ecg_summary)            # [B, K]
        weights = self._softmax_with_temp(logits)          # [B, K]
        age_basis = self.age_embed.weight                  # [K, D]
        q = torch.matmul(weights, age_basis).unsqueeze(1)  # [B,1,D]

        attended, _ = self.cross_attn(q, x, x)             # [B,1,D]
        attended = self.post_attn_dropout(attended).squeeze(1)  # [B, D]

        # Residual concat to prediction head
        combined = torch.cat([attended, ecg_summary], dim=-1)   # [B, 2D]
        pred = self.head(combined).squeeze(-1)                  # [B]

        if return_aux:
            return pred, {"weights": weights, "attended": attended, "ecg_summary": ecg_summary, "logits": logits}
        return pred


# -------------------------
# Losses for guidance
# -------------------------
class GuidedAgeLoss(nn.Module):
    """
    Total loss:
        L = huber(pred, y) 
            + alpha * KL(weights || gaussian_target(y))
            + beta  * (1 - cosine(attended, prototype(y)))
            + gamma * (-pearson(pred, y))   [optional]
    """
    def __init__(self, alpha=0.2, beta=0.1, gamma=0.0, huber_beta=1.0, sigma_years=3.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.huber = nn.SmoothL1Loss(beta=huber_beta)
        self.sigma_years = sigma_years

    @staticmethod
    def negative_pearson(pred, target, eps=1e-8):
        pred = pred.view(-1)
        target = target.view(-1)
        pred = pred - pred.mean()
        target = target - target.mean()
        denom = (pred.norm() * target.norm()).clamp_min(eps)
        r = (pred * target).sum() / denom
        return -r

    @staticmethod
    def cosine_alignment(a, b, eps=1e-8):
        # returns 1 - cosine similarity
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        return (1.0 - (a * b).sum(dim=-1)).mean()

    def forward(self, model: ECGAgeTranslator, pred, y, aux):
        """
        model: to access embeddings and helper fns
        pred: [B]
        y:    [B] (years) float
        aux:  dict from model.forward(..., return_aux=True)
        """
        weights = aux["weights"]          # [B, K]
        attended = aux["attended"]        # [B, D]

        # --- main regression ---
        loss_main = self.huber(pred, y)

        # --- distribution guidance: KL(weights || gaussian_target(y)) ---
        with torch.no_grad():
            tgt = model.gaussian_targets(y, sigma_years=self.sigma_years)  # [B, K]
            tgt = tgt.clamp_min(1e-8)
        log_w = (weights.clamp_min(1e-8)).log()
        loss_kl = F.kl_div(log_w, tgt, reduction='batchmean')  # D_KL(tgt || weights) or weights||tgt?
        # Use symmetric-ish combo: KL(weights||tgt)
        loss_kl = F.kl_div(log_w, tgt, reduction='batchmean')

        # --- prototype alignment: attended ~ prototype(true_bucket) ---
        true_bucket = model.age_to_bucket(y)                   # [B]
        proto = model.age_embed(true_bucket)                   # [B, D]
        loss_align = self.cosine_alignment(attended, proto)

        # --- optional correlation term ---
        loss_corr = self.negative_pearson(pred, y) if self.gamma > 0 else pred.new_tensor(0.0)

        total = loss_main + self.alpha * loss_kl + self.beta * loss_align + self.gamma * loss_corr
        return total, {
            "loss_main": loss_main.detach(),
            "loss_kl": loss_kl.detach(),
            "loss_align": loss_align.detach(),
            "loss_corr": loss_corr.detach(),
        }
'''