import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Age-based Time Embedding
# -------------------------
class AgeTimeEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, ages):
        # ages: [B, T]
        return self.mlp(ages.unsqueeze(-1))  # → [B, T, D]

class LearnableAgeEmbedding(nn.Module):
    def __init__(self, d_model, num_bins=100):
        super().__init__()
        self.age_embedding = nn.Parameter(torch.randn(num_bins, d_model))  # [100, D]
        self.num_bins = num_bins

    def forward(self, ecg_latents, mask):
        """
        ecg_latents: [B, T, D]
        mask:        [B, T]
        """
        B, T, D = ecg_latents.shape
        device = ecg_latents.device

        # Learnable embeddings added based on position only (no age input)
        time_indices = torch.arange(T, device=device).clamp(0, self.num_bins - 1)  # [T]
        time_embed = self.age_embedding[time_indices]  # [T, D]
        time_embed = time_embed.unsqueeze(0).expand(B, -1, -1)  # [B, T, D]

        return ecg_latents + time_embed  # [B, T, D]
    
# -------------------------
# Transformer Temporal Model
# -------------------------
class TemporalTransformer(nn.Module):
    def __init__(self, d_model, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        #self.time_encoding = AgeTimeEncoding(d_model)
        self.time_encoding = LearnableAgeEmbedding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(d_model, 1)

    def forward(self, ecg_latents, mask):
        """
        ecg_latents: [B, T, D]
        ages:        [B, T]
        mask:        [B, T] (1 = valid, 0 = pad)
        """
        
        #time_embed = self.time_encoding(ages)  # [B, T, D]
        #x = ecg_latents #+ time_embed
        x = self.time_encoding(ecg_latents, mask)

        pad_mask = ~mask.bool()  # Transformer expects True = pad
        out = self.transformer(x, src_key_padding_mask=pad_mask)  # [B, T, D]
        age_preds = self.output_layer(out).squeeze(-1)  # [B, T]
        return age_preds


# -------------------------
# Full ECG Age Prediction Model
# -------------------------
class ECGAgePredictionModel(nn.Module):
    def __init__(self, ecg_encoder: nn.Module, d_model: int):
        super().__init__()
        self.ecg_encoder = ecg_encoder  # ECG BERT encoder
        self.temporal_model = TemporalTransformer(d_model)

    def forward(self, ecg_tensor, age_mask):
        """
        ecg_tensor:  [B, T, L, C]  (12-lead ECGs)
        age_values:  [B, T]
        age_mask:    [B, T]
        """
        B, T, L, C = ecg_tensor.shape
        ecg_tensor = ecg_tensor.view(B*T, L, C).permute(0, 2, 1)  # [B*T, C, L]
        ecg_latents, _ = self.ecg_encoder(ecg_tensor)  # → [B*T, D]
        ecg_latents = ecg_latents.view(B, T, -1)       # → [B, T, D]

        pred_ages = self.temporal_model(ecg_latents, age_mask)  # [B, T]
        return pred_ages
