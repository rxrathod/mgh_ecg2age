import torch
import torch.nn as nn

class AgeEmbedding(nn.Module):
    def __init__(self, embed_dim, age_range=(0, 100)):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, age):
        """
        Args:
            age: Tensor of shape [B] or [B, 1]
        Returns:
            Tensor of shape [B, embed_dim]
        """
        if age.dim() == 1:
            age = age.unsqueeze(-1)
        return self.embed(age)


class TimeConditionedTransformer(nn.Module):
    def __init__(self, latent_dim, n_layers=4, n_heads=8, ff_dim=512, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.time_proj = nn.Linear(latent_dim, latent_dim)

    def forward(self, z_t1, time_embedding):
        """
        Args:
            z_t1: [B, P, D] - Latent patch embeddings from BERT
            time_embedding: [B, D] - Time conditioning vector (target age)
        Returns:
            z_tn_pred: [B, P, D]
        """
        B, P, D = z_t1.shape
        time_tokens = self.time_proj(time_embedding).unsqueeze(1).expand(B, P, D)
        conditioned_input = z_t1 + time_tokens
        return self.transformer(conditioned_input)

class TCTModel(nn.Module):
    def __init__(self, bert_encoder, bert_decoder, latent_dim):
        super().__init__()
        self.encoder = bert_encoder  # Pretrained ECG BERT
        self.decoder = bert_decoder  # Optional: For reconstruction
        self.age_embed = AgeEmbedding(latent_dim)
        self.tct = TimeConditionedTransformer(latent_dim)

    def forward(self, ecg_t1, age_t1, age_tn):
        """
        ecg_t1: [B, L] or [B, C, L]
        age_t1: [B]
        age_tn: [B]
        """
        z_t1 = self.encoder(ecg_t1)  # -> [B, P, D]
        age_delta = age_tn - age_t1
        t_embed = self.age_embed(age_delta)  # [B, D]
        z_tn_pred = self.tct(z_t1, t_embed)  # [B, P, D]
        ecg_pred = self.decoder(z_tn_pred)   # [B, L] or waveform
        return ecg_pred
