import torch
import torch.nn as nn

class GPTECGDecoder(nn.Module):
    def __init__(self, embedding_dim=768, num_layers=6, num_heads=12, patch_size=10, num_leads=12, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.num_leads = num_leads
        self.embedding_dim = embedding_dim

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=4 * embedding_dim,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.output_projection = nn.Linear(embedding_dim, patch_size * num_leads)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, tgt, memory, tgt_mask=None):
        """
        Args:
            tgt: [B, T, D] - Decoder input tokens (shifted target patches)
            memory: [B, S, D] - Encoder output tokens
            tgt_mask: [T, T] - Causal mask
        Returns:
            output: [B, T, patch_size, num_leads]
        """
        out = self.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)
        out = self.output_projection(out)  # [B, T, patch_size * 12]
        return out.view(out.size(0), out.size(1), self.patch_size, self.num_leads)
