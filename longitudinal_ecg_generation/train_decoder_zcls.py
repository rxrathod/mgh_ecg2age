import torch
import torch.nn as nn

class ECGMLPDecoder(nn.Module):
    def __init__(self, embedding_dim=768, patch_size=10, num_leads=12, hidden_dim=1024):
        super().__init__()
        self.patch_size = patch_size
        self.num_leads = num_leads

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, patch_size * num_leads)
        )

        self.smoothing = nn.Sequential(
            nn.Conv1d(num_leads, num_leads, kernel_size=7, padding=3, groups=num_leads),
            nn.GELU(),
            nn.Conv1d(num_leads, num_leads, kernel_size=3, padding=1, groups=num_leads)
        )

    def forward(self, z):
        """
        z: [B, P+1, D] (z_cls + patch tokens)
        Returns: [B, 5000, 12]
        """
        z_cls = z[:, 0:1, :]           # [B, 1, D]
        z_tokens = z[:, 1:, :]         # [B, P, D]
        z_cls_broadcast = z_cls.expand(-1, z_tokens.size(1), -1)  # [B, P, D]
        z_fused = torch.cat([z_tokens, z_cls_broadcast], dim=-1)  # [B, P, 2D]

        B, P, _ = z_fused.size()
        out = self.mlp(z_fused)        # [B, P, patch_size * num_leads]
        out = out.view(B, P * self.patch_size, self.num_leads)  # [B, 5000, 12]

        out = out.transpose(1, 2)      # [B, 12, 5000]
        out = self.smoothing(out)
        out = out.transpose(1, 2)      # [B, 5000, 12]

        return out

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

from ECGBertEncoder import ECGTransformerEncoder
from FNONeuralODE import FNOResNetBlock
from ecg_ode_dataset import ECGODEPairDataset

def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)

def train_epoch(encoder, ode, decoder, dataloader, optimizer, device):
    encoder.eval()
    ode.eval()
    decoder.train()
    total_loss = 0
    scaler = torch.amp.GradScaler("cuda")

    for ecg_t0, age_t0, ecg_t_target, age_t_target in tqdm(dataloader, desc="Training ODE"):
        ecg_t0 = ecg_t0.to(device)              # [B, 5000, 12]
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()
        age_t_target = age_t_target.to(device).float()

        with torch.no_grad():
            z_cls, z_tokens = encoder(ecg_t0)                      # z_cls: [B, D], z_tokens: [B, P, D]
            z_pred_tokens = ode(z_tokens, age_t0, age_t_target)    # [B, P, D]

            # prepend z_cls to z_pred_tokens
            z_cls = z_cls.unsqueeze(1)                             # [B, 1, D]
            z_pred_full = torch.cat([z_cls, z_pred_tokens], dim=1)  # [B, P+1, D]

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            ecg_pred = decoder(z_pred_full)                        # [B, 5000, 12]
            loss = nn.functional.smooth_l1_loss(ecg_pred, ecg_t_target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(dataloader)

@torch.no_grad()
def validate_epoch(encoder, ode, decoder, dataloader, device):
    encoder.eval()
    ode.eval()
    decoder.eval()

    total_loss = 0
    all_preds = []
    all_targets = []

    for ecg_t0, age_t0, ecg_t_target, age_t_target in tqdm(dataloader, desc="Validating ODE"):
        ecg_t0 = ecg_t0.to(device)
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()
        age_t_target = age_t_target.to(device).float()

        z_cls, z_tokens = encoder(ecg_t0)
        z_pred_tokens = ode(z_tokens, age_t0, age_t_target)
        z_cls = z_cls.unsqueeze(1)
        z_pred_full = torch.cat([z_cls, z_pred_tokens], dim=1)

        ecg_pred = decoder(z_pred_full)
        loss = nn.functional.smooth_l1_loss(ecg_pred, ecg_t_target)
        total_loss += loss.item()

        all_preds.append(ecg_pred.cpu())
        all_targets.append(ecg_t_target.cpu())

    y_pred = torch.cat(all_preds, dim=0).view(-1).numpy()
    y_true = torch.cat(all_targets, dim=0).view(-1).numpy()

    r2 = r2_score(y_true, y_pred)
    r, _ = pearsonr(y_true, y_pred)

    avg_loss = total_loss / len(dataloader)
    return avg_loss, r2, r

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768).to(device)
    encoder.load_state_dict(torch.load("ecg_encoder_pretrained.pt", map_location=device))
    encoder.eval()

    ode_block = FNOResNetBlock(latent_dim=768).to(device)
    ode_block.load_state_dict(torch.load("FNO_neural_ode_trained_100_epochs.pt", map_location=device))

    decoder = ECGMLPDecoder(embedding_dim=768, patch_size=10, num_leads=12).to(device)

    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
    ode_dataset = ECGODEPairDataset(file_paths)
    train_size = int(0.8 * len(ode_dataset))
    val_size = len(ode_dataset) - train_size
    train_dataset, val_dataset = random_split(ode_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)

    optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-4)

    for epoch in range(100):
        print(f"Epoch {epoch + 1}")
        loss = train_epoch(encoder, ode_block, decoder, train_loader, optimizer, device)
        print(f"Average Train Loss: {loss:.4f}")

        val_loss, val_r2, val_r = validate_epoch(encoder, ode_block, decoder, val_loader, device)
        print(f"Val Loss: {val_loss:.4f} | R²: {val_r2:.4f} | Pearson R: {val_r:.4f}")

    torch.save(decoder.state_dict(), "FNO_MLP_decoder_zcls_trained.pt")

if __name__ == "__main__":
    main()
