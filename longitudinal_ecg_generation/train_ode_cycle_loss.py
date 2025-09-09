# train_ode.py
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
import numpy as np

from ECGBertEncoder import ECGTransformerEncoder
from train_encoder import ECGPredictionHead
from FNONeuralODE import FNOResNetBlock
from ecg_ode_dataset import ECGODEPairDataset

def depatch(ecg_patch_tensor):
    # Convert [B, P, 10, 12] → [B, 5000, 12] for encoder compatibility
    B, P, T, C = ecg_patch_tensor.shape
    return ecg_patch_tensor.view(B, P * T, C)


def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)


def train_epoch(encoder, ode, decoder, dataloader, optimizer, device):
    encoder.eval()
    ode.train()
    decoder.eval()

    total_loss = 0
    scaler = torch.amp.GradScaler("cuda")

    for ecg_t0, age_t0, ecg_t_target, age_t_target in tqdm(dataloader, desc="Training ODE"):
        ecg_t0 = ecg_t0.to(device)              # [B, 5000, 12]
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()      # [B]
        age_t_target = age_t_target.to(device).float()

        with torch.no_grad():
            _, z0 = encoder(ecg_t0)             # [B, 768]
            _, z_target = encoder(ecg_t_target)

        B = ecg_t_target.shape[0]
        target_patch = ecg_t_target.view(B, -1, 10, 12)

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            z_pred = ode(z0, age_t0, age_t_target)

            # Loss 1: latent alignment
            latent_loss = nn.functional.smooth_l1_loss(z_pred, z_target)

            # Loss 2: ECG reconstruction
            ecg_pred = decoder(z_pred)
            recon_loss = nn.functional.smooth_l1_loss(ecg_pred, target_patch)

            # Loss 3: cycle consistency (z_pred → decoder → encoder)
            with torch.no_grad():
                ecg_pred_flat = depatch(ecg_pred)
                _, z_cycle = encoder(ecg_pred_flat)
            cycle_loss = nn.functional.smooth_l1_loss(z_pred, z_cycle)

            # Total loss
            loss = 0.5 * latent_loss + 1.0 * recon_loss + 0.5 * cycle_loss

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
    all_ecg_preds = []
    all_ecg_targets = []

    for ecg_t0, age_t0, ecg_t_target, age_t_target in tqdm(dataloader, desc="Validating ODE"):
        ecg_t0 = ecg_t0.to(device)
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()
        age_t_target = age_t_target.to(device).float()

        _, z0 = encoder(ecg_t0)
        _, z_target = encoder(ecg_t_target)

        B = ecg_t_target.shape[0]
        target_patch = ecg_t_target.view(B, -1, 10, 12)

        z_pred = ode(z0, age_t0, age_t_target)
        latent_loss = nn.functional.smooth_l1_loss(z_pred, z_target)

        ecg_pred = decoder(z_pred)
        recon_loss = nn.functional.smooth_l1_loss(ecg_pred, target_patch)

        ecg_pred_flat = depatch(ecg_pred)
        _, z_cycle = encoder(ecg_pred_flat)
        cycle_loss = nn.functional.smooth_l1_loss(z_pred, z_cycle)

        loss = 0.5 * latent_loss + 1.0 * recon_loss + 0.5 * cycle_loss
        total_loss += loss.item()

        all_preds.append(z_pred.cpu())
        all_targets.append(z_target.cpu())
        all_ecg_preds.append(ecg_pred.cpu())
        all_ecg_targets.append(target_patch.cpu())

    y_pred = torch.cat(all_preds, dim=0).view(-1).numpy()
    y_true = torch.cat(all_targets, dim=0).view(-1).numpy()
    r2 = r2_score(y_true, y_pred)
    r, _ = pearsonr(y_true, y_pred)

    ecg_pred_flat = torch.cat(all_ecg_preds, dim=0).view(-1).numpy()
    ecg_true_flat = torch.cat(all_ecg_targets, dim=0).view(-1).numpy()
    ecg_r2 = r2_score(ecg_true_flat, ecg_pred_flat)
    ecg_r, _ = pearsonr(ecg_true_flat, ecg_pred_flat)

    avg_loss = total_loss / len(dataloader)
    return avg_loss, r2, r, ecg_r2, ecg_r


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load encoder
    encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768).to(device)
    encoder.load_state_dict(torch.load("ecg_encoder_pretrained.pt", map_location=device))
    encoder.eval()

    # Load decoder
    decoder = ECGPredictionHead(embedding_dim=768, patch_size=10, num_leads=12).to(device)
    decoder.load_state_dict(torch.load("ecg_prediction_head.pt", map_location=device))
    decoder.eval()

    # Dataset
    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
    ode_dataset = ECGODEPairDataset(file_paths)
    print(f"Length of paired dataset is {len(ode_dataset)}")
    train_size = int(0.8 * len(ode_dataset))
    val_size = len(ode_dataset) - train_size
    train_dataset, val_dataset = random_split(ode_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)

    # ODE block (FNO)
    ode_block = FNOResNetBlock(latent_dim=768).to(device)
    optimizer = torch.optim.Adam(ode_block.parameters(), lr=1e-4)

    # Training loop
    for epoch in range(100):
        print(f"\nEpoch {epoch + 1}")
        loss = train_epoch(encoder, ode_block, decoder, train_loader, optimizer, device)
        print(f"Train Loss: {loss:.4f}")

        val_loss, latent_r2, latent_r, ecg_r2, ecg_r = validate_epoch(encoder, ode_block, decoder, val_loader, device)
        print(f"Val Loss: {val_loss:.4f} | Latent R²: {latent_r2:.4f} | r: {latent_r:.4f} | ECG R²: {ecg_r2:.4f} | r: {ecg_r:.4f}")

    torch.save(ode_block.state_dict(), "FNO_neural_ode_with_decoder_trained_100_epochs_cycle_loss.pt")


if __name__ == "__main__":
    main()
