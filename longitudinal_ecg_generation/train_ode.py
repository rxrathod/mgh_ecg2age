# train_ode.py
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
import numpy as n

from ECGBertEncoder import ECGTransformerEncoder
from train_encoder import ECGPredictionHead
from FNONeuralODE import FNOResNetBlock
from ecg_ode_dataset import ECGODEPairDataset  # <- new dataset

def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)

def train_epoch(encoder, ode, decoder, dataloader, optimizer, device):
    encoder.eval()
    ode.train()
    decoder.train()
    total_loss = 0
    scaler = torch.amp.GradScaler("cuda")
    for ecg_t0, age_t0, ecg_t_target, age_t_target in tqdm(dataloader, desc="Training ODE"):
        ecg_t0 = ecg_t0.to(device)              # [B, 5000, 12]
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()      # [B]
        age_t_target = age_t_target.to(device).float()

        with torch.no_grad():
            _, z0 = encoder(ecg_t0)             # [B, 768]
            #_ , z_target = encoder(ecg_t_target)
        B = ecg_t_target.shape[0]
        target_patch = ecg_t_target.view(B, -1, 10, 12)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            z_pred = ode(z0, age_t0, age_t_target)  # predict latent at t_target
            ecg_t = decoder(z_pred)
            #loss = nn.functional.smooth_l1_loss(z_pred, z_target)
            loss = nn.functional.smooth_l1_loss(ecg_t, target_patch)
        #loss.backward()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        #optimizer.step()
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

        _, z0 = encoder(ecg_t0)
        #_, z_target = encoder(ecg_t_target)

        B = ecg_t_target.shape[0]
        target_patch = ecg_t_target.view(B, -1, 10, 12)

        z_pred = ode(z0, age_t0, age_t_target)
        ecg_t = decoder(z_pred)
        loss = nn.functional.smooth_l1_loss(ecg_t, target_patch)
        total_loss += loss.item()

        all_preds.append(ecg_t.cpu())
        all_targets.append(target_patch.cpu())

    y_pred = torch.cat(all_preds, dim=0).view(-1).numpy()
    y_true = torch.cat(all_targets, dim=0).view(-1).numpy()

    r2 = r2_score(y_true, y_pred)
    r, _ = pearsonr(y_true, y_pred)

    avg_loss = total_loss / len(dataloader)
    return avg_loss, r2, r


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load pretrained encoder
    encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768).to(device)
    encoder.load_state_dict(torch.load("ecg_encoder_pretrained.pt", map_location=device))
    encoder.eval()  # freeze weights

    decoder = ECGPredictionHead(embedding_dim=768, patch_size=10, num_leads=12).to(device)
    decoder.load_state_dict(torch.load("ecg_prediction_head.pt", map_location=device))

    # ECG pair dataset
    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
    ode_dataset = ECGODEPairDataset(file_paths)  # returns (ecg_t0, age_t0, ecg_t_target, age_t_target)
    train_size = int(0.8 * len(ode_dataset))
    val_size = len(ode_dataset) - train_size
    train_dataset, val_dataset = random_split(ode_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)
    #ode_loader = DataLoader(ode_dataset, batch_size=64, shuffle=True, collate_fn=skip_none_collate, num_workers = 8, pin_memory = True)

    # ODE model
    #ode_block = NeuralODEBlock(latent_dim=768, hidden_dim=128).to(device)
    ode_block = FNOResNetBlock(latent_dim=768).to(device)
    optimizer = torch.optim.Adam(list(ode_block.parameters()) + list(decoder.parameters()), lr=1e-5)

    # Training loop
    for epoch in range(100):
        print(f"Epoch {epoch + 1}")
        loss = train_epoch(encoder, ode_block, decoder, train_loader, optimizer, device)
        print(f"Average Train ODE Loss: {loss:.4f}")

        val_loss, val_r2, val_r = validate_epoch(encoder, ode_block, decoder, val_loader, device)
        print(f"Val Loss: {val_loss:.4f} | R²: {val_r2:.4f} | Pearson R: {val_r:.4f}")

    torch.save(ode_block.state_dict(), "FNO_neural_ode_with_decoder_trained_100_epochs.pt")
    torch.save(decoder.state_dict(), "ecg_prediction_head_finetuned.pt")

if __name__ == "__main__":
    main()
