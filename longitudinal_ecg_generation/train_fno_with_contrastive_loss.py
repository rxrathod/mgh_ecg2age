# FNO training using latent NT-Xent loss, with trainable decoder reconstruction
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

from ECGBertEncoder import ECGTransformerEncoder
from train_encoder import ECGPredictionHead
from FNONeuralODE import FNOResNetBlock
from ecg_ode_dataset import ECGODEPairDataset

def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    return None if len(batch) == 0 else torch.utils.data.dataloader.default_collate(batch)

def nt_xent_loss(z_pred, z_target, temperature=0.1):
    B = z_pred.size(0)
    z_pred = nn.functional.normalize(z_pred.view(B, -1), dim=-1)
    z_target = nn.functional.normalize(z_target.view(B, -1), dim=-1)
    logits = torch.matmul(z_pred, z_target.T) / temperature
    labels = torch.arange(B, device=z_pred.device)
    return nn.CrossEntropyLoss()(logits, labels)

def train_epoch(encoder, ode, decoder, dataloader, optimizer, device):
    encoder.eval()
    ode.train()
    decoder.train()
    total_loss = 0
    scaler = torch.amp.GradScaler("cuda")

    for ecg_t0, age_t0, ecg_t_target, age_t_target in tqdm(dataloader, desc="Training ODE"):
        ecg_t0 = ecg_t0.to(device)
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()
        age_t_target = age_t_target.to(device).float()

        with torch.no_grad():
            _, z0 = encoder(ecg_t0)
            _, z_target = encoder(ecg_t_target)

        B = ecg_t_target.shape[0]
        target_patch = ecg_t_target.view(B, -1, 10, 12)

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            z_pred = ode(z0, age_t0, age_t_target)
            loss_contrast = nt_xent_loss(z_pred, z_target)
            ecg_pred = decoder(z_pred)
            recon_loss = nn.functional.smooth_l1_loss(ecg_pred, target_patch)
            loss = loss_contrast + 0.5 * recon_loss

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
        loss_contrast = nt_xent_loss(z_pred, z_target)
        ecg_pred = decoder(z_pred)
        recon_loss = nn.functional.smooth_l1_loss(ecg_pred, target_patch)
        loss = loss_contrast + 0.5 * recon_loss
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

    return total_loss / len(dataloader), r2, r, ecg_r2, ecg_r

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768).to(device)
    encoder.load_state_dict(torch.load("ecg_encoder_pretrained.pt", map_location=device))
    encoder.eval()

    decoder = ECGPredictionHead(embedding_dim=768, patch_size=10, num_leads=12).to(device)
    decoder.load_state_dict(torch.load("ecg_prediction_head.pt", map_location=device))
    decoder.train()  # Unfreeze decoder for fine-tuning

    ode_block = FNOResNetBlock(latent_dim=768).to(device)
    optimizer = torch.optim.Adam(list(ode_block.parameters()) + list(decoder.parameters()), lr=1e-4)

    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
    ode_dataset = ECGODEPairDataset(file_paths)
    print(f"Length of paired dataset is {len(ode_dataset)}")
    train_size = int(0.8 * len(ode_dataset))
    val_size = len(ode_dataset) - train_size
    train_dataset, val_dataset = random_split(ode_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)

    for epoch in range(1, 101):
        print(f"\nEpoch {epoch}")
        train_loss = train_epoch(encoder, ode_block, decoder, train_loader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")

        val_loss, latent_r2, latent_r, ecg_r2, ecg_r = validate_epoch(encoder, ode_block, decoder, val_loader, device)
        print(f"Val Loss: {val_loss:.4f} | Latent R²: {latent_r2:.4f} | r: {latent_r:.4f} | ECG R²: {ecg_r2:.4f} | ECG r: {ecg_r:.4f}")

    torch.save(ode_block.state_dict(), "fno_ntxent_recon.pt")
    torch.save(decoder.state_dict(), "ecg_decoder_finetuned.pt")

if __name__ == "__main__":
    main()
