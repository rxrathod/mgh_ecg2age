import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, RandomSampler
from models.TransformerEncoder import ECGTransformerEncoder
#from models.ecg_encoder import ECGTransformerEncoder
#from models.TemporalEncoder import ECGAgePredictionModel
from models.TemporalEncoderWithoutAge import ECGAgePredictionModel
from datasets.ecg_age_mgb_dataset import ECGSequenceDataset
from datasets.collate import ecg_collate_fn  # Make sure this exists
from tqdm import tqdm
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
import numpy as np

MEAN_AGE = 61.21
STD_AGE = 16.30


# --- Metrics ---
def compute_metrics(pred_list, target_list, mask_list):
    pred_flat = torch.cat([p[m] for p, m in zip(pred_list, mask_list)])
    target_flat = torch.cat([t[m] for t, m in zip(target_list, mask_list)])

    pred_denorm = pred_flat * STD_AGE + MEAN_AGE
    target_denorm = target_flat * STD_AGE + MEAN_AGE

    pred_denorm = pred_denorm.detach().cpu().numpy()
    target_denorm = target_denorm.detach().cpu().numpy()

    if len(pred_flat) < 2:
        return float('nan'), float('nan')

    r2 = r2_score(target_flat.detach().cpu().numpy(), pred_flat.detach().cpu().numpy())
    p = pearsonr(target_flat.detach().cpu().numpy(), pred_flat.detach().cpu().numpy())[0]

    mae = mean_absolute_error(target_denorm, pred_denorm)
    mse = mean_squared_error(target_denorm, pred_denorm)

    age_stats = {
        "min": target_denorm.min().item(),
        "max": target_denorm.max().item(),
        "mean": target_denorm.mean().item(),
        "std": target_denorm.std().item()
    }
    return r2, p, mae, mse, age_stats

# --- Loss ---
def masked_huber(pred, target, mask, delta=2.0):
    return F.huber_loss(pred[mask], target[mask], delta=delta)

# --- Training ---
def train_one_epoch(model, loader, optimizer, device, max_batches=100):
    model.train()
    total_loss = 0
    all_preds, all_targets, all_masks = [], [], []
    used_file_paths = []
    pbar = tqdm(loader, desc="Training", total=max_batches)
    for i, batch in enumerate(pbar):
        if i >= max_batches:
            break
        if batch is None:
            continue
        ecgs = batch["ecgs"].to(device)     # [B, T, 5000, 12]
        ages = batch["ages"].to(device)     # [B, T]
        mask = batch["mask"].to(device)     # [B, T]

        optimizer.zero_grad()
        pred = model(ecgs, mask, ages)      # [B, T]
        loss = masked_huber(pred, ages, mask)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        all_preds.append(pred)
        all_targets.append(ages)
        all_masks.append(mask)

        if "file_path" in batch:
            used_file_paths.extend(batch["file_path"])

    
    #all_preds = torch.cat(all_preds, dim=0)
    #all_targets = torch.cat(all_targets, dim=0)
    #all_masks = torch.cat(all_masks, dim=0)
    r2, p, mae, mse, age_stats = compute_metrics(all_preds, all_targets, all_masks)

    unique_files = sorted(set(p.split("/")[-1] for p in used_file_paths))
    print(f"\nFiles used in this training epoch ({len(unique_files)} unique):")
    print(f"age stats for epoch : {age_stats}")

    return total_loss / len(loader), r2, p, mae, mse

# --- Evaluation ---
def evaluate(model, loader, device, max_batches = 100):
    model.eval()
    total_loss = 0
    all_preds, all_targets, all_masks = [], [], []
    used_file_paths = []
    with torch.no_grad():
        pbar = tqdm(loader, desc="Evaluating", total=max_batches)
        for i, batch in enumerate(pbar):
            if i >= max_batches:
                break
            if batch is None:
                continue
            ecgs = batch["ecgs"].to(device)
            ages = batch["ages"].to(device)
            mask = batch["mask"].to(device)

            pred = model(ecgs, mask)
            loss = masked_huber(pred, ages, mask)

            total_loss += loss.item()
            all_preds.append(pred)
            all_targets.append(ages)
            all_masks.append(mask)
            if "file_path" in batch:
                used_file_paths.extend(batch["file_path"])

    #all_preds = torch.cat(all_preds, dim=0)
    #all_targets = torch.cat(all_targets, dim=0)
    #all_masks = torch.cat(all_masks, dim=0)
    r2, p, mae, mse, age_stats = compute_metrics(all_preds, all_targets, all_masks)
    unique_files = sorted(set(p.split("/")[-1] for p in used_file_paths))
    print(f"\nFiles used in this validation epoch ({len(unique_files)} unique):")
    print(f"age stats for epoch : {age_stats}")
    return total_loss / len(loader), r2, p, mae, mse

# --- Main ---
def main():
    file_paths = [line.strip() for line in open("all_hd5_paths.txt") if line.strip()]
    #file_paths = ['/Users/rrathod/Documents/ecg2age/datasets/1703225.hd5']
    print(f"Length of file paths is {len(file_paths)}")
    batch_size = 1
    epochs = 100
    lr = 1e-4
    emb_dim = 384
    val_split = 0.2

    #dataset = ECGSequenceDataset(file_paths)
    dataset = ECGSequenceDataset(file_paths, mean_age=61.21, std_age=16.30)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=ecg_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=ecg_collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ecg_encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=emb_dim)
    model = ECGAgePredictionModel(ecg_encoder, d_model=emb_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        train_loss, train_r2, train_pearson, train_mae, train_mse = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_r2, val_pearson, val_mae, val_mse = evaluate(model, val_loader, device)

        print(f"Train Loss: {train_loss:.4f} | R²: {train_r2:.4f} | Pearson: {train_pearson:.4f} | MAE: {train_mae:.4f} | MSE: {train_mse}")
        print(f"Val   Loss: {val_loss:.4f} | R²: {val_r2:.4f} | Pearson: {val_pearson:.4f} | MAE: {val_mae:.4f} | MSE: {val_mse}")

        torch.save(model.state_dict(), f"checkpoints/TCT_epoch_100_{epoch}.pt")

if __name__ == "__main__":
    main()
