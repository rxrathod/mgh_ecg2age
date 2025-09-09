import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from models.seqmodel import ECGSequenceTransformer  # your model
from datasets.ecg_age_mgb_dataset import ECGDataset  # your dataset
from tqdm import tqdm

from sklearn.metrics import r2_score
from scipy.stats import pearsonr


# --- Metrics ---
def compute_metrics(pred, target, mask):
    """
    pred, target: [B, T] tensors
    mask: [B, T] boolean mask
    """
    pred_flat = pred[mask].detach().cpu().numpy()
    target_flat = target[mask].detach().cpu().numpy()

    if len(pred_flat) < 2:
        return float('nan'), float('nan')

    r2 = r2_score(target_flat, pred_flat)
    pearson = pearsonr(pred_flat, target_flat)[0]
    return r2, pearson


# --- Masked Loss ---
def masked_huber(pred, target, mask, delta=2.0):
    return F.huber_loss(pred[mask], target[mask], delta=delta)



# --- Training ---
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    all_preds, all_targets, all_masks = [], [], []

    for batch in tqdm(loader, desc="Training"):
        ecg = batch["ecg_tensor"].to(device)       # [B, 100, 5, 5000, 12]
        age = batch["age_values"].to(device)       # [B, 100, 5]
        mask = batch["age_mask"].to(device)        # [B, 100, 5]

        optimizer.zero_grad()
        pred, valid_mask = model(ecg, mask)        # pred: [B, 100], valid_mask: [B, 100]

        # Collapse target and mask to [B, 100]
        age_mean = (age * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1e-6)  # [B, 100]
        age_mask = (mask.sum(dim=2) > 0)                                      # [B, 100]

        loss = masked_huber(pred, age_mean, age_mask, delta=2.0)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        all_preds.append(pred)
        all_targets.append(age_mean)
        all_masks.append(age_mask)

    # Metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    r2, p = compute_metrics(all_preds, all_targets, all_masks)

    return total_loss / len(loader), r2, p


# --- Evaluation ---
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    all_preds, all_targets, all_masks = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            ecg = batch["ecg_tensor"].to(device)
            age = batch["age_values"].to(device)
            mask = batch["age_mask"].to(device)

            pred, valid_mask = model(ecg, mask)

            age_mean = (age * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1e-6)
            age_mask = (mask.sum(dim=2) > 0)

            loss = masked_huber(pred, age_mean, age_mask, delta=2.0)

            total_loss += loss.item()

            all_preds.append(pred)
            all_targets.append(age_mean)
            all_masks.append(age_mask)

    # Metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    r2, p = compute_metrics(all_preds, all_targets, all_masks)

    return total_loss / len(loader), r2, p


# --- Main Training ---
def main():
    # Settings
    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]  # list of .h5 paths
    batch_size = 4
    epochs = 10
    lr = 1e-2
    emb_dim = 768
    val_split = 0.2

    # Dataset
    dataset = ECGDataset(file_paths, n_max_per_age=5)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=8)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=8)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGSequenceTransformer(ecg_emb_dim=emb_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        train_loss, train_r2, train_pearson = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_r2, val_pearson = evaluate(model, val_loader, device)

        print(f"Train Loss: {train_loss:.4f} | R²: {train_r2:.4f} | Pearson: {train_pearson:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | R²: {val_r2:.4f} | Pearson: {val_pearson:.4f}")

        # Save model
        torch.save(model.state_dict(), f"checkpoints/transformer_epoch{epoch}.pt")


if __name__ == "__main__":
    main()
