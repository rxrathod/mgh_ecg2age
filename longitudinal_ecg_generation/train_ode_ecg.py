import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

from FNONeuralECG import FNOResNetBlockECG

from ecg_ode_dataset import ECGODEPairDataset  # returns (ecg_t0, age_t0, ecg_t_target, age_t_target)
def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)


def train_epoch(ode, dataloader, optimizer, device):
    ode.train()
    total_loss = 0
    scaler = torch.amp.GradScaler("cuda")

    for ecg_t0, age_t0, ecg_t_target, age_t_target in tqdm(dataloader, desc="Training ODE"):
        ecg_t0 = ecg_t0.to(device)              # [B, 5000, 12]
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()
        age_t_target = age_t_target.to(device).float()

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            ecg_pred = ode(ecg_t0, age_t0, age_t_target)  # [B, 5000, 12]
            loss = nn.functional.smooth_l1_loss(ecg_pred, ecg_t_target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.no_grad()
def validate_epoch(ode, dataloader, device):
    ode.eval()
    total_loss = 0
    all_preds = []
    all_targets = []

    for ecg_t0, age_t0, ecg_t_target, age_t_target in tqdm(dataloader, desc="Validating ODE"):
        ecg_t0 = ecg_t0.to(device)
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()
        age_t_target = age_t_target.to(device).float()

        ecg_pred = ode(ecg_t0, age_t0, age_t_target)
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

    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
    dataset = ECGODEPairDataset(file_paths)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)

    ode = FNOResNetBlockECG(signal_dim=12).to(device)
    optimizer = torch.optim.Adam(ode.parameters(), lr=1e-5)

    for epoch in range(100):
        print(f"Epoch {epoch + 1}")
        train_loss = train_epoch(ode, train_loader, optimizer, device)
        print(f"Average Train Loss: {train_loss:.4f}")

        val_loss, val_r2, val_r = validate_epoch(ode, val_loader, device)
        print(f"Val Loss: {val_loss:.4f} | R²: {val_r2:.4f} | Pearson R: {val_r:.4f}")

    torch.save(ode.state_dict(), "fno_ecg_direct.pt")


if __name__ == "__main__":
    main()
