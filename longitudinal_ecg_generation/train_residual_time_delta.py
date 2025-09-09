import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

from ecg_ode_dataset import ECGODEPairDataset

class ECGResidualModel(nn.Module):
    def __init__(self, input_channels=12, ecg_length=5000):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_channels + 1, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, input_channels, kernel_size=7, padding=3)
        )

    def forward(self, ecg, age_diff):
        # ecg: [B, 12, L], age_diff: [B]
        age_embed = age_diff.view(-1, 1, 1).expand(-1, 1, ecg.shape[-1])  # [B, 1, L]
        x = torch.cat([ecg, age_embed], dim=1)  # [B, 13, L]
        delta = self.conv(x)  # [B, 12, L]
        return delta


def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    return None if len(batch) == 0 else torch.utils.data.dataloader.default_collate(batch)


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    criterion = nn.SmoothL1Loss()

    for ecg_t1, age_t1, ecg_tn, age_tn in tqdm(dataloader, desc="Training"):
        ecg_t1 = ecg_t1.permute(0, 2, 1).to(device)  # [B, 12, 5000]
        ecg_tn = ecg_tn.permute(0, 2, 1).to(device)
        age_diff = (age_tn - age_t1).to(device).float()

        optimizer.zero_grad()
        delta_ecg = model(ecg_t1, age_diff)
        ecg_pred = ecg_t1 + delta_ecg
        loss = criterion(ecg_pred, ecg_tn)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.no_grad()
def validate_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    criterion = nn.SmoothL1Loss()

    for ecg_t1, age_t1, ecg_tn, age_tn in tqdm(dataloader, desc="Validating"):
        ecg_t1 = ecg_t1.permute(0, 2, 1).to(device)
        ecg_tn = ecg_tn.permute(0, 2, 1).to(device)
        age_diff = (age_tn - age_t1).to(device).float()

        delta_ecg = model(ecg_t1, age_diff)
        ecg_pred = ecg_t1 + delta_ecg
        loss = criterion(ecg_pred, ecg_tn)
        total_loss += loss.item()

        all_preds.append(ecg_pred.cpu())
        all_targets.append(ecg_tn.cpu())

    ecg_pred_flat = torch.cat(all_preds).reshape(-1).numpy()
    ecg_true_flat = torch.cat(all_targets).reshape(-1).numpy()
    r2 = r2_score(ecg_true_flat, ecg_pred_flat)
    r, _ = pearsonr(ecg_true_flat, ecg_pred_flat)

    return total_loss / len(dataloader), r2, r


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using", device)

    file_paths = [line.strip() for line in open("ecg_file_paths.txt")]
    dataset = ECGODEPairDataset(file_paths)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=8, collate_fn=skip_none_collate)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False, num_workers=8, collate_fn=skip_none_collate)

    model = ECGResidualModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for epoch in range(1, 51):
        print(f"\nEpoch {epoch}")
        train_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")

        val_loss, ecg_r2, ecg_r = validate_epoch(model, val_loader, device)
        print(f"Val Loss: {val_loss:.4f} | ECG R²: {ecg_r2:.4f} | r: {ecg_r:.4f}")

    torch.save(model.state_dict(), "ecg_residual_model.pt")


if __name__ == "__main__":
    main()
