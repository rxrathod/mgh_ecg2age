import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

from ecg_ode_dataset import ECGODEPairDataset

# Model definition
class TimeConditionedECGPredictor(nn.Module):
    def __init__(self, input_dim=12, hidden_dim=128, num_layers=4, nhead=8, ff_dim=512):
        super().__init__()
        self.input_proj = nn.Linear(input_dim + 1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=ff_dim,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, ecg_t1, age_t1, age_tn):
        dt = (age_tn - age_t1).unsqueeze(1).unsqueeze(2)  # [B, 1, 1]
        dt = dt.expand(-1, ecg_t1.size(1), 1)             # [B, 5000, 1]
        x = torch.cat([ecg_t1, dt], dim=-1)               # [B, 5000, 13]
        x = self.input_proj(x)                            # [B, 5000, H]
        x = self.transformer(x)                           # [B, 5000, H]
        out = self.output_proj(x)                         # [B, 5000, 12]
        return out

# Collate
def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    return None if len(batch) == 0 else torch.utils.data.dataloader.default_collate(batch)

# Training
def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    scaler = torch.amp.GradScaler("cuda")

    for ecg_t1, age_t1, ecg_tn, age_tn in tqdm(dataloader, desc="Training"):
        ecg_t1 = ecg_t1.to(device)
        ecg_tn = ecg_tn.to(device)
        age_t1 = age_t1.to(device).float()
        age_tn = age_tn.to(device).float()

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            ecg_pred = model(ecg_t1, age_t1, age_tn)
            loss = nn.functional.smooth_l1_loss(ecg_pred, ecg_tn)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(dataloader)

# Validation
@torch.no_grad()
def validate_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []

    for ecg_t1, age_t1, ecg_tn, age_tn in tqdm(dataloader, desc="Validating"):
        ecg_t1 = ecg_t1.to(device)
        ecg_tn = ecg_tn.to(device)
        age_t1 = age_t1.to(device).float()
        age_tn = age_tn.to(device).float()

        ecg_pred = model(ecg_t1, age_t1, age_tn)
        loss = nn.functional.smooth_l1_loss(ecg_pred, ecg_tn)
        total_loss += loss.item()

        all_preds.append(ecg_pred.cpu())
        all_targets.append(ecg_tn.cpu())

    y_pred = torch.cat(all_preds, dim=0).view(-1).numpy()
    y_true = torch.cat(all_targets, dim=0).view(-1).numpy()
    r2 = r2_score(y_true, y_pred)
    r, _ = pearsonr(y_true, y_pred)
    return total_loss / len(dataloader), r2, r

# Main script
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = TimeConditionedECGPredictor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
    dataset = ECGODEPairDataset(file_paths)
    print(f"Dataset size: {len(dataset)}")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)

    for epoch in range(1, 51):
        print(f"\nEpoch {epoch}")
        train_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")

        val_loss, ecg_r2, ecg_r = validate_epoch(model, val_loader, device)
        print(f"Val Loss: {val_loss:.4f} | ECG R²: {ecg_r2:.4f} | ECG r: {ecg_r:.4f}")

    torch.save(model.state_dict(), "direct_tct_ecg_model.pt")

if __name__ == "__main__":
    main()
