import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr

from datasets.single_ecg_age_dataset import SingleECGDataset, ecg_collate_fn
from models.CrossAttentionModel import ECGAgeTranslator #, GuidedAgeLoss

MEAN_AGE = 56.646779586449625 # 61.21
STD_AGE = 13.226902511089573 # 16.30

#criterion = GuidedAgeLoss(alpha=0.2, beta=0.1, gamma=0.2, huber_beta=1.0, sigma_years=3.0)

def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=50,
    lr=1e-4,
    weight_decay=1e-4,
    output_dir="checkpoints",
    log_dir="runs/ecg_age",
    device="cuda",
    patience=20,
):

    #os.makedirs(output_dir, exist_ok=True)
    max_batches = 100
    #writer = SummaryWriter(log_dir=log_dir)
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    criterion = nn.SmoothL1Loss(beta=1.0)  # Huber loss
    #criterion = nn.L1Loss()
    #criterion = GuidedAgeLoss(alpha=0.2, beta=0.1, gamma=0.2, huber_beta=1.0, sigma_years=3.0)

    best_val_loss = float("inf")
    epochs_no_improve = 0

    checkpoint_path = os.path.join(output_dir, "best_model_384_filterpass.pt")
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            # fallback if it's a plain state_dict (not a dict with metadata)
            model.load_state_dict(checkpoint)
    else:
        print(f"Checkpoint not found at {checkpoint_path}")

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_losses = []
        train_preds, train_targets = [], []
        pbar = tqdm(train_loader, desc="Training", total=max_batches)
        for i, batch in enumerate(pbar):
            if i >= max_batches:
                break
        #for batch in tqdm(train_loader, desc=f"Epoch {epoch} [Train]"):
            ecgs = batch["ecg"].to(device)
            ages = batch["age"].to(device)
            #metadata = batch["metadata"]
            optimizer.zero_grad()
            preds = model(ecgs)
            #preds, aux = model(ecgs, metadata=None, return_aux=True)
            #loss, parts = criterion(model, preds, ages, aux)
            loss = criterion(preds, ages)
            
            #loss = loss_huber + 0.2 * loss_corr
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_preds.append(preds.detach().cpu().numpy())
            train_targets.append(ages.detach().cpu().numpy())

            
        train_loss = np.mean(train_losses)
        train_preds = np.concatenate(train_preds)
        train_targets = np.concatenate(train_targets)

        r2 = r2_score(train_targets, train_preds)
        p = pearsonr(train_targets, train_preds)[0]

        train_preds = train_preds * STD_AGE + MEAN_AGE
        train_targets = train_targets * STD_AGE + MEAN_AGE

        mae = mean_absolute_error(train_targets, train_preds)
        rmse = mean_squared_error(train_targets, train_preds)
        
        print(f"Epoch {epoch} Training : Train Loss={train_loss:.4f}, R2={r2:.4f}, PearsonR = {p:.4f}, MAE={mae:.2f}, RMSE={rmse:.2f}")

        model.eval()
        val_losses, val_preds, val_targets = [], [], []
        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Evaluating", total=max_batches)
            for i, batch in enumerate(pbar):
                if i >= max_batches:
                    break
            #for batch in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
                ecgs = batch["ecg"].to(device)
                ages = batch["age"].to(device)

                #preds, aux = model(ecgs, metadata=None, return_aux=True)
                #loss, parts = criterion(model, preds, ages, aux)
                #metadata = batch["metadata"]
                preds = model(ecgs)
                loss = criterion(preds, ages)
                #loss_huber = huber_loss_fn(preds, ages)  # age in same scale as pred
                #loss_corr  = negative_pearson_loss(preds, ages)
                
                #loss = loss_huber + 0.2 * loss_corr

                val_losses.append(loss.item())
                val_preds.append(preds.cpu().numpy())
                val_targets.append(ages.cpu().numpy())

        val_loss = np.mean(val_losses)
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)

        

        r2 = r2_score(val_targets, val_preds)
        p = pearsonr(val_targets, val_preds)[0]

        val_preds = val_preds * STD_AGE + MEAN_AGE
        val_targets = val_targets * STD_AGE + MEAN_AGE

        mae = mean_absolute_error(val_targets, val_preds)
        rmse = mean_squared_error(val_targets, val_preds)
        print(f"Epoch {epoch} Evaluation : Val Loss={val_loss:.4f}, R2={r2:.4f}, PearsonR = {p:.4f}, MAE={mae:.2f}, RMSE={rmse:.2f}")
        #writer.add_scalar("Loss/train", train_loss, epoch)
        #writer.add_scalar("Loss/val", val_loss, epoch)
        #writer.add_scalar("Metrics/R2", r2, epoch)
        #writer.add_scalar("Metrics/MAE", mae, epoch)
        #writer.add_scalar("Metrics/RMSE", rmse, epoch)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model_384_filterpass.pt"))
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Early stopping triggered")
                break

    #writer.close()


# --- Config ---
file_paths = [line.strip() for line in open("healthy_mrns.txt") if line.strip()]
print(f"Length of file paths is {len(file_paths)}")

batch_size = 8
epochs = 500
lr = 1e-4
emb_dim = 384
val_split = 0.2
num_workers = 8
mean_age= 56.646779586449625 #61.21
std_age=13.226902511089573 # 16.30



# --- Dataset & Split ---
dataset = SingleECGDataset(file_paths, mean_age=mean_age, std_age=std_age)
val_size = int(len(dataset) * val_split)
train_size = len(dataset) - val_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=ecg_collate_fn)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=ecg_collate_fn)

# --- Model ---
model = ECGAgeTranslator(
    input_dim=12,
    hidden_dim=emb_dim,
    num_layers=4,
    num_heads=8,
    patch_size=8,
    dropout=0.2
)

# --- Train ---
train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=epochs,
    lr=lr,
    weight_decay=1e-4,
    output_dir="checkpoints",
    log_dir="runs/ecg_age",
    device="cuda" if torch.cuda.is_available() else "cpu",
    patience=100
)
