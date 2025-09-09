import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

from ecg_ode_dataset import ECGODEPairDataset
from ECGBertEncoder import ECGTransformerEncoder
from train_encoder import ECGPredictionHead
from TCT import TCTModel

class ECGResilientDecoder(nn.Module):
    def __init__(self, latent_dim=768, num_layers=2, nhead=8, ff_dim=1024, patch_size=10, output_dim=12, output_length=5000):
        super().__init__()
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.output_length = output_length

        self.pos_embed = nn.Parameter(torch.randn(1, 512, latent_dim))  # Learnable position encodings

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=nhead,
            dim_feedforward=ff_dim,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.project = nn.Linear(latent_dim, output_dim * patch_size)

    def forward(self, z):
        # z: [B, P, D]
        B, P, D = z.shape
        x = z + self.pos_embed[:, :P]  # Add position embeddings
        x = self.transformer(x)        # [B, P, D]
        x = self.project(x)            # [B, P, output_dim * patch_size]
        x = x.view(B, P * self.patch_size, self.output_dim)  # [B, L, 12]
        x = x[:, :self.output_length, :]
        return x.permute(0, 2, 1)  # [B, 12, L]


def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    return None if len(batch) == 0 else torch.utils.data.dataloader.default_collate(batch)

def train_epoch_tct(model, encoder, decoder, dataloader, optimizer, device):
    encoder.eval()
    model.train()
    decoder.train()
    total_loss = 0
    scaler = torch.amp.GradScaler("cuda")

    for ecg_t1, age_t1, ecg_tn, age_tn in tqdm(dataloader, desc="Training TCT"):
        ecg_t1 = ecg_t1.to(device)
        ecg_tn = ecg_tn.to(device)
        age_t1 = age_t1.to(device).float()
        age_tn = age_tn.to(device).float()

        with torch.no_grad():
            _, z_t1 = encoder(ecg_t1)
            _, z_tn = encoder(ecg_tn)

        B = ecg_tn.shape[0]
        target_patch = ecg_tn.permute(0, 2, 1) #.view(B, -1, 10, 12)

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            z_pred = model.tct(z_t1, model.age_embed(age_tn - age_t1))
            #loss_latent = nn.functional.smooth_l1_loss(z_pred, z_tn)
            cos_sim = nn.functional.cosine_similarity(z_pred, z_tn, dim=-1)  # [B, P]
            sim_loss = 1 - cos_sim.mean()  # scalar
            l1_loss = nn.functional.smooth_l1_loss(z_pred, z_tn)
            loss_latent = l1_loss + 0.1 * sim_loss
            ecg_pred = decoder(z_pred)
            loss_recon = nn.functional.smooth_l1_loss(ecg_pred, target_patch)
            loss = loss_latent + 0.5 * loss_recon

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(dataloader)

@torch.no_grad()
def validate_epoch_tct(model, encoder, decoder, dataloader, device):
    encoder.eval()
    model.eval()
    decoder.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    all_ecg_preds, all_ecg_targets = [], []

    for ecg_t1, age_t1, ecg_tn, age_tn in tqdm(dataloader, desc="Validating TCT"):
        ecg_t1 = ecg_t1.to(device)
        ecg_tn = ecg_tn.to(device)
        age_t1 = age_t1.to(device).float()
        age_tn = age_tn.to(device).float()

        _, z_t1 = encoder(ecg_t1)
        _, z_tn = encoder(ecg_tn)

        B = ecg_tn.shape[0]
        target_patch = ecg_tn.permute(0, 2, 1)

        z_pred = model.tct(z_t1, model.age_embed(age_tn - age_t1))
        #loss_latent = nn.functional.smooth_l1_loss(z_pred, z_tn)
        cos_sim = nn.functional.cosine_similarity(z_pred, z_tn, dim=-1)  # [B, P]
        sim_loss = 1 - cos_sim.mean()  # scalar
        l1_loss = nn.functional.smooth_l1_loss(z_pred, z_tn)
        loss_latent = l1_loss + 0.1 * sim_loss
        ecg_pred = decoder(z_pred)
        loss_recon = nn.functional.smooth_l1_loss(ecg_pred, target_patch)
        loss = loss_latent + 0.5 * loss_recon
        total_loss += loss.item()

        all_preds.append(z_pred.cpu())
        all_targets.append(z_tn.cpu())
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

    #decoder = ECGPredictionHead(embedding_dim=768, patch_size=10, num_leads=12).to(device)
    #decoder.load_state_dict(torch.load("ecg_prediction_head.pt", map_location=device))
    decoder = ECGResilientDecoder()
    decoder.train()

    model = TCTModel(encoder, decoder, latent_dim=768).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
    dataset = ECGODEPairDataset(file_paths)
    print(f"Dataset size: {len(dataset)}")
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)

    for epoch in range(1, 101):
        print(f"\nEpoch {epoch}")
        train_loss = train_epoch_tct(model, encoder, decoder, train_loader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")

        val_loss, latent_r2, latent_r, ecg_r2, ecg_r = validate_epoch_tct(model, encoder, decoder, val_loader, device)
        print(f"Val Loss: {val_loss:.4f} | Latent R²: {latent_r2:.4f} | r: {latent_r:.4f} | ECG R²: {ecg_r2:.4f} | ECG r: {ecg_r:.4f}")

    torch.save(model.state_dict(), "tct_model.pt")
    torch.save(decoder.state_dict(), "tct_decoder_finetuned.pt")

if __name__ == "__main__":
    main()
