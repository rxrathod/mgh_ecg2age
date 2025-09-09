# train_encoder.py
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt

from ecg_dataset import ECGDataset
from ecg_pretrain_dataset import ECGPretrainDataset
from ECGBertEncoder import ECGTransformerEncoder

import gcsfs

def masked_huber_loss(pred, target, mask, delta=1.0):
    masked_pred = pred[mask]
    masked_target = target[mask]
    return nn.functional.smooth_l1_loss(masked_pred, masked_target)

class ECGPredictionHead(nn.Module):
    def __init__(self, embedding_dim=768, patch_size=10, num_leads=12):
        super().__init__()
        self.patch_size = patch_size
        self.num_leads = num_leads
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, patch_size * num_leads)
        )

    def forward(self, x):
        B, P, D = x.shape
        x = self.mlp(x)
        x = x.view(B, P, self.patch_size, self.num_leads)
        return x

def visualize_reconstruction(input_tensor, target_tensor, mask_tensor, epoch):
    input_np = input_tensor.detach().cpu().numpy()
    target_np = target_tensor.detach().cpu().numpy()
    mask_np = mask_tensor.detach().cpu().numpy()

    # Show 3 leads over a short window (first 3 patches)
    for lead in range(3):
        plt.figure(figsize=(10, 3))
        plt.plot(target_np[:30, lead], label='Target', alpha=0.7)
        plt.plot(input_np[:30, lead], label='Reconstructed', linestyle='--')
        plt.title(f"Lead {lead+1} - Epoch {epoch}")
        plt.legend()
        plt.tight_layout()
        plt.show()

def train_encoder_epoch(encoder, head, dataloader, optimizer, scheduler, device, epoch):
    encoder.train()
    head.train()
    total_loss = 0

    for batch in tqdm(dataloader, desc="Pretraining Encoder (BERT-style)"):
        ecg_input = batch['ecg_input'].to(device)       # [B, 5000, 12]
        ecg_target = batch['ecg_target'].to(device)     # [B, 5000, 12]
        mask = batch['mask'].to(device)                 # [B, 5000]

        optimizer.zero_grad()

        _, token_embeddings = encoder(ecg_input)        # [B, 500, D]
        recon = head(token_embeddings)                  # [B, 500, 10, 12]

        patch_size = 10
        unpatched_target = ecg_target.view(ecg_target.size(0), -1, patch_size, 12)
        unpatched_mask = mask.view(mask.size(0), -1, patch_size).any(dim=-1)

        loss = masked_huber_loss(recon, unpatched_target, unpatched_mask)
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch completed. Average Loss: {avg_loss:.4f}")

    # Visualize one batch
    '''
    with torch.no_grad():
        visualize_reconstruction(
            recon[0].view(-1, 12),
            unpatched_target[0].view(-1, 12),
            unpatched_mask[0].view(-1),
            epoch
        )
    '''

    return avg_loss

@torch.no_grad()
def validate_encoder(encoder, head, dataloader, device, epoch):
    encoder.eval()
    head.eval()
    total_loss = 0

    for batch in dataloader:
        ecg_input = batch['ecg_input'].to(device)
        ecg_target = batch['ecg_target'].to(device)
        mask = batch['mask'].to(device)

        _, token_embeddings = encoder(ecg_input)
        recon = head(token_embeddings)

        patch_size = 10
        unpatched_target = ecg_target.view(ecg_target.size(0), -1, patch_size, 12)
        unpatched_mask = mask.view(mask.size(0), -1, patch_size).any(dim=-1)

        loss = masked_huber_loss(recon, unpatched_target, unpatched_mask)
        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"[Validation] Epoch {epoch + 1}: Loss = {avg_loss:.4f}")
    return avg_loss


def load_file_paths(txt_file):
    with open(txt_file, 'r') as f:
        file_paths = [line.strip() for line in f if line.strip()]
    return file_paths

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    file_paths = load_file_paths("ecg_file_paths.txt")
    print(len(file_paths))
    base_dataset = ECGDataset(file_paths)

    val_split = int(0.1 * len(base_dataset))
    train_set, val_set = random_split(base_dataset, [len(base_dataset) - val_split, val_split])
    train_dataset = ECGPretrainDataset(train_set)
    val_dataset = ECGPretrainDataset(val_set)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768).to(device)
    prediction_head = ECGPredictionHead(embedding_dim=768, patch_size=10, num_leads=12).to(device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(prediction_head.parameters()), lr=1e-4)

    num_epochs = 100
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / float(max(1, warmup_steps))
        return max(0.0, (total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}")
        loss = train_encoder_epoch(encoder, prediction_head, train_loader, optimizer, scheduler, device, epoch)
        val_loss = validate_encoder(encoder, prediction_head, val_loader, device, epoch)

    torch.save(encoder.state_dict(), "ecg_encoder_pretrained.pt")
    torch.save(prediction_head.state_dict(), "ecg_prediction_head.pt")

if __name__ == '__main__':
    main()
