import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from datasets.age_dataset import ECGSequenceDataset  # Adjust path if needed
from torch.nn.utils.rnn import pad_sequence

# -------------------------------------
# Config
# -------------------------------------
EMBED_DIM = 384
EPOCHS = 10
LR = 1e-3
BATCH_SIZE = 64
MEAN_AGE = 61.21
STD_AGE = 16.30
EMBED_PATH = "age_embedding_from_data.npy"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------
# Model to learn age embeddings
# -------------------------------------
class AgeEmbeddingModel(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(100, embed_dim)  # 0 → 99 maps to ages 1 → 100
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1)
        )

    def forward(self, age_idx):
        emb = self.embedding(age_idx)        # [B, T, D]
        out = self.decoder(emb).squeeze(-1)  # [B, T]
        return out, emb


# -------------------------------------
# Custom collate_fn for padding
# -------------------------------------
def age_collate_fn(batch):
    """
    Pads variable-length age sequences from different patients.
    Each sample in batch is a dict with keys "ages" and "mask".
    """
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    age_seqs = [b["ages"] for b in batch]
    mask_seqs = [b["mask"] for b in batch]

    ages_padded = pad_sequence(age_seqs, batch_first=True)   # [B, T_max]
    masks_padded = pad_sequence(mask_seqs, batch_first=True) # [B, T_max]

    return ages_padded, masks_padded


# -------------------------------------
# Training Loop
# -------------------------------------
def train_embedding_model(file_paths):
    dataset = ECGSequenceDataset(file_paths, mean_age=MEAN_AGE, std_age=STD_AGE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=age_collate_fn, num_workers=16, pin_memory=True)

    model = AgeEmbeddingModel(EMBED_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        num_batches = 0
        max_batches = 100
        pbar = tqdm(loader, desc="Training", total=100)
        for i, batch in enumerate(pbar):
            if i >= max_batches:
                break
            if batch is None:
                continue
            age_tensor, masks = batch  # [B, T], [B, T]

            # Convert normalized ages back to integer bin index [0–99]
            age_denorm = age_tensor * STD_AGE + MEAN_AGE
            age_idx = (age_denorm - 1).clamp(0, 99).long()

            age_tensor = age_tensor.to(DEVICE)     # Normalized target
            age_idx = age_idx.to(DEVICE)
            masks = masks.to(DEVICE)

            pred, _ = model(age_idx)               # [B, T]
            flat_pred = pred[masks]                # [N]
            flat_target = age_tensor[masks]        # [N]

            loss = F.mse_loss(flat_pred, flat_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch}: Loss = {avg_loss:.6f}")

    # Save embedding matrix
    emb_matrix = model.embedding.weight.detach().cpu().numpy()  # [100, D]
    np.save(EMBED_PATH, emb_matrix)
    print(f"✅ Saved learned age embedding to `{EMBED_PATH}`")


# -------------------------------------
# Run
# -------------------------------------
if __name__ == "__main__":
    file_paths = [line.strip() for line in open("all_hd5_paths.txt") if line.strip()]
    train_embedding_model(file_paths)
