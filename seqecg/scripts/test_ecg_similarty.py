import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import pearsonr
import numpy as np
from models.TransformerEncoder import ECGTransformerEncoder
from datasets.single_ecg_age_dataset import SingleECGDataset

MEAN_AGE = 61.21
STD_AGE = 16.30


def test_similarity_prediction(encoder, dataset, device, top_k=5, subset_size=100):
    encoder = encoder.to(device).eval()

    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    stored_embs, stored_ages = [], []
    
    print(f"Collecting {subset_size} embeddings...")
    with torch.no_grad():
        for batch in loader:
            ecg = batch["ecg"].to(device)        # [B, 5000, 12]
            age = batch["age"].cpu()             # [B]
            ecg = ecg.permute(0, 2, 1)           # [B, 12, 5000] if needed
            emb, *_ = encoder(ecg)             # [B, D]
            emb = emb.cpu()
            stored_embs.append(emb)
            stored_ages.append(age)

            if len(torch.cat(stored_ages)) >= subset_size:
                break

    all_embs = torch.cat(stored_embs)[:subset_size]   # [N, D]
    all_ages = torch.cat(stored_ages)[:subset_size]   # [N]

    print(f"Testing similarity search on {top_k=}")

    preds, targets = [], []
    for i in range(50):  # Try on 50 random samples
        query_emb = all_embs[i].unsqueeze(0)          # [1, D]
        similarities = F.cosine_similarity(query_emb, all_embs)  # [N]
        topk = torch.topk(similarities, top_k + 1)    # +1 to skip self
        top_indices = topk.indices[1:]                # Skip index 0 (itself)
        pred_age = all_ages[top_indices].mean().item()
        true_age = all_ages[i].item()
        similar_ages = all_ages[top_indices].tolist()

        pred_age_denorm = pred_age * STD_AGE + MEAN_AGE
        true_age_denorm = true_age * STD_AGE + MEAN_AGE
        similar_ages_denorm = [(a * STD_AGE + MEAN_AGE) for a in similar_ages]

        print(f"[{i}] Query Age: {true_age_denorm:.2f} | Nearest Ages: {[round(a, 2) for a in similar_ages_denorm]} | Predicted Age: {pred_age_denorm:.2f}")
        
        preds.append(pred_age)
        targets.append(all_ages[i].item())

    preds = np.array(preds)
    targets = np.array(targets)

    
    r2 = r2_score(targets, preds)
    p = pearsonr(targets, preds)[0]
    mae = mean_absolute_error(targets, preds)
    print(f"Similarity-based prediction: MAE={mae:.2f}, R2={r2:.4f}, Pearson={p:.4f}")


file_paths = [line.strip() for line in open("all_hd5_paths.txt") if line.strip()]
mean_age=61.21
std_age=16.30

subset_file_paths = file_paths[:100]
dataset = SingleECGDataset(subset_file_paths, mean_age=61.21, std_age=16.30)

# Define encoder (untrained)
encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=384)

# Run similarity test
test_similarity_prediction(encoder, dataset, device="cuda", top_k=5, subset_size=50)