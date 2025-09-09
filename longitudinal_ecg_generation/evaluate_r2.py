# evaluate_r2.py

import torch
from torch.utils.data import DataLoader, random_split
import numpy as np
from sklearn.metrics import r2_score

from ecg_dataset import ECGDataset
from ecg_pretrain_dataset import ECGPretrainDataset
from ECGBertEncoder import ECGTransformerEncoder
from train_encoder import ECGPredictionHead, load_file_paths

def evaluate_r2_on_half(file_txt, encoder_ckpt, head_ckpt, batch_size=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset and take 50%
    file_paths = load_file_paths(file_txt)
    full_dataset = ECGDataset(file_paths)
    half_len = len(full_dataset)
    eval_set, _ = random_split(full_dataset, [half_len, len(full_dataset) - half_len])
    eval_dataset = ECGPretrainDataset(eval_set)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    # Load model
    encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768).to(device)
    head = ECGPredictionHead(embedding_dim=768, patch_size=10, num_leads=12).to(device)
    encoder.load_state_dict(torch.load(encoder_ckpt, map_location=device))
    head.load_state_dict(torch.load(head_ckpt, map_location=device))
    encoder.eval()
    head.eval()

    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in eval_loader:
            ecg_input = batch['ecg_input'].to(device)
            ecg_target = batch['ecg_target'].to(device)
            mask = batch['mask'].to(device)

            _, token_embeddings = encoder(ecg_input)
            recon = head(token_embeddings)  # [B, 500, 10, 12]

            patch_size = 10
            unpatched_target = ecg_target.view(ecg_target.size(0), -1, patch_size, 12)
            unpatched_mask = mask.view(mask.size(0), -1, patch_size).any(dim=-1)

            pred_masked = recon[unpatched_mask].detach().cpu().numpy()
            target_masked = unpatched_target[unpatched_mask].detach().cpu().numpy()

            all_preds.append(pred_masked)
            all_targets.append(target_masked)

    y_pred = np.concatenate(all_preds).flatten()
    y_true = np.concatenate(all_targets).flatten()
    r2 = r2_score(y_true, y_pred)
    print(f"R² score on 50% of data: {r2:.4f}")

if __name__ == "__main__":
    evaluate_r2_on_half(
        file_txt="file_paths_101_150.txt",
        encoder_ckpt="ecg_encoder_pretrained.pt",
        head_ckpt="ecg_prediction_head.pt"
    )
