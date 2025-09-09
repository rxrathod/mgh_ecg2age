import torch
import torch.nn as nn
from ECGBertEncoder import ECGTransformerEncoder
from NeuralODE import NeuralODEBlock
from ecg_ode_dataset import ECGODEPairDataset
from train_encoder import ECGPredictionHead
from FNONeuralODE import FNOResNetBlock
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import r2_score
from scipy.stats import pearsonr


def skip_none_collate(batch):
    batch = [x for x in batch if x is not None]
    return torch.utils.data.dataloader.default_collate(batch) if batch else None

@torch.no_grad()
def inference_ecg(ecg, t0, t, encoder, ode, decoder):
    # ecg: [B, 5000, 12]
    _, z_t0_tokens = encoder(ecg)            # [B, P, D]
    z_t = ode(z_t0_tokens, t0, t)            # [B, P, D]
    ecg_t = decoder(z_t)                     # [B, P, 10, 12]
    return ecg_t

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load models
    encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768).to(device)
    encoder.load_state_dict(torch.load("ecg_encoder_pretrained.pt", map_location=device))
    encoder.eval()

    ode = FNOResNetBlock(latent_dim=768).to(device) # NeuralODEBlock(latent_dim=768, hidden_dim=128, solver = 'euler').to(device)
    ode.load_state_dict(torch.load("FNO_neural_ode_trained_100_epochs.pt", map_location=device)) #"neural_ode_trained.pt", map_location=device))
    ode.eval()

    decoder = ECGPredictionHead(embedding_dim=768, patch_size=10, num_leads=12).to(device)
    decoder.load_state_dict(torch.load("ecg_prediction_head.pt", map_location=device))
    decoder.eval()

    # Dataset
    file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
    print("Length of file paths", len(file_paths))
    ode_dataset = ECGODEPairDataset(file_paths)
    print(f"Total samples in dataset: {len(ode_dataset)}")

    ode_loader = DataLoader(ode_dataset, batch_size=8, shuffle=False, collate_fn=skip_none_collate, num_workers=8, pin_memory=True)

    total_loss = 0
    num_batches = 0

    all_preds = []
    all_targets = []

    for batch in tqdm(ode_loader, desc="Evaluating ODE"):
        if batch is None:
            continue
        ecg_t0, age_t0, ecg_t_target, age_t_target = batch

        ecg_t0 = ecg_t0.to(device)                   # [B, 5000, 12]
        ecg_t_target = ecg_t_target.to(device)
        age_t0 = age_t0.to(device).float()           # [B]
        age_t_target = age_t_target.to(device).float()

        pred_ecg = inference_ecg(ecg_t0, age_t0, age_t_target, encoder, ode, decoder)

        # Reshape ecg_t_target to match pred shape
        B, _, _, _ = pred_ecg.shape
        target_patch = ecg_t_target.view(B, -1, 10, 12)

        loss = nn.functional.smooth_l1_loss(pred_ecg, target_patch)
        total_loss += loss.item()
        num_batches += 1

        # Collect predictions and targets
        all_preds.append(pred_ecg.detach().cpu())
        all_targets.append(target_patch.detach().cpu())

    
    # Flatten predictions and targets into 1D arrays
    y_pred = torch.cat(all_preds, dim=0).view(-1).numpy()
    y_true = torch.cat(all_targets, dim=0).view(-1).numpy()

    # Compute overall R² and Pearson R
    r2 = r2_score(y_true, y_pred)
    pearson_r, _ = pearsonr(y_true, y_pred)

    print(f"\nNum batches: {num_batches}")
    print(f"Average Loss: {total_loss / num_batches:.4f}")
    print(f"R²: {r2:.4f}")
    print(f"Pearson R: {pearson_r:.4f}")

    #print(f"Average Loss: {total_loss / num_batches:.4f}")
    return total_loss / num_batches

if __name__ == "__main__":
    main()
