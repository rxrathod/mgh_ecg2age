# ecg_pretrain_dataset.py

import torch
import random
from torch.utils.data import Dataset


class ECGPretrainDataset(Dataset):
    def __init__(self, base_dataset, mask_ratio=0.15, mask_token_value=0.0, segment_length=10):
        """
        Args:
            base_dataset (Dataset): ECGDataset returning (ecg_tensor, age_tensor)
            mask_ratio (float): Fraction of time steps to mask
            mask_token_value (float): Value to use for masked regions (e.g., 0.0 or learnable token)
            segment_length (int): Number of contiguous time steps per masked segment
        """
        self.base_dataset = base_dataset
        self.mask_ratio = mask_ratio
        self.mask_token_value = mask_token_value
        self.segment_length = segment_length

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        ecg_tensor = self.base_dataset[idx]  # shape: [5000, 12]
        T, C = ecg_tensor.shape

        # Calculate how many segments to mask
        total_segments = T // self.segment_length
        num_mask = int(self.mask_ratio * total_segments)

        # Choose random start indices for masking
        segment_starts = list(range(0, T - self.segment_length + 1, self.segment_length))
        mask_starts = sorted(random.sample(segment_starts, num_mask))

        # Build mask and masked input
        mask = torch.zeros(T, dtype=torch.bool)
        ecg_input = ecg_tensor.clone()
        for start in mask_starts:
            end = start + self.segment_length
            ecg_input[start:end] = self.mask_token_value
            mask[start:end] = True

        return {
            'ecg_input': ecg_input,       # [5000, 12] with masked segments
            'ecg_target': ecg_tensor,     # original unmasked signal
            'mask': mask,                  # [5000] boolean mask for supervised loss
            #'age' : age_tensor
        }

'''
# test_ecg_pretrain_dataset.py

from ecg_dataset import ECGDataset
#from ecg_pretrain_dataset import ECGPretrainDataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Replace with path to your local HDF5 file(s)
file_paths = ["/Users/rrathod/Documents/longitudinal_ecg_generation/107858.hd5"]

# Step 1: Load base dataset
base_dataset = ECGDataset(file_paths)

# Step 2: Wrap with masking for pretraining
pretrain_dataset = ECGPretrainDataset(base_dataset, mask_ratio=0.15)

# Step 3: Wrap in DataLoader
loader = DataLoader(pretrain_dataset, batch_size=1, shuffle=False)

# Step 4: Iterate and inspect
for batch in loader:
    ecg_input = batch['ecg_input'][0]     # [num_patches, patch_size, 12]
    ecg_target = batch['ecg_target'][0]
    mask = batch['mask'][0]               # [num_patches]

    print("Input shape:", ecg_input.shape)
    print("Target shape:", ecg_target.shape)
    print("Mask shape:", mask.shape)
    print("Masked patches:", mask.sum().item())

    # Optional: visualize a few masked patches
    unmasked = ecg_input[~mask].reshape(-1, 12).detach().cpu()
    masked = ecg_input[mask].reshape(-1, 12).detach().cpu()
    
    plt.figure(figsize=(12, 4))
    for lead in range(12):  # show first 3 leads
        plt.plot(unmasked[:, lead], label=f"Lead {lead+1} (unmasked)", alpha=0.6)
        plt.plot(masked[:, lead], label=f"Lead {lead+1} (masked)", linestyle='--')
    plt.legend()
    plt.title("Masked ECG Input Example")
    plt.tight_layout()
    plt.show()

    break  # just one batch
''' 
