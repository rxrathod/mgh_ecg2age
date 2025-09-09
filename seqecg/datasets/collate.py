import torch
from torch.nn.utils.rnn import pad_sequence

def ecg_collate_fn(batch):
    """
    Collate function to pad ECG sequences from multiple patients.

    Args:
        batch: List of samples, each a dict with keys:
            - "ecgs": [T, 5000, 12]
            - "ages": [T]
            - "mask": [T]

    Returns:
        A dict with keys:
            - "ecgs":  [B, T_max, 5000, 12]
            - "ages":  [B, T_max]
            - "mask":  [B, T_max]
    """
    batch = [sample for sample in batch if sample is not None]
    if len(batch) == 0:
        return None  # Entire batch is invalid
    ecgs_list = [sample['ecgs'] for sample in batch]     # list of [T_i, 5000, 12]
    ages_list = [sample['ages'] for sample in batch]     # list of [T_i]
    masks_list = [sample['mask'] for sample in batch]    # list of [T_i]
    file_path = [sample['file_path'] for sample in batch]  # 👈 Collect file name

    # Pad along T dimension (sequence length)
    ecgs_padded = pad_sequence(ecgs_list, batch_first=True)   # [B, T_max, 5000, 12]
    ages_padded = pad_sequence(ages_list, batch_first=True)   # [B, T_max]
    masks_padded = pad_sequence(masks_list, batch_first=True) # [B, T_max]

    return {
        "ecgs": ecgs_padded,
        "ages": ages_padded,
        "mask": masks_padded,
        "file_path": file_path  # Return file paths
    }
