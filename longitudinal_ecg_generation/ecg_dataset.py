# ecg_dataset.py

import torch
from torch.utils.data import Dataset
import h5py
import smart_open
import numpy as np
import numcodecs
import itertools

leads = [
    'I', 'II', 'III', 'aVR', 'aVL', 'aVF',
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6'
]

ECG_LENGTH = 5000
ECG_HD5_PATH = 'partners_ecg_rest'


def standardize_by_sample_ecg(ecg):
    return (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-6)


def decompress_data(data_compressed: np.array, dtype: str) -> np.array:
    codec = numcodecs.zstd.Zstd()
    data_decompressed = codec.decode(data_compressed)
    if dtype == "str":
        return data_decompressed.decode()
    else:
        return np.frombuffer(data_decompressed, dtype)


class ECGDataset(Dataset):
    def __init__(self, file_paths):
        """
        Args:
            file_paths (List[str]): list of GCS or local paths to .h5 files
        """
        self.sample_index = []  # list of tuples (file_path, timestamp_key)
        for path in file_paths:
            try:
                with smart_open.open(path, 'rb') as f:
                    with h5py.File(f, 'r') as hd5:
                        timestamp_keys = list(hd5[ECG_HD5_PATH].keys())
                        self.sample_index.extend([(path, ts) for ts in timestamp_keys])
            except Exception as e:
                print(f"Skipping file due to error: {path} - {e}")

    def __len__(self):
        return len(self.sample_index)

    def __getitem__(self, idx):
        path, timestamp = self.sample_index[idx]
        with smart_open.open(path, 'rb') as f:
            with h5py.File(f, 'r') as hd5:
                paths = [f"{ECG_HD5_PATH}/{timestamp}/{lead}" for lead in leads]
                if any(p not in hd5 for p in paths):
                    raise ValueError(f"Missing one or more leads at timestamp '{timestamp}' in file '{path}'")

                ecg_matrix = np.zeros((ECG_LENGTH, len(leads)), dtype=np.float32)
                for k, p in enumerate(paths):
                    ds = hd5[p]
                    signal = decompress_data(ds[()], dtype=ds.attrs["dtype"])
                    interpolated = np.interp(
                        np.linspace(0, 1, ECG_LENGTH),
                        np.linspace(0, 1, signal.shape[0]),
                        signal
                    )
                    ecg_matrix[:, k] = standardize_by_sample_ecg(interpolated)

                group = hd5[f"{ECG_HD5_PATH}/{timestamp}"]
                # age_bytes = group['patientage'][()]
                # age_dtype = group['patientage'].attrs["dtype"]
                # age = float(decompress_data(age_bytes, age_dtype))

        ecg_tensor = torch.tensor(ecg_matrix, dtype=torch.float32)
        # age_tensor = torch.tensor(age, dtype=torch.float32)
        return ecg_tensor #, age_tensor
    

'''
from ecg_dataset import ECGDataset
from torch.utils.data import DataLoader

# Replace this with the path to your local .h5 file
local_file = "/Users/rrathod/Documents/longitudinal_ecg_generation/107858.hd5"

# Initialize dataset with local file path
dataset = ECGDataset([local_file])

# Optionally wrap in a DataLoader
dataloader = DataLoader(dataset, batch_size=8, shuffle=False)

# Iterate over a few samples
for ecg_tensor, age_tensor in dataloader:
    print("ECG shape:", ecg_tensor.shape)  # Should be [1, 5000, 12]
    print("Age:", age_tensor)
    #break  # Just test the first one
'''
