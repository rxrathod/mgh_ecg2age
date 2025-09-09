# ecg_ode_dataset.py

import torch
from torch.utils.data import Dataset
import h5py
import smart_open
import numpy as np
import numcodecs
import os
import random

ECG_LENGTH = 5000
ECG_HD5_PATH = 'partners_ecg_rest'
LEADS = [
    'I', 'II', 'III', 'aVR', 'aVL', 'aVF',
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6'
]

def decompress_data(data_compressed: np.array, dtype: str) -> np.array:
    codec = numcodecs.zstd.Zstd()
    data_decompressed = codec.decode(data_compressed)
    if dtype == "str":
        return data_decompressed.decode()
    else:
        return np.frombuffer(data_decompressed, dtype)

def standardize_by_sample_ecg(ecg):
    return (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-6)

class ECGODEPairDataset(Dataset):
    def __init__(self, file_paths):
        """
        Prepares (ecg_t0, t0, ecg_t_target, t_target) pairs from files.
        Skips files with <2 timestamps or missing age.
        Ensures t0 != t1 to avoid ODE errors.
        """
        self.pairs = []  # list of (path, t0_key, t1_key)
        for path in file_paths:
            try:
                with smart_open.open(path, 'rb') as f:
                    with h5py.File(f, 'r') as hd5:
                        timestamps = list(hd5[ECG_HD5_PATH].keys())
                        if len(timestamps) < 2:
                            continue
                        sorted_ts = sorted(timestamps)
                        for i in range(len(sorted_ts)):
                            for j in range(i + 1, len(sorted_ts)):
                                ts0 = sorted_ts[i]
                                ts1 = sorted_ts[j]
                                try:
                                    age0 = self._load_age(hd5, ts0)
                                    age1 = self._load_age(hd5, ts1)
                                    if age0 != age1:
                                        self.pairs.append((path, ts0, ts1))
                                except KeyError:
                                    continue  # skip missing age
            except Exception as e:
                print(f"Failed to process {path}: {e}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path, ts0, ts1 = self.pairs[idx]
        with smart_open.open(path, 'rb') as f:
            with h5py.File(f, 'r') as hd5:
                ecg0 = self._load_ecg(hd5, ts0)
                ecg1 = self._load_ecg(hd5, ts1)
                age0 = self._load_age(hd5, ts0)
                age1 = self._load_age(hd5, ts1)

        return ecg0, age0, ecg1, age1

    def _load_ecg(self, hd5, ts):
        ecg_matrix = np.zeros((ECG_LENGTH, len(LEADS)), dtype=np.float32)
        for k, lead in enumerate(LEADS):
            path = f"{ECG_HD5_PATH}/{ts}/{lead}"
            ds = hd5[path]
            signal = decompress_data(ds[()], dtype=ds.attrs["dtype"])
            interpolated = np.interp(
                np.linspace(0, 1, ECG_LENGTH),
                np.linspace(0, 1, signal.shape[0]),
                signal
            )
            ecg_matrix[:, k] = standardize_by_sample_ecg(interpolated)
        return torch.tensor(ecg_matrix, dtype=torch.float32)

    def _load_age(self, hd5, ts):
        group = hd5[f"{ECG_HD5_PATH}/{ts}"]
        age_bytes = group['patientage'][()]
        age_dtype = group['patientage'].attrs["dtype"]
        return float(decompress_data(age_bytes, age_dtype))
