import numpy as np
import numcodecs
from torch.utils.data import Dataset, DataLoader
import torch
import h5py
import smart_open
from collections import defaultdict


ECG_LENGTH = 5000
ECG_HD5_PATH = 'partners_ecg_rest'
NUM_AGE_BINS = 100  # Ages 1 to 100
N_MAX = 100           # Max number of ECGs per age bin (adjust as needed)


def decompress_data(data_compressed: np.array, dtype: str) -> np.array:
    codec = numcodecs.zstd.Zstd()
    data_decompressed = codec.decode(data_compressed)
    if dtype == "str":
        return data_decompressed.decode()
    else:
        return np.frombuffer(data_decompressed, dtype)
    

class ECGSequenceDataset(Dataset):
    def __init__(self, file_paths, mean_age=None, std_age=None):
        self.file_paths = file_paths
        self.mean_age = mean_age
        self.std_age = std_age

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        age_list = []

        with smart_open.open(path, 'rb') as f:
            with h5py.File(f, 'r') as hd5:
                for timestamp in hd5[ECG_HD5_PATH].keys():
                    group_path = f"{ECG_HD5_PATH}/{timestamp}"
                    group = hd5[group_path]

                    if 'patientage' not in group:
                        continue

                    try:
                        age_bytes = group['patientage'][()]
                        age_dtype = group['patientage'].attrs["dtype"]
                        age = int(decompress_data(age_bytes, age_dtype))
                        if not (1 <= age <= 100):
                            continue
                    except Exception:
                        continue

                    age_list.append(age)

        if len(age_list) == 0:
            return None

        age_list = sorted(age_list)
        ages = torch.tensor(age_list, dtype=torch.float32)
        if self.mean_age is not None and self.std_age is not None:
            ages = (ages - self.mean_age) / self.std_age
        mask = torch.ones(len(ages), dtype=torch.bool)

        return {
            "ages": ages,     # [T]
            "mask": mask      # [T]
        }

'''
from torch.utils.data import DataLoader

file_paths = ['/Users/rrathod/Documents/ecg2age/datasets/1703225.hd5']
dataset = ECGSequenceDataset(file_paths, mean_age=61.21, std_age=16.30)
loader = DataLoader(dataset, batch_size=10, shuffle=True)

batch = next(iter(loader))
print(batch["ages"].shape)   # [2, 100, 5, 5000, 12]
'''

