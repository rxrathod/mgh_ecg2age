import numpy as np
import numcodecs
from torch.utils.data import Dataset, DataLoader
import torch
import h5py
import smart_open
from collections import defaultdict

leads = [
    'I', 'II', 'III', 'aVR', 'aVL', 'aVF',
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6'
]

ECG_LENGTH = 5000
ECG_HD5_PATH = 'partners_ecg_rest'
NUM_AGE_BINS = 100  # Ages 1 to 100
N_MAX = 100           # Max number of ECGs per age bin (adjust as needed)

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
    def __init__(self, file_paths, n_max_per_age = N_MAX):
        """
        Args:
            file_paths (List[str]): list of GCS or local paths to .h5 files
        """
        self.file_paths = file_paths
        self.n_max = n_max_per_age

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        ecg_buckets = defaultdict(list)

        with smart_open.open(path, 'rb') as f:
            with h5py.File(f, 'r') as hd5:
                timestamp_keys = list(hd5[ECG_HD5_PATH].keys())
                for timestamp in timestamp_keys:
                    group_path = f"{ECG_HD5_PATH}/{timestamp}"
                    group = hd5[group_path]

                    # ✅ Check for patientage first
                    if 'patientage' not in group:
                        continue  # Skip if age is missing

                    try:
                        age_bytes = group['patientage'][()]
                        age_dtype = group['patientage'].attrs["dtype"]
                        age = int(decompress_data(age_bytes, age_dtype))
                        print(f"age is {age}")
                        if not (1 <= age <= NUM_AGE_BINS):
                            continue  # Skip if age is out of valid range
                    except Exception as e:
                        #print(f"Skipping ECG at {path} timestamp {timestamp} due to age parse error: {e}")
                        continue

                    # ✅ Only now load ECG leads
                    paths = [f"{group_path}/{lead}" for lead in leads]
                    if any(p not in hd5 for p in paths):
                        continue  # Skip if any lead is missing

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

                    ecg_buckets[age - 1].append(ecg_matrix)  # age-1 → 0-based bin index
                ecg_counts = [len(ecg_buckets[i]) for i in range(NUM_AGE_BINS)]
                print("Non-empty bins:", sum(c > 0 for c in ecg_counts))

        # Format output tensors
        ecg_tensor = torch.zeros((NUM_AGE_BINS, self.n_max, ECG_LENGTH, len(leads)), dtype=torch.float32)
        age_mask = torch.zeros((NUM_AGE_BINS, self.n_max), dtype=torch.bool)
        age_values = torch.zeros((NUM_AGE_BINS, self.n_max), dtype=torch.float32)

        for age_bin in range(NUM_AGE_BINS):
            ecgs = ecg_buckets.get(age_bin, [])
            for i, ecg in enumerate(ecgs[:self.n_max]):
                ecg_tensor[age_bin, i] = torch.tensor(ecg, dtype=torch.float32)
                age_mask[age_bin, i] = True
                age_values[age_bin, i] = float(age_bin + 1)

        return {
            "ecg_tensor": ecg_tensor,       # [100, N_max, 5000, 12]
            "age_mask": age_mask,           # [100, N_max]
            "age_values": age_values,        # [100, N_max]
            "file_path": path
        }

class ECGSequenceDataset(Dataset):
    def __init__(self, file_paths, mean_age= None, std_age= None):
        """
        Args:
            file_paths (List[str]): GCS or local .h5 file paths — one per patient
        """
        self.file_paths = file_paths
        self.mean_age = mean_age
        self.std_age = std_age

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        ecg_list = []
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

                    leads_missing = any(f"{group_path}/{lead}" not in hd5 for lead in leads)
                    if leads_missing:
                        continue

                    ecg = np.zeros((ECG_LENGTH, len(leads)), dtype=np.float32)
                    for i, lead in enumerate(leads):
                        ds = hd5[f"{group_path}/{lead}"]
                        signal = decompress_data(ds[()], dtype=ds.attrs["dtype"])
                        interpolated = np.interp(
                            np.linspace(0, 1, ECG_LENGTH),
                            np.linspace(0, 1, signal.shape[0]),
                            signal
                        )
                        ecg[:, i] = standardize_by_sample_ecg(interpolated)

                    ecg_list.append(ecg)
                    age_list.append(age)

        if len(ecg_list) == 0:
            return None
            #raise ValueError(f"No valid ECGs in {path}")

        # Sort by age
        sorted_pairs = sorted(zip(age_list, ecg_list), key=lambda x: x[0])  # sort by age
        age_list, ecg_list = zip(*sorted_pairs)
        
        '''
        target_age = age_list[-1]
        valid_ecgs, valid_ages = [], []
        for ecg, age in zip(ecg_list, age_list):
            if target_age - age >= 1.0:
                valid_ecgs.append(ecg)
                valid_ages.append(age)

        # If not enough data with required gap, skip patient
        if len(valid_ecgs) == 0:
            return None

        # Append the final ECG as a valid target too
        valid_ecgs.append(ecg_list[-1])
        valid_ages.append(age_list[-1])
        '''
        T = len(ecg_list)
        ecgs = torch.tensor(np.stack(ecg_list), dtype=torch.float32)  # [T, 5000, 12]
        ages = torch.tensor(age_list, dtype=torch.float32)
        if self.mean_age is not None and self.std_age is not None:
            ages = (ages - self.mean_age) / self.std_age              # Normalize            # [T]
        mask = torch.ones(len(ages), dtype=torch.bool)

        return {
            "ecgs": ecgs,     # [T, 5000, 12]
            "ages": ages,     # [T]
            "mask": mask,      # [T]
            "file_path": path
        }
'''
from torch.utils.data import DataLoader

file_paths = ['/Users/rrathod/Documents/ecg2age/datasets/1703225.hd5']
dataset = ECGDataset(file_paths, n_max_per_age=5)
loader = DataLoader(dataset, batch_size=10, shuffle=True)

batch = next(iter(loader))
print(batch["ecg_tensor"].shape)   # [2, 100, 5, 5000, 12]
print(batch["age_mask"].shape)     # [2, 100, 5]
print(batch["age_values"].shape)

'''