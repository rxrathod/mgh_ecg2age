import threading
import torch
import numpy as np
import h5py
import smart_open
import numcodecs


# -------------------
# Constants
# -------------------
leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
ECG_LENGTH = 5000
ECG_HD5_PATH = 'partners_ecg_rest'


# -------------------
# Utilities
# -------------------
def standardize_by_sample_ecg(ecg):
    return (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-6)

def decompress_data(data_compressed: np.array, dtype: str) -> np.array:
    codec = numcodecs.zstd.Zstd()
    data_decompressed = codec.decode(data_compressed)
    return data_decompressed.decode() if dtype == "str" else np.frombuffer(data_decompressed, dtype)

def safe_get_scalar(grp, name, cast_fn, default=None):
    try:
        if name in grp:
            val = decompress_data(grp[name][()], dtype=grp[name].attrs["dtype"])
            return cast_fn(val)
    except Exception:
        pass
    return default

def age_to_bin(age, bin_size=5, min_age=1, max_age=100):
    # Clamp age to valid range
    age = max(min_age, min(age, max_age))
    bin_idx = (age - min_age) // bin_size
    start = min_age + bin_idx * bin_size
    end = min(start + bin_size - 1, max_age)
    midpoint = 0.5 * (start + end)
    #print(f"binning into idx {bin_idx}")
    return bin_idx, midpoint
# -------------------
# Dataset Class
# -------------------

class SingleECGDataset(torch.utils.data.Dataset):
    def __init__(self, file_paths, mean_age=None, std_age=None, age_binning = True):
        self.file_paths = file_paths
        self.mean_age = mean_age
        self.std_age = std_age
        self.index = []  # Global index: (file_idx, local_idx)
        self.file_cache = {}  # file_idx -> list of (ecg, age, metadata)
        self.lock = threading.Lock()
        self.age_binning = age_binning

        # Prepopulate with one entry per file
        for i in range(len(file_paths)):
            self.index.append((i, 0))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        file_idx, local_idx = self.index[idx]
        path = self.file_paths[file_idx]

        with self.lock:
            if file_idx not in self.file_cache:
                ecg_age_meta_list = []

                try:
                    with smart_open.open(path, "rb") as f:
                        with h5py.File(f, "r") as hd5:
                            if ECG_HD5_PATH not in hd5:
                                raise ValueError("Missing ECG path")

                            for ts in hd5[ECG_HD5_PATH].keys():
                                group_path = f"{ECG_HD5_PATH}/{ts}"
                                grp = hd5[group_path]

                                # --- Age ---
                                age = safe_get_scalar(grp, "patientage", int)
                                if age is None or not (1 <= age <= 100):
                                    continue

                                # --- ECG signal ---
                                if any(f"{group_path}/{ld}" not in hd5 for ld in leads):
                                    continue

                                ecg = np.zeros((ECG_LENGTH, len(leads)), dtype=np.float32)
                                for i, ld in enumerate(leads):
                                    ds = hd5[f"{group_path}/{ld}"]
                                    sig = decompress_data(ds[()], dtype=ds.attrs["dtype"])
                                    interp = np.interp(
                                        np.linspace(0, 1, ECG_LENGTH),
                                        np.linspace(0, 1, sig.shape[0]),
                                        sig
                                    )
                                    ecg[:, i] = standardize_by_sample_ecg(interp)

                                # --- Metadata ---
                                metadata = {
                                    "gender": safe_get_scalar(grp, "gender", str, "Unknown"),
                                    "qrsduration_md": safe_get_scalar(grp, "qrsduration_md", float, np.nan),
                                    "qtcorrected_md": safe_get_scalar(grp, "qtcorrected_md", float, np.nan),
                                    "ventricularrate_md": safe_get_scalar(grp, "ventricularrate_md", float, np.nan),
                                }

                                ecg_age_meta_list.append((ecg, age, metadata))
                except Exception:
                    pass

                if len(ecg_age_meta_list) == 0:
                    return None

                self.file_cache[file_idx] = ecg_age_meta_list

                for j in range(1, len(ecg_age_meta_list)):
                    self.index.append((file_idx, j))

        ecg, age, metadata = self.file_cache[file_idx][local_idx]
        #if self.mean_age is not None and self.std_age is not None:
        #    age = (age - self.mean_age) / self.std_age
        if self.age_binning:
            bin_idx, midpoint = age_to_bin(age, bin_size=20, min_age=1, max_age=100)
            return {
                "ecg": torch.from_numpy(ecg).float(),  # [5000, 12]
                "age": torch.tensor(age, dtype=torch.float32),
                "label": torch.tensor(bin_idx, dtype=torch.long),
                "file_path": path,
                "metadata": metadata,
            }
        return {
                "ecg": torch.from_numpy(ecg).float(),  # [5000, 12]
                "age": torch.tensor(age, dtype=torch.float32),
                "file_path": path,
                "metadata": metadata,
            }


# -------------------
# Collate Function
# -------------------
def ecg_collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    ecgs = torch.stack([b["ecg"] for b in batch])
    ages = torch.stack([b["age"] for b in batch])
    label = torch.stack([b["label"] for b in batch])
    file_paths = [b["file_path"] for b in batch]
    metadata = [b["metadata"] for b in batch]
    return {
        "ecg": ecgs,
        "age": ages,
        "label": label,
        "file_path": file_paths,
        "metadata": metadata,
    }
