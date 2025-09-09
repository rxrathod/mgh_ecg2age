import torch
import torch.nn.functional as F
import h5py
import numcodecs
import numpy as np
from models.TransformerEncoder import ECGTransformerEncoder
from models.TemporalEncoder import ECGAgePredictionModel
import smart_open


# ----------------------------
# Config
# ----------------------------
MODEL_PATH = "checkpoints/TCT_epoch_100_9.pt"
H5_PATH = "gs://mgb-ecg/ecg_bwh_hd5s_updated/ecg_bwh_hd5s/10000172.hd5"  # 👈 Change this
MEAN_AGE = 61.21
STD_AGE = 16.30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
ECG_LENGTH = 5000
ECG_HD5_PATH = 'partners_ecg_rest'

# ----------------------------
# Load ECG Sample
# ----------------------------
def decompress_data(data_compressed: np.array, dtype: str) -> np.array:
    codec = numcodecs.zstd.Zstd()
    data_decompressed = codec.decode(data_compressed)
    if dtype == "str":
        return data_decompressed.decode()
    else:
        return np.frombuffer(data_decompressed, dtype)

def standardize_by_sample_ecg(ecg):
    return (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-6)

def load_ecgs_from_file(h5_path):
    ecgs = []
    ages = []

    with smart_open.open(h5_path, 'rb') as raw_file:
        with h5py.File(raw_file, 'r') as hd5:
            for timestamp in hd5[ECG_HD5_PATH]:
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

                ecg = np.zeros((ECG_LENGTH, len(LEADS)), dtype=np.float32)
                for i, lead in enumerate(LEADS):
                    ds = hd5[f"{group_path}/{lead}"]
                    signal = decompress_data(ds[()], dtype=ds.attrs["dtype"])
                    interpolated = np.interp(
                        np.linspace(0, 1, ECG_LENGTH),
                        np.linspace(0, 1, signal.shape[0]),
                        signal
                    )
                    ecg[:, i] = standardize_by_sample_ecg(interpolated)

                ecgs.append(ecg)
                ages.append(age)

    if not ecgs:
        raise ValueError("No valid ECGs found in file.")

    ecg_tensor = torch.tensor(np.stack(ecgs), dtype=torch.float32)  # [T, 5000, 12]
    age_tensor = torch.tensor(ages, dtype=torch.float32)            # [T]
    print(f"ecg and age shapes are {ecg_tensor.shape} and {age_tensor.shape}")
    return ecg_tensor, age_tensor


    # Return as tensors
    ecg_tensor = torch.tensor(np.stack(ecgs), dtype=torch.float32)  # [T, 5000, 12]
    age_tensor = torch.tensor(ages, dtype=torch.float32)            # [T]
    return ecg_tensor, age_tensor


# ----------------------------
# Load Model
# ----------------------------
def load_model():
    emb_dim = 384  # Match your training setup
    ecg_encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=emb_dim)
    model = ECGAgePredictionModel(ecg_encoder, d_model=emb_dim)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    return model.to(DEVICE).eval()

# ----------------------------
# Run Inference
# ----------------------------
def predict(model, ecg_tensor, age_tensor):
    """
    ecg_tensor: [T, 5000, 12]
    age_tensor: [T]
    """
    T = ecg_tensor.shape[0]
    ecg_tensor = ecg_tensor.unsqueeze(0)                             # [1, T, 5000, 12]
    age_norm = ((age_tensor - MEAN_AGE) / STD_AGE).unsqueeze(0)     # [1, T]
    mask = torch.ones((1, T), dtype=torch.bool)                     # [1, T]

    ecg_tensor = ecg_tensor.to(DEVICE)
    age_norm = age_norm.to(DEVICE)
    mask = mask.to(DEVICE)

    with torch.no_grad():
        pred_norm = model(ecg_tensor, age_norm, mask)  # [1, T]
        pred = pred_norm * STD_AGE + MEAN_AGE
        return pred.squeeze(0).cpu(), age_tensor       # [T], [T]

# ----------------------------
# Run
# ----------------------------
if __name__ == "__main__":
    ecgs, true_ages = load_ecgs_from_file(H5_PATH)
    model = load_model()
    pred_ages, true_ages = predict(model, ecgs, true_ages)

    for i, (true_age, pred_age) in enumerate(zip(true_ages, pred_ages)):
        print(f"ECG {i+1}: True Age = {true_age.item():.1f}, Predicted Age = {pred_age.item():.1f}")

