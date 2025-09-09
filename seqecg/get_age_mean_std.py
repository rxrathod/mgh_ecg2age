from torch.utils.data import DataLoader
from datasets.ecg_age_mgb_dataset import ECGSequenceDataset
import numpy as np
from tqdm import tqdm

file_paths = [line.strip() for line in open("all_hd5_paths.txt") if line.strip()]
dataset = ECGSequenceDataset(file_paths)

# Set num_workers > 0 to enable multiprocessing
dataloader = DataLoader(
    dataset,
    batch_size=1,
    num_workers=32,         # 👈 parallel loading (adjust based on cores)
    shuffle=False,
    collate_fn=lambda x: x[0],  # unbatch single items directly
    pin_memory=True
)

all_ages = []

for sample in tqdm(dataloader, total=len(dataset), desc="Processing ECGs"):
    if sample is None:
        continue
    all_ages.extend(sample["ages"].tolist())

ages = np.array(all_ages)
mean_age = np.mean(ages)
std_age = np.std(ages)

print(f"\n✅ Mean age: {mean_age:.2f}, Std age: {std_age:.2f}")
