# plot_ecg_evolution_all_leads.py

import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime
import h5py, smart_open

from ecg_ode_dataset import ECGODEPairDataset

# 1) Load dataset and group pairs by file path
file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
dataset = ECGODEPairDataset(file_paths)

path_to_pairs = defaultdict(list)
for path, t0, t1 in dataset.pairs:
    path_to_pairs[path].append((t0, t1))

# 2) Pick a file with ≥2 pairs
selected_path = next(p for p, pairs in path_to_pairs.items() if len(pairs) >= 2)

# 3) Read timestamps and ages, filtering missing
with smart_open.open(selected_path, "rb") as f, h5py.File(f, "r") as hd5:
    raw_ts = list(hd5["partners_ecg_rest"].keys())
    ts_list = sorted(raw_ts, key=lambda ts: datetime.fromisoformat(ts))
    ages = {}
    for ts in ts_list:
        try:
            ages[ts] = float(dataset._load_age(hd5, ts))
        except KeyError:
            pass
ts_list = [ts for ts in ts_list if ts in ages]

# 4) Build forward‐time combos
combos = []
for i in range(len(ts_list)):
    for j in range(i+1, len(ts_list)):
        t0, t1 = ts_list[i], ts_list[j]
        a0, a1 = ages[t0], ages[t1]
        if a1 > a0:
            combos.append((t0, t1, a1 - a0))
combos = sorted(combos, key=lambda x: x[2])
small, large = combos[0], combos[-1]

# 5) Load ECGs
def load_ecg(ts):
    with smart_open.open(selected_path, "rb") as f, h5py.File(f, "r") as hd5:
        return dataset._load_ecg(hd5, ts).numpy()  # [5000,12]

ecg_s0 = load_ecg(small[0])
ecg_s1 = load_ecg(small[1])
ecg_l0 = load_ecg(large[0])
ecg_l1 = load_ecg(large[1])

# 6) Plot all 12 leads in 4×3 grids
leads = list(range(12))
fig, axes = plt.subplots(4, 3, figsize=(15, 10), sharex=True, sharey=True)
fig.suptitle(f"Small Δage = {small[2]:.1f} yrs (top), Large Δage = {large[2]:.1f} yrs (bottom)", fontsize=16)

for idx, ax in enumerate(axes.flatten()):
    ax.plot(ecg_s0[:, idx], color='C0', label='t0 small' if idx==0 else "")
    ax.plot(ecg_s1[:, idx], color='C1', alpha=0.7, label='t1 small' if idx==0 else "")
    ax.set_title(f"Lead {idx+1}")
    ax.grid(True)
# adjust layout for small first, then reuse for large in separate figure
plt.tight_layout(rect=[0, 0.52, 1, 0.95])
plt.savefig("ecg_evolution_small_all_leads.png")
plt.clf()

# Large Δage
fig, axes = plt.subplots(4, 3, figsize=(15, 10), sharex=True, sharey=True)
fig.suptitle(f"Large Δage = {large[2]:.1f} yrs", fontsize=16)
for idx, ax in enumerate(axes.flatten()):
    ax.plot(ecg_l0[:, idx], color='C0', label='t0 large' if idx==0 else "")
    ax.plot(ecg_l1[:, idx], color='C1', alpha=0.7, label='t1 large' if idx==0 else "")
    ax.set_title(f"Lead {idx+1}")
    ax.grid(True)
plt.tight_layout(rect=[0, 0.52, 1, 0.95])
plt.savefig("ecg_evolution_large_all_leads.png")

print("Saved ecg_evolution_small_all_leads.png and ecg_evolution_large_all_leads.png")
