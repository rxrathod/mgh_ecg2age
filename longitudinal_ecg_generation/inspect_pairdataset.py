from ecg_ode_dataset import ECGODEPairDataset

# Load dataset
file_paths = [line.strip() for line in open("ecg_file_paths.txt") if line.strip()]
dataset = ECGODEPairDataset(file_paths)

# Print 10 samples
print(f"Dataset size: {len(dataset)}\n")
for i in range(10):
    ecg_t0, age0, ecg_t1, age1 = dataset[i]
    print(f"Sample {i}")
    print(f"  Age t0: {age0:.2f}, Age t1: {age1:.2f}")
    print(f"  ECG t0 shape: {ecg_t0.shape}, ECG t1 shape: {ecg_t1.shape}")
    print(f"  t0 mean: {ecg_t0.mean():.4f}, std: {ecg_t0.std():.4f}")
    print(f"  t1 mean: {ecg_t1.mean():.4f}, std: {ecg_t1.std():.4f}")
    print("-" * 50)

