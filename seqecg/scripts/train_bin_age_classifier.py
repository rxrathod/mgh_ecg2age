import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score
import numpy as np
from tqdm import tqdm
from datasets.single_ecg_age_dataset import SingleECGDataset, ecg_collate_fn
import torch.nn.functional as F


# -------------------
# Model (from earlier)
# -------------------
class ECGClassifier(nn.Module):
    def __init__(self, num_classes, input_channels=12):
        super().__init__()
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm1d(64)

        self.layer1 = self._make_block(64, 128, stride=2)
        self.layer2 = self._make_block(128, 256, stride=2)
        self.layer3 = self._make_block(256, 512, stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_block(self, in_ch, out_ch, stride):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # x: [B, 5000, 12] → permute to [B, C, L]
        x = x.permute(0, 2, 1)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x).squeeze(-1)
        return self.fc(x)

# ---- DenseNet-121 (1D) components ----
class _DenseLayer1d(nn.Module):
    def __init__(self, num_input_features, growth_rate, bn_size, drop_rate):
        super().__init__()
        self.norm1 = nn.BatchNorm1d(num_input_features)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv1d(num_input_features, bn_size * growth_rate,
                               kernel_size=1, stride=1, bias=False)
        self.norm2 = nn.BatchNorm1d(bn_size * growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(bn_size * growth_rate, growth_rate,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.drop_rate = drop_rate

    def forward(self, x):
        new_features = self.conv1(self.relu1(self.norm1(x)))
        new_features = self.conv2(self.relu2(self.norm2(new_features)))
        if self.drop_rate > 0.0:
            new_features = F.dropout(new_features, p=self.drop_rate, training=self.training)
        return torch.cat([x, new_features], dim=1)


class _DenseBlock1d(nn.Module):
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate, drop_rate):
        super().__init__()
        layers = []
        num_feats = num_input_features
        for _ in range(num_layers):
            layer = _DenseLayer1d(num_feats, growth_rate, bn_size, drop_rate)
            layers.append(layer)
            num_feats += growth_rate
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class _Transition1d(nn.Module):
    def __init__(self, num_input_features, num_output_features):
        super().__init__()
        self.norm = nn.BatchNorm1d(num_input_features)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv1d(num_input_features, num_output_features,
                              kernel_size=1, stride=1, bias=False)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)  # downsample by 2

    def forward(self, x):
        x = self.conv(self.relu(self.norm(x)))
        x = self.pool(x)
        return x


# ---- DenseNet-121 (1D) for ECG ----
class ECGDenseNet121(nn.Module):
    """
    Input:  [B, 5000, 12]  (time, leads)
    Output: logits [B, num_classes]
    """
    def __init__(self, num_classes, input_channels=12,
                 growth_rate=32, block_config=(6, 12, 24, 16),
                 num_init_features=64, bn_size=4, drop_rate=0.0):
        super().__init__()

        # Stem: Conv7x1, stride 2  ->  pool
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, num_init_features,
                      kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(num_init_features),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )

        # Dense blocks + transitions
        num_features = num_init_features
        blocks = []
        for i, num_layers in enumerate(block_config):
            block = _DenseBlock1d(num_layers, num_features, bn_size, growth_rate, drop_rate)
            blocks.append(block)
            num_features = num_features + num_layers * growth_rate
            if i != len(block_config) - 1:
                # compression 0.5 like DenseNet-121
                out_features = num_features // 2
                trans = _Transition1d(num_features, out_features)
                blocks.append(trans)
                num_features = out_features

        self.dense = nn.Sequential(*blocks)

        # Final norm
        self.norm_final = nn.BatchNorm1d(num_features)

        # Classifier
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        # x: [B, T, C] -> [B, C, T]
        x = x.permute(0, 2, 1)
        x = self.features(x)
        x = self.dense(x)
        x = self.norm_final(x)
        x = F.relu(x, inplace=True)
        x = self.avgpool(x).squeeze(-1)
        return self.fc(x)
    
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(labels, preds, probs, topk=(1, 3)):
    metrics = {}

    # Top-1 accuracy
    metrics["accuracy"] = accuracy_score(labels, preds)

    # Top-k accuracy
    for k in topk:
        topk_preds = np.argsort(probs, axis=1)[:, -k:]
        topk_correct = sum([labels[i] in topk_preds[i] for i in range(len(labels))])
        metrics[f"top{k}_accuracy"] = topk_correct / len(labels)

    # Macro F1
    metrics["f1_macro"] = f1_score(labels, preds, average="macro")

    return metrics
# -------------------
# Training loop
# -------------------
def train_model(model, train_loader, val_loader, num_epochs, device, lr=1e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.to(device)

    for epoch in range(1, num_epochs + 1):
        # ---- Training ----\
        max_batches = 100
        model.train()
        train_loss = 0.0
        all_preds, all_labels = [], []
        pbar = tqdm(train_loader, desc="Training", total=max_batches)
        for i, batch in enumerate(pbar):
            if i >= max_batches:
                break
            ecg = batch["ecg"].to(device)          # [B, 5000, 12]
            labels = batch["label"].to(device)     # [B]

            optimizer.zero_grad()
            outputs = model(ecg)                   # [B, num_classes]
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * ecg.size(0)
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        train_loss /= len(train_loader.dataset)
        train_acc = accuracy_score(all_labels, all_preds)

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        val_preds, val_labels = [], []
        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Evaluating", total=max_batches)
            for i, batch in enumerate(pbar):
                if i >= max_batches:
                    break
                ecg = batch["ecg"].to(device)
                labels = batch["label"].to(device)

                outputs = model(ecg)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * ecg.size(0)
                val_preds.extend(outputs.argmax(1).cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(val_labels, val_preds)

        print(f"Epoch {epoch}: "
              f"Train Loss {train_loss:.4f} | Train Acc {train_acc:.4f} "
              f"|| Val Loss {val_loss:.4f} | Val Acc {val_acc:.4f}")


# -------------------
# Example usage
# -------------------
if __name__ == "__main__":
    # Assuming you already built your dataset to return {"ecg", "label"}
    batch_size = 8
    epochs = 500
    lr = 1e-4
    emb_dim = 384
    val_split = 0.2
    num_workers = 8
    mean_age= 56.646779586449625 #61.21
    std_age=13.226902511089573 # 16.30


    file_paths = [line.strip() for line in open("healthy_mrns.txt") if line.strip()]
    dataset = SingleECGDataset(file_paths, mean_age=mean_age, std_age=std_age)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=ecg_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=ecg_collate_fn)


    num_classes = 20  # e.g., 5-year bins for ages 1–100 → 20 bins
    #model = ECGClassifier(num_classes=num_classes)
    model = ECGDenseNet121(num_classes=num_classes, input_channels=12, drop_rate=0.1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_model(model, train_loader, val_loader, num_epochs=20, device=device, lr=1e-4)
