"""CNN and TPM classification pipelines for browning severity prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset


LABEL_MAP = {"low": 0, "medium": 1, "high": 2}
LABEL_NAMES = ["low", "medium", "high"]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AppleDataset(Dataset):
    def __init__(self, data_dir: str | Path):
        self.files = sorted(Path(data_dir).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found in {data_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = np.load(self.files[idx], allow_pickle=True)
        # Add channel dim: (64,64,64) -> (1,64,64,64)
        volume = torch.tensor(f["volume"], dtype=torch.float32).unsqueeze(0)
        label = LABEL_MAP[str(f["browning_group"])]
        selected_id = str(f["selected_id"])
        return volume, label, selected_id


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SmallCNN3D(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2),          # 64³ -> 32³
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),          # 32³ -> 16³
        )
        self.block3 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),          # 16³ -> 8³
        )
        self.global_avg_pool = nn.AdaptiveAvgPool3d(1)  # -> (batch, 64, 1, 1, 1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _stratified_split(dataset: AppleDataset, test_ratio: float, seed: int):
    """Split indices so each class is proportionally represented in test set."""
    from collections import defaultdict
    rng = np.random.default_rng(seed)

    class_indices = defaultdict(list)
    for i in range(len(dataset)):
        _, label, _ = dataset[i]
        class_indices[label].append(i)

    train_idx, test_idx = [], []
    for label, indices in class_indices.items():
        indices = rng.permutation(indices).tolist()
        n_test = max(1, int(len(indices) * test_ratio))
        test_idx.extend(indices[:n_test])
        train_idx.extend(indices[n_test:])

    return train_idx, test_idx


def train_cnn(
    data_dir: str | Path,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 4,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[SmallCNN3D, DataLoader]:
    dataset = AppleDataset(data_dir)
    train_idx, test_idx = _stratified_split(dataset, test_ratio, seed)

    train_set = Subset(dataset, train_idx)
    test_set = Subset(dataset, test_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # Compute class weights to counteract imbalance
    labels = [LABEL_MAP[str(np.load(dataset.files[i], allow_pickle=True)["browning_group"])]
              for i in train_idx]
    counts = np.bincount(labels, minlength=3).astype(float)
    weights = torch.tensor(1.0 / np.where(counts > 0, counts, 1.0), dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} | {len(train_idx)} train / {len(test_idx)} test samples")
    print(f"Class counts (train) — low: {int(counts[0])}, medium: {int(counts[1])}, high: {int(counts[2])}")

    model = SmallCNN3D().to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for volumes, labels, _ in train_loader:
            volumes, labels = volumes.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(volumes), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for volumes, labels, _ in test_loader:
                volumes, labels = volumes.to(device), labels.to(device)
                val_loss += criterion(model(volumes), labels).item()

        print(
            f"Epoch {epoch+1:3d}/{epochs} | "
            f"train loss: {train_loss/len(train_loader):.4f} | "
            f"val loss:   {val_loss/len(test_loader):.4f}"
        )

    return model, test_loader


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_cnn(
    model: SmallCNN3D,
    test_loader: DataLoader,
    output_csv: str | Path | None = None,
) -> dict:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    device = next(model.parameters()).device
    model.eval()

    all_ids, all_true, all_pred, all_conf = [], [], [], []

    with torch.no_grad():
        for volumes, labels, ids in test_loader:
            volumes = volumes.to(device)
            logits = model(volumes)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1).cpu().numpy()
            confs = probs.max(dim=1).values.cpu().numpy()

            all_ids.extend(ids)
            all_true.extend(labels.numpy())
            all_pred.extend(preds)
            all_conf.extend(confs)

    true_names = [LABEL_NAMES[i] for i in all_true]
    pred_names = [LABEL_NAMES[i] for i in all_pred]

    accuracy = accuracy_score(all_true, all_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_true, all_pred, average="macro", zero_division=0
    )

    metrics = {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }

    print("\n=== CNN Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    results_df = pd.DataFrame({
        "selected_id": all_ids,
        "true_label": true_names,
        "predicted_label": pred_names,
        "confidence": all_conf,
    })

    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_csv, index=False)
        print(f"  Saved predictions to {output_csv}")

    return metrics, results_df
