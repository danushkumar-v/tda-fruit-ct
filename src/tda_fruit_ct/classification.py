"""CNN and TPM classification pipelines for browning severity prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


LABEL_MAP = {"low": 0, "medium": 1, "high": 2}
LABEL_NAMES = ["low", "medium", "high"]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AppleDataset(Dataset):
    """Loads .npz apple CT volumes from an explicit list of file paths."""

    def __init__(self, files: list[Path]):
        self.files = files
        if not self.files:
            raise ValueError("No files provided to AppleDataset")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = np.load(self.files[idx], allow_pickle=True)
        # Add channel dim: (64,64,64) -> (1,64,64,64)
        volume = torch.tensor(f["volume"], dtype=torch.float32).unsqueeze(0)
        label = LABEL_MAP[str(f["browning_group"])]
        selected_id = str(f["selected_id"])
        return volume, label, selected_id


def _leak_free_split(
    original_dir: str | Path,
    augmented_dir: str | Path | None,
    test_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    """
    Split original files randomly into train/test, then attach augmented files
    only to training — ensuring no augmented version of a test apple leaks in.
    """
    rng = np.random.default_rng(seed)
    original_files = sorted(Path(original_dir).glob("*.npz"))

    # Basic random split on original files
    indices = rng.permutation(len(original_files)).tolist()
    n_test = max(1, int(len(original_files) * test_ratio))
    test_files = [original_files[i] for i in indices[:n_test]]
    train_files = [original_files[i] for i in indices[n_test:]]

    if augmented_dir is not None:
        # Collect selected_ids of training originals
        train_ids = set()
        for f in train_files:
            d = np.load(f, allow_pickle=True)
            train_ids.add(str(d["selected_id"]))

        # Only attach augmented samples whose source_id is a training original
        for aug_file in sorted(Path(augmented_dir).glob("*.npz")):
            d = np.load(aug_file, allow_pickle=True)
            if str(d["source_id"]) in train_ids:
                train_files.append(aug_file)

    return train_files, test_files


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SmallCNN3D(nn.Module):
    def __init__(self, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2),          # 64³ -> 32³
            nn.Dropout3d(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),          # 32³ -> 16³
            nn.Dropout3d(dropout),
        )
        self.block3 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),          # 16³ -> 8³
            nn.Dropout3d(dropout),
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

def train_cnn(
    original_dir: str | Path,
    augmented_dir: str | Path | None = None,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 4,
    test_ratio: float = 0.2,
    seed: int = 42,
    patience: int = 15,
) -> tuple[SmallCNN3D, DataLoader]:
    train_files, test_files = _leak_free_split(
        original_dir, augmented_dir, test_ratio, seed
    )

    train_set = AppleDataset(train_files)
    test_set = AppleDataset(test_files)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} | {len(train_files)} train / {len(test_files)} test samples")

    model = SmallCNN3D().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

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

        avg_val_loss = val_loss / len(test_loader)

        # Save checkpoint whenever val loss improves
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            marker = " *"
        else:
            epochs_without_improvement += 1
            marker = ""

        print(
            f"Epoch {epoch+1:3d}/{epochs} | "
            f"train loss: {train_loss/len(train_loader):.4f} | "
            f"val loss: {avg_val_loss:.4f}{marker}"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break

    # Restore the best model
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"Restored best model (val loss: {best_val_loss:.4f})")

    return model, test_loader


# ---------------------------------------------------------------------------
# Grouped k-fold cross-validation
# ---------------------------------------------------------------------------

def grouped_cv_cnn(
    original_dir: str | Path,
    augmented_dir: str | Path | None = None,
    n_folds: int = 10,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 4,
    patience: int = 15,
    seed: int = 42,
    output_csv: str | Path | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Grouped k-fold CV matching the paper's evaluation protocol.

    Each fold holds out a disjoint set of physical apples (originals only).
    Augmented copies of a held-out apple are never seen during training for
    that fold — the same guarantee as the paper's grouped leave-one-apple-out.

    n_folds=10 is the practical CNN default (≈20 min on GPU). The paper used
    leave-one-apple-out (n_folds=120) which is feasible for logistic regression
    but not for a CNN trained from scratch per fold.
    """
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    original_files = sorted(Path(original_dir).glob("*.npz"))
    augmented_files = sorted(Path(augmented_dir).glob("*.npz")) if augmented_dir else []

    # Build apple registry: selected_id → (file, browning_group)
    apples = []
    for f in original_files:
        d = np.load(f, allow_pickle=True)
        apples.append({
            "file": f,
            "selected_id": str(d["selected_id"]),
            "group": str(d["browning_group"]),
        })

    # Index augmented files by source_id for fast lookup
    aug_by_source: dict[str, list[Path]] = {}
    for f in augmented_files:
        d = np.load(f, allow_pickle=True)
        src = str(d["source_id"])
        aug_by_source.setdefault(src, []).append(f)

    # Stratified fold assignment: distribute each class round-robin across folds
    # so every fold has a proportional class mix.
    rng = np.random.default_rng(seed)
    by_class: dict[str, list[dict]] = {"low": [], "medium": [], "high": []}
    for apple in apples:
        by_class[apple["group"]].append(apple)
    for cls in by_class:
        rng.shuffle(by_class[cls])

    fold_assignments: list[list[dict]] = [[] for _ in range(n_folds)]
    for cls_apples in by_class.values():
        for i, apple in enumerate(cls_apples):
            fold_assignments[i % n_folds].append(apple)

    # Run CV
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_ids, all_true, all_pred, all_conf = [], [], [], []

    for fold_idx, test_apples in enumerate(fold_assignments):
        test_ids = {a["selected_id"] for a in test_apples}
        train_apples = [a for a in apples if a["selected_id"] not in test_ids]

        # Train files: originals not in test fold + their augmented copies
        train_files = [a["file"] for a in train_apples]
        for a in train_apples:
            train_files.extend(aug_by_source.get(a["selected_id"], []))

        test_files = [a["file"] for a in test_apples]

        n_test_low = sum(1 for a in test_apples if a["group"] == "low")
        n_test_med = sum(1 for a in test_apples if a["group"] == "medium")
        n_test_high = sum(1 for a in test_apples if a["group"] == "high")
        print(
            f"\nFold {fold_idx+1}/{n_folds} | "
            f"train: {len(train_files)} | "
            f"test: {len(test_files)} (low={n_test_low} med={n_test_med} high={n_test_high})"
        )

        train_set = AppleDataset(train_files)
        test_set = AppleDataset(test_files)
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

        model = SmallCNN3D().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        best_val_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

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

            avg_val_loss = val_loss / len(test_loader)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
                marker = " *"
            else:
                epochs_without_improvement += 1
                marker = ""

            print(
                f"  Epoch {epoch+1:3d}/{epochs} | "
                f"train: {train_loss/len(train_loader):.4f} | "
                f"val: {avg_val_loss:.4f}{marker}"
            )

            if epochs_without_improvement >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # Collect predictions on test fold (originals only)
        model.eval()
        with torch.no_grad():
            for volumes, labels, ids in DataLoader(test_set, batch_size=batch_size):
                volumes = volumes.to(device)
                probs = torch.softmax(model(volumes), dim=1)
                preds = probs.argmax(dim=1).cpu().numpy()
                confs = probs.max(dim=1).values.cpu().numpy()
                all_ids.extend(ids)
                all_true.extend(labels.numpy())
                all_pred.extend(preds)
                all_conf.extend(confs)

    # Aggregate across all folds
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

    print(f"\n=== CNN Grouped {n_folds}-fold CV Results ===")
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


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_cnn(
    model: SmallCNN3D,
    test_loader: DataLoader,
    output_csv: str | Path | None = None,
) -> tuple[dict, pd.DataFrame]:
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
