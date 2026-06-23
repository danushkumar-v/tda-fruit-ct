from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


LABEL_MAP = {"low": 0, "medium": 1, "high": 2}
LABEL_NAMES = ["low", "medium", "high"]


class AppleDataset(Dataset):
    def __init__(self, files: list[Path]):
        self.files = files
        if not self.files:
            raise ValueError("No files provided to AppleDataset")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = np.load(self.files[idx], allow_pickle=True)
        volume = torch.tensor(f["volume"], dtype=torch.float32).unsqueeze(0)
        label = LABEL_MAP[str(f["browning_group"])]
        selected_id = str(f["selected_id"])
        return volume, label, selected_id


def _leak_free_split(original_dir, augmented_dir, test_ratio, seed):
    rng = np.random.default_rng(seed)
    original_files = sorted(Path(original_dir).glob("*.npz"))

    indices = rng.permutation(len(original_files)).tolist()
    n_test = max(1, int(len(original_files) * test_ratio))
    test_files = [original_files[i] for i in indices[:n_test]]
    train_files = [original_files[i] for i in indices[n_test:]]

    if augmented_dir is not None:
        train_ids = set()
        for f in train_files:
            d = np.load(f, allow_pickle=True)
            train_ids.add(str(d["selected_id"]))

        for aug_file in sorted(Path(augmented_dir).glob("*.npz")):
            d = np.load(aug_file, allow_pickle=True)
            if str(d["source_id"]) in train_ids:
                train_files.append(aug_file)

    return train_files, test_files


class SmallCNN3D(nn.Module):
    def __init__(self, num_classes=3, dropout=0.3):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Dropout3d(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Dropout3d(dropout),
        )
        self.block3 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Dropout3d(dropout),
        )
        self.global_avg_pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def _train_one_fold(train_files, test_files, device, epochs, lr, batch_size, patience):
    train_loader = DataLoader(AppleDataset(train_files), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(AppleDataset(test_files), batch_size=batch_size, shuffle=False)

    model = SmallCNN3D().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    for _ in range(epochs):
        model.train()
        for volumes, labels, _ in train_loader:
            volumes, labels = volumes.to(device), labels.to(device)
            optimizer.zero_grad()
            criterion(model(volumes), labels).backward()
            optimizer.step()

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
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, test_loader


def train_cnn(
    original_dir,
    augmented_dir=None,
    epochs=100,
    lr=1e-3,
    batch_size=4,
    test_ratio=0.2,
    seed=42,
    patience=15,
):
    train_files, test_files = _leak_free_split(original_dir, augmented_dir, test_ratio, seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, test_loader = _train_one_fold(train_files, test_files, device, epochs, lr, batch_size, patience)
    return model, test_loader


def grouped_cv_cnn(
    original_dir,
    augmented_dir=None,
    n_folds=10,
    epochs=100,
    lr=1e-3,
    batch_size=4,
    patience=15,
    seed=42,
    output_csv=None,
):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    original_files = sorted(Path(original_dir).glob("*.npz"))
    augmented_files = sorted(Path(augmented_dir).glob("*.npz")) if augmented_dir else []

    apples = []
    for f in original_files:
        d = np.load(f, allow_pickle=True)
        apples.append({"file": f, "selected_id": str(d["selected_id"]), "group": str(d["browning_group"])})

    aug_by_source = {}
    for f in augmented_files:
        d = np.load(f, allow_pickle=True)
        src = str(d["source_id"])
        aug_by_source.setdefault(src, []).append(f)

    rng = np.random.default_rng(seed)
    by_class = {"low": [], "medium": [], "high": []}
    for apple in apples:
        by_class[apple["group"]].append(apple)
    for cls in by_class:
        rng.shuffle(by_class[cls])

    fold_assignments = [[] for _ in range(n_folds)]
    for cls_apples in by_class.values():
        for i, apple in enumerate(cls_apples):
            fold_assignments[i % n_folds].append(apple)
    fold_assignments = [f for f in fold_assignments if f]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_ids, all_true, all_pred, all_conf = [], [], [], []

    # Resume from existing CSV if present
    completed_ids = set()
    if output_csv is not None and Path(output_csv).exists():
        existing = pd.read_csv(output_csv)
        completed_ids = set(existing["selected_id"].tolist())
        all_ids = existing["selected_id"].tolist()
        all_true = [LABEL_MAP[l] for l in existing["true_label"]]
        all_pred = [LABEL_MAP[l] for l in existing["predicted_label"]]
        all_conf = existing["confidence"].tolist()
        print(f"Resuming: {len(completed_ids)} apples already done")

    for fold_idx, test_apples in enumerate(fold_assignments):
        test_ids = {a["selected_id"] for a in test_apples}
        if test_ids.issubset(completed_ids):
            continue

        train_apples = [a for a in apples if a["selected_id"] not in test_ids]

        train_files = [a["file"] for a in train_apples]
        for a in train_apples:
            train_files.extend(aug_by_source.get(a["selected_id"], []))
        test_files = [a["file"] for a in test_apples]
        for a in test_apples:
            test_files.extend(aug_by_source.get(a["selected_id"], []))

        print(f"Fold {fold_idx + 1}/{len(fold_assignments)}")
        model, _ = _train_one_fold(train_files, test_files, device, epochs, lr, batch_size, patience)

        model.eval()
        with torch.no_grad():
            for volumes, labels, ids in DataLoader(AppleDataset(test_files), batch_size=batch_size):
                volumes = volumes.to(device)
                probs = torch.softmax(model(volumes), dim=1)
                preds = probs.argmax(dim=1).cpu().numpy()
                confs = probs.max(dim=1).values.cpu().numpy()
                all_ids.extend(ids)
                all_true.extend(labels.numpy())
                all_pred.extend(preds)
                all_conf.extend(confs)

        if output_csv is not None:
            Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "selected_id": all_ids,
                "true_label": [LABEL_NAMES[i] for i in all_true],
                "predicted_label": [LABEL_NAMES[i] for i in all_pred],
                "confidence": all_conf,
            }).to_csv(output_csv, index=False)

    true_names = [LABEL_NAMES[i] for i in all_true]
    pred_names = [LABEL_NAMES[i] for i in all_pred]

    accuracy = accuracy_score(all_true, all_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(all_true, all_pred, average="macro", zero_division=0)

    metrics = {"accuracy": accuracy, "precision_macro": precision, "recall_macro": recall, "f1_macro": f1}

    print(f"accuracy: {accuracy:.4f}, f1: {f1:.4f}")

    results_df = pd.DataFrame({
        "selected_id": all_ids,
        "true_label": true_names,
        "predicted_label": pred_names,
        "confidence": all_conf,
    })

    if output_csv is not None:
        results_df.to_csv(output_csv, index=False)

    return metrics, results_df


if __name__ == "__main__":
    grouped_cv_cnn(
        original_dir="data/tda_apple_ct_group_dataset/processed_64",
        augmented_dir="data/augmented/processed_64",
        n_folds=120,
        output_csv="results/results_cnn_loao.csv",
    )


def evaluate_cnn(model, test_loader, output_csv=None):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    device = next(model.parameters()).device
    model.eval()

    all_ids, all_true, all_pred, all_conf = [], [], [], []

    with torch.no_grad():
        for volumes, labels, ids in test_loader:
            volumes = volumes.to(device)
            probs = torch.softmax(model(volumes), dim=1)
            preds = probs.argmax(dim=1).cpu().numpy()
            confs = probs.max(dim=1).values.cpu().numpy()
            all_ids.extend(ids)
            all_true.extend(labels.numpy())
            all_pred.extend(preds)
            all_conf.extend(confs)

    true_names = [LABEL_NAMES[i] for i in all_true]
    pred_names = [LABEL_NAMES[i] for i in all_pred]

    accuracy = accuracy_score(all_true, all_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(all_true, all_pred, average="macro", zero_division=0)

    metrics = {"accuracy": accuracy, "precision_macro": precision, "recall_macro": recall, "f1_macro": f1}

    print(f"accuracy: {accuracy:.4f}, f1: {f1:.4f}")

    results_df = pd.DataFrame({
        "selected_id": all_ids,
        "true_label": true_names,
        "predicted_label": pred_names,
        "confidence": all_conf,
    })

    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_csv, index=False)

    return metrics, results_df
