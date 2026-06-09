"""Generate a class-balanced, augmented copy of the apple-CT dataset.

Reads the processed 64^3 volumes (from the unzipped dataset), and for the
minority browning *groups* synthesises topology-preserving augmented volumes
until every group matches the majority group's count.  Output mirrors the
original dataset layout so the two can be used together:

    data/augmented/
        processed_64/   <- augmented volumes (.npz), clearly tagged "_aug"
        previews/       <- 3-panel mid-slice PNG previews (same style as source)
        metadata/
            augmented_apples.csv
            augmentation_log.json
        README.md       <- written separately

Only augmented samples live here; combine with the 109 originals from each
class to obtain the balanced training set.  CPU-only; no GPU needed.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tda_fruit_ct.augmentation import augment_volume

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "interim" / "apple_ct_64"
SRC_PROCESSED = SRC_DIR / "processed_64"
OUT_DIR = ROOT / "data" / "augmented"
OUT_PROCESSED = OUT_DIR / "processed_64"
OUT_PREVIEWS = OUT_DIR / "previews"
OUT_METADATA = OUT_DIR / "metadata"

SEED = 1234
RESOLUTION = 64


def save_preview(volume: np.ndarray, title: str, path: Path) -> None:
    """3-panel axial/coronal/sagittal mid-slice preview (matches source style)."""
    z, y, x = (s // 2 for s in volume.shape)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for ax, sl, name in zip(
        axes,
        [volume[z, :, :], volume[:, y, :], volume[:, :, x]],
        ["axial", "coronal", "sagittal"],
    ):
        ax.imshow(sl, cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(SRC_DIR / "metadata" / "selected_apples.csv")

    # Group sizes and target (match the majority group).
    group_counts = df["browning_group"].value_counts().to_dict()
    target = max(group_counts.values())
    print("Original group counts:", group_counts)
    print(f"Target per group     : {target}")

    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUT_PREVIEWS.mkdir(parents=True, exist_ok=True)
    OUT_METADATA.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    records: list[dict] = []
    log: list[dict] = []
    t_start = time.time()

    for group, count in group_counts.items():
        n_needed = target - count
        if n_needed <= 0:
            print(f"[{group}] already at {count}; no augmentation needed.")
            continue

        sources = df[df["browning_group"] == group].reset_index(drop=True)
        print(f"[{group}] {count} -> {target}: generating {n_needed} augmented "
              f"from {len(sources)} source apples")

        # Round-robin over source apples so none is over-replicated.
        per_source = defaultdict(int)
        for i in range(n_needed):
            src = sources.iloc[i % len(sources)]
            src_id = src["selected_id"]
            per_source[src_id] += 1
            k = per_source[src_id]

            data = np.load(SRC_PROCESSED / f"{src_id}_{RESOLUTION}.npz")
            volume = data["volume"].astype(np.float32)

            aug, params = augment_volume(volume, rng)

            aug_id = f"{src_id}_aug{k:02d}"
            npz_path = OUT_PROCESSED / f"{aug_id}_{RESOLUTION}.npz"
            np.savez_compressed(
                npz_path,
                volume=aug,
                selected_id=aug_id,
                source_id=src_id,
                is_augmented=True,
                apple_id_raw=src["apple_id_raw"],
                browning_score=src["browning_score"],
                browning_group=group,
                original_shape=data["original_shape"] if "original_shape" in data else aug.shape,
                processed_shape=aug.shape,
                augmentation="flip+rotation+elastic+intensity",
            )

            title = f"{aug_id}, score {src['browning_score']} [AUGMENTED]"
            save_preview(aug, title, OUT_PREVIEWS / f"{aug_id}_preview.png")

            records.append({
                "selected_id": aug_id,
                "source_id": src_id,
                "apple_id_raw": src["apple_id_raw"],
                "browning_score": src["browning_score"],
                "browning_group": group,
                "is_augmented": True,
            })
            log.append({"selected_id": aug_id, "source_id": src_id, **params})

            if (i + 1) % 20 == 0:
                print(f"    {i + 1}/{n_needed} done")

    # Write metadata
    aug_df = pd.DataFrame(records)
    aug_df.to_csv(OUT_METADATA / "augmented_apples.csv", index=False)
    (OUT_METADATA / "augmentation_log.json").write_text(json.dumps(log, indent=2, default=str))

    elapsed = time.time() - t_start
    print(f"\nGenerated {len(records)} augmented volumes in {elapsed:.1f}s")

    # Report final balance (originals + augmented)
    print("\nFinal balance (originals + augmented):")
    final = df["browning_group"].value_counts().to_dict()
    for g in final:
        final[g] += int((aug_df["browning_group"] == g).sum()) if len(aug_df) else 0
    for g, c in final.items():
        print(f"  {g}: {c}")


if __name__ == "__main__":
    main()
