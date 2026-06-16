"""Generate low-browning augmented CT volumes to match the existing augmented set.

The existing TdaAppleCTAug64/augmented folder contains augmented medium/high
samples only. This script creates one augmented sample for each original
low-browning apple so downstream TDA comparisons do not mix original lows with
augmented medium/high volumes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates, rotate


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "tda_apple_ct_all_apples_64"
SOURCE_DATA_DIR = SOURCE_DIR / "processed_64"
SOURCE_METADATA = SOURCE_DIR / "metadata" / "selected_apples.csv"
OUT_DIR = ROOT / "TdaAppleCTAug64" / "low_augmented"
OUT_DATA_DIR = OUT_DIR / "processed_64"
OUT_METADATA_DIR = OUT_DIR / "metadata"


def scalar_from_npz(value):
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
    return arr.tolist()


def random_flip(volume: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[int]]:
    axes = [axis for axis in range(3) if rng.random() < 0.5]
    if axes:
        volume = np.flip(volume, axis=tuple(axes))
    return volume, axes


def random_rotation(volume: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[float]]:
    angles = rng.uniform(-25.0, 25.0, size=3)
    for angle, axes in zip(angles, [(1, 2), (0, 2), (0, 1)]):
        volume = rotate(
            volume,
            angle=float(angle),
            axes=axes,
            reshape=False,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
    return volume.astype(np.float32), [float(angle) for angle in angles]


def elastic_deform(
    volume: np.ndarray,
    rng: np.random.Generator,
    alpha: float = 4.0,
    sigma: float = 5.0,
) -> np.ndarray:
    shape = volume.shape
    displacements = []
    for _ in range(3):
        field = rng.normal(size=shape).astype(np.float32)
        field = gaussian_filter(field, sigma=sigma, mode="reflect")
        max_abs = float(np.max(np.abs(field)))
        if max_abs > 0:
            field = field / max_abs
        displacements.append(field * alpha)

    grid = np.meshgrid(*[np.arange(dim, dtype=np.float32) for dim in shape], indexing="ij")
    coords = [grid[axis] + displacements[axis] for axis in range(3)]
    return map_coordinates(
        volume,
        coords,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    ).astype(np.float32)


def intensity_jitter(volume: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    gamma = float(rng.uniform(0.8, 1.25))
    brightness = float(rng.uniform(0.9, 1.1))
    noise_std = 0.01

    volume = np.clip(volume, 0.0, 1.0)
    volume = np.power(volume, gamma) * brightness
    volume = volume + rng.normal(0.0, noise_std, size=volume.shape).astype(np.float32)
    volume = np.clip(volume, 0.0, 1.0).astype(np.float32)
    return volume, {"gamma": gamma, "brightness": brightness, "noise_std": noise_std}


def augment_volume(volume: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    volume, flip_axes = random_flip(volume, rng)
    volume, angles = random_rotation(volume, rng)
    volume = elastic_deform(volume, rng)
    volume, jitter = intensity_jitter(volume, rng)
    log = {
        "flip_axes": flip_axes,
        "rotation_angles_deg": angles,
        "elastic_alpha": 4.0,
        "elastic_sigma": 5.0,
        **jitter,
    }
    return volume, log


def main() -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_METADATA_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(SOURCE_METADATA)
    low_metadata = metadata[metadata["browning_group"].astype(str).str.lower() == "low"].copy()
    rng = np.random.default_rng(20260610)

    rows = []
    logs = []
    for _, row in low_metadata.sort_values("selected_id").iterrows():
        source_id = str(row["selected_id"])
        source_path = SOURCE_DATA_DIR / f"{source_id}_64.npz"
        if not source_path.exists():
            raise FileNotFoundError(source_path)

        data = np.load(source_path, allow_pickle=True)
        volume = data["volume"].astype(np.float32)
        augmented, aug_log = augment_volume(volume, rng)

        selected_id = f"{source_id}_aug01"
        out_path = OUT_DATA_DIR / f"{selected_id}_64.npz"
        np.savez_compressed(
            out_path,
            volume=augmented,
            selected_id=selected_id,
            source_id=source_id,
            is_augmented=True,
            apple_id_raw=row["apple_id_raw"],
            browning_score=row["browning_score"],
            browning_group=row["browning_group"],
            original_shape=volume.shape,
            processed_shape=augmented.shape,
            augmentation=json.dumps(aug_log),
        )

        out_row = {
            "selected_id": selected_id,
            "source_id": source_id,
            "apple_id_raw": row["apple_id_raw"],
            "browning_score": row["browning_score"],
            "browning_group": row["browning_group"],
            "is_augmented": True,
        }
        rows.append(out_row)
        logs.append({"selected_id": selected_id, "source_id": source_id, **aug_log})

    pd.DataFrame(rows).to_csv(OUT_METADATA_DIR / "augmented_low_apples.csv", index=False)
    (OUT_METADATA_DIR / "augmentation_log.json").write_text(
        json.dumps(logs, indent=2),
        encoding="utf-8",
    )
    print(f"Generated {len(rows)} low augmented volumes in {OUT_DATA_DIR}")


if __name__ == "__main__":
    main()
