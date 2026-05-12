"""Load 3D CT volumes from common formats (NIfTI, MHD/MHA, raw, TIFF stacks)."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def load_volume(path: str | Path) -> np.ndarray:
    """Load a 3D CT volume, dispatching on file extension. Returns (Z, Y, X) array."""
    raise NotImplementedError


def load_nifti(path: str | Path) -> np.ndarray:
    raise NotImplementedError


def load_mhd(path: str | Path) -> np.ndarray:
    raise NotImplementedError
