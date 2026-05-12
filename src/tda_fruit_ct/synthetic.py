"""Generate synthetic 3D phantoms with known topology for pipeline validation."""
from __future__ import annotations

import numpy as np


def sphere_with_cavities(shape: tuple[int, int, int], n_cavities: int = 3) -> np.ndarray:
    """Solid sphere with N internal spherical cavities (known H2 count)."""
    raise NotImplementedError


def torus(shape: tuple[int, int, int]) -> np.ndarray:
    """Solid torus volume (known H1 = 1)."""
    raise NotImplementedError
