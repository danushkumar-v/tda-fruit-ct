"""Build filtrations from CT volumes (cubical complexes, sublevel sets, Vietoris-Rips on samples)."""
from __future__ import annotations

import numpy as np


def cubical_complex(volume: np.ndarray):
    """Build a GUDHI CubicalComplex from a 3D intensity array."""
    raise NotImplementedError


def sublevel_filtration(volume: np.ndarray):
    raise NotImplementedError
