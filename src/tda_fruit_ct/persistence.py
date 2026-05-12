"""Compute persistence diagrams from filtrations."""
from __future__ import annotations

import numpy as np


def compute_persistence(complex_obj, homology_dims: tuple[int, ...] = (0, 1, 2)):
    """Return list of (dim, (birth, death)) tuples."""
    raise NotImplementedError


def diagrams_by_dim(persistence) -> dict[int, np.ndarray]:
    raise NotImplementedError
