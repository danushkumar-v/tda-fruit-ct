"""Turn persistence diagrams into fixed-size feature vectors."""
from __future__ import annotations

import numpy as np


def persistence_image(diagram: np.ndarray, resolution: tuple[int, int] = (20, 20)) -> np.ndarray:
    raise NotImplementedError


def persistence_landscape(diagram: np.ndarray, num_landscapes: int = 5, resolution: int = 100) -> np.ndarray:
    raise NotImplementedError


def betti_curve(diagram: np.ndarray, resolution: int = 100) -> np.ndarray:
    raise NotImplementedError
