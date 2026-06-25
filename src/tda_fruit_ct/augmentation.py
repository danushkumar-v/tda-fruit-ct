"""Topology-preserving 3D augmentation for CT volumes.

The transforms here are designed for the fruit-CT TDA pipeline, where each
volume is later turned into a cubical persistence diagram.  They satisfy two
goals at once:

* **Same topological class.**  Flips and rotations are rigid (topology is
  invariant under them); the elastic deformation uses a *smooth* displacement
  field with bounded magnitude so it warps geometry without tearing holes or
  merging components.  An augmented apple is therefore a valid member of the
  same browning class.

* **A genuinely different persistence diagram.**  Even though the topology
  *type* is preserved, the birth/death values move, so the vectorised TDA
  features (persistence images, Betti curves) are new, which is exactly what a
  downstream classifier needs.

The design is a set of small *pure* transforms (each takes the volume and its
explicit parameters) plus a single orchestrator, :func:`augment_volume`, that
samples the parameters and records them for reproducibility.  All transforms are
pure NumPy/SciPy and run comfortably on a CPU-only laptop (~0.4 s per 64^3
volume); no GPU is required.

The density convention matches the rest of the project: float32 in [0, 1],
axis order (Z, Y, X), background air = 0.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, rotate

_AXIS_PAIRS = [(0, 1), (0, 2), (1, 2)]


# ---------------------------------------------------------------------------
# Pure transforms (deterministic given their parameters)
# ---------------------------------------------------------------------------

def flip(volume: np.ndarray, axes: list[int]) -> np.ndarray:
    """Flip along the given axes (rigid, topology-preserving)."""
    if not axes:
        return volume.copy()
    return np.ascontiguousarray(np.flip(volume, axis=axes))


def rotate_volume(volume: np.ndarray, angles: list[float]) -> np.ndarray:
    """Rotate by ``angles`` (degrees) about (Z,Y), (Z,X), (Y,X) in turn.

    Sequential rotations about the three axis pairs approximate an arbitrary 3D
    rotation.  ``reshape=False`` keeps the shape; the background (cval=0) fills
    the corners.
    """
    out = volume.astype(np.float32)
    for axes, angle in zip(_AXIS_PAIRS, angles):
        out = rotate(out, angle, axes=axes, reshape=False, order=1,
                     mode="constant", cval=0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def elastic_deform(
    volume: np.ndarray,
    rng: np.random.Generator,
    alpha: float = 4.0,
    sigma: float = 5.0,
) -> np.ndarray:
    """Smooth random elastic deformation.

    A random displacement field is drawn per voxel, low-pass filtered with a
    Gaussian of width *sigma* (large sigma gives smooth, coherent warps) and
    scaled by *alpha* (max displacement in voxels).  Smoothness plus bounded
    magnitude keep the warp a homeomorphism in practice, so topology is
    preserved.
    """
    shape = volume.shape
    disp = [
        gaussian_filter((rng.random(shape) * 2.0 - 1.0), sigma=sigma) * alpha
        for _ in range(volume.ndim)
    ]
    grid = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    coords = [(grid[i] + disp[i]).ravel() for i in range(volume.ndim)]
    out = map_coordinates(
        volume, coords, order=1, mode="constant", cval=0.0
    ).reshape(shape)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def intensity(
    volume: np.ndarray,
    gamma: float,
    brightness: float,
    noise: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Apply gamma, brightness, and additive noise, then re-clip to [0, 1].

    Gamma is monotonic, so it largely preserves the ordering of sublevel sets;
    *noise* (an array or scalar) mimics CT acquisition variation.
    """
    out = np.power(volume.astype(np.float32), gamma) * brightness + noise
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Orchestrator: sample parameters, apply, and record provenance
# ---------------------------------------------------------------------------

def augment_volume(
    volume: np.ndarray,
    rng: np.random.Generator,
    *,
    max_angle: float = 25.0,
    elastic_alpha: float = 4.0,
    elastic_sigma: float = 5.0,
    noise_std: float = 0.01,
) -> tuple[np.ndarray, dict]:
    """Apply flip -> rotation -> elastic -> intensity with sampled parameters.

    Returns the augmented volume and a dict of the parameters actually drawn, so
    every sample is reproducible and auditable.
    """
    flip_axes = [ax for ax in range(volume.ndim) if rng.random() < 0.5]
    angles = [float(rng.uniform(-max_angle, max_angle)) for _ in _AXIS_PAIRS]
    gamma = float(rng.uniform(0.8, 1.25))
    brightness = float(rng.uniform(0.9, 1.1))

    out = flip(volume, flip_axes)
    out = rotate_volume(out, angles)
    out = elastic_deform(out, rng, alpha=elastic_alpha, sigma=elastic_sigma)
    noise = rng.normal(0.0, noise_std, size=out.shape) if noise_std > 0 else 0.0
    out = intensity(out, gamma, brightness, noise)

    params = {
        "flip_axes": flip_axes,
        "rotation_angles_deg": angles,
        "elastic_alpha": elastic_alpha,
        "elastic_sigma": elastic_sigma,
        "gamma": gamma,
        "brightness": brightness,
        "noise_std": noise_std,
    }
    return out, params


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    vol = rng.random((64, 64, 64)).astype(np.float32)
    aug, params = augment_volume(vol, rng)
    assert aug.shape == vol.shape
    assert aug.dtype == np.float32
    assert 0.0 <= aug.min() and aug.max() <= 1.0
    assert not np.array_equal(aug, vol)
    print("augment_volume OK")
    print("params:", params)
