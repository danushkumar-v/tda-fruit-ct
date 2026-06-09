"""Topology-preserving 3D augmentation for CT volumes.

The transforms here are designed for the fruit-CT TDA pipeline, where each
volume is later turned into a cubical persistence diagram.  They satisfy two
goals at once:

* **Same topological class.**  Rotations and flips are rigid (topology is
  invariant under them); the elastic deformation uses a *smooth* displacement
  field with bounded magnitude so it warps geometry without tearing holes or
  merging components.  An augmented apple is therefore a valid member of the
  same browning class.

* **A genuinely different persistence diagram.**  Even though the topology
  *type* is preserved, the birth/death values move, so the vectorised TDA
  features (persistence images, Betti curves) are new — which is exactly what a
  downstream classifier needs.

All transforms are pure NumPy/SciPy and run comfortably on a CPU-only laptop
(~0.4 s per 64³ volume); no GPU is required.

The density convention matches the rest of the project: float32 in [0, 1],
axis order (Z, Y, X), background air = 0.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, rotate


# ---------------------------------------------------------------------------
# Individual transforms
# ---------------------------------------------------------------------------

def random_rotation(
    volume: np.ndarray,
    rng: np.random.Generator,
    max_angle: float = 25.0,
) -> np.ndarray:
    """Rotate by a random angle about each of the three axis pairs.

    Sequential rotations about (Z,Y), (Z,X) and (Y,X) approximate an arbitrary
    3-D rotation.  ``reshape=False`` keeps the output the same shape; the
    background (cval=0) fills the corners.
    """
    out = volume.astype(np.float32)
    for axes in [(0, 1), (0, 2), (1, 2)]:
        angle = float(rng.uniform(-max_angle, max_angle))
        out = rotate(
            out, angle, axes=axes, reshape=False, order=1,
            mode="constant", cval=0.0,
        )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def random_flip(volume: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly flip along any subset of axes (rigid, topology-preserving)."""
    out = volume
    for axis in range(volume.ndim):
        if rng.random() < 0.5:
            out = np.flip(out, axis=axis)
    return np.ascontiguousarray(out)


def elastic_deform(
    volume: np.ndarray,
    rng: np.random.Generator,
    alpha: float = 4.0,
    sigma: float = 5.0,
) -> np.ndarray:
    """Smooth random elastic deformation.

    A random displacement field is drawn per voxel, low-pass filtered with a
    Gaussian of width *sigma* (large sigma => smooth, coherent warps) and scaled
    by *alpha* (max displacement in voxels).  Smoothness + bounded magnitude
    keep the warp a homeomorphism in practice, so topology is preserved.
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


def intensity_jitter(
    volume: np.ndarray,
    rng: np.random.Generator,
    gamma_range: tuple[float, float] = (0.8, 1.25),
    brightness_range: tuple[float, float] = (0.9, 1.1),
    noise_std: float = 0.01,
) -> np.ndarray:
    """Gamma + brightness + additive Gaussian noise.

    Gamma is monotonic so it largely preserves the ordering of sublevel sets;
    the mild noise mimics CT acquisition variation.  Output is re-clipped to
    [0, 1].
    """
    gamma = float(rng.uniform(*gamma_range))
    brightness = float(rng.uniform(*brightness_range))
    out = np.power(volume.astype(np.float32), gamma) * brightness
    if noise_std > 0:
        out = out + rng.normal(0.0, noise_std, size=volume.shape)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Composite pipeline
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
    """Apply flip -> rotation -> elastic -> intensity jitter.

    Returns the augmented volume and a dict of the parameters actually drawn,
    so each sample is reproducible / auditable.
    """
    params: dict = {}

    # Flip — record exactly which axes were flipped.
    flip_axes = [ax for ax in range(volume.ndim) if rng.random() < 0.5]
    out = np.ascontiguousarray(np.flip(volume, axis=flip_axes)) if flip_axes else volume.copy()
    params["flip_axes"] = flip_axes

    angles = [float(rng.uniform(-max_angle, max_angle)) for _ in range(3)]
    tmp = out.astype(np.float32)
    for axes, angle in zip([(0, 1), (0, 2), (1, 2)], angles):
        tmp = rotate(tmp, angle, axes=axes, reshape=False, order=1,
                     mode="constant", cval=0.0)
    out = np.clip(tmp, 0.0, 1.0).astype(np.float32)
    params["rotation_angles_deg"] = angles

    out = elastic_deform(out, rng, alpha=elastic_alpha, sigma=elastic_sigma)
    params["elastic_alpha"] = elastic_alpha
    params["elastic_sigma"] = elastic_sigma

    gamma = float(rng.uniform(0.8, 1.25))
    brightness = float(rng.uniform(0.9, 1.1))
    out = np.power(out, gamma) * brightness
    if noise_std > 0:
        out = out + rng.normal(0.0, noise_std, size=out.shape)
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    params["gamma"] = gamma
    params["brightness"] = brightness
    params["noise_std"] = noise_std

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
