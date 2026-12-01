"""Hole layouts on the film and the light each hole sends into a pupil, by geometry alone."""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np

CELL_AREA = MappingProxyType({"tri": np.sqrt(3) / 2, "square": 1.0, "random": np.sqrt(3) / 2})  # x s^2
GHOST_FRACTION = 0.25  # a second hole passing at least this share of a full hole's light makes a visible double image


def lattice(kind, s, extent=12.0, seed=0, jitter=0.0):
    """Pinhole centres (mm) covering a square of half-width `extent`."""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(2 * extent / s)) + 2
    if kind == "tri":
        i, j = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
        x = s * (i + 0.5 * (j % 2))
        y = s * np.sqrt(3) / 2 * j
    elif kind == "square":
        i, j = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
        x, y = s * i, s * j
    elif kind == "random":
        area = (2 * extent) ** 2
        npts = rng.poisson(area / (np.sqrt(3) / 2 * s * s))
        pts = rng.uniform(-extent, extent, size=(npts, 2))
        return pts
    else:
        raise ValueError(kind)
    pts = np.column_stack([x.ravel(), y.ravel()])
    if jitter:
        pts = pts + rng.normal(0, jitter * s, pts.shape)
    keep = np.all(np.abs(pts) < extent, axis=1)
    return pts[keep]


def lens_area(r1, r2, dist):
    """Area of intersection of two discs (radii r1, r2, centre distance dist), vectorised in dist."""
    dist = np.asarray(dist, float)
    out = np.zeros_like(dist)
    full = dist <= abs(r1 - r2)
    out[full] = np.pi * min(r1, r2) ** 2
    part = (dist < r1 + r2) & ~full
    d = dist[part]
    a1 = r1**2 * np.arccos(np.clip((d**2 + r1**2 - r2**2) / (2 * d * r1), -1, 1))
    a2 = r2**2 * np.arccos(np.clip((d**2 + r2**2 - r1**2) / (2 * d * r2), -1, 1))
    tri = 0.5 * np.sqrt(np.clip((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2), 0, None))
    out[part] = a1 + a2 - tri
    return out


def transmission(kind, s, d):
    return np.pi * d**2 / 4 / (CELL_AREA[kind] * s**2)


def spacing(kind, T, d):
    """Centre-to-centre spacing (mm) that gives open-area fraction T with holes of diameter d."""
    return d * np.sqrt(np.pi / (4 * T * CELL_AREA[kind]))


def sample_offsets(kind, s, n=4000, seed=1):
    """Uniform pupil-centre positions over one unit cell (equivalently over field angle / gaze)."""
    rng = np.random.default_rng(seed)
    if kind == "tri":
        u, v = rng.random(n), rng.random(n)
        return np.column_stack([s * (u + 0.5 * v), s * np.sqrt(3) / 2 * v])
    return rng.uniform(0, s, size=(n, 2)) if kind == "square" else rng.uniform(-4 * s, 4 * s, size=(n, 2))


def weights(centers, offsets, p, d, rho=0.05):
    """Per-pinhole light weights (mm^2, SCE-weighted) for each pupil offset. Returns array (n_off, n_pin)."""
    dist = np.hypot(centers[None, :, 0] - offsets[:, None, 0], centers[None, :, 1] - offsets[:, None, 1])
    a = lens_area(p / 2, d / 2, dist.ravel()).reshape(dist.shape)
    return a * 10 ** (-rho * dist**2)


def counts(centers, offsets, p):
    dist = np.hypot(centers[None, :, 0] - offsets[:, None, 0], centers[None, :, 1] - offsets[:, None, 1])
    return (dist < p / 2).sum(axis=1)


@dataclass(frozen=True)
class Uniformity:
    ripple: float
    minlight: float
    ghost: float
    main_share: float


def uniformity(centers, offsets, p, d):
    """Brightness statistics over pupil positions, in units of one full hole's light.

    ripple is SD/mean of the total light, minlight its minimum, ghost the share of positions whose second-brightest
    hole passes at least GHOST_FRACTION of a full hole, main_share the mean share of the brightest hole.
    """
    full = np.pi * d * d / 4
    w = weights(centers, offsets, p, d)
    tot = w.sum(1) / full
    srt = np.sort(w, 1)[:, ::-1] / full
    return Uniformity(float(tot.std() / tot.mean()), float(tot.min()), float(np.mean(srt[:, 1] >= GHOST_FRACTION)), float(np.mean(srt[:, 0] / tot)))
