"""Scalar wave optics of a defocused (short-sighted) eye looking through holes in an opaque film.

Units: lengths in mm unless suffixed, angles in radians, spatial frequency in cycles/degree.
Sign: M > 0 is excess power (a distant object focuses in front of the retina).
"""
from dataclasses import dataclass
import numpy as np
from .film import weights as hole_weights

LAM0_UM = 0.555
DEG = np.pi / 180
ARCMIN = DEG / 60


@dataclass(frozen=True)
class Grid:
    n: int = 1024
    width_mm: float = 10.0

    @property
    def dx(self):
        return self.width_mm / self.n

    def coords(self, scale=1.0):
        x = (np.arange(self.n) - self.n / 2) * self.dx * scale
        return np.meshgrid(x, x)

    def dtheta(self, lam_um=LAM0_UM):
        return lam_um * 1e-3 / self.width_mm

    def dfreq_cpd(self, lam_um=LAM0_UM):
        return DEG / (self.n * self.dtheta(lam_um))


@dataclass(frozen=True)
class Eye:
    M: float
    pupil_mm: float
    sce_rho: float = 0.05
    vertex_mm: float = 15.0


STANDARD_GRID = Grid(1024, 10.0)


def thibos_lca(lam_um):
    """Chromatic difference of refraction (D) of the 'chromatic eye' (Thibos et al. 1992), re 589 nm."""
    return 1.68524 - 0.63346 / (lam_um - 0.21410)


def soft_disc(X, Y, cx, cy, radius, dx):
    r = np.hypot(X - cx, Y - cy)
    return np.clip((radius - r) / dx + 0.5, 0.0, 1.0)


def aperture(grid, eye, centers, d, offset=(0.0, 0.0), lam_scale=1.0):
    """Real amplitude in the pupil plane: iris x Stiles-Crawford x (projected) pinhole mask.

    `offset` is the position of the pupil centre in mask coordinates (gaze / field angle shift).
    centers=None means no mask (naked eye).
    """
    X, Y = grid.coords(lam_scale)
    dx = grid.dx * lam_scale
    A = soft_disc(X, Y, 0, 0, eye.pupil_mm / 2, dx)
    A = A * 10 ** (-eye.sce_rho * (X**2 + Y**2) / 2)
    if centers is not None:
        c = centers - np.asarray(offset)
        near = np.hypot(c[:, 0], c[:, 1]) < eye.pupil_mm / 2 + d
        H = np.zeros_like(X)
        for cx, cy in c[near]:
            H = np.maximum(H, soft_disc(X, Y, cx, cy, d / 2, dx))
        A = A * H
    return A


def psf(grid, eye, centers=None, d=None, offset=(0, 0), lams=(LAM0_UM,), weights=(1.0,), lca=True):
    """Polychromatic incoherent PSF on a common angular grid (sum normalised to throughput).

    Returns (psf, throughput_mm2) where throughput is the SCE-weighted effective open area.
    """
    out = np.zeros((grid.n, grid.n))
    thr = 0.0
    wsum = float(np.sum(weights))
    for lam, w in zip(lams, weights):
        scale = lam / LAM0_UM  # keeps the angular sampling identical for all wavelengths
        X, Y = grid.coords(scale)
        A = aperture(grid, eye, centers, d, offset, scale)
        M = eye.M - ((thibos_lca(lam) - thibos_lca(LAM0_UM)) if lca else 0.0)
        phase = np.pi * M * 1e-3 * (X**2 + Y**2) / (lam * 1e-3)  # M in 1/mm, lengths in mm
        P = A * np.exp(1j * phase)
        F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(P)))
        I = np.abs(F) ** 2
        area = np.sum(A**2) * (grid.dx * scale) ** 2
        out += (w / wsum) * I / I.sum() * area
        thr += (w / wsum) * area
    return out, thr


def otf(p):
    o = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(p)))
    return o / o[p.shape[0] // 2, p.shape[1] // 2]


def recenter(p):
    """Shift a PSF so its centroid sits on the grid centre (removes the defocus prism of an off-axis pinhole)."""
    n = p.shape[0]
    y, x = np.indices(p.shape)
    cx, cy = (x * p).sum() / p.sum(), (y * p).sum() / p.sum()
    f = np.fft.fftfreq(n)
    ph = np.exp(2j * np.pi * (f[None, :] * (cx - n / 2) + f[:, None] * (cy - n / 2)))
    return np.real(np.fft.ifft2(np.fft.fft2(p) * ph))


def radial_mtf(p, grid, signed=True):
    """Orientation-averaged transfer function vs spatial frequency (cpd).

    signed=True returns the real part of the OTF of the centroid-centred PSF, so contrast
    reversal (spurious resolution beyond the first defocus zero) counts as negative.
    """
    o = otf(recenter(p))
    o = np.real(o) if signed else np.abs(o)
    n = p.shape[0]
    f = (np.arange(n) - n / 2) * grid.dfreq_cpd()
    FX, FY = np.meshgrid(f, f)
    R = np.hypot(FX, FY)
    df = grid.dfreq_cpd()
    idx = np.round(R / df).astype(int)
    nb = n // 2
    s = np.bincount(idx.ravel(), o.ravel(), minlength=nb + 2)[:nb]
    c = np.bincount(idx.ravel(), minlength=nb + 2)[:nb]
    return np.arange(nb) * df, s / np.maximum(c, 1)


# photopic spectrum sampled for polychromatic runs (CIE V(lambda) x equal-energy, 5 samples)
POLY_L = (0.47, 0.51, 0.555, 0.60, 0.65)
POLY_W = (0.091, 0.503, 1.0, 0.631, 0.107)


def watson_yellott(L, area_deg2=2000.0, age=25, eyes=2):
    """Unified light-adapted pupil diameter (mm), Watson & Yellott 2012."""
    Me = 1.0 if eyes == 2 else 0.1
    F = L * area_deg2 * Me
    x = (F / 846.0) ** 0.41
    dsd = 7.75 - 5.75 * (x / (x + 2))
    y0 = 28.58
    S = 1  # age effect is applied only when it is meaningful (age != y0)
    return dsd + (age - y0) * (0.02132 - 0.009562 * dsd) * S


@dataclass(frozen=True, eq=False)
class RetinalImage:
    """Polychromatic PSF of one viewing direction, with the shift that puts its main (brightest-hole) image at the centre."""
    psf: np.ndarray
    throughput_mm2: float
    main_shift_px: tuple
    main_share: float


def retinal_image(eye, centers=None, d=None, offset=(0.0, 0.0), grid=STANDARD_GRID, lams=POLY_L, weights=POLY_W):
    """PSF through the holes at `centers` (or the bare pupil when None), seen with the pupil centre at `offset` on the film.

    The main image comes from the hole passing the most light; the defocused eye displaces it by M (c - offset).
    """
    P, t = psf(grid, eye, centers=centers, d=d, offset=offset, lams=lams, weights=weights)
    if centers is None:
        return RetinalImage(P, t, (0.0, 0.0), 1.0)
    off = np.asarray(offset, float)
    w = hole_weights(centers, off[None, :], eye.pupil_mm, d)[0]
    shift = eye.M * 1e-3 * (centers[np.argmax(w)] - off) / grid.dtheta()
    return RetinalImage(P, t, (float(shift[0]), float(shift[1])), float(w.max() / w.sum()))
