"""Holes on the Fresnel zones of the eye's focus error, and propagation of the film's field to the pupil.

A defocused eye adds the phase pi M r^2 / lambda across the light that reaches it. A single best pinhole is the first
Fresnel zone of this phase. A cluster here is a central disc plus rings where the phase lies within +-w pi of 2 pi m
plus the disc's mean phase, so light through the rings arrives in phase with light through the disc at the image
centre: a zone plate made of holes. Spokes or a sieve (a row of round holes on each ring) keep the film in one piece.

The film sits eye.vertex_mm in front of the pupil. psf() propagates its field to the pupil by the angular-spectrum
method. With propagate_field=False it projects the film onto the pupil instead, and with no rings this gives the
arrays of optics.psf bit for bit.

Sign: optics.psf writes the focus error of a short-sighted eye as +pi M r^2 / lambda. With that sign, light travels
from the film to the eye under exp(-i kz v). Check: a zone plate in the film then focuses when its zones follow the
spectacle vertex rule M / (1 - v M), as they must for a far point in front of the eye.
"""
from dataclasses import dataclass
import numpy as np
from .film import GHOST_FRACTION, Uniformity
from .optics import LAM0_UM, POLY_L, POLY_W, STANDARD_GRID, RetinalImage, soft_disc, thibos_lca

SUPPORTS = ("none", "spokes", "sieve")
MARGIN_MM = 0.5  # film this far outside the pupil still diffracts light into it over 15 mm


def film_power(M, vertex_mm):
    """Focus error (D) seen in the film plane. The far point lies 1/M - vertex in front of the film."""
    return M / (1 - M * 1e-3 * vertex_mm)


def zone_radii(M, d, n, half_width, lam_um=LAM0_UM):
    """(inner, outer) radii (mm) of n rings where pi M r^2 / lambda is within +-half_width pi of 2 pi m plus the mean phase of a disc of diameter d."""
    q = lam_um / M  # r^2 in mm^2 per pi of phase (lambda in um and M in D give mm^2)
    mean = (d / 2) ** 2 / q / 2
    return tuple((float(np.sqrt((2 * m + mean - half_width) * q)), float(np.sqrt((2 * m + mean + half_width) * q)))
                 for m in range(1, n + 1))


@dataclass(frozen=True)
class Zones:
    """One cluster: a central disc of diameter d (mm) and rings given as (inner, outer) radii (mm).

    support "none" leaves the rings as open annuli (the film falls apart), "spokes" crosses each ring with `spokes`
    radial bars of width bridge_mm, and "sieve" replaces each ring by round holes as wide as the ring, centred on its
    middle radius, with at least bridge_mm of film between neighbours.
    """
    d: float
    rings: tuple = ()
    support: str = "spokes"
    bridge_mm: float = 0.03
    spokes: int = 3

    def __post_init__(self):
        if self.support not in SUPPORTS:
            raise ValueError(self.support)

    @classmethod
    def design(cls, M, d, n, half_width, support="spokes", vertex_mm=15.0, **kw):
        """Disc d plus n rings on the zones of the focus error seen at a film vertex_mm in front of the pupil (0: in the pupil)."""
        return cls(d, zone_radii(film_power(M, vertex_mm), d, n, half_width), support, **kw)

    @property
    def radius(self):
        return max([self.d / 2] + [ro for _, ro in self.rings])

    def raster(self, X, Y, cx, cy, dx):
        """Amplitude transmission (0 to 1, edges anti-aliased over one sample) of the cluster centred at (cx, cy)."""
        H = soft_disc(X, Y, cx, cy, self.d / 2, dx)
        if not self.rings:
            return H
        x, y = X - cx, Y - cy
        if self.support == "sieve":
            th = np.arctan2(y, x)
            for ri, ro in self.rings:
                a, rm = ro - ri, (ri + ro) / 2
                step = 2 * np.pi / int(2 * np.pi * rm // (a + self.bridge_mm))
                t = np.round(th / step) * step  # angle of the nearest hole on this ring
                H = np.maximum(H, np.clip((a / 2 - np.hypot(x - rm * np.cos(t), y - rm * np.sin(t))) / dx + 0.5, 0.0, 1.0))
            return H
        r = np.hypot(x, y)
        rings = sum(np.clip((ro - r) / dx + 0.5, 0.0, 1.0) * np.clip((r - ri) / dx + 0.5, 0.0, 1.0) for ri, ro in self.rings)
        if self.support == "spokes":
            bars = np.zeros_like(r)
            for k in range(self.spokes):
                t = np.pi / 2 + 2 * np.pi * k / self.spokes
                bar = np.clip((self.bridge_mm / 2 - np.abs(y * np.cos(t) - x * np.sin(t))) / dx + 0.5, 0.0, 1.0)
                bars = np.maximum(bars, bar * (x * np.cos(t) + y * np.sin(t) > 0))
            rings = rings * (1 - bars)
        return np.maximum(H, rings)

    def local(self, h):
        """The cluster sampled at spacing h on a square around its centre: (X, Y, transmission)."""
        x = np.arange(-self.radius - 2 * h, self.radius + 2 * h, h)
        X, Y = np.meshgrid(x, x)
        return X, Y, self.raster(X, Y, 0.0, 0.0, h)

    def open_area(self, h=0.002):
        """Open area (mm^2) of one cluster."""
        return float(self.local(h)[2].sum() * h * h)


def _box(n, step, cx, cy, R):
    """Index slices of the square of half-width R around (cx, cy) on a grid with x_k = (k - n/2) step, or None if empty."""
    lo = lambda c: min(n, max(0, int(np.floor((c - R) / step + n / 2))))
    hi = lambda c: min(n, max(0, int(np.ceil((c + R) / step + n / 2)) + 1))
    rows, cols = slice(lo(cy), hi(cy)), slice(lo(cx), hi(cx))
    return None if rows.start >= rows.stop or cols.start >= cols.stop else (rows, cols)


def film_mask(X, Y, dx, centers, zones):
    """Transmission of the film with a cluster at each centre, on the grid X, Y of spacing dx."""
    H = np.zeros_like(X)
    for cx, cy in centers:
        b = _box(X.shape[0], dx, cx, cy, zones.radius + 2 * dx)
        if b is not None:
            H[b] = np.maximum(H[b], zones.raster(X[b], Y[b], cx, cy, dx))
    return H


def propagate(H, dx, lam_mm, v_mm):
    """Angular-spectrum propagation of the field H from the film to the pupil, v_mm downstream (periodic window)."""
    fx = np.fft.fftfreq(H.shape[0], d=dx)
    FX, FY = np.meshgrid(fx, fx)
    kz = 2 * np.pi / lam_mm * np.sqrt(np.maximum(0, 1 - (lam_mm * FX) ** 2 - (lam_mm * FY) ** 2))
    return np.fft.fftshift(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(H)) * np.exp(-1j * kz * v_mm)))


def psf(grid, eye, centers, zones, offset=(0.0, 0.0), lams=(LAM0_UM,), weights=(1.0,), lca=True, propagate_field=True):
    """Polychromatic PSF through a film of clusters seen with the pupil centre at `offset`, as optics.psf: (psf, throughput_mm2)."""
    c = np.asarray(centers, float) - np.asarray(offset, float)
    c = c[np.hypot(c[:, 0], c[:, 1]) < eye.pupil_mm / 2 + zones.radius + MARGIN_MM]
    out = np.zeros((grid.n, grid.n))
    thr = 0.0
    wsum = float(np.sum(weights))
    for lam, w in zip(lams, weights):
        scale = lam / LAM0_UM
        X, Y = grid.coords(scale)
        dx = grid.dx * scale
        H = film_mask(X, Y, dx, c, zones)
        A = soft_disc(X, Y, 0, 0, eye.pupil_mm / 2, dx)
        A = A * 10 ** (-eye.sce_rho * (X**2 + Y**2) / 2)
        M = eye.M - ((thibos_lca(lam) - thibos_lca(LAM0_UM)) if lca else 0.0)
        if propagate_field:
            lam_mm = lam * 1e-3
            U = propagate(H, dx, lam_mm, eye.vertex_mm)
            F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(U * A * np.exp(1j * np.pi * M * 1e-3 * (X**2 + Y**2) / lam_mm))))
            area = np.sum(np.abs(U * A) ** 2) * dx**2
        else:
            A = A * H
            phase = np.pi * M * 1e-3 * (X**2 + Y**2) / (lam * 1e-3)
            F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(A * np.exp(1j * phase))))
            area = np.sum(A**2) * (grid.dx * scale) ** 2
        I = np.abs(F) ** 2
        out += (w / wsum) * I / I.sum() * area
        thr += (w / wsum) * area
    return out, thr


def light(centers, offsets, pupil_mm, zones, rho=0.05, h=0.01):
    """Stiles-Crawford weighted open area (mm^2) of each cluster inside the pupil, by geometry. Array (n_offsets, n_centres)."""
    X, Y, m = zones.local(h)
    k = m > 0
    px, py, pa = X[k], Y[k], m[k] * h * h
    centers, offsets = np.asarray(centers, float), np.asarray(offsets, float)
    out = np.zeros((len(offsets), len(centers)))
    reach = pupil_mm / 2 + zones.radius + 2 * h
    for j, (cx, cy) in enumerate(centers):
        near = np.nonzero(np.hypot(offsets[:, 0] - cx, offsets[:, 1] - cy) < reach)[0]
        for idx in np.array_split(near, max(1, len(near) // 128)):
            r2 = (cx + px[None, :] - offsets[idx, :1]) ** 2 + (cy + py[None, :] - offsets[idx, 1:]) ** 2
            out[idx, j] = np.sum(pa * 10 ** (-rho * r2) * (r2 < pupil_mm**2 / 4), axis=1)
    return out


def uniformity(centers, offsets, pupil_mm, zones):
    """Brightness statistics of a film of clusters over pupil positions, as film.uniformity, in units of one cluster's open area."""
    full = zones.open_area()
    w = light(centers, offsets, pupil_mm, zones)
    tot = w.sum(1) / full
    srt = np.sort(w, 1)[:, ::-1] / full
    return Uniformity(float(tot.std() / tot.mean()), float(tot.min()), float(np.mean(srt[:, 1] >= GHOST_FRACTION)),
                      float(np.mean(srt[:, 0] / np.maximum(tot, 1e-12))))


def retinal_image(eye, centers, zones, offset=(0.0, 0.0), grid=STANDARD_GRID, lams=POLY_L, weights=POLY_W, propagate_field=True):
    """PSF through a film of clusters, centred on the image of the cluster that passes the most light, as optics.retinal_image.

    Returns None when no cluster sends light into the pupil.
    """
    centers = np.asarray(centers, float)
    off = np.asarray(offset, float)
    w = light(centers, off[None, :], eye.pupil_mm, zones, eye.sce_rho)[0]
    if w.sum() <= 0:
        return None
    P, t = psf(grid, eye, centers, zones, off, lams, weights, propagate_field=propagate_field)
    shift = eye.M * 1e-3 * (centers[np.argmax(w)] - off) / grid.dtheta()
    return RetinalImage(P, t, (float(shift[0]), float(shift[1])), float(w.max() / w.sum()))
