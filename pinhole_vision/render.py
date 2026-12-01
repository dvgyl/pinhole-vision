"""What a short-sighted eye sees across a wide field through holes in a film.

Each hole maps the (hole-blurred) scene onto the retina with minification (1 - M v) and a defocus-prism shift
M (c_j - o); its weight is the iris-clipped, Stiles-Crawford-weighted open area.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve
from .film import lens_area
from .optics import DEG, POLY_L, POLY_W, STANDARD_GRID, Eye, psf


def resample_psf(P, grid, px_rad, size=81):
    """Bin a PSF from the simulation grid onto the scene pixel grid (sum-preserving)."""
    n = grid.n
    dth = grid.dtheta()
    th = (np.arange(n) - n / 2) * dth
    k = np.round(th / px_rad).astype(int)
    half = size // 2
    ok = np.abs(k) <= half
    out = np.zeros((size, size))
    iy, ix = np.nonzero(ok[:, None] & ok[None, :])
    np.add.at(out, (k[iy] + half, k[ix] + half), P[iy, ix])
    return out / out.sum()


def blur(img, kernel):
    if img.ndim == 2:
        return fftconvolve(img, kernel, mode="same")
    return np.stack([fftconvolve(img[..., c], kernel, mode="same") for c in range(img.shape[2])], -1)


def _hole_maps(shape, fov_deg, M, p, d, centers, offset, v_mm, rho):
    """For each hole that can reach the pupil: its light weight per scene pixel and the scene coordinates it samples."""
    H, W = shape[:2]
    px = fov_deg * DEG / W
    ys, xs = np.mgrid[0:H, 0:W]
    tx, ty = (xs - W / 2) * px, (ys - H / 2) * px
    mag = 1 - M * v_mm * 1e-3
    o = np.asarray(offset)
    reach = v_mm * fov_deg * DEG / 2 * 1.5 + p
    near = centers[np.hypot(centers[:, 0] - o[0], centers[:, 1] - o[1]) < reach]
    for c in near:
        sx = (tx - M * 1e-3 * (c[0] - o[0])) / mag
        sy = (ty - M * 1e-3 * (c[1] - o[1])) / mag
        rx = c[0] - o[0] - v_mm * sx
        ry = c[1] - o[1] - v_mm * sy
        r = np.hypot(rx, ry)
        w = lens_area(p / 2, d / 2, r.ravel()).reshape(r.shape) * 10 ** (-rho * r**2)
        if w.max() <= 0:
            continue
        yield w, sy / px + H / 2, sx / px + W / 2


def field_weights(shape, fov_deg, M, p, d, centers, offset=(0.0, 0.0), v_mm=15.0, rho=0.05):
    """Total light reaching the retina from each direction of a shape[0] x shape[1] field."""
    wsum = np.zeros(shape[:2])
    for w, _, _ in _hole_maps(shape, fov_deg, M, p, d, centers, offset, v_mm, rho):
        wsum += w
    return wsum


def view_through_mask(scene, fov_deg, M, p, d, centers, offset=(0.0, 0.0), v_mm=15.0, rho=0.05, grid=STANDARD_GRID):
    """Retinal view of a linear-light scene through the film, and the light weight of each direction."""
    H, W = scene.shape[:2]
    px = fov_deg * DEG / W
    P, _ = psf(grid, Eye(M, max(p, d + 0.1)), centers=np.array([[0.0, 0.0]]), d=d, lams=POLY_L, weights=POLY_W)
    base = blur(scene, resample_psf(P, grid, px))
    out = np.zeros_like(scene, dtype=float)
    wsum = np.zeros((H, W))
    for w, cy, cx in _hole_maps(scene.shape, fov_deg, M, p, d, centers, offset, v_mm, rho):
        if scene.ndim == 2:
            out += w * map_coordinates(base, [cy, cx], order=1, mode="nearest")
        else:
            for ch in range(scene.shape[2]):
                out[..., ch] += w * map_coordinates(base[..., ch], [cy, cx], order=1, mode="nearest")
        wsum += w
    mag = 1 - M * v_mm * 1e-3
    return out / mag**2, wsum


def naked_view(scene, fov_deg, M, p, grid=STANDARD_GRID):
    W = scene.shape[1]
    px = fov_deg * DEG / W
    P, _ = psf(grid, Eye(M, p), lams=POLY_L, weights=POLY_W)
    return blur(scene, resample_psf(P, grid, px, size=161))
