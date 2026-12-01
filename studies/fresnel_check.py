"""Projected-film approximation against angular-spectrum propagation from the film to the pupil (v = 15 mm).

The library treats the film as if it sat in the pupil plane. This study propagates the field instead and compares
the sharp-template acuity of both.

The library writes the focus error of a short-sighted eye as +pi M r^2 / lambda. With this sign, light that goes from
the film toward the eye picks up exp(-i kz v). The opposite sign would put the film 15 mm behind the pupil.
"""
import numpy as np
from pinhole_vision import STANDARD_GRID, Eye, RetinalImage, psf
from pinhole_vision.optics import LAM0_UM, POLY_L, POLY_W, soft_disc, thibos_lca
from ._shared import observer, save_json

L = 120.0
CASES = [("centred 0.9 mm, M=2", 2.0, 4.0, [[0, 0]], 0.9), ("centred 0.6 mm, M=4", 4.0, 4.0, [[0, 0]], 0.6),
         ("clipped at pupil edge 0.9 mm", 2.0, 3.0, [[1.35, 0]], 0.9), ("two holes 2.6 mm apart", 2.0, 3.2, [[-0.9, 0], [1.7, 0]], 0.9)]


def psf_propagated(eye, centers, d, v_mm=15.0, g=STANDARD_GRID):
    out = np.zeros((g.n, g.n)); thr = 0
    for lam, w in zip(POLY_L, POLY_W):
        sc = lam / LAM0_UM
        X, Y = g.coords(sc); dx = g.dx * sc
        H = np.zeros_like(X)
        for cx, cy in centers:
            H = np.maximum(H, soft_disc(X, Y, cx, cy, d / 2, dx))
        lam_mm = lam * 1e-3
        fx = np.fft.fftfreq(g.n, d=dx)
        FX, FY = np.meshgrid(fx, fx)
        kz = 2 * np.pi / lam_mm * np.sqrt(np.maximum(0, 1 - (lam_mm * FX) ** 2 - (lam_mm * FY) ** 2))
        U = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(H)) * np.exp(-1j * kz * v_mm)))
        A = soft_disc(X, Y, 0, 0, eye.pupil_mm / 2, dx) * 10 ** (-eye.sce_rho * (X**2 + Y**2) / 2)
        Me = eye.M - (thibos_lca(lam) - thibos_lca(LAM0_UM))
        F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(U * A * np.exp(1j * np.pi * Me * 1e-3 * (X**2 + Y**2) / lam_mm))))
        I = np.abs(F) ** 2
        area = np.sum(np.abs(U * A) ** 2) * dx**2
        out += w / sum(POLY_W) * I / I.sum() * area; thr += w / sum(POLY_W) * area
    return out, thr


def run():
    obs = observer(); dth = STANDARD_GRID.dtheta(); out = {}
    for name, M, p, c, d in CASES:
        c = np.array(c, float)
        sh = tuple(M * 1e-3 * c[np.argmin(np.hypot(c[:, 0], c[:, 1]))] / dth)  # centre on the image of the hole nearest the pupil centre
        Pa, ta = psf(STANDARD_GRID, Eye(M, p), centers=c, d=d, lams=POLY_L, weights=POLY_W)
        Pb, tb = psf_propagated(Eye(M, p), c, d)
        la, lb = (obs.acuity(RetinalImage(P, t, sh, 1.0), L).fixed for P, t in ((Pa, ta), (Pb, tb)))
        out[name] = dict(projected=float(la), propagated=float(lb), throughput_projected=float(ta), throughput_propagated=float(tb))
        print(f"{name:30s} projected {la:.3f} propagated {lb:.3f} logMAR; throughput {ta:.3f} vs {tb:.3f} mm2", flush=True)
    return out


def main():
    out = run(); save_json("fresnel_check.json", out)
    print("max |projected - propagated| = %.4f logMAR" % max(abs(r["projected"] - r["propagated"]) for r in out.values()))


if __name__ == "__main__":
    main()
