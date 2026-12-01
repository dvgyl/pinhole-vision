"""Grating observer through one centred hole: cutoff frequency vs hole diameter, myopia and luminance, and the bare eye."""
import numpy as np
from pinhole_vision import STANDARD_GRID, Eye, cutoff_cpd, psf, radial_mtf, watson_yellott
from pinhole_vision.optics import POLY_L, POLY_W
from ._shared import save_npz

MS = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6])
DS = np.round(np.arange(0.3, 3.01, 0.1), 2)
LS = np.array([3, 10, 30, 100, 300, 1000, 3000, 10000.0])


def run():
    g = STANDARD_GRID
    fc = np.zeros((len(MS), len(DS), len(LS))); thr = np.zeros((len(MS), len(DS))); mtfs = {}
    for i, M in enumerate(MS):
        for j, d in enumerate(DS):
            P, t = psf(g, Eye(M, 6.0), centers=np.array([[0.0, 0.0]]), d=d, lams=POLY_L, weights=POLY_W)
            f, m = radial_mtf(P, g)
            thr[i, j] = t; mtfs[(M, d)] = m
            for k, L in enumerate(LS):
                fc[i, j, k] = cutoff_cpd(f, m, L * t)
    naked = np.zeros((len(MS), len(LS)))
    for i, M in enumerate(MS):
        for k, L in enumerate(LS):
            P, t = psf(g, Eye(M, watson_yellott(L, area_deg2=1000)), lams=POLY_L, weights=POLY_W)
            f, m = radial_mtf(P, g)
            naked[i, k] = cutoff_cpd(f, m, L * t)
    return dict(Ms=MS, ds=DS, Ls=LS, fc=fc, thr=thr, naked=naked, f=f, mtf=np.array([[mtfs[(M, d)] for d in DS] for M in MS]))


def main():
    save_npz("single_scan.npz", **run())


if __name__ == "__main__":
    main()
