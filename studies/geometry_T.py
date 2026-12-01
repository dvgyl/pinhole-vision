"""Hexagonal films of 0.9 mm holes in sunlight: brightness statistics over 20 000 pupil positions vs open area T."""
import numpy as np
from pinhole_vision import lattice, spacing, uniformity, watson_yellott
from ._shared import cell_offsets, save_json

D, N, SEED = 0.9, 20000, 2


def run():
    rows = []
    for T in np.round(np.arange(0.06, 0.2001, 0.01), 2):
        T = float(T); s = spacing("tri", T, D); p = watson_yellott(4000 * T, 1000)
        u = uniformity(lattice("tri", s, extent=3 * s + p + 2, seed=5), cell_offsets(s, N, SEED), p, D)
        rows.append(dict(T=T, s=float(s), p=float(p), sp=float(s / p), minlight=u.minlight, ghost=u.ghost, ripple=u.ripple, main_share=u.main_share))
    return rows


def main():
    save_json("geometry_T.json", run())


if __name__ == "__main__":
    main()
