"""Brightness variation (SD / mean) across a 40 degree, 3:2 field seen through 12% films of three layouts in sunlight."""
import numpy as np
from pinhole_vision import field_weights, lattice, spacing, watson_yellott
from ._shared import save_json

M, L, D, T, FOV, SHAPE = 2.0, 4000.0, 0.9, 0.12, 40.0, (1024, 1536)


def run():
    p = watson_yellott(L * T, 1000); out = {}
    for kind in ("random", "square", "tri"):
        s = spacing(kind, T, D)
        w = field_weights(SHAPE, FOV, M, p, D, lattice(kind, s, extent=6 * s + 6, seed=5), offset=(0.4, 0.25))
        out[kind] = float(np.std(w) / np.mean(w))
    return out


def main():
    out = run(); save_json("view_ripple.json", out); print(out)


if __name__ == "__main__":
    main()
