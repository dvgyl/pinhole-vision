"""Letter canvas convergence: four representative cells at the standard 768 px canvas and at 1024 px."""
import numpy as np
from pinhole_vision import Eye, lattice, retinal_image, sample_offsets, spacing, watson_yellott
from ._shared import TRAY, observer, save_json


def cell(name):
    if name == "pinhole -2D 0.9mm 120":
        return retinal_image(Eye(2.0, 6.5), np.array([[0.0, 0.0]]), 0.9), 120.0
    if name == "bare -2D 4mm 120":
        return retinal_image(Eye(2.0, 4.01), np.array([[0.0, 0.0]]), 4.0), 120.0
    if name == "hex film -2D sun":
        s = spacing("tri", 0.12, 0.9); p = watson_yellott(480, 1000)
        c = lattice("tri", s, extent=6 * s + 6, seed=5)
        return retinal_image(Eye(2.0, p), c, 0.9, sample_offsets("tri", s, n=36, seed=11)[3]), 4000.0
    if name == "commercial -4D 85":
        return retinal_image(Eye(4.0, 5.3), TRAY, 0.9, np.array([1.1, 2.3])), 85.0


def run():
    out = {}
    for name in ("pinhole -2D 0.9mm 120", "bare -2D 4mm 120", "hex film -2D sun", "commercial -4D 85"):
        img, L = cell(name)
        out[name] = [(nc, round(a.fixed, 3), round(a.ideal, 3)) for nc in (768, 1024) for a in [observer(nc).acuity(img, L)]]
        print(name, out[name], flush=True)
    return out


def main():
    save_json("convergence.json", run())


if __name__ == "__main__":
    main()
