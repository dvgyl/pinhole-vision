"""Share of pupil positions holding 0, 1 or at least 2 hole centres, vs spacing / pupil diameter, for three layouts."""
import numpy as np
from pinhole_vision import counts, lattice, sample_offsets
from ._shared import save_npz

RATIOS = np.round(np.arange(0.5, 2.01, 0.02), 3)


def run():
    res = {}
    for kind in ["tri", "square", "random"]:
        P = np.zeros((len(RATIOS), 3))
        reps = 6 if kind == "random" else 1
        for i, s in enumerate(RATIOS):
            acc = np.zeros(3)
            for rep in range(reps):
                n = counts(lattice(kind, s, extent=8 * s + 3, seed=rep), sample_offsets(kind, s, n=20000, seed=rep + 7), 1.0)
                acc += [np.mean(n == 0), np.mean(n == 1), np.mean(n >= 2)]
            P[i] = acc / reps
        res[kind] = P
    return dict(ratios=RATIOS, **res)


def main():
    out = run(); save_npz("geometry_scan.npz", **out)
    for kind in ("tri", "square", "random"):
        j = np.argmax(out[kind][:, 1]); print(kind, "max P1 = %.3f at s/p = %.2f" % (out[kind][j, 1], RATIOS[j]))


if __name__ == "__main__":
    main()
