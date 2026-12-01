"""Light-only darkness rule: for each prescription's best hole, the open area that makes sunlit brightness most even
while fewer than half of the pupil positions see a double image."""
import numpy as np
from pinhole_vision import lattice, spacing, uniformity, watson_yellott
from ._shared import cell_offsets, load_json, load_keyed, save_json

PRESCRIPTIONS = (1.0, 2.0, 3.0, 4.0, 6.0)


def metrics(d, T, n=6000, seed=2):
    s = spacing("tri", T, d); p = watson_yellott(4000 * T, 1000)
    u = uniformity(lattice("tri", s, extent=3 * s + p + 2, seed=5), cell_offsets(s, n, seed), p, d)
    return dict(T=float(T), s=float(s), p=float(p), sp=float(s / p), ripple=u.ripple, minlight=u.minlight, ghost=u.ghost)


def run():
    grid = load_json("acuity_grid.json"); R = load_keyed("acuity_grid.json")
    MS, DS, LS = grid["MS"], grid["DS"], grid["LS"]
    out = {}
    for M in PRESCRIPTIONS:
        i = MS.index(M)
        d = DS[int(np.argmin([R[("single", i, j)][LS.index(120.0)][0] if ("single", i, j) in R else 9 for j in range(len(DS))]))]
        rows = [metrics(d, T) for T in np.linspace(0.9069 * (d / (1.2 * 3.0)) ** 2, 0.9069 * (d / (0.72 * 2.6)) ** 2, 41)]
        best = min((r for r in rows if r["ghost"] < 0.5), key=lambda r: r["ripple"])
        out[str(M)] = dict(d=d, best=best, curve=rows)
    return out


def main():
    out = run(); save_json("ripple_rule.json", out)
    for M, r in out.items():
        b = r["best"]; print(f"M={float(M):.0f} d={r['d']} T={b['T']:.4f} s={b['s']:.3f} s/p={b['sp']:.3f} ripple {b['ripple']:.3f} ghosted {b['ghost']:.2f}")


if __name__ == "__main__":
    main()
