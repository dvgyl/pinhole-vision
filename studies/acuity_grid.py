"""Letter acuity of both readers for every condition: Holladay's aperture grid, single holes, bare eyes, films, the Kim 2017 trial.

Keys are repr() of the job tuple. Values are [fixed, ideal, censored] plus, where noted, one extra number:
the pupil (bare eye) or the main hole's share of the light (films).
"""
import time
from multiprocessing import Pool
import numpy as np
from pinhole_vision import Eye, lattice, retinal_image, sample_offsets, spacing, watson_yellott, weights
from ._shared import DS, HD, HP, KM, KOFF, LS, MS, PROCESSES, TRAY, observer, save_json

FILM_TS = (0.08, 0.12, 0.18)


def holladay_image(D, p):
    """Holladay's apertures: a hole of diameter p in front of a wider pupil, or the bare pupil from 6.5 mm up."""
    return retinal_image(Eye(D, p + 0.01), np.array([[0.0, 0.0]]), p) if p < 6.5 else retinal_image(Eye(D, p))


def hex_film_image(lat, T, q, M=2.0, L=4000.0, d=0.9):
    """Pupil position q of 36 on a film of open area T in sunlight; None if that position sees almost no light."""
    s = spacing(lat, T, d); p = watson_yellott(L * T, 1000)
    c = lattice(lat, s, extent=6 * s + 6, seed=5); off = sample_offsets(lat, s, n=36, seed=11)[q]
    w = weights(c, off[None, :], p, d)[0]
    return None if w.sum() < 0.02 * np.pi * d * d / 4 else retinal_image(Eye(M, p), c, d, off)


def job(a):
    obs = observer()
    kind = a[0]
    if kind == "hol":
        _, i, j = a
        return a, list(obs.acuity(holladay_image(HD[i], HP[j]), 120.0))
    if kind == "single":
        _, i, j = a
        img = retinal_image(Eye(MS[i], 6.5), np.array([[0.0, 0.0]]), DS[j])
        return a, [list(obs.acuity(img, L)) for L in LS]
    if kind == "naked":
        _, i, k = a; L = LS[k]; p = watson_yellott(L, 1000)
        return a, list(obs.acuity(retinal_image(Eye(MS[i], p)), L)) + [p]
    if kind == "array":
        _, T, lat, q = a
        img = hex_film_image(lat, T, q)
        if img is None:
            return a, [obs.settings.hi, obs.settings.hi, True, 0.0]
        return a, list(obs.acuity(img, 4000.0)) + [img.main_share]
    if kind == "kim":
        _, cond, M, k = a
        if cond == "naked":
            img = retinal_image(Eye(M, 3.5))
        elif cond.startswith("single"):
            off = float(cond.split("_")[1]) if "_" in cond else 0.0
            img = retinal_image(Eye(M, 5.9), np.array([[off, 0.0]]), 0.9)
        else:
            img = retinal_image(Eye(M, 5.3), TRAY, 0.9, KOFF[k])
        return a, list(obs.acuity(img, 85.0))


def jobs():
    out = [("hol", i, j) for i in range(len(HD)) for j in range(len(HP))]
    out += [("single", i, j) for i in range(len(MS)) for j in range(len(DS)) if MS[i] * DS[j] <= 12]
    out += [("naked", i, k) for i in range(len(MS)) for k in range(len(LS))]
    out += [("array", T, lat, q) for T in FILM_TS for lat in ("tri", "square", "random") for q in range(36)]
    out += [("kim", c, M, 0) for M in KM for c in ("naked", "single", "single_1.0", "single_1.5", "single_2.0")]
    out += [("kim", "multi", M, q) for M in KM for q in range(20)]
    return out


def run():
    obs = observer(); st = obs.settings; t0 = time.time(); res = {}
    with Pool(PROCESSES) as pool:
        for n, (a, r) in enumerate(pool.imap(job, jobs(), chunksize=1)):
            res[repr(a)] = r
            if n % 40 == 0:
                print(n, "/", len(jobs()), "%.0f s" % (time.time() - t0), flush=True)
    return {"kappa": obs.kappa, "settings": dict(NC=st.canvas, LO=st.lo, HI=st.hi, NSIZE=st.nsize, NMC=st.nmc),
            "HP": HP, "HD": HD, "MS": MS, "DS": DS, "LS": LS, "KM": KM, "results": res}


def main():
    save_json("acuity_grid.json", run())


if __name__ == "__main__":
    main()
