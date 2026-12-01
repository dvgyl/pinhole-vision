"""Raw psychometric curves for threshold-rule sensitivity, and Kim 2017 pupil-size variation."""
import time
from multiprocessing import Pool
import numpy as np
from pinhole_vision import Eye, retinal_image
from ._shared import DS, HD, HP, KM, KOFF, PROCESSES, TRAY, observer, save_json
from .acuity_grid import hex_film_image, holladay_image


def curves(img, L):
    obs = observer()
    return {"fixed": obs.curve(img, L), "ideal": obs.curve(img, L, ideal=True)}


def job(a):
    kind = a[0]
    if kind == "psy_hol":
        _, i, j = a
        return a, curves(holladay_image(HD[i], HP[j]), 120.0)
    if kind == "psy_single":
        _, d, L = a
        return a, curves(retinal_image(Eye(2.0, 6.5), np.array([[0.0, 0.0]]), d), L)
    if kind == "psy_hex":
        _, q = a
        return a, curves(hex_film_image("tri", 0.12, q), 4000.0)
    if kind == "kimp":
        _, cond, pup, M, q = a
        img = retinal_image(Eye(M, pup)) if cond == "naked" else retinal_image(Eye(M, pup), TRAY, 0.9, KOFF[q])
        return a, list(observer().acuity(img, 85.0))


def jobs():
    out = [("psy_hol", i, j) for i in range(1, len(HD)) for j in range(len(HP))]
    out += [("psy_single", d, L) for d in DS if d <= 2.0 for L in (120.0, 4000.0)]
    out += [("psy_hex", q) for q in range(36)]
    out += [("kimp", "naked", pup, M, 0) for pup in (3.0, 4.0) for M in KM]
    out += [("kimp", "multi", pup, M, q) for pup in (4.6, 6.0) for M in KM for q in range(20)]
    return out


def run():
    t0 = time.time(); res = {}
    with Pool(PROCESSES) as pool:
        for n, (a, r) in enumerate(pool.imap(job, jobs(), chunksize=1)):
            res[repr(a)] = r
            if n % 25 == 0:
                print(n, "/", len(jobs()), "%.0f s" % (time.time() - t0), flush=True)
    return {"sizes": list(observer().settings.sizes), "results": res}


def main():
    save_json("robustness.json", run())


if __name__ == "__main__":
    main()
