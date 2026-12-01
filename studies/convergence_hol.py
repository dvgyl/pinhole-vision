"""Holladay cells with large thresholds, recomputed on a 1024 px letter canvas (the grid's RMS depends on them).

Each entry is [defocus, aperture, fixed at 768, fixed at 1024, ideal at 768, ideal at 1024].
"""
from multiprocessing import Pool
from ._shared import HD, HP, PROCESSES, load_keyed, observer, save_json
from .acuity_grid import holladay_image


def cells():
    R = load_keyed("acuity_grid.json")
    return [(i, j) for i in range(len(HD)) for j in range(len(HP)) if 0.6 <= R[("hol", i, j)][0] < 1.29 or 0.6 <= R[("hol", i, j)][1] < 1.29]


def job(c):
    i, j = c; R = load_keyed("acuity_grid.json")
    a = observer(1024).acuity(holladay_image(HD[i], HP[j]), 120.0)
    return c, (HD[i], HP[j], R[("hol", i, j)][0], a.fixed, R[("hol", i, j)][1], a.ideal)


def run():
    with Pool(PROCESSES) as pool:
        return {str(c): r for c, r in pool.imap(job, cells())}


def main():
    save_json("convergence_hol.json", run())


if __name__ == "__main__":
    main()
