"""Commercial pinhole glasses in sunlight: letter acuity at 36 pupil positions, same observer as acuity_grid.

Each entry is [fixed, ideal, censored, main hole's share of the light, total light in mm2].
"""
import numpy as np
from pinhole_vision import Eye, retinal_image, watson_yellott, weights
from ._shared import TRAY, observer, save_json

L, M, D, T = 4000.0, 2.0, 0.9, 0.0707


def run():
    obs = observer(); p = watson_yellott(L * T, 1000)
    rng = np.random.default_rng(21); offs = np.column_stack([rng.uniform(0, 3, 36), rng.uniform(0, 6, 36)])
    res = []
    for off in offs:
        w = weights(TRAY, off[None, :], p, D)[0]
        if w.sum() < 0.02 * np.pi * D * D / 4:
            res.append([obs.settings.hi, obs.settings.hi, True, 0.0, float(w.sum())]); continue
        img = retinal_image(Eye(M, p), TRAY, D, off)
        res.append(list(obs.acuity(img, L)) + [img.main_share, float(w.sum())])
        print(len(res), round(res[-1][0], 3), round(res[-1][1], 3), flush=True)
    return {"pupil": p, "res": res}


def main():
    save_json("commercial_sun.json", run())


if __name__ == "__main__":
    main()
