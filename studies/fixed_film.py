"""One fixed film at other pupils and other light levels.

A wearer has one film. Its holes and spacing stay fixed, but the sunlit pupil changes with the scene and between
people. This study holds the hexagonal 12% film (0.9 mm holes) and the commercial film fixed, and moves the pupil.

The pupil comes from the Watson-Yellott formula (1000 deg2 field, both eyes, age 25). The pupil responds to the light
behind the film, so the formula takes the scene luminance times the film's open area. Pupils behind pinhole glasses
are measured 0.5 to 1.2 mm wider than this formula in a dim room. The same eyes without glasses had equally wide pupils
in equally dim light (Kim 2014, data/K_arrays.yaml: 6.2 mm at 5 cd/m2, against 6.0 mm behind the glasses with about
6 cd/m2 at the eye), and in room light their bare pupils sat within 0.2 mm of the formula. So the extra width matches
the same eyes' dim-light pupils; it comes with dim light, not with the holes. A wider pupil behind this film does let in
more light (grid rows at 4000 cd/m2, mean_light), so the light loop of the pupil is not open. The sweep adds -0.5 to
+1.2 mm.

This is not pupil_sensitivity: that study finds a new open area for each pupil, which a wearer cannot do.

At 4000 cd/m2 and no shift, the sampling is the one of ghost_free_case, so that cell gives the same values.
"""
import numpy as np
from pinhole_vision import lattice, sample_offsets, spacing, uniformity, watson_yellott, weights
from ._shared import TRAY, save_json
from .floor_scale import meta
from .ghost_free_case import COMMERCIAL_T, D, DESIGN, L, N_RIPPLE, SEED_RIPPLE
from .pupil_sensitivity import CATEGORIES, category

LUMINANCES = (1000.0, 2000.0, 4000.0, 7000.0, 10000.0)  # scene luminance (cd/m2): shade to beach and snow
SHIFTS = (-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2)  # mm added to the formula pupil
AREA_DEG2, AGE, EYES = 1000.0, 25, 2  # inputs of the Watson-Yellott formula
SUNLIT = 2000.0  # lowest luminance of the sunlit range in the summary (cd/m2)
DIM = 0.5  # a direction is dim when its total light is below this share of one full hole
RHO = 0.05  # Stiles-Crawford constant of film.weights (1/mm2)


def films():
    """Hole centres, pupil positions and open area of the two fixed films."""
    lat, T = DESIGN
    s = float(spacing(lat, T, D))
    return {"design": dict(holes=lattice(lat, s, extent=6 * s + 6, seed=5), offsets=sample_offsets(lat, s, n=N_RIPPLE, seed=SEED_RIPPLE),
                           T=T, spacing=s, layout="hexagonal"),
            "commercial": dict(holes=TRAY, offsets=np.random.default_rng(SEED_RIPPLE).uniform(0, 1, (N_RIPPLE, 2)) * np.array([3.0, 6.0]),
                               T=COMMERCIAL_T, spacing=3.0, layout="staggered rows, 3 mm apart")}


def bare_light(p):
    """Stiles-Crawford weighted area (mm2) of an open pupil of diameter p."""
    return np.pi / (RHO * np.log(10)) * (1 - 10 ** (-RHO * p * p / 4))


def cell(film, lum, shift):
    """Brightness statistics of one fixed film at one luminance and one pupil shift."""
    p = float(watson_yellott(lum * film["T"], AREA_DEG2, AGE, EYES) + shift)
    with np.errstate(invalid="ignore"):  # commercial positions with no light leave the unused main share undefined
        u = uniformity(film["holes"], film["offsets"], p, D)
    w = weights(film["holes"], film["offsets"], p, D, rho=RHO).sum(1)
    tot = w / (np.pi * D * D / 4)
    return dict(L=lum, shift=shift, pupil=p, sp=film["spacing"] / p, ripple=u.ripple, minlight=u.minlight, ghost=u.ghost,
                dim=float(np.mean(tot < DIM)), mean_light=float(tot.mean()), T_eye=float(w.mean() / bare_light(p)))


def span(rows, keys=("pupil", "ripple", "minlight", "dim", "ghost", "mean_light", "T_eye")):
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in keys}


def summarize(grid):
    """Ranges over the luminance sweep (all, and from SUNLIT up), the pupil sweep at 4000 cd/m2 and the whole grid, and the design point in sunlight."""
    out = {}
    for name, rows in grid.items():
        out[name] = dict(luminance_sweep=span([r for r in rows if r["shift"] == 0.0]),
                         sunlit_sweep=span([r for r in rows if r["shift"] == 0.0 and r["L"] >= SUNLIT]),
                         pupil_sweep_4000=span([r for r in rows if r["L"] == L]), whole_grid=span(rows))
    pairs = list(zip(grid["design"], grid["commercial"]))
    assert all((a["L"], a["shift"]) == (b["L"], b["shift"]) for a, b in pairs)
    out["ours_less_ripple"] = dict(cells=sum(a["ripple"] < b["ripple"] for a, b in pairs), of=len(pairs),
                                   at_zero_shift=sum(a["ripple"] < b["ripple"] for a, b in pairs if a["shift"] == 0.0),
                                   commercial_more_even=[[a["L"], a["shift"]] for a, b in pairs if a["ripple"] >= b["ripple"]])
    design = next(r for r in grid["design"] if r["L"] == L and r["shift"] == 0.0)
    com = next(r for r in grid["commercial"] if r["L"] == L and r["shift"] == 0.0)
    out["design_point"] = dict(L=L, design=design["ghost"], commercial=com["ghost"],
                          dim_design=design["dim"], dim_commercial=com["dim"])
    return out


def run():
    spec = films()
    grid = {name: [cell(f, lum, sh) for lum in LUMINANCES for sh in SHIFTS] for name, f in spec.items()}
    return dict(meta=meta("fixed_film", "film", "optics"),
                inputs=dict(d=D, luminances=list(LUMINANCES), shifts_mm=list(SHIFTS), design_L=L, positions=N_RIPPLE, seed=SEED_RIPPLE,
                            pupil=dict(formula="Watson-Yellott 2012", area_deg2=AREA_DEG2, age=AGE, eyes=EYES,
                                       adapting="scene luminance x open area: the pupil responds to the light behind the film",
                                       shifts="added to the formula pupil; pinhole wearers measured 0.5 to 1.2 mm wider in a dim room, as wide as the same eyes' bare pupils in dim light"),
                            dim=f"total light below {DIM} of one full hole", ghost="second-brightest hole at least 0.25 of one full hole",
                            ripple="SD / mean of the total light over pupil positions", T_eye="mean weighted light / weighted light of the open pupil",
                            categories="ISO 12312-1 on the open area: " + ", ".join(f"{k} over {100 * lo:g}%" for lo, k in CATEGORIES),
                            films={k: dict(layout=f["layout"], T=f["T"], spacing_mm=f["spacing"], category=category(f["T"])) for k, f in spec.items()}),
                grid=grid, summary=summarize(grid))


def main():
    out = run(); save_json("fixed_film.json", out)
    for name, rows in out["grid"].items():
        print(f"{name} ({100 * out['inputs']['films'][name]['T']:.1f}%, category {out['inputs']['films'][name]['category']}):")
        for r in rows:
            print(f"  L {r['L']:7.0f}  shift {r['shift']:+.1f}  p {r['pupil']:.2f}  s/p {r['sp']:.3f}  ripple {100 * r['ripple']:5.1f}%  "
                  f"min {r['minlight']:.2f}  dim {100 * r['dim']:5.1f}%  double {100 * r['ghost']:5.1f}%  mean {r['mean_light']:.2f}  T_eye {100 * r['T_eye']:.2f}%")
    s = out["summary"]
    print("design point, sunlight:", s["design_point"], "\nours less ripple:", s["ours_less_ripple"])


if __name__ == "__main__":
    main()
