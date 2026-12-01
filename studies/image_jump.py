"""How far and how often the image jumps when the eye turns behind a film.

The main image comes from the hole nearest the pupil centre. When the eye turns by an angle g (radians), the pupil
moves over the film by (v + l) g, with v the film-to-pupil distance and l the distance from the pupil to the eye's
centre of rotation. Each time the nearest hole changes, the image jumps by the angle between the images of two
neighbouring holes, M s (radians, M in dioptres, s in metres).

For a random direction of gaze, the nearest hole changes 4/(pi s) times per mm on a hexagonal or square lattice
(Cauchy-Crofton: (2/pi) x cell-edge length per area, which is 2/s for both). The study checks this by walking straight
paths over each film and counting the changes.
"""
import numpy as np
from scipy.spatial import cKDTree
from pinhole_vision import ARCMIN, DEG, Eye, lattice, spacing
from ._shared import TRAY, load_json, save_json
from .floor_scale import meta

V_MM = Eye(0.0, 1.0).vertex_mm  # film to entrance pupil (mm)
L_ROT_MM = 10.5  # entrance pupil to centre of rotation (mm): rotation centre about 13.5 mm, entrance pupil about 3.0 mm behind the cornea
GAZE_DEG = 10.0
PATHS, PATH_MM, STEP_MM, SEED = 500, 30.0, 0.005, 3


def changes_per_mm(centres, cell, angles=None, paths=PATHS, seed=SEED):
    """Mean number of nearest-hole changes per mm along straight paths (random centre in one cell, random direction)."""
    rng = np.random.default_rng(seed)
    tree = cKDTree(centres)
    t = np.arange(0.0, PATH_MM, STEP_MM) - PATH_MM / 2  # centred on the start, so a path stays on a finite layout
    start = rng.uniform(0, 1, (paths, 2)) * np.asarray(cell)
    ang = rng.uniform(0, np.pi, paths) if angles is None else np.resize(np.asarray(angles, float), paths)
    n = np.empty(paths)
    for k in range(paths):
        pts = start[k] + t[:, None] * np.array([np.cos(ang[k]), np.sin(ang[k])])
        n[k] = np.count_nonzero(np.diff(tree.query(pts)[1]))
    rate = n / PATH_MM
    return float(rate.mean()), float(rate.std(ddof=1) / np.sqrt(paths))


def film(M, d, s, centres=None, cell=None, kind="tri"):
    centres = lattice(kind, s, extent=PATH_MM + 4 * s + 4, seed=0) if centres is None else centres
    cell = (s, s * np.sqrt(3)) if cell is None else cell
    mean, se = changes_per_mm(centres, cell)
    along, _ = changes_per_mm(centres, cell, angles=[0.0], paths=100)
    across, _ = changes_per_mm(centres, cell, angles=[np.pi / 2], paths=100)
    per_deg = mean * (V_MM + L_ROT_MM) * DEG
    return dict(M=M, d=d, s=float(s), jump_arcmin=float(M * s * 1e-3 / ARCMIN), changes_per_mm=mean, changes_per_mm_se=se,
                changes_per_mm_rows=along, changes_per_mm_across=across, crofton_per_mm=float(4 / (np.pi * s)) if kind == "tri" else None,
                jumps_per_10deg=float(per_deg * GAZE_DEG), degrees_between_jumps=float(1 / per_deg))


def run():
    rip = load_json("ripple_rule.json")
    films = {f"rule_{float(k):g}": film(float(k), r["d"], r["best"]["s"]) for k, r in rip.items()}
    films["in_use_2"] = film(2.0, 0.9, float(spacing("tri", 0.12, 0.9)))
    films["commercial_2"] = film(2.0, 0.9, 3.0, centres=TRAY, cell=(3.0, 6.0), kind="staggered")
    return dict(meta=meta("image_jump", "film"),
                inputs=dict(v_mm=V_MM, l_rotation_mm=L_ROT_MM, gaze_deg=GAZE_DEG, mm_per_deg=float((V_MM + L_ROT_MM) * DEG), paths=PATHS,
                            path_mm=PATH_MM, step_mm=STEP_MM, seed=SEED, active_hole="nearest hole centre to the pupil centre", reads=["ripple_rule.json"]),
                films=films)


def main():
    out = run(); save_json("image_jump.json", out)
    for k, f in out["films"].items():
        print(f"{k:13s} M {f['M']:g} s {f['s']:.3f} mm: jump {f['jump_arcmin']:.1f}', {f['changes_per_mm']:.3f}/mm (Crofton {f['crofton_per_mm']}),"
              f" {f['jumps_per_10deg']:.2f} jumps per 10 deg, one every {f['degrees_between_jumps']:.1f} deg")


if __name__ == "__main__":
    main()
