"""Coverage limits for any array of copied apertures: point apertures, real holes, and displays.

1. Point apertures. A round pupil (diameter p) moves over a lattice of points (spacing s). f1 is the share of pupil
   positions with exactly one lattice point inside the pupil.
   Closed form. While no point of the plane lies in three discs of radius r = p/2 around lattice points
   (hexagonal p/s <= 2/sqrt(3), square p/s <= sqrt(2)), f1 = 2U - m = (pi r^2 - z L(r, s)) / A. Here m is the mean
   number of points in the pupil, U the share with at least one, z the number of nearest neighbours (6 or 4),
   L(r, s) the area of two discs of radius r whose centres are s apart, and A the cell area.
   Since dL/dr = 4 r acos(s / 2r), the maximum is at acos(s / p) = pi / (2 z), and there
   f1 = z tan(pi / (2 z)) s^2 / (2 A): hexagonal 4 sqrt(3) - 6 at p/s = 1/cos 15 deg, square 2 (sqrt(2) - 1) at
   p/s = 1/cos 22.5 deg.
   Grid. At each midpoint of an n x n grid over the unit cell, the distances d1 <= d2 to the two nearest lattice
   points. Exactly one point is inside the pupil when d1 < r <= d2, so one grid gives f1 at every p/s.
2. Real holes (0.9 mm, `film.weights`) in front of one eye in sunlight. The clean share is the share of pupil
   positions where the eye is clean by the strict rule or the ghost rule of `two_eyes.py`, as a function of the
   spacing. The pupil follows the light of each film (Watson-Yellott, as in `ripple_rule.py`); a second scan keeps
   the pupil of the design film. The brightness ripple (SD / mean of the total light) gives the trade against the
   brightness rule that chose the design film.
3. Displays that copy one exit pupil. Every copy carries the same image, so the image jump between holes and the
   disparity of a shift between the two eyes are zero. The two-eye values of `two_eyes.json` are restated, and the
   square lattice at its own point optimum is added.
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from pinhole_vision import counts, lattice, spacing, transmission, watson_yellott
from pinhole_vision.film import lens_area
from . import two_eyes as te
from ._shared import load_json, save_json
from .floor_scale import DESIGN, meta

LATTICES = {"hexagonal": dict(kind="tri", z=6, cell=np.sqrt(3) / 2, a2=(0.5, np.sqrt(3) / 2), domain=2 / np.sqrt(3)),
            "square": dict(kind="square", z=4, cell=1.0, a2=(0.0, 1.0), domain=np.sqrt(2))}
FABLE = {"hexagonal": dict(f1=0.9282, p_over_s=1.035), "square": dict(f1=0.8285, p_over_s=1.080)}  # stored in round 4 for T38
FABLE_HEX_RANGE_85 = (0.970, 1.120)  # pupil/spacing with f1 >= 0.85, round-4 letters section 4.2
POINT_GRIDS = (500, 1000, 2000)  # grid points per side of the unit cell; the finest gives the stored values
POINT_RATIOS = np.round(np.arange(0.50, 1.6001, 0.005), 4)  # pupil / spacing
THRESHOLD = 0.85
T38_TOL = 1e-3

D = DESIGN["d"]
LUMINANCE, AREA_DEG2 = te.LUMINANCE, te.AREA_DEG2
HOLE_GRID, CHECK_GRID, DESIGN_GRID = 320, 640, 1280
HOLE_RATIOS = np.round(np.arange(0.70, 1.3001, 0.01), 4)  # spacing / pupil
REFINE_STEP, REFINE_HALF = 0.002, 0.01  # finer scan around each maximum
T39_TOL = 0.05
CLEAN_RULES = ("strict", "ghost")
DISPLAY_GRID = 1280


# ----------------------------------------------------------------------------------------------- point apertures

def basis(name, s=1.0):
    return s * np.array([[1.0, 0.0], LATTICES[name]["a2"]])


def closed_form(name, ratio):
    """f1 at pupil/spacing `ratio` (s = 1), or None where three discs overlap and the formula does not hold."""
    lat = LATTICES[name]
    if ratio > lat["domain"] + 1e-12:
        return None
    r = ratio / 2
    return float((np.pi * r * r - lat["z"] * lens_area(r, r, np.array([1.0]))[0]) / lat["cell"])


def optimum(name):
    """The exact maximum of f1: p/s = 1 / cos(pi / 2z), f1 = z tan(pi / 2z) / (2 A)."""
    lat = LATTICES[name]
    t = np.pi / (2 * lat["z"])
    return dict(p_over_s=float(1 / np.cos(t)), f1=float(lat["z"] * np.tan(t) / (2 * lat["cell"])))


def nearest_two(name, n, chunk=1 << 17):
    """Distances from the n x n midpoints of the unit cell (s = 1) to the nearest and the second-nearest lattice point."""
    B = basis(name)
    f = (np.arange(n) + 0.5) / n
    i, j = np.meshgrid(f, f, indexing="ij")
    pts = np.column_stack([i.ravel(), j.ravel()]) @ B
    m = np.arange(-2, 4)
    lat = (m[:, None, None] * B[0] + m[None, :, None] * B[1]).reshape(-1, 2)
    out = np.empty((len(pts), 2))
    for k in range(0, len(pts), chunk):
        x = pts[k:k + chunk]
        dist = np.hypot(x[:, None, 0] - lat[None, :, 0], x[:, None, 1] - lat[None, :, 1])
        out[k:k + chunk] = np.sort(np.partition(dist, 1, axis=1)[:, :2], axis=1)
    return np.sort(out[:, 0]), np.sort(out[:, 1])


def grid_f1(d1, d2, ratio):
    """Share of grid positions with d1 < r <= d2, for each pupil/spacing in `ratio`."""
    r = np.asarray(ratio) / 2
    return (np.searchsorted(d1, r, "left") - np.searchsorted(d2, r, "left")) / len(d1)


def point_lattice(name):
    lat, opt = LATTICES[name], optimum(name)
    num = minimize_scalar(lambda x: -closed_form(name, x), bounds=(1.0, lat["domain"]), method="bounded", options=dict(xatol=1e-10))
    grids = {n: nearest_two(name, n) for n in POINT_GRIDS}
    d1, d2 = grids[POINT_GRIDS[-1]]
    fine = np.round(np.arange(0.90, 1.2001, 0.0005), 5)
    g_fine = grid_f1(d1, d2, fine)
    closed = [closed_form(name, x) for x in POINT_RATIOS]
    grid = grid_f1(d1, d2, POINT_RATIOS)
    inside = np.array([c is not None for c in closed])
    diff = np.abs(np.array([c if c is not None else np.nan for c in closed]) - grid)
    out = dict(z=lat["z"], cell_area_s2=float(lat["cell"]), closed_form_domain_p_over_s=float(lat["domain"]),
               optimum=dict(**opt, numerical_p_over_s=float(num.x), numerical_f1=float(-num.fun),
                            grid=dict(p_over_s=float(fine[np.argmax(g_fine)]), f1=float(g_fine.max()),
                                      at_exact_optimum={str(n): float(grid_f1(*grids[n], opt["p_over_s"])) for n in POINT_GRIDS})),
               curve=dict(p_over_s=POINT_RATIOS.tolist(), closed_form=closed, grid=grid.tolist()),
               grid_check=dict(max_abs_difference=float(np.nanmax(diff)), at_p_over_s=float(POINT_RATIOS[np.nanargmax(diff)]),
                               by_grid={str(n): float(np.nanmax(np.abs(np.array([c if c is not None else np.nan for c in closed])
                                                                       - grid_f1(*grids[n], POINT_RATIOS)))) for n in POINT_GRIDS}),
               beyond_domain_grid_max=float(grid[~inside].max()) if (~inside).any() else None)
    f = lambda x: closed_form(name, x) - THRESHOLD
    if opt["f1"] >= THRESHOLD:
        assert f(lat["domain"]) < 0 and out["beyond_domain_grid_max"] < THRESHOLD  # the range ends inside the domain
        lo, hi = brentq(f, 0.5, opt["p_over_s"], xtol=1e-12), brentq(f, opt["p_over_s"], lat["domain"], xtol=1e-12)
        above = fine[g_fine >= THRESHOLD]
        out["range_85"] = dict(p_over_s=[lo, hi], relative_to_optimum=[lo / opt["p_over_s"] - 1, hi / opt["p_over_s"] - 1],
                               grid_p_over_s=[float(above.min()), float(above.max())])
    else:
        out["range_85"] = dict(p_over_s=None, max_f1=opt["f1"], note="f1 never reaches the threshold")
    del grids, d1, d2
    return out


def t38(points, two_eyes):
    hex_two_eyes = 1 - two_eyes["films"]["hex_exactly_one"]["rules"]["point"]["one_eye"]
    rows = {}
    for name, res in points.items():
        opt = res["optimum"]
        rows[name] = dict(closed_form_f1=opt["f1"], closed_form_p_over_s=opt["p_over_s"], grid_f1=opt["grid"]["at_exact_optimum"][str(POINT_GRIDS[-1])],
                          fable_f1=FABLE[name]["f1"], fable_p_over_s=FABLE[name]["p_over_s"],
                          closed_vs_grid_curve=res["grid_check"]["max_abs_difference"],
                          closed_vs_fable=abs(opt["f1"] - FABLE[name]["f1"]))
    rows["hexagonal"]["two_eyes_grid_f1"] = hex_two_eyes
    rows["hexagonal"]["closed_vs_two_eyes"] = abs(points["hexagonal"]["optimum"]["f1"] - hex_two_eyes)
    checks = [r[k] for r in rows.values() for k in ("closed_vs_grid_curve", "closed_vs_fable")] + [rows["hexagonal"]["closed_vs_two_eyes"]]
    return dict(criterion=f"closed form against grid within {T38_TOL} over the whole closed-form domain, and against the stored "
                          "92.82% and 82.85%", tolerance=T38_TOL, rows=rows, largest_difference=max(checks),
                **{"pass": bool(max(checks) <= T38_TOL)})


# ----------------------------------------------------------------------------------------------- real holes, one eye

def sunlit_pupil(kind, s):
    return float(watson_yellott(LUMINANCE * transmission(kind, s, D), AREA_DEG2))


def design_film():
    s = float(spacing("tri", DESIGN["T"], D))
    return s, sunlit_pupil("tri", s)


def make_film(name, ratio, pupil):
    """Film of lattice `name` at spacing/pupil `ratio`. pupil: "own" (the film's sunlit pupil) or "design" (the design film's)."""
    kind = LATTICES[name]["kind"]
    if pupil == "own":
        s = brentq(lambda s: s - ratio * sunlit_pupil(kind, s), 0.3, 10.0, xtol=1e-13)
        p = sunlit_pupil(kind, s)
    else:
        p = design_film()[1]
        s = ratio * p
    a1, a2 = basis(name, s)
    return te.Film.build(lattice(kind, s, extent=6 * s + 6), a1, a2, p, D), s


def evaluate(film, s, kind, n):
    st = film.state(film.grid(n))
    fails = film.fails(st)
    tot = st["total"]
    row = dict(s_mm=float(s), p_mm=float(film.p), s_over_p=float(s / film.p), T=float(transmission(kind, s, D)),
               clean={rule: float(1 - b.mean()) for rule, b in fails.items() if rule in (*CLEAN_RULES, "point")},
               dark=float(fails["dark"].mean()), ripple=float(tot.std() / tot.mean()), min_light=float(tot.min()))
    del st, fails
    return row


def scan(name, pupil):
    kind = LATTICES[name]["kind"]
    rows = [evaluate(*make_film(name, x, pupil), kind, HOLE_GRID) for x in HOLE_RATIOS]
    best = {}
    for rule in CLEAN_RULES:
        k = int(np.argmax([r["clean"][rule] for r in rows]))
        fine = np.round(np.arange(HOLE_RATIOS[k] - REFINE_HALF, HOLE_RATIOS[k] + REFINE_HALF + 1e-9, REFINE_STEP), 4)
        ref = [evaluate(*make_film(name, x, pupil), kind, HOLE_GRID) for x in fine]
        j = int(np.argmax([r["clean"][rule] for r in ref]))
        near = [r for r in rows if r["clean"][rule] >= rows[k]["clean"][rule] - 0.01]
        best[rule] = dict(scan=rows[k], refined=ref[j], refine_ratios=fine.tolist(), refine_clean=[r["clean"][rule] for r in ref],
                          within_1_point_s_over_p=[min(r["s_over_p"] for r in near), max(r["s_over_p"] for r in near)])
    return dict(curve=rows, best=best)


def real_holes():
    s12, p12 = design_film()
    design = te.Film.build(lattice("tri", s12, extent=6 * s12 + 6), *basis("hexagonal", s12), p12, D)
    design_rows = {str(n): evaluate(design, s12, "tri", n) for n in (HOLE_GRID, CHECK_GRID, DESIGN_GRID)}
    scans = {name: {pupil: scan(name, pupil) for pupil in ("own", "design")} for name in LATTICES}
    check = {}
    for rule in CLEAN_RULES:
        x = scans["hexagonal"]["own"]["best"][rule]["refined"]["s_over_p"]
        film, s = make_film("hexagonal", x, "own")
        check[rule] = dict(s_over_p=x, **{str(n): evaluate(film, s, "tri", n)["clean"][rule] for n in (HOLE_GRID, CHECK_GRID)})
    return dict(design=dict(s_mm=s12, p_mm=p12, s_over_p=s12 / p12, by_grid=design_rows), scans=scans, grid_check=check)


def t39(holes, ripple_rule):
    design = holes["design"]["by_grid"][str(HOLE_GRID)]
    sp_design = holes["design"]["s_over_p"]
    rows = {}
    for pupil in ("own", "design"):
        for rule in CLEAN_RULES:
            b = holes["scans"]["hexagonal"][pupil]["best"][rule]["refined"]
            rows[f"{rule}_{pupil}_pupil"] = dict(s_over_p_max=b["s_over_p"], relative_to_design=b["s_over_p"] / sp_design - 1,
                                                 within_tolerance=bool(abs(b["s_over_p"] / sp_design - 1) <= T39_TOL),
                                                 clean_max=b["clean"][rule], clean_design=design["clean"][rule],
                                                 clean_gain_points=100 * (b["clean"][rule] - design["clean"][rule]),
                                                 ripple_max=b["ripple"], ripple_design=design["ripple"], T_max=b["T"], T_design=design["T"],
                                                 p_max_mm=b["p_mm"], s_max_mm=b["s_mm"], min_light_max=b["min_light"], min_light_design=design["min_light"])
    primary = [rows[f"{rule}_own_pupil"]["within_tolerance"] for rule in CLEAN_RULES]
    rr = ripple_rule["2.0"]["best"]
    return dict(criterion=f"hexagonal film, one eye, pupil from the film's own light: the clean-share maximum lies within "
                          f"{100 * T39_TOL:g}% of the design spacing (s/p {sp_design:.3f}) for the strict and the ghost rule. "
                          "If not, the trade between clean share and even brightness must be stated.",
                tolerance=T39_TOL, design_s_over_p=sp_design, design_grid=HOLE_GRID, brightness_rule=dict(source="ripple_rule.json: 2.0.best", s_over_p=rr["sp"], T=rr["T"],
                                                                                     ripple=rr["ripple"], ghost=rr["ghost"]),
                rows=rows, trade_statement_required=not all(primary), **{"pass": bool(all(primary))})


# ----------------------------------------------------------------------------------------------- displays, two eyes

def display_square_point():
    """Square lattice at its point optimum: one-eye failure and both-eye failure at every shift, point rule."""
    name, opt = "square", optimum("square")
    p = design_film()[1]
    s = p / opt["p_over_s"]
    film = te.Film.build(lattice("square", s, extent=6 * s + 6), *basis(name, s), p, D)
    n = DISPLAY_GRID
    b = (counts(film.holes, film.grid(n), p) != 1).reshape(n, n)
    C = te.autocorrelation(b)
    stats = te.shifts_stats(film, b.ravel(), C)
    return dict(s_mm=s, p_mm=p, p_over_s=opt["p_over_s"], grid=n, rule="point",
                **{k: stats[k] for k in ("one_eye", "zero_shift", "mean_over_shifts", "best", "best_shift_mm", "best_shift_length_mm",
                                         "shifts_below_0p1pct")})


def display(two_eyes):
    keys = ("one_eye", "zero_shift", "mean_over_shifts", "best", "best_shift_length_mm")
    films = {}
    for name, f in two_eyes["films"].items():
        films[name] = dict(s_mm=f["s_mm"], p_mm=f["p_mm"], p_over_s=f["p_mm"] / f["s_mm"], film_jump_arcmin=f["jump_arcmin"],
                           rules={rule: {k: f["rules"][rule][k] for k in keys} for rule in ("point", *CLEAN_RULES)},
                           film_shift_disparity_arcmin={rule: f["rules"][rule]["shift_disparity_arcmin"] for rule in CLEAN_RULES},
                           ipd_spread={rule: f["rules"][rule]["alignment"]["ipd"] for rule in CLEAN_RULES})
    return dict(source="two_eyes.json", source_code=two_eyes["meta"]["code"],
                note="In a display every copy of the exit pupil carries the same image: the image jump and the disparity of a shift are zero. "
                     "The shares of failing positions are geometry and stay as computed for the film.",
                bound={rule: two_eyes["bound"][rule]["fraction"] for rule in CLEAN_RULES}, films=films,
                square_point_optimum=display_square_point())


def run():
    two_eyes, ripple_rule = load_json("two_eyes.json"), load_json("ripple_rule.json")
    points = {name: point_lattice(name) for name in LATTICES}
    holes = real_holes()
    s12, p12 = design_film()
    return dict(meta=meta("lattice_limits", "film"),
                inputs=dict(d=D, luminance=LUMINANCE, area_deg2=AREA_DEG2, design_T=DESIGN["T"], design_s_mm=s12, design_p_mm=p12,
                            eye=dict(pupil="watson_yellott(luminance * T, area_deg2), age 25, two eyes", stiles_crawford_rho=0.05),
                            rules={k: te.RULES[k].text for k in CLEAN_RULES}, point_rule="exactly one hole centre inside the pupil",
                            dark=te.DARK, point_grids=list(POINT_GRIDS), hole_grid=HOLE_GRID, check_grid=CHECK_GRID, design_grid=DESIGN_GRID,
                            hole_ratios=[float(HOLE_RATIOS[0]), float(HOLE_RATIOS[-1]), 0.01], refine_step=REFINE_STEP,
                            threshold=THRESHOLD, fable=FABLE, fable_hex_range_85=FABLE_HEX_RANGE_85,
                            read=dict(two_eyes=two_eyes["meta"]["code"], ripple_rule="ripple_rule.json: 2.0.best")),
                point=points, T38=t38(points, two_eyes), real_holes=holes, T39=t39(holes, ripple_rule), display=display(two_eyes))


def main():
    out = run(); save_json("lattice_limits.json", out)
    for name, r in out["point"].items():
        o = r["optimum"]
        rng = r["range_85"]["p_over_s"]
        print(f"{name}: f1 max {100 * o['f1']:.4f}% at p/s {o['p_over_s']:.4f} (grid {100 * o['grid']['f1']:.4f}% at {o['grid']['p_over_s']:.4f}); "
              f"closed vs grid {r['grid_check']['max_abs_difference']:.2e}; >= 85%: {None if rng is None else [round(x, 4) for x in rng]}")
    print(f"T38 {'PASS' if out['T38']['pass'] else 'FAIL'} (largest difference {out['T38']['largest_difference']:.2e})")
    d = out["real_holes"]["design"]["by_grid"][str(HOLE_GRID)]
    print(f"design film s/p {d['s_over_p']:.4f}: clean strict {100 * d['clean']['strict']:.2f}%, ghost {100 * d['clean']['ghost']:.2f}%, ripple {100 * d['ripple']:.2f}%")
    for k, r in out["T39"]["rows"].items():
        print(f"  {k}: max at s/p {r['s_over_p_max']:.3f} ({100 * r['relative_to_design']:+.1f}%), clean {100 * r['clean_max']:.2f}% "
              f"(design {100 * r['clean_design']:.2f}%), ripple {100 * r['ripple_max']:.1f}% (design {100 * r['ripple_design']:.1f}%), T {100 * r['T_max']:.1f}%")
    for name in LATTICES:
        for rule in CLEAN_RULES:
            b = out["real_holes"]["scans"][name]["own"]["best"][rule]["refined"]
            print(f"  {name} own pupil {rule}: max clean {100 * b['clean'][rule]:.2f}% at s/p {b['s_over_p']:.3f}")
    print(f"T39 {'PASS' if out['T39']['pass'] else 'FAIL'}; trade statement required: {out['T39']['trade_statement_required']}")
    sq = out["display"]["square_point_optimum"]
    print(f"display, square point optimum: one eye {100 * sq['one_eye']:.2f}%, best shift both {100 * sq['best']:.3f}%")


if __name__ == "__main__":
    main()
