"""Brightness theory of a film of holes (`pinhole_vision.pattern`), checked against the library, and its limits.

The ripple of a lattice is sqrt(sum over G != 0 of F(G)^2) / F(0), with F the Fourier transform of one hole's light.

- T40a: the light of `film.py` (hole area inside the pupil times the Stiles-Crawford weight at the hole centre). The
  closed form against `film.uniformity`, against the stored curves of lattice_limits.json, and, as a Fourier series,
  at the stored pupil positions of ripple_rule.json.
- T40b: the true light (the weight integrated over each hole, as optics.py does). The closed form F = W H against a
  direct sum of the exact light of each hole, and against the throughput of `optics.aperture` on its pixel grid.
- T41: the first-shell rule s/p = 2 pi / (sqrt(3) x1). x1 is the first zero of the window transform, in k p / 2.
- T42: all lattice shapes. T43: seven layouts at equal open area, clean share against ripple. T44: the window
  statement. EB: the even-brightness spacing against the pupil. MC: the closed forms of random layouts.

The paper uses the true light. Every test and criterion is fixed in TESTS before the run. A failed test stays in the result.
"""
import inspect
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from pinhole_vision import Eye, Grid, STANDARD_GRID, lattice, spacing, transmission, uniformity, watson_yellott
from pinhole_vision import pattern as pt
from pinhole_vision.film import weights
from pinhole_vision.optics import aperture
from . import ripple_rule, two_eyes as te
from ._shared import cell_offsets, load_json, save_json
from .floor_scale import DESIGN, meta

TESTS = dict(
    T40a=dict(claim="The reciprocal-lattice sum is the library's ripple",
              what="Light of film.py. Closed form against film.uniformity on a 64 x 64 grid of one cell, hexagonal and square, design pupil, "
                   "0.9 mm holes, s/p 0.70 to 1.20 in steps of 0.005; against the stored design-pupil curves of lattice_limits.json; and the "
                   "Fourier series at the 6000 stored pupil positions of the -2 D film of ripple_rule.json against its stored ripple",
              tolerance=1e-4, position_tolerance=0.005,
              passed_if="every difference at most 1e-4 (ripple), and both methods put the grid minimum at the same s/p (within 0.005)"),
    T40b=dict(claim="The reciprocal-lattice sum with the true Stiles-Crawford light",
              what="(i) Closed form F = W H against the direct sum of the exact light of each hole on a 64 x 64 grid, hexagonal and square, "
                   "design pupil, s/p 0.70 to 1.20. (ii) Throughput of optics.aperture (pixel 10/1024 mm) at 16 x 16 positions of one cell, "
                   "hexagonal, s/p 0.85 to 0.97 in steps of 0.005",
              tolerance=1e-4, position_tolerance=0.005, optics_tolerance=0.005, optics_light_tolerance=0.02, optics_position_tolerance=0.01,
              passed_if="(i) every difference at most 1e-4 and the same grid minimum; (ii) the optics.py ripple within 0.005 of the exact light "
                        "at the same positions, each position's total light within 2%, and the optics.py minimum within 0.01 in s/p of the "
                        "closed-form minimum"),
    T41=dict(claim="First-shell rule",
             what="s/p of the exact ripple minimum (hexagonal, s/p 0.70 to 1.20, design pupil) against 2 pi / (sqrt(3) x1), for d/p = 0 to "
                  "0.40 in steps of 0.05, hard pupil and Stiles-Crawford pupil",
             tolerance=0.02, passed_if="all 18 within 2% (relative)"),
    T42=dict(claim="The hexagonal lattice has the most even brightness of all lattices",
             what="Smallest ripple over the density (true light, design pupil, d/p = 0.33) for 40 x 40 lattice shapes a1 = (1, 0), "
                  "a2 = (x, y), 0 <= x <= 1/2, sqrt(1 - x^2) <= y <= 2.5. The density runs over the cell areas of hexagonal s/p 0.70 to 1.20",
             tolerance=0.002, passed_if="no shape has a smallest ripple lower than the hexagonal one by more than 0.002 (0.2 points)"),
    T43=dict(claim="The hexagonal lattice is best on both measures",
             what="At T = 6, 8, 10, 12, 15, 18%: clean share (ghost rule, true light) and ripple (closed form) of the hexagonal, square and "
                  "commercial lattices (centred rectangular, rows one pitch apart), random holes, and the hexagonal lattice with random shifts "
                  "of 5, 10 and 20% of s. 0.9 mm holes, the sunlit pupil of each film",
             passed_if="(a) at every T no layout has both a higher clean share and a lower ripple than the hexagonal lattice; (b) at the "
                       "three T of ghost_free_case.json the clean share orders hexagonal > square > random, the stored order"),
    T44=dict(claim="The window is narrower than the normal change of the pupil",
             what="Hexagonal film, 0.9 mm holes, with the spacing that puts the most pupils of a normal spread (SD 0.4 mm about the "
                  "film's sunlit formula pupil) inside the 85% window of lattice_limits.json; and the pupil change from 1000 to "
                  "10 000 cd/m2 behind that film against the window width",
             max_share=0.5, sd_mm=0.4, passed_if="share below 50%, and the pupil change wider than the window"),
    EB=dict(claim="The even-brightness spacing falls with the pupil, and the first-shell rule tracks it",
            what="s/p of the deepest ripple minimum in 0.70 to 1.20 (hexagonal, true light, 0.9 mm holes) for pupils 2.0 to 6.0 mm in "
                 "steps of 0.1 mm, against 2 pi / (sqrt(3) x1(p))",
            tolerance=0.005, passed_if="all within 0.5% (relative)"),
    MC=dict(claim="The structure-factor ripple of random layouts",
            what="Closed form against Monte Carlo (32 films x 4096 positions) for random holes and the shifted lattices at every T of T43",
            tolerance=0.05, passed_if="every Monte Carlo ripple within 5% (relative) of the closed form"),
)

SP = np.round(np.arange(0.70, 1.2001, 0.005), 4)  # spacing / pupil
KMAX, DK = 100.0, 0.002  # table of F (1/mm); KMAX_CHECK repeats the minima to show convergence
KMAX_CHECK = 150.0
DIRECT_GRID = 64
OPTICS_GRID = 16
OPTICS_SP = np.round(np.arange(0.85, 0.9701, 0.005), 4)
OPTICS_PIXEL = Grid(STANDARD_GRID.n // 2, STANDARD_GRID.width_mm / 2)  # the library's pixel, on a half-width canvas
D_OVER_P = np.round(np.arange(0.0, 0.4001, 0.05), 3)
SHAPES, Y_MAX, T42_D_OVER_P = 40, 2.5, 0.33
T_VALUES = (0.06, 0.08, 0.10, 0.12, 0.15, 0.18)
JITTERS = (0.05, 0.10, 0.20)
CLEAN_GRID = 200
MC_FILMS, MC_POSITIONS, MC_SEED, MC_EXTENT = 32, 4096, 17, 15.0
SDS = (0.3, 0.4, 0.5)
LIGHT_RANGE = (1000.0, 10000.0)
PUPILS = np.round(np.arange(2.0, 6.0001, 0.1), 2)
RHO = Eye(0.0, 1.0).sce_rho
LAYOUTS = ("hexagonal", "square", "commercial", "random") + tuple(f"shift_{round(j * 100)}" for j in JITTERS)


def inputs():
    """The design film (hexagonal, DESIGN open area and hole, sunlit pupil), computed as lattice_limits.py computes it."""
    ll = load_json("lattice_limits.json")
    d = DESIGN["d"]
    s = float(spacing("tri", DESIGN["T"], d))
    p = float(watson_yellott(te.LUMINANCE * transmission("tri", s, d), te.AREA_DEG2))
    return dict(p=p, d=d, design_s_mm=s, luminance=te.LUMINANCE, area_deg2=te.AREA_DEG2,
                window_85=ll["point"]["hexagonal"]["range_85"]["p_over_s"], coverage_s_over_p=1 / ll["point"]["hexagonal"]["optimum"]["p_over_s"])


def minimum(f, grid=SP):
    """Grid minimum of f, refined by a bounded search between the neighbouring grid points; and every local grid minimum."""
    v = np.array([f(x) for x in grid])
    i = int(np.argmin(v))
    res = minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded", options=dict(xatol=1e-8))
    local = [float(grid[k]) for k in range(1, len(grid) - 1) if v[k] < v[k - 1] and v[k] < v[k + 1]]
    return dict(s_over_p=float(res.x), ripple=float(res.fun), grid_s_over_p=float(grid[i]), at_edge=bool(i in (0, len(grid) - 1)),
                local_minima=local), v


BASES = {"hexagonal": ("tri", pt.hexagonal), "square": ("square", pt.square)}


# ----------------------------------------------------------------------------------------------- T40a: film.py light

def fourier_series(kernel, a1, a2, x):
    """L(x) = density (F(0) + sum over G != 0 of F(|G|) cos(G . x)) at the positions x."""
    G = pt.reciprocal(a1, a2, kernel.kmax)
    F = kernel(np.hypot(G[:, 0], G[:, 1]))
    return (kernel.F0 + np.cos(x @ G.T) @ F) / pt.cell_area(a1, a2)


def t40a(I):
    p, d = I["p"], I["d"]
    rho_film = inspect.signature(weights).parameters["rho"].default
    K = pt.film_kernel(p, d, rho_film, KMAX, DK)
    tol, ptol = TESTS["T40a"]["tolerance"], TESTS["T40a"]["position_tolerance"]
    rows, diffs = {}, []
    for name, (kind, basis) in BASES.items():
        closed = np.array([pt.lattice_ripple(K, *basis(x * p)) for x in SP])
        direct = np.array([uniformity(lattice(kind, x * p, extent=3 * x * p + p + 2), pt.cell_grid(*basis(x * p), DIRECT_GRID), p, d).ripple
                           for x in SP])
        best, _ = minimum(lambda x: pt.lattice_ripple(K, *basis(x * p)))
        curve = design_pupil_scan(load_json("lattice_limits.json")["real_holes"]["scans"][name], p)
        stored = [r for r in curve if SP[0] - 1e-9 <= r["s_over_p"] <= SP[-1] + 1e-9]
        stored_closed = [pt.lattice_ripple(film_kernel_at(r["p_mm"], d, rho_film, K, p), *basis(r["s_mm"])) for r in stored]
        stored_diff = float(np.max(np.abs(np.array(stored_closed) - [r["ripple"] for r in stored])))
        rows[name] = dict(closed=closed.tolist(), direct=direct.tolist(), max_difference=float(np.max(np.abs(closed - direct))),
                          grid_minimum_closed=float(SP[np.argmin(closed)]), grid_minimum_direct=float(SP[np.argmin(direct)]), minimum=best,
                          stored_lattice_limits=dict(points=len(stored), max_difference=stored_diff))
        diffs += [rows[name]["max_difference"], stored_diff]
    rr = load_json("ripple_rule.json")["2.0"]
    b = rr["best"]
    defaults = inspect.signature(ripple_rule.metrics).parameters
    x = cell_offsets(b["s"], defaults["n"].default, defaults["seed"].default)
    L = fourier_series(pt.film_kernel(b["p"], rr["d"], rho_film, KMAX, DK), *pt.hexagonal(b["s"]), x)
    series = dict(source="ripple_rule.json: 2.0.best", s_mm=b["s"], p_mm=b["p"], d_mm=rr["d"], positions=len(x), stored=b["ripple"],
                  series=float(L.std() / L.mean()), difference=float(abs(L.std() / L.mean() - b["ripple"])))
    diffs.append(series["difference"])
    same_min = all(abs(r["grid_minimum_closed"] - r["grid_minimum_direct"]) <= ptol + 1e-12 for r in rows.values())
    return dict(TESTS["T40a"], rho_sce=rho_film, kmax=KMAX, s_over_p=SP.tolist(), lattices=rows, ripple_rule_series=series,
                largest_difference=float(max(diffs)), passed=bool(max(diffs) <= tol and same_min))


def design_pupil_scan(scans, p):
    """The stored scan of lattice_limits.json whose rows all keep the design pupil p."""
    found = [v["curve"] for v in scans.values() if all(r["p_mm"] == p for r in v["curve"])]
    if len(found) != 1:
        raise ValueError("lattice_limits.json has no single scan at the design pupil")
    return found[0]


def film_kernel_at(p_row, d, rho, K, p):
    """The design-pupil kernel when the stored row has the design pupil, else a new one."""
    return K if abs(p_row - p) < 1e-12 else pt.film_kernel(p_row, d, rho, KMAX, DK)


# ----------------------------------------------------------------------------------------------- T40b: true light

def direct_ripple(kind, s, p, d, rho, n):
    a1, a2 = BASES["hexagonal" if kind == "tri" else "square"][1](s)
    holes = lattice(kind, s, extent=3 * s + p + 2)
    L = pt.hole_lights(holes, pt.cell_grid(a1, a2, n), lambda r: pt.hole_light(r, p, d, rho), (p + d) / 2).sum(1)
    return float(L.std() / L.mean())


def optics_point(s, p, d, rho):
    """Total light at OPTICS_GRID^2 positions of one hexagonal cell: optics.aperture throughput and the exact light."""
    a1, a2 = pt.hexagonal(s)
    holes = lattice("tri", s, extent=3 * s + p + 2)
    pos = pt.cell_grid(a1, a2, OPTICS_GRID)
    eye = Eye(0.0, p, sce_rho=rho)
    pix = np.array([np.sum(aperture(OPTICS_PIXEL, eye, holes, d, offset=x) ** 2) * OPTICS_PIXEL.dx**2 for x in pos])
    exact = pt.hole_lights(holes, pos, lambda r: pt.hole_light(r, p, d, rho), (p + d) / 2).sum(1)
    return pix, exact


def t40b(I):
    p, d = I["p"], I["d"]
    K = pt.true_kernel(p, d, RHO, KMAX, DK)
    tol, ptol = TESTS["T40b"]["tolerance"], TESTS["T40b"]["position_tolerance"]
    rows = {}
    for name, (kind, basis) in BASES.items():
        closed = np.array([pt.lattice_ripple(K, *basis(x * p)) for x in SP])
        direct = np.array([direct_ripple(kind, x * p, p, d, RHO, DIRECT_GRID) for x in SP])
        best, _ = minimum(lambda x: pt.lattice_ripple(K, *basis(x * p)))
        K2 = pt.true_kernel(p, d, RHO, KMAX_CHECK, DK)
        rows[name] = dict(closed=closed.tolist(), direct=direct.tolist(), max_difference=float(np.max(np.abs(closed - direct))),
                          grid_minimum_closed=float(SP[np.argmin(closed)]), grid_minimum_direct=float(SP[np.argmin(direct)]), minimum=best,
                          kmax_check=dict(kmax=KMAX_CHECK, ripple_at_minimum=pt.lattice_ripple(K2, *basis(best["s_over_p"] * p))))
    part1 = bool(max(r["max_difference"] for r in rows.values()) <= tol
                 and all(abs(r["grid_minimum_closed"] - r["grid_minimum_direct"]) <= ptol + 1e-12 for r in rows.values()))
    pix_r, ex_r, light_dev = [], [], []
    for x in OPTICS_SP:
        pix, exact = optics_point(x * p, p, d, RHO)
        pix_r.append(float(pix.std() / pix.mean())); ex_r.append(float(exact.std() / exact.mean()))
        light_dev.append(float(np.max(np.abs(pix / exact - 1))))
    pix_r, ex_r = np.array(pix_r), np.array(ex_r)
    opt_min = float(OPTICS_SP[np.argmin(pix_r)])
    hex_min = rows["hexagonal"]["minimum"]["s_over_p"]
    T = TESTS["T40b"]
    optics = dict(s_over_p=OPTICS_SP.tolist(), positions=OPTICS_GRID**2, pixel_mm=OPTICS_PIXEL.dx, ripple_optics=pix_r.tolist(), ripple_exact=ex_r.tolist(),
                  max_ripple_difference=float(np.max(np.abs(pix_r - ex_r))), max_light_deviation=float(max(light_dev)),
                  light_deviation=light_dev, grid_minimum_optics=opt_min, closed_minimum=hex_min,
                  minimum_difference=float(abs(opt_min - hex_min)))
    part2 = bool(optics["max_ripple_difference"] <= T["optics_tolerance"] and optics["max_light_deviation"] <= T["optics_light_tolerance"]
                 and optics["minimum_difference"] <= T["optics_position_tolerance"])
    return dict(T, rho_sce=RHO, kmax=KMAX, s_over_p=SP.tolist(), lattices=rows, optics=optics,
                design=dict(s_over_p=I["design_s_mm"] / p, ripple_true=pt.lattice_ripple(K, *pt.hexagonal(I["design_s_mm"]))),
                passed_direct=part1, passed_optics=part2, passed=bool(part1 and part2))


# ----------------------------------------------------------------------------------------------- T41, EB: first-shell rule

def t41(I):
    p = I["p"]
    rows = []
    for window, rho in (("hard", 0.0), ("stiles_crawford", RHO)):
        rule = pt.first_shell_hex(p, rho)
        for q in D_OVER_P:
            K = pt.true_kernel(p, q * p, rho, KMAX, DK)
            best, _ = minimum(lambda x: pt.lattice_ripple(K, *pt.hexagonal(x * p)))
            row = dict(window=window, d_over_p=float(q), first_zero=pt.first_zero(p, rho), rule=rule, minimum=best,
                       relative_difference=float(best["s_over_p"] / rule - 1))
            if q == 0:
                K3 = pt.true_kernel(p, 0.0, rho, 3 * KMAX, DK)
                row["kmax_check"] = dict(kmax=3 * KMAX, minimum=minimum(lambda x: pt.lattice_ripple(K3, *pt.hexagonal(x * p)))[0])
            rows.append(row)
    worst = max(abs(r["relative_difference"]) for r in rows)
    return dict(TESTS["T41"], p_mm=p, rows=rows, largest_relative_difference=float(worst), passed=bool(worst <= TESTS["T41"]["tolerance"]))


def even_brightness(I):
    d = I["d"]
    rows = []
    for p in list(PUPILS) + [I["p"]]:
        K = pt.true_kernel(float(p), d, RHO, KMAX, DK)
        best, _ = minimum(lambda x: pt.lattice_ripple(K, *pt.hexagonal(x * p)))
        rule = pt.first_shell_hex(float(p), RHO)
        rows.append(dict(p_mm=float(p), minimum=best, rule=rule, relative_difference=float(best["s_over_p"] / rule - 1),
                         gap_to_coverage=float(I["coverage_s_over_p"] - best["s_over_p"]),
                         ripple_at_coverage=pt.lattice_ripple(K, *pt.hexagonal(I["coverage_s_over_p"] * p))))
    sweep = rows[:-1]
    worst = max(abs(r["relative_difference"]) for r in sweep)
    gaps = [r["gap_to_coverage"] for r in sweep]
    return dict(TESTS["EB"], d_mm=d, coverage_s_over_p=I["coverage_s_over_p"], rows=sweep, design_pupil=rows[-1],
                gap_grows_with_pupil=bool(np.all(np.diff(gaps) > 0)), largest_relative_difference=float(worst),
                passed=bool(worst <= TESTS["EB"]["tolerance"]))


# ----------------------------------------------------------------------------------------------- T42: lattice shapes

def t42(I):
    p = I["p"]
    K = pt.true_kernel(p, T42_D_OVER_P * p, RHO, KMAX, DK)
    area = lambda x: np.sqrt(3) / 2 * (x * p) ** 2  # cell area of the hexagonal lattice at s/p = x
    xs, us = np.linspace(0.0, 0.5, SHAPES), np.linspace(0.0, 1.0, SHAPES)

    def scan(x, y):
        s_max = np.sqrt(area(SP[-1]) / y)
        G = pt.reciprocal(np.array([1.0, 0.0]), np.array([x, y]), KMAX * s_max)
        q_unit = np.sort(np.hypot(G[:, 0], G[:, 1]))

        def f(sp_eq):
            A = area(sp_eq); s = np.sqrt(A / y)
            return pt.ripple_from_norms(K, q_unit[:np.searchsorted(q_unit, KMAX * s, "right")] / s, 1 / A)
        return minimum(f)[0]

    ripple = np.empty((SHAPES, SHAPES)); where = np.empty((SHAPES, SHAPES)); edge = np.zeros((SHAPES, SHAPES), bool)
    ys = np.empty((SHAPES, SHAPES))
    for i, x in enumerate(xs):
        for j, u in enumerate(us):
            y = np.sqrt(1 - x * x) + u * (Y_MAX - np.sqrt(1 - x * x))
            b = scan(x, y)
            ripple[i, j], where[i, j], edge[i, j], ys[i, j] = b["ripple"], b["s_over_p"], b["at_edge"], y
    named = {"hexagonal": (0.5, np.sqrt(3) / 2), "square": (0.0, 1.0), "commercial": (0.5, 1.0)}
    named = {k: dict(x=x, y=float(y), **scan(x, y)) for k, (x, y) in named.items()}
    hexv = named["hexagonal"]["ripple"]
    k = np.unravel_index(np.argmin(ripple), ripple.shape)
    margin = float(ripple.min() - hexv)
    return dict(TESTS["T42"], p_mm=p, d_mm=T42_D_OVER_P * p, x=xs.tolist(), u=us.tolist(), y=ys.tolist(), y_max=Y_MAX,
                min_ripple=ripple.tolist(), s_over_p_equivalent=where.tolist(), at_density_edge=edge.tolist(), named=named,
                best_shape=dict(x=float(xs[k[0]]), y=float(ys[k]), ripple=float(ripple[k]), s_over_p_equivalent=float(where[k])),
                hexagonal_ripple=hexv, best_minus_hexagonal=margin, shapes_at_density_edge=int(edge.sum()),
                passed=bool(margin >= -TESTS["T42"]["tolerance"]))


# ----------------------------------------------------------------------------------------------- T43, MC: layouts at equal open area

def clean_shares(lights):
    """Clean share by each rule of two_eyes.py, from the light of every hole in units of a full hole on the axis."""
    top = -np.sort(-lights, axis=1)[:, :2]
    return {name: float(np.mean(rule.clean(top[:, 0], top[:, 1], lights.sum(1)))) for name, rule in te.RULES.items()}


def layout_basis(name, A):
    s = np.sqrt(A / (np.sqrt(3) / 2)) if name == "hexagonal" else np.sqrt(A)
    if name == "commercial":
        return np.array([s, 0.0]), np.array([s / 2, s])
    return BASES[name][1](s)


def mc_layout(kind, s, jitter, light, reach, margin):
    """Clean shares and pooled ripple over MC_FILMS random films, MC_POSITIONS uniform pupil positions each."""
    tot, shares = [], []
    for k in range(MC_FILMS):
        holes = lattice(kind, s, extent=MC_EXTENT, seed=MC_SEED + k, jitter=jitter)
        half = MC_EXTENT - reach - margin
        pos = np.random.default_rng(MC_SEED + 1000 + k).uniform(-half, half, (MC_POSITIONS, 2))
        w = pt.hole_lights(holes, pos, light, reach)
        tot.append(w.sum(1)); shares.append(clean_shares(w))
    tot = np.concatenate(tot)
    clean = {r: float(np.mean([sh[r] for sh in shares])) for r in te.RULES}
    se = {r: float(np.std([sh[r] for sh in shares]) / np.sqrt(MC_FILMS)) for r in te.RULES}
    return clean, se, float(tot.std() / tot.mean())


def t43(I):
    d, L, area = I["d"], I["luminance"], I["area_deg2"]
    rows, mc_rows = {}, []
    for T in T_VALUES:
        p = float(watson_yellott(L * T, area))
        A = np.pi * d * d / (4 * T)
        K = pt.true_kernel(p, d, RHO, KMAX, DK)
        t2 = pt.square_integral(p, d, RHO)
        t0 = float(pt.hole_light(0.0, p, d, RHO)[0])
        light = lambda r: pt.hole_light(r, p, d, RHO) / t0
        reach = (p + d) / 2
        out = {}
        for name in ("hexagonal", "square", "commercial"):
            a1, a2 = layout_basis(name, A)
            pos = pt.cell_grid(a1, a2, CLEAN_GRID)
            w = pt.hole_lights(pt.lattice_points(a1, a2, np.abs(a1 + a2).max() + reach + 3 * np.hypot(*a1)), pos, light, reach)
            tot = w.sum(1)
            out[name] = dict(clean=clean_shares(w), ripple=pt.lattice_ripple(K, a1, a2), ripple_grid=float(tot.std() / tot.mean()),
                             spacing_mm=float(np.hypot(*a1)), s_over_p=float(np.hypot(*a1) / p))
        s_hex = float(np.hypot(*layout_basis("hexagonal", A)[0]))
        clean, se, mc = mc_layout("random", s_hex, 0.0, light, reach, 0.0)
        closed = pt.random_ripple(p, d, 1 / A, RHO)
        out["random"] = dict(clean=clean, clean_se=se, ripple=closed, ripple_mc=mc, spacing_mm=s_hex)
        mc_rows.append(dict(T=T, layout="random", closed=closed, mc=mc, relative=float(mc / closed - 1)))
        for j in JITTERS:
            name = f"shift_{round(j * 100)}"
            clean, se, mc = mc_layout("tri", s_hex, j, light, reach, 4 * j * s_hex)
            closed = pt.jitter_ripple(K, *pt.hexagonal(s_hex), j * s_hex, t2)
            out[name] = dict(clean=clean, clean_se=se, ripple=closed, ripple_mc=mc, spacing_mm=s_hex, shift_sd_mm=j * s_hex)
            mc_rows.append(dict(T=T, layout=name, closed=closed, mc=mc, relative=float(mc / closed - 1)))
        h = out["hexagonal"]
        dominating = [n for n in LAYOUTS[1:] if out[n]["clean"]["ghost"] > h["clean"]["ghost"] and out[n]["ripple"] < h["ripple"]]
        rows[f"{round(T * 100)}"] = dict(T=T, p_mm=p, layouts=out, dominating_hexagonal=dominating)
    gf = load_json("ghost_free_case.json")["summary"]["ranking"]["modelled"]["lattice_order_by_T"]
    alias = {"tri": "hexagonal", "square": "square", "random": "random"}
    order = {}
    for key, names in gf.items():
        stored = [alias[n.rsplit("_", 1)[0]] for n in names]
        lay = rows[key]["layouts"]
        ours = sorted(stored, key=lambda n: -lay[n]["clean"]["ghost"])
        order[key] = dict(stored=stored, clean_ghost={n: lay[n]["clean"]["ghost"] for n in stored}, ours=ours,
                          same=bool(ours == stored == ["hexagonal", "square", "random"]))
    part_a = all(not r["dominating_hexagonal"] for r in rows.values())
    part_b = all(o["same"] for o in order.values())
    worst = max(abs(r["relative"]) for r in mc_rows)
    mc = dict(TESTS["MC"], films=MC_FILMS, positions=MC_POSITIONS, extent_mm=MC_EXTENT, rows=mc_rows, largest_relative_difference=float(worst),
              passed=bool(worst <= TESTS["MC"]["tolerance"]))
    return dict(TESTS["T43"], d_mm=d, luminance=L, area_deg2=area, clean_grid=CLEAN_GRID, layouts=list(LAYOUTS), by_T=rows,
                ghost_free_order=order, passed_dominance=bool(part_a), passed_order=bool(part_b), passed=bool(part_a and part_b)), mc


# ----------------------------------------------------------------------------------------------- T44: the window

def t44(I):
    d, L, area = I["d"], I["luminance"], I["area_deg2"]
    lo, hi = I["window_85"]
    pupil = lambda lum, s: float(watson_yellott(lum * transmission("tri", s, d), area))
    share = lambda s, sd: float(norm.cdf((hi * s - pupil(L, s)) / sd) - norm.cdf((lo * s - pupil(L, s)) / sd))

    def film(s, sd):
        T = float(transmission("tri", s, d))
        p_bright, p_dim = pupil(LIGHT_RANGE[1], s), pupil(LIGHT_RANGE[0], s)
        logs = np.linspace(np.log10(LIGHT_RANGE[0]), np.log10(LIGHT_RANGE[1]), 2001)
        inside = [lo * s <= pupil(10**g, s) <= hi * s for g in logs]
        return dict(s_mm=float(s), T=T, mean_pupil_mm=pupil(L, s), window_mm=[lo * s, hi * s], width_mm=float((hi - lo) * s),
                    share={str(x): share(s, x) for x in SDS}, pupil_1000_mm=p_dim, pupil_10000_mm=p_bright,
                    light_change_mm=float(p_dim - p_bright), log_luminance_share_inside=float(np.mean(inside)))

    best = {}
    for sd in SDS:
        res = minimize_scalar(lambda s: -share(s, sd), bounds=(1.5, 4.5), method="bounded", options=dict(xatol=1e-10))
        best[str(sd)] = film(res.x, sd)
    main = best[str(TESTS["T44"]["sd_mm"])]
    sd_key = str(TESTS["T44"]["sd_mm"])
    return dict(TESTS["T44"], window_85_p_over_s=[lo, hi], d_mm=d, luminance=L, light_range=list(LIGHT_RANGE), best_for_sd=best,
                design_film=film(I["design_s_mm"], TESTS["T44"]["sd_mm"]), share=main["share"][sd_key], width_mm=main["width_mm"],
                light_change_mm=main["light_change_mm"],
                passed=bool(main["share"][sd_key] < TESTS["T44"]["max_share"] and main["light_change_mm"] > main["width_mm"]))


# ----------------------------------------------------------------------------------------------- the conflict and the figure curves

def curves(I, a, b):
    """Ripple against s/p at the design pupil: hard pupil (closed form and direct) and the stored film.py and true curves."""
    p, d = I["p"], I["d"]
    K = pt.true_kernel(p, d, 0.0, KMAX, DK)
    hard = dict(closed=[pt.lattice_ripple(K, *pt.hexagonal(x * p)) for x in SP],
                direct=[direct_ripple("tri", x * p, p, d, 0.0, DIRECT_GRID) for x in SP],
                minimum=minimum(lambda x: pt.lattice_ripple(K, *pt.hexagonal(x * p)))[0], rule=pt.first_shell_hex(p, 0.0))
    return dict(s_over_p=SP.tolist(), p_mm=p, d_mm=d, hard=hard,
                film=dict(closed=a["lattices"]["hexagonal"]["closed"], minimum=a["lattices"]["hexagonal"]["minimum"]),
                true=dict(closed=b["lattices"]["hexagonal"]["closed"], minimum=b["lattices"]["hexagonal"]["minimum"], rule=pt.first_shell_hex(p, RHO)),
                square_true=dict(closed=b["lattices"]["square"]["closed"], minimum=b["lattices"]["square"]["minimum"]))


def run():
    I = inputs()
    a = t40a(I); print("T40a", a["passed"], a["largest_difference"], flush=True)
    b = t40b(I); print("T40b", b["passed"], b["optics"]["max_ripple_difference"], flush=True)
    c = t41(I); print("T41", c["passed"], c["largest_relative_difference"], flush=True)
    eb = even_brightness(I); print("EB", eb["passed"], eb["largest_relative_difference"], flush=True)
    e = t42(I); print("T42", e["passed"], e["best_minus_hexagonal"], flush=True)
    f, mc = t43(I); print("T43", f["passed"], "MC", mc["passed"], flush=True)
    g = t44(I); print("T44", g["passed"], g["share"], flush=True)
    true_min, film_min = b["lattices"]["hexagonal"]["minimum"], a["lattices"]["hexagonal"]["minimum"]
    conflict = dict(p_mm=I["p"], coverage_s_over_p=I["coverage_s_over_p"], even_true_s_over_p=true_min["s_over_p"], even_true_ripple=true_min["ripple"],
                    even_film_s_over_p=film_min["s_over_p"], even_film_ripple=film_min["ripple"], rule_true=pt.first_shell_hex(I["p"], RHO),
                    rule_hard=pt.first_shell_hex(I["p"], 0.0), gap_true=float(I["coverage_s_over_p"] - true_min["s_over_p"]),
                    design_s_over_p=I["design_s_mm"] / I["p"], design_ripple_true=b["design"]["ripple_true"],
                    design_ripple_film=pt.lattice_ripple(pt.film_kernel(I["p"], I["d"], RHO, KMAX, DK), *pt.hexagonal(I["design_s_mm"])))
    return dict(meta=meta("pattern_theory", "pattern", "film", "optics"),
                inputs=dict(I, reads=["lattice_limits.json", "ripple_rule.json", "ghost_free_case.json"], rho_sce=RHO,
                            eye=dict(pupil="watson_yellott(luminance * T, area_deg2), age 25, two eyes", stiles_crawford="10^(-rho_sce r^2)"),
                            kmax=KMAX, dk=DK, tests_fixed_before_run=True),
                T40a=a, T40b=b, T41=c, T42=e, T43=f, T44=g, EB=eb, MC=mc, conflict=conflict, curves=curves(I, a, b))


def main():
    out = run()
    save_json("pattern_theory.json", out)
    for k in ("T40a", "T40b", "T41", "T42", "T43", "T44", "EB", "MC"):
        print(k, "PASS" if out[k]["passed"] else "FAIL")


if __name__ == "__main__":
    main()
