"""Two eyes behind two films: how often both eyes fail at once, and what a shift between the films costs.

Each eye looks through its own copy of a periodic film. When the gaze moves, both pupils move over their films by the
same amount. The right film may sit at a fixed shift u against the left one, measured against the two pupils.

An eye is clean at a pupil position when its holes pass a clean image. Two rules are used, in units of the light of
one full hole on the pupil axis (`film.weights`):
- strict: the total light is at least 0.50 and the brightest hole gives at least 90% of it,
- ghost:  the brightest hole gives at least 0.50 and the second brightest less than 0.25 (`film.GHOST_FRACTION`).
For point holes, an eye is clean when exactly one hole centre lies inside the pupil. An eye is dark when its total light
is below DARK.

1. Lower bound. Suppose a clean eye needs a hole centre within R_b of the pupil centre and every other centre beyond
   R_g > R_b. Then, for any two layouts and any fixed shift, at least pi (R_g - R_b)^2 / (16 R_g^2) of the gaze
   positions fail in both eyes (a covering theorem of Lebesgue). Light falls with the distance of a hole from the
   pupil centre, so R_b and R_g follow from the light of one hole: the strict rule needs a main hole of at least
   0.45 and any other hole of at most 1/9; the ghost rule needs at least 0.50 and less than 0.25.
2. The films at every shift. With b(x) = 1 where one eye fails, the share of positions where both fail at shift u is
   the mean of b(x) b(x + u), a circular autocorrelation on a grid over one unit cell. Its mean over all shifts is
   exactly mean(b)^2. A Monte Carlo over random positions and random shifts checks this on the continuous model.
3. Disparity. Through a hole at offset c from the pupil centre, a defocused eye (M dioptres) sees a far point turned
   by M c. With a shift u, the two eyes use different holes, and the images differ by M (c_right - c_left). The eyes
   converge for near objects, which changes u, and the distance between the pupils varies between people.
4. Disparity steps. The disparity is constant while both eyes keep their holes, and it jumps when either eye changes
   hole. The study stores the signed disparity levels, the part of the vertical disparity that is present at every
   position, and the jumps between neighbouring grid positions. Vergence absorbs a constant disparity, but it cannot
   follow a jump at each change of hole.
"""
from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import brentq
from pinhole_vision import ARCMIN, Eye, counts, lattice, spacing, watson_yellott, weights
from pinhole_vision.film import GHOST_FRACTION
from ._shared import TRAY, save_json
from .floor_scale import COMMERCIAL_T, DESIGN, meta
from .image_jump import L_ROT_MM

GRIDS = (160, 320, 640, 1280)  # grid points per side of one unit cell; the finest gives the stored values
CHUNK = 1 << 16  # pupil positions per call of film.weights, to keep memory low
MC_PAIRS, MC_SEED = 400_000, 7  # random (position, shift) pairs for the check of the mean over shifts
IPD_MM, IPD_SPREAD_MM = 63.0, 5.0  # adult distance between the pupils and its spread between people
NEAR_MM = (1000.0, 400.0)  # fixation distances for the vergence check
DISPARITY_STEPS_ARCMIN = (1.0, 2.0, 4.0, 7.0, 10.0, 17.0)
DARK = 0.25  # total light below this share of one full hole
LUMINANCE, AREA_DEG2 = DESIGN["L"], 1000.0  # sunlit scene behind the film, and the field size of the pupil formula


@dataclass(frozen=True)
class Rule:
    text: str
    main_min: float  # a clean eye needs a brightest hole at least this bright ...
    other_max: float  # ... and every other hole at most this bright (necessary conditions, used by the bound)
    clean: Callable  # (main, second, total) -> True where the eye is clean


RULES = {"strict": Rule("total light >= 0.50 and brightest hole >= 90% of it", 0.9 * 0.5, 1 / 9,
                        lambda main, second, total: (total >= 0.5) & (main >= 0.9 * total)),
         "ghost": Rule(f"brightest hole >= 0.50 and second < {GHOST_FRACTION}", 0.5, GHOST_FRACTION,
                       lambda main, second, total: (main >= 0.5) & (second < GHOST_FRACTION))}


def hole_light(r, p, d):
    """Light of one hole whose centre is r mm from the pupil centre, in units of a full hole on the axis."""
    return float(weights(np.array([[r, 0.0]]), np.zeros((1, 2)), p, d)[0, 0] / (np.pi * d * d / 4))


def bound(p, d, rule):
    """Radii R_b, R_g of the rule's necessary conditions, and the guaranteed share of positions where both eyes fail."""
    reach = (p + d) / 2
    rb = brentq(lambda r: hole_light(r, p, d) - rule.main_min, 0.0, reach, xtol=1e-14)
    rg = brentq(lambda r: hole_light(r, p, d) - rule.other_max, 0.0, reach, xtol=1e-14)
    return dict(R_b=rb, R_g=rg, fraction=lower_bound(rb, rg))


def lower_bound(rb, rg):
    return float(np.pi * (rg - rb) ** 2 / (16 * rg * rg))


@dataclass(frozen=True, eq=False)
class Film:
    """One periodic film in front of one eye: unit cell a1, a2 (mm), hole centres near the cell, pupil p, holes d."""
    a1: np.ndarray
    a2: np.ndarray
    holes: np.ndarray
    p: float
    d: float

    @classmethod
    def build(cls, layout, a1, a2, p, d):
        a1, a2 = np.asarray(a1, float), np.asarray(a2, float)
        centre = (a1 + a2) / 2
        corners = np.array([[0, 0], a1, a2, a1 + a2])
        reach = np.max(np.hypot(*(corners - centre).T)) + (p + d) / 2
        near = np.hypot(*(layout - centre).T) <= reach
        if not (np.all(layout.min(0) < centre - reach) and np.all(layout.max(0) > centre + reach)):
            raise ValueError("layout does not cover the unit cell and the reach of the pupil")
        return cls(a1, a2, layout[near], p, d)

    @property
    def basis(self):
        return np.column_stack([self.a1, self.a2])

    def to_cell(self, pts):
        """Positions moved into the unit cell by lattice vectors (the film is periodic)."""
        f = np.linalg.solve(self.basis, pts.T).T
        return (f % 1.0) @ self.basis.T

    def grid(self, n):
        f = (np.arange(n) + 0.5) / n
        i, j = np.meshgrid(f, f, indexing="ij")
        return np.column_stack([i.ravel(), j.ravel()]) @ self.basis.T

    def state(self, pts):
        """Brightest, second and total light, the number of centres in the pupil, and the brightest hole's offset."""
        full = np.pi * self.d ** 2 / 4
        out = dict(main=np.empty(len(pts)), second=np.empty(len(pts)), total=np.empty(len(pts)),
                   count=np.empty(len(pts), int), offset=np.empty((len(pts), 2)))
        for k in range(0, len(pts), CHUNK):
            x = pts[k:k + CHUNK]
            w = weights(self.holes, x, self.p, self.d) / full
            order = np.argsort(-w, axis=1)[:, :2]
            top = np.take_along_axis(w, order, axis=1)
            out["main"][k:k + CHUNK], out["second"][k:k + CHUNK], out["total"][k:k + CHUNK] = top[:, 0], top[:, 1], w.sum(1)
            out["count"][k:k + CHUNK] = counts(self.holes, x, self.p)
            out["offset"][k:k + CHUNK] = self.holes[order[:, 0]] - x
        return out

    def fails(self, st):
        """Pupil positions where one eye is not clean, for each rule."""
        out = {name: ~rule.clean(st["main"], st["second"], st["total"]) for name, rule in RULES.items()}
        out["point"] = st["count"] != 1
        out["dark"] = st["total"] < DARK
        return out

    def shortest(self, u):
        """The shortest vector equal to u up to a lattice vector."""
        m = np.arange(-3, 4)
        cand = u - (m[:, None, None] * self.a1 + m[None, :, None] * self.a2).reshape(-1, 2)
        return cand[np.argmin(np.hypot(*cand.T))]


def autocorrelation(b):
    """Share of positions where both eyes fail, for every grid shift (k, l): mean of b[i, j] b[i + k, j + l]."""
    f = np.fft.rfft2(b.astype(float))
    return (np.rint(np.fft.irfft2(f * np.conj(f), s=b.shape)) + 0.0) / b.size  # whole numbers of grid points; + 0.0 drops -0.0


def at_shift(film, C, u):
    """Both-eye failure at any shift u (mm), by linear interpolation on the periodic grid of shifts."""
    n = C.shape[0]
    f = np.linalg.solve(film.basis, np.atleast_2d(u).T) * n
    return map_coordinates(C, f, order=1, mode="grid-wrap")


def shifts_stats(film, b, C):
    n = C.shape[0]
    k, l = np.unravel_index(np.argmin(C), C.shape)
    u = film.shortest(k / n * film.a1 + l / n * film.a2)
    q = np.quantile(C, [0.1, 0.5, 0.9])
    return dict(one_eye=float(b.mean()), zero_shift=float(C[0, 0]), mean_over_shifts=float(C.mean()),
                mean_b_squared=float(b.mean() ** 2), identity_abs_error=float(abs(C.mean() - b.mean() ** 2)),
                best=float(C.min()), best_index=[int(k), int(l)], best_shift_mm=u.tolist(), best_shift_length_mm=float(np.hypot(*u)),
                shift_p10=float(q[0]), shift_median=float(q[1]), shift_p90=float(q[2]), worst=float(C.max()),
                shifts_below_0p1pct=float(np.mean(C < 1e-3)))


def identity_mc(film, rng):
    """Both eyes fail at a random position and a random shift: its mean is mean(b)^2, by a check on the continuous model."""
    x = rng.random((MC_PAIRS, 2)) @ film.basis.T
    u = rng.random((MC_PAIRS, 2)) @ film.basis.T
    left, right = film.fails(film.state(x)), film.fails(film.state(film.to_cell(x + u)))
    out = {}
    for name in left:
        both = left[name] & right[name]
        out[name] = dict(both=float(both.mean()), se=float(both.std(ddof=1) / np.sqrt(MC_PAIRS)),
                         one_eye=float(left[name].mean()))
    return out


def disparity(film, st, fails, n, index, M):
    """Image disparity M (c_right - c_left) in arcminutes over all positions, at grid shift `index`."""
    c = st["offset"].reshape(n, n, 2)
    dv = M * 1e-3 * (np.roll(c, (-index[0], -index[1]), axis=(0, 1)) - c) / ARCMIN
    both_clean = ~(fails.reshape(n, n)) & ~np.roll(fails.reshape(n, n), (-index[0], -index[1]), axis=(0, 1))

    def summary(v):
        mag, vert_rows_h, vert_rows_v = np.hypot(v[:, 0], v[:, 1]), np.abs(v[:, 1]), np.abs(v[:, 0])
        q = lambda a: dict(median=float(np.median(a)), p90=float(np.quantile(a, 0.9)), max=float(a.max()),
                           share_above={f"{t:g}": float(np.mean(a > t)) for t in DISPARITY_STEPS_ARCMIN})
        return dict(total=q(mag), vertical_rows_horizontal=q(vert_rows_h), vertical_rows_vertical=q(vert_rows_v))

    return dict(all_positions=summary(dv.reshape(-1, 2)), both_eyes_clean=summary(dv[both_clean]),
                both_eyes_clean_share=float(both_clean.mean()))


def disparity_steps(st, n, index, M):
    """Signed disparity M (c_right - c_left) in arcminutes at grid shift `index`: its levels and its jumps.

    x is horizontal (along the rows of holes) and y is vertical, both positive in the film's axes. A jump is the change
    between two neighbouring grid positions along either cell axis; it is non-zero only where an eye changes hole.
    """
    c = st["offset"].reshape(n, n, 2)
    dv = M * 1e-3 * (np.roll(c, (-index[0], -index[1]), axis=(0, 1)) - c) / ARCMIN
    out = {}
    for axis, name in ((1, "vertical"), (0, "horizontal")):
        v = dv[..., axis]
        levels, share = np.unique(np.round(v, 6), return_counts=True)
        jumps = np.concatenate([(np.roll(v, -1, axis=a) - v).ravel() for a in (0, 1)])
        moved = np.abs(jumps) > 1e-6
        out[name] = dict(levels_arcmin=levels.tolist(), level_shares=(share / v.size).tolist(),
                         constant_arcmin=float(np.abs(v).min()), largest_step_arcmin=float(np.abs(jumps).max()),
                         steps_arcmin=np.unique(np.round(np.abs(jumps[moved]), 6)).tolist(), neighbours_with_step=float(moved.mean()))
    return out


def alignment(film, C, u0, M):
    """Both-eye failure when the horizontal shift changes: other pupil distances, near fixation, a random wearer.

    The rows of holes run horizontally (a1 is horizontal), so the vertical part of the shift is fixed by the frame,
    and only the horizontal part changes with the wearer and the fixation distance.
    """
    assert film.a1[1] == 0.0
    rot = Eye(0.0, 1.0).vertex_mm + L_ROT_MM  # the pupil's crossing point on the film moves (v + l) per radian of gaze
    vertex = Eye(0.0, 1.0).vertex_mm
    ipd = at_shift(film, C, u0 + np.outer(np.linspace(-IPD_SPREAD_MM, IPD_SPREAD_MM, 401), [1.0, 0.0]))
    out = dict(at_best=float(at_shift(film, C, u0)[0]),
               ipd=dict(mean=float(ipd.mean()), min=float(ipd.min()), max=float(ipd.max())), vergence={})
    for D in NEAR_MM:
        dv = rot * IPD_MM / D
        path = at_shift(film, C, u0 + np.outer(np.linspace(-dv, dv, 401), [1.0, 0.0]))
        out["vergence"][f"{D:g}"] = dict(shift_mm=dv, shift_mm_vertex_only=vertex * IPD_MM / D,
                                         both_fail=[float(at_shift(film, C, u0 + [sg * dv, 0.0])[0]) for sg in (+1, -1)],
                                         worst_on_path=float(path.max()))
    # A random wearer: the horizontal shift is uniform over one period. Pick the best vertical shift for that.
    n, row = C.shape[0], film.a2[1]
    line = C.mean(axis=0)  # mean over horizontal shifts, for each vertical shift l / n of a2
    l = int(np.argmin(line))
    y = (l / n * row + row / 2) % row - row / 2  # vertical shift, nearest to a whole row
    out["random_wearer"] = dict(mean_over_shifts=float(C.mean()), zero_vertical=dict(mean=float(line[0]), max=float(C[:, 0].max())),
                                best_vertical=dict(shift_mm=float(y), mean=float(line[l]), min=float(C[:, l].min()), max=float(C[:, l].max()),
                                                   vertical_disparity_floor_arcmin=float(M * 1e-3 * abs(y) / ARCMIN)))
    return out


def films():
    d, T = DESIGN["d"], DESIGN["T"]
    p12 = float(watson_yellott(LUMINANCE * T, AREA_DEG2))
    s12 = float(spacing("tri", T, d))
    s_one = p12 * np.cos(np.radians(15))
    p_com = float(watson_yellott(LUMINANCE * COMMERCIAL_T, AREA_DEG2))
    tri = lambda s: ((s, 0.0), (s / 2, s * np.sqrt(3) / 2))
    return {"hex12": dict(film=Film.build(lattice("tri", s12, extent=6 * s12 + 6), *tri(s12), p12, d), s=s12, T=T,
                          pupil="sunlit pupil of this film"),
            "hex_exactly_one": dict(film=Film.build(lattice("tri", s_one, extent=6 * s_one + 6), *tri(s_one), p12, d), s=s_one,
                                    T=float(np.pi * d * d / 4 / (np.sqrt(3) / 2 * s_one ** 2)), pupil="sunlit pupil of hex12"),
            "commercial": dict(film=Film.build(TRAY, (3.0, 0.0), (1.5, 3.0), p_com, d), s=3.0, T=COMMERCIAL_T,
                               pupil="sunlit pupil of this film")}


def study_film(name, spec, M, rng):
    film = spec["film"]
    out = dict(s_mm=spec["s"], T=spec["T"], p_mm=film.p, d_mm=film.d, pupil=spec["pupil"], a1_mm=film.a1.tolist(), a2_mm=film.a2.tolist(),
               jump_arcmin=float(M * 1e-3 * spec["s"] / ARCMIN),
               bound={k: bound(film.p, film.d, r) for k, r in RULES.items()}, grid={}, rules={})
    for n in GRIDS:
        st = film.state(film.grid(n))
        fails = film.fails(st)
        out["grid"][str(n)] = {}
        for rule, b in fails.items():
            C = autocorrelation(b.reshape(n, n))
            stats = shifts_stats(film, b, C)
            out["grid"][str(n)][rule] = {k: stats[k] for k in ("one_eye", "best", "mean_over_shifts")}
            if n == GRIDS[-1]:
                out["rules"][rule] = stats
                if rule in RULES:
                    k, l = stats["best_index"]
                    u = film.shortest(k / n * film.a1 + l / n * film.a2)
                    stats["shift_disparity_arcmin"] = float(M * 1e-3 * np.hypot(*u) / ARCMIN)
                    stats["disparity_at_best"] = disparity(film, st, b, n, (k, l), M)
                    stats["alignment"] = alignment(film, C, np.array(u), M)
                    stats["disparity_steps"] = disparity_steps(st, n, (k, l), M)
            del C
        del st, fails
    out["identity_mc"] = identity_mc(film, rng)
    return out


def run():
    M = DESIGN["M"]
    rng = np.random.default_rng(MC_SEED)
    specs = films()
    p12 = specs["hex12"]["film"].p
    return dict(meta=meta("two_eyes", "film"),
                inputs=dict(M=M, d=DESIGN["d"], T=DESIGN["T"], luminance=LUMINANCE, area_deg2=AREA_DEG2, commercial_T=COMMERCIAL_T,
                            rules={k: dict(text=r.text, main_min=r.main_min, other_max=r.other_max) for k, r in RULES.items()},
                            point_rule="exactly one hole centre inside the pupil", dark=DARK, grids=list(GRIDS), mc_pairs=MC_PAIRS, mc_seed=MC_SEED,
                            ipd_mm=IPD_MM, ipd_spread_mm=IPD_SPREAD_MM, near_mm=list(NEAR_MM), vertex_mm=Eye(0.0, 1.0).vertex_mm,
                            rotation_mm=L_ROT_MM, horizontal="x axis of film.lattice; the rows of holes run along x"),
                bound=dict(p_mm=p12, **{k: bound(p12, DESIGN["d"], r) for k, r in RULES.items()}),
                films={name: study_film(name, spec, M, rng) for name, spec in specs.items()})


def main():
    out = run(); save_json("two_eyes.json", out)
    b = out["bound"]
    print(f"bound at p = {b['p_mm']:.4f} mm: strict {100 * b['strict']['fraction']:.3f}% (R_b {b['strict']['R_b']:.3f}, R_g {b['strict']['R_g']:.3f}),"
          f" ghost {100 * b['ghost']['fraction']:.3f}% (R_b {b['ghost']['R_b']:.3f}, R_g {b['ghost']['R_g']:.3f})")
    for name, f in out["films"].items():
        print(f"{name}: s {f['s_mm']:.4f} mm, T {100 * f['T']:.2f}%, p {f['p_mm']:.4f} mm, jump {f['jump_arcmin']:.2f}'")
        for rule, r in f["rules"].items():
            grid = " ".join(f"{100 * g[rule]['best']:.2f}" for g in f["grid"].values())
            mc = f["identity_mc"][rule]
            line = (f"  {rule:6s} one eye {100 * r['one_eye']:.2f}%, mean over shifts {100 * r['mean_over_shifts']:.2f}% "
                    f"(mean(b)^2 {100 * r['mean_b_squared']:.2f}%, MC {100 * mc['both']:.2f} +- {100 * mc['se']:.2f}%), best {100 * r['best']:.3f}% "
                    f"at {np.round(r['best_shift_mm'], 3).tolist()} mm; best by grid {grid}")
            if "alignment" in r:
                al, vert = r["alignment"], r["disparity_at_best"]["all_positions"]["vertical_rows_horizontal"]
                line += (f"\n         disparity M|u| {r['shift_disparity_arcmin']:.1f}', vertical part median {vert['median']:.1f}', "
                         f"above 4' at {100 * vert['share_above']['4']:.0f}% of positions; "
                         f"signed vertical levels {r['disparity_steps']['vertical']['levels_arcmin']}', step {r['disparity_steps']['vertical']['largest_step_arcmin']:.1f}'; "
                         f"pupil distance +-5 mm: {100 * al['ipd']['min']:.1f} to {100 * al['ipd']['max']:.1f}%, "
                         + ", ".join(f"{D} mm: {v['shift_mm']:.2f} mm shift -> {[round(100 * x, 1) for x in v['both_fail']]}%"
                                     for D, v in al["vergence"].items())
                         + f"\n         random wearer: {100 * al['random_wearer']['zero_vertical']['mean']:.2f}% with no vertical shift, "
                           f"{100 * al['random_wearer']['best_vertical']['mean']:.2f}% at vertical shift {al['random_wearer']['best_vertical']['shift_mm']:.3f} mm "
                           f"(vertical disparity >= {al['random_wearer']['best_vertical']['vertical_disparity_floor_arcmin']:.1f}')")
            print(line)


if __name__ == "__main__":
    main()
