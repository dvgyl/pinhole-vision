"""Can holes inside one pupil cooperate? A central disc plus rings on the Fresnel zones of the eye's focus error.

For M = 1, 2, 3, 4, 6 D the disc is the best single hole (ripple_rule.json). Rings 0 to 3, ring half-widths 0.2, 0.3
and 0.4 pi (0.4 pi only in room and dim light), held by spokes or made of sieve holes. The film's field is propagated 15 mm to the pupil. The pupil is the
one behind the single-hole film at each light level. Every design is read at the pupil centre. At -2 D in sunlight
(claim P-C) it is also read at 6 pupil positions that sample one cell of the single-hole film's lattice with equal
areas. There is no neighbouring cluster here, so the images come from this cluster only. zone_film reads whole films,
with neighbours, at -4 and -6 D.

Readers: the sharp-template reader, the bound (ideal) reader, and the grating cutoff of the signed MTF. The stripe
floor lambda/(2d) is reported for the single hole only. It does not apply to rings.

Also: check 1 (a full zone plate focuses 1/pi^2 of the light), check 2 (no rings gives the stored single-hole
results), check 3 (twice the pupil sampling), a pupil-plane reference with solid rings, and claim P-C.
"""
import hashlib, json, os, platform, tempfile, time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from pinhole_vision import ARCMIN, STANDARD_GRID, Eye, Grid, RetinalImage, cutoff_cpd, logmar, radial_mtf, watson_yellott
from pinhole_vision import zones
from pinhole_vision.optics import LAM0_UM, POLY_L, POLY_W
from ._shared import PROCESSES, load_json, load_keyed, observer, save_json
from .fresnel_check import CASES as FRESNEL_CASES, L as FRESNEL_L

MS = (1.0, 2.0, 3.0, 4.0, 6.0)
SUN, ROOM, DIM = 4000.0, 120.0, 30.0
LIGHTS = (SUN, ROOM, DIM)
RINGS = (1, 2, 3)
WIDTHS = (0.2, 0.3, 0.4)  # ring half-width in units of pi of phase
SUPPORTS = ("spokes", "sieve")
DESIGNS = ((0, 0.0, "none"),) + tuple((n, w, s) for n in RINGS for w in WIDTHS for s in SUPPORTS)
K = 6  # off-centre pupil positions per lattice cell


def designs(L):
    """All designs in sunlight; in room and dim light the half-width 0.4 pi only."""
    return DESIGNS if L == SUN else tuple(d for d in DESIGNS if d[0] == 0 or d[1] == 0.4)

VERTEX = 15.0
FINE = Grid(2048, 10.0)
PC_MARGIN = 0.03  # claim P-C fails if a ring design reads more than this (logMAR) better than the single hole
CONV_TOL = 0.02  # check 3: largest change (logMAR) allowed when the pupil sampling doubles
CONV_TOL_LIGHT = 0.01  # check 3: largest relative change of the throughput
EFF_TOL = 0.10  # check 1: relative tolerance on 1/pi^2
SOURCES = ("pinhole_vision/zones.py", "pinhole_vision/optics.py", "pinhole_vision/observer.py", "pinhole_vision/film.py", "studies/zone_holes.py")
CACHE_TAG = 1  # raise when a change to the studies changes what a job computes; the cache also follows the library files


# ---------- inputs
@lru_cache(maxsize=None)
def single_film(M):
    """The single-hole film for prescription M: hole d, spacing s and open area T (ripple_rule.json)."""
    r = load_json("ripple_rule.json")[str(M)]
    return dict(d=r["d"], s=r["best"]["s"], T=r["best"]["T"])


def pupil(M, L):
    """Pupil (mm) behind the single-hole film at luminance L."""
    return float(watson_yellott(L * single_film(M)["T"], 1000))


def cluster(M, n, w, support, vertex_mm=VERTEX):
    return zones.Zones.design(M, single_film(M)["d"], n, w, support if n else "none", vertex_mm=vertex_mm)


@lru_cache(maxsize=None)
def cell_positions(s, k=K):
    """k pupil offsets (mm) from a cluster that sample its hexagonal lattice cell (spacing s) with equal areas, by distance."""
    a, R, area = s / 2, s / np.sqrt(3), np.sqrt(3) / 2 * s * s
    share = lambda r: (np.pi * r * r - (6 * (r * r * np.arccos(a / r) - a * np.sqrt(r * r - a * a)) if r > a else 0.0)) / area
    golden = np.pi * (3 - np.sqrt(5))
    out = []
    for i in range(k):
        lo, hi = 0.0, R
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if share(mid) < (i + 0.5) / k else (lo, mid)
        r, th = (lo + hi) / 2, i * golden
        if r > a:  # stay inside the hexagon: limit the angle from the nearest corner (corners at 30 + 60 j degrees)
            c = np.pi / 6 + np.pi / 3 * np.round((th - np.pi / 6) / (np.pi / 3))
            lim = np.pi / 6 - np.arccos(a / r)
            th = c + np.clip(th - c, -lim, lim)
        out.append((r * np.cos(th), r * np.sin(th)))
    return np.array(out)


def floor_logmar(d):
    """Stripe limit of a round hole of diameter d (mm): logMAR of half the cutoff period lambda/d."""
    return float(np.log10(LAM0_UM * 1e-3 / (2 * d) / ARCMIN))


def fresnel_number(ring, vertex_mm=VERTEX):
    """(half ring width)^2 / (lambda v): below about 1 the ring's shadow is smeared at the pupil."""
    return float(((ring[1] - ring[0]) / 2) ** 2 / (LAM0_UM * 1e-3 * vertex_mm))


# ---------- one reading
def read(img, L, grid=STANDARD_GRID):
    obs = observer()
    if img is None:
        hi = obs.settings.hi
        return dict(fixed=hi, ideal=hi, censored=True, cutoff_cpd=0.0, cutoff_logmar=float(logmar(0.0)), throughput=0.0, main_share=0.0)
    a = obs.acuity(img, L)
    f, m = radial_mtf(img.psf, grid)
    fc = float(cutoff_cpd(f, m, L * img.throughput_mm2))
    return dict(fixed=a.fixed, ideal=a.ideal, censored=a.censored, cutoff_cpd=fc, cutoff_logmar=float(logmar(fc)),
                throughput=float(img.throughput_mm2), main_share=img.main_share)


def job(a):
    kind = a[0]
    if kind in ("prop", "proj", "fine"):
        _, M, L, n, w, sup, q = a
        prop = kind != "proj"
        z = cluster(M, n, w, sup, VERTEX if prop else 0.0)
        off = (0.0, 0.0) if q == 0 else cell_positions(single_film(M)["s"])[q - 1]
        grid = FINE if kind == "fine" else STANDARD_GRID
        return a, read(zones.retinal_image(Eye(M, pupil(M, L)), np.zeros((1, 2)), z, off, grid=grid, propagate_field=prop), L, grid)
    if kind == "pupil_plane":  # reference for projected estimates: solid rings designed and read in the pupil plane, fixed pupil
        _, M, L, p, d, n = a
        z = zones.Zones.design(M, d, n, 0.4, "none", vertex_mm=0.0)
        return a, read(zones.retinal_image(Eye(M, p), np.zeros((1, 2)), z, propagate_field=False), L)
    if kind == "fresnel":  # the cases of fresnel_check.py, propagated toward the eye
        _, i = a
        _, M, p, c, d = FRESNEL_CASES[i]
        c = np.array(c, float)
        sh = M * 1e-3 * c[np.argmin(np.hypot(c[:, 0], c[:, 1]))] / STANDARD_GRID.dtheta()
        P, t = zones.psf(STANDARD_GRID, Eye(M, p), c, zones.Zones(d), (0.0, 0.0), POLY_L, POLY_W)
        return a, read(RetinalImage(P, t, (float(sh[0]), float(sh[1])), 1.0), FRESNEL_L)
    raise ValueError(a)


CONV = ((4.0, 1, 0.4, "spokes"), (4.0, 1, 0.4, "sieve"), (6.0, 3, 0.2, "spokes"), (6.0, 3, 0.2, "sieve"), (2.0, 3, 0.2, "sieve"), (6.0, 0, 0.0, "none"))


def jobs():
    out = [("fresnel", i) for i in range(4)]
    out += [("fine", M, SUN, n, w, s, 0) for M, n, w, s in CONV]
    out += [("pupil_plane", 2.0, SUN, 2.8, 0.9, n) for n in (0, 1, 2, 3)] + [("pupil_plane", 4.0, SUN, 2.8, 0.7, n) for n in (0, 1, 2)]
    out += [("proj", M, L, 0, 0.0, "none", 0) for M in MS for L in LIGHTS]
    out += [("proj", M, SUN, n, 0.4, "spokes", 0) for M in (2.0, 4.0, 6.0) for n in RINGS]
    out += [("prop", 2.0, SUN, n, w, s, q) for n, w, s in DESIGNS for q in range(K + 1)]
    out += [("prop", M, L, n, w, s, 0) for L in LIGHTS for M in MS for n, w, s in designs(L) if (M, L) != (2.0, SUN)]
    return out


# ---------- running with a resumable cache
def version(extra=()):
    """Short hashes of the source files that produce the result (the code version)."""
    root = Path(__file__).resolve().parents[1]
    return {f: hashlib.sha256((root / f).read_bytes()).hexdigest()[:16] for f in SOURCES + tuple(extra)}


def run_jobs(name, todo, func, processes=PROCESSES):
    """Run func over todo in a pool. Finished jobs go to a cache in the system temp folder, so a rerun of the same code resumes."""
    key = json.dumps([CACHE_TAG, {f: v for f, v in version().items() if f.startswith("pinhole_vision/")}], sort_keys=True)
    cache = Path(tempfile.gettempdir()) / f"pinhole_vision_{name}_{hashlib.sha256(key.encode()).hexdigest()[:12]}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            try:
                k, v = json.loads(line)
                done[k] = v
            except ValueError:
                pass
    rest = [a for a in todo if repr(a) not in done]
    print(f"{name}: {len(todo)} jobs, {len(todo) - len(rest)} cached, cache {cache}", flush=True)
    t0 = time.time()
    with Pool(processes) as pool, open(cache, "a") as f:
        for i, (a, r) in enumerate(pool.imap_unordered(func, rest, chunksize=1)):
            done[repr(a)] = r
            f.write(json.dumps([repr(a), r], default=float) + "\n"); f.flush()
            if i % 25 == 0:
                print(f"  {i + 1}/{len(rest)}  {time.time() - t0:.0f} s", flush=True)
    return {repr(a): done[repr(a)] for a in todo}


# ---------- checks
def check_1():
    """A full binary zone plate (12 rings of half-width 0.5 pi on a full first zone) sends 1/pi^2 of the light on the pupil into the corrected focus."""
    out = []
    n = STANDARD_GRID.n // 2
    for M, p in ((1.0, 6.0), (2.0, 4.0)):
        for prop in (False, True):
            v = VERTEX if prop else 0.0
            d = 2 * np.sqrt(LAM0_UM / zones.film_power(M, v))
            z = zones.Zones.design(M, d, 12, 0.5, "none", vertex_mm=v)
            P1, _ = zones.psf(STANDARD_GRID, Eye(M, p, sce_rho=0.0), np.zeros((1, 2)), z, propagate_field=prop)
            P0, _ = zones.psf(STANDARD_GRID, Eye(0.0, p, sce_rho=0.0), np.zeros((1, 2)), zones.Zones(p + 1.0), propagate_field=False)
            e = float(P1[n, n] / P0[n, n])
            out.append(dict(M=M, pupil=p, propagated=prop, efficiency=e, ratio_to_1_over_pi2=e * np.pi**2))
    # the same plate designed for a far point behind the eye, M / (1 + vM): it focuses only if light ran from the pupil to the film
    wrong = []
    for M, p in ((2.0, 4.0), (4.0, 3.0)):
        Mw = M / (1 + M * 1e-3 * VERTEX)
        d = 2 * np.sqrt(LAM0_UM / Mw)
        z = zones.Zones(d, zones.zone_radii(Mw, d, 12, 0.5), "none")
        P1, _ = zones.psf(STANDARD_GRID, Eye(M, p, sce_rho=0.0), np.zeros((1, 2)), z)
        P0, _ = zones.psf(STANDARD_GRID, Eye(0.0, p, sce_rho=0.0), np.zeros((1, 2)), zones.Zones(p + 1.0), propagate_field=False)
        right = zones.Zones.design(M, 2 * np.sqrt(LAM0_UM / zones.film_power(M, VERTEX)), 12, 0.5, "none")
        P2, _ = zones.psf(STANDARD_GRID, Eye(M, p, sce_rho=0.0), np.zeros((1, 2)), right)
        wrong.append(dict(M=M, pupil=p, vertex_rule=float(P2[n, n] / P0[n, n]), reversed_rule=float(P1[n, n] / P0[n, n])))
    return dict(cases=out, target=1 / np.pi**2, tolerance=EFF_TOL, passed=all(abs(c["ratio_to_1_over_pi2"] - 1) <= EFF_TOL for c in out),
                direction=wrong)


def check_2(cells):
    grid = load_json("acuity_grid.json"); R = load_keyed("acuity_grid.json")
    fc = load_json("fresnel_check.json")
    tol = max(abs(v["projected"] - v["propagated"]) for v in fc.values())
    rows = []
    for M in MS:
        d = single_film(M)["d"]
        stored = R[("single", grid["MS"].index(M), grid["DS"].index(d))]
        for L in LIGHTS:
            want = stored[grid["LS"].index(L)]
            pj = cells[repr(("proj", M, L, 0, 0.0, "none", 0))]
            pp = cells[repr(("prop", M, L, 0, 0.0, "none", 0))]
            rows.append(dict(M=M, L=L, d=d, stored=want[:2], projected=[pj["fixed"], pj["ideal"]], propagated=[pp["fixed"], pp["ideal"]],
                             projected_equal=pj["fixed"] == want[0] and pj["ideal"] == want[1] and bool(pj["censored"]) == bool(want[2]),
                             propagated_shift=[pp["fixed"] - want[0], pp["ideal"] - want[1]]))
    names = [c[0] for c in FRESNEL_CASES]
    fr = [dict(case=names[i], projected=fc[names[i]]["projected"], stored_propagated=fc[names[i]]["propagated"],
               propagated_toward_eye=cells[repr(("fresnel", i))]["fixed"]) for i in range(4)]
    return dict(rows=rows, tolerance=tol, exact=all(r["projected_equal"] for r in rows),
                propagated_within_tolerance=all(abs(r["propagated_shift"][0]) <= tol for r in rows),
                largest_propagated_shift=max(abs(x) for r in rows for x in r["propagated_shift"]), fresnel_cases=fr,
                passed=all(r["projected_equal"] for r in rows) and all(abs(r["propagated_shift"][0]) <= tol for r in rows))


def check_3(cells):
    rows = []
    for M, n, w, s in CONV:
        a = cells[repr(("prop", M, SUN, n, w, s, 0))]; b = cells[repr(("fine", M, SUN, n, w, s, 0))]
        diff = {k: b[k] - a[k] for k in ("fixed", "ideal", "cutoff_logmar")}
        light = (b["throughput"] - a["throughput"]) / a["throughput"]
        ring = cluster(M, n, w, s).rings[-1] if n else None
        rows.append(dict(M=M, rings=n, half_width=w, support=s, narrowest_ring_samples=(ring[1] - ring[0]) / STANDARD_GRID.dx if ring else None,
                         standard=a, fine=b, diff=diff, throughput_change=light,
                         passed=all(abs(v) <= CONV_TOL for v in diff.values()) and abs(light) <= CONV_TOL_LIGHT))
    return dict(rows=rows, tolerance_logmar=CONV_TOL, tolerance_light=CONV_TOL_LIGHT, passed=all(r["passed"] for r in rows))


# ---------- summary and claim P-C
READERS = ("fixed", "ideal", "cutoff_logmar")


def summary(cells):
    rows = []
    for M in MS:
        base_light = cluster(M, 0, 0.0, "none").open_area()
        for L in LIGHTS:
            qs = range(K + 1) if (M, L) == (2.0, SUN) else (0,)
            single = {q: cells[repr(("prop", M, L, 0, 0.0, "none", q))] for q in qs}
            for n, w, s in designs(L):
                z = cluster(M, n, w, s)
                c = {q: cells[repr(("prop", M, L, n, w, s, q))] for q in qs}
                row = dict(M=M, L=L, pupil=pupil(M, L), rings=n, half_width=w, support=s, radii=z.rings, outer_radius=z.radius,
                           open_area=z.open_area(), light_ratio=z.open_area() / base_light,
                           fresnel_numbers=[fresnel_number(r) for r in z.rings], centre={k: c[0][k] for k in READERS + ("throughput",)})
                row["gain_centre"] = {k: single[0][k] - c[0][k] for k in READERS}
                if n == 0:
                    row["floor_logmar"] = floor_logmar(z.d)
                if len(qs) > 1:
                    for stat, fn in (("mean", np.mean), ("p90", lambda v: np.percentile(v, 90))):
                        row[f"cell_{stat}"] = {k: float(fn([c[q][k] for q in range(1, K + 1)])) for k in READERS}
                        row[f"gain_{stat}"] = {k: float(fn([single[q][k] for q in range(1, K + 1)]) - row[f"cell_{stat}"][k]) for k in READERS}
                if L == SUN:
                    key = repr(("proj", M, L, n, w, s, 0))
                    row["projected_centre"] = {k: cells[key][k] for k in READERS} if key in cells else None
                rows.append(row)
    return rows


def claim_pc(rows):
    """P-C: at -2 D in sunlight no ring design reads more than PC_MARGIN better than the single hole, for any reader, over one lattice cell."""
    sel = [r for r in rows if r["M"] == 2.0 and r["L"] == SUN and r["rings"] > 0]
    worst = max(((r["gain_" + st][k], r["rings"], r["half_width"], r["support"], st, k) for r in sel for st in ("mean", "p90") for k in READERS))
    return dict(statement="At -2 D in sunlight no ring arrangement reads more than %.2f logMAR better than the single hole, for the sharp reader, "
                          "the bound reader or the signed-MTF grating cutoff, in the mean or the 90th percentile over one lattice cell." % PC_MARGIN,
                largest_gain=dict(zip(("gain", "rings", "half_width", "support", "statistic", "reader"), worst)),
                falsified=bool(worst[0] > PC_MARGIN))


def run():
    ver = version()
    c1 = check_1(); print("check 1:", "pass" if c1["passed"] else "FAIL", [round(c["efficiency"], 4) for c in c1["cases"]], flush=True)
    cells = run_jobs("zone_holes", jobs(), job, int(os.environ.get("ZONE_PROCESSES", PROCESSES)))
    rows = summary(cells)
    obs = observer()
    return dict(
        about=__doc__.split("\n")[0], version=ver, python=platform.python_version(), numpy=np.__version__,
        inputs=dict(MS=MS, lights=LIGHTS, rings=RINGS, half_widths=WIDTHS, supports=SUPPORTS, positions=K, bridge_mm=zones.Zones(1.0).bridge_mm,
                    spokes=zones.Zones(1.0).spokes, single_film={str(M): single_film(M) for M in MS},
                    pupils={f"{M}_{L:.0f}": pupil(M, L) for M in MS for L in LIGHTS},
                    cell_positions={str(M): cell_positions(single_film(M)["s"]).tolist() for M in MS}),
        eye=dict(vertex_mm=VERTEX, sce_rho=Eye(0, 1).sce_rho, wavelengths_um=POLY_L, weights=POLY_W, chromatic="Thibos et al. 1992",
                 design_wavelength_um=LAM0_UM, design_power="M / (1 - M v), the focus error seen at the film"),
        observer=dict(kappa=obs.kappa, canvas=obs.settings.canvas, sizes=[obs.settings.lo, obs.settings.hi, obs.settings.nsize], nmc=obs.settings.nmc),
        checks=dict(check_1=c1, check_2=check_2(cells), check_3=check_3(cells)),
        claim_PC=claim_pc(rows), summary=rows, cells=cells)


def main():
    out = run()
    save_json("zone_holes.json", out)
    ch = out["checks"]
    print("check 1 %s, check 2 %s (exact %s, largest propagated shift %.4f, tolerance %.4f), check 3 %s" % (
        ch["check_1"]["passed"], ch["check_2"]["passed"], ch["check_2"]["exact"], ch["check_2"]["largest_propagated_shift"],
        ch["check_2"]["tolerance"], ch["check_3"]["passed"]))
    print("claim P-C falsified:", out["claim_PC"]["falsified"], out["claim_PC"]["largest_gain"])


if __name__ == "__main__":
    main()
