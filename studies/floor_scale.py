"""Stripe limit of a round hole, and a two-term law for the clinical grid.

A round hole of diameter d passes no stripes finer than its cutoff, d/lambda cycles per radian. The three bars of a
tumbling E repeat every two strokes, so the bars vanish when the stroke is smaller than lambda/(2d). We call this the
stripe limit. The template readers can read below it, because they use the coarse shape of the E. People cannot.

This study
1. compares the stripe limit and the grating observer's cutoff with the in-focus clinical cells (claim P-A),
2. caps the letter readers at the stripe limit of a single round hole and reports the capped headline values,
3. fits MAR^2 = (a lambda/d)^2 + (b M d)^2 to the clinical cells with d <= 2 mm (claim P-B).

The cap applies only to holes that are round and separate. For a film whose holes are more than 2d apart, the transfer
function is exactly zero between d/lambda and (s - d)/lambda, so the cap of one hole holds for the film too.
"""
import hashlib, json, platform, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import least_squares
from pinhole_vision import ARCMIN, DEG, POLY_L, POLY_W, STANDARD_GRID, Eye, cutoff_cpd, radial_mtf, retinal_image, spacing
from pinhole_vision.optics import LAM0_UM
from ._shared import HOLLADAY, PROCESSES, RESULTS, TRAY, load_json, load_keyed, observer, save_json

LAM_UM = LAM0_UM  # wavelength of the stripe limit and the law (um), the peak of the photopic spectrum
HOLES = 2.0  # largest clinical aperture (mm) in the law's fit
TEST_HOLE = 1.0  # claim P-A is tested on in-focus cells with apertures up to this size (mm)
P_A_MARGIN = 0.05  # P-A fails if a cell reads more than this (logMAR) better than the limit
P_B_RMS, P_B_C = 0.10, (2.4, 4.0)  # P-B fails if the RMS (logMAR) is larger, or c = a/b falls outside this range
LAW_MS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)  # myopia (D) for the law's best hole and best acuity
DESIGN = dict(M=2.0, d=0.9, T=0.12, L=4000.0)  # the design film in sunlight
COMMERCIAL_T = float(np.pi * 0.9**2 / 4 / 9.0)  # 0.9 mm holes, one per 9 mm^2 (3 mm staggered rows)

# The clinical table's own "theoretical diffraction limit" row (Snellen 20/x), Holladay et al. 1991 via US 5,709,218
HOLLADAY_TDL = {0.5: 36, 1.0: 18, 2.0: 9}
# Mean acuity through multiple-pinhole discs, 13 subjects of mean refraction -4.0 D (Whitney and O'Connor 2009, abstract)
WHITNEY = {0.5: 0.28, 0.75: 0.31}


def code_version(*files):
    """Short SHA-256 of each source file, so a result records the code that wrote it."""
    root = Path(__file__).resolve().parents[1]
    return {f: hashlib.sha256((root / f).read_bytes()).hexdigest()[:12] for f in files}


def meta(study, *library):
    return dict(study=study, code=code_version(f"studies/{study}.py", *(f"pinhole_vision/{m}.py" for m in library)),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def stripe_cutoff_cpd(d, lam_um=LAM_UM):
    """Cutoff frequency d/lambda of a round hole of diameter d (mm), in cycles per degree."""
    return d / (lam_um * 1e-3) * DEG


def stripe_floor(d, lam_um=LAM_UM):
    """Stripe limit in logMAR: the stroke lambda/(2d) at which the bars of an E reach the hole's cutoff."""
    return float(np.log10(lam_um * 1e-3 / (2 * d) / ARCMIN))


def resumable_map(name, job, todo):
    """Run job(item) -> (item, value) over todo in a process pool, keyed by repr(item).

    Each finished item is appended to results/<name>.partial.jsonl, so an interrupted run continues where it stopped.
    JSON keeps floats exactly, so the values equal those of an uninterrupted run. Remove the file after the final save.
    """
    path = RESULTS / f"{name}.partial.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                k, v = json.loads(line); done[k] = v
            except ValueError:
                pass  # a line cut short by the interruption
        path.write_text("".join(json.dumps([k, v]) + "\n" for k, v in done.items()))
    rest = [a for a in todo if repr(a) not in done]
    print(f"{name}: {len(todo) - len(rest)} of {len(todo)} items from an earlier run", flush=True)
    t0 = time.time()
    with open(path, "a") as f, Pool(PROCESSES) as pool:
        for n, (a, v) in enumerate(pool.imap(job, rest, chunksize=1)):
            done[repr(a)] = v
            f.write(json.dumps([repr(a), v]) + "\n"); f.flush()
            if n % 20 == 0:
                print(n, "/", len(rest), "%.0f s" % (time.time() - t0), flush=True)
    return done


def finish(name, out):
    """Save a result and remove the partial file of resumable_map."""
    save_json(f"{name}.json", out)
    (RESULTS / f"{name}.partial.jsonl").unlink(missing_ok=True)


def nearest_spacing(pts):
    """Smallest centre-to-centre distance (mm) of a hole layout."""
    dist = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
    return float(np.min(dist[dist > 0]))


def law_mar(d, M, a, b, lam_um=LAM_UM):
    """Two-term law: MAR (arcmin) through a hole of d mm at M dioptres. lambda/d and M d are both in radians."""
    lam = lam_um * 1e-6
    return float(np.hypot(a * lam / (d * 1e-3), b * M * d * 1e-3) / ARCMIN)


def law_best(M, a, b, lam_um=LAM_UM):
    """Best hole d* = sqrt(c lambda/M) (mm) and best acuity MAR* = sqrt(2 a b lambda M) (logMAR) of the law."""
    lam = lam_um * 1e-6
    return float(np.sqrt(a / b * lam / M) * 1e3), float(np.log10(np.sqrt(2 * a * b * lam * M) / ARCMIN))


def grating(eye, d, luminances):
    """Grating observer (signed transfer function) through one centred hole: cutoff (cpd) at each luminance."""
    img = retinal_image(eye, np.array([[0.0, 0.0]]), d)
    f, m = radial_mtf(img.psf, STANDARD_GRID)
    return {f"{L:g}": float(cutoff_cpd(f, m, L * img.throughput_mm2)) for L in luminances}


def stripe_limit(grid, R):
    """Claim P-A: clinical cells against the stripe limit, with both letter readers and the grating observer."""
    HD, HP = grid["HD"], grid["HP"]
    cells = []
    for j, p in enumerate(HP):
        if p > HOLES:
            continue
        g = grating(Eye(0.0, p + 0.01), p, (120.0,))["120"]
        for i, D in enumerate(HD):
            meas = HOLLADAY[D][j]
            cells.append(dict(D=D, d=p, measured=meas, floor=stripe_floor(p), margin=stripe_floor(p) - meas, sharp=R[("hol", i, j)][0],
                              bound=R[("hol", i, j)][1], **(dict(grating_cpd=g, grating_stripe=float(np.log10(30 / g))) if D == 0 else {})))
    tested = [c for c in cells if c["D"] == 0 and c["d"] <= TEST_HOLE]
    worst = max(c["margin"] for c in tested)
    tdl = {f"{p:g}": dict(snellen=x, logmar=float(np.log10(x / 20)), implied_lam_um=float(2 * p * 1e3 * x / 20 * ARCMIN))
           for p, x in HOLLADAY_TDL.items()}
    other = {f"{p:g}": dict(measured=v, floor=stripe_floor(p), margin=stripe_floor(p) - v) for p, v in WHITNEY.items()}
    allsmall = [c for c in cells if c["d"] <= TEST_HOLE]
    return dict(lam_um=LAM_UM, test=dict(holes_up_to=TEST_HOLE, defocus=0.0, max_margin=P_A_MARGIN, worst=worst,
                                          passed=bool(worst <= P_A_MARGIN), cells=len(tested)),
                all_small_holes=dict(cells=len(allsmall), worst=max(c["margin"] for c in allsmall)),
                cells=cells, holladay_tdl=tdl, whitney_2009=other)


def single_hole(grid, R, M):
    """Both readers through one centred hole at M dioptres, uncapped and capped, at every luminance and diameter."""
    MS, DS, LS = grid["MS"], grid["DS"], grid["LS"]
    i = MS.index(M)
    out = {}
    for k, L in enumerate(LS):
        js = [j for j in range(len(DS)) if ("single", i, j) in R]
        rows = [dict(d=DS[j], sharp=R[("single", i, j)][k][0], bound=R[("single", i, j)][k][1], floor=stripe_floor(DS[j])) for j in js]
        for r in rows:
            r["sharp_capped"], r["bound_capped"] = max(r["sharp"], r["floor"]), max(r["bound"], r["floor"])
        best = {key: min(rows, key=lambda r: r[key]) for key in ("sharp", "bound", "sharp_capped", "bound_capped")}
        out[f"{L:g}"] = dict(rows=rows, best={key: dict(d=r["d"], logmar=r[key]) for key, r in best.items()})
    return out


def model_c(grid, R, L, key):
    """The model's constant c: median of d_best^2 M / lambda over the prescriptions, as in d = sqrt(c lambda/M)."""
    cs = []
    for M in grid["MS"]:
        if M > 0:
            b = single_hole(grid, R, M)[f"{L:g}"]["best"][key]
            cs.append(b["d"] ** 2 * M / (LAM_UM * 1e-3) * 1e-3)
    return float(np.median(cs))


def headline(grid, R):
    """Capped values for the light-level gain and the films in sunlight."""
    M, d = DESIGN["M"], DESIGN["d"]
    sh = single_hole(grid, R, M)
    dim, sun = sh["30"], sh["4000"]
    same = {L: next(r for r in sh[L]["rows"] if r["d"] == d) for L in ("30", "120", "4000")}
    gain = dict(best_hole_uncapped=dict(dim=dim["best"]["sharp"], sun=sun["best"]["sharp"], lines=10 * (dim["best"]["sharp"]["logmar"] - sun["best"]["sharp"]["logmar"])),
                best_hole_capped=dict(dim=dim["best"]["sharp_capped"], sun=sun["best"]["sharp_capped"],
                                      lines=10 * (dim["best"]["sharp_capped"]["logmar"] - sun["best"]["sharp_capped"]["logmar"])),
                same_hole_capped=dict(d=d, dim=same["30"]["sharp_capped"], room=same["120"]["sharp_capped"], sun=same["4000"]["sharp_capped"],
                                      lines=10 * (same["30"]["sharp_capped"] - same["4000"]["sharp_capped"])))
    hexv = np.array([R[("array", DESIGN["T"], "tri", q)][:2] for q in range(36)])
    com = np.array([r[:2] for r in load_json("commercial_sun.json")["res"]])
    fl = stripe_floor(d)
    films = {}
    for name, v, s in (("hexagonal_12", hexv, float(spacing("tri", DESIGN["T"], d))), ("commercial", com, nearest_spacing(TRAY))):
        films[name] = dict(spacing=s, zero_band_cpd=[stripe_cutoff_cpd(d), stripe_cutoff_cpd(s - d)], cap_holds=bool(s > 2 * d), positions=len(v),
                           **{f"{reader}_{stat}{suffix}": float(f(np.maximum(v[:, k], fl) if suffix else v[:, k]))
                              for k, reader in enumerate(("sharp", "bound")) for stat, f in (("mean", np.mean), ("p90", lambda x: np.percentile(x, 90)))
                              for suffix in ("", "_capped")})
    cs = {f"{reader}_{L:g}": model_c(grid, R, L, reader) for reader in ("sharp", "sharp_capped", "bound", "bound_capped") for L in (120.0, 4000.0)}
    return dict(design=DESIGN, commercial_T=COMMERCIAL_T, floor_design_hole=fl, cutoff_design_hole_cpd=stripe_cutoff_cpd(d),
                grating_design_hole_cpd=grating(Eye(M, 6.5), d, (30.0, 120.0, 4000.0)), light_gain=gain, films=films, model_c=cs, single_minus2=sh)


def two_term_law(grid):
    """Claim P-B: fit the law to the clinical cells with d <= 2 mm, by least squares in logMAR."""
    HD, HP = grid["HD"], grid["HP"]
    cells = [(D, p, HOLLADAY[D][j]) for D in HD for j, p in enumerate(HP) if p <= HOLES]

    def fit(sel):
        D, p, m = (np.array(x, float) for x in zip(*sel))
        res = lambda x: np.log10([law_mar(pi, Di, np.exp(x[0]), np.exp(x[1])) for pi, Di in zip(p, D)]) - m
        x = least_squares(res, np.log([0.5, 0.15]), xtol=1e-14, ftol=1e-14, gtol=1e-14).x
        a, b = float(np.exp(x[0])), float(np.exp(x[1])); r = res(x)
        return dict(a=a, b=b, c=a / b, rms=float(np.sqrt(np.mean(r**2))), max_abs=float(np.max(np.abs(r))), cells=len(sel),
                    residuals=[dict(D=float(Di), d=float(pi), measured=float(mi), law=float(mi + ri)) for Di, pi, mi, ri in zip(D, p, m, r)])

    main, defocused = fit(cells), fit([c for c in cells if c[0] > 0])
    a, b = main["a"], main["b"]
    best = {f"{M:g}": dict(zip(("d", "logmar"), law_best(M, a, b))) for M in LAW_MS}
    m2020 = float(ARCMIN**2 / (2 * a * b * LAM_UM * 1e-6))  # myopia (D) above which the law's best acuity is worse than 20/20
    passed = bool(main["rms"] <= P_B_RMS and P_B_C[0] <= main["c"] <= P_B_C[1])
    return dict(lam_um=LAM_UM, fit=main, fit_defocused_only=defocused, best=best, myopia_limit_2020=m2020,
                test=dict(max_rms=P_B_RMS, c_range=list(P_B_C), passed=passed))


def run():
    grid, R = load_json("acuity_grid.json"), load_keyed("acuity_grid.json")
    obs = observer()
    return dict(meta=meta("floor_scale", "optics", "film", "observer"),
                inputs=dict(lam_um=LAM_UM, kappa=obs.kappa, spectrum_um=list(POLY_L), spectrum_weights=list(POLY_W), sce_rho=Eye(0, 1).sce_rho,
                            clinical_luminance=120.0, grid_mm=[STANDARD_GRID.n, STANDARD_GRID.width_mm], reads=["acuity_grid.json", "commercial_sun.json"]),
                stripe_limit=stripe_limit(grid, R), headline=headline(grid, R), two_term_law=two_term_law(grid))


def main():
    out = run(); save_json("floor_scale.json", out)
    pa, pb, h = out["stripe_limit"]["test"], out["two_term_law"], out["headline"]
    print(f"P-A: worst in-focus margin {pa['worst']:+.3f} logMAR (limit {pa['max_margin']}): {'PASS' if pa['passed'] else 'FAIL'}")
    f = pb["fit"]
    print(f"P-B: a {f['a']:.3f} b {f['b']:.3f} c {f['c']:.2f} RMS {f['rms']:.3f} on {f['cells']} cells: {'PASS' if pb['test']['passed'] else 'FAIL'}")
    g = h["light_gain"]
    print("light gain, lines: best hole uncapped %.1f, capped %.1f, same hole capped %.1f" % (g["best_hole_uncapped"]["lines"], g["best_hole_capped"]["lines"], g["same_hole_capped"]["lines"]))
    for n, v in h["films"].items():
        print(f"{n}: sharp mean {v['sharp_mean']:+.3f} capped {v['sharp_mean_capped']:+.3f}; bound mean {v['bound_mean']:+.3f} capped {v['bound_mean_capped']:+.3f}")


if __name__ == "__main__":
    main()
