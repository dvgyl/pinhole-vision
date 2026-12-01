"""Model predictions for two trials of 125-hole pinhole glasses: contrast sensitivity, pupil and depth of focus.

Kim et al. 2014 and 2017 measured, at 85 cd/m2, the contrast sensitivity at 3, 6, 12 and 18 cpd, the pupil behind the
glasses and the depth of focus, with no glasses, with one 0.9 mm hole (2017 only) and with 125 holes (data/K_arrays.yaml).

- T48: change of log contrast sensitivity from the baseline. The optics give the signed transfer function in focus
  (M = 0); the library's Barten model gives the neural sensitivity at the retinal illuminance luminance x throughput.
  Each arm uses its measured pupil. The 125-hole arm is the mean over 36 pupil positions.
- T49: pupil from the Watson-Yellott formula. 125 holes: the film is a grey filter of its open area. One hole: the
  pupil of a bare eye that gets the same retinal flux as the eye behind the hole.
- T50: depth of focus at 20/25 from the two-term law MAR^2 = (a lambda/d)^2 + (b M d)^2 (aperture_law.json).

Every test and criterion is fixed in TESTS before the run. A failed test stays in the result.
"""
import hashlib, json, os, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from pinhole_vision import POLY_L, POLY_W, STANDARD_GRID, Eye, psf, radial_mtf, watson_yellott
from pinhole_vision.observer import csf_neural, intrinsic_mtf
from ._shared import RESULTS, TRAY, load_json
from .floor_scale import COMMERCIAL_T, finish, law_mar, meta

DATA = Path(__file__).resolve().parents[1] / "data" / "K_arrays.yaml"
PROCESSES = int(os.environ.get("PROCESSES", "2"))
PUPIL_AREA_DEG2 = 1000.0  # field size of the pupil formula, as in every film study of this project
CELL = (3.0, 6.0)  # one period (mm) of TRAY: 3 mm pitch, rows 3 mm apart and shifted by half a pitch
N_SIDE = 6  # 6 x 6 pupil positions on that period
ARMS = (("kim2017", "single"), ("kim2017", "multi"), ("kim2014", "multi"))

TESTS = dict(
    T48=dict(claim="Contrast sensitivity through holes",
             what="Change of log contrast sensitivity from baseline at 3, 6, 12, 18 cpd: one hole and 125 holes (Kim 2017), 125 holes (Kim 2014)",
             tolerance_log=0.15, sign_test="125 holes minus one hole at 12 cpd (Kim 2017) has the measured sign (+0.10)",
             passed_if="all 12 changes within 0.15 log units of the measured change, and the sign test holds"),
    T49=dict(claim="Pupil behind the glasses",
             what="Formula pupil at 85 cd/m2 x open area against 5.3 mm (2017) and 6.0 mm (2014); one hole at equal retinal flux against 5.9 mm",
             tolerance_mm=0.5, passed_if="all three within 0.5 mm"),
    T50=dict(claim="Depth of focus",
             what="Range of defocus with 20/25 or better from the law, 0.9 mm hole, against 3.27 D (one hole) and 3.09 D (125 holes), Kim 2017",
             tolerance_D=0.5, criterion_logmar=float(np.log10(25 / 20)), passed_if="both within 0.5 D; Kim 2014 (3.90 D, 0.5 D steps) is reported, not tested"),
)


def data():
    return json.loads(DATA.read_text())


def positions():
    """36 pupil centres (mm) on a 6 x 6 grid of equal cells over one period of TRAY."""
    u = (np.arange(N_SIDE) + 0.5) / N_SIDE
    X, Y = np.meshgrid(u * CELL[0], u * CELL[1])
    return np.column_stack([X.ravel(), Y.ravel()])


# ---------- resumable pool run (at most PROCESSES workers)
def resumable_map(name, job, todo, processes=PROCESSES):
    """Run job(item) -> (item, value) over todo, keyed by repr(item); finished items go to results/<name>.partial.jsonl."""
    path = RESULTS / f"{name}.partial.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                k, v = json.loads(line); done[k] = v
            except ValueError:
                pass  # a line cut short by an interruption
        path.write_text("".join(json.dumps([k, v]) + "\n" for k, v in done.items()))
    rest = [a for a in todo if repr(a) not in done]
    print(f"{name}: {len(todo) - len(rest)} of {len(todo)} items from an earlier run", flush=True)
    t0 = time.time()
    with open(path, "a") as f, Pool(processes) as pool:
        for n, (a, v) in enumerate(pool.imap(job, rest, chunksize=1)):
            done[repr(a)] = v
            f.write(json.dumps([repr(a), v]) + "\n"); f.flush()
            print(f"  {n + 1}/{len(rest)} {time.time() - t0:.0f} s", flush=True)
    return done


# ---------- T48: contrast sensitivity
def optics_of(study, arm, q):
    """Eye, hole centres and pupil position of one arm (in focus, measured pupil)."""
    d = data()
    eye = Eye(0.0, d[study]["pupil_mm"][arm][0])
    if arm == "baseline":
        return eye, None, (0.0, 0.0)
    if arm == "single":
        return eye, np.array([[0.0, 0.0]]), (0.0, 0.0)
    return eye, TRAY, tuple(positions()[q])


def job(a):
    """Signed transfer function at the chart frequencies and the throughput (mm^2) of one arm at one pupil position.

    Items ("nolca", study, arm, q) switch off the chromatic focus error (a diagnostic, not a test).
    """
    study, arm, q = a[-3:]
    eye, centers, off = optics_of(study, arm, q)
    P, t = psf(STANDARD_GRID, eye, centers, data()["glasses"]["hole_mm"], off, POLY_L, POLY_W, lca=a[0] != "nolca")
    f, m = radial_mtf(P, STANDARD_GRID)
    freqs = data()[study]["cs_frequencies_cpd"]
    return a, dict(mtf=[float(x) for x in np.interp(freqs, f, m)], throughput=float(t))


def jobs():
    out = [(s, "baseline", 0) for s in ("kim2017", "kim2014")] + [("kim2017", "single", 0)]
    out += [(s, "multi", q) for s in ("kim2017", "kim2014") for q in range(N_SIDE**2)]
    return out + [("nolca", "kim2017", arm, q) for arm, n in (("baseline", 1), ("single", 1), ("multi", N_SIDE**2)) for q in range(n)]


def log_cs(cell, freqs, luminance):
    """log10 contrast sensitivity of the library's Barten model behind the given optics (absolute level not tested)."""
    u = np.asarray(freqs, float)
    s = np.asarray(cell["mtf"]) * intrinsic_mtf(u) * csf_neural(u, luminance * cell["throughput"])
    return np.log10(np.where(s > 0, s, np.nan))


def changes(cells, study, arm, prefix=()):
    """Model change of log CS from the baseline at each chart frequency: per position, and its optical part log10(MTF/MTF_0)."""
    D = data()[study]; freqs, L = D["cs_frequencies_cpd"], D["luminance_cd_m2"]
    b = cells[repr(prefix + (study, "baseline", 0))]
    qs = range(N_SIDE**2) if arm == "multi" else (0,)
    c = [cells[repr(prefix + (study, arm, q))] for q in qs]
    per = np.array([log_cs(x, freqs, L) - log_cs(b, freqs, L) for x in c])
    optical = np.array([np.log10(np.asarray(x["mtf"]) / np.asarray(b["mtf"])) for x in c])
    return per, optical


def contrast(cells):
    d = data(); rows = []
    for study, arm in ARMS:
        D = d[study]; freqs = D["cs_frequencies_cpd"]
        per, optical = changes(cells, study, arm)
        model = per.mean(0)
        meas = np.array([v[0] for v in D["cs_log"][arm]]) - np.array([v[0] for v in D["cs_log"]["baseline"]])
        for i, u in enumerate(freqs):
            diff = float(model[i] - meas[i])
            rows.append(dict(study=study, arm=arm, cpd=u, measured=float(meas[i]), model=float(model[i]), model_min=float(per[:, i].min()),
                             model_max=float(per[:, i].max()), optical=float(optical[:, i].mean()),
                             light=float(model[i] - optical[:, i].mean()), diff=diff, passed=bool(abs(diff) <= TESTS["T48"]["tolerance_log"])))
    get = lambda arm, u: next(r for r in rows if r["study"] == "kim2017" and r["arm"] == arm and r["cpd"] == u)
    sign = dict(cpd=12, measured=get("multi", 12)["measured"] - get("single", 12)["measured"], model=get("multi", 12)["model"] - get("single", 12)["model"])
    sign["passed"] = bool(np.sign(sign["model"]) == np.sign(sign["measured"]))
    illum = {f"{s}_{a}": float(d[s]["luminance_cd_m2"] * np.mean([cells[repr((s, a, q))]["throughput"]
                                                                    for q in (range(N_SIDE**2) if a == "multi" else (0,))]))
             for s, a in (("kim2017", "baseline"), ("kim2014", "baseline")) + ARMS}
    baseline_abs = {s: dict(zip(map(str, d[s]["cs_frequencies_cpd"]), log_cs(cells[repr((s, "baseline", 0))], d[s]["cs_frequencies_cpd"],
                                                                                d[s]["luminance_cd_m2"]).tolist())) for s in ("kim2017", "kim2014")}
    n_pass = sum(r["passed"] for r in rows)
    return dict(TESTS["T48"], rows=rows, sign=sign, retinal_illuminance_td=illum, baseline_log_cs_model=baseline_abs, passes=n_pass, of=len(rows),
                passed=bool(n_pass == len(rows) and sign["passed"]), diagnostic_no_chromatic=parallax(cells))


def parallax(cells):
    """Diagnostic added after the first run: Kim 2017 without the chromatic focus error. A hole off the pupil centre then
    no longer shifts the blue and red images sideways (transverse chromatic aberration)."""
    freqs = data()["kim2017"]["cs_frequencies_cpd"]
    out = {}
    for arm in ("single", "multi"):
        with_lca, _ = changes(cells, "kim2017", arm)
        without, _ = changes(cells, "kim2017", arm, ("nolca",))
        out[arm] = dict(cpd=freqs, with_chromatic=with_lca.mean(0).tolist(), without_chromatic=without.mean(0).tolist())
    i = freqs.index(12)
    out["multi_minus_single_12cpd"] = dict(with_chromatic=out["multi"]["with_chromatic"][i] - out["single"]["with_chromatic"][i],
                                           without_chromatic=out["multi"]["without_chromatic"][i] - out["single"]["without_chromatic"][i])
    out["note"] = "Not a test. It shows how much of the 125-hole loss comes from chromatic parallax of holes off the pupil centre."
    return out


# ---------- T49: pupil
def equal_flux_pupil(L, d, area=PUPIL_AREA_DEG2):
    """Pupil of a bare eye whose retinal flux L_eff p(L_eff)^2 equals that through one hole, L d^2 (no Stiles-Crawford weight)."""
    g = lambda x: np.exp(x) * watson_yellott(np.exp(x), area) ** 2 - L * d * d
    Le = float(np.exp(brentq(g, np.log(1e-6), np.log(L), xtol=1e-14)))
    return float(watson_yellott(Le, area)), Le


def pupil():
    d = data(); hole = d["glasses"]["hole_mm"]; tol = TESTS["T49"]["tolerance_mm"]
    rows = []
    for study in ("kim2017", "kim2014"):
        L = d[study]["luminance_cd_m2"]
        p = float(watson_yellott(L * COMMERCIAL_T, PUPIL_AREA_DEG2))
        rows.append(dict(study=study, arm="multi", rule="grey filter: luminance x open area", luminance=L * COMMERCIAL_T, model=p,
                         age_cohort=float(watson_yellott(L * COMMERCIAL_T, PUPIL_AREA_DEG2, age=d[study]["age_mean"]))))
    L = d["kim2017"]["luminance_cd_m2"]
    p, Le = equal_flux_pupil(L, hole)
    rows.append(dict(study="kim2017", arm="single", rule="equal retinal flux: L_eff p(L_eff)^2 = L d^2", luminance=Le, model=p,
                     age_cohort=float(watson_yellott(Le, PUPIL_AREA_DEG2, age=d["kim2017"]["age_mean"]))))
    for r in rows:
        m = d[r["study"]]["pupil_mm"][r["arm"]]
        r.update(measured=m[0], measured_sd=m[1], offset=m[0] - r["model"], passed=bool(abs(m[0] - r["model"]) <= tol))
    base = [dict(study=s, measured=d[s]["pupil_mm"]["baseline"][0], model=float(watson_yellott(d[s]["luminance_cd_m2"], PUPIL_AREA_DEG2)))
            for s in ("kim2017", "kim2014")]
    return dict(TESTS["T49"], open_area=COMMERCIAL_T, area_deg2=PUPIL_AREA_DEG2, age=25, rows=rows, baseline_reported=base,
                offsets_for_design_map={f"{r['study']}_{r['arm']}": r["offset"] for r in rows}, passed=bool(all(r["passed"] for r in rows)))


# ---------- T50: depth of focus
def law_dof(d, a, b, logmar):
    """Total range (D) of defocus, both signs, over which the law's MAR stays at or below 10^logmar arcmin; 0 if never."""
    mar0 = law_mar(d, 0.0, a, b)
    lim = 10**logmar
    if mar0 >= lim:
        return 0.0
    per_D = law_mar(d, 1.0, a, b) ** 2 - mar0**2  # (b d)^2 in arcmin^2 per D^2
    return float(2 * np.sqrt((lim**2 - mar0**2) / per_D))


def depth():
    d = data(); law = load_json("aperture_law.json")["inputs"]; a, b = law["a"], law["b"]
    crit = TESTS["T50"]["criterion_logmar"]; hole = d["glasses"]["hole_mm"]
    model = law_dof(hole, a, b, crit)
    rows = []
    for study, arm in ARMS:
        m = d[study]["dof_D"][arm]
        tested = study == "kim2017"
        rows.append(dict(study=study, arm=arm, measured=m[0], measured_sd=m[1], step_D=d[study]["dof_step_D"], model=model, diff=model - m[0],
                         tested=tested, passed=bool(abs(model - m[0]) <= TESTS["T50"]["tolerance_D"]) if tested else None))
    return dict(TESTS["T50"], a=a, b=b, hole_mm=hole, model=model, in_focus_logmar=float(np.log10(law_mar(hole, 0.0, a, b))), rows=rows,
                note="No cycloplegia: accommodation can clear minus lenses, so the measured range includes accommodation. The law has none.",
                passed=bool(all(r["passed"] for r in rows if r["tested"])))


def run():
    cells = resumable_map("array_tests", job, jobs())
    d = data()
    return dict(meta=meta("array_tests", "optics", "observer", "film"),
                inputs=dict(data="data/K_arrays.yaml", data_version=hashlib.sha256(DATA.read_bytes()).hexdigest()[:12],
                            reads=["aperture_law.json"], positions=positions().tolist(), open_area=COMMERCIAL_T, layout="studies/_shared.py TRAY",
                            assumptions=d["assumptions"]),
                eye=dict(M=0.0, grid=[STANDARD_GRID.n, STANDARD_GRID.width_mm], wavelengths="POLY_L, POLY_W (5)", sce_rho=Eye(0, 1).sce_rho,
                         chromatic="Thibos et al. 1992", neural="Barten (observer.BARTEN), retinal illuminance = luminance x throughput",
                         pupil_formula=f"watson_yellott(L, {PUPIL_AREA_DEG2:g}), age 25, two eyes"),
                tests=TESTS, T48=contrast(cells), T49=pupil(), T50=depth(), cells=cells)


def main():
    out = run(); finish("array_tests", out)
    for t in ("T48", "T49", "T50"):
        print(t, "PASS" if out[t]["passed"] else "FAIL")
    for r in out["T48"]["rows"]:
        print("  T48 %s %-6s %2d cpd measured %+.2f model %+.3f (%+.3f to %+.3f) %s" % (
            r["study"], r["arm"], r["cpd"], r["measured"], r["model"], r["model_min"], r["model_max"], "pass" if r["passed"] else "FAIL"))
    s = out["T48"]["sign"]; print("  T48 sign at 12 cpd: measured %+.2f model %+.3f %s" % (s["measured"], s["model"], "pass" if s["passed"] else "FAIL"))
    for r in out["T49"]["rows"]:
        print("  T49 %s %-6s measured %.1f model %.2f %s" % (r["study"], r["arm"], r["measured"], r["model"], "pass" if r["passed"] else "FAIL"))
    for r in out["T50"]["rows"]:
        print("  T50 %s %-6s measured %.2f model %.2f %s" % (r["study"], r["arm"], r["measured"], r["model"], {True: "pass", False: "FAIL", None: "reported"}[r["passed"]]))


if __name__ == "__main__":
    main()
