"""Where does the model miss the 125-hole arm of the Kim 2017 trial?

The trial measured logMAR 0.53 with no glasses, 0.20 through one hole and 0.18 through 125-hole glasses (36 people,
4 m chart, 85 cd/m2). The model matches the first two arms and reads the third too poorly. This study
1. splits each arm by myopia, with the stored cells of acuity_grid and a cohort that matches the published refractions,
2. recomputes the psychometric curves of all three arms and reads them with the clinical reading-down rule,
3. predicts the one-hole arm with the two-term law of floor_scale, which needs no reader.

Between two holes 3 mm apart, the images of a letter are M x 3 mm apart (radians, M in dioptres). Where this shift is
smaller than the letter, the second image lies on the letter itself.
"""
import sys
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import beta
from pinhole_vision import ARCMIN, Eye, first_crossing, read_down, retinal_image
from ._shared import KOFF, TRAY, load_json, load_keyed, observer
from .floor_scale import finish, law_mar, meta, resumable_map, stripe_floor

MEASURED = dict(naked=0.53, single=0.20, multi=0.18)  # Kim 2017, distance acuity (logMAR), means of 36 people
PUPILS = dict(naked=3.5, single=5.9, multi=5.3)  # mm, measured at 85 cd/m2 in each arm
LUMINANCE, HOLE, PITCH = 85.0, 0.9, 3.0  # cd/m2, mm, mm
# Published cohort: 32 myopes from -6.0 to -0.5 D, 4 hyperopes from +0.5 to +0.75 D, mean -2.70 D, SD 2.30 D.
N_MYOPES, MYOPE_RANGE, MOMENTS = 32, (-6.0, -0.5), (-2.70, 2.30)
HYPEROPES = np.round(np.linspace(0.5, 0.75, 4), 2)  # assumed evenly spread
CHART_RELIEF = 0.25  # D: a 4 m chart needs 0.25 D less far point than infinity; hyperopes accommodate to zero
BANDS = ((0.0, 1.0), (1.0, 3.0), (3.0, 6.0))  # D, by effective myopia


def cohort_shape():
    """Beta shape of the myopes' refractions that gives the published mean and SD (rounded to 3 decimals)."""
    q = (np.arange(N_MYOPES) + 0.5) / N_MYOPES
    lo, hi = MYOPE_RANGE
    se = lambda x: np.concatenate([lo + (hi - lo) * beta.ppf(q, *x), HYPEROPES])
    res = lambda x: [se(x).mean() - MOMENTS[0], se(x).std(ddof=1) - MOMENTS[1]]
    x = least_squares(res, [0.4, 0.4], bounds=([0.05, 0.05], [5.0, 5.0]), xtol=1e-14, ftol=1e-14).x
    a, b = (round(float(v), 3) for v in x)
    return a, b, se((a, b))


def cohort():
    """Refractions (SE, D) of the 36 modelled subjects and their effective myopia at the 4 m chart."""
    a, b, se = cohort_shape()
    m_eff = np.where(se < 0, np.clip(-se - CHART_RELIEF, 0, None), 0.0)
    return dict(beta=[a, b], se=se, m_eff=m_eff, se_mean=float(se.mean()), se_sd=float(se.std(ddof=1)))


def image(arm, M, q):
    if arm == "naked":
        return retinal_image(Eye(M, PUPILS["naked"]))
    if arm == "single":
        return retinal_image(Eye(M, PUPILS["single"]), np.array([[0.0, 0.0]]), HOLE)
    return retinal_image(Eye(M, PUPILS["multi"]), TRAY, HOLE, KOFF[q])


def job(a):
    arm, M, q = a
    return a, [float(x) for x in observer().curve(image(arm, M, q), LUMINANCE)]


def compute(KM):
    """Sharp-reader curves of every stored Kim cell (both threshold rules read the same curve)."""
    todo = [(arm, M, 0) for arm in ("naked", "single") for M in KM] + [("multi", M, q) for M in KM for q in range(20)]
    return resumable_map("kim_split", job, todo)


def per_myopia(KM, R, curves, sizes):
    """Each arm at each myopia: first crossing (stored), reading down (recomputed), and the cap of one hole."""
    fl = stripe_floor(HOLE); rows = []
    for M in KM:
        r = dict(M=M, shift_arcmin=float(M * PITCH * 1e-3 / ARCMIN))
        for arm in ("naked", "single"):
            c = curves[repr((arm, M, 0))]
            r[arm] = dict(first=R[("kim", arm, M, 0)][0], down=float(read_down(sizes, c)))
        cs = [curves[repr(("multi", M, q))] for q in range(20)]
        first = np.array([R[("kim", "multi", M, q)][0] for q in range(20)])
        down = np.array([read_down(sizes, c) for c in cs])
        again = np.array([first_crossing(sizes, c) for c in cs])
        r["multi"] = dict(first=float(first.mean()), first_p10=float(np.percentile(first, 10)), down=float(down.mean()), down_p10=float(np.percentile(down, 10)),
                          first_capped=float(np.maximum(first, fl).mean()))
        diffs = [np.max(np.abs(again - first))] + [abs(r[a]["first"] - first_crossing(sizes, curves[repr((a, M, 0))])) for a in ("naked", "single")]
        r["reproduction_max_diff"] = float(max(diffs))  # recomputed curves against the stored thresholds
        r["single"]["first_capped"] = max(r["single"]["first"], fl)
        r["letter_arcmin"] = float(5 * 10 ** r["single"]["first"])  # letter height at the one-hole threshold
        r["penalty_first"] = r["multi"]["first"] - r["single"]["first"]
        r["penalty_down"] = r["multi"]["down"] - r["single"]["down"]
        rows.append(r)
    return rows


def cohort_mean(KM, rows, m_eff, get):
    return float(np.mean(np.interp(m_eff, KM, [get(r) for r in rows])))


def run():
    grid = load_json("acuity_grid.json"); R = load_keyed("acuity_grid.json"); KM = grid["KM"]
    obs = observer(); sizes = obs.settings.sizes
    curves = compute(KM)
    return dict(meta=meta("kim_split", "optics", "observer"),
                inputs=dict(measured=MEASURED, pupils_mm=PUPILS, luminance=LUMINANCE, hole=HOLE, pitch=PITCH, chart_relief=CHART_RELIEF,
                            cohort=dict(myopes=N_MYOPES, myope_range=list(MYOPE_RANGE), hyperopes=HYPEROPES.tolist(), moments=list(MOMENTS)),
                            kappa=obs.kappa, reads=["acuity_grid.json", "floor_scale.json"]),
                summary=summarize(KM, R, curves, sizes), curves=curves)


def summarize(KM, R, curves, sizes):
    rows = per_myopia(KM, R, curves, sizes)
    co = cohort(); m_eff = co["m_eff"]
    arms = {}
    for rule in ("first", "down"):
        arms[rule] = {arm: cohort_mean(KM, rows, m_eff, lambda r, a=arm: r[a][rule]) for arm in ("naked", "single", "multi")}
        arms[rule]["multi_p10"] = cohort_mean(KM, rows, m_eff, lambda r: r["multi"][f"{rule}_p10"])
        arms[rule]["miss_multi"] = arms[rule]["multi"] - MEASURED["multi"]
        arms[rule]["penalty"] = arms[rule]["multi"] - arms[rule]["single"]
    arms["first_capped"] = {arm: cohort_mean(KM, rows, m_eff, lambda r, a=arm: r[a]["first_capped"]) for arm in ("single", "multi")}
    bands = []
    for lo, hi in BANDS:
        sel = (m_eff >= lo) & (m_eff < hi) if hi < BANDS[-1][1] else (m_eff >= lo)
        pen = np.interp(m_eff, KM, [r["penalty_first"] for r in rows])
        pen_dn = np.interp(m_eff, KM, [r["penalty_down"] for r in rows])
        bands.append(dict(lo=lo, hi=hi, subjects=int(sel.sum()), penalty_first=float(pen[sel].mean()), penalty_down=float(pen_dn[sel].mean()),
                          share_of_penalty_first=float(pen[sel].sum() / pen.sum()), share_of_penalty_down=float(pen_dn[sel].sum() / pen_dn.sum())))
    law = load_json("floor_scale.json")["two_term_law"]["fit"]
    law_single = np.log10([law_mar(HOLE, M, law["a"], law["b"]) for M in m_eff])
    worst = max(rows, key=lambda r: r["penalty_first"])
    repro = max(r["reproduction_max_diff"] for r in rows)
    return dict(cohort=dict(beta=co["beta"], se_mean=co["se_mean"], se_sd=co["se_sd"], m_eff=co["m_eff"].tolist()),
                by_myopia=rows, arms=arms, bands=bands, worst_myopia=dict(M=worst["M"], penalty=worst["penalty_first"], shift_arcmin=worst["shift_arcmin"]),
                law_single=dict(mean=float(law_single.mean()), measured=MEASURED["single"], a=law["a"], b=law["b"]),
                reproduction_max_diff=float(repro))


def resummarize():
    """Rebuild the summary from the stored curves, without the slow part."""
    out = load_json("kim_split.json")
    out["meta"] = meta("kim_split", "optics", "observer")
    out["summary"] = summarize(load_json("acuity_grid.json")["KM"], load_keyed("acuity_grid.json"), out["curves"], observer().settings.sizes)
    return out


def main(summary_only=False):
    out = resummarize() if summary_only else run(); finish("kim_split", out)
    s = out["summary"]
    print("cohort beta", s["cohort"]["beta"], "SE %.3f +- %.3f" % (s["cohort"]["se_mean"], s["cohort"]["se_sd"]), "reproduction max diff", s["reproduction_max_diff"])
    for r in s["by_myopia"]:
        print("M %.2f shift %5.1f' letter %4.1f'  single %+.3f/%+.3f  multi %+.3f/%+.3f  penalty %+.3f/%+.3f" % (
            r["M"], r["shift_arcmin"], r["letter_arcmin"], r["single"]["first"], r["single"]["down"], r["multi"]["first"], r["multi"]["down"], r["penalty_first"], r["penalty_down"]))
    for k, v in s["arms"].items():
        print(k, {a: round(x, 3) for a, x in v.items()})
    for b in s["bands"]:
        print(b)
    print("law, one hole: %.3f (measured %.2f)" % (s["law_single"]["mean"], s["law_single"]["measured"]))


if __name__ == "__main__":
    main(summary_only="--summary" in sys.argv)
