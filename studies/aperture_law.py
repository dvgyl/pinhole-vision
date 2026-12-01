"""One aperture law across small apertures, tested on outside data.

The two-term law of floor_scale, with the in-focus value MAR0 of each curve as its floor:

    MAR^2 = max(MAR0^2, (a lambda/d)^2) + (b M d)^2

a and b come from the clinical grid (floor_scale.json). The outside data sets are in data/ (U.yaml describes them):
a corneal inlay with a 1.6 mm hole (114 eyes before and after), an intraocular lens with a 1.36 mm hole (340 eyes),
and artificial pupils of 2.0 and 5.0 mm behind adaptive optics (13 eyes). The clinical grid and the one-hole arm of
the pinhole-glasses trial (kim_split.json) are the in-house sets.

Tests (criteria fixed before the runs):
T34  inlay: blur slope after over before, +0.5 to +2.5 D, against 1.6 mm over the pupil from the FDA text.
T35  inlay: the law with fixed a and b, rms at most 0.10 logMAR from +0.5 to +2.5 D.
T36  lens: range of defocus with 0.2 logMAR or better, within 0.5 D of the law.
T37  b of each set with d <= 2 mm within 25% of one common refit of b.
The study also compares the inlay eyes before surgery with the clinical grid at 4 mm (a cohort and task shift), and
gives the range of the headline numbers over the measured values of b.
"""
import csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, least_squares
from pinhole_vision import ARCMIN
from ._shared import HD, HOLLADAY, HP, load_json, save_json
from .floor_scale import LAM_UM, code_version, law_best, law_mar, meta

DATA = Path(__file__).resolve().parents[1] / "data"
FILES = ("U.yaml", "U_inlay.csv", "U_lens.csv", "U_aopupil.csv", "U_tabernero.csv")

FIT_RANGE = (0.5, 2.5)  # D, plus lenses: the range of T34, T35 and the inlay's b (fewer than 3% of eyes below the chart)
T34_TOL, T35_RMS, T36_TOL, T37_BAND = 0.15, 0.10, 0.5, 0.25
CHART_OFFSET = 0.25  # D: a 4 m chart seen through a refraction for infinity
MAX_D = 2.0  # mm, sets with apertures up to this size enter T37
HEADLINE_M = 2.0  # D, myopia of the headline best hole and best acuity

# Le Grand full theoretical eye, cornea only (mm, refractive indices), for the entrance-pupil image of an aperture
CORNEA = dict(r1=7.8, r2=6.5, t=0.55, n_c=1.3771, n_aq=1.3374)


def entrance_scale(depth_mm, c=CORNEA):
    """Diameter of the entrance-pupil image of an aperture at depth_mm behind the corneal vertex, over its own diameter,
    and the position of that image (mm behind the vertex). Paraxial transfer matrices on (height, n x angle)."""
    refract = lambda P: np.array([[1.0, 0.0], [-P, 1.0]])
    move = lambda d, n: np.array([[1.0, d / n], [0.0, 1.0]])
    m = refract((c["n_c"] - 1.0) / c["r1"])
    if depth_mm <= c["t"]:
        m = move(depth_mm, c["n_c"]) @ m
    else:
        m = move(depth_mm - c["t"], c["n_aq"]) @ refract((c["n_aq"] - c["n_c"]) / c["r2"]) @ move(c["t"], c["n_c"]) @ m
    return float(1.0 / m[0, 0]), float(m[0, 1] / m[0, 0])


def law_logmar(M, d, b, mar0, a, lam_um=LAM_UM):
    """The law with a floor, in logMAR. M (D) and d (mm) may be arrays; mar0 is the in-focus MAR in arcmin."""
    diff = a * lam_um * 1e-3 / d / ARCMIN
    blur = b * np.asarray(M, float) * d * 1e-3 / ARCMIN
    return np.log10(np.sqrt(np.maximum(mar0**2, diff**2) + blur**2))


def read_csv(name):
    with open(DATA / name) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0]}


def value(tab, a_key, b_key, hidden_key=None):
    """Mean of the two digitizations; A alone where B is missing or flagged hidden."""
    a, b = tab[a_key], tab[b_key].copy()
    if hidden_key:
        b[tab[hidden_key] > 0] = np.nan
    return np.where(np.isnan(b), a, (a + b) / 2)


def blur_slope(L, y, y0, lo, hi):
    """Slope (arcmin per D) of the blur part sqrt(MAR^2 - MAR0^2) against defocus, by a straight-line fit on [lo, hi]."""
    sel = (L >= lo - 1e-9) & (L <= hi + 1e-9)
    blur = np.sqrt(np.clip(10 ** (2 * y[sel]) - 10 ** (2 * y0), 0, None))
    return float(np.polyfit(L[sel], blur, 1)[0])


def fit_b(M_or_x, y, d, mar0, a, lam_um=LAM_UM, centre=False, c_bounds=(-1.0, 1.0)):
    """Least-squares b (and the centre c if centre=True, M = |x - c|) of the law in logMAR. Returns b, c, rms."""
    x = np.asarray(M_or_x, float)
    d = np.broadcast_to(np.asarray(d, float), x.shape)
    mar0 = np.broadcast_to(np.asarray(mar0, float), x.shape)
    res = lambda p: law_logmar(np.abs(x - (p[1] if centre else 0.0)), d, np.exp(p[0]), mar0, a, lam_um) - y
    p0, lo, hi = ([np.log(0.15), 0.0], [-10, c_bounds[0]], [3, c_bounds[1]]) if centre else ([np.log(0.15)], [-10], [3])
    r = least_squares(res, p0, bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return float(np.exp(r.x[0])), (float(r.x[1]) if centre else 0.0), float(np.sqrt(np.mean(res(r.x) ** 2)))


def crossings(L, y, level):
    """Lens powers on each side of the best point where the curve crosses level (linear interpolation)."""
    i0 = int(np.nanargmin(y))
    out = []
    for idx in (np.arange(i0, -1, -1), np.arange(i0, len(L))):
        for j, k in zip(idx[:-1], idx[1:]):
            if y[j] <= level < y[k]:
                out.append(float(L[j] + (level - y[j]) * (L[k] - L[j]) / (y[k] - y[j])))
                break
        else:
            out.append(float("nan"))
    return out  # [side of larger lens power, side of smaller lens power]


def law_range(level, d, b, mar0, a, lam_um=LAM_UM):
    """Full range of defocus (D) over which the law stays at or below level (logMAR)."""
    floor2 = max(mar0**2, (a * lam_um * 1e-3 / d / ARCMIN) ** 2)
    return float(2 * np.sqrt(max(10 ** (2 * level) - floor2, 0.0)) * ARCMIN / (b * d * 1e-3))


def sets(info, a):
    """Each data set as dict(x, y, d, mar0, lam_um, centre, n): x is M, or the lens power when centre is fitted."""
    out = {}
    j = [k for k, p in enumerate(HP) if p <= MAX_D]
    cells = [(D, HP[k], HOLLADAY[D][k], HOLLADAY[0.0][k]) for D in HD if D > 0 for k in j]
    D, p, y, y0 = (np.array(v, float) for v in zip(*cells))
    out["clinical_grid"] = dict(x=D, y=y, d=p, mar0=10**y0, lam_um=LAM_UM, centre=False, source="Holladay 1991, apertures up to 2 mm")
    inl = read_csv("U_inlay.csv")
    L, post = inl["lens_D"], value(inl, "post_A", "post_B", "post_B_hidden")
    z = np.mean(info["sets"]["inlay"]["pocket_depth_mm"])
    sel = (L >= FIT_RANGE[0] - 1e-9) & (L <= FIT_RANGE[1] + 1e-9)
    y0 = float(post[np.isclose(L, 0.0)][0])
    out["inlay"] = dict(x=L[sel], y=post[sel], d=info["sets"]["inlay"]["aperture_mm"] * entrance_scale(z)[0], mar0=10**y0,
                        lam_um=LAM_UM, centre=False, source="FDA P120023, 12 months, plus lenses +0.5 to +2.5 D")
    lens = read_csv("U_lens.csv")
    ly = value(lens, "lens_eyes_A", "lens_eyes_B")
    zl = np.mean(info["sets"]["lens"]["aperture_depth_mm"])
    out["lens"] = dict(x=lens["lens_D"], y=ly, d=info["sets"]["lens"]["aperture_mm"] * entrance_scale(zl)[0], mar0=10 ** float(np.nanmin(ly)),
                       lam_um=LAM_UM, centre=True, source="FDA P210005, 3 months, -5 to +2 D")
    ao = read_csv("U_aopupil.csv")
    a2 = value(ao, "d2_A", "d2_B")
    lam_ao = info["sets"]["aopupil"]["wavelength_um"]
    out["ao_pupil_2mm"] = dict(x=ao["defocus_D"], y=a2, d=2.0, mar0=10 ** float(np.nanmin(a2)), lam_um=lam_ao, centre=True,
                               source="Hickenbotham 2012, adaptive optics, -1.5 to +1.5 D")
    a5 = value(ao, "d5_A", "d5_B")
    out["ao_pupil_5mm"] = dict(x=ao["defocus_D"], y=a5, d=5.0, mar0=10 ** float(np.nanmin(a5)), lam_um=lam_ao, centre=True,
                               source="Hickenbotham 2012, adaptive optics, -1.5 to +1.5 D", excluded="aperture above 2 mm; shown to compare b with the 2 mm pupil of the same eyes")
    tb = read_csv("U_tabernero.csv")
    t15 = value(tb, "d1p5_A", "d1p5_B")
    out["artificial_1p5mm"] = dict(x=tb["vergence_D"], y=t15, d=1.5, mar0=10 ** float(np.nanmin(t15)), lam_um=LAM_UM, centre=True,
                                   source="Tabernero 2011, 3 subjects", excluded=info["sets"]["tabernero"]["excluded_from_b"])
    for s in out.values():
        s["n"] = int(len(s["x"]))
    return out


def kim_residual(a):
    """Residual of the one-hole arm of the pinhole-glasses trial as a function of b: the law averaged over the modelled
    cohort (kim_split.json) less the measured mean."""
    k = load_json("kim_split.json")
    m_eff, hole, meas = np.array(k["summary"]["cohort"]["m_eff"]), k["inputs"]["hole"], k["inputs"]["measured"]["single"]
    f = lambda b: float(np.mean(np.log10([law_mar(hole, M, a, b) for M in m_eff]))) - meas
    return f, dict(hole_mm=hole, measured=meas, subjects=int(len(m_eff)), reads="kim_split.json")


def common_b(S, a, names, kim):
    """One b for all sets, each set weighted equally; the centres of two-sided sets are fitted with it.
    kim(b) is the residual of the one-number set (cohort mean of the law less the measured mean)."""
    cen = [n for n in names if S[n]["centre"]]

    def res(p):
        b = np.exp(p[0]); c = dict(zip(cen, p[1:]))
        r = [(law_logmar(np.abs(S[n]["x"] - c.get(n, 0.0)), S[n]["d"], b, S[n]["mar0"], a, S[n]["lam_um"]) - S[n]["y"]) / np.sqrt(S[n]["n"])
             for n in names]
        return np.concatenate(r + [[kim(b)]])

    p0 = [np.log(0.15)] + [0.0] * len(cen)
    r = least_squares(res, p0, bounds=([-10] + [-1.0] * len(cen), [3] + [1.0] * len(cen)), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return float(np.exp(r.x[0])), {n: float(v) for n, v in zip(cen, r.x[1:])}


def headline(a, b):
    d, lm = law_best(HEADLINE_M, a, b)
    return dict(best_hole_mm=d, best_logmar=lm, myopia_limit_2020=float(ARCMIN**2 / (2 * a * b * LAM_UM * 1e-6)))


def run():
    info = json.loads((DATA / "U.yaml").read_text())
    law = load_json("floor_scale.json")["two_term_law"]["fit"]
    a, b0 = law["a"], law["b"]
    inl = read_csv("U_inlay.csv")
    L = inl["lens_D"]
    pre, post = value(inl, "pre_A", "pre_B", "pre_B_hidden"), value(inl, "post_A", "post_B", "post_B_hidden")
    at = lambda y, x: float(np.interp(x, L[::-1], y[::-1]))
    d_inlay = info["sets"]["inlay"]["aperture_mm"]
    pupil = info["sets"]["inlay"]["pupil_fda"]

    # T34: blur slope ratio. The pupil must come from the FDA text; the files give none.
    s_pre, s_post = blur_slope(L, pre, at(pre, 0.0), *FIT_RANGE), blur_slope(L, post, at(post, 0.0), *FIT_RANGE)
    ratio = s_post / s_pre
    lo_p, hi_p = pupil["strata_mm"]
    t34 = dict(status="no data" if pupil["measured_mean_mm"] is None else
               ("pass" if abs(ratio / (d_inlay / pupil["measured_mean_mm"]) - 1) <= T34_TOL else "fail"),
               reason="The FDA files give no measured pupil for the 114 eyes, only the planned pupil strata of the defocus "
                      "subgroup (<=2.5, 2.5 to 4.0, >=4.0 mm), so 1.6 mm over the pupil cannot be formed from the FDA text.",
               range_D=list(FIT_RANGE), slope_pre=s_pre, slope_post=s_post, ratio=ratio, tolerance=T34_TOL,
               pupil_fda_mm=pupil["measured_mean_mm"], implied_pupil_mm=d_inlay / ratio,
               ratio_if_pupil={f"{p:g}": d_inlay / p for p in (lo_p, 3.0, 3.5, hi_p)})

    # T35: fixed constants against the inlay curve (the plan: M = lens power; variant: M = lens - 0.25 D)
    y0 = at(post, 0.0)
    plus = L > 0
    t35 = {}
    for key, M in (("plan", L), ("chart_offset", np.clip(L - CHART_OFFSET, 0, None))):
        pred = law_logmar(M, d_inlay, b0, 10**y0, a)
        r = pred - post
        inr = plus & (L <= FIT_RANGE[1] + 1e-9) & (L >= FIT_RANGE[0] - 1e-9)
        far = plus & (L >= 3.0 - 1e-9)
        t35[key] = dict(rms_0p5_to_2p5=float(np.sqrt(np.mean(r[inr] ** 2))), rms_3_to_5=float(np.sqrt(np.mean(r[far] ** 2))),
                        rows=[dict(lens=float(l), measured=float(m), law=float(p)) for l, m, p in zip(L[plus][::-1], post[plus][::-1], pred[plus][::-1])])
    t35.update(status="pass" if t35["plan"]["rms_0p5_to_2p5"] <= T35_RMS else "fail", limit=T35_RMS, in_focus=y0, a=a, b=b0, d_mm=d_inlay,
               pupil_split_gate="dropped: the FDA files have no defocus curve split by pupil size")

    # T36: range of the lens at 0.2 logMAR
    lens = read_csv("U_lens.csv")
    ly = value(lens, "lens_eyes_A", "lens_eyes_B")
    cross = crossings(lens["lens_D"], ly, 0.2)
    measured = cross[0] - cross[1]
    yl0 = float(np.nanmin(ly))
    d_lens = info["sets"]["lens"]["aperture_mm"]
    zs = info["sets"]["lens"]["aperture_depth_mm"]
    scale = {f"{z:g}": entrance_scale(z)[0] for z in (zs[0], np.mean(zs), zs[1])}
    variants = {}
    for key, d in (("plan_1.36", d_lens), ("entrance_pupil", d_lens * scale[f"{np.mean(zs):g}"])):
        lr = law_range(0.2, d, b0, 10**yl0, a)
        variants[key] = dict(d_mm=d, law_D=lr, difference_D=lr - measured, status="pass" if abs(lr - measured) <= T36_TOL else "fail")
    t36 = dict(status=variants["plan_1.36"]["status"], measured_D=measured, crossings_D=cross, in_focus=yl0, tolerance_D=T36_TOL,
               entrance_scale_by_depth=scale, **variants)

    # T37: b of each set with d <= 2 mm against one common refit
    S = sets(info, a)
    fits = {}
    for n, s in S.items():
        b, c, rms = fit_b(s["x"], s["y"], s["d"], s["mar0"], a, s["lam_um"], centre=s["centre"])
        M = np.abs(s["x"] - c)
        rms_fixed = float(np.sqrt(np.mean((law_logmar(M, s["d"], b0, s["mar0"], a, s["lam_um"]) - s["y"]) ** 2)))
        fits[n] = dict(b=b, centre_D=c, rms_own_b=rms, rms_fixed_b=rms_fixed, d_mm=float(np.max(s["d"])), points=s["n"],
                       lam_um=s["lam_um"], source=s["source"], included=("excluded" not in s), **({"excluded": s["excluded"]} if "excluded" in s else {}))
    kim, kinfo = kim_residual(a)
    kb = brentq(kim, 1e-3, 2.0, xtol=1e-14)
    fits["pinhole_glasses"] = dict(b=kb, d_mm=kinfo["hole_mm"], points=1, source="Kim 2017 one-hole arm, cohort mean", included=True, **kinfo)
    lens_b136, _, _ = fit_b(S["lens"]["x"], S["lens"]["y"], d_lens, S["lens"]["mar0"], a, centre=True)
    fits["lens"]["b_with_d_1.36"] = lens_b136
    inl_all = (L >= FIT_RANGE[0] - 1e-9)
    fits["inlay"]["b_plus_0p5_to_5"] = fit_b(L[inl_all], post[inl_all], S["inlay"]["d"], 10**y0, a)[0]
    fits["inlay"]["b_chart_offset"] = fit_b(S["inlay"]["x"] - CHART_OFFSET, S["inlay"]["y"], S["inlay"]["d"], 10**y0, a)[0]
    curve_sets = [n for n in S if "excluded" not in S[n]]
    common, cc = common_b(S, a, curve_sets, kim)
    included = [n for n, f in fits.items() if f["included"]]
    within = {n: bool(abs(fits[n]["b"] / common - 1) <= T37_BAND) for n in included}
    bs = np.array([fits[n]["b"] for n in included])
    span = lambda bv: {k: [min(headline(a, b)[k] for b in bv), max(headline(a, b)[k] for b in bv)] for k in headline(a, b0)}
    natural = [n for n in included if n != "ao_pupil_2mm"]
    bn = np.array([fits[n]["b"] for n in natural])
    t37 = dict(status="pass" if all(within.values()) else "fail", band=T37_BAND, common_b=common, common_centres_D=cc,
               b=({n: fits[n]["b"] for n in included}), within=within, b_range=[float(bs.min()), float(bs.max())],
               b_ratio=float(bs.max() / bs.min()), headline_range=span(bs),
               natural_eyes=dict(sets=natural, b_range=[float(bn.min()), float(bn.max())],
                                 headline_range=span(bn),
                                 note="post hoc: the sets without adaptive optics; the 2 mm set has corrected aberrations and an infrared stimulus"))

    # geometry on clean pupils: the same eyes behind 2.0 and 5.0 mm (adaptive optics), blur slope against |defocus|
    ao = read_csv("U_aopupil.csv")
    a2, a5, D = value(ao, "d2_A", "d2_B"), value(ao, "d5_A", "d5_B"), ao["defocus_D"]
    sl = lambda y: blur_slope(np.abs(D), y, float(y[D == 0][0]), 0.0, 1.5)
    expected = 2.0 / 5.0
    geometry = dict(ratio=sl(a2) / sl(a5), expected=expected, tolerance=T34_TOL,
                    status="pass" if abs(sl(a2) / sl(a5) / expected - 1) <= T34_TOL else "fail", slope_2mm=sl(a2), slope_5mm=sl(a5),
                    note="supplementary, not a planned test: the clean-pupil analogue of T34")

    # cohort and task shift: inlay eyes before surgery against the clinical grid at 4 mm
    j4 = HP.index(4.0)
    shift = {}
    for D_ in (2.0, 3.0, 4.0):
        h = HOLLADAY[D_][j4]
        law_post = float(law_logmar(D_, d_inlay, b0, 10**y0, a))
        shift[f"{D_:g}"] = dict(clinical_4mm=h, before=at(pre, D_), shift=at(pre, D_) - h, before_chart_offset=at(pre, D_ + CHART_OFFSET),
                                shift_chart_offset=at(pre, D_ + CHART_OFFSET) - h, below_chart_pct_before=at(inl["pre_below_chart_pct"], D_),
                                after=at(post, D_), law_after=law_post, excess_after=at(post, D_) - law_post,
                                excess_less_shift=at(post, D_) - law_post - (at(pre, D_) - h))
    cohort = dict(by_defocus=shift, note="before = the inlay eyes before surgery (natural pupil, not measured); clinical_4mm = Holladay "
                  "1991 with a 4 mm artificial pupil. excess_after = inlay curve less the law with the grid's constants.")

    heads = dict(grid=headline(a, b0), by_set={n: headline(a, fits[n]["b"]) for n in included}, myopia_D=HEADLINE_M)
    return dict(meta=dict(**meta("aperture_law"), data=code_version(*(f"data/{f}" for f in FILES))),
                inputs=dict(a=a, b=b0, lam_um=LAM_UM, reads=["floor_scale.json", "kim_split.json"], data=list(FILES), cornea=CORNEA,
                            fit_range_D=list(FIT_RANGE), chart_offset_D=CHART_OFFSET, max_aperture_mm=MAX_D),
                tests=dict(T34_slope_ratio=t34, T35_fixed_constants=t35, T36_lens_range=t36, T37_one_constant=t37),
                sets=fits, geometry_ao_pupils=geometry, cohort_shift=cohort, headline=heads)


def main():
    out = run()
    save_json("aperture_law.json", out)
    t = out["tests"]
    print(f"T34 slope ratio {t['T34_slope_ratio']['ratio']:.3f} (implied pupil {t['T34_slope_ratio']['implied_pupil_mm']:.2f} mm): {t['T34_slope_ratio']['status']}")
    p = t["T35_fixed_constants"]
    print(f"T35 rms +0.5..+2.5 D {p['plan']['rms_0p5_to_2p5']:.3f} (limit {p['limit']}), +3..+5 D {p['plan']['rms_3_to_5']:.3f}: {p['status']}")
    q = t["T36_lens_range"]
    print(f"T36 lens range measured {q['measured_D']:.2f} D, law {q['plan_1.36']['law_D']:.2f} D (d 1.36), "
          f"{q['entrance_pupil']['law_D']:.2f} D (d {q['entrance_pupil']['d_mm']:.2f}): {q['status']} / {q['entrance_pupil']['status']}")
    r = t["T37_one_constant"]
    print(f"T37 common b {r['common_b']:.3f}; " + ", ".join(f"{n} {b:.3f}" for n, b in r["b"].items()) + f": {r['status']}")
    for k, v in r["headline_range"].items():
        print(f"    {k}: {v[0]:.3f} to {v[1]:.3f}")
    g = out["geometry_ao_pupils"]
    print(f"AO pupils slope ratio {g['ratio']:.3f} (expected {g['expected']}): {g['status']}")
    for D_, s in out["cohort_shift"]["by_defocus"].items():
        print(f"  {D_} D: before {s['before']:+.3f} grid 4 mm {s['clinical_4mm']:+.2f} shift {s['shift']:+.3f}; inlay excess {s['excess_after']:+.3f}")


if __name__ == "__main__":
    main()
