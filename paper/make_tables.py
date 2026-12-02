"""Write numbers_extra.tex and table_summary.tex from the verified result files.

Run: python paper/make_tables.py
The script reads results/edof_bounds.json, results/aperture_law.json, and results/continuum/*.json.
It uses the standard library only. numbers.tex (written by make_figures.py) stays unchanged.

Certified bounds use directed rounding. A lower bound is rounded down and an upper bound is rounded up.
Thus each printed value stays a true bound.
"""
import json
import math
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CONTINUUM = RESULTS / "continuum"


def lsq_slope(xs, ys):
    """Least-squares slope of log(y) against log(x)."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def median(values):
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def directed(value, places, rounding):
    """Decimal string of a float or a decimal string, rounded in one fixed direction."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=rounding))


def down(value, places):
    return directed(value, places, ROUND_FLOOR)


def up(value, places):
    return directed(value, places, ROUND_CEILING)


def continuum_macros(lam_mm, radius_mm):
    """Macros for the continuum theorems and certificates, from results/continuum/*.json."""
    read = lambda name: json.loads((CONTINUUM / f"{name}.json").read_text())
    slit, slit_spans = read("r1_decimal_slit"), {r["span"]: r for r in read("r1_one_dimensional")}
    disc, extras = read("r1_disc"), read("r1_extras")
    cert, cutoff = disc["certificate"], extras["high_cutoff"]
    bands = {(r["D"], r["F"]): r for r in read("r2_separations_replay")}
    regions = {r["D_max"]: r for r in read("r2_rectangles")}
    summary = read("r2_results")
    static, mixture = read("r2_static"), read("r2_refined_mixture")
    rings = read("r1_mono_validation")
    fft, radial, poly = read("r2_fft_final_113"), read("r2_continuum_tasks"), read("r1_poly_validation")

    # One dimension, 12 D span: decimal replay of the continuum optima.
    assert Decimal(slit["phase_upper"]) < Decimal(slit["passive_lower"])
    slit_ratio = Decimal(str(slit_spans[12]["slit"])) / Decimal(slit["phase_upper"])
    assert slit_ratio > 1

    # Endpoint theorem witness on the 4 to 16 cycles per degree band.
    x_edge = lam_mm * 16.0 * 180.0 / math.pi / (2.0 * radius_mm)
    limit = 1.0 / (2.0 * 16.0 * 180.0 / math.pi * radius_mm * 1e-3 * (1.0 - x_edge))
    assert abs(limit - disc["positive_limit"]) < 1e-9, "the endpoint limit does not match the closed form"
    assert Decimal(cert["hybrid_lower"]) > Decimal(cert["phase_upper"])
    assert extras["rim"]["sufficient_D"] < float(cert["delta"]) < disc["positive_limit"]

    # Bands that end near the diffraction cutoff.
    wide_f = max(f for _, f in bands)
    assert bands[(0.5, wide_f)]["ratio"] > 1.0 and bands[(1.0, wide_f)]["ratio"] > 1.0
    two = regions[2.0]
    cpd_to_shift = lam_mm * 180.0 / math.pi / radius_mm  # pupil shift over pupil radius, for each cycle per degree
    eps = 2.0 - two["F_max"] * cpd_to_shift
    open_overlap = 4.0 / (3.0 * math.pi) * eps**1.5 + 1e-9  # upper bound on every lossless score at F_max
    practical = [r["upper"] for r in summary["practical_ratio_bounds"]]
    assert all(r["lower"] < 1.0 < r["upper"] for r in summary["practical_ratio_bounds"])

    # Hierarchy on 4 to 16 cycles per degree at a 4 D span.
    assert summary["band_cpd"] == [4, 16] and summary["span_D"] == 4
    mix_lo = summary["physical_lossless_mixture_lower"]
    static_lo, static_hi = summary["static_absorbing_200_rings"]
    ring_count = 144
    shor_lo, shor_ring_hi = summary[f"shor_fixed_{ring_count}_rings"]
    shor_hi = summary["shor_unrestricted"][1]
    assert mix_lo == read("r2_replay_refined_mixture")["lower"]
    assert static_lo == read("r2_replay_static")["lower"] and static_hi == read("r2_static_point")["upper"]
    assert shor_lo == read("r2_replay_refined_shor")["lower"] == summary["shor_unrestricted"][0]
    ring_phase = rings[str(ring_count)]["phase"]["heldout"]
    assert ring_phase < static_lo < static_hi < mix_lo < shor_lo < shor_ring_hi < shor_hi

    # Direct five-wavelength task optimization.
    wiener_ph, wiener_ab = fft["results"]["selected_wiener_phase"], fft["results"]["selected_wiener_hybrid"]
    acuity_ph, acuity_ab = fft["results"]["selected_acuity_phase"], fft["results"]["selected_acuity_hybrid"]
    native, direct = summary["native_256_best_tested"], radial["results"]
    pairs = [
        (wiener_ab["wiener"], wiener_ph["wiener"]),
        (acuity_ab["barten"], acuity_ph["barten"]),
        (native["wiener"]["hybrid"]["value"], native["wiener"]["phase"]["value"]),
        (native["acuity"]["hybrid"]["value"], native["acuity"]["phase"]["value"]),
        (direct["selected_wiener_hybrid"]["mse"], direct["selected_wiener_phase"]["mse"]),
        (direct["selected_acuity_hybrid"]["barten"], direct["selected_acuity_phase"]["barten"]),
    ]
    assert all(absorbing < lossless for absorbing, lossless in pairs), "a task comparison does not favor absorption"
    signed = poly["designs"]["poly_80_polished_hybrid"]["worst"] / poly["designs"]["poly_80_polished_phase"]["worst"]

    return {
        "CtmSlitPhaseLo": down(slit["phase_lower"], 5),
        "CtmSlitPhaseHi": up(slit["phase_upper"], 5),
        "CtmSlitPassiveLo": down(slit["passive_lower"], 5),
        "CtmSlitPassiveHi": up(slit["passive_upper"], 5),
        "CtmSlitRatio": down(slit["ratio_lower"], 2),
        "CtmSlitSingleRatio": down(slit_ratio, 2),
        "CtmEndSpan": cert["delta"],
        "CtmEndLimit": down(disc["positive_limit"], 3),
        "CtmEndPhaseHi": up(cert["phase_upper"], 5),
        "CtmEndMaskLo": down(cert["hybrid_lower"], 5),
        "CtmEndGainPct": down((Decimal(cert["ratio_lower"]) - 1) * 100, 1),
        "CtmEndRimRadius": cert["radius"],
        "CtmEndRimPct": f"{(1 - Decimal(cert['radius'])) * 100:.0f}",
        "CtmEndRimAmp": cert["amplitude"],
        "CtmEndT": f"{float(cert['T']):.4f}",
        "CtmRimSufficient": up(extras["rim"]["sufficient_D"], 3),
        "CtmWideBand": f"{wide_f:g}",
        "CtmWideHalfD": down(bands[(0.5, wide_f)]["ratio"], 2),
        "CtmWideOneD": down(bands[(1.0, wide_f)]["ratio"], 2),
        "CtmWideTwoDBand": f"{two['F_max']:g}",
        "CtmWideTwoD": down(two["passive_lower"] / open_overlap, 2),
        "CtmWideFourDShift": f"{cutoff['qmax_over_R']:g}",
        "CtmWideFourD": down(cutoff["guaranteed_ratio"], 1),
        "CtmPracticalHiMin": up(min(practical), 2),
        "CtmPracticalHiMax": up(max(practical), 2),
        "CtmMixMasks": f"{2 * len(mixture['phases'])}",
        "CtmMixLo": down(mix_lo, 5),
        "CtmMixGainPct": down((mix_lo / static_hi - 1.0) * 100.0, 1),
        "CtmStaticRings": f"{static['n']}",
        "CtmStaticT": f"{static['T']:.3f}",
        "CtmStaticLo": down(static_lo, 5),
        "CtmStaticHi": up(static_hi, 5),
        "CtmRingPhaseRings": f"{ring_count}",
        "CtmRingPhaseHi": up(ring_phase, 5),
        "CtmShorLo": down(shor_lo, 5),
        "CtmShorRingHi": up(shor_ring_hi, 5),
        "CtmShorHi": up(shor_hi, 5),
        "CtmShorWidthPct": up((shor_ring_hi - shor_lo) / shor_lo * 100.0, 2),
        "TaskGridN": f"{fft['n']}",
        "TaskGridPad": f"{fft['pad']}",
        "TaskDepths": f"{len(fft['depths'])}",
        "TaskWienerPh": f"{wiener_ph['wiener']:.5f}",
        "TaskWienerAb": f"{wiener_ab['wiener']:.5f}",
        "TaskWienerT": f"{wiener_ab['T']:.3f}",
        "TaskWienerGainPct": f"{(1.0 - wiener_ab['wiener'] / wiener_ph['wiener']) * 100.0:.1f}",
        "TaskAcuityPh": f"{acuity_ph['barten']:+.3f}",
        "TaskAcuityAb": f"{acuity_ab['barten']:+.3f}",
        "TaskAcuityT": f"{acuity_ab['T']:.3f}",
        "TaskNativeWienerPh": f"{native['wiener']['phase']['value']:.5f}",
        "TaskNativeWienerAb": f"{native['wiener']['hybrid']['value']:.5f}",
        "TaskNativeAcuityPh": f"{native['acuity']['phase']['value']:+.3f}",
        "TaskNativeAcuityAb": f"{native['acuity']['hybrid']['value']:+.3f}",
        "TaskRadialWienerPh": f"{direct['selected_wiener_phase']['mse']:.5f}",
        "TaskRadialWienerAb": f"{direct['selected_wiener_hybrid']['mse']:.5f}",
        "TaskRadialAcuityPh": f"{direct['selected_acuity_phase']['barten']:+.3f}",
        "TaskRadialAcuityAb": f"{direct['selected_acuity_hybrid']['barten']:+.3f}",
        "TaskSignedGainPct": f"{(signed - 1.0) * 100.0:.2f}",
    }


def main():
    eb = json.loads((RESULTS / "edof_bounds.json").read_text())
    ap = json.loads((RESULTS / "aperture_law.json").read_text())
    lam_mm = eb["meta"]["lam0_um"] * 1e-3
    radius_mm = eb["meta"]["pupil_diam_mm"] / 2.0

    one_d = {r["dM_D"]: r for r in eb["section_1d_sdp"]}
    two_d = eb["section_2d_sdp"]
    sweep2 = {r["dM_D"]: r for r in two_d["sweep_dM"]}
    diagram = two_d["phase_diagram_dM2"]
    grid = {r["grid_n"]: r for r in two_d["grid_convergence_dM2"]}
    radial = eb["section_radial_and_end2end"]
    sweep_r = {r["dM_D"]: r for r in radial["sweep_dM"]}
    e2e = radial["end2end_dM4"]
    kkt = eb["section_multistart_kkt"]

    # One dimension
    spans = [d for d in one_d if d > 0]
    tight = min(one_d[d]["phase_min"] / one_d[d]["SDP_ub"] for d in spans)
    slit_first = min(d for d in spans if one_d[d]["slit_over_SDP"] > 1.0)
    slit_all_above = all(one_d[d]["slit_over_SDP"] > 1.0 for d in spans if d >= slit_first)
    assert slit_all_above, "the slit does not stay above the certificate"
    exp_phase = lsq_slope(spans, [one_d[d]["SDP_ub"] for d in spans])
    exp_cx = lsq_slope(spans, [one_d[d]["complex_min"] for d in spans])

    # Two dimensions, 2 D span
    s2 = sweep2[2.0]
    above = [r for r in diagram if r["achieved_over_SDP_phase"] > 1.0]
    fixed_peak = max(r["SDP_T_over_SDP_phase"] for r in diagram)
    slack = [abs(r["min_slack_eig"]) for r in eb["section_1d_sdp"] + two_d["sweep_dM"] + radial["sweep_dM"]]

    # Rotationally symmetric pupils
    products = [d * sweep_r[d]["SDP_ub"] for d in (2.0, 3.0, 4.0, 6.0, 8.0)]
    q_edge = lam_mm * 16.0 * 180.0 / math.pi  # pupil shift (mm) at 16 cycles per degree
    x_edge = q_edge / (2.0 * radius_mm)
    budget0 = 2.0 * lam_mm / (math.pi * q_edge * radius_mm) * 1e3  # dioptres
    budget_edge = budget0 * math.sqrt(1.0 - x_edge**2)
    gain_edge_pct = (1.0 / math.sqrt(1.0 - x_edge**2) - 1.0) * 100.0
    gains_positive = [d for d in (1.0, 2.0, 3.0, 4.0, 8.0) if sweep_r[d]["cx_over_ph_snr2_un"] > 1.0]
    assert gains_positive == [1.0, 2.0, 3.0, 4.0, 8.0]
    n_rings = len(radial["dual_nu_dM4"])
    rim_width_um = radius_mm * (1.0 - math.sqrt(1.0 - 1.0 / n_rings)) * 1e3

    # Multistart
    ph_vals, cx_vals, cx_ts = kkt["phase_vals"], kkt["complex_vals"], kkt["complex_Ts"]
    gains = [(c / p - 1.0) * 100.0 for c, p in zip(cx_vals, ph_vals)]

    # End-to-end designs at 4 D
    ph, hyb, pin, hit = e2e["radial_phase"], e2e["radial_cx_hyb"], e2e["pinhole_opt"], e2e["radial_cx_hiT"]
    counts = sorted(int(k) for k in hyb["wiener_poly_disp"])
    mean = lambda m, n: m["wiener_poly_disp"][str(n)]["mean"]
    worst = lambda m, n: m["wiener_poly_disp"][str(n)]["worst"]
    cross_mean_lo = max(n for n in counts if mean(ph, n) < mean(hyb, n))
    cross_mean_hi = min(n for n in counts if mean(hyb, n) < mean(ph, n))
    assert cross_mean_lo < cross_mean_hi
    cross_pin_lo = max(n for n in counts if worst(ph, n) < worst(pin, n))
    cross_pin_hi = min(n for n in counts if worst(pin, n) < worst(ph, n))
    assert cross_pin_lo < cross_pin_hi
    assert all(worst(hyb, n) < min(worst(ph, n), worst(pin, n)) for n in counts)
    r_mm, amp = hyb["profile_r_mm"], hyb["profile_a"]
    r_outer = 1.3
    blocked = sum(1.0 - a * a for a in amp)
    blocked_outer = sum(1.0 - a * a for r, a in zip(r_mm, amp) if r >= r_outer)
    phase_span = (max(hyb["profile_phi"]) - min(hyb["profile_phi"])) / (2.0 * math.pi)

    law = ap["inputs"]
    t35 = ap["tests"]["T35_fixed_constants"]["plan"]
    b_sets = ap["tests"]["T37_one_constant"]["b"]

    def exp10(n):
        e = int(round(math.log10(n)))
        m = n / 10**e
        return f"10^{{{e}}}" if abs(m - 1.0) < 1e-9 else f"{m:.0f}\\times10^{{{e}}}"

    macros = {
        "OneDN": "64",
        "OneDFreq": f"{one_d[4.0]['q_cpd']:.2f}",
        "OneDTightMinPct": f"{tight * 100:.1f}",
        "OneDSlitFirstD": f"{slit_first:.0f}",
        "OneDCxTTwelveD": f"{one_d[12.0]['complex_T']:.2f}",
        "OneDExpPhase": f"{-exp_phase:.2f}",
        "OneDExpCx": f"{-exp_cx:.2f}",
        "TwoDN": f"{s2['N']}",
        "TwoDPitch": f"{grid[18]['pitch_um']:.0f}",
        "TwoDK": f"{s2['K_sdp']}",
        "TwoDSDPShort": f"{s2['SDP_ub']:.4f}",
        "TwoDPhaseTrPct": f"{s2['phase_tr'] / s2['SDP_ub'] * 100:.0f}",
        "TwoDRatioTr": f"{s2['cx_tr_over_SDP']:.2f}",
        "TwoDCxT": f"{s2['complex_T']:.2f}",
        "TwoDRatioUnseenHalfD": f"{sweep2[0.5]['cx_unseen_over_SDP']:.3f}",
        "TwoDRatioThreeD": f"{sweep2[3.0]['cx_tr_over_SDP']:.2f}",
        "TwoDTlo": f"{min(r['T_target'] for r in above):.2f}",
        "TwoDThi": f"{max(r['T_target'] for r in above):.2f}",
        "TwoDFixedTPeak": f"{fixed_peak:.2f}",
        "GridConvNFourteen": f"{grid[14]['N']}",
        "GridConvNTwentyTwo": f"{grid[22]['N']}",
        "GridConvRatioEighteen": f"{grid[18]['cx_over_SDP']:.2f}",
        "GridConvRatioTwentyTwo": f"{grid[22]['cx_over_SDP']:.2f}",
        "GridConvPitchTwentySix": f"{grid[26]['pitch_um']:.0f}",
        "SlackEigMax": f"{max(slack) * 1e15:.0f}",
        "RadNr": f"{n_rings}",
        "RadProdMin": f"{min(products):.3f}",
        "RadProdMax": f"{max(products):.3f}",
        "RadBudgetEdge": f"{budget_edge:.3f}",
        "RadBudgetGainPct": f"{gain_edge_pct:.1f}",
        "RadCxTrSixD": f"{sweep_r[6.0]['complex_tr']:.4f}",
        "RadPhTrSixD": f"{sweep_r[6.0]['phase_tr']:.4f}",
        "RadCxUnSixD": f"{sweep_r[6.0]['complex_un']:.4f}",
        "RadPhUnSixD": f"{sweep_r[6.0]['phase_un']:.4f}",
        "RadRimWidth": f"{rim_width_um:.1f}",
        "KKTPhaseMin": f"{min(ph_vals):.4f}",
        "KKTPhaseMax": f"{max(ph_vals):.4f}",
        "KKTGainMinPct": f"{min(gains):.1f}",
        "KKTGainMaxPct": f"{max(gains):.1f}",
        "KKTGainMedPct": f"{median(gains):.1f}",
        "KKTTmin": f"{min(cx_ts):.2f}",
        "KKTTmax": f"{max(cx_ts):.2f}",
        # Diameter from the ring model (rings kept open), as in the label of the result file.
        "PinDiam": f"{2.0 * radius_mm * math.sqrt(sweep_r[4.0]['pin_T']):.2f}",
        "HybPolyS": f"{hyb['poly_disp_min_signed']:.3f}",
        "PhPolyS": f"{ph['poly_disp_min_signed']:.3f}",
        "PinPolyS": f"{pin['poly_disp_min_signed']:.3f}",
        "HybOuterRadius": f"{r_outer:.1f}",
        "HybBlockedOuterPct": f"{blocked_outer / blocked * 100:.0f}",
        "HybPhaseSpan": f"{phase_span:.1f}",
        "HiTTransmittance": f"{hit['T']:.2f}",
        "HiTDayWorst": f"{hit['barten_day_disp_worst']:+.3f}",
        "LetterPinGainLogMAR": f"{pin['letter_4afc_day_worst'] - hyb['letter_4afc_day_worst']:.3f}",
        "WienerTenPhWorstPhase": f"{worst(ph, 10):.3f}",
        "WienerTenPhWorstHyb": f"{worst(hyb, 10):.3f}",
        "WienerCrossMeanLo": exp10(cross_mean_lo),
        "WienerCrossMeanHi": exp10(cross_mean_hi),
        "WienerCrossPinLo": exp10(cross_pin_lo),
        "WienerCrossPinHi": exp10(cross_pin_hi),
        "ClinLawA": f"{law['a']:.3f}",
        "ClinLawB": f"{law['b']:.3f}",
        "ClinInlayFarRMS": f"{t35['rms_3_to_5']:.3f}",
        "ClinBRatio": f"{b_sets['ao_pupil_2mm'] / law['b']:.2f}",
    }
    macros.update(continuum_macros(lam_mm, radius_mm))
    lines = [
        "% Auto-generated by paper/make_tables.py from results/edof_bounds.json, results/aperture_law.json,",
        "% and results/continuum/*.json. Do not edit by hand.",
    ]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in macros.items()]
    (HERE / "numbers_extra.tex").write_text("\n".join(lines) + "\n")

    # Table I: one row for each pupil of the end-to-end comparison at a 4 D span.
    rows = [
        ("Open", "open_4mm"),
        ("1.60 mm", "kamra_1p60mm"),
        ("1.36 mm", "ic8_1p36mm"),
        (f"{macros['PinDiam']} mm", "pinhole_opt"),
        ("Phase-only", "radial_phase"),
        ("Hybrid lens", "radial_cx_hyb"),
    ]
    letter_ceiling = 1.0  # largest letter size of the test; a larger value is not resolved
    table = [
        "% Auto-generated by paper/make_tables.py from results/edof_bounds.json. Do not edit by hand.",
    ]
    for label, key in rows:
        m = e2e[key]
        letter = m["letter_4afc_day_worst"]
        letter_txt = "$>1$" if letter >= letter_ceiling - 1e-9 else f"${letter:+.3f}$"
        table.append(
            f"{label} & {m['T']:.3f} & ${m['poly_disp_min_signed']:+.3f}$ & ${m['barten_day_disp_worst']:+.3f}$ & "
            f"${m['barten_dim_disp_worst']:+.3f}$ & {letter_txt} & {worst(m, 10000):.3f} \\\\"
        )
    (HERE / "table_summary.tex").write_text("\n".join(table) + "\n")
    print(f"wrote numbers_extra.tex ({len(macros)} macros) and table_summary.tex ({len(rows)} rows)")


if __name__ == "__main__":
    main()
