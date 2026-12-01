"""Write numbers_extra.tex and table_summary.tex from the verified result files.

Run: python paper/make_tables.py
The script reads results/edof_bounds.json and results/aperture_law.json only.
It uses the standard library only. numbers.tex (written by make_figures.py) stays unchanged.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def lsq_slope(xs, ys):
    """Least-squares slope of log(y) against log(x)."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def median(values):
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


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
    lines = [
        "% Auto-generated by paper/make_tables.py from results/edof_bounds.json and results/aperture_law.json.",
        "% Do not edit by hand.",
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
