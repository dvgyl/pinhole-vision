"""Write numbers_extra.tex and table_summary.tex from the verified result files.

Run: python paper/make_tables.py
The script reads results/edof_bounds.json, results/aperture_law.json, results/continuum/*.json,
and results/unsigned/summary.json.
It uses the standard library only. numbers.tex (written by make_figures.py) stays unchanged.

Certified bounds use directed rounding. A lower bound is rounded down and an upper bound is rounded up.
Thus each printed value stays a true bound.
"""
import json
import math
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CONTINUUM = RESULTS / "continuum"
UNSIGNED = RESULTS / "unsigned"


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


def exp10(n):
    """LaTeX power of ten for a photon count, for example 10^{4} or 3\\times10^{3}."""
    e = int(round(math.log10(n)))
    m = n / 10**e
    return f"10^{{{e}}}" if abs(m - 1.0) < 1e-9 else f"{m:.0f}\\times10^{{{e}}}"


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


def unsigned_macros(printed, e2e, lam_mm, radius_mm):
    """Macros for the unsigned transfer and the depth-known Wiener decoder, from results/unsigned/summary.json.

    printed: the macros made before this call. Each printed signed threshold must stay true for the unsigned transfer.
    e2e: the Table I designs of results/edof_bounds.json.
    Certified bounds use directed rounding. Sampled values and exact values use nearest rounding.
    """
    data = json.loads((UNSIGNED / "summary.json").read_text())

    # Energy law at 16 cycles per degree: the passive-to-lossless ratio of squared-transfer energy.
    energy = data["energy16"]
    cap = energy["exact_phase_and_general_cap"]
    freq = 16.0 * 180.0 / math.pi  # cycles per radian
    x = lam_mm * freq / (2.0 * radius_mm)
    assert abs(x - float(cap["x"])) < 1e-12
    chord_energy = 8.0 * (1.0 - x) ** 2 * (2.0 + x) / 3.0  # D_x, in units of the pupil radius
    phase_energy = chord_energy / (freq * math.pi**2 * radius_mm * 1e-3)  # diopters
    assert abs(phase_energy - float(cap["phase_U2_D_upper"])) < 1e-12, "the disc energy does not match the closed form"
    assert abs(float(cap["signed_ratio_upper"]) - 1.0 / math.sqrt(1.0 - x * x)) < 1e-12
    energy_lo, energy_hi = Decimal(energy["radial_witness"]["witness_ratio_lower"]), Decimal(str(energy["all_passive_upper"]["upper"]))
    assert 1 < energy_lo < energy_hi < Decimal(cap["signed_ratio_upper"])
    assert (energy_hi - 1) * 100 < Decimal(printed["RadBudgetGainPct"]), "the energy cap is not below the printed signed cap"

    # Slit: exact limit of the passive-to-lossless ratio, and the tested pupils at a 12 D span.
    slit = data["slit"]
    assert f"{slit['frequency_cpd']:.2f}" == printed["OneDFreq"]
    x_slit = Fraction(slit["grid_shift_m"]).limit_denominator(10**6) / Fraction(2 * radius_mm * 1e-3).limit_denominator(10**6)
    longest_chain = math.ceil(1 / x_slit)
    limit_squared = (1 - Fraction(1, longest_chain)) / (1 - x_slit)
    assert limit_squared == Fraction(768, 767)
    limit_ratio = math.sqrt(limit_squared)
    assert abs(limit_ratio - slit["asymptotic_ratio"]) < 1e-12
    cells = {n: slit["witnesses"][f"12_{n}"] for n in (128, 256)}  # continuum replays
    slit_cells = max(cells, key=lambda n: cells[n]["passive"]["lower"])
    passive = cells[slit_cells]["passive"]
    lossless = max((w[k] for w in cells.values() for k in ("phase", "mixture")), key=lambda w: w["lower"])
    assert lossless["T"] == 1.0 and passive["lower"] > lossless["point_upper"]
    slit_gain_hi = Decimal(str(passive["point_upper"])) / Decimal(str(lossless["lower"])) - 1
    assert slit_gain_hi + 1 < Decimal(printed["CtmSlitRatio"])

    # Bands that end near the diffraction cutoff: witness lower bound over the certified unsigned upper bound.
    cutoff = {}
    for row in data["near_cutoff"]:
        upper = Decimal(row["chosen_upper"])
        assert upper <= Decimal(row["open_upper"]), "the selected bound is above the open overlap"
        with localcontext() as context:
            context.prec = 80  # the result file holds more digits than the default context
            ratio = Decimal(row["witness_lower"]) / upper
        assert ratio >= Decimal(row["ratio_lower"]) > 1, "a near-cutoff ratio is above its inputs"
        cutoff[float(row["D"])] = (row, Decimal(row["ratio_lower"]))
    assert sorted(cutoff) == [0.5, 1.0, 2.0, 4.0]
    assert cutoff[0.5][0]["F"] == cutoff[1.0][0]["F"] == printed["CtmWideBand"]
    assert cutoff[2.0][0]["F"] == printed["CtmWideTwoDBand"]
    assert f"{2 * float(cutoff[4.0][0]['x_lower']):g}" == printed["CtmWideFourDShift"]
    wide = {
        "UnsWideHalfD": down(cutoff[0.5][1], 2),
        "UnsWideOneD": down(cutoff[1.0][1], 2),
        "UnsWideTwoD": down(cutoff[2.0][1], 2),
        "UnsWideFourD": down(cutoff[4.0][1], 1),
    }
    for name, value in wide.items():
        signed_name = name.replace("Uns", "Ctm")
        assert Decimal(value) >= Decimal(printed[signed_name]), f"\\{signed_name} does not hold for the unsigned transfer"

    # Small span: the unsigned two-depth bound uses the certificate of the signed endpoint theorem.
    small = data["small_span"]
    signed_cert = json.loads((CONTINUUM / "r1_disc.json").read_text())["certificate"]
    assert small["source_certificate"] == signed_cert
    assert small["variation"]["clear"] < float(signed_cert["phase_upper"]) < float(signed_cert["hybrid_lower"])

    # 4 to 16 cycles per degree at a 4 D span: sampled searches of asymmetric pupils.
    practical = data["practical"]
    published = practical["published"]
    assert published["band_cpd"] == [4, 16] and published["span_D"] == 4
    mix_lo = published["physical_lossless_mixture_lower"]
    mix_point = practical["radial_chord_replay"]["mixture"]["point"]
    assert down(mix_lo, 5) == printed["CtmMixLo"] and mix_lo <= mix_point
    starts = [practical[k] for k in ("refined_start_1", "refined_start_2")]
    asym_phase = max(starts, key=lambda r: r["offgrid"]["phase"]["unsigned"])
    asym_abs = max(starts, key=lambda r: r["offgrid"]["hybrid"]["unsigned"])
    asym_mix = max(practical["two_mask_lossless_mixtures"].values(), key=lambda r: r["offgrid"]["mixture"]["unsigned"])
    u_phase, u_abs = asym_phase["offgrid"]["phase"]["unsigned"], asym_abs["offgrid"]["hybrid"]["unsigned"]
    u_mix = asym_mix["offgrid"]["mixture"]["unsigned"]
    assert mix_point < u_phase < u_mix < u_abs, "the sampled unsigned order changed"
    signed_static = max(asym_phase["fft"]["phase"]["signed"], asym_abs["fft"]["hybrid"]["signed"])
    assert signed_static < 0

    # Depth-known and depth-invariant Wiener errors (worst depth).
    sensor = data["sensor"]
    assert sensor["fine_grid"]["pad"] == int(printed["TaskGridPad"])
    assert sensor["fine_grid"]["depths"] == int(printed["TaskDepths"])
    table_ph, table_hyb = sensor["table_I"]["radial_phase"], sensor["table_I"]["radial_cx_hyb"]
    worst = lambda mask, n, decoder: mask["photons"][str(n)][decoder]["worst"]
    for key, mask in (("radial_phase", table_ph), ("radial_cx_hyb", table_hyb)):
        replay = e2e[key]["wiener_poly_disp"]["10000"]["worst"]
        assert abs(worst(mask, 10000, "invariant") - replay) < 1e-9, "the Table I replay does not match"
    assert worst(table_ph, 10000, "known") < worst(table_hyb, 10000, "known")
    assert worst(table_hyb, 10000, "invariant") < worst(table_ph, 10000, "invariant")
    opt_ph, opt_ab = sensor["directly_optimized_radial"]["phase"], sensor["directly_optimized_radial"]["hybrid"]
    assert opt_ph["T"] == 1.0 and opt_ab["T"] < 1.0
    counts = sorted(int(n) for n in opt_ph["photons"])
    phase_leads = [n for n in counts if worst(opt_ph, n, "known") < worst(opt_ab, n, "known")]
    assert phase_leads and phase_leads == counts[: len(phase_leads)], "there is more than one crossover"
    absorbing_leads = counts[len(phase_leads) :]
    assert 10000 in absorbing_leads and counts[0] == 10 and counts[-1] == 100000
    known_ph, known_ab = worst(opt_ph, 10000, "known"), worst(opt_ab, 10000, "known")
    assert known_ab < known_ph < worst(table_ph, 10000, "known")

    return {
        "UnsEnergyLo": down(energy_lo, 5),
        "UnsEnergyHi": up(energy_hi, 4),
        "UnsEnergyGainPct": up((energy_hi - 1) * 100, 2),
        "UnsSlitLimitRatio": f"{limit_ratio:.5f}",
        "UnsSlitGainPct": up(slit_gain_hi * 100, 2),
        "UnsSlitCells": f"{slit_cells}",
        **wide,
        "UnsWideOneDCert": down(cutoff[1.0][1], 5),
        "UnsMixPoint": f"{mix_point:.5f}",
        "UnsAsymPhase": f"{u_phase:.4f}",
        "UnsAsymMix": f"{u_mix:.4f}",
        "UnsAsymAbs": f"{u_abs:.4f}",
        "UnsAsymAbsT": f"{asym_abs['offgrid']['hybrid']['T']:.3f}",
        "UnsAsymSigned": up(signed_static, 2),
        "DkRings": f"{sensor['training_grid']['rings']}",
        "DkTabPh": f"{worst(table_ph, 10000, 'known'):.4f}",
        "DkTabHyb": f"{worst(table_hyb, 10000, 'known'):.4f}",
        "DkTabInvPh": f"{worst(table_ph, 10000, 'invariant'):.3f}",
        "DkTabInvHyb": f"{worst(table_hyb, 10000, 'invariant'):.3f}",
        "DkOptPh": f"{known_ph:.5f}",
        "DkOptAb": f"{known_ab:.5f}",
        "DkOptT": f"{opt_ab['T']:.3f}",
        "DkOptGainPct": f"{(1.0 - known_ab / known_ph) * 100.0:.2f}",
        "DkCrossLo": f"{phase_leads[-1]}",
        "DkCrossHi": exp10(absorbing_leads[0]),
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
    macros.update(unsigned_macros(macros, e2e, lam_mm, radius_mm))
    lines = [
        "% Auto-generated by paper/make_tables.py from results/edof_bounds.json, results/aperture_law.json,",
        "% results/continuum/*.json, and results/unsigned/summary.json. Do not edit by hand.",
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
