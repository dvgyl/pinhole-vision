"""Design map: open area, sunglass category, double-image spacing and image-jump rate of a film, from closed forms.

- Hole: the best hole of the two-term law, d* = sqrt(a lambda / (b M)) (aperture_law.json), for the fitted b and for
  the smallest and largest b of the natural-eye sets.
- Spacing: s = k p. The brightness rule is the first-shell rule of the true Stiles-Crawford pupil,
  k(p) = 2 pi / (sqrt(3) x1(p)) (pattern.first_shell_hex). The coverage rule is the exactly-one optimum, k = cos 15 deg
  (lattice_limits.json).
- Pupil: the sunlit formula pupil behind the film plus an offset, p = watson_yellott(L T, area) + offset, solved together
  with T = pi d^2 / (2 sqrt(3) s^2). The offsets are 0 and the measured pupils behind pinhole glasses less the formula
  (Kim 2014 and 2017, from studies.array_tests.pupil, test T49).
- Category: ISO 12312-1 (pupil_sensitivity.category). Double-image spacing M s. Image jumps 4 / (pi s) per mm of pupil
  travel (Crofton), and per 10 degrees of gaze with the mm per degree of image_jump.json.

T45: the closed form, with the hole of each prescription in ripple_rule.json and the first-shell spacing, against the
open area that ripple_rule.json found numerically. The test is fixed in TESTS before the run. Each row also gives the
open area at the exact ripple minimum of the true light and of the light of film.py (used by ripple_rule.json), so a
difference splits into the first-shell approximation, the light model, and the grid of ripple_rule.json.
"""
import numpy as np
from scipy.optimize import brentq
from pinhole_vision import ARCMIN, Eye, watson_yellott
from pinhole_vision import pattern as pt
from . import two_eyes as te
from .array_tests import pupil as kim_pupils
from .floor_scale import code_version, meta, stripe_cutoff_cpd
from .pattern_theory import DK, KMAX, minimum
from .pupil_sensitivity import category
from ._shared import load_json, save_json

TESTS = dict(
    T45=dict(claim="Transmission is fixed by the prescription",
             what="Closed form T = pi d^2 / (2 sqrt(3) (k(p) p)^2), with k(p) the first-shell rule of the true Stiles-Crawford pupil and p "
                  "the sunlit formula pupil solved with T, for the hole of each prescription in ripple_rule.json, against the open area "
                  "of ripple_rule.json at every stored prescription (1, 2, 3, 4, 6 D)",
             tolerance=0.01, passed_if="within 0.01 (1 percentage point of open area) at every prescription"),
)

M_GRID = np.round(np.arange(1.0, 6.0001, 0.25), 2)  # prescriptions (D) of the map
K_TABLE_P = np.round(np.arange(1.5, 8.0001, 0.01), 3)  # pupils (mm) at which the first-shell rule is tabulated for the map
RHO = Eye(0.0, 1.0).sce_rho


def inputs():
    law = load_json("aperture_law.json")
    ll = load_json("lattice_limits.json")
    jump = load_json("image_jump.json")
    kim = kim_pupils()
    b_nat = law["tests"]["T37_one_constant"]["natural_eyes"]
    return dict(a=law["inputs"]["a"], lam_um=law["inputs"]["lam_um"],
                b=dict(fit=law["inputs"]["b"], natural_min=b_nat["b_range"][0], natural_max=b_nat["b_range"][1]), b_natural_sets=b_nat["sets"],
                offsets=dict(formula=0.0, **kim["offsets_for_design_map"]),
                offset_rows=[{k: r[k] for k in ("study", "arm", "rule", "model", "measured", "offset")} for r in kim["rows"]],
                coverage_k=1 / ll["point"]["hexagonal"]["optimum"]["p_over_s"], luminance=te.LUMINANCE, area_deg2=te.AREA_DEG2,
                mm_per_deg=jump["inputs"]["mm_per_deg"], rho_sce=RHO)


def solve(d, k_of_p, offset, L, area):
    """Open area T, pupil p and spacing s of the film whose spacing is k(p) p at its own pupil."""
    def g(lnT):
        p = float(watson_yellott(L * np.exp(lnT), area)) + offset
        s = k_of_p(p) * p
        return np.log(np.pi * d * d / (2 * np.sqrt(3) * s * s)) - lnT
    T = float(np.exp(brentq(g, np.log(1e-4), np.log(0.95), xtol=1e-15)))
    p = float(watson_yellott(L * T, area)) + offset
    return T, p, float(k_of_p(p) * p)


def describe(I, M, d, T, p, s):
    return dict(M=float(M), d_mm=float(d), T=T, category=category(T), p_mm=p, s_mm=s, s_over_p=s / p,
                double_arcmin=float(M * s * 1e-3 / ARCMIN), jumps_per_mm=float(4 / (np.pi * s)),
                jumps_per_10deg=float(4 / (np.pi * s) * I["mm_per_deg"] * 10), cutoff_cpd=float(stripe_cutoff_cpd(d, I["lam_um"])))


def exact_film(d, kernel, I, p0):
    """T, p and s/p of the film at the exact ripple minimum of its own pupil (fixed-point iteration on the pupil)."""
    p, k = p0, None
    for _ in range(20):
        K = kernel(p, d, I["rho_sce"], KMAX, DK)
        k_new = minimum(lambda x: pt.lattice_ripple(K, *pt.hexagonal(x * p)))[0]["s_over_p"]
        T, p, _ = solve(d, lambda q: k_new, 0.0, I["luminance"], I["area_deg2"])
        if k is not None and abs(k_new - k) < 1e-7:
            break
        k = k_new
    return dict(T=T, p_mm=p, s_over_p=k_new)


def t45(I):
    rr = load_json("ripple_rule.json")
    k_rule = lambda p: pt.first_shell_hex(p, I["rho_sce"])
    rows = []
    for key, r in rr.items():
        M, d = float(key), r["d"]
        T, p, s = solve(d, k_rule, 0.0, I["luminance"], I["area_deg2"])
        b = r["best"]
        diagnosis = dict(true_exact=exact_film(d, pt.true_kernel, I, p), film_exact=exact_film(d, pt.film_kernel, I, p))
        rows.append(dict(describe(I, M, d, T, p, s), stored_T=b["T"], stored_p_mm=b["p"], stored_s_mm=b["s"], stored_s_over_p=b["sp"],
                         T_difference=float(T - b["T"]), diagnosis=diagnosis))
    worst = max(abs(r["T_difference"]) for r in rows)
    jump = load_json("image_jump.json")["films"]
    crofton = [abs(4 / (np.pi * f["s"]) - f["crofton_per_mm"]) for f in jump.values() if f.get("crofton_per_mm") is not None]
    return dict(TESTS["T45"], rows=rows, largest_difference=float(worst), crofton_check_max_difference=float(max(crofton)),
                passed=bool(worst <= TESTS["T45"]["tolerance"]))


def design_map(I):
    table = np.array([pt.first_shell_hex(float(p), I["rho_sce"]) for p in K_TABLE_P])
    rules = {"brightness": lambda p: float(np.interp(p, K_TABLE_P, table)), "coverage": lambda p: I["coverage_k"]}
    out = {}
    for bname, b in I["b"].items():
        out[bname] = {}
        for oname, off in I["offsets"].items():
            out[bname][oname] = {}
            for rname, k in rules.items():
                rows = []
                for M in M_GRID:
                    d = float(np.sqrt(I["a"] * I["lam_um"] / (b * M)))
                    rows.append(describe(I, M, d, *solve(d, k, off, I["luminance"], I["area_deg2"])))
                out[bname][oname][rname] = {key: [r[key] for r in rows] for key in rows[0]}
    band = {}
    for rname in rules:
        T = np.array([[out[b][o][rname]["T"] for o in I["offsets"]] for b in I["b"]])  # (b, offset, M)
        band[rname] = dict(M=M_GRID.tolist(), T_formula_fit=out["fit"]["formula"][rname]["T"], T_min=T.min(axis=(0, 1)).tolist(),
                           T_max=T.max(axis=(0, 1)).tolist(),
                           categories=sorted({c for b in I["b"] for o in I["offsets"] for c in out[b][o][rname]["category"]}, key=lambda c: (c is None, c)))
    return out, dict(p_mm=K_TABLE_P.tolist(), k=table.tolist()), band


def run():
    I = inputs()
    test = t45(I)
    m, table, band = design_map(I)
    return dict(meta=dict(meta("design_map", "pattern", "film", "optics"),
                          read_code=code_version("studies/array_tests.py", "studies/pupil_sensitivity.py", "studies/floor_scale.py", "studies/pattern_theory.py")),
                inputs=dict(I, reads=["aperture_law.json", "lattice_limits.json", "image_jump.json", "ripple_rule.json", "data/K_arrays.yaml"],
                            eye=dict(pupil="watson_yellott(luminance * T, area_deg2) + offset, age 25, two eyes", stiles_crawford="10^(-rho_sce r^2)"),
                            M_grid=M_GRID.tolist(), tests_fixed_before_run=True),
                T45=test, map=m, k_table=table, band=band)


def main():
    out = run()
    save_json("design_map.json", out)
    for r in out["T45"]["rows"]:
        g = r["diagnosis"]
        print(f"M {r['M']:.0f}: T {r['T']:.4f} against {r['stored_T']:.4f} (s/p {r['s_over_p']:.3f} against {r['stored_s_over_p']:.3f}); "
              f"exact true {g['true_exact']['T']:.4f} (s/p {g['true_exact']['s_over_p']:.3f}), exact film.py {g['film_exact']['T']:.4f} "
              f"(s/p {g['film_exact']['s_over_p']:.3f})")
    print("T45", "PASS" if out["T45"]["passed"] else "FAIL", out["T45"]["largest_difference"])


if __name__ == "__main__":
    main()
