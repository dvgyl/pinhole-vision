"""Sunlit films with the hole of the clinical law, the exact light of the fixed films, and what a -2 D eye sees in sun.

1. films: the hole of the clinical law, d = sqrt(a lambda / (b M)) (aperture_law.json), at each prescription of
   design_map.M_GRID, on a hexagonal grid with one spacing rule, s = k p. k is the spacing over sunlit pupil of the -2 D
   film in use (pupil_sensitivity.json, in_use: 0.9 mm holes, 12% open area). Open area T, pupil p and spacing s are
   solved together (design_map.solve) at the formula pupil plus an offset: 0, the pupil spread of pupil_sensitivity
   (-0.3 and +0.3 mm), and the largest measured offset behind pinhole glasses in a dim room (array_tests T49, Kim 2014).
   An offset gives the film that the rule makes for that pupil, not a fixed film at another pupil.
2. rules: the films of the five stored prescriptions under the other spacing rules of the project: the per-prescription
   s/p of ripple_rule.json, the first-shell rule of design_map (true Stiles-Crawford pupil) and the exact-light minimum
   at the design pupil (pattern_theory.json). They show how much the choice of rule moves the open area.
3. threshold: the smallest hole that keeps category 3 at the formula pupil, for each rule that does not depend on the
   prescription, and its cost on the clinical law: the law at max(law hole, threshold hole) against the law hole.
4. rounding: at -2 D, the law hole against the 0.9 mm hole of the film in use.
5. sun_acuity: at -2 D and 4000 cd/m2, the bare eye (formula pupil at L), a uniform filter with the open area of the film
   in use (formula pupil at L T) and the film's hole. By the clinical law, and by Holladay's -2 D cells, linear in the
   aperture between 1 and 3 mm, with the hole read at the 1 mm cell (the nearest cell; no cell lies below it but
   0.5 mm). Both come from 120 cd/m2 data and are untested in sun. The law is fitted to holes up to 2 mm, so its bare-eye
   and filter values extrapolate it.
6. exact_light: the exact Stiles-Crawford ripple (pattern.true_kernel, pattern.lattice_ripple, the settings of
   pattern_theory) of the fixed films of darkness_robust.json, at the pupil of each of its cells; the worst ripple over
   each of its pupil ranges; and its two band rules with the exact worst ripple. The double-image pool of the second
   rule stays the one of darkness_robust (film.py light). The commercial film is the lattice (3, 0), (1.5, 3) mm of
   studies/_shared.py TRAY.

Resumable: each finished film of exact_light goes to results/sun_films.partial.jsonl.
"""
import json
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
from pinhole_vision import spacing, watson_yellott
from pinhole_vision import pattern as pt
from . import darkness_robust as dr
from . import design_map as dm
from . import pattern_theory as ptm
from . import pupil_sensitivity as ps
from .array_tests import pupil as kim_pupils
from .floor_scale import code_version, law_mar, meta
from ._shared import HOLLADAY, HP, RESULTS, TRAY, load_json, save_json

NAME = "sun_films"
DRAWN = (1.0, 2.0, 3.0, 4.0, 6.0)  # the prescriptions stored by ripple_rule.json
CAT3_MIN = next(lo for lo, k in ps.CATEGORIES if k == 3)  # category 3 needs more than this open area
HOLLADAY_SPAN = (1.0, 3.0)  # apertures (mm) between which Holladay's cells are interpolated for a pupil
WORKERS = 2
COMMERCIAL_BASIS = (np.array([3.0, 0.0]), np.array([1.5, 3.0]))  # TRAY: rows 3 mm apart, 3 mm pitch, shifted by half


def inputs():
    law = load_json("aperture_law.json")["inputs"]
    use = load_json("pupil_sensitivity.json")["in_use"]
    rr = load_json("ripple_rule.json")
    kim = kim_pupils()["offsets_for_design_map"]
    wide = max(kim, key=kim.get)
    return dict(a=law["a"], b=law["b"], lam_um=law["lam_um"], law_max_aperture_mm=law["max_aperture_mm"],
                luminance=load_json("pupil_sensitivity.json")["inputs"]["luminance"], area_deg2=dm.te.AREA_DEG2,
                in_use=dict(M=ps.IN_USE["M"], T=use["T"], d=rr[f"{ps.IN_USE['M']}"]["d"], p=use["p"], s=use["s"], sp=use["sp"]),
                offsets=dict(narrow=min(ps.SHIFTS), wide=max(ps.SHIFTS), dim_room=kim[wide]), dim_room_source=wide,
                rules=dict(in_use=use["sp"], ripple_rule={k: r["best"]["sp"] for k, r in rr.items()},
                           first_shell="pattern.first_shell_hex(p), true Stiles-Crawford pupil",
                           exact_minimum=load_json("pattern_theory.json")["conflict"]["even_true_s_over_p"]),
                rho_sce=ptm.RHO, kmax=ptm.KMAX, dk=ptm.DK)


def law_hole(I, M):
    return float(np.sqrt(I["a"] * I["lam_um"] / (I["b"] * M)))


def law_logmar(I, d, M):
    return float(np.log10(law_mar(d, M, I["a"], I["b"], I["lam_um"])))


def rule_k(I, rule, M=None):
    if rule == "first_shell":
        return lambda p: pt.first_shell_hex(p, I["rho_sce"])
    k = I["rules"][rule][f"{M}"] if rule == "ripple_rule" else I["rules"][rule]
    return lambda p: k


def film(I, d, k_of_p, offset=0.0):
    T, p, s = dm.solve(d, k_of_p, offset, I["luminance"], I["area_deg2"])
    return dict(d=d, T=T, p=p, s=s, sp=s / p, category=ps.category(T))


def films(I):
    k = rule_k(I, "in_use")
    out = []
    for M in dm.M_GRID:
        d = law_hole(I, float(M))
        out.append(dict(M=float(M), **film(I, d, k), **{f"T_{n}": film(I, d, k, off)["T"] for n, off in I["offsets"].items()}))
    cat4 = [r["M"] for r in out if r["category"] == 4]
    return dict(rows=out, M_first_cat4=min(cat4), M_last_cat3=max(r["M"] for r in out if r["category"] == 3))


def rules(I):
    out = {}
    for M in DRAWN:
        d = law_hole(I, M)
        T = {rule: film(I, d, rule_k(I, rule, M))["T"] for rule in ("in_use", "ripple_rule", "first_shell", "exact_minimum")}
        out[f"{M}"] = dict(d=d, T=T, T_range=[min(T.values()), max(T.values())], categories=sorted({ps.category(t) for t in T.values()}))
    return out


def threshold(I):
    out = {}
    for rule in ("in_use", "first_shell", "exact_minimum"):
        k = rule_k(I, rule)
        d3 = brentq(lambda d: film(I, d, k)["T"] - CAT3_MIN, 0.3, 1.5, xtol=1e-12)
        cost = {f"{M}": law_logmar(I, max(law_hole(I, M), d3), M) - law_logmar(I, law_hole(I, M), M) for M in DRAWN}
        out[rule] = dict(d=d3, T=CAT3_MIN, cost_logmar=cost)
    return out


def rounding(I):
    u = I["in_use"]
    d = law_hole(I, u["M"])
    return dict(M=u["M"], law=film(I, d, rule_k(I, "in_use")), in_use=dict(d=u["d"], T=u["T"], p=u["p"], s=u["s"], sp=u["sp"]))


def sun_acuity(I):
    u = I["in_use"]; M, L = u["M"], I["luminance"]
    p_bare, p_filter = float(watson_yellott(L, I["area_deg2"])), float(watson_yellott(L * u["T"], I["area_deg2"]))
    row = HOLLADAY[M]
    span = [k for k, a in enumerate(HP) if HOLLADAY_SPAN[0] <= a <= HOLLADAY_SPAN[1]]
    holl = lambda p: float(np.interp(p, [HP[k] for k in span], [row[k] for k in span]))
    cell = min(HP, key=lambda a: abs(a - u["d"]))
    out = dict(M=M, luminance=L, open_area=u["T"], pupils=dict(bare=p_bare, filter=p_filter, hole=u["d"]), blur_ratio=p_filter / p_bare,
               law={k: law_logmar(I, d, M) for k, d in (("bare", p_bare), ("filter", p_filter), ("film", u["d"]))},
               holladay=dict(bare=holl(p_bare), filter=holl(p_filter), film=float(row[HP.index(cell)])), holladay_film_cell_mm=cell,
               law_extrapolates=[k for k, d in (("bare", p_bare), ("filter", p_filter)) if d > I["law_max_aperture_mm"]])
    for src in ("law", "holladay"):
        v = out[src]
        out[src + "_lines"] = dict(over_filter=10 * (v["filter"] - v["film"]), over_bare=10 * (v["bare"] - v["film"]))
    return out


def basis(name, f):
    return COMMERCIAL_BASIS if name == "commercial" else pt.hexagonal(f["spacing_mm"])


def exact_job(args):
    name, f, pupils, I = args
    a1, a2 = basis(name, f)
    return name, [pt.lattice_ripple(pt.true_kernel(p, f["d"], I["rho_sce"], I["kmax"], I["dk"]), a1, a2) for p in pupils]


def exact_light(I):
    rob = load_json("darkness_robust.json")
    spec = {n: dict(f, d=rob["inputs"]["d"]) for n, f in rob["inputs"]["films"].items()}
    path = RESULTS / f"{NAME}.partial.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                k, v = json.loads(line); done[k] = v
            except ValueError:
                pass  # a line cut short by an interruption
    todo = [(n, spec[n], [r["pupil"] for r in rob["grid"][n]], I) for n in spec if n not in done]
    print(f"{NAME}: {len(spec) - len(todo)} of {len(spec)} films from an earlier run", flush=True)
    with open(path, "a") as fh, Pool(WORKERS) as pool:
        for name, rip in pool.imap_unordered(exact_job, todo):
            done[name] = rip
            fh.write(json.dumps([name, rip]) + "\n"); fh.flush()
            print(" ", name, flush=True)
    grid = {n: [dict(L=r["L"], shift=r["shift"], pupil=r["pupil"], ripple_exact=e, ripple_film=r["ripple"]) for r, e in zip(rob["grid"][n], done[n])]
            for n in spec}
    summary = {}
    for n, rows in grid.items():
        summary[n] = {}
        for rng in dr.RANGES:
            sel = dr.in_range(rows, rng)
            w = max(sel, key=lambda r: r["ripple_exact"])
            summary[n][rng] = dict(ripple=[min(r["ripple_exact"] for r in sel), w["ripple_exact"]], worst_at=dict(L=w["L"], shift=w["shift"]))
    hexes = [n for n in spec if n != "commercial"]
    band = {}
    for rng in dr.RANGES:
        worst = {n: summary[n][rng]["ripple"][1] for n in hexes}
        band[rng] = {}
        for rule, pool, width in (("category3", [n for n in hexes if spec[n]["category"] == 3], dr.CAT3_BAND),
                                  ("sun_doubles", [n for n in hexes if rob["summary"][n]["sun_double"] < dr.DOUBLE_LIMIT], dr.SUN_BAND)):
            best = min(pool, key=worst.get)
            members = sorted((n for n in pool if worst[n] <= worst[best] + width), key=lambda n: spec[n]["T"])
            Ts = [spec[n]["T"] for n in members]
            band[rng][rule] = dict(best=best, best_worst_ripple=worst[best], members=members, T_range=[min(Ts), max(Ts)],
                                   same_members_as_film_light=members == rob["band"][rng][rule]["members"])
    ours, com = grid[dr.hex_name(dr.DESIGN_T)], grid["commercial"]
    versus = {}
    for rng in dr.RANGES:
        pairs = list(zip(dr.in_range(ours, rng), dr.in_range(com, rng)))
        versus[rng] = dict(worst_ripple_ours=max(a["ripple_exact"] for a, _ in pairs), worst_ripple_commercial=max(b["ripple_exact"] for _, b in pairs),
                           ours_less_ripple=sum(a["ripple_exact"] < b["ripple_exact"] for a, b in pairs), of=len(pairs),
                           commercial_more_even=[[a["L"], a["shift"]] for a, b in pairs if a["ripple_exact"] >= b["ripple_exact"]])
    at = lambda rows: next(r["ripple_exact"] for r in rows if r["L"] == rob["inputs"]["sun_L"] and r["shift"] == 0.0)
    formula = dict(L=rob["inputs"]["sun_L"], design=at(ours), commercial=at(com),
                   commercial_pupil=next(r["pupil"] for r in com if r["L"] == rob["inputs"]["sun_L"] and r["shift"] == 0.0))
    return dict(grid=grid, summary=summary, band=band, design_vs_commercial=versus, formula_pupil=formula), path


def run():
    I = inputs()
    coef = np.linalg.solve(np.column_stack(COMMERCIAL_BASIS), TRAY.T)
    assert np.allclose(coef, np.round(coef)), "TRAY must be the lattice of COMMERCIAL_BASIS"
    ex, partial = exact_light(I)
    out = dict(meta=dict(meta(NAME, "pattern", "film"), read_code=code_version("studies/design_map.py", "studies/darkness_robust.py", "studies/array_tests.py",
                                                                                "studies/pattern_theory.py", "studies/pupil_sensitivity.py")),
               inputs=dict(I, reads=["aperture_law.json", "pupil_sensitivity.json", "ripple_rule.json", "pattern_theory.json", "darkness_robust.json",
                                     "data/K_arrays.yaml"],
                           eye=dict(pupil="watson_yellott(luminance * T, area_deg2) + offset, age 25, two eyes", stiles_crawford="10^(-rho_sce r^2)"),
                           M_grid=dm.M_GRID.tolist(), category3_min=CAT3_MIN, holladay_span_mm=list(HOLLADAY_SPAN),
                           commercial_basis_mm=[v.tolist() for v in COMMERCIAL_BASIS]),
               films=films(I), rules=rules(I), threshold=threshold(I), rounding=rounding(I), sun_acuity=sun_acuity(I), exact_light=ex)
    return out, partial


def main():
    out, partial = run()
    save_json(f"{NAME}.json", out)
    partial.unlink(missing_ok=True)
    f = out["films"]
    for r in f["rows"]:
        if r["M"] in DRAWN or r["M"] == f["M_first_cat4"] - 0.25:
            print(f"-{r['M']:g} D: law hole {r['d']:.3f} mm, T {100 * r['T']:.2f}% cat {r['category']}, p {r['p']:.3f}, "
                  f"bars {100 * r['T_wide']:.2f} to {100 * r['T_narrow']:.2f}%, dim-room offset {100 * r['T_dim_room']:.2f}%")
    print("first category-4 prescription:", f["M_first_cat4"], "D")
    for M, r in out["rules"].items():
        print(f"rules at -{float(M):g} D: T {100 * r['T_range'][0]:.2f} to {100 * r['T_range'][1]:.2f}%, categories {r['categories']}")
    for rule, t in out["threshold"].items():
        print(f"category-3 hole ({rule}): {t['d']:.4f} mm, law cost", {k: round(v, 4) for k, v in t["cost_logmar"].items()})
    print("rounding at -2 D:", {k: round(v, 4) for k, v in out["rounding"]["law"].items() if isinstance(v, float)})
    s = out["sun_acuity"]
    snellen = lambda lm: 20 * 10 ** lm
    for src in ("law", "holladay"):
        print(src, {k: f"20/{snellen(v):.0f}" for k, v in s[src].items()}, {k: round(v, 2) for k, v in s[src + "_lines"].items()})
    print("pupils", s["pupils"], "blur ratio", round(s["blur_ratio"], 3), "law extrapolates:", s["law_extrapolates"])
    ex = out["exact_light"]
    print("exact light at the formula pupil:", ex["formula_pupil"])
    for rng, b in ex["band"].items():
        print(f"{rng:>14}", {k: (v["T_range"], round(v["best_worst_ripple"], 4), v["same_members_as_film_light"]) for k, v in b.items()},
              {k: v for k, v in ex["design_vs_commercial"][rng].items() if k != "commercial_more_even"})


if __name__ == "__main__":
    main()
