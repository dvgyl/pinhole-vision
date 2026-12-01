"""Optics of one ring cluster against one round hole, with no observer.

For M = 2, 3, 4, 6 D the hole is the design hole of the single-hole film (ripple_rule.json) and the cluster is that
hole plus one ring of half-width 0.4 pi, held by spokes. Each sits alone, centred in the pupil behind the single-hole
film in sunlight, and its field is propagated 15 mm to the pupil. For each we give the light (Stiles-Crawford weighted
throughput), the signed transfer function, its passband cutoff at Barten's threshold (as capping.cluster_cutoff) and
the contrast at 6, 15, 24 and 30 cpd.

- T53: 1024 against 2048 samples across the 10 mm pupil grid. T54: 5 against 11 wavelengths.
- T55: light and cutoff of the cluster over those of the hole. T56: the cutoff gain when the eye's error differs from
  the design by +-0.25 or +-0.5 D, when the film sits 2 mm nearer or farther, and when the cluster is 0 to 1 mm off centre.
- A table of zone_film_capped.json with the readers uncapped and capped side by side.

Every test and criterion is fixed in TESTS before the run.
"""
import numpy as np
from pinhole_vision import Eye, Grid, capping, radial_mtf, zones
from pinhole_vision.observer import csf_neural, cutoff_cpd, intrinsic_mtf
from pinhole_vision.optics import POLY_L, POLY_W
from ._shared import load_json
from .array_tests import resumable_map
from .floor_scale import finish, meta
from .zone_holes import SUN, VERTEX, pupil, single_film

MS = (2.0, 3.0, 4.0, 6.0)
RING = dict(n=1, half_width=0.4, support="spokes")
FREQS = (6, 15, 24, 30)  # cpd
CURVE_MAX = 45.0  # cpd: the stored transfer functions stop here
# CIE 1924 photopic V(lambda) at 25 nm steps, used as weights in the same way as POLY_W
WAVES_11 = (0.450, 0.475, 0.500, 0.525, 0.550, 0.575, 0.600, 0.625, 0.650, 0.675, 0.700)
V_11 = (0.0380, 0.1126, 0.3230, 0.7932, 0.9950, 0.9154, 0.6310, 0.3210, 0.1070, 0.0232, 0.0041)
SETTINGS = {"n1024_w5": (1024, 5), "n2048_w5": (2048, 5), "n1024_w11": (1024, 11), "n2048_w11": (2048, 11)}
STANDARD, FINEST = "n1024_w5", "n2048_w11"
PERTURB = (("rx", 0.25), ("rx", -0.25), ("rx", 0.5), ("rx", -0.5), ("vertex", 2.0), ("vertex", -2.0),
           ("decentre", 0.25), ("decentre", 0.5), ("decentre", 0.75), ("decentre", 1.0))
T56_CASES = (("rx", 0.25), ("rx", -0.25), ("vertex", 2.0), ("vertex", -2.0))

TESTS = dict(
    T53=dict(claim="Ring optics converge", what="1024 against 2048 samples (5 wavelengths), hole and cluster, every M",
             light_rel=0.01, cutoff_cpd=0.5, contrast_15=0.01, passed_if="light within 1%, cutoff within 0.5 cpd, contrast at 15 cpd within 0.01, in all 8 cases"),
    T54=dict(claim="Five wavelengths are enough", what="5 against 11 wavelengths (1024 samples), hole and cluster, every M",
             contrast_15=0.02, passed_if="contrast at 15 cpd within 0.02 in all 8 cases"),
    T55=dict(claim="A one-ring cluster passes more light and finer bars", what="cluster over hole, M = 2, 3, 4, 6 D, at 2048 samples and 11 wavelengths",
             light_ratio=1.7, cutoff_ratio=1.2, passed_if="light ratio >= 1.7 and cutoff ratio >= 1.2 at every M; contrast at 6 cpd is reported"),
    T56=dict(claim="The gain survives a real prescription step", what="cutoff gain (cluster over hole - 1) with the eye's error +-0.25 D off the design "
             "and the film +-2 mm off the design vertex, every M, at 1024 samples and 5 wavelengths", gain=0.10,
             passed_if="gain >= 10% in all four cases at every M; +-0.5 D and decentring 0 to 1 mm are reported"),
)


def spectrum(name):
    return (POLY_L, POLY_W) if SETTINGS[name][1] == 5 else (WAVES_11, V_11)


def aperture(M, kind):
    d = single_film(M)["d"]
    return zones.Zones(d) if kind == "hole" else zones.Zones.design(M, d, RING["n"], RING["half_width"], RING["support"], vertex_mm=VERTEX)


def job(a):
    """One isolated aperture: (M, 'hole' or 'ring', setting, perturbation kind, value)."""
    M, kind, setting, pk, pv = a
    eye = Eye(M + (pv if pk == "rx" else 0.0), pupil(M, SUN), vertex_mm=VERTEX + (pv if pk == "vertex" else 0.0))
    off = (pv, 0.0) if pk == "decentre" else (0.0, 0.0)
    grid = Grid(SETTINGS[setting][0], 10.0)
    lams, w = spectrum(setting)
    P, t = zones.psf(grid, eye, np.zeros((1, 2)), aperture(M, kind), off, lams, w)
    E = SUN * t
    f, signed = radial_mtf(P, grid, signed=True)
    _, unsigned = radial_mtf(P, grid, signed=False)
    above = np.nonzero(unsigned * intrinsic_mtf(f) * csf_neural(f, E) >= 1.0)[0]
    out = dict(throughput=float(t), signed=float(cutoff_cpd(f, signed, E)), unsigned=float(cutoff_cpd(f, unsigned, E)),
               highest=float(f[above[-1]]) if len(above) else 0.0, contrast=[float(x) for x in np.interp(FREQS, f, signed)])
    out["gap_free"] = capping.Cutoff(out["signed"], out["unsigned"], out["highest"], t).gap_free
    if pk == "nominal" and setting in (STANDARD, FINEST):
        k = f <= CURVE_MAX
        out["curve"] = dict(cpd=f[k].tolist(), signed=signed[k].tolist())
    return a, out


def jobs():
    out = [(M, k, s, "nominal", 0.0) for s in SETTINGS for M in MS for k in ("hole", "ring")]
    return out + [(M, k, STANDARD, pk, pv) for M in MS for k in ("hole", "ring") for pk, pv in PERTURB]


def get(cells, M, kind, setting=STANDARD, pk="nominal", pv=0.0):
    return cells[repr((M, kind, setting, pk, pv))]


# ---------- tests
def t53(cells):
    T = TESTS["T53"]; rows = []
    for M in MS:
        for k in ("hole", "ring"):
            a, b = get(cells, M, k, "n1024_w5"), get(cells, M, k, "n2048_w5")
            r = dict(M=M, aperture=k, light_rel=(b["throughput"] - a["throughput"]) / b["throughput"], cutoff=b["signed"] - a["signed"],
                     contrast_15=b["contrast"][1] - a["contrast"][1])
            r["passed"] = bool(abs(r["light_rel"]) <= T["light_rel"] and abs(r["cutoff"]) <= T["cutoff_cpd"] and abs(r["contrast_15"]) <= T["contrast_15"])
            rows.append(r)
    return dict(T, rows=rows, passed=bool(all(r["passed"] for r in rows)))


def t54(cells):
    T = TESTS["T54"]; rows = []
    for M in MS:
        for k in ("hole", "ring"):
            a, b = get(cells, M, k, "n1024_w5"), get(cells, M, k, "n1024_w11")
            fine = get(cells, M, k, "n2048_w11")["contrast"][1] - get(cells, M, k, "n2048_w5")["contrast"][1]
            r = dict(M=M, aperture=k, contrast_15=b["contrast"][1] - a["contrast"][1], contrast_15_at_2048=fine,
                     cutoff=b["signed"] - a["signed"], light_rel=(b["throughput"] - a["throughput"]) / b["throughput"])
            r["passed"] = bool(abs(r["contrast_15"]) <= T["contrast_15"])
            rows.append(r)
    return dict(T, rows=rows, passed=bool(all(r["passed"] for r in rows)))


def pair(cells, M, setting=STANDARD, pk="nominal", pv=0.0):
    h, r = get(cells, M, "hole", setting, pk, pv), get(cells, M, "ring", setting, pk, pv)
    return dict(light_ratio=r["throughput"] / h["throughput"], cutoff_hole=h["signed"], cutoff_ring=r["signed"], cutoff_ratio=r["signed"] / h["signed"],
                gain=r["signed"] / h["signed"] - 1, gap_free_hole=h["gap_free"], gap_free_ring=r["gap_free"],
                contrast_hole=dict(zip(map(str, FREQS), h["contrast"])), contrast_ring=dict(zip(map(str, FREQS), r["contrast"])))


def t55(cells):
    T = TESTS["T55"]; rows = []
    for M in MS:
        r = dict(M=M, d=single_film(M)["d"], outer_radius=aperture(M, "ring").radius, **pair(cells, M, FINEST))
        r["standard"] = {k: pair(cells, M)[k] for k in ("light_ratio", "cutoff_ratio")}
        r["passed"] = bool(r["light_ratio"] >= T["light_ratio"] and r["cutoff_ratio"] >= T["cutoff_ratio"])
        rows.append(r)
    return dict(T, rows=rows, passed=bool(all(r["passed"] for r in rows)))


def t56(cells):
    T = TESTS["T56"]; rows = []
    for M in MS:
        nominal = pair(cells, M)
        cases = {f"{pk}_{pv:+g}": dict(kind=pk, value=pv, tested=(pk, pv) in T56_CASES, **pair(cells, M, STANDARD, pk, pv)) for pk, pv in PERTURB}
        for c in cases.values():
            c["passed"] = bool(c["gain"] >= T["gain"]) if c["tested"] else None
        rows.append(dict(M=M, nominal_gain=nominal["gain"], cases=cases, passed=bool(all(c["passed"] for c in cases.values() if c["tested"]))))
    return dict(T, rows=rows, passed=bool(all(r["passed"] for r in rows)))


# ---------- zone_film_capped.json, uncapped and capped side by side
def capped_table():
    z = load_json("zone_film_capped.json"); films = z["respaced"]["films"]; margin = z["inputs"]["gates"]["acuity_margin"]
    rows = []
    for fid, f in films.items():
        r = dict(id=fid, M=f["M"], rings=f["rings"], half_width=f["half_width"], support=f["support"], d=f["d"], T=f["T"], category=f["category"],
                 floor_rule=f["floor_rule"], floor=f["floor_logmar"],
                 p90={rule: {rd: f["readers"][rd][rule]["p90"] for rd in ("sharp", "bound")} for rule in ("uncapped", "capped")},
                 mean={rule: {rd: f["readers"][rd][rule]["mean"] for rd in ("sharp", "bound")} for rule in ("uncapped", "capped")})
        r["verdicts"] = {}
        for base_kind, v in z["respaced"]["verdicts"][str(int(f["M"]))].items():
            if fid not in v["films"]:
                continue
            b = films[v["baseline"]]; g = v["films"][fid]["gates"]
            other = all(g[k]["passed"] for k in "cdefg")
            per = {}
            for rule in ("uncapped", "capped"):
                loss = {rd: f["readers"][rd][rule]["p90"] - b["readers"][rd][rule]["p90"] for rd in ("sharp", "bound")}
                acuity = all(x <= margin for x in loss.values())
                per[rule] = dict(loss_p90=loss, acuity_gates=bool(acuity), all_gates=bool(acuity and other))
            r["verdicts"][base_kind] = dict(baseline=v["baseline"], other_gates_cdefg=bool(other), failed_stored=v["films"][fid]["failed"], **per)
        rows.append(r)
    return dict(source="zone_film_capped.json", source_version=z["version"], acuity_margin=margin, rows=rows,
                note="loss = ring film minus single-hole film, p90 over 36 pupil positions; > 0 reads worse. Gates (c) to (g) do not depend on the cap.")


def run():
    cells = resumable_map("zone_optics", job, jobs())
    return dict(meta=meta("zone_optics", "zones", "optics", "observer", "capping", "film"),
                inputs=dict(MS=MS, ring=RING, freqs=FREQS, luminance=SUN, vertex_mm=VERTEX, settings=SETTINGS, standard=STANDARD, finest=FINEST,
                            perturbations=PERTURB, apertures={str(M): dict(d=single_film(M)["d"], pupil=pupil(M, SUN), rings=aperture(M, "ring").rings,
                                                                           open_area_hole=aperture(M, "hole").open_area(),
                                                                           open_area_ring=aperture(M, "ring").open_area()) for M in MS},
                            reads=["ripple_rule.json", "zone_film_capped.json"]),
                eye=dict(sce_rho=Eye(0, 1).sce_rho, chromatic="Thibos et al. 1992", wavelengths_5=[POLY_L, POLY_W], wavelengths_11=[WAVES_11, V_11],
                         weights_11="CIE 1924 photopic V(lambda)", pupil="behind the single-hole film at 4000 cd/m2 (zone_holes.pupil)",
                         propagation="angular spectrum, film to pupil", cutoff="signed MTF at Barten's threshold, retinal illuminance 4000 x throughput"),
                tests=TESTS, T53=t53(cells), T54=t54(cells), T55=t55(cells), T56=t56(cells), capped_table=capped_table(), cells=cells)


def main():
    out = run(); finish("zone_optics", out)
    for t in ("T53", "T54", "T55", "T56"):
        print(t, "PASS" if out[t]["passed"] else "FAIL")
    for r in out["T53"]["rows"]:
        print("  T53 M %g %-4s light %+.4f cutoff %+.3f c15 %+.4f %s" % (r["M"], r["aperture"], r["light_rel"], r["cutoff"], r["contrast_15"], "pass" if r["passed"] else "FAIL"))
    for r in out["T54"]["rows"]:
        print("  T54 M %g %-4s c15 %+.4f %s" % (r["M"], r["aperture"], r["contrast_15"], "pass" if r["passed"] else "FAIL"))
    for r in out["T55"]["rows"]:
        print("  T55 M %g light x%.2f cutoff %.1f -> %.1f cpd (x%.2f) c6 %.3f -> %.3f %s" % (
            r["M"], r["light_ratio"], r["cutoff_hole"], r["cutoff_ring"], r["cutoff_ratio"], r["contrast_hole"]["6"], r["contrast_ring"]["6"], "pass" if r["passed"] else "FAIL"))
    for r in out["T56"]["rows"]:
        print("  T56 M %g nominal %+.2f " % (r["M"], r["nominal_gain"]) + " ".join("%s %+.2f%s" % (k, c["gain"], "" if c["passed"] is None else (" ok" if c["passed"] else " FAIL"))
                                                                              for k, c in r["cases"].items()))


if __name__ == "__main__":
    main()
